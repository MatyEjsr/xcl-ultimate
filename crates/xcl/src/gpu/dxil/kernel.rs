//! Direct translation of an RDNA2 program in the recompiler's kernel ABI
//! (`recomp::runner`): u0 `io` = 128 SGPRs (SCC in slot 125) then 64 lanes ×
//! 256 VGPRs; u1 `res` = the same layout after the program (+ exports);
//! u2 `mem` = flat memory. As the HLSL kernel does, the registers the program
//! touches are loaded at entry and stored at the end (SGPRs + SCC by lane 0,
//! VGPRs by every lane); the rest of `res` stays 0.
//!
//! [`translate_compute`] is the recompiler's compute mode (the real CS ABI,
//! `recomp::CsInterface`): user SGPRs from `io`, then the enabled group ids
//! and TG_SIZE; v0..v2 = thread id in the group; results only through memory.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use super::cfg::{Cfg, Term};
use super::container::Stage;
use super::lower::{ComputeInit, Init, Lw, Partner, LOOP_SHARE_ENTRIES, VAR_BUDGET, VAR_LOOP_PASSES, VAR_SCC, VAR_VGPR};
use super::module::{Block, Pred, Value};
use super::shader::{RawUav, Shader};
use super::ssa::Ssa;
use crate::gpu::rdna2::Decoded;
use crate::gpu::recomp::{CsInterface, GsInterface, MsInterface, PsInterface, VsInterface, KERNEL_SCC_SLOT, KERNEL_SGPRS, KERNEL_VGPRS, MESH_HEADER};

#[derive(Debug, Clone, Copy)]
pub struct KernelOptions {
    /// wave64 program (64-bit EXEC / VCC) or wave32
    pub wave64: bool,
    /// the GPU runs only 32-lane waves: a wave64 program runs as two halves
    pub split: bool,
    /// 4 GiB memory windows the program may address (`recomp::Options::mem_windows`):
    /// `mem` at u2, then `mem1`.. at u3.. (with `recomp::HEAP_WINDOWS`: descriptors
    /// `MEM_HEAP_BASE`.. of the resource heap)
    pub mem_windows: u32,
    /// first register (space 1) of the static samplers (another stage may come first)
    pub sampler_base: u32,
}

/// Version of the direct translator's output, part of the on-disk translation cache's
/// identity (`recomp::pso`): bump it when `pso::direct_compute` / `direct_graphics` change the
/// containers. An edit of `gpu/dxil` needs no bump, `XCL_DIRECT_DXIL_SOURCE_ID` is its hash
/// (the `gpu/dxil` sources are not in build.rs's translator source hash), with that of the
/// classifier of `lone_halves` (`recomp/partition.rs`, `recomp/cfg.rs`).
pub const TRANSLATOR_VERSION: u32 = 13;

/// Console compute shaders (and the kernel tests) go through this translator, with the HLSL
/// path as the fallback for what it cannot translate yet: the default, and `XCL_DIRECT_DXIL=1`.
/// `XCL_DIRECT_DXIL=0` keeps every stage on the HLSL path.
pub fn enabled() -> bool {
    routing(std::env::var("XCL_DIRECT_DXIL").ok().as_deref()).0
}

/// Console vertex and pixel shaders too (each stage falls back to the HLSL path on its own;
/// the signatures are declared as the HLSL entries declare them, so a direct stage links with
/// an HLSL one): the default, and `XCL_DIRECT_DXIL=all`. `=1` keeps them on the HLSL path.
pub fn enabled_graphics() -> bool {
    routing(std::env::var("XCL_DIRECT_DXIL").ok().as_deref()).1
}

/// (compute, graphics) through this translator for a value of `XCL_DIRECT_DXIL`: `0` none,
/// `1` compute, anything else (unset, `all`) both.
fn routing(v: Option<&str>) -> (bool, bool) {
    match v.map(str::trim) {
        Some("0") => (false, false),
        Some("1") => (true, false),
        _ => (true, true),
    }
}

#[cfg(test)]
#[test]
fn direct_dxil_all_is_the_default() {
    assert_eq!(routing(None), (true, true));
    assert_eq!(routing(Some("all")), (true, true));
    assert_eq!(routing(Some("1")), (true, false));
    assert_eq!(routing(Some("0")), (false, false));
}

/// Translates `code` into a signed DXIL compute container, or names the first
/// instruction it cannot translate.
pub fn translate(code: &[u8], o: KernelOptions) -> Result<Vec<u8>, String> {
    translate_full(code, o).map(|k| k.dxil)
}

/// A translated kernel: the container and the static samplers it samples with
/// (S# built from constants in the code, register `s<i>, space1` — the HLSL
/// kernel's `Translation::static_samplers`).
pub struct Kernel {
    pub dxil: Vec<u8>,
    pub static_samplers: Vec<([u32; 4], bool)>,
    pub dispatch_chain: Option<std::sync::Arc<DispatchChain>>,
    /// places where the halves of a split wave64 program meet
    pub exchange_sites: u32,
}

pub use super::module::split::DispatchChain;

/// The most guest instructions of a split wave64 compute program whose hardware waves run
/// apart (`mask_exchange::Plan::apart`).
const APART_INSTRUCTIONS: usize = 256;

pub fn dispatch_piece_limit() -> usize {
    std::env::var("XCL_DIRECT_SPLIT_INSTRUCTIONS").ok().and_then(|s| s.parse().ok()).unwrap_or(12_500)
}

/// `XCL_DIRECT_COMPACT`: `1` forces the compact form, `0` forbids it, unset uses automatic selection.
pub fn compact_mode() -> Option<bool> {
    match std::env::var("XCL_DIRECT_COMPACT").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    }
}

/// `XCL_PS_SKIP_RUN_THROUGH`: `1` or `0` runs pixel shaders' execz skips through
/// (`recomp::ps_masks::flat_skips`) or keeps them; unset: through on an NVIDIA adapter.
pub fn ps_skip_run_through() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| ps_skip_run_through_for(std::env::var("XCL_PS_SKIP_RUN_THROUGH").ok().as_deref(), crate::gpu::adapter::vendor))
}

fn ps_skip_run_through_for(switch: Option<&str>, vendor: impl FnOnce() -> Option<u32>) -> bool {
    match switch.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => vendor() == Some(0x10DE),
    }
}

#[cfg(test)]
#[test]
fn ps_skips_run_through_on_nvidia_unless_switched() {
    assert!(ps_skip_run_through_for(None, || Some(0x10DE)));
    assert!(!ps_skip_run_through_for(None, || Some(0x1002)));
    assert!(!ps_skip_run_through_for(None, || None));
    assert!(!ps_skip_run_through_for(Some("0"), || Some(0x10DE)));
    assert!(ps_skip_run_through_for(Some("1"), || Some(0x1002)));
}

/// Tags for the compact nesting/table policy and wave64 idioms in the translated cache identity.
pub fn compact_nest_tag() -> Option<String> {
    let tags = [
        super::compact::nest_mode().cache_tag(),
        super::compact::table_words_tag(),
        (!super::idioms::enabled()).then(|| "xcl-wave64-idioms-0".to_string()),
    ];
    let tags: Vec<String> = tags.into_iter().flatten().collect();
    (!tags.is_empty()).then(|| tags.join("-"))
}

/// Non-default `XCL_DXIL_LOOP_GUARD` / `XCL_DXIL_LOOP_SHARE` cache tag for the translated cache
/// identity (the loop guard is in every compute program with a loop).
pub fn loop_guard_tag() -> Option<String> {
    loop_guard_tag_for(super::lower::loop_guard(), super::lower::loop_share_wanted())
}

fn loop_guard_tag_for(guard: u32, share: bool) -> Option<String> {
    (guard != super::lower::LOOP_BUDGET || !share).then(|| format!("xcl-dxil-loop-guard-{guard}{}", if share { "" } else { "-no-share" }))
}

#[cfg(test)]
#[test]
fn only_a_changed_loop_guard_has_a_cache_tag() {
    use super::lower::LOOP_BUDGET;
    assert_eq!(loop_guard_tag_for(LOOP_BUDGET, true), None);
    assert_eq!(loop_guard_tag_for(0, true).as_deref(), Some("xcl-dxil-loop-guard-0"));
    assert_eq!(loop_guard_tag_for(4096, true).as_deref(), Some("xcl-dxil-loop-guard-4096"));
    assert_eq!(loop_guard_tag_for(LOOP_BUDGET, false).as_deref(), Some("xcl-dxil-loop-guard-65536-no-share"));
}

/// A wave64 compute or mesh program whose result does not depend on how its waves are cut
/// (`recomp::partition::classify_group`) runs as lone halves on a GPU with 32-lane waves only
/// (`lone_halves`): the default. `XCL_NATIVE_WAVE32=0` keeps the split form for all of them
/// (another output: part of the translated cache's identity).
pub fn native_wave32_wanted() -> bool {
    !std::env::var("XCL_NATIVE_WAVE32").is_ok_and(|v| v.trim() == "0")
}

/// Tests: which wave64 compute and mesh programs take the lone halves on this thread.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lone {
    /// none: the split form, which the tests of that form check on programs that leave
    /// nothing behind (the default in tests)
    Never,
    /// as the runtime: the classifier and `XCL_NATIVE_WAVE32` decide
    Auto,
    /// every one, whatever the classifier says of it
    Always,
}

#[cfg(test)]
thread_local! {
    pub(crate) static LONE_HALVES: std::cell::Cell<Lone> = const { std::cell::Cell::new(Lone::Never) };
}

/// Whether the wave64 program at `entry` runs as lone halves where the GPU has 32-lane waves
/// only: each half of a console wave a hardware wave of its own that keeps its console lanes
/// (the thread counter of the split form) and never meets the other half – no exchange at a
/// ballot or a lane read, no meeting before an LDS access, no spin wait
/// (`docs/wave64-on-wave32.md`). A compute or mesh group with an upper half (more than 32
/// threads; a smaller one has no partner in the split form either) that nothing keeps in the
/// split form (`split_reasons`). Every other program keeps the split form.
fn lone_halves(entry: &Entry, insts: &[Decoded]) -> bool {
    let (threads, compute): (u32, bool) = match entry {
        Entry::Compute(cs) => (cs.threads.iter().product(), true),
        Entry::Mesh(ms) => (ms.threads, false),
        _ => return false,
    };
    if threads <= 32 {
        return false;
    }
    #[cfg(test)]
    match LONE_HALVES.with(|c| c.get()) {
        Lone::Never => return false,
        Lone::Always => return true,
        Lone::Auto => {}
    }
    native_wave32_wanted() && split_reasons(insts, threads, compute).is_empty()
}

/// What keeps the wave64 compute (`compute`) or mesh program `insts` of `threads` threads a
/// group in the split form (nothing: it can run as lone halves): what makes its result depend
/// on how its waves are cut (`partition::classify_group`), and for a compute program an
/// `s_barrier` (`barrier`). Such a program keeps the lanes outside a dispatch's thread limits,
/// which have to reach the barrier (`compute_gate`), so one of its halves can run without a
/// lane. A lone half without one votes for none where the console wave has the other half's
/// lanes: on a compare of values every lane has, which the classifier counts as every half's
/// vote, it would take the other side (a loop that ends on one would run to its budget while
/// the other waves wait at the barrier). The split form's halves share the ballot.
pub(crate) fn split_reasons(insts: &[Decoded], threads: u32, compute: bool) -> std::collections::BTreeSet<&'static str> {
    let mut reasons = crate::gpu::recomp::partition::classify_group(insts, threads).reasons;
    if compute && insts.iter().any(|d| d.inst.name == "S_BARRIER") {
        reasons.insert("barrier");
    }
    reasons
}

/// `translate_full` in the compact form (`compact = true`) or the plain one.
#[cfg(test)]
pub fn translate_full_as(code: &[u8], o: KernelOptions, compact: bool) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, Some(compact), None)
}

/// `translate_compute` in the compact form (`compact = true`) or the plain one.
#[cfg(test)]
pub fn translate_compute_as(code: &[u8], o: KernelOptions, cs: &CsInterface, compact: bool) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Compute(cs.clone()), Some(compact), None)
}

/// `translate_full` in the compact form with an explicit dispatch nesting policy.
#[cfg(test)]
pub fn translate_full_nested(code: &[u8], o: KernelOptions, nest: super::compact::Nest) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, Some(true), Some(nest))
}

pub fn translate_full(code: &[u8], o: KernelOptions) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Kernel, compact_mode(), None)
}

/// A mesh-mode (NGG) program: the first pass that writes one record per group into
/// `res` (the recompiler's `Mode::Mesh`; the pass-through mesh shader draws them).
pub fn translate_mesh(code: &[u8], o: KernelOptions, ms: &MsInterface) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Mesh(ms.clone()), None, None)
}

/// A vertex shader (the recompiler's `Mode::Vertex`; wave-size independent).
pub fn translate_vertex(code: &[u8], o: KernelOptions, vs: &VsInterface) -> Result<Kernel, String> {
    translate_entry(code, o, Entry::Vertex(vs.clone()), None, None)
}

/// A pixel shader (the recompiler's `Mode::Pixel`; wave-size independent).
pub fn translate_pixel(code: &[u8], o: KernelOptions, ps: &PsInterface) -> Result<Kernel, String> {
    translate_pixel_rt32(code, o, ps, 0)
}

/// `translate_pixel` with a bitmask of 32-bit-channel render targets (`ps_rt32_mask`).
pub fn translate_pixel_rt32(code: &[u8], o: KernelOptions, ps: &PsInterface, ps_rt32_mask: u8) -> Result<Kernel, String> {
    translate_entry_with(code, o, Entry::Pixel(ps.clone()), None, None, Vec::new(), ps_rt32_mask)
}

/// `translate_pixel` with console-register-packed ISG1 inputs for 1-pass native MS linkage.
pub fn translate_pixel_packed(code: &[u8], o: KernelOptions, ps: &PsInterface) -> Result<Kernel, String> {
    translate_entry_with(code, o, Entry::PixelPacked(ps.clone()), None, None, Vec::new(), 0)
}

/// Whether console-register packing compacts `ps_inputs` into fewer signature rows.
pub fn ps_needs_packed_isg1(ps_inputs: &[crate::gpu::dxbc::SigElement]) -> bool {
    super::lower_gfx::ps_needs_packed_isg1(ps_inputs)
}

/// A geometry-mode (ES+GS) program: the compute pass that writes one mesh record per
/// group of 21 triangles into `res` (the recompiler's `Mode::Geometry`). Always wave64.
pub fn translate_geometry(code: &[u8], o: KernelOptions, g: &GsInterface) -> Result<Kernel, String> {
    // The split form's ES phase runs in both hardware halves (`Partner::Present`): every ballot
    // and lane read meets at a group barrier, the pattern that hung NVIDIA GPUs (#1727). The
    // HLSL path's exchange spins by default: such a pass is left to it (`XCL_SAFE_BARRIER=0`:
    // as before). The GS alone runs in the lower half without a partner.
    if o.split && g.gs_start != Some(0) && crate::gpu::recomp::emit::safe_barrier_wanted() {
        return Err("split wave64 geometry: the ES phase exchanges at group barriers".into());
    }
    translate_geometry_unrefused(code, o, g)
}

/// `translate_geometry` without the refusal of the split form's ES phase: the translation
/// `XCL_SAFE_BARRIER=0` takes (and what tests of that form check whatever the environment).
pub(crate) fn translate_geometry_unrefused(code: &[u8], o: KernelOptions, g: &GsInterface) -> Result<Kernel, String> {
    translate_entry(code, KernelOptions { wave64: true, ..o }, Entry::Geometry(g.clone()), None, None)
}

/// Whether `entry` uses the measured, one-path heap-window read form. Graphics, mesh and
/// geometry stages retain the guarded form until they have stage-specific measurements.
fn reads_heap_flat(entry: &Entry, heap: bool, mem_windows: u32) -> bool {
    heap && matches!(entry, Entry::Kernel | Entry::Compute(_)) && mem_windows & crate::gpu::recomp::HEAP_FLAT != 0
}

#[cfg(test)]
#[test]
fn only_compute_programs_read_heap_windows_flat() {
    use crate::gpu::recomp::{GsInterface, MsInterface, HEAP_FLAT, HEAP_WINDOWS};
    let flat = 4 | HEAP_WINDOWS | HEAP_FLAT;
    assert!(reads_heap_flat(&Entry::Kernel, true, flat));
    assert!(reads_heap_flat(&Entry::Compute(CsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Mesh(MsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Geometry(GsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Vertex(VsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Pixel(PsInterface::default()), true, flat));
    assert!(!reads_heap_flat(&Entry::Compute(CsInterface::default()), true, 4 | HEAP_WINDOWS));
    assert!(!reads_heap_flat(&Entry::Compute(CsInterface::default()), false, flat));
}

/// The entry ABI.
#[derive(Clone)]
pub enum Entry {
    Kernel,
    Compute(CsInterface),
    Mesh(MsInterface),
    Vertex(VsInterface),
    Pixel(PsInterface),
    /// Pixel shader with console-register-packed ISG1 inputs (linked to 1-pass native MS).
    PixelPacked(PsInterface),
    Geometry(GsInterface),
}

/// Whether `d` accesses the group's LDS rather than using the DS encoding for a cross-lane
/// operation. GDS is separate global memory and is refused by the instruction lowering itself.
pub(crate) fn real_lds_access(d: &Decoded) -> bool {
    d.enc.name == "ENC_DS"
        && crate::gpu::rdna2::field_value(d.enc, &d.words, "GDS") != Some(1)
        && !matches!(d.inst.name, "DS_SWIZZLE_B32" | "DS_BPERMUTE_B32" | "DS_PERMUTE_B32" | "DS_NOP")
}

/// A compute-mode program (the CS ABI of `cs`).
pub fn translate_compute(code: &[u8], o: KernelOptions, cs: &CsInterface) -> Result<Kernel, String> {
    translate_compute_rodata(code, o, cs, &[])
}

/// `translate_compute` with the constant data after the program (`translate_entry_rodata`).
pub fn translate_compute_rodata(code: &[u8], o: KernelOptions, cs: &CsInterface, rodata: &[(u32, Vec<u32>)]) -> Result<Kernel, String> {
    translate_entry_with(code, o, Entry::Compute(cs.clone()), compact_mode(), None, rodata.to_vec(), 0)
}

fn translate_entry(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
) -> Result<Kernel, String> {
    translate_entry_with(code, o, entry, compact, nest, Vec::new(), 0)
}

/// A program at `entry` with the constant data the console compiler put after it in the code
/// region (`xbox::Fssm::rodata`, the recompiler's `Options::rodata`): `s_getpc_b64` plus the
/// compiler's offset is its address, and dword loads at such an address read the table the
/// module carries (`Lw::rodata_loads`). The compact form as `translate_full` /
/// `translate_compute` take it.
pub fn translate_entry_rodata(code: &[u8], o: KernelOptions, entry: Entry, rodata: &[(u32, Vec<u32>)]) -> Result<Kernel, String> {
    translate_entry_rodata_rt32(code, o, entry, rodata, 0)
}

pub fn translate_entry_rodata_rt32(code: &[u8], o: KernelOptions, entry: Entry, rodata: &[(u32, Vec<u32>)], ps_rt32_mask: u8) -> Result<Kernel, String> {
    let compact = if matches!(entry, Entry::Kernel | Entry::Compute(_)) { compact_mode() } else { None };
    translate_entry_with(code, o, entry, compact, None, rodata.to_vec(), ps_rt32_mask)
}

/// Measures each translation on its own thread (`translate_entry_with`) for whoever set it
/// (`set_translate_hook`: the pipeline workers with `XCL_PSO_TRACE=1`, for the line of a long
/// wait); the translator itself does not know them.
#[derive(Clone, Copy)]
pub struct TranslateHook {
    /// the calling thread's CPU time so far (run on the translating thread at its end)
    pub thread_cpu: fn() -> std::time::Duration,
    /// a translation's wall time and its thread's CPU time (run on the thread that asked for
    /// it, after it)
    pub done: fn(std::time::Duration, std::time::Duration),
}

static TRANSLATE_HOOK: std::sync::OnceLock<TranslateHook> = std::sync::OnceLock::new();

/// Every later translation is measured for `hook` (the first one set stays).
pub fn set_translate_hook(hook: TranslateHook) {
    let _ = TRANSLATE_HOOK.set(hook);
}

/// A translator thread (`spawn_translator`) starts at the priority of the thread that asks for
/// it and is told to that thread's `TranslatorWatch`, through which the pipeline workers raise it
/// with the build it serves while a title thread waits for that. A new thread starts at the
/// normal priority whatever its parent's: the translations of the workers below it (the preload
/// and backlog ones at the lowest, the others below normal while nobody waits) competed with the
/// title at normal, and raising a waited worker did nothing for its translation, which it only
/// joins. `XCL_TRANSLATE_PRIORITY=0`: every translator thread at the normal priority, as before.
pub fn translate_priority() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TRANSLATE_PRIORITY").map_or(true, |v| v.trim() != "0"))
}

/// Run on a translator thread with its id when it starts (true; after it took its asker's
/// priority) and when it ends (false). Made on the asking thread before the spawn.
pub type TranslatorWatch = Box<dyn FnMut(u32, bool) + Send>;

static TRANSLATOR_WATCH: std::sync::OnceLock<fn() -> Option<TranslatorWatch>> = std::sync::OnceLock::new();

/// Every later translator thread asks `watch` on the thread that asks for it for its
/// `TranslatorWatch` (the pipeline workers, `pso_async`; the first one set stays).
pub fn set_translator_watch(watch: fn() -> Option<TranslatorWatch>) {
    let _ = TRANSLATOR_WATCH.set(watch);
}

/// A thread named `name` with a large stack running `f`, at the calling thread's priority when
/// that is below normal (else at normal; GetThreadPriority's error, THREAD_PRIORITY_ERROR_RETURN,
/// is i32::MAX) and told to its `TranslatorWatch` (`translate_priority`).
pub fn spawn_translator<T: Send + 'static>(name: &str, f: impl FnOnce() -> T + Send + 'static) -> std::io::Result<std::thread::JoinHandle<T>> {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    let on = translate_priority();
    let priority = if on { unsafe { GetThreadPriority(GetCurrentThread()) } } else { THREAD_PRIORITY_NORMAL };
    let watch = if on { TRANSLATOR_WATCH.get().and_then(|w| w()) } else { None };
    std::thread::Builder::new().name(name.into()).stack_size(256 << 20).spawn(move || {
        // (never above normal: a title thread at a high priority that translates keeps its
        // translator at normal, as before)
        if priority < THREAD_PRIORITY_NORMAL {
            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        }
        // (told after taking the priority: what changed for its asker meanwhile is set again)
        let _watched = watch.map(|w| Watched::new(w, unsafe { GetCurrentThreadId() }));
        f()
    })
}

/// A translator thread told to its `TranslatorWatch` until it ends (or unwinds).
struct Watched(TranslatorWatch, u32);

impl Watched {
    fn new(mut watch: TranslatorWatch, thread: u32) -> Self {
        watch(thread, true);
        Self(watch, thread)
    }
}

impl Drop for Watched {
    fn drop(&mut self) {
        (self.0)(self.1, false);
    }
}

fn translate_entry_with(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_rt32_mask: u8,
) -> Result<Kernel, String> {
    // SSA construction recurses along the CFG (one level per guarded memory access between
    // a register's definition and its use): a thread with a large stack for big programs
    let code = code.to_vec();
    #[cfg(test)]
    let no_select_fold = super::module::NO_SELECT_FOLD.with(|c| c.get());
    #[cfg(test)]
    let lone_halves = LONE_HALVES.with(|c| c.get());
    #[cfg(test)]
    let spin_switches = crate::gpu::recomp::emit::spin_switches();
    #[cfg(test)]
    let idioms = super::idioms::IDIOMS_IN_TEST.with(|c| c.get());
    #[cfg(test)]
    let precise = crate::gpu::recomp::x64_masks::PRECISE_IN_TEST.with(|c| c.get());
    // (`XCL_EARLY_DEPTH`: the console's DB_SHADER_CONTROL of the pixel shader being translated)
    let early_db = crate::gpu::recomp::early_depth::db_here();
    let hook = TRANSLATE_HOOK.get().copied();
    let start = std::time::Instant::now();
    let (kernel, cpu) = spawn_translator("xcl-dxil-translate", move || {
            #[cfg(test)]
            super::module::NO_SELECT_FOLD.with(|c| c.set(no_select_fold));
            #[cfg(test)]
            LONE_HALVES.with(|c| c.set(lone_halves));
            #[cfg(test)]
            crate::gpu::recomp::emit::set_spin_switches(spin_switches);
            #[cfg(test)]
            super::idioms::IDIOMS_IN_TEST.with(|c| c.set(idioms));
            #[cfg(test)]
            crate::gpu::recomp::x64_masks::PRECISE_IN_TEST.with(|c| c.set(precise));
            let kernel = crate::gpu::recomp::early_depth::with_db_shader_control(early_db, || {
                translate_on_this_thread(&code, o, entry, compact, nest, rodata, ps_rt32_mask)
            });
            (kernel, hook.map(|h| (h.thread_cpu)()))
        })
        .map_err(|e| format!("translator thread: {e}"))?
        .join()
        .map_err(|e| {
            let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            format!("the direct DXIL translator panicked: {msg}")
        })?;
    if let (Some(h), Some(cpu)) = (hook, cpu) {
        (h.done)(start.elapsed(), cpu);
    }
    kernel
}

/// The memory windows of `mem_windows` and whether they come from the descriptor heap
/// (`recomp::HEAP_WINDOWS` in the count, `XCL_HEAP_WINDOWS=1`; Some(globallycoherent), and
/// `mems` then only counts them). Compute work across groups relies on coherent memory
/// (as the HLSL compute mode's `globallycoherent` windows).
fn mem_windows(s: &mut Shader, mem_windows: u32, coherent: bool) -> (Vec<RawUav>, Option<bool>) {
    let heap = mem_windows & crate::gpu::recomp::HEAP_WINDOWS != 0;
    let max = if heap { crate::gpu::uma::MAX_HEAP_WINDOWS as u32 } else { crate::gpu::uma::MAX_WINDOWS as u32 };
    let n = (mem_windows & !(crate::gpu::recomp::HEAP_WINDOWS | crate::gpu::recomp::HEAP_FLAT)).clamp(1, max);
    if heap && n > 1 {
        let z = s.m.i32c(0);
        return (vec![RawUav { handle: z, binding: None }; n as usize], Some(coherent));
    }
    ((0..n).map(|k| if coherent { s.raw_uav_coherent(2 + k, 0) } else { s.raw_uav(2 + k, 0) }).collect(), None)
}

fn translate_on_this_thread(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_rt32_mask: u8,
) -> Result<Kernel, String> {
    // Lone halves larger than one piece of a dispatch chain that are not cut into one keep the
    // split form, which has its own chain (`Lw::finish_cut`): translated again as that
    let spare = (o.wave64 && o.split && matches!(entry, Entry::Compute(_) | Entry::Mesh(_))).then(|| (entry.clone(), rodata.clone()));
    if let Some(kernel) = translate_form(code, o, entry, compact, nest, rodata, ps_rt32_mask, true)? {
        return Ok(kernel);
    }
    let (entry, rodata) = spare.ok_or("only lone halves are sent back for another form")?;
    translate_form(code, o, entry, compact, nest, rodata, ps_rt32_mask, false)?.ok_or_else(|| "the split form was sent back for another form".to_string())
}

/// `translate_on_this_thread` in one form: with `lone_ok` a program that can run as lone halves
/// does, and None is such a program that `Lw::finish_cut` sends back for the split form.
#[allow(clippy::too_many_arguments)]
fn translate_form(
    code: &[u8],
    o: KernelOptions,
    entry: Entry,
    compact: Option<bool>,
    nest: Option<super::compact::Nest>,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_rt32_mask: u8,
    lone_ok: bool,
) -> Result<Option<Kernel>, String> {
    let geo = match &entry {
        Entry::Geometry(g) => Some(g.clone()),
        _ => None,
    };
    let mut cfg = match &geo {
        Some(g) => Cfg::build_geometry(code, g.gs_start)?,
        None => Cfg::build(code)?,
    };
    if matches!(entry, Entry::Pixel(_) | Entry::PixelPacked(_)) {
        crate::gpu::recomp::patch_ps_32bit_exports(&mut cfg.insts, ps_rt32_mask);
    }
    let kernel = matches!(entry, Entry::Kernel);
    let follow_loads = matches!(entry, Entry::Kernel | Entry::Compute(_));
    let gfx = matches!(entry, Entry::Vertex(_) | Entry::Pixel(_) | Entry::PixelPacked(_));
    if gfx {
        let upper = crate::gpu::recomp::upper_lanes::analyze_for(&cfg.insts, o.wave64);
        if upper.reads.values().any(|&r| r == crate::gpu::recomp::upper_lanes::Read::Shadow) {
            return Err("graphics v_writelane spill needs the HLSL path".into());
        }
        if o.wave64 && o.split && upper.reads.values().any(|&r| r != crate::gpu::recomp::upper_lanes::Read::Native) {
            return Err("wave64 VS / PS in 32-lane waves: a read of lanes 32–63".into());
        }
    }
    let compute = matches!(entry, Entry::Compute(_));
    let mesh = matches!(entry, Entry::Mesh(_));
    let pixel = matches!(entry, Entry::Pixel(_));
    let split = o.wave64 && o.split && !gfx;
    // … as lone halves when nothing the program leaves behind depends on the cut
    let lone = lone_ok && split && lone_halves(&entry, &cfg.insts);
    // split wave64 LDS keeps the console wave's order through the halves' meets (`Lw::writes_lds`,
    // `lanes::lds_in_order`); `XCL_X_LDS_ORDER=0` leaves that out, and the HLSL path takes it
    if split && !lone && !matches!(entry, Entry::Geometry(_)) && !crate::gpu::recomp::emit::lds_order_wanted() && cfg.insts.iter().any(real_lds_access) {
        return Err("split wave64 LDS access needs the HLSL path".into());
    }
    let leaders: BTreeSet<u64> = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
    if gfx && !crate::gpu::recomp::graphics_reductions(&cfg.insts, &leaders, o.wave64).reads.is_empty() {
        return Err("graphics whole-wave reduction needs the HLSL path".into());
    }
    let waterfall = super::waterfall::collapse(&mut cfg);
    // (a collapse merges blocks: the leaders of what is left)
    let leaders: BTreeSet<u64> = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
    // With LDS, larger slots would cut into the guest LDS (no batches), and an exchange
    // that is left out could have put the two halves' LDS stores in order: compute asks
    // for that order itself (`Lw::lds_store_order`), a mesh program keeps every exchange.
    let lds = cfg.insts.iter().any(real_lds_access);
    // Lone halves never meet. Precise masks can opt into the planner.
    let planned = (compute || mesh && !lds) && split && !lone && crate::gpu::recomp::x64_masks::precise_masks()
        && crate::gpu::recomp::emit::x64_mask_plan_wanted();
    let tid = match &entry {
        Entry::Compute(cs) => super::mask_exchange::Tid {
            held: (0..3u32).filter(|&k| k == 0 || cs.tid_components > k).fold(0, |m, k| m | 1 << k),
            wide: (0..3).filter(|&k| cs.threads[k] > 1).fold(0, |m, k| m | 1 << k),
        },
        _ => Default::default(),
    };
    let masks = if planned { super::mask_exchange::plan_with_rfl(&cfg, compute, !lds, compute, tid, &waterfall.rfl_per_lane) } else { Default::default() };
    // (a small program: a larger one may run as a dispatch chain, which replays the split
    // form's thread numbers)
    let apart = compute && masks.apart && !lds && cfg.insts.len() <= APART_INSTRUCTIONS;
    let mut lw = Lw::new_with_slot(&cfg.insts, &leaders, o, &entry, masks.words, lone, apart);
    lw.whole_live.extend(masks.demand);
    lw.mask_batch_end = masks.batch_end;
    lw.uniform_reads = masks.uniform_reads;
    lw.local_branch = masks.local_branch;
    lw.own_scc = masks.own_scc;
    lw.meet_before = masks.meet;
    lw.lane_waits = masks.lane;
    lw.how = masks.how;
    lw.lds_store_order = planned && lds;
    lw.waterfall_ssamp = waterfall.ssamp_vgpr;
    lw.waterfall_rfl_per_lane = waterfall.rfl_per_lane;
    // a pixel shader's indexed waterfall loops: once, each lane with its own index, and at most
    // `waterfall::cap` passes an entry (`XCL_WATERFALL_LANE_OWN`, `XCL_WATERFALL_CAP`)
    let indexed = if pixel && !split && super::waterfall::lane_own_wanted() { super::waterfall::indexed(&cfg) } else { Default::default() };
    if !indexed.loops.is_empty() {
        crate::xlog_info!("[SHADER] direct DXIL pixel shader: {} indexed waterfall loops run once a lane, {} capped", indexed.once.len(), indexed.loops.len());
    }
    lw.wf_own_rfl = indexed.own_rfl.clone();
    lw.wf_own_cmpx = indexed.own_cmpx.clone();
    let wf_cap = super::waterfall::cap();
    // In non-kernel entries, constant data after the program is only reachable via `s_getpc_b64`
    // (which supplies `CODE_ADDRESS_HI`). Without `s_getpc_b64`, probing every loaded dword against
    // `xcl_rodata` is dead code (~15% IR bloat on large wave32 compute shaders).
    if kernel || cfg.insts.iter().any(|d| d.inst.name == "S_GETPC_B64") {
        lw.rodata = rodata;
    }
    let uses_lds = lw.lds.is_some();
    let res = lw.res;
    let io = lw.init.io.expect("the I/O buffer");
    let mut split_tid = None;
    // a compute program: whether this group runs (`compute_init`: not past a folded dispatch's count)
    let mut group_runs = None;
    let numthreads = match &entry {
        Entry::Kernel => {
            lw.setup_lanes();
            let lane = lw.lane;
            let k = lw.c((KERNEL_VGPRS * 4) as u32);
            let b = lw.mul(lane, k);
            let base = lw.addc(b, (KERNEL_SGPRS * 4) as u32);
            lw.init.vgpr_base = Some(base);
            [if o.wave64 { 64 } else { 32 }, 1, 1]
        }
        Entry::Compute(cs) => {
            let (tid, gtid) = lw.setup_lanes_compute(cs.threads, uses_lds);
            lw.safe_barrier_init();
            let total = cs.threads.iter().try_fold(1u32, |a, &b| a.checked_mul(b)).unwrap_or(0);
            if split && !lw.apart && total != 0 && total % 64 == 0 && (!uses_lds || total == 64) {
                split_tid = Some(tid);
            } else if !o.wave64 && !uses_lds && cs.threads[1] * cs.threads[2] > 1 && total > 32 && total % 32 == 0 {
                split_tid = Some(tid);
            }
            group_runs = Some(compute_init(&mut lw, cs, tid, gtid));
            cs.threads
        }
        Entry::Mesh(ms) => {
            let (tid, _) = lw.setup_lanes_compute([ms.threads, 1, 1], uses_lds);
            lw.safe_barrier_init();
            // a two-pass mesh program's producer is a compute dispatch: it can run as a chain
            if split && ms.threads != 0 && ms.threads % 64 == 0 && (!uses_lds || ms.threads == 64) {
                split_tid = Some(tid);
            }
            mesh_init(&mut lw, ms, tid, io);
            [ms.threads, 1, 1]
        }
        Entry::Geometry(g) => {
            let (tid, _) = lw.setup_lanes_compute([64, 1, 1], uses_lds);
            let used: BTreeSet<u64> = cfg.insts.iter().flat_map(|d| {
                let (r, w) = crate::gpu::rdna2::vgpr_uses(d);
                r.into_iter().chain(w)
            }).collect();
            geom_init(&mut lw, g, tid, io, &used);
            [64, 1, 1]
        }
        Entry::Vertex(vs) => {
            lw.setup_lanes_gfx();
            let used: BTreeSet<u64> = cfg.insts.iter().flat_map(|d| {
                let (r, w) = crate::gpu::rdna2::vgpr_uses(d);
                r.into_iter().chain(w)
            }).collect();
            lw.setup_vertex(vs, &used);
            [1, 1, 1]
        }
        Entry::Pixel(ps) => {
            lw.setup_lanes_gfx();
            let modes = crate::gpu::recomp::emit::ps_attr_modes(&cfg.insts, ps.input_ena);
            lw.setup_pixel(ps, &modes, false);
            [1, 1, 1]
        }
        Entry::PixelPacked(ps) => {
            lw.setup_lanes_gfx();
            let modes = crate::gpu::recomp::emit::ps_attr_modes(&cfg.insts, ps.input_ena);
            lw.setup_pixel(ps, &modes, true);
            [1, 1, 1]
        }
    };
    let limit = if (compute && (!split || split_tid.is_some())) || (mesh && split_tid.is_some()) { dispatch_piece_limit() } else { 0 };
    lw.whole_entry_loads = limit == 0;
    // Entry setup may contain real control flow (compute dispatch limits use a guarded
    // prologue). The program must start after that prologue's join, not by appending another
    // branch to the already-terminated physical entry block.
    let prologue = lw.cur();
    // the HLSL kernel loads and stores every register its emitted instructions name: all of
    // them in a program with branches, those up to the first s_endpgm in straight-line code
    let branchy = cfg.insts.iter().any(|d| crate::gpu::rdna2::branch_target(d).is_some());
    (lw.dyn_rm, lw.has_f64_round_op) = super::lower::round_modes(&cfg.insts, !branchy);
    lw.f32_rm = super::lower_round::f32_round_writes(&cfg.insts);
    for d in cfg.insts.iter().filter(|_| kernel) {
        if !branchy && d.inst.name.starts_with("S_ENDPGM") {
            break;
        }
        let (sr, sw) = crate::gpu::rdna2::sgpr_uses(d);
        let (vr, vw) = crate::gpu::rdna2::vgpr_uses(d);
        for r in sr.into_iter().chain(sw) {
            lw.init.touched.insert(r as u32);
        }
        for r in vr.into_iter().chain(vw).filter(|&r| r < 256) {
            lw.init.touched.insert(VAR_VGPR + r as u32);
        }
    }

    let plan = match compact {
        _ if !compute && !kernel => None,
        Some(false) => None,
        Some(true) => super::compact::plan(&cfg, &lw),
        None => super::compact::automatic_plan(&cfg, &lw, compute && split),
    };
    if let Some(p) = &plan {
        crate::xlog_info!("[SHADER] direct DXIL compact form: {} blocks of {} kinds", p.order.len(), p.rep.len());
    }
    let n = cfg.blocks.len();
    let mut heads: Vec<Option<Block>> = vec![None; n];
    let entry = *cfg.rpo.first().ok_or("empty program")?;
    // split geometry mode: the GS's first block is entered from the phase switch (one edge)
    // instead of from the ES blocks that jump there
    if let (Some(g), true) = (&geo, split) {
        let gs_block = (0..n).find(|&b| g.gs_start.is_some_and(|s| s > 0 && cfg.blocks[b].pc == s));
        if let Some(t) = gs_block {
            let gs_preds = cfg.blocks[t].preds.iter().filter(|&&p| cfg.blocks[p].pc >= g.gs_start.unwrap_or(0)).count();
            let es = cfg.blocks[t].preds.len() > gs_preds;
            heads[t] = Some(lw.block(Some(gs_preds + es as usize)));
        }
    }
    let mut head = |lw: &mut Lw, b: usize| -> Block {
        if let Some(h) = heads[b] {
            return h;
        }
        let preds = cfg.blocks[b].preds.len() + (b == entry) as usize;
        let h = lw.block(Some(preds));
        heads[b] = Some(h);
        h
    };
    // geometry mode: which blocks are GS code; the split form runs the ES in both hardware
    // waves, then (`switch`: a group barrier) the GS in the lower one with fresh registers
    let gs_start = geo.as_ref().and_then(|g| g.gs_start);
    let in_gs = |b: usize| gs_start.is_some_and(|s| cfg.blocks[b].pc >= s);
    let two_phase = split && gs_start.is_some_and(|s| s > 0);
    let gs_only = split && gs_start == Some(0);
    let es_xn = lw.xn;
    if gs_only {
        lw.partner = Partner::Missing;
        lw.xn = lw.c(0);
    }
    let h0 = if plan.is_some() { lw.block(None) } else { head(&mut lw, entry) };
    let exit = lw.block(None);
    // where `Block(0)` goes
    let mut first = h0;
    if gs_only {
        // the GS alone: in the lower hardware wave only
        let gate = lw.block(Some(1));
        lw.edge(prologue, gate);
        lw.s.m.set_block(gate);
        let up = lw.upper;
        lw.cond_br(up, exit, h0);
    } else if let Some(st) = group_runs {
        // a folded dispatch's groups past the console's count leave at once (the whole group:
        // no barrier waits on them), and the lanes past a thread limit (`compute_gate`) unless
        // the program has a group barrier
        let gate = lw.block(Some(1));
        lw.edge(prologue, gate);
        lw.s.m.set_block(gate);
        let leave = !cfg.insts.iter().any(|d| d.inst.name == "S_BARRIER");
        let runs = compute_gate(&mut lw, &st, leave);
        if leave {
            // (the lanes the gate keeps out reach the tail on their own, maybe before the rest
            // of their hardware wave has made its exchanges: they do not mark the pair)
            lw.pair_ran = Some(runs);
        }
        lw.spin_entered = Some(runs);
        lw.cond_br(runs, h0, exit);
        first = gate;
    } else {
        lw.edge(prologue, h0);
    }
    let switch = if two_phase { Some(lw.block(None)) } else { None };
    // a compute program's loops: each entry has its own count of passes besides the lane's budget
    // (the plain form), and the lane's budget is `LOOP_SHARE_ENTRIES` entries' worth (both forms)
    let guard = super::lower::loop_guard();
    let cap = if guard != 0 && compute && !cfg.headers.is_empty() { Some(dispatch_loop_cap(&mut lw, numthreads.iter().product(), guard)) } else { None };
    if let (Some(cap), true) = (cap, super::lower::loop_share_wanted()) {
        lw.init.budget = Some(share_budget(&mut lw, cap, guard));
    }
    let passes = cap.filter(|_| plan.is_none()).map(|cap| loop_passes(&mut lw, &cfg, cap));
    // (a mesh program's half only when the reader drops the record it leaves unfinished: its
    // header could be an older draw's otherwise)
    let dead_leaves = split && !lone && crate::gpu::recomp::emit::x_dead_leaves_wanted() && (!mesh || crate::gpu::recomp::emit::record_guard_wanted());
    // `XCL_SPIN_STATS`: the io stats word a loop exit is counted in (`recomp::IO_STATS`: a compute
    // or mesh program's entry caps in its low half and lane budgets in its high one; with
    // `XCL_SPIN_STATS=2`, a pixel shader's waves out of their budget)
    let loop_stat = match () {
        _ if !lw.stats => None,
        _ if compute || mesh => Some(2),
        _ if pixel && crate::gpu::recomp::emit::spin_stats_ps_wanted() => Some(3),
        _ => None,
    };
    // scalar loads the program repeats keep their first values (compute programs and kernels:
    // the other stages enter their code by edges the CFG does not hold)
    let reloads = if follow_loads { super::reload::analyze(&cfg) } else { Default::default() };
    let mut gs_entry: Option<usize> = None;
    if let Some(p) = &plan {
        match nest {
            Some(n) => super::compact::emit_with_nest(&mut lw, &cfg, p, h0, exit, n)?,
            None => super::compact::emit(&mut lw, &cfg, p, h0, exit)?,
        }
    }
    for &b in cfg.rpo.iter().filter(|_| plan.is_none()) {
        let h = head(&mut lw, b);
        lw.s.m.set_block(h);
        let es_block = two_phase && !in_gs(b);
        if two_phase {
            if in_gs(b) {
                lw.partner = Partner::Missing;
                lw.xn = lw.c(0);
            } else {
                lw.partner = Partner::Present;
                lw.xn = es_xn;
            }
        }
        let end = if es_block { switch.unwrap() } else { exit };
        if dead_leaves && lw.partner == Partner::Spin && cfg.headers.contains(&b) {
            // a half whose pair went dead (an exchange ran to its bound: `VAR_XDEAD`, the same in
            // every lane of the hardware wave) leaves here, as one out of its loop budget, instead
            // of running the loop on partner values read as 0 (`XCL_X_DEAD_LEAVES`)
            let d = lw.rd(super::lower::VAR_XDEAD);
            let dead = lw.nz(d);
            let cont = lw.block(Some(1));
            lw.cond_br(dead, end, cont);
            lw.s.m.set_block(cont);
        }
        if guard != 0 && cfg.headers.contains(&b) {
            if let Some((caps, inside)) = &passes {
                // this entry of the loop has a pass less (`Em::loop_guard`'s `xcl_n<k>`), and the
                // loops directly inside it start afresh. In a reducible CFG every path that enters
                // a loop, first or again, passes the head of the loop around it, which lies outside
                // the inner one: a reset there is one on each entry. A loop that runs out leaves to
                // `end` and ends the lane's program, where the HLSL path's break goes on after the
                // loop: both end a loop that ran away, neither gives a right result.
                let var = VAR_LOOP_PASSES + b as u32;
                let n = lw.rd(var);
                let none = lw.cmpc(Pred::Eq, n, 0);
                leave_if(&mut lw, none, end, loop_stat.map(|w| (w, 1)));
                let one = lw.c(1);
                let n = lw.sub(n, one);
                lw.wr(var, n);
                for &c in inside.get(&b).into_iter().flatten() {
                    lw.wr(VAR_LOOP_PASSES + c as u32, caps[&c]);
                }
            }
            // a lane's loop iterations are capped (the recompiler's LOOP_GUARD). The budget is
            // the same in every lane of the console wave (and both halves of a split one): they
            // pass the same heads, and a compute program's share is the dispatch's. So the
            // whole wave leaves together, to `end`, where a multi-wave group's safe barrier
            // stops counting it (`safe_barrier_exit`) and no loop is entered again.
            let left = lw.rd(VAR_BUDGET);
            let none = lw.cmpc(Pred::Eq, left, 0);
            leave_if(&mut lw, none, end, loop_stat.map(|w| (w, if w == 2 { 1 << 16 } else { 1 })));
            let one = lw.c(1);
            let l = lw.sub(left, one);
            lw.wr(VAR_BUDGET, l);
        }
        for &i in &cfg.blocks[b].insts {
            lw.reload = reloads.get(b, i);
            lw.inst(&cfg.insts[i])?;
        }
        lw.reload = None;
        // (an indexed waterfall's entry: its passes start afresh)
        if wf_cap != 0 {
            for (&h, _) in indexed.loops.iter().filter(|(_, &(p, _))| p == b) {
                let c = lw.c(wf_cap);
                lw.wr(VAR_LOOP_PASSES + h as u32, c);
            }
        }
        match cfg.blocks[b].term {
            Term::Jump(t) if es_block && in_gs(t) => {
                // the ES's s_setpc_b64 into the GS: through the phase switch
                gs_entry = Some(t);
                lw.br(end);
            }
            Term::Jump(t) => {
                let t = head(&mut lw, t);
                lw.br(t);
            }
            Term::Cond(i, t, f) => {
                let mut c = lw.branch_cond(&cfg.insts[i])?;
                // an indexed waterfall's latch: a pass less; out of passes, the loop ends as its
                // last pass does on the console (EXEC, the remaining mask and SCC 0), whatever
                // lanes its mask still holds
                if let Some((&h, _)) = indexed.loops.iter().find(|(&h, &(_, l))| l == b && t == h && wf_cap != 0) {
                    let var = VAR_LOOP_PASSES + h as u32;
                    let n = lw.rd(var);
                    let one = lw.c(1);
                    let n = lw.sub(n, one);
                    lw.wr(var, n);
                    let more = lw.cmpc(Pred::Ne, n, 0);
                    let out = lw.lnot(more);
                    let capped = lw.land(c, out);
                    let z = lw.c(0);
                    let a = indexed.remaining[&h];
                    let mut regs = vec![126u64, a];
                    if lw.wave64 {
                        regs.extend([127, a + 1]);
                    }
                    for r in regs {
                        let v = lw.sreg(r);
                        let v = lw.sel(capped, z, v);
                        lw.wr(r as u32, v);
                    }
                    let s = lw.scc_bit();
                    let f0 = lw.b(false);
                    let s = lw.sel(capped, f0, s);
                    lw.set_scc(s);
                    c = lw.land(c, more);
                }
                let (t, f) = (head(&mut lw, t), head(&mut lw, f));
                lw.cond_br(c, t, f);
            }
            Term::End => lw.br(end),
        }
    }
    if let Some(sw) = switch {
        lw.s.m.set_block(sw);
        lw.seal(sw);
        lw.partner = Partner::Present;
        lw.xn = es_xn;
        lw.s.barrier(super::ops::barrier::GROUP_SYNC);
        match gs_entry {
            Some(t) => {
                let gs = lw.block(Some(1));
                let up = lw.upper;
                lw.cond_br(up, exit, gs);
                lw.s.m.set_block(gs);
                let vars: Vec<u32> = lw.init.touched.iter().copied().filter(|&v| v < VAR_BUDGET && v != VAR_SCC && v != 126 && v != 127).collect();
                lw.geom_gs_phase_registers(&vars);
                let h = head(&mut lw, t);
                lw.br(h);
            }
            None => lw.br(exit),
        }
    }
    lw.s.m.set_block(exit);
    lw.seal(exit);
    // the epilogue uses values of the program's blocks, which were created after `exit`: it goes
    // into a block of its own after them (only a phi may refer to a later block's value). The
    // compact form keeps the registers in local variables, which hold their values on every way
    // into `exit` (the latch, a compute group's entry gate): its epilogue loads them in `tail`,
    // which no SSA edge enters, so no read becomes a phi of loads placed where the gate's way does
    // not pass (`XCL_COMPACT_EXIT_LOADS`, `compact::exit_loads_wanted`)
    let tail = if plan.is_some() && super::compact::exit_loads_wanted() {
        let t = lw.block(Some(0));
        lw.s.m.br(t);
        lw.init.mem = Some(t);
        t
    } else {
        let t = lw.block(Some(1));
        lw.br(t);
        t
    };
    lw.s.m.set_block(tail);
    lw.safe_barrier_exit();
    lw.pair_exit();
    lw.spin_exchange_exit();
    if let (Some(res), true) = (res, kernel) {
        store_registers(&mut lw, res);
    }
    if gfx {
        lw.finish_gfx();
    }
    if geo.is_some() {
        if split {
            // the record comes from the lower hardware wave (the GS phase's)
            let epi = lw.block(Some(1));
            let done = lw.block(Some(2));
            let up = lw.upper;
            lw.cond_br(up, done, epi);
            lw.s.m.set_block(epi);
            lw.geom_epilogue();
            lw.br(done);
            lw.s.m.set_block(done);
        } else {
            lw.geom_epilogue();
        }
    }
    lw.s.m.ret();
    lw.s.m.set_block(prologue);
    lw.s.m.br(first);
    let hw = if split || !o.wave64 { 32 } else { 64 };
    // Lone halves are not in step. A chain's cuts carry a group's shared state (the LDS, a
    // barrier's arrivals) for halves that are, so lone halves with either are not cut
    let lone_shared = lone && cfg.insts.iter().any(|d| real_lds_access(d) || d.inst.name == "S_BARRIER");
    let polls = !lw.poll_loads.is_empty() && crate::gpu::recomp::emit::coherent_poll_whole_wanted();
    if polls && limit > 0 {
        crate::xlog_info!(
            "compute split: a program polls memory other groups write ({} GLC/DLC loads in loops): kept whole, not cut into a dispatch chain (XCL_COHERENT_POLL)",
            lw.poll_loads.len()
        );
    }
    lw.finish_cut(numthreads, hw, limit, split_tid, cut_whole(lone_shared, polls))
}

/// Whether a program is kept whole instead of being cut into a dispatch chain (`Lw::finish_cut`):
/// lone halves that share group state (`lone_shared`: the LDS, a barrier), or a program that waits
/// on what other groups write (`polls`: `Lw::poll_loads`, `XCL_COHERENT_POLL`). A chain runs a
/// later piece only once every group finished the earlier one, so a group polling in one piece
/// for a flag another group stores in a later piece waits for it to the console's own bound.
fn cut_whole(lone_shared: bool, polls: bool) -> bool {
    lone_shared || polls
}

/// Leaves to `end` when `none` (the whole hardware wave: a loop's passes or budget ran out),
/// with `XCL_SPIN_STATS` counting it first in the io stats word and amount `stat`; goes on in
/// a block of its own otherwise.
fn leave_if(lw: &mut Lw, none: Value, end: Block, stat: Option<(usize, u32)>) {
    let cont = lw.block(Some(1));
    match stat {
        None => lw.cond_br(none, end, cont),
        Some((word, k)) => {
            let out = lw.block(Some(1));
            lw.cond_br(none, out, cont);
            lw.s.m.set_block(out);
            lw.stat_add_wave(word, k);
            lw.br(end);
        }
    }
    lw.s.m.set_block(cont);
}

/// True when a pixel shader uses RDNA2 Primitive Ordered Pixel Shading (POPS):
/// reads `src_pops_exiting_wave_id` (operand 239) or accesses `HW_REG_POPS_PACKER`
/// (hardware register 25 via `S_GETREG_B32` / `S_SETREG*`).
fn uses_pops(insts: &[Decoded]) -> bool {
    const SRC_POPS_EXITING_WAVE_ID: u64 = 239;
    const HW_REG_POPS_PACKER: u64 = 25;
    insts.iter().any(|d| {
        if matches!(d.inst.name, "S_GETREG_B32" | "S_SETREG_B32" | "S_SETREG_IMM32_B32")
            && crate::gpu::rdna2::field_value(d.enc, &d.words, "SIMM16").is_some_and(|v| (v & 0x3F) == HW_REG_POPS_PACKER)
        {
            return true;
        }
        d.ienc.operands.iter().any(|o| {
            let Some(f) = o.field else { return false };
            o.input
                && !o.implicit
                && (o.ty.starts_with("OPR_SRC") || o.ty.starts_with("OPR_SSRC"))
                && crate::gpu::rdna2::field_value(d.enc, &d.words, f) == Some(SRC_POPS_EXITING_WAVE_ID)
        })
    })
}

impl Lw {
    /// The translator's state for a program (`insts`, its blocks starting at `leaders`) at
    /// `entry`: the shader with its buffers,
    /// the SSA's entry block, the program's LDS and the split form's exchange storage and
    /// partner. The caller then sets up the lanes for its entry (`setup_lanes*`), lowers the
    /// program's blocks, branches from the entry prologue's exit to the first of them and ends with
    /// [`Lw::finish`]. #1426's block walk (`translate_on_this_thread`) and the recompiler's
    /// per-lane lowering (`recomp::lower_dxil`) both build their `Lw` here.
    pub fn new(insts: &[Decoded], leaders: &BTreeSet<u64>, o: KernelOptions, entry: &Entry) -> Lw {
        Self::new_with_slot(insts, leaders, o, entry, 1, false, false)
    }

    /// Creates a `Lw` configured for 1-pass native `ms_6_6` (`Stage::Mesh`, MS IO at `u1`,
    /// no `res` UAV, `Partner::Barrier` double-buffered exchanges, zero spin barriers).
    pub(super) fn new_native_mesh(insts: &[Decoded], leaders: &BTreeSet<u64>, o: KernelOptions, ms: &MsInterface, batch_words: u32) -> Lw {
        Self::new_with_slot_mode(insts, leaders, o, &Entry::Mesh(ms.clone()), batch_words, false, false, true)
    }

    /// `lone`: the split form's halves never meet (`lone_halves`). `apart`: the hardware waves
    /// need nothing of one another (`mask_exchange::Plan::apart`).
    fn new_with_slot(insts: &[Decoded], leaders: &BTreeSet<u64>, o: KernelOptions, entry: &Entry, batch_words: u32, lone: bool, apart: bool) -> Lw {
        Self::new_with_slot_mode(insts, leaders, o, entry, batch_words, lone, apart, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_slot_mode(insts: &[Decoded], leaders: &BTreeSet<u64>, o: KernelOptions, entry: &Entry, batch_words: u32, lone: bool, apart: bool, native_mesh: bool) -> Lw {
        let split = o.wave64 && o.split;
        let kernel = matches!(entry, Entry::Kernel);
        let cs = match entry {
            Entry::Compute(cs) => Some(cs.clone()),
            _ => None,
        };
        let ms = match entry {
            Entry::Mesh(ms) => Some(ms.clone()),
            _ => None,
        };
        let gfx = matches!(entry, Entry::Vertex(_) | Entry::Pixel(_) | Entry::PixelPacked(_));
        let split = split && !gfx;
        let stage = if native_mesh {
            Stage::Mesh
        } else {
            match entry {
                Entry::Vertex(_) => Stage::Vertex,
                Entry::Pixel(_) | Entry::PixelPacked(_) => Stage::Pixel,
                _ => Stage::Compute,
            }
        };
        let mut s = Shader::new(stage, (6, 6));
        let io = s.raw_uav(if native_mesh { 1 } else { 0 }, 0);
        let res = if !native_mesh && (kernel || ms.is_some() || matches!(entry, Entry::Geometry(_))) { Some(s.raw_uav(1, 0)) } else { None };
        if stage == Stage::Pixel && uses_pops(insts) {
            s.enable_rov();
        }
        let coherent = cs.is_some() && crate::gpu::recomp::needs_coherent_mem(insts);
        let (mems, heap_mem) = mem_windows(&mut s, o.mem_windows, coherent);
        let i32 = s.m.i32();
        let z = s.m.i32c(0);
        let mut lw = Lw {
            s,
            ssa: Ssa::new(i32),
            init: Init { io: Some(io), compute: None, vgpr_base: None, entry: Block(0), touched: BTreeSet::new(), slots: HashMap::new(), mem: None, budget: None },
            wave64: o.wave64,
            split,
            lone: lone && split,
            lane: z,
            lane31: z,
            upper: z,
            half: z,
            mems,
            heap_mem,
            heap_flat: reads_heap_flat(entry, heap_mem.is_some(), o.mem_windows),
            shared_scalar_widths: 0,
            whole_entry_loads: matches!(entry, Entry::Pixel(_)),
            scalar_outputs: [None; 3],
            res,
            fmt_table: None,
            rodata: Vec::new(),
            rodata_table: None,
            fmt_desc_cache: HashMap::new(),
            fmt_comp1_cache: HashMap::new(),
            reload: None,
            uma_base_val: None,
            high_one_slot: None,
            flat_read_high: None,
            ntmp: 0,
            scratch: None,
            static_samplers: Default::default(),
            static_used: Vec::new(),
            sampler_base: o.sampler_base,
            dyn_rm: false,
            f32_rm: false,
            track_frexp_denorm: crate::gpu::recomp::emit::tracks_frexp_f32_denorm(insts),
            has_f64_round_op: false,
            img_writes: crate::gpu::recomp::emit::image_write_srsrcs(insts),
            poll_loads: if matches!(entry, Entry::Compute(_) | Entry::Mesh(_)) && crate::gpu::recomp::emit::coherent_poll_wanted() {
                crate::gpu::recomp::cross_group_wait_loads(insts)
            } else {
                BTreeSet::new()
            },
            max_vgpr: if insts.iter().any(|d| d.inst.name.starts_with("V_MOVREL") || d.inst.name == "V_SWAPREL_B32") {
                insts.iter().flat_map(|d| {
                    let (reads, writes) = crate::gpu::rdna2::vgpr_uses(d);
                    reads.into_iter().chain(writes)
                }).filter(|&v| v < 256).max().unwrap_or(0)
            } else {
                0
            },
            exec_cache: HashMap::new(),
            own_bits: HashMap::new(),
            compact_blk_pc: None,
            compact_lit: None,
            xs: None,
            xw: None,
            xc: None,
            exchange_sites: 0,
            spin_entered: None,
            barrier_waves: None,
            safe_bar: None,
            spin_log2: crate::gpu::recomp::emit::SPIN_LOG2_LOOPS,
            waves: 1,
            cw: z,
            spin_bases: None,
            xn: z,
            live_exec: None,
            xslot: 1,
            stats: match entry {
                Entry::Compute(_) | Entry::Mesh(_) => crate::gpu::recomp::emit::spin_stats_wanted(),
                Entry::Pixel(_) => crate::gpu::recomp::emit::spin_stats_ps_wanted(),
                _ => false,
            },
            xsite: None,
            pair_ran: None,
            lds: None,
            lds_top: 8191,
            dpp_enable: None,
            partner: Partner::Present,
            apart,
            mesh: None,
            geom: None,
            gfx: None,
            gfx_half: None,
            whole_live: Default::default(),
            upper_consts: Default::default(),
            ps_masks: Default::default(),
            flat_skips: Default::default(),
            mask_batch_end: Default::default(),
            uniform_reads: Default::default(),
            local_branch: Default::default(),
            own_scc: Default::default(),
            lds_store_order: false,
            meet_before: Default::default(),
            lane_waits: Default::default(),
            how: Default::default(),
            waterfall_ssamp: Default::default(),
            wf_own_rfl: Default::default(),
            wf_own_cmpx: Default::default(),
            waterfall_rfl_per_lane: Default::default(),
            pending_masks: Vec::new(),
            guard_override: None,
            mask_override: None,
            local_masks: false,
            writes_lds: split && !lone && crate::gpu::recomp::emit::lds_order_wanted() && crate::gpu::recomp::emit::writes_lds(insts),
            exchange_error: None,
            pc: 0,
        };
        {
            let Lw { s, ssa, init, .. } = &mut lw;
            ssa.expect_preds(s, Block(0), 0, &mut |s, v| init.load(s, v));
        }
        // LDS and the split form's exchange slot size (16 words for a coherent s_load_dwordx16,
        // 32 for ds_bpermute), as the HLSL kernel sizes them
        // geometry mode always has the LDS (the ES ring and the GS output)
        let mut uses_lds = matches!(entry, Entry::Geometry(_));
        let mut slot = batch_words.max(1);
        let mut seen_scalar_widths = 0;
        for d in insts {
            let n = d.inst.name;
            let width = match n {
                "S_BUFFER_LOAD_DWORD" => 1,
                "S_BUFFER_LOAD_DWORDX2" => 2,
                "S_BUFFER_LOAD_DWORDX4" => 4,
                _ => 0,
            };
            lw.shared_scalar_widths |= seen_scalar_widths & width;
            seen_scalar_widths |= width;
            if real_lds_access(d) {
                uses_lds = true;
            }
            if n == "DS_BPERMUTE_B32" {
                slot = slot.max(32);
            }
            if d.enc.name == "ENC_SMEM" && ["GLC", "DLC"].iter().any(|f| crate::gpu::rdna2::field_value(d.enc, &d.words, f) == Some(1)) {
                let w = match n.rsplit('_').next().unwrap_or("") {
                    "DWORDX2" => 2,
                    "DWORDX4" => 4,
                    "DWORDX8" => 8,
                    "DWORDX16" => 16,
                    _ => 1,
                };
                slot = slot.max(w);
            }
        }
        lw.static_samplers = crate::gpu::recomp::constant_samplers(insts, leaders, matches!(entry, Entry::Vertex(_) | Entry::Pixel(_) | Entry::PixelPacked(_)));
        let group_threads: Option<u32> = match entry {
            Entry::Vertex(_) | Entry::Pixel(_) | Entry::PixelPacked(_) => None,
            Entry::Kernel => None,
            Entry::Compute(cs) => Some(cs.threads.iter().product()),
            Entry::Mesh(ms) => Some(ms.threads),
            Entry::Geometry(_) => Some(64),
        };
        if let (Some(t), true) = (group_threads, split) {
            lw.waves = t.div_ceil(64).max(1);
        }
        if let (Some(t), Entry::Compute(_) | Entry::Mesh(_)) = (group_threads, entry) {
            let hw_lanes = if split || !o.wave64 { 32 } else { 64 };
            lw.barrier_waves = Some(t.div_ceil(hw_lanes).max(1));
        }
        if split && !lone && crate::gpu::recomp::x64_masks::precise_masks() && crate::gpu::recomp::emit::x64_mask_plan_wanted() {
            lw.whole_live = crate::gpu::recomp::x64_masks::by_pc(insts, kernel);
        }
        // A group whose last console wave has no upper half (1..=32 of its 64 lanes): there
        // the program's lanes 32..63 exist on the console, inactive, and hold what whole-wave
        // code put there, as in a 32-lane VS / PS wave (`upper_lanes`). The exchange gives 0.
        if let (Some(t), true, Entry::Compute(_) | Entry::Mesh(_)) = (group_threads, split, entry) {
            if (1..=32).contains(&(t % 64)) {
                use crate::gpu::recomp::upper_lanes::{analyze, Read};
                let reads = analyze(insts).reads.into_iter();
                lw.upper_consts = reads.filter_map(|(pc, r)| match r { Read::Const(c) => Some((pc, c)), _ => None }).collect();
            }
        }
        if matches!(entry, Entry::Pixel(_) | Entry::PixelPacked(_)) && !split {
            lw.ps_masks = crate::gpu::recomp::ps_masks::forms(insts, o.wave64);
            if ps_skip_run_through() {
                lw.flat_skips = crate::gpu::recomp::ps_masks::flat_skips(insts, o.wave64);
            }
        }
        // (before the storage: the spin exchange has its own slots and counters)
        if native_mesh {
            lw.waves = 1;
            lw.barrier_waves = Some(if split { 2 } else { 1 });
            // `native_mesh.rs` promotes `lw.partner` to `Partner::Barrier` (and allocates
            // `xcl_xs`) only when the shader actually has cross-half exchanges.
            // `Partner::Spin` starves on Blackwell ms_6_6; conservative `agree_cond` on all
            // barrier-reaching branches keeps `Partner::Barrier` deadlock-free.
            lw.partner = Partner::Missing;
            lw.writes_lds = false;
            lw.setup_storage(false, if split { slot } else { 1 }, false);
            return lw;
        }
        if let (Some(t), true) = (group_threads, split) {
            lw.partner = match t {
                // (lone halves: as a wave whose other half does not exist)
                _ if lone => Partner::Missing,
                0..=32 => Partner::Missing,
                _ if apart => Partner::Missing,
                // One console wave in two hardware halves. The halves of a compute or mesh
                // group meet through the bounded counters, as those of larger groups do: a
                // group barrier at every exchange hung NVIDIA GPUs when several such programs
                // ran at once (device hung, driver event 153: #1727; the change is #1741's).
                // A geometry program sets its partner by phase (`translate_on_this_thread`).
                33..=64 if !matches!(entry, Entry::Compute(_) | Entry::Mesh(_)) => Partner::Present,
                _ => Partner::Spin,
            };
        }
        let has_s_barrier = insts.iter().any(|d| d.inst.name == "S_BARRIER");
        let shape = crate::gpu::recomp::emit::program_shape(insts);
        lw.spin_log2 = crate::gpu::recomp::emit::spin_log2(shape.straight);
        // A mesh program whose waves all reach each `s_barrier` once meets at the group barrier:
        // no wave leaves before one here (a split pair whose partner did not arrive goes on with
        // its exchanges off, and a program without a loop has no loop budget to run out of, nor a
        // loop head where a dead pair leaves), so none waits for a wave that is gone
        // (`recomp::emit::native_barrier_ok`). So does a split compute program with LDS
        // (`XCL_NATIVE_BARRIER_COMPUTE`): with an `s_barrier` its entry gate lets the whole group
        // run or leave (`compute_gate`), and the lanes past a thread limit stay to the end. The
        // halves' exchanges stay spin meetings: a group barrier at each would pair meetings of
        // different console waves. (Without LDS a group sync past `Block(0)` keeps a program
        // from being cut into a dispatch chain, `module::split`: those keep the bounded one.)
        let native_compute = matches!(entry, Entry::Compute(_)) && split && uses_lds && crate::gpu::recomp::emit::native_barrier_compute_wanted();
        let native = (matches!(entry, Entry::Mesh(_)) || native_compute) && crate::gpu::recomp::emit::native_barrier_ok(&shape);
        let safe_bar = lw.barrier_waves.is_some_and(|w| w > 1)
            && has_s_barrier
            && crate::gpu::recomp::emit::safe_barrier_wanted()
            && !native;
        lw.setup_storage(uses_lds, if split { slot } else { 1 }, safe_bar);
        lw
    }

    /// The finished container and the static samplers the program bound, once every block
    /// is closed: `numthreads` and the hardware wave size `hw` for a compute-like entry, the
    /// stage's I/O for a VS / PS.
    pub fn finish(self, numthreads: [u32; 3], hw: u32) -> Result<Kernel, String> {
        self.finish_dispatch(numthreads, hw, 0, None)
    }

    fn finish_dispatch(self, numthreads: [u32; 3], hw: u32, limit: usize, split_tid: Option<Value>) -> Result<Kernel, String> {
        self.finish_cut(numthreads, hw, limit, split_tid, false)?.ok_or_else(|| "lone halves larger than one piece and not cut into a chain".to_string())
    }

    /// `finish_dispatch` for a program that has another form. None: lone halves larger than one
    /// piece of a dispatch chain (`limit`) that are not cut into one – with `whole` they never
    /// are, and `Shader::split_compute` can refuse the others –, which the caller translates
    /// again in the split form: that form's chain cuts them, where it can. So a program is
    /// lone halves only where it fits one piece or is cut as them.
    fn finish_cut(mut self, numthreads: [u32; 3], hw: u32, limit: usize, split_tid: Option<Value>, whole: bool) -> Result<Option<Kernel>, String> {
        if let Some(e) = self.exchange_error.take() {
            return Err(e);
        }
        let stage = self.s.stage;
        let mut dispatch_chain = None;
        let total = numthreads.iter().try_fold(1u32, |a, &b| a.checked_mul(b)).unwrap_or(0);
        let native_w32 = !self.wave64 && !self.split && total >= 32 && total % 32 == 0
            && (self.lds.is_none() || total == 32);
        let c = if matches!(stage, Stage::Vertex | Stage::Pixel) {
            let g = self.gfx.take().ok_or("graphics entry without graphics I/O")?;
            // `XCL_EARLY_DEPTH=1`: the console tests depth before this program (`recomp::early_depth`,
            // after VIctory-Hydra 60d36c7 / austinayers/xcl 7f04c0b7, GPL-3.0-or-later)
            let early_depth_stencil = g.ps.as_ref().is_some_and(|ps| {
                crate::gpu::recomp::early_depth::given(crate::gpu::recomp::early_depth::db_here(), &ps.outputs)
            });
            let info = if stage == Stage::Pixel {
                super::graphics::StageInfo::Pixel { early_depth_stencil }
            } else {
                super::graphics::StageInfo::Vertex
            };
            self.s.try_finish_graphics(g.io, info)
        } else if limit > 0 && (native_w32 || split_tid.is_some()) && hw == 32 {
            self.s.m.optimize();
            if !whole {
                dispatch_chain = self.s.split_compute(numthreads, split_tid, limit).map(std::sync::Arc::new);
            }
            if self.lone && dispatch_chain.is_none() && self.s.larger_than_a_piece(limit) {
                return Ok(None);
            }
            self.s.finish_optimized(numthreads, Some(hw))
        } else {
            self.s.try_finish(numthreads, Some(hw))
        }
        .map_err(|e| format!("direct DXIL builder error: {e}"))?;
        if cfg!(any(test, debug_assertions)) {
            if let Err(e) = super::validate::validate(&c) {
                let dis = super::validate::disassemble(&c).unwrap_or_else(|d| d);
                return Err(format!("direct DXIL failed validation: {e}\n--- disassembly ---\n{dis}"));
            }
        }
        Ok(Some(Kernel { dxil: c, static_samplers: self.static_used.iter().map(|&(w, c, _)| (w, c)).collect(), dispatch_chain, exchange_sites: self.exchange_sites }))
    }
}

#[cfg(test)]
#[test]
fn compute_dispatch_limit_prologue_reaches_the_program_after_its_guard() {
    let code = crate::gpu::rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap();
    let cs = CsInterface { threads: [64, 1, 1], ..Default::default() };
    let options = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    translate_compute(&code, options, &cs).expect("a guarded dispatch-limit prologue");
}

#[cfg(test)]
#[test]
fn dispatch_chain_native_wave64_builds_whole() {
    use crate::gpu::recomp::runner;

    let threads = [64, 1, 1];
    let cs = CsInterface { threads, ..Default::default() };
    let options = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    let (tid, _) = lw.setup_lanes_compute(threads, false);
    let offset = lw.shlc(tid, 2);
    let width = lw.s.wave_lane_count();
    let mem = lw.mems[0];
    // conditional updates: blocks the optimiser cannot merge into one
    for _ in 0..40 {
        let update = lw.s.m.new_block();
        let join = lw.s.m.new_block();
        let taken = lw.cmp(Pred::ULt, tid, width);
        lw.s.m.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.add(old, width);
        lw.s.raw_store(mem, offset, &[new]);
        lw.s.m.br(join);
        lw.s.m.set_block(join);
    }
    lw.s.m.ret();
    lw.s.m.optimize();
    // Exercise the native-wave admission gate with an otherwise partitionable CFG.
    assert!(lw.s.m.dispatch_plan(64, None).is_some());
    let program = lw.finish_dispatch(threads, 64, 64, None).unwrap();
    assert!(program.dispatch_chain.is_none());
    super::validate::validate(&program.dxil).expect("valid native wave64 whole shader");

    if !runner::wave64_supported().unwrap_or(false) {
        runner::skip_test("no wave64");
        return;
    }
    let initial: Vec<u32> = (1..=64).collect();
    let expected: Vec<_> = initial.iter().map(|v| v + 40 * 64).collect();
    let result = runner::dispatch(&program.dxil, [1, 1, 1], &[], &initial).unwrap();
    assert_eq!(result, expected);
}

/// A single split wave64 of a compute group meets its other half through group-shared counters
/// its entry zeroes (`Partner::Spin`): its program stays whole above the piece limit too.
#[cfg(test)]
#[test]
fn a_split_wave64_compute_program_stays_whole() {
    let threads = [64, 1, 1];
    let cs = CsInterface { threads, ..Default::default() };
    let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
    assert!(lw.partner == Partner::Spin);
    let (tid, _) = lw.setup_lanes_compute(threads, false);
    let offset = lw.shlc(tid, 2);
    let mem = lw.mems[0];
    let half = lw.half;
    let early = lw.exchange(half);
    // conditional updates: blocks the optimiser cannot merge into one (their edges go to the
    // SSA too: the spin exchange reads its running number through it)
    for _ in 0..40 {
        let update = lw.block(Some(1));
        let join = lw.block(Some(2));
        let taken = lw.cmpc(Pred::ULt, tid, 48);
        lw.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.add(old, early);
        lw.s.raw_store(mem, offset, &[new]);
        lw.br(join);
        lw.s.m.set_block(join);
    }
    let late = lw.exchange(tid);
    lw.s.raw_store(mem, offset, &[late]);
    lw.s.m.ret();
    lw.s.m.optimize();
    assert!(lw.s.m.dispatch_plan(64, None).is_some(), "the program could be cut");
    let program = lw.finish_dispatch(threads, 32, 64, Some(tid)).unwrap();
    let chain = program.dispatch_chain.as_ref().expect("split wave64 chain");
    assert!(chain.pieces.len() > 1);
    for piece in &chain.pieces {
        super::validate::validate(piece).expect("valid split wave64 chain piece");
    }
    super::validate::validate(&program.dxil).expect("valid split wave64 whole shader");
}

/// Lone halves never meet (`lone_halves`), so their program is cut into a dispatch chain as a
/// native wave32 one is: every piece takes the next 32 console threads again, and a thread's
/// continuation is its console thread's, whichever hardware wave runs it. Each thread adds its
/// half's count of a ballot from before the cuts in 40 blocks the optimiser cannot merge, then
/// that of a ballot after them.
#[cfg(test)]
#[test]
fn gpu_lone_halves_are_cut_into_a_dispatch_chain() {
    use crate::gpu::recomp::runner;
    let threads = [64, 1, 1];
    let cs = CsInterface { threads, ..Default::default() };
    let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new_with_slot(&[], &Default::default(), options, &Entry::Compute(cs), 1, true, false);
    assert!(lw.lone && lw.partner == Partner::Missing);
    let (tid, _) = lw.setup_lanes_compute(threads, false);
    let count = |lw: &mut Lw, below: u32, from: u32| {
        let (a, b) = (lw.cmpc(Pred::ULt, tid, below), lw.cmpc(Pred::UGe, tid, from));
        let cond = lw.land(a, b);
        let (lo, hi) = lw.ballot(cond);
        let (lo, hi) = (lw.s.bit_count(super::ops::BitCount::Countbits, lo), lw.s.bit_count(super::ops::BitCount::Countbits, hi));
        lw.add(lo, hi)
    };
    // threads 0..40: 32 in the lower half, 8 in the upper one
    let early = count(&mut lw, 40, 0);
    let group = lw.s.group_id(0);
    let k = lw.c(64);
    let first = lw.mul(group, k);
    let index = lw.add(first, tid);
    let offset = lw.shlc(index, 2);
    let mem = lw.mems[0];
    for _ in 0..40 {
        let (update, join) = (lw.s.m.new_block(), lw.s.m.new_block());
        let taken = lw.cmpc(Pred::ULt, tid, 48);
        lw.s.m.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.add(old, early);
        lw.s.raw_store(mem, offset, &[new]);
        lw.s.m.br(join);
        lw.s.m.set_block(join);
    }
    // threads 16..64: 16 in the lower half, 32 in the upper one
    let late = count(&mut lw, 64, 16);
    let old = lw.s.raw_load(mem, offset, 1)[0];
    let new = lw.add(old, late);
    lw.s.raw_store(mem, offset, &[new]);
    lw.s.m.ret();
    let program = lw.finish_dispatch(threads, 32, 64, Some(tid)).unwrap();
    let chain = program.dispatch_chain.expect("lone halves in a chain of pieces");
    assert!(chain.pieces.len() >= 2);
    for (i, piece) in chain.pieces.iter().enumerate() {
        super::validate::validate(piece).unwrap_or_else(|e| panic!("piece {i}: {e}"));
    }
    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32 GPU");
    }
    let initial: Vec<u32> = (1..=3 * 64).collect();
    let expected: Vec<u32> = initial.iter().enumerate().map(|(i, &v)| {
        let t = i as u32 % 64;
        let (early, late) = if t < 32 { (32, 16) } else { (8, 32) };
        v + if t < 48 { 40 * early } else { 0 } + late
    }).collect();
    assert_eq!(runner::dispatch(&program.dxil, [3, 1, 1], &[], &initial).unwrap(), expected, "whole");
    assert_eq!(runner::dispatch_split(&chain, [3, 1, 1], &initial).unwrap(), expected, "the chain");
}

/// A program that waits on what other groups write (`XCL_COHERENT_POLL`'s `poll_loads`) is never
/// cut into a dispatch chain, whatever its form; nor are lone halves with shared group state; any
/// other program may be.
#[cfg(test)]
#[test]
fn cross_group_pollers_are_kept_whole() {
    assert!(cut_whole(false, true), "a poller");
    assert!(cut_whole(true, false), "lone halves with LDS or a barrier");
    assert!(cut_whole(true, true));
    assert!(!cut_whole(false, false), "anything else may be cut");
}

/// Lone halves are lone only where they fit one piece of a dispatch chain or are cut as lone
/// halves: larger ones that are not cut – never with the group's shared state, which a chain's
/// cuts carry for halves in step (`whole`) – are sent back for the split form and its chain.
#[cfg(test)]
#[test]
fn lone_halves_larger_than_a_piece_and_not_cut_are_sent_back() {
    let threads = [64, 1, 1];
    // every thread below 48 adds 1 to its word in 40 blocks the optimiser cannot merge
    let build = || {
        let cs = CsInterface { threads, ..Default::default() };
        let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new_with_slot(&[], &Default::default(), options, &Entry::Compute(cs), 1, true, false);
        let (tid, _) = lw.setup_lanes_compute(threads, false);
        let offset = lw.shlc(tid, 2);
        let mem = lw.mems[0];
        for _ in 0..40 {
            let (update, join) = (lw.s.m.new_block(), lw.s.m.new_block());
            let taken = lw.cmpc(Pred::ULt, tid, 48);
            lw.s.m.cond_br(taken, update, join);
            lw.s.m.set_block(update);
            let old = lw.s.raw_load(mem, offset, 1)[0];
            let new = lw.addc(old, 1);
            lw.s.raw_store(mem, offset, &[new]);
            lw.s.m.br(join);
            lw.s.m.set_block(join);
        }
        lw.s.m.ret();
        (lw, tid)
    };
    let (lw, tid) = build();
    assert!(lw.lone);
    assert!(lw.finish_cut(threads, 32, 64, Some(tid), true).unwrap().is_none(), "never cut, larger than a piece");
    // (what follows makes a container, which is validated: DXC)
    let (lw, tid) = build();
    let cut = lw.finish_cut(threads, 32, 64, Some(tid), false).unwrap().expect("cut as lone halves");
    assert!(cut.dispatch_chain.is_some_and(|c| c.pieces.len() >= 2));
    let (lw, tid) = build();
    let whole = lw.finish_cut(threads, 32, 1 << 20, Some(tid), true).unwrap().expect("one piece holds it");
    assert!(whole.dispatch_chain.is_none());
}

/// A compute program cut into a dispatch chain applies the thread limits (`compute_gate`) once,
/// in its first piece: a lane past one leaves there with the continuation tag 0, which the later
/// pieces take to their end, and EXEC reaches them as any other value. Each thread adds to its
/// word in 40 blocks the optimiser cannot merge, then stores EXEC's count after them.
#[cfg(test)]
#[test]
fn a_dispatch_chain_leaves_the_lanes_past_a_thread_limit_out() {
    use crate::gpu::recomp::{runner, IO_THREAD_LIMIT};
    let threads = [32, 1, 1];
    let cs = CsInterface { threads, user_sgprs: 2, tgid: [true, false, false], tg_size: false, tid_components: 1 };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs.clone()));
    let (tid, gtid) = lw.setup_lanes_compute(threads, false);
    let st = compute_init(&mut lw, &cs, tid, gtid);
    let gate = lw.block(Some(1));
    lw.edge(Block(0), gate);
    lw.s.m.set_block(gate);
    let runs = compute_gate(&mut lw, &st, true);
    let exec = lw.rd(126);
    let count = lw.s.bit_count(super::ops::BitCount::Countbits, exec);
    let (body, out) = (lw.s.m.new_block(), lw.s.m.new_block());
    lw.s.m.cond_br(runs, body, out);
    lw.s.m.set_block(out);
    lw.s.m.ret();
    lw.s.m.set_block(body);
    let group = lw.s.group_id(0);
    let k = lw.c(32);
    let first = lw.mul(group, k);
    let index = lw.add(first, tid);
    let offset = lw.shlc(index, 2);
    let mem = lw.mems[0];
    for _ in 0..40 {
        let (update, join) = (lw.s.m.new_block(), lw.s.m.new_block());
        let taken = lw.cmpc(Pred::ULt, tid, 32);
        lw.s.m.cond_br(taken, update, join);
        lw.s.m.set_block(update);
        let old = lw.s.raw_load(mem, offset, 1)[0];
        let new = lw.addc(old, 1);
        lw.s.raw_store(mem, offset, &[new]);
        lw.s.m.br(join);
        lw.s.m.set_block(join);
    }
    let at = lw.addc(offset, 4 * 32 * 4);
    lw.s.raw_store(mem, at, &[count]);
    lw.s.m.ret();
    lw.s.m.set_block(Block(0));
    lw.s.m.br(gate);
    lw.s.m.optimize();
    let chain = lw.s.split_compute(threads, None, 64).expect("a chain of pieces");
    assert!(chain.pieces.len() >= 2);
    // the limits are read once, by the first piece
    let load = format!("i32 {}, i32 undef, i8 7, i32 4)", IO_THREAD_LIMIT[0] * 4);
    for (i, piece) in chain.pieces.iter().enumerate() {
        super::validate::validate(piece).unwrap_or_else(|e| panic!("piece {i}: {e}"));
        let Ok(dis) = super::validate::disassemble(piece) else {
            return runner::skip_test("no DXC");
        };
        assert_eq!(dis.matches(&load).count(), (i == 0) as usize, "piece {i}\n{dis}");
    }
    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32 GPU");
    }
    // 4 groups: 128 counters, then 128 counts
    for l in [3 * 32 + 9, 0] {
        let mut io = vec![0u32; 128];
        io[IO_THREAD_LIMIT[0]] = l;
        let (mem, _) = runner::dispatch_split_samples(&chain, [4, 1, 1], &io, &[7u32; 256], u64::MAX, 1, false).unwrap();
        let l = if l == 0 { 128 } else { l };
        for t in 0..128u32 {
            let ran = t < l;
            assert_eq!(mem[t as usize], if ran { 47 } else { 7 }, "limit {l}: thread {t}");
            let n = (l.saturating_sub(t / 32 * 32)).min(32);
            assert_eq!(mem[128 + t as usize], if ran { n } else { 7 }, "limit {l}: thread {t}'s EXEC");
        }
    }
}

/// The kernel's epilogue: SGPRs and SCC from lane 0, every touched VGPR per lane.
fn store_registers(lw: &mut Lw, res: super::shader::RawUav) {
    let touched: Vec<u32> = lw.init.touched.iter().copied().collect();
    let mut sg: BTreeSet<u32> = touched.iter().copied().filter(|&v| v < VAR_VGPR && v != VAR_SCC).collect();
    sg.extend([106, 107, 124, 126, 127]);
    let vg: Vec<u32> = touched.iter().copied().filter(|&v| (VAR_VGPR..VAR_BUDGET).contains(&v)).collect();
    let svals: Vec<(u32, Value)> = sg.iter().map(|&r| (r, lw.rd(r))).collect();
    let scc = lw.rd(VAR_SCC);
    let vvals: Vec<(u32, Value)> = vg.iter().map(|&r| (r - VAR_VGPR, lw.rd(r))).collect();
    let lane = lw.lane;
    let first = lw.cmpc(Pred::Eq, lane, 0);
    let _ = lw.guarded(first, &mut |lw| {
        for &(r, v) in &svals {
            let off = lw.c(r * 4);
            lw.s.raw_store(res, off, &[v]);
        }
        let off = lw.c((KERNEL_SCC_SLOT * 4) as u32);
        lw.s.raw_store(res, off, &[scc]);
        Ok(())
    });
    let base = lw.init.vgpr_base.expect("vgpr base");
    for (r, v) in vvals {
        let k = lw.c(r * 4);
        let off = lw.add(base, k);
        lw.s.raw_store(res, off, &[v]);
    }
}

/// What the compute entry leaves to the block after the entry block (`compute_gate`).
pub struct ComputeStart {
    /// this group runs (not past a folded dispatch's count)
    pub runs: Value,
    /// this lane's thread is below every thread limit of the dispatch (`IO_THREAD_LIMIT`)
    pub inside: Value,
    /// split form: the other half's lanes inside the limits
    pub partner_lanes: Option<Value>,
}

/// The dispatch's thread limits (`recomp::IO_THREAD_LIMIT`, in one load), each less 1: the last
/// thread of an axis that runs. A count of 0 (no limit) wraps around and passes every thread.
pub fn thread_limits(lw: &mut Lw) -> [Value; 3] {
    let io = lw.init.io.expect("the I/O buffer");
    let o = lw.c((crate::gpu::recomp::IO_THREAD_LIMIT[0] * 4) as u32);
    let l = lw.s.raw_load(io, o, 0b111);
    [0, 1, 2].map(|k| lw.addc(l[k], u32::MAX))
}

/// Whether the thread `coords` of the group (x, y, z) is inside the thread limits `last`
/// (`thread_limits`): along each axis the console's group (`groups`, unfolded) times the group
/// size plus its coordinate is at most the last thread that runs.
pub fn inside_limits(lw: &mut Lw, threads: [u32; 3], groups: [Value; 3], last: [Value; 3], coords: [Value; 3]) -> Value {
    let mut inside = lw.b(true);
    for k in 0..3 {
        let n = lw.c(threads[k]);
        let t = lw.mul(groups[k], n);
        let t = lw.add(t, coords[k]);
        let ok = lw.cmp(Pred::ULe, t, last[k]);
        inside = lw.land(inside, ok);
    }
    inside
}

/// Split form: the other half's word of its threads inside the thread limits, from this half
/// alone (an exchange would meet the other half while its lanes are still all there, and count
/// them): lane j of this half tests the other half's j-th thread – in rounds of `r` lanes when
/// this half may have only `r` (a group's last console wave's upper half of 32 + `r` threads)
/// and the other half 32. `tid`: this lane's console thread in the group.
pub fn partner_word(lw: &mut Lw, threads: [u32; 3], groups: [Value; 3], last: [Value; 3], tid: Value) -> Value {
    let [x, y, _] = threads;
    let total: u32 = threads.iter().product();
    let r = match total % 64 {
        m if m > 32 => m - 32,
        _ => 32,
    };
    // the other half's first thread and its count (`Lw::xn`)
    let other = lw.andc(tid, !31);
    let k32 = lw.c(32);
    let other = lw.xor(other, k32);
    let (xn, lane) = (lw.xn, lw.lane31);
    let mut word = lw.c(0);
    for round in 0..32u32.div_ceil(r) {
        let i = lw.addc(lane, round * r);
        let t = lw.add(other, i);
        let (kx, kxy, ky) = (lw.c(x), lw.c(x * y), lw.c(y));
        let cx = lw.bin(super::module::BinOp::URem, t, kx);
        let q = lw.bin(super::module::BinOp::UDiv, t, kx);
        let cy = lw.bin(super::module::BinOp::URem, q, ky);
        let cz = lw.bin(super::module::BinOp::UDiv, t, kxy);
        let inside = inside_limits(lw, threads, groups, last, [cx, cy, cz]);
        let there = lw.cmp(Pred::ULt, i, xn);
        let bit = lw.land(inside, there);
        let w = lw.s.wave_ballot(bit)[0];
        let w = lw.shlc(w, round * r);
        word = lw.or(word, w);
    }
    word
}

/// The compute entry's fixed registers (the HLSL compute mode's prologue): group ids
/// after the user SGPRs, TG_SIZE, SCC = 0, EXEC = the wave's threads below the dispatch's thread
/// limits (`thread_limits`), v0..v2 = thread id. Returns whether this group runs: a dispatch
/// folded into Y (`recomp::IO_GROUP_LIMIT` in `io` not 0, the console's group count in X) takes
/// its group in X from both ids, and the groups past that count do not run; and which lanes are
/// inside the thread limits (`compute_gate` leaves the others out).
pub fn compute_init(lw: &mut Lw, cs: &CsInterface, tid: Value, gtid: [Value; 3]) -> ComputeStart {
    let io = lw.init.io.expect("the I/O buffer");
    let o = lw.c((crate::gpu::recomp::IO_GROUP_LIMIT * 4) as u32);
    let limit = lw.s.raw_load(io, o, 1)[0];
    let (gx, gy) = (lw.s.group_id(0), lw.s.group_id(1));
    let k = lw.c(crate::gpu::recomp::FOLD_X);
    let rows = lw.mul(gy, k);
    let flat = lw.add(gx, rows);
    let folded = lw.cmpc(Pred::Ne, limit, 0);
    let zero = lw.c(0);
    let ids = [lw.sel(folded, flat, gx), lw.sel(folded, zero, gy)];
    let inside = lw.cmp(Pred::ULt, flat, limit);
    let t = lw.b(true);
    let runs = lw.sel(folded, inside, t);
    let groups = [ids[0], ids[1], lw.s.group_id(2)];
    let last = thread_limits(lw);
    let inside = inside_limits(lw, cs.threads, groups, last, gtid);
    let mut sgpr = HashMap::new();
    let mut next = cs.user_sgprs;
    for k in 0..3 {
        if cs.tgid[k] {
            let g = if k < 2 { ids[k] } else { lw.s.group_id(2) };
            sgpr.insert(next, g);
            next += 1;
        }
    }
    let lanes: u32 = if lw.wave64 { 64 } else { 32 };
    let total: u32 = cs.threads.iter().product();
    if cs.tg_size {
        // the group's wave count (a partial last wave counts) | (gi / lanes) << 6
        let w = lw.c(total.div_ceil(lanes));
        let l = lw.c(lanes);
        let i = lw.bin(super::module::BinOp::UDiv, tid, l);
        let i = lw.shlc(i, 6);
        let v = lw.or(w, i);
        sgpr.insert(next, v);
    }
    let zero = lw.c(0);
    sgpr.insert(VAR_SCC, zero);
    let (lo, hi) = entry_exec(lw, total, tid);
    // the wave's threads inside the thread limits: this hardware wave's ballot (all its lanes
    // are here yet), in the split form this half's word and the other half's (`partner_word`)
    let w = lw.s.wave_ballot(inside);
    let (lo, hi, partner_lanes) = if lw.lone {
        // a lone half: its own lanes only (0 for the other half's, as in every ballot: an
        // `exec &= ~done` loop ends when its own lanes are done)
        let z = lw.c(0);
        let up = lw.upper;
        (lw.sel(up, z, w[0]), lw.sel(up, w[0], z), Some(z))
    } else if lw.apart {
        (w[0], zero, Some(zero))
    } else if lw.split {
        let partner = partner_word(lw, cs.threads, groups, last, tid);
        let n = lw.s.bit_count(super::ops::BitCount::Countbits, partner);
        let up = lw.upper;
        (lw.sel(up, partner, w[0]), lw.sel(up, w[0], partner), Some(n))
    } else if lw.wave64 {
        (lw.and(lo, w[0]), lw.and(hi, w[1]), None)
    } else {
        (lw.and(lo, w[0]), hi, None)
    };
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let mut vgpr = HashMap::new();
    for (k, &g) in gtid.iter().enumerate() {
        if k == 0 || cs.tid_components as usize > k {
            vgpr.insert(k as u32, g);
        }
    }
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    ComputeStart { runs, inside, partner_lanes }
}

/// The block after a compute entry's: with `leave` the lanes outside the thread limits go there
/// (the caller branches on the returned condition): they take part in nothing after, as threads
/// the console never started – no memory, no LDS, no ballot, no lane read. EXEC is then the
/// running lanes' bits: every running lane has its bit set (`Lw::live_exec`: the lane bit needs
/// no test, the program's vector writes no guard where they had none before), and a split
/// half meets the other one counting the lanes that run there (`Lw::xn`). Without `leave` (a
/// program with a group barrier, which a lane that left would not reach) they run on with their
/// EXEC bits clear. Returns whether this lane goes on into the program.
pub fn compute_gate(lw: &mut Lw, st: &ComputeStart, leave: bool) -> Value {
    if !leave {
        return st.runs;
    }
    if let Some(n) = st.partner_lanes {
        lw.xn = n;
    }
    let lo = lw.rd(126);
    let hi = if lw.wave64 { lw.rd(127) } else { lw.c(0) };
    lw.live_exec = Some((lo, hi));
    lw.land(st.runs, st.inside)
}

/// A compute program's count of passes for each entry of a loop (the HLSL compute mode's
/// `xcl_cap`): the dispatch's share for a group (`IO_LOOP_BUDGET`, loaded once in the entry
/// block; 0 = not known: the lane's `guard`, `LOOP_BUDGET` by default) among its `threads`,
/// between `DISPATCH_LOOP_PASSES_MIN` and `guard`.
fn dispatch_loop_cap(lw: &mut Lw, threads: u32, guard: u32) -> Value {
    use crate::gpu::recomp::{DISPATCH_LOOP_PASSES_MIN, IO_LOOP_BUDGET};
    let cur = lw.cur();
    let before = lw.s.m.set_insert_before_term(true);
    lw.s.m.set_block(lw.init.entry);
    let io = lw.init.io.expect("io");
    let off = lw.c(IO_LOOP_BUDGET as u32 * 4);
    let share = lw.s.raw_load(io, off, 1)[0];
    let k = lw.c(threads.max(1));
    let each = lw.bin(super::module::BinOp::UDiv, share, k);
    let lo = lw.c(DISPATCH_LOOP_PASSES_MIN);
    let each = lw.umax(each, lo);
    let hi = lw.c(guard);
    let each = lw.umin(each, hi);
    let unknown = lw.cmpc(Pred::Eq, share, 0);
    let cap = lw.sel(unknown, hi, each);
    lw.s.m.set_block(cur);
    lw.s.m.set_insert_before_term(before);
    cap
}

/// A compute lane's whole loop budget (`VAR_BUDGET`'s first value): `LOOP_SHARE_ENTRIES`
/// entries of `cap` (the dispatch's share, `dispatch_loop_cap`), at most `guard`. Made in the
/// entry block; the same in every lane of the dispatch.
fn share_budget(lw: &mut Lw, cap: Value, guard: u32) -> Value {
    let cur = lw.cur();
    let before = lw.s.m.set_insert_before_term(true);
    lw.s.m.set_block(lw.init.entry);
    // past guard / LOOP_SHARE_ENTRIES the product would pass `guard` (and might wrap): `guard`
    let most = lw.c(guard / LOOP_SHARE_ENTRIES);
    let over = lw.cmp(Pred::UGt, cap, most);
    let k = lw.c(LOOP_SHARE_ENTRIES);
    let total = lw.mul(cap, k);
    let hi = lw.c(guard);
    let budget = lw.sel(over, hi, total);
    lw.s.m.set_block(cur);
    lw.s.m.set_insert_before_term(before);
    budget
}

/// Sets every loop's count of passes to `cap` in the entry block. Returns the loops directly
/// inside each loop (`cfg::loop_parents`), whose counts that loop's head sets back to `cap`.
/// `cap` for each loop head of `cfg` (its entry's passes, written in the entry block; with
/// `XCL_POLL_PASSES`, a loop that only polls, `recomp::poll_loop_heads`, at most `IO_POLL_PASSES`
/// when that is set), and the loops directly inside each loop, whose passes its head starts afresh.
fn loop_passes(lw: &mut Lw, cfg: &Cfg, cap: Value) -> (BTreeMap<usize, Value>, BTreeMap<usize, Vec<usize>>) {
    let cur = lw.cur();
    let before = lw.s.m.set_insert_before_term(true);
    lw.s.m.set_block(lw.init.entry);
    // (`XCL_POLL_PASSES` off: no loop is one)
    let polls = if crate::gpu::recomp::emit::poll_passes() != 0 { crate::gpu::recomp::poll_loop_heads(&cfg.insts) } else { Default::default() };
    let mut pcap = None;
    let mut caps = BTreeMap::new();
    let mut inside: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (h, around) in super::cfg::loop_parents(cfg) {
        let c = if polls.contains(&cfg.blocks[h].pc) {
            *pcap.get_or_insert_with(|| {
                // (`XCL_POLL_PASSES`: 0 = no such cap)
                let io = lw.init.io.expect("io");
                let off = lw.c(crate::gpu::recomp::IO_POLL_PASSES as u32 * 4);
                let p = lw.s.raw_load(io, off, 1)[0];
                let unset = lw.cmpc(Pred::Eq, p, 0);
                let low = lw.umin(cap, p);
                lw.sel(unset, cap, low)
            })
        } else {
            cap
        };
        caps.insert(h, c);
        lw.wr(VAR_LOOP_PASSES + h as u32, c);
        if let Some(p) = around {
            inside.entry(p).or_default().push(h);
        }
    }
    lw.s.m.set_block(cur);
    lw.s.m.set_insert_before_term(before);
    (caps, inside)
}

/// The mesh entry's registers (the HLSL mesh mode's prologue): SGPRs from `io` with the
/// wave index in s3[27:24], SCC 0, EXEC = the wave's threads, v5 = group · threads + slot,
/// other VGPRs 0; and the record slots.
pub fn mesh_init(lw: &mut Lw, ms: &MsInterface, tid: Value, io: super::shader::RawUav) {
    let lanes: u32 = if lw.wave64 { 64 } else { 32 };
    let l = lw.c(lanes);
    let wave = lw.bin(super::module::BinOp::UDiv, tid, l);
    let lane = lw.lane;
    let base = lw.mul(wave, l);
    let slot = lw.add(base, lane);
    let gid = lw.s.group_id(0);
    let kr = lw.c(ms.record_dwords() as u32);
    let rec = lw.mul(gid, kr);
    let kv = lw.c(ms.vert_dwords() as u32);
    let sv = lw.mul(slot, kv);
    let vtx = lw.addc(rec, MESH_HEADER as u32);
    let vtx = lw.add(vtx, sv);
    let prm = lw.addc(rec, (MESH_HEADER + ms.max_vertices as usize * ms.vert_dwords()) as u32);
    let prm = lw.add(prm, slot);
    // A record has room for `max_vertices` vertices and `max_primitives` primitives; a thread
    // past either exports nothing (the console's hardware drops an export past what the program
    // asked room for). `res` is a root UAV: nothing bounds a store there, and one past the last
    // record of the buffer is a store to an unmapped address (a retail title's first frames
    // with mesh programs lost the device to a shader's access to unmapped memory).
    let vok = lw.cmpc(Pred::ULt, slot, ms.max_vertices);
    let pok = lw.cmpc(Pred::ULt, slot, ms.max_primitives);
    let zero = lw.c(0);
    let mut sgpr = HashMap::new();
    let o3 = lw.c(12);
    let s3 = lw.s.raw_load(io, o3, 1)[0];
    let s3 = lw.andc(s3, 0xF0FF_FFFF);
    let w24 = lw.shlc(wave, 24);
    let s3 = lw.or(s3, w24);
    sgpr.insert(3, s3);
    sgpr.insert(VAR_SCC, zero);
    let (lo, hi) = entry_exec(lw, ms.threads, tid);
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let kt = lw.c(ms.threads);
    let group_base_offset = lw.c((crate::gpu::recomp::IO_MESH_GROUP_BASE * 4) as u32);
    let group_base = lw.s.raw_load(io, group_base_offset, 1)[0];
    let console_gid = lw.add(gid, group_base);
    let g = lw.mul(console_gid, kt);
    let v5 = lw.add(g, slot);
    let mut vgpr = HashMap::new();
    vgpr.insert(5, v5);
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    lw.mesh = Some(super::lower::MeshCtx { rec, vtx, prm, vok, pok, outputs: ms.outputs.clone(), target: super::lower::MeshTarget::Uav });
}

/// EXEC at entry: the console wave's threads (static per wave in the split form: no
/// exchange); a constant when every wave of the group is full, so vector writes need no
/// lane guard.
fn entry_exec(lw: &mut Lw, total: u32, tid: Value) -> (Value, Value) {
    let zero = lw.c(0);
    let wave_threads: u32 = if lw.wave64 { 64 } else { 32 };
    let (lo, hi) = if total % wave_threads == 0 {
        let all = lw.c(u32::MAX);
        (all, if lw.wave64 { all } else { zero })
    } else if lw.split {
        let base = lw.andc(tid, !63);
        let t = lw.c(total);
        let n = lw.sub(t, base);
        let k64 = lw.c(64);
        let n = lw.umin(n, k64);
        let all = lw.c(u32::MAX);
        let one = lw.c(1);
        let n31 = lw.andc(n, 31);
        let part = lw.bin(super::module::BinOp::Shl, one, n31);
        let part = lw.sub(part, one);
        let ge32 = lw.cmpc(Pred::UGe, n, 32);
        let lo = lw.sel(ge32, all, part);
        let k32 = lw.c(32);
        let nh = lw.sub(n, k32);
        let nh31 = lw.andc(nh, 31);
        let parth = lw.bin(super::module::BinOp::Shl, one, nh31);
        let parth = lw.sub(parth, one);
        let ge64 = lw.cmpc(Pred::UGe, n, 64);
        let gt32 = lw.cmpc(Pred::UGt, n, 32);
        let hi = lw.sel(gt32, parth, zero);
        let hi = lw.sel(ge64, all, hi);
        (lo, hi)
    } else {
        let t = lw.s.m.i1c(true);
        let w = lw.s.wave_ballot(t);
        // HLSL ballot(): (m.x, m.y) — the second word is 0 in a 32-lane wave
        (w[0], if lw.wave64 { w[1] } else { zero })
    };
    if lw.lone {
        // a lone half: 0 for the other half's lanes, as in every ballot
        let up = lw.upper;
        return (lw.sel(up, zero, lo), lw.sel(up, hi, zero));
    }
    (lo, hi)
}

/// The geometry entry's registers (the HLSL geometry mode's prologue): the group's
/// primitives from `io`, s2 = the GS output area, s3 = ES vertices | GS primitives << 8,
/// SCC 0, EXEC = every lane; v0 / v1 = LDS offsets of each GS lane's triangle vertices,
/// v2 = primitive id, v5 = vertex id, the fetch shader's VGPRs from the pre-fetched
/// vertices; and the GS state (`lower_geom`).
fn geom_init(lw: &mut Lw, g: &GsInterface, _tid: Value, io: super::shader::RawUav, used: &BTreeSet<u64>) {
    use crate::gpu::recomp::{fetched_registers, GS_PRIMS_PER_GROUP, IO_GS_PRIMS, IO_GS_VERTICES};
    let pg = GS_PRIMS_PER_GROUP;
    let rec_i = g.record();
    let o = lw.c((IO_GS_PRIMS * 4) as u32);
    let total = lw.s.raw_load(io, o, 1)[0];
    let o = lw.c((IO_GS_VERTICES * 4) as u32);
    let vin = lw.s.raw_load(io, o, 1)[0];
    let gid = lw.s.group_id(0);
    let kp = lw.c(pg);
    let p0 = lw.mul(gid, kp);
    let more = lw.cmp(Pred::UGt, total, p0);
    let left = lw.sub(total, p0);
    let left = lw.umin(left, kp);
    let zero = lw.c(0);
    let np = lw.sel(more, left, zero);
    let k3 = lw.c(3);
    let nv = lw.mul(np, k3);
    let kr = lw.c(rec_i.record_dwords() as u32);
    let rec = lw.mul(gid, kr);
    let mut sgpr = HashMap::new();
    let s2 = lw.c(g.es_ring_bytes());
    sgpr.insert(2, s2);
    let np8 = lw.shlc(np, 8);
    let s3 = lw.or(nv, np8);
    sgpr.insert(3, s3);
    sgpr.insert(VAR_SCC, zero);
    if lw.split && g.gs_start == Some(0) {
        // the GS alone runs in the lower hardware wave only: no partner half
        lw.partner = Partner::Missing;
        lw.xn = zero;
    }
    let t = lw.b(true);
    let (lo, hi) = lw.ballot(t);
    sgpr.insert(126, lo);
    sgpr.insert(127, hi);
    let lane = lw.lane;
    let item = g.es_item_bytes() / 4;
    let in_np = lw.cmp(Pred::ULt, lane, np);
    let l3 = lw.mul(lane, k3);
    let ki = lw.c(item);
    let a0 = lw.mul(l3, ki);
    let l31 = lw.addc(l3, 1);
    let a1 = lw.mul(l31, ki);
    let a1 = lw.shlc(a1, 16);
    let v0 = lw.or(a0, a1);
    let v0 = lw.sel(in_np, v0, zero);
    let l32 = lw.addc(l3, 2);
    let v1 = lw.mul(l32, ki);
    let v1 = lw.sel(in_np, v1, zero);
    let v2 = lw.add(p0, lane);
    let p03 = lw.mul(p0, k3);
    let v5 = lw.add(p03, lane);
    let mut vgpr = HashMap::new();
    vgpr.insert(0, v0);
    vgpr.insert(1, v1);
    vgpr.insert(2, v2);
    vgpr.insert(5, v5);
    let nreg = g.input_registers();
    let fetched = fetched_registers(&g.es_inputs);
    let in_nv = lw.cmp(Pred::ULt, lane, nv);
    let mut mem = None;
    for &v in used.iter().filter(|&&v| (9..256).contains(&v)) {
        let k = ((v - 9) / 4) as usize;
        if k >= fetched.len() || fetched[k] >= nreg {
            continue;
        }
        let mem = *mem.get_or_insert_with(|| match lw.heap_mem {
            Some(coherent) => {
                let idx = lw.c(crate::gpu::recomp::MEM_HEAP_BASE);
                lw.s.heap_raw_buffer_uav(idx, coherent)
            }
            None => lw.mems[0],
        });
        let (r, c) = (fetched[k], ((v - 9) % 4) as u32);
        // mem.Load(vin + ((p0 * 3 + lane) * nreg + r) * 16 + 4c), 0 past the group's vertices
        let kn = lw.c(nreg);
        let x = lw.mul(v5, kn);
        let x = lw.addc(x, r);
        let x = lw.shlc(x, 4);
        let x = lw.add(vin, x);
        let x = lw.addc(x, 4 * c);
        let val = lw.s.raw_load(mem, x, 1)[0];
        let val = lw.sel(in_nv, val, zero);
        vgpr.insert(v as u32, val);
    }
    lw.init.compute = Some(ComputeInit { sgpr, vgpr, zero });
    let maxt = g.max_vertex_count.saturating_sub(2).max(1);
    let i32 = lw.s.m.i32();
    let arr = lw.s.m.array(maxt as u64, i32);
    let tri = lw.s.m.alloca(arr, 4);
    let (emitted, strip, ntri, base) = (lw.tmp_var(), lw.tmp_var(), lw.tmp_var(), lw.tmp_var());
    for v in [emitted, strip, ntri] {
        lw.wr(v, zero);
    }
    let none = lw.c(u32::MAX);
    lw.wr(base, none);
    lw.geom = Some(super::lower_geom::GeomCtx { g: g.clone(), emitted, strip, ntri, base, tri, maxt, rec });
}

#[cfg(test)]
#[test]
fn gpu_compact_slots_use_the_dispatch_prologues_exec_mask() {
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{runner, IO_THREAD_LIMIT};

    if runner::wave32_supported() != Ok(true) {
        return runner::skip_test("no wave32");
    }
    // Each active lane stores its id in mem[id]. The execution mask itself
    // is the ALU/store predicate, so a stale full mask overwrites sentinels.
    let mut code = Vec::new();
    for (name, enc, fields) in [
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 256)][..]),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 0), ("SRC0", 130), ("VSRC1", 0)]),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 128)]),
        ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 0), ("DATA", 2), ("SADDR", 0x7D)]),
        ("S_ENDPGM", "ENC_SOPP", &[]),
    ] {
        code.extend(encode(name, enc, fields, None).unwrap());
    }
    let cs = CsInterface { threads: [32, 1, 1], user_sgprs: 0, tgid: [false; 3], tg_size: false, tid_components: 1 };
    let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
    let kernel = translate_entry(&code, options, Entry::Compute(cs), Some(true), None).unwrap();
    let initial = [0xa5a5_5a5a; 32];
    for (limit, active) in [(0, 32), (17, 17)] {
        let mut io = [0; 128];
        io[IO_THREAD_LIMIT[0]] = limit;
        let got = runner::dispatch(&kernel.dxil, [1, 1, 1], &io, &initial).unwrap();
        let mut expected = initial;
        for (lane, word) in expected[..active].iter_mut().enumerate() {
            *word = lane as u32;
        }
        assert_eq!(&got[..initial.len()], &expected, "DispatchX thread limit {limit}");
    }
}

//! What XCL does when a call into the graphics driver does not return or the driver reports an
//! error, and what it was doing when that began.
//!
//! A retail title's world ended twice in a driver error whose cause the log did not hold: the
//! process was killed from outside seconds after the driver's first event, before the device was
//! reported removed, and the second time it then hung half-terminated in the driver for five
//! minutes with the desktop behind it. Three things, all cheap enough to be always on:
//!
//! - a ring of the last draws and dispatches (pipeline, kind, size, frame), written when one is
//!   recorded on a list (an index and two stores) and read only for a report: which programs the
//!   title recorded last (not necessarily submitted, and a list submitted again is not in it twice);
//! - a thread (`xcl-gpu-watch`) that looks for a removed device ten times a second (a title
//!   whose threads all wait submits nothing and would never notice), and times the calls into
//!   the driver that return at once on a working system: an ExecuteCommandLists or a Present that
//!   has not returned after `XCL_GPU_STALL_MS` (2 000) is logged with the ring, again every 5 s
//!   while it lasts, and when it returns. Nothing is held for it: a call that waits for GPU work
//!   another submit brings would wait for ever. A call that took a quarter of a second and
//!   returned is logged too (video memory being paged shows there first);
//! - `XCL_STOP_FILE=<path>`, read by a thread of its own (`xcl-stop-file`) that calls nothing in
//!   the driver: when that file has content the title ends itself in order (`real::end_title`:
//!   its threads suspended, its fences signalled, the queues drained) – a process killed from
//!   outside with GPU work in flight can hang in the driver. A file that begins with `fault` (the
//!   driver reported an error) first gives the driver its time-out to say whether the device is
//!   removed, with the title's command lists held meanwhile; the watch thread's poll then writes
//!   the reason and DRED's report and ends the process.
//!
//! `XCL_GPU_WATCH=0`: no watch thread (the ring is still written, the stop file still read).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------------------
// the ring
// ---------------------------------------------------------------------------------------

/// draws and dispatches kept (about two frames of a retail title's world)
const RING: usize = 1 << 14;

static AT: AtomicUsize = AtomicUsize::new(0);
static RING_PSO: [AtomicUsize; RING] = [const { AtomicUsize::new(0) }; RING];
/// frame (28 bits) << 36 | work (32 bits) << 4 | kind
static RING_INFO: [AtomicU64; RING] = [const { AtomicU64::new(0) }; RING];

/// Mesh draw kinds in the ring, after the legacy `gpu_profile::Kind` values (4 bits).
pub(super) const MESH: u8 = 6;
pub(super) const INDIRECT_MESH: u8 = 7;
/// a DispatchMesh with a PC pipeline (a translated pass-through one)
pub(super) const PC_MESH: u8 = 8;
pub(super) const NATIVE_MESH: u8 = 9;
pub(super) const INDIRECT_NATIVE_MESH: u8 = 10;

fn kind_name(kind: u8) -> &'static str {
    match kind {
        1 => "Dispatch",
        2 => "ExecuteIndirect (dispatches)",
        3 => "draw",
        4 => "ExecuteIndirect (draws)",
        5 => "ExecuteIndirect with a PC pipeline",
        MESH => "DispatchMesh in two passes",
        INDIRECT_MESH => "ExecuteIndirect (DispatchMesh) in two passes",
        PC_MESH => "DispatchMesh",
        NATIVE_MESH => "native DispatchMesh",
        INDIRECT_NATIVE_MESH => "native ExecuteIndirect (DispatchMesh)",
        _ => "?",
    }
}

fn dispatches(kind: u8) -> bool {
    kind == 1 || kind == 2
}

/// the product of a size's parts that are not 0 (a dispatch's groups, a draw's vertices x
/// instances, an ExecuteIndirect's largest count), at most `u32::MAX`
fn work_of(size: [u32; 3]) -> u32 {
    size.iter().filter(|&&d| d != 0).fold(1u64, |a, &d| a.saturating_mul(d as u64)).min(u32::MAX as u64) as u32
}

fn pack(kind: u8, work: u32, frame: u64) -> u64 {
    (frame & 0x0FFF_FFFF) << 36 | (work as u64) << 4 | (kind & 15) as u64
}

fn unpack(info: u64) -> (u8, u32, u32) {
    ((info & 15) as u8, (info >> 4) as u32, (info >> 36) as u32)
}

/// A draw or dispatch with pipeline `pso` (the title's handle) is recorded on a list.
pub(super) fn note(pso: usize, kind: u8, size: [u32; 3]) {
    let i = AT.fetch_add(1, Ordering::Relaxed) & (RING - 1);
    RING_PSO[i].store(pso, Ordering::Relaxed);
    RING_INFO[i].store(pack(kind, work_of(size), super::present::activity().0), Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    pso: usize,
    kind: u8,
    work: u32,
    frame: u32,
}

/// the ring, oldest first (entries never written left out)
fn snapshot() -> Vec<Entry> {
    let at = AT.load(Ordering::Relaxed);
    let n = at.min(RING);
    (at - n..at)
        .map(|k| {
            let i = k & (RING - 1);
            let (kind, work, frame) = unpack(RING_INFO[i].load(Ordering::Relaxed));
            Entry { pso: RING_PSO[i].load(Ordering::Relaxed), kind, work, frame }
        })
        .filter(|e| e.kind != 0)
        .collect()
}

/// The lines of a report of `entries` (oldest first): the dispatching pipelines by the groups
/// they were given, the drawing ones by their calls, and the last ones in order. `name`: what is
/// known of a pipeline.
fn summarise(entries: &[Entry], name: impl Fn(usize) -> String) -> Vec<String> {
    if entries.is_empty() {
        return vec!["recorded last: no draw or dispatch recorded yet".into()];
    }
    // (pipeline, kind) → calls, work in all, largest, last frame
    let mut by: std::collections::HashMap<(usize, u8), (u64, u64, u32, u32)> = std::collections::HashMap::new();
    for e in entries {
        let s = by.entry((e.pso, e.kind)).or_default();
        s.0 += 1;
        s.1 += e.work as u64;
        s.2 = s.2.max(e.work);
        s.3 = e.frame;
    }
    let (first, last) = (entries[0].frame, entries[entries.len() - 1].frame);
    let mut lines = vec![format!("recorded last: the last {} draws and dispatches (frames {first} to {last}), {} pipelines", entries.len(), by.len())];
    let mut all: Vec<((usize, u8), (u64, u64, u32, u32))> = by.into_iter().collect();
    // dispatches by the groups given (a program that runs long runs on every one of them),
    // then draws by calls; ties by address, for a stable order
    all.sort_by(|a, b| {
        dispatches(b.0 .1)
            .cmp(&dispatches(a.0 .1))
            .then(if dispatches(a.0 .1) { b.1 .1.cmp(&a.1 .1) } else { b.1 .0.cmp(&a.1 .0) })
            .then(a.0.cmp(&b.0))
    });
    let (mut shown_dispatch, mut shown_draw) = (0, 0);
    for ((pso, kind), (calls, work, largest, frame)) in &all {
        let shown = if dispatches(*kind) { &mut shown_dispatch } else { &mut shown_draw };
        *shown += 1;
        if *shown > if dispatches(*kind) { 24 } else { 12 } {
            continue;
        }
        lines.push(format!("recorded last:   {} {pso:#x} ({}): {calls} calls, {work} in all, largest {largest}, last in frame {frame}", kind_name(*kind), name(*pso)));
    }
    let tail: Vec<String> = entries[entries.len().saturating_sub(24)..].iter().map(|e| format!("{} {:#x} {}", kind_name(e.kind), e.pso, e.work)).collect();
    lines.push(format!("recorded last: the last {} in order: {}", tail.len(), tail.join("; ")));
    lines
}

/// What is known of the pipeline behind the title's handle `pso`: its console shaders (no side
/// effects: a report must not start a pipeline build). Graphics pipelines are in `pso_shaders`
/// only while profiling, translated ones always in `gfx_shaders`; DRED's label names the others.
fn pipeline_name(pso: usize) -> String {
    let real = super::pso_async::peek(pso);
    if let Some((vs, ps)) = super::real::gfx_shaders(real) {
        return format!("vs {vs:016x} ps {ps:016x}");
    }
    match super::real::pso_shaders(real) {
        Some((cs, 0)) => format!("cs {cs:016x}"),
        Some((vs, ps)) => format!("vs {vs:016x} ps {ps:016x}"),
        None => super::dred::on().then(|| super::dred::label_of(real)).flatten().unwrap_or_else(|| "no console shader known".into()),
    }
}

/// The ring into the log (`why`: what happened), at most once a second.
pub(super) fn report(why: &str) {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if last != 0 && now.saturating_sub(last) < 1000 {
        return;
    }
    LAST.store(now, Ordering::Relaxed);
    report_entries(why, &snapshot());
}

fn report_entries(why: &str, entries: &[Entry]) {
    crate::xlog_error!("recorded last ({why}):");
    for line in summarise(entries, pipeline_name) {
        crate::xlog_error!("{line}");
    }
}

/// The device was removed with `code`: the ring into the log (whatever was logged in the last
/// second), what the GPU was on (`gpu_progress`), and the shaders it was running into the hang
/// fallback's file – all from one snapshot of the ring.
pub(super) fn removed(code: u32) {
    let entries = snapshot();
    report_entries("the device was removed", &entries);
    let running = super::gpu_progress::at_removal();
    remember_hang(code, &entries, &running);
}

// ---------------------------------------------------------------------------------------
// the shaders in flight at a hang (`XCL_HANG_FALLBACK`)
// ---------------------------------------------------------------------------------------

/// frames of the ring whose shaders count as in flight at a hang: the GPU runs a frame or two
/// behind the frame being recorded
const HANG_FRAMES: u32 = 2;

/// Removal reasons of work the GPU was doing: DXGI_ERROR_DEVICE_REMOVED (a page fault),
/// DEVICE_HUNG (TDR), DEVICE_RESET and DRIVER_INTERNAL_ERROR.
fn removal_by_gpu_work(code: u32) -> bool {
    matches!(code, 0x887A_0005 | 0x887A_0006 | 0x887A_0007 | 0x887A_0020)
}

/// The console shaders of `entries` (oldest first) in their last `frames` frames, most recent
/// first, each once, at most `max`: those `shaders` gives for a draw's or dispatch's pipeline
/// (`kind` says which). The ring is written without a lock, so its order is not strictly the
/// frames' order: a slot taken before the frame advanced can be written after it, and a slot
/// taken but not written yet still holds an entry from a ring ago. So the newest frame is the
/// largest of them (not the last entry's), and older entries are skipped, not the end of the scan.
fn recent_shaders(entries: &[Entry], frames: u32, max: usize, shaders: impl Fn(usize, u8) -> Vec<(&'static str, u64)>) -> Vec<(&'static str, u64)> {
    // (frames are counted in 28 bits; a frame up to half of that ahead is a newer one)
    const MASK: u32 = 0x0FFF_FFFF;
    let Some(mut newest) = entries.last().map(|e| e.frame) else { return Vec::new() };
    for e in entries {
        let ahead = e.frame.wrapping_sub(newest) & MASK;
        if ahead != 0 && ahead < MASK / 2 {
            newest = e.frame;
        }
    }
    let mut out: Vec<(&'static str, u64)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for e in entries.iter().rev() {
        if newest.wrapping_sub(e.frame) & MASK >= frames {
            continue;
        }
        if !seen.insert((e.pso, e.kind)) {
            continue;
        }
        for (kind, hash) in shaders(e.pso, e.kind) {
            if hash != 0 && !out.iter().any(|&(_, h)| h == hash) {
                out.push((kind, hash));
                if out.len() == max {
                    return out;
                }
            }
        }
    }
    out
}

/// Whether a hang's shaders are taken from the frames of the GPU's oldest unfinished submits
/// (`XCL_HANG_FROM_GPU=0`: from the ring's newest frames, as before). Read once.
fn from_gpu() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HANG_FROM_GPU").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_HANG_FROM_GPU {}: {}",
            if on { "on" } else { "off" },
            if on { "at a hang the shaders of the frames the GPU had not finished go to the hang fallback, by the work given to them" } else { "at a hang the shaders of the frames recorded last go to the hang fallback" }
        );
        on
    })
}

/// Whether a draw's VS and PS go to the hang fallback when the direct translator makes graphics
/// (`XCL_HANG_GRAPHICS=0`: only while profiling, as before). Read once.
fn graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HANG_GRAPHICS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_HANG_GRAPHICS {}: {}",
            if on { "on" } else { "off" },
            if on { "the VS and PS of the draws at a hang go to the hang fallback too" } else { "a draw's VS and PS go to the hang fallback only while profiling" }
        );
        on
    })
}

/// The translated console shaders of the title's pipeline `pso` that a draw or dispatch of
/// `kind` ran and that may have taken the direct DXIL path (no side effects, as `pipeline_name`),
/// each with whether the hang fallback listed it at this run's start (it is on the HLSL path
/// then): a compute shader whose path was not HLSL, a VS / PS of a draw when the direct
/// translator takes graphics.
fn direct_shaders(pso: usize, kind: u8) -> Vec<(&'static str, u64, bool)> {
    use crate::gpu::recomp::pso::hang_fallback::is_listed;
    let real = super::pso_async::peek(pso);
    match kind {
        1 | 2 => match super::real::pso_shaders(real) {
            Some((cs, 0)) if cs != 0 => {
                let listed = is_listed(cs);
                let hlsl = !listed && crate::gpu::recomp::pso::compute_path(cs).is_some_and(|p| p.starts_with("HLSL"));
                if hlsl { Vec::new() } else { vec![("cs", cs, listed)] }
            }
            _ => Vec::new(),
        },
        3 | 4 if crate::gpu::dxil::kernel::enabled_graphics() => {
            let known = if graphics() { super::real::gfx_shaders(real).or_else(|| super::real::pso_shaders(real)) } else { super::real::pso_shaders(real) };
            let Some((vs, ps)) = known else { return Vec::new() };
            [("vs", vs), ("ps", ps)].into_iter().filter(|&(_, h)| h != 0).map(|(k, h)| (k, h, is_listed(h))).collect()
        }
        _ => Vec::new(),
    }
}

/// a frame up to half of the 28 bits ahead is a newer one
const FRAME_MASK: u32 = 0x0FFF_FFFF;

fn frames_ahead(of: u32, from: u32) -> Option<u32> {
    let ahead = of.wrapping_sub(from) & FRAME_MASK;
    (ahead != 0 && ahead < FRAME_MASK / 2).then_some(ahead)
}

/// The frames of the ring the GPU was on: for each frame `sent` an oldest unfinished submit was
/// sent in, it and the one before (a list recorded before a present can be sent after it). When
/// the ring holds neither (the title recorded on past the ring while the GPU stood), the two
/// oldest frames of the ring after it: the same work of the next frames; and when the ring holds
/// nothing older than them (their start may be written over), the frame after them too. The
/// frames, and whether such later ones were taken.
fn gpu_window(entries: &[Entry], sent: &[u64]) -> (Vec<u32>, bool) {
    let mut window: Vec<u32> = Vec::new();
    let mut nearest = false;
    for &f in sent {
        let f = (f as u32) & FRAME_MASK;
        let around = [f.wrapping_sub(1) & FRAME_MASK, f];
        let from = if entries.iter().any(|e| around.contains(&e.frame)) {
            f
        } else {
            let Some(next) = entries.iter().filter_map(|e| frames_ahead(e.frame, f).map(|a| (a, e.frame))).min().map(|(_, g)| g) else { continue };
            nearest = true;
            (next + 1) & FRAME_MASK
        };
        let first = from.wrapping_sub(1) & FRAME_MASK;
        let cut = !entries.iter().any(|e| frames_ahead(first, e.frame).is_some());
        if cut {
            nearest = true;
        }
        for g in [first, from, (from + 1) & FRAME_MASK].into_iter().take(if cut { 3 } else { 2 }) {
            if !window.contains(&g) {
                window.push(g);
            }
        }
    }
    (window, nearest)
}

/// The shaders a hang's frames ran, as `ranked_shaders` finds them.
#[derive(Debug, Default, PartialEq, Eq)]
struct Ranked {
    /// entries of the ring in the frames
    matched: usize,
    /// not listed: (kind, hash, work given to its pipeline), at most the cap
    new: Vec<(&'static str, u64, u64)>,
    /// listed at this run's start
    again: Vec<(&'static str, u64)>,
    /// not listed, past the cap
    left_out: usize,
}

/// The shaders (`shaders`: kind, hash, listed) of the pipelines `entries` ran in the frames of
/// `window`, by the work given to them there: the dispatching pipelines first, by their groups
/// (a program that runs long runs on every one), then the drawing ones by their work; ties by
/// address, for a stable order. Each shader once; at most `max` not listed.
fn ranked_shaders(entries: &[Entry], window: &[u32], max: usize, shaders: impl Fn(usize, u8) -> Vec<(&'static str, u64, bool)>) -> Ranked {
    let mut by: std::collections::HashMap<(usize, u8), u64> = std::collections::HashMap::new();
    let mut out = Ranked::default();
    for e in entries.iter().filter(|e| window.contains(&e.frame)) {
        out.matched += 1;
        *by.entry((e.pso, e.kind)).or_default() += e.work as u64;
    }
    let mut all: Vec<((usize, u8), u64)> = by.into_iter().collect();
    all.sort_by(|a, b| dispatches(b.0 .1).cmp(&dispatches(a.0 .1)).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
    let mut seen = std::collections::HashSet::new();
    for ((pso, kind), work) in all {
        for (k, hash, listed) in shaders(pso, kind) {
            if hash == 0 || !seen.insert(hash) {
                continue;
            }
            if listed {
                out.again.push((k, hash));
            } else if out.new.len() < max {
                out.new.push((k, hash, work));
            } else {
                out.left_out += 1;
            }
        }
    }
    out
}

/// The dispatching pipelines of `entries` in the frames of `window`, by the groups given to them
/// there, at most `max`: (pipeline, calls, groups in all, the largest call). `ranked_shaders`'
/// work is the third: a sum over every call in every frame of the window, not one dispatch's size
/// (a window of three frames triples it).
fn window_dispatches(entries: &[Entry], window: &[u32], max: usize) -> Vec<(usize, u64, u64, u32)> {
    let mut by: std::collections::HashMap<usize, (u64, u64, u32)> = std::collections::HashMap::new();
    for e in entries.iter().filter(|e| dispatches(e.kind) && window.contains(&e.frame)) {
        let s = by.entry(e.pso).or_default();
        s.0 += 1;
        s.1 += e.work as u64;
        s.2 = s.2.max(e.work);
    }
    let mut all: Vec<(usize, u64, u64, u32)> = by.into_iter().map(|(p, (c, w, l))| (p, c, w, l)).collect();
    all.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    all.truncate(max);
    all
}

/// The dispatching pipelines "recorded last" names (`summarise`): the 24 given the most groups
/// in the whole ring.
fn recorded_last_dispatches(entries: &[Entry]) -> Vec<usize> {
    let mut by: std::collections::HashMap<usize, u64> = std::collections::HashMap::new();
    for e in entries.iter().filter(|e| dispatches(e.kind)) {
        *by.entry(e.pso).or_default() += e.work as u64;
    }
    let mut all: Vec<(usize, u64)> = by.into_iter().collect();
    all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    all.into_iter().take(24).map(|(pso, _)| pso).collect()
}

/// The device was removed with `code`: the shaders the GPU was running go to the title's
/// `XCL_HANG_FALLBACK` file, so the next run translates them through the HLSL path. Taken from
/// the ring `entries`: those of the frames of the queues' oldest unfinished submits (`running`,
/// `gpu_progress::at_removal`), else (`XCL_HANG_FROM_GPU=0`, or nothing known of the GPU) those
/// of its newest frames.
fn remember_hang(code: u32, entries: &[Entry], running: &[(usize, super::gpu_progress::Rec)]) {
    use crate::gpu::recomp::pso::hang_fallback;
    if !removal_by_gpu_work(code) || !hang_fallback::enabled() {
        return;
    }
    let sent: Vec<u64> = running.iter().map(|(_, r)| r.frame).collect();
    let mut per_call: Option<String> = None;
    let from_frames = if from_gpu() && !sent.is_empty() {
        let (window, nearest) = gpu_window(entries, &sent);
        let ranked = ranked_shaders(entries, &window, hang_fallback::MAX_PER_HANG_GPU, direct_shaders);
        let calls: Vec<String> = window_dispatches(entries, &window, 12)
            .into_iter()
            .map(|(pso, calls, work, largest)| format!("{pso:#x} ({}): {calls} calls, largest {largest} groups, {work} in all", pipeline_name(pso)))
            .collect();
        per_call = Some(format!("{} frames in the window: {}", window.len(), if calls.is_empty() { "no dispatch".into() } else { calls.join("; ") }));
        let on: Vec<String> = running.iter().map(|(q, r)| format!("q{q} #{} frame {}", r.seq, r.frame)).collect();
        let mut frames = window.clone();
        frames.sort_unstable();
        let source = format!(
            "the frames of the GPU's oldest unfinished submits ({}): ring frames {:?}{}",
            on.join(", "),
            frames,
            if nearest { " (with the next the ring holds: it was written past theirs)" } else { "" }
        );
        (ranked.matched > 0).then_some((source, ranked))
    } else {
        None
    };
    let (source, ranked) = from_frames.unwrap_or_else(|| {
        let shaders = recent_shaders(entries, HANG_FRAMES, hang_fallback::MAX_PER_HANG, |pso, kind| direct_shaders(pso, kind).into_iter().map(|(k, h, _)| (k, h)).collect());
        let mut ranked = Ranked::default();
        for (k, h) in shaders {
            if hang_fallback::is_listed(h) {
                ranked.again.push((k, h));
            } else {
                ranked.new.push((k, h, 0));
            }
        }
        ("the ring's newest frames (what the GPU was on is not known)".to_string(), ranked)
    });
    // which of the dispatches "recorded last" names are among them
    let named: Vec<u64> = recorded_last_dispatches(entries).into_iter().filter_map(|pso| direct_shaders(pso, 1).first().map(|s| s.1)).collect();
    let taken: Vec<String> = named.iter().filter(|h| ranked.new.iter().any(|n| n.1 == **h) || ranked.again.iter().any(|a| a.1 == **h)).map(|h| format!("{:08x}", h >> 32)).collect();
    let list: Vec<String> = ranked.new.iter().map(|(k, h, w)| format!("{k} {h:016x} {w}")).collect();
    crate::xlog_error!(
        "XCL_HANG_FALLBACK: from {source}: {} new ({}), {} already listed, {} left out; in \"recorded last\": {} of its {} direct dispatch shaders ({})",
        list.len(),
        if list.is_empty() { "none".to_string() } else { list.join(", ") },
        ranked.again.len(),
        ranked.left_out,
        taken.len(),
        named.len(),
        if taken.is_empty() { "none".to_string() } else { taken.join(" ") }
    );
    if let Some(line) = per_call {
        crate::xlog_error!("XCL_HANG_FALLBACK: the groups given are summed over each call in the window's frames (not one dispatch's size): {line}");
    }
    if ranked.new.is_empty() && !ranked.again.is_empty() {
        crate::xlog_error!("XCL_HANG_FALLBACK: only shaders already on the HLSL path were running: the hang is not the direct translator's alone (data, paging, or the HLSL path too)");
    }
    let new: Vec<hang_fallback::Entry> = ranked.new.iter().map(|&(kind, hash, _)| hang_fallback::Entry { kind, hash }).collect();
    let again: Vec<hang_fallback::Entry> = ranked.again.iter().map(|&(kind, hash)| hang_fallback::Entry { kind, hash }).collect();
    match hang_fallback::remember(&new, &again) {
        Ok(Some((path, all, hangs))) => {
            for ((kind, hash), n) in ranked.again.iter().zip(hangs) {
                let enormous = crate::gpu::recomp::pso::compute_path(*hash).is_some_and(|p| p.starts_with("direct DXIL (its HLSL is enormous)"));
                if enormous {
                    crate::xlog_error!("XCL_HANG_FALLBACK: {kind} {hash:016x} was running again at a hang and stays direct DXIL (enormous HLSL), hangs={n}");
                } else if n > 0 {
                    crate::xlog_error!("XCL_HANG_FALLBACK: {kind} {hash:016x} was running again at a hang on the HLSL path (hangs={n})");
                }
            }
            crate::xlog_error!(
                "XCL_HANG_FALLBACK: {} new shader(s) noted in {} ({all} in all): the next run translates them through the HLSL path",
                new.len(),
                path.display()
            );
        }
        Ok(None) => {}
        Err(e) => crate::xlog_error!("XCL_HANG_FALLBACK: the shaders the GPU was running were not noted: {e}"),
    }
}

// ---------------------------------------------------------------------------------------
// calls into the driver
// ---------------------------------------------------------------------------------------

/// threads whose calls are timed (a title submits from a handful)
const SLOTS: usize = 64;

/// when the thread of slot k entered the driver (`now_ms`; 0: it is not in it)
static SINCE: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static WHAT: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static TID: [AtomicU32; SLOTS] = [const { AtomicU32::new(0) }; SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// this thread's slot (`usize::MAX`: none yet; `SLOTS`: none left)
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Call {
    Execute = 1,
    Present = 2,
}

fn call_name(what: u32) -> &'static str {
    match what {
        1 => "ExecuteCommandLists",
        2 => "Present",
        _ => "a call",
    }
}

/// milliseconds since the first use, never 0
fn now_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// a call that returned after this long is logged
const SLOW_MS: u64 = 250;

/// The thread is inside a driver call until this is dropped.
pub(super) struct InDriver {
    slot: usize,
    since: u64,
}

/// The calling thread enters `call` (one the driver returns from at once when it works).
pub(super) fn in_driver(call: Call) -> InDriver {
    let slot = SLOT.with(|s| {
        if s.get() == usize::MAX {
            s.set(NEXT_SLOT.fetch_add(1, Ordering::Relaxed).min(SLOTS));
            if s.get() < SLOTS {
                TID[s.get()].store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
            } else {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    crate::xlog_warn!("D3D12: {SLOTS} threads have called into the driver – the calls of further threads are not timed");
                }
            }
        }
        s.get()
    });
    // (a call inside a call of the same thread is the outer one's time)
    if slot >= SLOTS || SINCE[slot].load(Ordering::Relaxed) != 0 {
        return InDriver { slot: SLOTS, since: 0 };
    }
    let since = now_ms();
    WHAT[slot].store(call as u32, Ordering::Relaxed);
    SINCE[slot].store(since, Ordering::Release);
    InDriver { slot, since }
}

impl Drop for InDriver {
    fn drop(&mut self) {
        if self.slot >= SLOTS {
            return;
        }
        SINCE[self.slot].store(0, Ordering::Release);
        let took = now_ms().saturating_sub(self.since);
        if took >= SLOW_MS {
            static N: AtomicU64 = AtomicU64::new(0);
            let n = N.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                crate::xlog_warn!("D3D12: {} took {took} ms in the driver ({n} such calls so far)", call_name(WHAT[self.slot].load(Ordering::Relaxed)));
            }
        }
    }
}

/// The call that has been in the driver longest: (milliseconds, which, thread).
fn longest_call(now: u64) -> Option<(u64, u32, u32)> {
    (0..SLOTS)
        .filter_map(|k| {
            let since = SINCE[k].load(Ordering::Acquire);
            (since != 0).then(|| (now.saturating_sub(since), WHAT[k].load(Ordering::Relaxed), TID[k].load(Ordering::Relaxed)))
        })
        .max()
}

/// a stop for a graphics driver error is being handled (`stop_asked`): the title's command lists
/// wait
static HOLD: AtomicBool = AtomicBool::new(false);

/// The title submits command lists: not while a stop for a driver error is being handled.
pub(super) fn wait_while_held() {
    wait_while(&HOLD);
}

/// `wait_while_held` on `hold`. A thread inside a timed call (a submit made from within it)
/// goes on: it would wait on itself.
fn wait_while(hold: &AtomicBool) {
    if !hold.load(Ordering::Acquire) || in_timed_call() {
        return;
    }
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 8 {
        crate::xlog_warn!("D3D12: a submit is held – a stop for a graphics driver error is being handled");
    }
    while hold.load(Ordering::Acquire) {
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The calling thread is inside a timed call (`in_driver`).
fn in_timed_call() -> bool {
    let slot = SLOT.with(|s| s.get());
    slot < SLOTS && SINCE[slot].load(Ordering::Relaxed) != 0
}

fn stall_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| std::env::var("XCL_GPU_STALL_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&ms| ms >= 100).unwrap_or(2000))
}

/// A call that stands still, as the watch knows it between polls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stall {
    /// when it entered the driver (`now_ms`; 0: no call stands still)
    since: u64,
    /// when it was last logged
    said: u64,
}

/// What the watch logs after a poll.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Say {
    Nothing,
    /// a call passed the limit: (ms, which, thread)
    Stalled(u64, u32, u32),
    /// it still has not returned, 5 s after it was last logged: (ms, which, thread)
    Still(u64, u32, u32),
    /// it returned: how long it stood in the driver (ms)
    Returned(u64),
}

/// One poll of the watch: the stall before it, the time, the call in the driver longest
/// (`longest_call`) and the stall time in; the stall after it and what to log out.
fn watch_step(s: Stall, now: u64, longest: Option<(u64, u32, u32)>, limit: u64) -> (Stall, Say) {
    match longest {
        // (the call that stands still is the oldest in the driver until it returns)
        Some((ms, what, tid)) if s.since != 0 && now.saturating_sub(ms) == s.since => {
            if now.saturating_sub(s.said) >= 5000 {
                (Stall { said: now, ..s }, Say::Still(ms, what, tid))
            } else {
                (s, Say::Nothing)
            }
        }
        _ if s.since != 0 => (Stall::default(), Say::Returned(now.saturating_sub(s.since))),
        Some((ms, what, tid)) if ms >= limit => (Stall { since: now.saturating_sub(ms), said: now }, Say::Stalled(ms, what, tid)),
        _ => (s, Say::Nothing),
    }
}

/// the watch thread runs (`XCL_GPU_WATCH` is not 0)
static WATCHING: AtomicBool = AtomicBool::new(false);
/// the watch thread's heartbeat: when its last poll of the device returned (`now_ms`; when it
/// was started, before the first)
static BEAT: AtomicU64 = AtomicU64::new(0);

/// The watching thread and the stop file's, once the device is made.
pub(super) fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    start_stop_file();
    // (the switches of what a removal does, into the log once)
    if crate::gpu::recomp::pso::hang_fallback::enabled() {
        from_gpu();
        graphics();
        crate::gpu::recomp::pso::hang_fallback::keep();
    }
    super::gpu_progress::enabled();
    super::real::stop_once();
    if std::env::var("XCL_GPU_WATCH").is_ok_and(|v| v.trim() == "0") {
        return;
    }
    BEAT.store(now_ms(), Ordering::Relaxed);
    let watch = std::thread::Builder::new().name("xcl-gpu-watch".into()).spawn(move || {
        let limit = stall_ms();
        let mut stall = Stall::default();
        loop {
            std::thread::sleep(Duration::from_millis(100));
            // (before the removal is looked for: its report takes the last values polled)
            super::gpu_progress::poll();
            super::real::stop_if_device_removed();
            let now = now_ms();
            BEAT.store(now, Ordering::Relaxed);
            let (next, say) = watch_step(stall, now, longest_call(now), limit);
            stall = next;
            match say {
                Say::Nothing => {}
                Say::Stalled(ms, what, tid) => {
                    crate::xlog_warn!("D3D12: {} on thread {tid} has not returned for {ms} ms – a call the driver returns from at once when it works", call_name(what));
                    crate::log::flush();
                    report("a call into the driver stands still");
                    crate::log::flush();
                }
                Say::Still(ms, what, tid) => {
                    crate::xlog_error!("D3D12: {} on thread {tid} still has not returned ({ms} ms)", call_name(what));
                    crate::log::flush();
                }
                Say::Returned(ms) => {
                    crate::xlog_warn!("D3D12: the graphics driver answers again – the call returned after {ms} ms");
                    crate::log::flush();
                }
            }
        }
    });
    WATCHING.store(watch.is_ok(), Ordering::Release);
}

/// `XCL_STOP_FILE`: read on a thread of its own, which calls nothing in the driver or DXGI before
/// the title ends – a call that does not return (one on another thread never did in a driver
/// error) must not keep the stop from being taken.
fn start_stop_file() {
    let Some(path) = std::env::var_os("XCL_STOP_FILE").map(std::path::PathBuf::from) else { return };
    let _ = std::thread::Builder::new().name("xcl-stop-file".into()).spawn(move || {
        // polls in a row that found the file there and empty
        let mut empty = 0;
        loop {
            std::thread::sleep(Duration::from_millis(100));
            let Ok(bytes) = std::fs::read(&path) else {
                empty = 0;
                continue;
            };
            match stop_wanted(&bytes) {
                Some(fault) => stop_asked(fault),
                // (its writer may have made it and not written yet; one that stays empty: end)
                None => {
                    empty += 1;
                    if empty >= 10 {
                        stop_asked(false);
                    }
                }
            }
        }
    });
}

/// What a stop file's bytes ask for: None – nothing yet (empty or white space); Some(true) –
/// `fault…` (any case), the driver reported an error; Some(false) – anything else, end now.
/// UTF-8 (a BOM stripped) or UTF-16 LE (a BOM, or a NUL as the second byte), decoded lossily.
fn stop_wanted(bytes: &[u8]) -> Option<bool> {
    let text = if bytes.starts_with(&[0xFF, 0xFE]) || bytes.get(1) == Some(&0) {
        let units: Vec<u16> = bytes.strip_prefix(&[0xFF, 0xFE]).unwrap_or(bytes).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        String::from_utf16_lossy(&units)
    } else {
        String::from_utf8_lossy(bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes)).into_owned()
    };
    let text = text.trim();
    (!text.is_empty()).then(|| text.get(..5).is_some_and(|w| w.eq_ignore_ascii_case("fault")))
}

/// A stop was asked for from outside (`fault`: the driver reported an error): the title ends
/// itself.
fn stop_asked(fault: bool) -> ! {
    crate::xlog_warn!("XCL_STOP_FILE: a stop was asked for from outside ({}) – the title ends itself", if fault { "the graphics driver reported an error" } else { "end" });
    crate::log::flush();
    report("a stop was asked for");
    crate::log::flush();
    if fault {
        // the driver gets its time-out to say whether the device is removed: the watch thread's
        // poll (`real::stop_if_device_removed`) then writes the reason and DRED's report and ends
        // the process; this thread calls nothing in the driver meanwhile. Only the title's
        // command lists are held (`q_execute_command_lists`): queue Signal and Wait, tile
        // mappings and pipeline creation go on. The hold stays into `end_title`, whose drain
        // signals and submits no list.
        HOLD.store(true, Ordering::Release);
        for _ in 0..120 {
            std::thread::sleep(Duration::from_millis(100));
        }
        // (since the last poll that returned, which may be before the stop was asked)
        let quiet = now_ms().saturating_sub(BEAT.load(Ordering::Relaxed));
        let check = if !WATCHING.load(Ordering::Acquire) {
            " – no check of the device runs (XCL_GPU_WATCH=0)".to_string()
        } else if quiet > 1000 {
            format!(" – the check of the device has itself not returned ({quiet} ms since the last one)")
        } else {
            String::new()
        };
        crate::xlog_warn!("XCL_STOP_FILE: the device was not reported removed within 12 s{check}");
        crate::log::flush();
    }
    crate::report::write_final(Some("stopped from outside (XCL_STOP_FILE)".into()));
    crate::log::flush();
    super::real::end_title(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_packs_and_unpacks() {
        for (kind, work, frame) in [(1u8, 0u32, 0u64), (7, u32::MAX, 0x0FFF_FFFF), (3, 1234, 5), (PC_MESH, 9, 1)] {
            assert_eq!(unpack(pack(kind, work, frame)), (kind, work, frame as u32));
        }
        assert_eq!(kind_name(PC_MESH), "DispatchMesh");
        // a frame count past 28 bits wraps, and does not reach the work
        assert_eq!(unpack(pack(2, 7, 0x1_0000_0003)), (2, 7, 3));
        assert_eq!(work_of([4, 5, 6]), 120);
        assert_eq!(work_of([4, 0, 0]), 4, "an ExecuteIndirect's count");
        assert_eq!(work_of([0, 0, 0]), 1);
        assert_eq!(work_of([u32::MAX, u32::MAX, 2]), u32::MAX, "saturates");
    }

    #[test]
    fn the_report_ranks_dispatches_by_groups_and_draws_by_calls() {
        let e = |pso, kind, work, frame| Entry { pso, kind, work, frame };
        let entries = [
            e(0x10, 3, 6, 1),      // draw
            e(0x20, 1, 100, 1),    // small dispatch
            e(0x30, 1, 4_000_000, 2), // a full-screen dispatch
            e(0x10, 3, 6, 2),
            e(0x20, 1, 100, 2),
            e(0x40, MESH, 12, 2),
        ];
        let lines = summarise(&entries, |pso| format!("p{pso:x}"));
        assert_eq!(lines[0], "recorded last: the last 6 draws and dispatches (frames 1 to 2), 4 pipelines");
        assert!(lines[1].contains("Dispatch 0x30 (p30): 1 calls, 4000000 in all, largest 4000000, last in frame 2"), "{}", lines[1]);
        assert!(lines[2].contains("Dispatch 0x20 (p20): 2 calls, 200 in all, largest 100"), "{}", lines[2]);
        assert!(lines[3].contains("draw 0x10 (p10): 2 calls"), "{}", lines[3]);
        assert!(lines[4].contains("DispatchMesh in two passes 0x40 (p40): 1 calls"), "{}", lines[4]);
        assert!(lines[5].starts_with("recorded last: the last 6 in order: draw 0x10 6; Dispatch 0x20 100; "), "{}", lines[5]);
        assert_eq!(summarise(&[], |_| String::new()), vec!["recorded last: no draw or dispatch recorded yet".to_string()]);
    }

    #[test]
    fn the_window_dispatches_give_calls_and_the_largest_beside_the_sum() {
        let e = |pso, kind, work, frame| Entry { pso, kind, work, frame };
        // the same 61,440-group dispatch in each of three frames: 184,320 in all, largest 61,440
        let entries = [e(0x30, 1, 61_440, 7), e(0x20, 3, 6, 7), e(0x30, 1, 61_440, 8), e(0x40, 2, 10, 8), e(0x30, 1, 61_440, 9), e(0x50, 1, 99, 6)];
        assert_eq!(window_dispatches(&entries, &[7, 8, 9], 8), vec![(0x30, 3, 184_320, 61_440), (0x40, 1, 10, 10)]);
        assert_eq!(window_dispatches(&entries, &[8], 8), vec![(0x30, 1, 61_440, 61_440), (0x40, 1, 10, 10)]);
        assert_eq!(window_dispatches(&entries, &[7, 8, 9], 1).len(), 1);
    }

    #[test]
    fn the_report_keeps_to_a_few_pipelines_of_each_kind() {
        let entries: Vec<Entry> = (0..100).map(|k| Entry { pso: 0x1000 + k, kind: if k % 2 == 0 { 1 } else { 3 }, work: k as u32, frame: 1 }).collect();
        let lines = summarise(&entries, |_| String::new());
        // the head line, 24 dispatching pipelines, 12 drawing ones, the tail
        assert_eq!(lines.len(), 1 + 24 + 12 + 1);
        assert!(lines[1].contains("Dispatch 0x1062"), "the largest first: {}", lines[1]);
    }

    #[test]
    fn a_stall_is_logged_when_it_passes_the_limit_every_5_s_and_when_it_ends() {
        // a call enters the driver at 1 s and returns 13 s later; the watch polls every 100 ms
        let (limit, began) = (2000, 1000u64);
        let (mut stall, mut said) = (Stall::default(), Vec::new());
        for now in (1100..=20_000u64).step_by(100) {
            let longest = (now < began + 13_000).then(|| (now - began, Call::Execute as u32, 7));
            let (next, say) = watch_step(stall, now, longest, limit);
            stall = next;
            if say != Say::Nothing {
                said.push((now, say));
            }
        }
        assert_eq!(said, vec![(3000, Say::Stalled(2000, 1, 7)), (8000, Say::Still(7000, 1, 7)), (13_000, Say::Still(12_000, 1, 7)), (14_000, Say::Returned(13_000))]);
        assert_eq!(stall, Stall::default());
    }

    #[test]
    fn a_stall_ends_when_its_call_returns_and_another_is_in_the_driver() {
        let stalled = Stall { since: 1000, said: 3000 };
        assert_eq!(watch_step(Stall::default(), 3000, Some((1999, 1, 7)), 2000), (Stall::default(), Say::Nothing));
        assert_eq!(watch_step(Stall::default(), 3000, None, 2000), (Stall::default(), Say::Nothing));
        assert_eq!(watch_step(stalled, 4000, Some((3000, 1, 7)), 2000), (stalled, Say::Nothing), "the same call, said 1 s ago");
        assert_eq!(watch_step(stalled, 4000, Some((3, 2, 9)), 2000), (Stall::default(), Say::Returned(3000)), "that call returned, another began");
        // one past the limit already: logged at the next poll
        assert_eq!(watch_step(stalled, 6000, Some((2500, 2, 9)), 2000), (Stall::default(), Say::Returned(5000)));
        assert_eq!(watch_step(Stall::default(), 6100, Some((2600, 2, 9)), 2000), (Stall { since: 3500, said: 6100 }, Say::Stalled(2600, 2, 9)));
    }

    #[test]
    fn a_held_submit_goes_on_when_the_hold_ends_and_at_once_inside_a_timed_call() {
        // (holds of their own: other tests' submits are not held)
        static HELD: AtomicBool = AtomicBool::new(true);
        let (tx, rx) = std::sync::mpsc::channel();
        let t = std::thread::spawn(move || {
            tx.send(()).unwrap();
            wait_while(&HELD);
            tx.send(()).unwrap();
        });
        rx.recv_timeout(Duration::from_secs(10)).expect("the thread runs");
        assert!(rx.recv_timeout(Duration::from_millis(300)).is_err(), "held");
        HELD.store(false, Ordering::Release);
        rx.recv_timeout(Duration::from_secs(10)).expect("goes on once the hold ends");
        t.join().unwrap();

        static HELD_TOO: AtomicBool = AtomicBool::new(true);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _call = in_driver(Call::Present);
            assert!(in_timed_call(), "a slot was left for this thread");
            wait_while(&HELD_TOO);
            let _ = tx.send(());
        });
        let inside = rx.recv_timeout(Duration::from_secs(10));
        HELD_TOO.store(false, Ordering::Release);
        inside.expect("a thread inside a timed call is not held (it would wait on itself)");
    }

    #[test]
    fn a_stop_file_says_whether_the_driver_reported_an_error() {
        assert_eq!(stop_wanted(b""), None, "made, not yet written");
        assert_eq!(stop_wanted(b" \r\n\t"), None);
        assert_eq!(stop_wanted(b"fault 2026-11-25T05:36:37\r\n"), Some(true));
        assert_eq!(stop_wanted(b"  FAULT"), Some(true));
        assert_eq!(stop_wanted(b"end"), Some(false));
        assert_eq!(stop_wanted(b"faul"), Some(false));
        assert_eq!(stop_wanted(b"\xEF\xBB\xBFfault\r\n"), Some(true), "a UTF-8 BOM");
        assert_eq!(stop_wanted(b"\xEF\xBB\xBF"), None);
        let utf16 = |s: &str, bom: bool| -> Vec<u8> { bom.then_some([0xFF, 0xFE]).into_iter().flatten().chain(s.encode_utf16().flat_map(u16::to_le_bytes)).collect() };
        for bom in [true, false] {
            assert_eq!(stop_wanted(&utf16("fault\r\n", bom)), Some(true), "UTF-16 LE, BOM {bom}");
            assert_eq!(stop_wanted(&utf16("  Fault", bom)), Some(true), "UTF-16 LE, BOM {bom}");
            assert_eq!(stop_wanted(&utf16("end\r\n", bom)), Some(false), "UTF-16 LE, BOM {bom}");
        }
        assert_eq!(stop_wanted(&utf16(" \r\n", true)), None);
    }

    #[test]
    fn a_thread_in_the_driver_is_seen_until_it_returns() {
        // (its own thread: the slot is the thread's)
        std::thread::spawn(|| {
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            let seen = |now: u64| (0..SLOTS).any(|k| TID[k].load(Ordering::Relaxed) == tid && SINCE[k].load(Ordering::Relaxed) != 0 && now >= SINCE[k].load(Ordering::Relaxed));
            {
                let _call = in_driver(Call::Execute);
                assert!(seen(now_ms()));
                // a call inside it is the outer one's time and does not end it
                drop(in_driver(Call::Present));
                assert!(seen(now_ms()));
                assert!(longest_call(now_ms() + 5000).is_some_and(|(ms, _, _)| ms >= 5000));
            }
            assert!(!seen(now_ms()));
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_shaders_of_the_last_frames_are_the_ones_in_flight() {
        let e = |pso, kind, frame| Entry { pso, kind, work: 1, frame };
        let entries = [
            e(0x10, 1, 7),          // two frames back: not in flight
            e(0x20, 1, 8),
            e(0x30, 3, 8),          // a draw
            e(0x20, 1, 9),          // again: once
            e(0x40, 1, 9),
            e(0x50, 1, 9),          // a pipeline of no direct shader
        ];
        let shaders = |pso: usize, kind: u8| match (pso, kind) {
            (0x50, _) => Vec::new(),
            (0x30, 3) => vec![("vs", 0x31), ("ps", 0x32)],
            (p, 1) => vec![("cs", p as u64 + 1)],
            _ => panic!("unexpected {pso:#x} {kind}"),
        };
        assert_eq!(recent_shaders(&entries, 2, 32, shaders), vec![("cs", 0x41), ("cs", 0x21), ("vs", 0x31), ("ps", 0x32)]);
        assert_eq!(recent_shaders(&entries, 1, 32, shaders), vec![("cs", 0x41), ("cs", 0x21)]);
        assert_eq!(recent_shaders(&entries, 2, 2, shaders), vec![("cs", 0x41), ("cs", 0x21)], "at most max");
        assert_eq!(recent_shaders(&[], 2, 32, shaders), vec![]);
        // a frame count that wrapped (28 bits)
        let wrapped = [e(0x20, 1, 0x0FFF_FFFF), e(0x40, 1, 0)];
        assert_eq!(recent_shaders(&wrapped, 2, 32, shaders), vec![("cs", 0x41), ("cs", 0x21)]);
        // a shader shared by two pipelines once; hash 0 (no PS) left out
        let zero = |_: usize, _: u8| vec![("vs", 0x31), ("ps", 0)];
        assert_eq!(recent_shaders(&entries[1..3], 2, 32, zero), vec![("vs", 0x31)]);
    }

    /// The ring is written without a lock: its last entry can be a stale one (a slot taken but
    /// not written yet) or one of a frame before its neighbours. The newest frame still counts,
    /// and an old entry in between does not end the scan.
    #[test]
    fn a_stale_or_out_of_order_ring_entry_does_not_hide_the_shaders_in_flight() {
        let e = |pso, kind, frame| Entry { pso, kind, work: 1, frame };
        let shaders = |pso: usize, _: u8| vec![("cs", pso as u64 + 1)];
        // the last slot still holds an entry of frame 7 (a ring ago)
        let stale_last = [e(0x20, 1, 9), e(0x40, 1, 9), e(0x10, 1, 7)];
        assert_eq!(recent_shaders(&stale_last, 2, 32, shaders), vec![("cs", 0x41), ("cs", 0x21)]);
        // an old entry between new ones, and a slot written after the frame advanced
        let mixed = [e(0x20, 1, 8), e(0x10, 1, 5), e(0x40, 1, 9), e(0x30, 1, 8)];
        assert_eq!(recent_shaders(&mixed, 2, 32, shaders), vec![("cs", 0x31), ("cs", 0x41), ("cs", 0x21)]);
        // the same across the 28-bit wrap
        let wrapped = [e(0x20, 1, 0), e(0x40, 1, 0x0FFF_FFFF)];
        assert_eq!(recent_shaders(&wrapped, 2, 32, shaders), vec![("cs", 0x41), ("cs", 0x21)]);
    }

    #[test]
    fn the_hangs_frames_are_those_of_the_gpus_oldest_unfinished_submits() {
        let e = |pso: usize, frame: u32| Entry { pso, kind: 1, work: 1, frame };
        let ring: Vec<Entry> = (10..=14).flat_map(|f| [e(1, f), e(2, f)]).collect();
        assert_eq!(gpu_window(&ring, &[12]), (vec![11, 12], false));
        // two queues on different frames, one frame in both
        assert_eq!(gpu_window(&ring, &[12, 13]), (vec![11, 12, 13], false));
        // the frame (and the one before) written over: the two oldest after it, and the next
        // (nothing older than them is left)
        assert_eq!(gpu_window(&ring, &[7]), (vec![10, 11, 12], true));
        // the oldest frames of the ring may be cut: the next one too
        assert_eq!(gpu_window(&ring, &[11]), (vec![10, 11, 12], true));
        // a frame past the 28-bit wrap
        let wrapped = [e(1, FRAME_MASK), e(2, 0), e(3, 1)];
        assert_eq!(gpu_window(&wrapped, &[0x1000_0000]), (vec![FRAME_MASK, 0, 1], true));
        assert_eq!(gpu_window(&ring, &[]), (vec![], false));
    }

    /// Shaped like a retail title's hang: the heavy world compute in the frame the GPU was on,
    /// and forty small pipelines of the frame recorded after the GPU stood.
    #[test]
    fn a_hang_lists_the_heavy_work_of_the_gpus_frame_not_the_frames_recorded_after() {
        let d = |pso: usize, work: u32, frame: u32| Entry { pso, kind: 1, work, frame };
        let mut ring: Vec<Entry> = Vec::new();
        for f in [20u32, 21] {
            ring.extend([d(0x100, 500_000, f), d(0x200, 90_000, f), d(0x300, 4_000, f)]);
            ring.push(Entry { pso: 0x400, kind: 3, work: 3_000_000, frame: f });
        }
        ring.extend((0..40).map(|k| d(0x1000 + k, 8, 23)));
        let shaders = |pso: usize, kind: u8| match (pso, kind) {
            (0x200, _) => vec![("cs", 0x2001, true)],
            (0x400, 3) => vec![("vs", 0x4001, false), ("ps", 0x4002, false)],
            (p, _) => vec![("cs", p as u64 + 1, false)],
        };
        let (window, _) = gpu_window(&ring, &[21]);
        let r = ranked_shaders(&ring, &window, 64, shaders);
        assert_eq!(r.matched, 8);
        // dispatches by groups first, then the draws; the listed one counted as running again
        assert_eq!(r.new, vec![("cs", 0x101, 1_000_000), ("cs", 0x301, 8_000), ("vs", 0x4001, 6_000_000), ("ps", 0x4002, 6_000_000)]);
        assert_eq!(r.again, vec![("cs", 0x2001)]);
        assert_eq!(r.left_out, 0);
        // the old path, the newest frames, has only the tail
        let old = recent_shaders(&ring, HANG_FRAMES, 32, |p, k| shaders(p, k).into_iter().map(|(k, h, _)| (k, h)).collect());
        assert!(!old.contains(&("cs", 0x101)));
        // the cap is on the shaders not listed
        let r = ranked_shaders(&ring, &window, 1, shaders);
        assert_eq!((r.new.len(), r.again.len(), r.left_out), (1, 1, 3));
        // "recorded last" names the heaviest dispatches of the whole ring
        assert_eq!(&recorded_last_dispatches(&ring)[..3], &[0x100, 0x200, 0x300]);
    }

    #[test]
    fn only_removals_by_the_gpus_work_note_shaders() {
        for code in [0x887A_0005u32, 0x887A_0006, 0x887A_0007, 0x887A_0020] {
            assert!(removal_by_gpu_work(code), "{code:#x}");
        }
        for code in [0u32, 0x8007_000E, 0x887A_0001] {
            assert!(!removal_by_gpu_work(code), "{code:#x}");
        }
    }

    #[test]
    fn the_ring_holds_what_was_noted_last() {
        // (other tests of the crate may note work too: only what this one put in is looked for)
        note(0xABCD_0001, MESH, [7, 0, 0]);
        note(0xABCD_0002, 1, [3, 5, 2]);
        let snap = snapshot();
        let a = snap.iter().rposition(|e| e.pso == 0xABCD_0001).expect("noted");
        let b = snap.iter().rposition(|e| e.pso == 0xABCD_0002).expect("noted");
        assert!(a < b, "oldest first");
        assert_eq!((snap[a].kind, snap[a].work), (MESH, 7));
        assert_eq!((snap[b].kind, snap[b].work), (1, 30));
    }
}

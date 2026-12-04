//! `XCL_GPU_TIMES` with `XCL_GPU_TIMES_FACTS` (on): what the console code of the programs the
//! GPU-times table ranks first does that can keep a small dispatch busy for long, read from the
//! code itself when its pipeline is made, so a run's log says it without the shader dumps.
//!
//! In 82f631d4's world a two-pass mesh draw of 4 groups (console MS bf5a7665d0c6631a) took up to
//! 133 ms of GPU, one of 19 groups (bac1e90c487f7219) 228 ms, and a wave64 compute program split
//! in halves (71f4ac8ad5eba33c) 50 ms for one group: a cost that follows a bound, not the work
//! asked for. The bounds a translated program has are its loops' budget (65 536 passes a lane,
//! `gpu::dxil::lower::LOOP_BUDGET` / the HLSL prelude's `xcl_budget`; a dispatch of a few groups
//! gets all of it) and the split form's bounded waits (2^20 polls). A loop that never ends on the
//! PC runs to its budget. What can make one: a loop timed by `s_memtime` / `s_memrealtime` (both
//! read 0 on the PC, so the time never passes), a loop that polls memory another wave, group or
//! queue writes (GLC loads, atomics, `s_sleep`), GDS (`ds_ordered_count`, `ds_gws_*`). The line
//! names them per loop, with what a pass of the loop costs the split form (lane reads, masks,
//! LDS accesses: each a meeting of the halves) and whether the program runs split, as lone halves
//! or native. Nothing is changed; without `XCL_GPU_TIMES` nothing is read.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::gpu::rdna2::{self, Decoded};

/// `XCL_GPU_TIMES_FACTS` (on; `=0` off): the facts lines after the GPU-times table. Read once.
pub(super) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_GPU_TIMES_FACTS").map_or(true, |v| v.trim() != "0"))
}

/// dump hash → facts line
static FACTS: Mutex<Option<HashMap<u64, String>>> = Mutex::new(None);

/// A pipeline of console program `blob` (dump hash `hash`, a CS or an MS container) was made on a
/// device that splits wave64 programs (`split_device`): its facts are read once while
/// `XCL_GPU_TIMES` waits or measures.
pub(super) fn note(hash: u64, blob: &[u8], split_device: bool) {
    if !wanted() || !super::gpu_times::enabled() {
        return;
    }
    if FACTS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&hash)) {
        return;
    }
    let text = facts_of_blob(blob, split_device);
    FACTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(hash, text);
}

/// The console pixel shader `blob` (dump hash `hash`) of a two-pass mesh pipeline was made:
/// its facts too, with the inputs the record reader gives 0 (`unlinked`,
/// `recomp::emit::mesh_passthrough_unlinked`). A two-pass draw's mesh pass runs it; a loop of it
/// that runs to its budget (65 536 passes a lane, no dispatch share for a PS) costs per pixel.
pub(super) fn note_ps(hash: u64, blob: &[u8], unlinked: &[String]) {
    if !wanted() || !super::gpu_times::enabled() {
        return;
    }
    if FACTS.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&hash)) {
        return;
    }
    let text = ps_facts_of_blob(blob, unlinked);
    FACTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(hash, text);
}

/// The facts line of a console PS container (FSSM hardware stage 5).
fn ps_facts_of_blob(blob: &[u8], unlinked: &[String]) -> String {
    let not_read = || "not a console PS container XCL reads".to_string();
    let Some(sh) = crate::gpu::xbox::parse(blob) else { return not_read() };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 5)) else { return not_read() };
    let Some(code) = f.programs.first().and_then(|p| f.data.get(p.offset..p.offset.checked_add(p.len)?)) else { return not_read() };
    match decode_all(code) {
        Ok(insts) => ps_facts_text(&insts, crate::gpu::recomp::fssm_wave64(f, code), unlinked),
        Err(e) => format!("its code does not decode ({e})"),
    }
}

/// The facts line of a pixel shader: what it does in all, its loops, and the inputs a two-pass
/// draw's record reader gives 0.
pub(super) fn ps_facts_text(insts: &[Decoded], wave64: bool, unlinked: &[String]) -> String {
    let all = Counts::of(insts);
    let lp = loops(insts);
    let mut s = format!("PS (two-pass mesh pass), {}; in all {}; {} loop(s)", if wave64 { "wave64" } else { "wave32" }, counts_text(&all), lp.len());
    for l in lp.iter().take(6) {
        s.push_str(&format!("; loop +{:#x}..+{:#x} by {}: {}", l.start, l.end, l.branch.to_lowercase(), counts_text(&l.counts)));
    }
    if lp.len() > 6 {
        s.push_str(&format!("; {} more loop(s)", lp.len() - 6));
    }
    if all.stores + all.atomics + all.depth_exports > 0 {
        s.push_str("; writes memory or exports depth: drawn without an early depth test, so every covered pixel runs it (overdraw costs in full)");
    }
    if unlinked.is_empty() {
        s.push_str("; every input has a mesh output");
    } else {
        s.push_str(&format!("; inputs no mesh output has (read as 0): {}", unlinked.join(", ")));
        if !lp.is_empty() {
            s.push_str(" - a loop counted or stepped by such an input runs to its budget (65 536 passes a lane)");
        }
    }
    s
}

/// The facts of the program with dump hash `hash`, if noted.
pub(super) fn of(hash: u64) -> Option<String> {
    FACTS.lock().unwrap().as_ref()?.get(&hash).cloned()
}

/// The facts line of a console CS (`FSPX` or FSSM hardware stage 6) or MS (NGG, stage 7) container.
fn facts_of_blob(blob: &[u8], split_device: bool) -> String {
    use crate::gpu::recomp::Mode;
    let of_code = |code: &[u8], threads: u32, wave64: bool, mesh: bool| match decode_all(code) {
        Ok(insts) => facts_text(&insts, threads, wave64, mesh, split_device),
        Err(e) => format!("its code does not decode ({e})"),
    };
    if let Some(f) = crate::gpu::recomp::pso::fspx(blob) {
        let threads = f.threads.iter().map(|&t| t.max(1)).product();
        return of_code(f.code, threads, crate::gpu::recomp::detect_wave64(f.code), false);
    }
    let not_read = || "not a console CS or MS container XCL reads".to_string();
    let Some(sh) = crate::gpu::xbox::parse(blob) else { return not_read() };
    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 6 || s.hw == 7)) else { return not_read() };
    let (threads, mesh) = match crate::gpu::recomp::interface(blob, &sh, f) {
        Some(Mode::Compute(cs)) => (cs.threads.iter().map(|&t| t.max(1)).product(), false),
        Some(Mode::Mesh(ms)) => (ms.threads.max(1), true),
        _ => return not_read(),
    };
    let Some(code) = f.programs.first().and_then(|p| f.data.get(p.offset..p.offset.checked_add(p.len)?)) else { return not_read() };
    of_code(code, threads, crate::gpu::recomp::fssm_wave64(f, code), mesh)
}

fn decode_all(code: &[u8]) -> Result<Vec<Decoded>, String> {
    let mut insts = Vec::new();
    let mut off = 0usize;
    while off + 4 <= code.len() {
        let d = rdna2::decode(&code[off..], off as u64).map_err(|e| format!("+{off:#x}: {e:?}"))?;
        off += d.len;
        let end = matches!(d.inst.name, "S_ENDPGM" | "S_ENDPGM_SAVED" | "S_ENDPGM_ORDERED_PS_DONE");
        insts.push(d);
        // (constant data may follow the last s_endpgm; a backward branch never targets it)
        if end && !insts.iter().any(|i| rdna2::branch_target(i).is_some_and(|t| t >= off as u64)) {
            break;
        }
    }
    rdna2::resolve_far_jumps(&mut insts);
    Ok(insts)
}

/// What one instruction does that the facts count.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Counts {
    pub insts: u32,
    /// `s_memtime` / `s_memrealtime` (0 on the PC)
    pub clock: u32,
    pub sleep: u32,
    /// loads from memory (scalar, buffer, global, flat, image), of them with GLC / DLC
    pub loads: u32,
    pub glc_loads: u32,
    /// the GLC / DLC loads by kind: scalar, buffer (MUBUF / MTBUF), global / flat, image (which
    /// path a poll takes: `XCL_COHERENT_POLL` reads an image one through a coherent UAV view)
    pub glc_kinds: [u32; 4],
    /// memory stores (buffer, global, flat, image; not scratch)
    pub stores: u32,
    /// `exp mrtz`: a pixel shader that exports depth (no early depth test)
    pub depth_exports: u32,
    pub atomics: u32,
    /// GDS: `ds_*` with GDS set, `ds_ordered_count`, `ds_gws_*`
    pub gds: u32,
    pub barriers: u32,
    pub lds: u32,
    /// `v_readlane` / `v_readfirstlane` (a meeting of the halves in the split form)
    pub lane_reads: u32,
    /// compares into a mask (a meeting unless only read lane by lane)
    pub masks: u32,
    pub sendmsg: u32,
}

impl Counts {
    fn add(&mut self, d: &Decoded) {
        let n = d.inst.name;
        let enc = d.enc.name;
        self.insts += 1;
        let bit = |f: &str| rdna2::field_value(d.enc, &d.words, f) == Some(1);
        match n {
            "S_MEMTIME" | "S_MEMREALTIME" => self.clock += 1,
            "S_SLEEP" => self.sleep += 1,
            "S_BARRIER" => self.barriers += 1,
            "S_SENDMSG" | "S_SENDMSGHALT" => self.sendmsg += 1,
            "V_READLANE_B32" | "V_READFIRSTLANE_B32" => self.lane_reads += 1,
            _ => {}
        }
        let memory = matches!(enc, "ENC_SMEM" | "ENC_MUBUF" | "ENC_MTBUF" | "ENC_MIMG" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH");
        if memory && n.contains("ATOMIC") {
            self.atomics += 1;
        } else if memory && (n.contains("LOAD") || n.starts_with("IMAGE_SAMPLE") || n.starts_with("IMAGE_GATHER")) && n != "S_MEMTIME" {
            self.loads += 1;
            if bit("GLC") || bit("DLC") {
                self.glc_loads += 1;
                let kind = match enc {
                    "ENC_SMEM" => 0,
                    "ENC_MUBUF" | "ENC_MTBUF" => 1,
                    "ENC_MIMG" => 3,
                    _ => 2,
                };
                self.glc_kinds[kind] += 1;
            }
        } else if memory && enc != "ENC_FLAT_SCRATCH" && n.contains("STORE") {
            self.stores += 1;
        }
        if enc == "ENC_EXP" && rdna2::field_value(d.enc, &d.words, "TGT") == Some(8) {
            self.depth_exports += 1;
        }
        if enc == "ENC_DS" {
            if bit("GDS") || n.starts_with("DS_GWS") || n == "DS_ORDERED_COUNT" {
                self.gds += 1;
            } else if crate::gpu::dxil::kernel::real_lds_access(d) {
                self.lds += 1;
                if !["DS_READ", "DS_WRITE", "DS_LOAD", "DS_STORE", "DS_APPEND", "DS_CONSUME", "DS_NOP"].iter().any(|p| n.starts_with(p)) {
                    self.atomics += 1;
                }
            }
        }
        if n.starts_with("V_CMP") && !n.starts_with("V_CMPX") {
            self.masks += 1;
        }
    }

    fn of(insts: &[Decoded]) -> Counts {
        let mut c = Counts::default();
        for d in insts {
            c.add(d);
        }
        c
    }

    /// What can keep a loop from ending on the PC, worst first ("" when none).
    fn suspicion(&self) -> u32 {
        (self.clock > 0) as u32 * 16 + (self.gds > 0) as u32 * 8 + (self.glc_loads > 0) as u32 * 4 + (self.sleep > 0) as u32 * 2 + (self.atomics > 0) as u32
    }
}

/// A loop: from a backward branch's target to the branch, and the branch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Loop {
    pub start: u64,
    pub end: u64,
    pub branch: &'static str,
    pub counts: Counts,
}

/// The loops of `insts` (one per backward branch), the most suspicious first.
pub(super) fn loops(insts: &[Decoded]) -> Vec<Loop> {
    let mut v: Vec<Loop> = insts
        .iter()
        .filter_map(|d| {
            let t = rdna2::branch_target(d)?;
            (t <= d.pc).then(|| {
                let body: Vec<&Decoded> = insts.iter().filter(|i| i.pc >= t && i.pc <= d.pc).collect();
                let mut c = Counts::default();
                for i in body {
                    c.add(i);
                }
                Loop { start: t, end: d.pc, branch: d.inst.name, counts: c }
            })
        })
        .collect();
    v.sort_by(|a, b| b.counts.suspicion().cmp(&a.counts.suspicion()).then(a.start.cmp(&b.start)));
    v
}

fn counts_text(c: &Counts) -> String {
    let mut parts = vec![format!("{} insts", c.insts)];
    let kinds: Vec<String> = c.glc_kinds.iter().zip(["scalar", "buffer", "global/flat", "image"]).filter(|(&k, _)| k > 0).map(|(k, w)| format!("{k} {w}")).collect();
    let glc = if kinds.is_empty() { "GLC/DLC loads".to_string() } else { format!("GLC/DLC loads ({})", kinds.join(", ")) };
    for (n, what) in [
        (c.clock, "s_memtime/s_memrealtime (0 on the PC)"),
        (c.sleep, "s_sleep"),
        (c.gds, "GDS ops"),
        (c.glc_loads, glc.as_str()),
        (c.loads, "loads"),
        (c.stores, "stores"),
        (c.depth_exports, "depth exports"),
        (c.atomics, "atomics"),
        (c.barriers, "s_barrier"),
        (c.lds, "LDS accesses"),
        (c.lane_reads, "lane reads"),
        (c.masks, "compares into masks"),
        (c.sendmsg, "s_sendmsg"),
    ] {
        if n > 0 {
            parts.push(format!("{n} {what}"));
        }
    }
    parts.join(", ")
}

/// The facts line of a program: its wave form on this device, what it does in all, and its loops.
pub(super) fn facts_text(insts: &[Decoded], threads: u32, wave64: bool, mesh: bool, split_device: bool) -> String {
    let form = if !wave64 {
        "wave32".to_string()
    } else if !split_device {
        "wave64 (native)".to_string()
    } else if threads <= 32 {
        "wave64 split, no upper half (32 threads or fewer)".to_string()
    } else {
        let reasons = crate::gpu::dxil::kernel::split_reasons(insts, threads, !mesh);
        if reasons.is_empty() {
            "wave64 on 32 lanes: lone halves in the direct translator (split form in the HLSL path)".to_string()
        } else {
            format!("wave64 split in halves (not lone: {})", reasons.into_iter().collect::<Vec<_>>().join(", "))
        }
    };
    let all = Counts::of(insts);
    let lp = loops(insts);
    let mut s = format!(
        "{} of {threads} threads a group, {form}; in all {}; {} loop(s)",
        if mesh { "MS (two-pass compute pass)" } else { "CS" },
        counts_text(&all),
        lp.len()
    );
    for l in lp.iter().take(6) {
        s.push_str(&format!("; loop +{:#x}..+{:#x} by {}: {}", l.start, l.end, l.branch.to_lowercase(), counts_text(&l.counts)));
    }
    if lp.len() > 6 {
        s.push_str(&format!("; {} more loop(s)", lp.len() - 6));
    }
    let waits = crate::gpu::recomp::cross_group_wait_loads(insts);
    if !waits.is_empty() {
        s.push_str(&format!(
            "; {} GLC/DLC load(s) in loops of a program that writes memory: waits on other groups' stores{}",
            waits.len(),
            if crate::gpu::recomp::emit::coherent_poll_wanted() {
                " (XCL_COHERENT_POLL: coherent views, device fences, never cut into a dispatch chain)"
            } else {
                " (XCL_COHERENT_POLL=0: as plain loads, and may be cut into a dispatch chain)"
            }
        ));
    }
    if lp.iter().any(|l| l.counts.clock > 0) {
        s.push_str(" - a loop reads the clock, which is 0 on the PC: if it ends on time passing it runs to its budget (65 536 passes a lane)");
    } else if lp.iter().any(|l| l.counts.gds > 0 || l.counts.glc_loads > 0 || l.counts.sleep > 0) {
        s.push_str(" - a loop polls memory (GLC/GDS/s_sleep): if what it waits for never comes on the PC it runs to its budget (65 536 passes a lane)");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn enc(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// A loop timed by the clock is named first, with its branch and what it holds.
    #[test]
    fn a_loop_on_the_clock_is_named() {
        // 0: s_memtime s[0:1]   (SMEM op 0x24: 0xf4900000 | sdata << 6)
        // 8: s_cmp_eq_u32 s0, s0 (SOPC 0xbf06_0000 | s1 << 8 | s0)
        // c: s_cbranch_scc1 -4  (back to 0)
        // 10: s_endpgm
        let code = enc(&[0xf490_0000, 0xfa00_0000, 0xbf06_0000, 0xbf85_fffc, 0xbf81_0000]);
        let insts = decode_all(&code).unwrap();
        assert!(insts.iter().any(|d| d.inst.name == "S_MEMTIME"), "{:?}", insts.iter().map(|d| d.inst.name).collect::<Vec<_>>());
        let l = loops(&insts);
        assert_eq!(l.len(), 1);
        assert_eq!((l[0].start, l[0].branch, l[0].counts.clock), (0, "S_CBRANCH_SCC1", 1));
        let t = facts_text(&insts, 64, true, false, true);
        assert!(t.contains("1 loop(s)") && t.contains("reads the clock"), "{t}");
    }

    /// A wave32 CS whose loop polls an image with GLC and that stores after it: the GLC load's kind
    /// and the store are counted, and the line says it waits on other groups.
    #[test]
    fn a_cross_group_image_poll_is_named() {
        use crate::gpu::rdna2::encode;
        let load = encode("IMAGE_LOAD", "ENC_MIMG", &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 1), ("DMASK", 1), ("DIM", 1), ("GLC", 1)], None).unwrap();
        let cmp = encode("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 4)], None).unwrap();
        let words = (load.len() + cmp.len()) / 4 + 1;
        let mut code = [load, cmp].concat();
        code.extend(encode("S_CBRANCH_VCCNZ", "ENC_SOPP", &[("SIMM16", (0x1_0000 - words) as u64)], None).unwrap());
        code.extend(encode("IMAGE_STORE", "ENC_MIMG", &[("VDATA", 4), ("VADDR", 0), ("SRSRC", 1), ("DMASK", 1), ("DIM", 1)], None).unwrap());
        code.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        let insts = decode_all(&code).unwrap();
        let c = Counts::of(&insts);
        assert_eq!((c.glc_loads, c.glc_kinds, c.stores), (1, [0, 0, 0, 1], 1));
        let t = facts_text(&insts, 32, false, false, true);
        assert!(t.contains("1 GLC/DLC loads (1 image)") && t.contains("1 stores"), "{t}");
        assert!(t.contains("waits on other groups' stores"), "{t}");
    }

    /// A pixel shader's line names its loops and the inputs the record reader gives 0.
    #[test]
    fn a_ps_line_names_its_loops_and_unlinked_inputs() {
        let code = enc(&[0xf490_0000, 0xfa00_0000, 0xbf06_0000, 0xbf85_fffc, 0xbf81_0000]);
        let insts = decode_all(&code).unwrap();
        let t = ps_facts_text(&insts, false, &["COLOR3".to_string()]);
        assert!(t.starts_with("PS (two-pass mesh pass), wave32") && t.contains("1 loop(s)"), "{t}");
        assert!(t.contains("read as 0): COLOR3") && t.contains("runs to its budget"), "{t}");
        assert!(ps_facts_text(&insts, true, &[]).contains("every input has a mesh output"));
    }
}

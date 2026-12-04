//! De-scalarize RDNA2 sampler (`S#`) waterfall self-loops into single-pass SM 6.6
//! non-uniform heap sampler lookups (`SamplerDescriptorHeap[NonUniformResourceIndex(...)]`).
//!
//! RDNA2 hardware requires `SSAMP` on `ENC_MIMG` to be wave-uniform, so console shaders
//! wrap per-lane sampler descriptors `v[vb..vb+3]` in a self-loop:
//! ```text
//! loop:
//!   v_readfirstlane_b32 s[sb+0..sb+3], v[vb+0..vb+3]
//!   v_cmp_eq_u64        vcc, s[sb+0:sb+1], v[vb+0:vb+1]
//!   v_cmp_eq_u64        s[tmp], s[sb+2:sb+3], v[vb+2:vb+3]
//!   s_and_b64           s[tmp], vcc, s[tmp]
//!   s_and_saveexec_b64  s[iter], s[tmp]
//!   ... (uniform s_load* + image_sample* using s[sb..sb+3] as SSAMP) ...
//!   s_xor_b64           exec, exec, s[iter]
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b64           exec, s[save]
//! ```
//! Because XCL's Direct DXIL backend already lowers dynamic `SSAMP` via
//! `SamplerDescriptorHeap[NonUniformResourceIndex(s3 & SAMPLER_HEAP_MASK)]`, the entire
//! waterfall loop (and its cross-half split-wave64 exchanges and backward CFG edge) can be
//! collapsed into straight-line execution reading the lane's own S# from `v[vb..vb+3]`
//! directly when none of the waterfall's scalar temporaries are live out of the loop.
//!
//! Once collapsed, the `v_readfirstlane` writes to `s[sb..sb+3]` are gone, so every S# word
//! the lowering reads (word 3 for the heap index and border color, words 0-2 for the address
//! modes, LOD bias, min/max LOD and mip filter of the emulated `image_gather4_l`) must come
//! from `v[vb+k]` (`Lw::mimg_sword`), never from the stale SGPRs. `XCL_WATERFALL_LANE_SWORDS=0`
//! instead leaves loops whose body has an `image_gather4*` (the only lowering that reads words
//! 0-2) uncollapsed; `XCL_WATERFALL_COLLAPSE=0` collapses none.
//!
//! 2. **1-dword bindless index waterfall (single or nested outer/inner pairs, wave32 or wave64):**
//! ```text
//!   s_mov_b64           s[rem], exec
//!   s_mov_b64           s[save], exec
//! loop:
//!   v_readfirstlane_b32 s_key, v_key
//!   v_cmpx_eq_u32       s_key, v_key
//!   s_load_dwordx8      s[t0..t7], s[base], s_key
//!   image_sample*       v_dst, v_uv, s[t0..t7], s[s0..s3]
//!   s_andn2_wrexec_b64  s[rem], s[rem]
//!   s_cbranch_execnz    loop
//! fallthrough:
//!   s_mov_b64           exec, s[save]
//! ```
//!
//! Because XCL's Direct DXIL backend already represents every SGPR as a per-lane SSA
//! value and lowers dynamic `SRSRC`/`SSAMP` via `NonUniformResourceIndex` heap handles,
//! pure waterfall loops (no side effects, no loop-carried scalar state, no live-out
//! waterfall temporaries) collapse cleanly into straight-line single-pass execution.
//! Nested pairs (e.g. outer sampler offset + inner texture offset) collapse bottom-up
//! via a fixpoint pass.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::gpu::rdna2::{self, Decoded, Variant};

use super::cfg::{Cfg, Term};

const VCC_LO: u64 = 106;
const M0_REG: u64 = 124;
const EXEC_LO: u64 = 126;
const SCC_REG: u64 = 200;

/// Zero-allocation bitset of scalar regs `0..=127` (`s0..s105`, `VCC`, `M0`, `EXEC`) + `SCC`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ScalarSet {
    regs: u128,
    scc: bool,
}

impl ScalarSet {
    #[inline]
    fn insert(&mut self, r: u64) {
        if r < 128 {
            self.regs |= 1u128 << r;
        } else if r == SCC_REG {
            self.scc = true;
        }
    }

    #[inline]
    fn contains(&self, r: u64) -> bool {
        if r < 128 {
            (self.regs >> r) & 1 != 0
        } else if r == SCC_REG {
            self.scc
        } else {
            false
        }
    }

    #[inline]
    fn union(self, other: Self) -> Self {
        Self {
            regs: self.regs | other.regs,
            scc: self.scc | other.scc,
        }
    }

    #[inline]
    fn diff(self, other: Self) -> Self {
        Self {
            regs: self.regs & !other.regs,
            scc: self.scc && !other.scc,
        }
    }

    #[inline]
    fn is_disjoint(self, other: Self) -> bool {
        (self.regs & other.regs) == 0 && !(self.scc && other.scc)
    }
}

/// Result of waterfall loop collapse.
#[derive(Default, Debug, Clone)]
pub struct Collapsed {
    /// 4-dword sampler (`S#`) waterfall: `mimg_pc -> vgpr_index_of_s3`.
    pub ssamp_vgpr: BTreeMap<u64, u64>,
    /// 1-dword bindless waterfall: `v_readfirstlane_b32` PCs lowered as per-lane `dst = src`.
    pub rfl_per_lane: BTreeSet<u64>,
}

fn field(d: &Decoded, name: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, name)
}

fn is_noop(name: &str) -> bool {
    matches!(
        name,
        "S_NOP" | "V_NOP" | "S_WAITCNT" | "S_WAITCNT_VSCNT" | "S_WAITCNT_DEPCTR" | "S_CLAUSE"
    )
}

/// Scalar registers + VCC (106/107) + EXEC (126/127) + SCC (200) read and written by `d`.
fn scalar_uses_defs(d: &Decoded) -> (Vec<u64>, Vec<u64>) {
    let (mut r, mut w) = rdna2::sgpr_uses(d);
    for o in d.ienc.operands {
        if !o.implicit {
            continue;
        }
        if o.ty.contains("VCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(VCC_LO);
            dst.push(VCC_LO + 1);
        } else if o.ty.contains("SCC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(SCC_REG);
        } else if o.ty.contains("EXEC") {
            let dst = if o.output { &mut w } else { &mut r };
            dst.push(EXEC_LO);
            dst.push(EXEC_LO + 1);
        }
    }
    if d.enc.name == "ENC_VOPC" {
        if d.inst.name.starts_with("V_CMPX_") {
            r.push(EXEC_LO);
            r.push(EXEC_LO + 1);
            w.push(EXEC_LO);
            w.push(EXEC_LO + 1);
        } else {
            w.push(VCC_LO);
            w.push(VCC_LO + 1);
        }
    } else if d.inst.name.starts_with("V_CMPX_") {
        r.push(EXEC_LO);
        r.push(EXEC_LO + 1);
        w.push(EXEC_LO);
        w.push(EXEC_LO + 1);
    }
    match d.inst.name {
        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => {
            r.push(VCC_LO);
            r.push(VCC_LO + 1);
        }
        "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" => r.push(SCC_REG),
        "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ" => {
            r.push(EXEC_LO);
            r.push(EXEC_LO + 1);
        }
        _ => {}
    }
    (r, w)
}

/// (`ScalarSet` form, for the 1-dword collapse) Backward dataflow liveness of scalar regs (0..128) + SCC (200) at each block's entry.
fn scalar_live_set(cfg: &Cfg) -> Vec<ScalarSet> {
    let n = cfg.blocks.len();
    let mut use_b = vec![ScalarSet::default(); n];
    let mut def_b = vec![ScalarSet::default(); n];
    for &b in &cfg.rpo {
        let blk = &cfg.blocks[b];
        let mut iter = blk.insts.iter().copied().collect::<Vec<_>>();
        if let Term::Cond(br, _, _) = blk.term {
            iter.push(br);
        }
        for idx in iter {
            let (uses, defs) = scalar_uses_defs(&cfg.insts[idx]);
            for u in uses {
                if !def_b[b].contains(u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
    }
    let mut live_in = vec![ScalarSet::default(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let out = match cfg.blocks[b].term {
                Term::Jump(t) => live_in[t],
                Term::Cond(_, t, f) => live_in[t].union(live_in[f]),
                Term::End => ScalarSet::default(),
            };
            let new_in = use_b[b].union(out.diff(def_b[b]));
            if new_in != live_in[b] {
                live_in[b] = new_in;
                changed = true;
            }
        }
    }
    live_in
}

/// Backward dataflow liveness of scalar regs (0..128) + SCC (200) at each block's entry.
fn scalar_live_in(cfg: &Cfg) -> Vec<HashSet<u64>> {
    let n = cfg.blocks.len();
    let mut use_b = vec![HashSet::new(); n];
    let mut def_b = vec![HashSet::new(); n];
    for (b, blk) in cfg.blocks.iter().enumerate() {
        let mut iter = blk.insts.iter().copied().collect::<Vec<_>>();
        if let Term::Cond(br, _, _) = blk.term {
            iter.push(br);
        }
        for idx in iter {
            let (uses, defs) = scalar_uses_defs(&cfg.insts[idx]);
            for u in uses {
                if !def_b[b].contains(&u) {
                    use_b[b].insert(u);
                }
            }
            for df in defs {
                def_b[b].insert(df);
            }
        }
    }
    let mut live_in = vec![HashSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in cfg.rpo.iter().rev() {
            let mut out = HashSet::new();
            match cfg.blocks[b].term {
                Term::Jump(t) => out.extend(&live_in[t]),
                Term::Cond(_, t, f) => {
                    out.extend(&live_in[t]);
                    out.extend(&live_in[f]);
                }
                Term::End => {}
            }
            let mut new_in = use_b[b].clone();
            for r in out {
                if !def_b[b].contains(&r) {
                    new_in.insert(r);
                }
            }
            if new_in != live_in[b] {
                live_in[b] = new_in;
                changed = true;
            }
        }
    }
    live_in
}

/// Match `v_cmp_eq_u64` comparing 64-bit SGPR pair `s_base` and 64-bit VGPR pair `v_base`.
/// Returns the destination scalar pair register (106 for VOPC implicit VCC, or SDST for VOP3).
fn match_vcmp_eq_u64(d: &Decoded, s_base: u64, v_base: u64) -> Option<u64> {
    if d.inst.name != "V_CMP_EQ_U64" || d.variant != Variant::Plain {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let s1 = if is_vopc {
        field(d, "VSRC1")?
    } else {
        field(d, "SRC1")?
    };
    let pair_matches = (s0 == s_base && s1 == 256 + v_base) || (s1 == s_base && s0 == 256 + v_base);
    // In VOPC, VSRC1 is a raw VGPR index (0..255), whereas in VOP3 VGPRs are 256..511.
    let vopc_matches = is_vopc && s0 == s_base && s1 == v_base;
    if !pair_matches && !vopc_matches {
        return None;
    }
    if is_vopc {
        Some(VCC_LO)
    } else {
        field(d, "VDST").or_else(|| field(d, "SDST"))
    }
}

/// Whether a collapsed waterfall's MIMGs read all four S# words per lane from `v[vb..vb+3]`
/// (`XCL_WATERFALL_LANE_SWORDS`, default on). Off, loops whose lowering would read S# words
/// 0-2 are not collapsed at all.
fn lane_swords() -> bool {
    std::env::var("XCL_WATERFALL_LANE_SWORDS").map_or(true, |v| v.trim() != "0")
}

/// Whether the Direct DXIL lowering of `name` reads S# words 0-2 (`Lw::mimg_gather4_lod`,
/// taken by the explicit-LOD gathers; every gather is counted, a superset).
fn reads_sword_0_2(name: &str) -> bool {
    name.starts_with("IMAGE_GATHER4")
}

/// Collapse 4-dword sampler (`S#`) waterfall self-loops (`collapse_with`) and 1-dword
/// bindless waterfall loops, nested outer/inner pairs included (`collapse_bindless`), in `cfg`:
/// what is left of either may be the other's (`XCL_WATERFALL_COLLAPSE=0` collapses none).
pub fn collapse(cfg: &mut Cfg) -> Collapsed {
    #[cfg(test)]
    if TEST_DISABLE.with(std::cell::Cell::get) {
        return Collapsed::default();
    }
    if std::env::var("XCL_WATERFALL_COLLAPSE").is_ok_and(|v| v.trim() == "0") {
        return Collapsed::default();
    }
    let lane_swords = lane_swords();
    let mut out = Collapsed::default();
    loop {
        out.ssamp_vgpr.extend(collapse_with(cfg, lane_swords));
        if !collapse_bindless(cfg, &mut out.rfl_per_lane) {
            break;
        }
    }
    out
}

#[cfg(test)]
std::thread_local! {
    static TEST_DISABLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The 1-dword bindless waterfall self-loops of `cfg`, collapsed one at a time to a fixed
/// point (a collapsed inner loop can make its outer loop a self-loop). Whether any was.
fn collapse_bindless(cfg: &mut Cfg, rfl_per_lane: &mut BTreeSet<u64>) -> bool {
    let mut any = false;
    loop {
        let mut live_in: Option<Vec<ScalarSet>> = None;
        let mut progress = false;

        let blocks: Vec<usize> = cfg.rpo.clone();
        for b in blocks {
            if !cfg.headers.contains(&b) {
                continue;
            }
            let Term::Cond(br_idx, taken, fallthrough) = cfg.blocks[b].term else {
                continue;
            };
            if taken != b || fallthrough == b {
                continue;
            }
            if cfg.insts[br_idx].inst.name != "S_CBRANCH_EXECNZ" {
                continue;
            }

            let active: Vec<usize> = cfg.blocks[b]
                .insts
                .iter()
                .copied()
                .filter(|&i| !is_noop(cfg.insts[i].inst.name))
                .collect();

            let live = live_in.get_or_insert_with(|| scalar_live_set(cfg));

            if let Some(m) = try_collapse_1dword_bindless(cfg, b, fallthrough, &active, live, rfl_per_lane) {
                rfl_per_lane.insert(m.rfl_pc);
                cfg.blocks[b].insts = m.new_insts;
                cfg.blocks[b].term = Term::Jump(fallthrough);
                cfg.blocks[b].preds.retain(|&p| p != b);
                cfg.headers.remove(&b);
                try_merge_into_outer_header(cfg, b, fallthrough, m.width, m.rem_reg, m.fall_exec);
                progress = true;
                break;
            }
        }

        if !progress {
            return any;
        }
        any = true;
    }
}

fn collapse_with(cfg: &mut Cfg, lane_swords: bool) -> BTreeMap<u64, u64> {
    let mut ssamp_vgpr = BTreeMap::new();
    let mut live_in = None;
    let mut collapsed_blocks = Vec::new();

    for b in 0..cfg.blocks.len() {
        let Term::Cond(br_idx, taken, fallthrough) = cfg.blocks[b].term else { continue };
        if taken != b || fallthrough == b {
            continue;
        }
        if cfg.insts[br_idx].inst.name != "S_CBRANCH_EXECNZ" {
            continue;
        }
        // Fallthrough must immediately restore EXEC (e.g. `s_mov_b64 exec, s[save]`) so leaving
        // EXEC intact at the end of `b` produces the exact same EXEC after `fallthrough`'s restore.
        let restores_exec = cfg.blocks[fallthrough]
            .insts
            .iter()
            .map(|&i| &cfg.insts[i])
            .find(|d| !is_noop(d.inst.name))
            .is_some_and(|d| {
                matches!(d.inst.name, "S_MOV_B64" | "S_MOV_B32")
                    && field(d, "SDST") == Some(EXEC_LO)
            });
        if !restores_exec {
            continue;
        }

        // Collect non-noop instructions of the self-loop block.
        let active: Vec<usize> = cfg.blocks[b]
            .insts
            .iter()
            .copied()
            .filter(|&i| !is_noop(cfg.insts[i].inst.name))
            .collect();
        // Need at least: 4 readfirstlane + 2 v_cmp_eq_u64 + 1 s_and + 1 s_and_saveexec + 1 mimg + 1 s_xor = 10.
        if active.len() < 10 {
            continue;
        }

        // 1. Prefix: 4× `V_READFIRSTLANE_B32 s[sb+k], v[vb+k]` (consecutive aligned SGPRs, any 4 VGPRs).
        let mut rfl = [(0u64, 0u64); 4];
        let mut ok = true;
        for k in 0..4 {
            let d = &cfg.insts[active[k]];
            if d.inst.name != "V_READFIRSTLANE_B32" || d.variant != Variant::Plain {
                ok = false;
                break;
            }
            let (Some(sd), Some(src)) = (field(d, "VDST"), field(d, "SRC0")) else {
                ok = false;
                break;
            };
            if sd >= 104 || src < 256 {
                ok = false;
                break;
            }
            rfl[k] = (sd, src - 256);
        }
        if !ok {
            continue;
        }
        let sb = rfl[0].0;
        let vb = rfl[0].1;
        if sb % 4 != 0
            || rfl[1] != (sb + 1, vb + 1)
            || rfl[2] != (sb + 2, vb + 2)
            || rfl[3] != (sb + 3, vb + 3)
        {
            continue;
        }

        // 2. Two `V_CMP_EQ_U64` comparing (sb..sb+1, vb..vb+1) and (sb+2..sb+3, vb+2..vb+3).
        let (Some(c0), Some(c1)) = (
            match_vcmp_eq_u64(&cfg.insts[active[4]], sb, vb),
            match_vcmp_eq_u64(&cfg.insts[active[5]], sb + 2, vb + 2),
        ) else {
            continue;
        };

        // 3. `S_AND_B64` combining `c0` and `c1` into `mask_reg`.
        let and_d = &cfg.insts[active[6]];
        if and_d.inst.name != "S_AND_B64" {
            continue;
        }
        let (Some(mask_reg), Some(a0), Some(a1)) = (field(and_d, "SDST"), field(and_d, "SSRC0"), field(and_d, "SSRC1")) else {
            continue;
        };
        if !((a0 == c0 && a1 == c1) || (a0 == c1 && a1 == c0)) {
            continue;
        }

        // 4. `S_AND_SAVEEXEC_B64 s[iter], mask_reg`.
        let save_d = &cfg.insts[active[7]];
        if save_d.inst.name != "S_AND_SAVEEXEC_B64" || field(save_d, "SSRC0") != Some(mask_reg) {
            continue;
        }
        let Some(iter_reg) = field(save_d, "SDST") else { continue };

        // 5. Footer: `S_XOR_B64 exec, exec, s[iter]`.
        let xor_d = &cfg.insts[*active.last().unwrap()];
        if xor_d.inst.name != "S_XOR_B64" || field(xor_d, "SDST") != Some(EXEC_LO) {
            continue;
        }
        let (Some(x0), Some(x1)) = (field(xor_d, "SSRC0"), field(xor_d, "SSRC1")) else { continue };
        if !((x0 == EXEC_LO && x1 == iter_reg) || (x1 == EXEC_LO && x0 == iter_reg)) {
            continue;
        }

        // 6. Validate body instructions `active[8..active.len()-1]`:
        //    only uniform SMEM loads and `ENC_MIMG` sampling/gather ops using `SSAMP = sb / 4`.
        let body = &active[8..active.len() - 1];
        if body.is_empty() {
            continue;
        }
        let mut mimg_pcs = Vec::new();
        let mut body_ok = true;
        for &idx in body {
            let d = &cfg.insts[idx];
            if d.enc.name == "ENC_MIMG" {
                if d.inst.name.starts_with("IMAGE_BVH") || d.inst.name.starts_with("IMAGE_ATOMIC") {
                    body_ok = false;
                    break;
                }
                let Some(ssamp) = field(d, "SSAMP") else {
                    body_ok = false;
                    break;
                };
                if ssamp * 4 != sb {
                    body_ok = false;
                    break;
                }
                // without per-lane S# words, only MIMGs whose lowering reads just word 3
                if !lane_swords && reads_sword_0_2(d.inst.name) {
                    body_ok = false;
                    break;
                }
                // SRSRC must not overlap `sb..sb+4`.
                if let Some(srsrc) = field(d, "SRSRC") {
                    let sr = srsrc * 4;
                    if sr < sb + 4 && sr + 8 > sb {
                        body_ok = false;
                        break;
                    }
                }
                // MIMG must not overwrite `vb..vb+4` (in case there are multiple MIMGs in one body).
                let (_, vdefs) = rdna2::vgpr_uses(d);
                if vdefs.iter().any(|&v| v >= vb && v < vb + 4) {
                    body_ok = false;
                    break;
                }
                mimg_pcs.push(d.pc);
            } else if d.enc.name == "ENC_SMEM" && d.inst.name.starts_with("S_") && d.inst.name.contains("LOAD") {
                let (suses, sdefs) = scalar_uses_defs(d);
                if suses.iter().any(|&s| (s >= sb && s < sb + 4) || (s >= iter_reg && s < iter_reg + 2))
                    || sdefs.iter().any(|&s| (s >= sb && s < sb + 4) || (s >= iter_reg && s < iter_reg + 2) || s == EXEC_LO || s == EXEC_LO + 1)
                {
                    body_ok = false;
                    break;
                }
            } else {
                body_ok = false;
                break;
            }
        }
        if !body_ok || mimg_pcs.is_empty() {
            continue;
        }

        // 7. None of the waterfall's scalar temporaries (sb..sb+4, c0..c0+2, c1..c1+2,
        //    mask_reg..mask_reg+2, iter_reg..iter_reg+2, SCC) may be live into `fallthrough`.
        let out_live = &live_in.get_or_insert_with(|| scalar_live_in(cfg))[fallthrough];
        let clobbered = [
            sb, sb + 1, sb + 2, sb + 3,
            c0, c0 + 1, c1, c1 + 1,
            mask_reg, mask_reg + 1,
            iter_reg, iter_reg + 1,
            SCC_REG,
        ];
        if clobbered.iter().any(|r| out_live.contains(r)) {
            continue;
        }

        // All preconditions proven: collapse the self-loop into straight-line body!
        for pc in mimg_pcs {
            ssamp_vgpr.insert(pc, vb);
        }
        collapsed_blocks.push((b, fallthrough, body.to_vec()));
    }

    for (b, fallthrough, body) in collapsed_blocks {
        cfg.blocks[b].insts = body;
        cfg.blocks[b].term = Term::Jump(fallthrough);
        cfg.blocks[b].preds.retain(|&p| p != b);
        cfg.headers.remove(&b);
    }
    ssamp_vgpr
}

/// Indexed waterfall loops of a pixel shader (`indexed`): the lowering runs them once, each
/// lane with its own index (`XCL_WATERFALL_LANE_OWN`), and caps every entry's passes
/// (`XCL_WATERFALL_CAP`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Indexed {
    /// `v_readfirstlane` pcs that give the lane its own value
    pub own_rfl: HashSet<u64>,
    /// `v_cmpx_eq_u32` pcs that leave EXEC as it is (every lane matches its own index)
    pub own_cmpx: HashSet<u64>,
    /// loop header block -> (the block that enters it, the latch block) of every loop that ends
    /// on `s_andn2_wrexec s[a], s[a]` + `s_cbranch_execnz` (`XCL_WATERFALL_CAP` caps them all)
    pub loops: BTreeMap<usize, (usize, usize)>,
    /// the headers of those that run once (`own_rfl`, `own_cmpx`)
    pub once: std::collections::BTreeSet<usize>,
    /// the latch's `s_andn2_wrexec` destination (the remaining-lanes mask) of each header
    pub remaining: BTreeMap<usize, u64>,
}

/// `XCL_WATERFALL_LANE_OWN` (on unless `0`): an indexed waterfall loop of a pixel shader runs
/// once, each lane with its own index, instead of once for every distinct index.
pub fn lane_own_wanted() -> bool {
    std::env::var("XCL_WATERFALL_LANE_OWN").map_or(true, |v| v.trim() != "0")
}

/// `XCL_WATERFALL_CAP` (default 64, `0` = none): the most passes an entry of an indexed
/// waterfall loop of a pixel shader may run. A waterfall needs at most one pass a lane; one
/// whose mask never empties (a helper lane's bit that no pass clears) otherwise ran to the
/// lane's whole loop budget of 65 536 passes.
pub fn cap() -> u32 {
    std::env::var("XCL_WATERFALL_CAP").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(64)
}

/// The cache tags of the waterfall switches when they are not at their defaults.
pub fn switch_tags() -> Vec<String> {
    let mut t = Vec::new();
    // (`XCL_WATERFALL_COLLAPSE=0`: neither the sampler nor the 1-dword bindless loops collapse)
    if std::env::var("XCL_WATERFALL_COLLAPSE").is_ok_and(|v| v.trim() == "0") {
        t.push("xcl-waterfall-collapse-0".to_string());
    }
    if !lane_own_wanted() {
        t.push("xcl-waterfall-lane-own-0".to_string());
    }
    let c = cap();
    if c != 64 {
        t.push(format!("xcl-waterfall-cap-{c}"));
    }
    t
}

fn writes_exec(d: &Decoded) -> bool {
    scalar_uses_defs(d).1.contains(&EXEC_LO)
}

/// A scalar register (or SCC / M0) whose value can carry from one pass to the next.
fn tracked(r: u64) -> bool {
    (r < 128 && r != EXEC_LO && r != EXEC_LO + 1 && r != 125) || r == SCC_REG
}

/// Finds the indexed waterfall loops of `cfg`, the console's form for a descriptor picked by a
/// per-lane index:
/// ```text
///   s_mov_b64 s[a:a+1], exec          (the block that enters the loop)
/// loop:
///   ... v_i = index ...
///   v_readfirstlane_b32 s_n, v_i
///   v_cmpx_eq_u32 s_n, v_i
///   ... s_load T# / S# at s_n, image_sample, inner waterfalls ...
///   s_andn2_wrexec_b64 s[a:a+1], s[a:a+1]
///   s_cbranch_execnz loop
/// ```
/// Each lane's pass is the one whose `s_n` equals its own index, so a loop whose body only reads
/// (scalar and buffer loads, samples, per-lane ALU, other such loops), carries no scalar value
/// from one pass to the next and leaves no such value behind gives every lane the same result
/// in a single pass with `s_n` = the lane's own `v_i`: `v_cmpx` then keeps EXEC, and the latch
/// leaves `s[a:a+1] & ~EXEC` = 0, as the console's last pass does. Descriptors from the heap
/// are already indexed per lane (`NonUniformResourceIndex`).
pub fn indexed(cfg: &Cfg) -> Indexed {
    let mut out = Indexed::default();
    let live_in = scalar_live_in(cfg);
    let n = cfg.blocks.len();
    // candidate back edges, inner (smaller) loops first
    let mut cands: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for t in 0..n {
        let Term::Cond(br, h, f) = cfg.blocks[t].term else { continue };
        if !cfg.headers.contains(&h) || f == h || cfg.insts[br].inst.name != "S_CBRANCH_EXECNZ" {
            continue;
        }
        if cfg.blocks[h].pc > cfg.blocks[t].pc {
            continue;
        }
        // the loop: the header and every block that reaches the latch without passing it
        let mut inside = vec![false; n];
        inside[h] = true;
        let mut stack = vec![t];
        while let Some(x) = stack.pop() {
            if !inside[x] {
                inside[x] = true;
                stack.extend(cfg.blocks[x].preds.iter().copied());
            }
        }
        let mut body: Vec<usize> = (0..n).filter(|&b| inside[b]).collect();
        body.sort_by_key(|&b| cfg.blocks[b].pc);
        cands.push((h, t, body));
    }
    cands.sort_by_key(|c| c.2.len());
    for (h, t, body) in cands {
        // (every such loop is capped: each pass takes the lanes of EXEC out of the mask, so a
        // working one runs at most a pass a lane)
        if let Some((p, a)) = wrexec_loop(cfg, h, t, &body) {
            out.loops.insert(h, (p, t));
            out.remaining.insert(h, a);
        }
        if let Some(found) = indexed_loop(cfg, &live_in, h, t, &body, &out) {
            out.own_rfl.insert(found.0);
            out.own_cmpx.insert(found.1);
            out.once.insert(h);
        }
    }
    out
}

/// A loop that ends on `s_andn2_wrexec s[a], s[a]` and `s_cbranch_execnz` back to its header,
/// entered from one block: (that block, `a`).
fn wrexec_loop(cfg: &Cfg, h: usize, t: usize, body: &[usize]) -> Option<(usize, u64)> {
    let last = cfg.blocks[t].insts.iter().copied().filter(|&i| !is_noop(cfg.insts[i].inst.name)).last()?;
    let wr = &cfg.insts[last];
    if !matches!(wr.inst.name, "S_ANDN2_WREXEC_B64" | "S_ANDN2_WREXEC_B32") {
        return None;
    }
    let a = field(wr, "SDST")?;
    if field(wr, "SSRC0")? != a || a >= 104 {
        return None;
    }
    let enter: Vec<usize> = cfg.blocks[h].preds.iter().copied().filter(|p| !body.contains(p)).collect();
    let [p] = enter[..] else { return None };
    Some((p, a))
}

/// One candidate loop (`indexed`): (`v_readfirstlane` pc, `v_cmpx` pc, entering block, `s_a`).
fn indexed_loop(cfg: &Cfg, live_in: &[HashSet<u64>], h: usize, t: usize, body: &[usize], known: &Indexed) -> Option<(u64, u64, usize, u64)> {
    let inside = |b: usize| body.contains(&b);
    // 1. the latch: `s_andn2_wrexec s[a], s[a]` last, then `s_cbranch_execnz header`
    let Term::Cond(_, _, exit) = cfg.blocks[t].term else { return None };
    let last = cfg.blocks[t].insts.iter().copied().filter(|&i| !is_noop(cfg.insts[i].inst.name)).last()?;
    let wr = &cfg.insts[last];
    if !matches!(wr.inst.name, "S_ANDN2_WREXEC_B64" | "S_ANDN2_WREXEC_B32") {
        return None;
    }
    let a = field(wr, "SDST")?;
    if field(wr, "SSRC0")? != a || a >= 104 {
        return None;
    }
    let wide = wr.inst.name.ends_with("_B64");
    // 2. one block enters the loop, and its last EXEC / s[a] write is `s_mov s[a], exec`
    let enter: Vec<usize> = cfg.blocks[h].preds.iter().copied().filter(|&p| !inside(p)).collect();
    let [p] = enter[..] else { return None };
    let mut saved = false;
    for &i in &cfg.blocks[p].insts {
        let d = &cfg.insts[i];
        let (_, defs) = scalar_uses_defs(d);
        if defs.contains(&a) || defs.contains(&EXEC_LO) {
            saved = matches!(d.inst.name, "S_MOV_B64" | "S_MOV_B32")
                && field(d, "SDST") == Some(a)
                && field(d, "SSRC0") == Some(EXEC_LO)
                && d.inst.name.ends_with(if wide { "_B64" } else { "_B32" });
        }
    }
    if !saved {
        return None;
    }
    // 3. the header: `v_readfirstlane s_n, v_i`, then `v_cmpx_eq_u32 s_n, v_i` with neither
    //    written in between, before any EXEC write
    let hdr: Vec<usize> = cfg.blocks[h].insts.iter().copied().filter(|&i| !is_noop(cfg.insts[i].inst.name)).collect();
    let r = hdr.iter().position(|&i| cfg.insts[i].inst.name == "V_READFIRSTLANE_B32")?;
    let rd = &cfg.insts[hdr[r]];
    if rd.variant != Variant::Plain {
        return None;
    }
    let (sn, vi) = (field(rd, "VDST")?, field(rd, "SRC0")?);
    if sn >= 104 || vi < 256 {
        return None;
    }
    let vi = vi - 256;
    if hdr[..r].iter().any(|&i| writes_exec(&cfg.insts[i])) {
        return None;
    }
    let mut cmpx = None;
    for &i in &hdr[r + 1..] {
        let d = &cfg.insts[i];
        if d.inst.name == "V_CMPX_EQ_U32" && d.variant == Variant::Plain {
            let (s0, s1) = if d.enc.name == "ENC_VOPC" {
                (field(d, "SRC0")?, 256 + field(d, "VSRC1")?)
            } else {
                (field(d, "SRC0")?, field(d, "SRC1")?)
            };
            if (s0 == sn && s1 == 256 + vi) || (s1 == sn && s0 == 256 + vi) {
                cmpx = Some(i);
            }
            break;
        }
        let (_, sdefs) = scalar_uses_defs(d);
        let (_, vdefs) = rdna2::vgpr_uses(d);
        if sdefs.contains(&sn) || sdefs.contains(&EXEC_LO) || vdefs.contains(&vi) {
            return None;
        }
    }
    let cmpx = cmpx?;
    // 4. what the loop holds, in program order: reads only, no lane crossing, EXEC written
    //    only by inner loops of this form and the saves / restores around them; forward
    //    edges but for the inner loops' own back edges
    let inner_latch = |b: usize| known.once.iter().any(|h| known.loops.get(h).is_some_and(|&(_, lt)| lt == b)) && b != t;
    for &b in body {
        let succ: Vec<usize> = match cfg.blocks[b].term {
            Term::Jump(x) => vec![x],
            Term::Cond(_, x, y) => vec![x, y],
            Term::End => return None,
        };
        for s in succ {
            if b == t && s == h {
                continue;
            }
            if !inside(s) {
                if b != t || s != exit {
                    return None;
                }
                continue;
            }
            if cfg.blocks[s].pc <= cfg.blocks[b].pc && !(inner_latch(b) && known.once.contains(&s)) {
                return None;
            }
        }
    }
    let mut defined: HashSet<u64> = HashSet::new();
    let mut region_defs: HashSet<u64> = HashSet::new();
    let mut seq: Vec<(usize, usize)> = Vec::new();
    for &b in body {
        for &i in &cfg.blocks[b].insts {
            seq.push((b, i));
        }
        if let Term::Cond(br, _, _) = cfg.blocks[b].term {
            seq.push((b, br));
        }
    }
    for &(_, i) in &seq {
        for r in scalar_uses_defs(&cfg.insts[i]).1 {
            if tracked(r) {
                region_defs.insert(r);
            }
        }
    }
    for &(b, i) in &seq {
        let d = &cfg.insts[i];
        let name = d.inst.name;
        let own = i == hdr[r] || i == cmpx || i == last;
        let inner = known.own_rfl.contains(&d.pc) || known.own_cmpx.contains(&d.pc) || (inner_latch(b) && matches!(name, "S_ANDN2_WREXEC_B64" | "S_ANDN2_WREXEC_B32" | "S_CBRANCH_EXECNZ"));
        if !own && !inner && !is_noop(name) {
            let enc = d.enc.name;
            let ok = match enc {
                "ENC_SMEM" => name.starts_with("S_LOAD") || name.starts_with("S_BUFFER_LOAD"),
                "ENC_MIMG" => !(name.starts_with("IMAGE_STORE") || name.starts_with("IMAGE_ATOMIC") || name.starts_with("IMAGE_BVH")),
                "ENC_MUBUF" => name.starts_with("BUFFER_LOAD"),
                "ENC_MTBUF" => name.starts_with("TBUFFER_LOAD"),
                "ENC_VINTRP" => true,
                "ENC_VOP1" | "ENC_VOP2" | "ENC_VOP3" | "ENC_VOP3P" | "ENC_VOPC" => {
                    matches!(d.variant, Variant::Plain | Variant::Sdwa)
                        && !name.starts_with("V_READLANE")
                        && !name.starts_with("V_WRITELANE")
                        && !name.starts_with("V_READFIRSTLANE")
                        && !name.starts_with("V_PERMLANE")
                        && !name.starts_with("V_CMPX")
                }
                "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPK" | "ENC_SOPC" => {
                    let save = matches!(name, "S_MOV_B64" | "S_MOV_B32") && field(d, "SSRC0") == Some(EXEC_LO);
                    let restore = matches!(name, "S_MOV_B64" | "S_MOV_B32") && field(d, "SDST") == Some(EXEC_LO);
                    save || restore || (!writes_exec(d) && !name.contains("PC_B64") && !name.contains("MOVREL") && !name.contains("SETREG") && !name.contains("GETREG"))
                }
                "ENC_SOPP" => matches!(name, "S_BRANCH" | "S_CBRANCH_SCC0" | "S_CBRANCH_SCC1" | "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" | "S_CBRANCH_EXECZ" | "S_CBRANCH_EXECNZ"),
                _ => false,
            };
            if !ok {
                return None;
            }
        }
        // a scalar value read before this pass wrote it, which a pass writes: carried
        let (uses, defs) = scalar_uses_defs(d);
        if i != last {
            for u in uses.into_iter().filter(|&u| tracked(u)) {
                if !defined.contains(&u) && region_defs.contains(&u) {
                    return None;
                }
            }
        }
        defined.extend(defs.into_iter().filter(|&r| tracked(r)));
    }
    // 5. nothing the passes wrote but the mask (0 after the loop either way) and SCC is read after it
    let out_live = &live_in[exit];
    let wa = if wide { [a, a + 1] } else { [a, a] };
    if region_defs.iter().any(|r| !wa.contains(r) && *r != SCC_REG && out_live.contains(r)) {
        return None;
    }
    Some((rd.pc, cfg.insts[cmpx].pc, p, a))
}

/// Match `v_cmpx_eq_u32` / `v_cmpx_eq_i32` comparing SGPR `s_key` and VGPR `v_key` (0..255).
fn match_vcmpx_eq_u32(d: &Decoded, s_key: u64, v_key: u64) -> bool {
    if !matches!(d.inst.name, "V_CMPX_EQ_U32" | "V_CMPX_EQ_I32") || d.variant != Variant::Plain {
        return false;
    }
    let Some(s0) = field(d, "SRC0") else {
        return false;
    };
    if d.enc.name == "ENC_VOPC" {
        s0 == s_key && field(d, "VSRC1") == Some(v_key)
    } else {
        let Some(s1) = field(d, "SRC1") else {
            return false;
        };
        (s0 == s_key && s1 == 256 + v_key) || (s1 == s_key && s0 == 256 + v_key)
    }
}

/// Match `v_cmp_eq_u32` / `v_cmp_eq_i32` comparing SGPR `s_key` and VGPR `v_key` (0..255).
/// Returns the destination scalar mask register (VCC_LO or SDST).
fn match_vcmp_eq_u32(d: &Decoded, s_key: u64, v_key: u64) -> Option<u64> {
    if !matches!(d.inst.name, "V_CMP_EQ_U32" | "V_CMP_EQ_I32") || d.variant != Variant::Plain {
        return None;
    }
    let s0 = field(d, "SRC0")?;
    let is_vopc = d.enc.name == "ENC_VOPC";
    let matched = if is_vopc {
        s0 == s_key && field(d, "VSRC1") == Some(v_key)
    } else {
        let s1 = field(d, "SRC1")?;
        (s0 == s_key && s1 == 256 + v_key) || (s1 == s_key && s0 == 256 + v_key)
    };
    if !matched {
        return None;
    }
    if is_vopc {
        Some(VCC_LO)
    } else {
        field(d, "VDST").or_else(|| field(d, "SDST"))
    }
}

/// Match `s_mov_b64/b32 dst, src` of width `w` (2 for B64, 1 for B32).
fn is_s_mov_width(d: &Decoded, w: u64) -> Option<(u64, u64)> {
    let want = if w == 2 { "S_MOV_B64" } else { "S_MOV_B32" };
    if d.inst.name != want {
        return None;
    }
    Some((field(d, "SDST")?, field(d, "SSRC0")?))
}

/// How `fallthrough` handles `EXEC` on loop exit.
#[derive(Clone, Copy, Debug)]
enum FallExec {
    /// Immediate `s_mov_b64/b32 exec, s[save]` in block `blk` at instruction position `pos`.
    Restores { blk: usize, pos: usize, save_reg: u64 },
    /// Reaches `Term::End` with no non-noop instructions (EXEC is dead).
    Ends,
}

/// Check that `fallthrough` restores `EXEC` via `S_MOV_B64`/`S_MOV_B32` (matching `width`),
/// following up to 4 empty noop-only `Term::Jump` hops, or terminates at `Term::End`.
fn find_fallthrough_exec_restore(cfg: &Cfg, start: usize, width: u64) -> Option<FallExec> {
    let mut cur = start;
    for _ in 0..5 {
        let blk = &cfg.blocks[cur];
        if let Some((pos, &idx)) = blk
            .insts
            .iter()
            .enumerate()
            .find(|(_, &i)| !is_noop(cfg.insts[i].inst.name))
        {
            let d = &cfg.insts[idx];
            let (dst, src) = is_s_mov_width(d, width)?;
            if dst != EXEC_LO {
                return None;
            }
            if src + width > 106 || (width == 2 && src % 2 != 0) {
                return None;
            }
            return Some(FallExec::Restores {
                blk: cur,
                pos,
                save_reg: src,
            });
        }
        match blk.term {
            Term::Jump(next) if next != cur => cur = next,
            Term::End => return Some(FallExec::Ends),
            _ => return None,
        }
    }
    None
}

/// Verify that on every path entering `loop_blk` from outside the loop (non-backedge preds),
/// `reg..reg+width` was initialized via `S_MOV_B64/B32 reg, exec` with no subsequent write
/// to `EXEC` or `reg..reg+width`.
fn preheader_inits_reg_from_exec(cfg: &Cfg, loop_blk: usize, reg: u64, width: u64) -> bool {
    fn check_block(
        cfg: &Cfg,
        blk: usize,
        reg: u64,
        width: u64,
        depth: usize,
        visiting: &mut HashSet<usize>,
    ) -> bool {
        if depth == 0 || !visiting.insert(blk) {
            return false;
        }
        let overlaps_reg = |r: u64| r >= reg && r < reg + width;
        let overlaps_exec = |r: u64| r == EXEC_LO || (width == 2 && r == EXEC_LO + 1);
        for &idx in cfg.blocks[blk].insts.iter().rev() {
            let d = &cfg.insts[idx];
            if let Some((dst, src)) = is_s_mov_width(d, width) {
                if dst == reg {
                    visiting.remove(&blk);
                    return src == EXEC_LO;
                }
            }
            let (_, sdefs) = scalar_uses_defs(d);
            if sdefs.iter().any(|&r| overlaps_reg(r) || overlaps_exec(r)) {
                visiting.remove(&blk);
                return false;
            }
        }
        let preds = &cfg.blocks[blk].preds;
        if preds.is_empty() {
            visiting.remove(&blk);
            return false;
        }
        let ok = preds
            .iter()
            .all(|&p| check_block(cfg, p, reg, width, depth - 1, visiting));
        visiting.remove(&blk);
        ok
    }

    let non_back: Vec<usize> = cfg.blocks[loop_blk]
        .preds
        .iter()
        .copied()
        .filter(|&p| p != loop_blk)
        .collect();
    if non_back.is_empty() {
        return false;
    }
    let mut visiting = HashSet::new();
    non_back
        .into_iter()
        .all(|p| check_block(cfg, p, reg, width, 4, &mut visiting))
}

/// Find the position in `blk.insts` of a trailing `s_mov_b64/b32 reg, exec` with no
/// subsequent write to `EXEC` or `reg..reg+width` in `blk`.
fn find_tail_save_from_exec(cfg: &Cfg, blk: usize, reg: u64, width: u64) -> Option<usize> {
    let overlaps_reg = |r: u64| r >= reg && r < reg + width;
    let overlaps_exec = |r: u64| r == EXEC_LO || (width == 2 && r == EXEC_LO + 1);
    for (pos, &idx) in cfg.blocks[blk].insts.iter().enumerate().rev() {
        let d = &cfg.insts[idx];
        if let Some((dst, src)) = is_s_mov_width(d, width) {
            if dst == reg {
                return (src == EXEC_LO).then_some(pos);
            }
        }
        let (_, sdefs) = scalar_uses_defs(d);
        if sdefs.iter().any(|&r| overlaps_reg(r) || overlaps_exec(r)) {
            return None;
        }
    }
    None
}

/// Pure loop-invariant scalar move allowed immediately before `v_readfirstlane_b32` in a
/// 1-dword waterfall block (e.g. `s_mov_b32 sN, imm`).
fn is_pure_prefix_scalar(d: &Decoded) -> bool {
    if !matches!(d.inst.name, "S_MOV_B32" | "S_MOVK_I32") {
        return false;
    }
    let (suses, sdefs) = scalar_uses_defs(d);
    let touches_special = |r: u64| r >= 106;
    !suses.iter().any(|&r| touches_special(r)) && !sdefs.iter().any(|&r| touches_special(r))
}

/// Strict whitelist of instructions that are semantically identical when executed once
/// per-lane (with per-lane SGPR values) vs iterated per-value in a waterfall loop.
fn is_pure_waterfall_body_inst(d: &Decoded, rfl_per_lane: &BTreeSet<u64>) -> bool {
    let n = d.inst.name;
    if is_noop(n) {
        return true;
    }
    if n == "V_READFIRSTLANE_B32" && d.variant == Variant::Plain && rfl_per_lane.contains(&d.pc) {
        return true;
    }
    match d.enc.name {
        "ENC_SMEM" => n.starts_with("S_LOAD_DWORD") || n.starts_with("S_BUFFER_LOAD_DWORD"),
        "ENC_MIMG" => {
            (n.starts_with("IMAGE_SAMPLE")
                || n.starts_with("IMAGE_GATHER")
                || n.starts_with("IMAGE_LOAD")
                || matches!(n, "IMAGE_GET_RESINFO" | "IMAGE_GET_LOD"))
                && field(d, "TFE").unwrap_or(0) == 0
                && field(d, "LWE").unwrap_or(0) == 0
        }
        "ENC_MUBUF" | "ENC_MTBUF" => {
            (n.starts_with("BUFFER_LOAD_") || n.starts_with("TBUFFER_LOAD_"))
                && field(d, "LDS").unwrap_or(0) == 0
                && field(d, "TFE").unwrap_or(0) == 0
        }
        "ENC_FLAT" => {
            (n.starts_with("GLOBAL_LOAD_") || n.starts_with("FLAT_LOAD_"))
                && field(d, "LDS").unwrap_or(0) == 0
        }
        "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPK" | "ENC_SOPC" => {
            if n.contains("EXEC")
                || n.contains("WQM")
                || n.contains("MOVREL")
                || n.contains("PC")
                || n.contains("CALL")
                || n.contains("REG")
                || n.contains("SENDMSG")
                || n.contains("TRAP")
                || n.contains("WAIT")
                || n.contains("BARRIER")
            {
                return false;
            }
            let (suses, sdefs) = scalar_uses_defs(d);
            let bad = |r: u64| matches!(r, M0_REG | EXEC_LO | 127);
            !suses.iter().any(|&r| bad(r)) && !sdefs.iter().any(|&r| bad(r))
        }
        "ENC_VOP1" | "ENC_VOP2" | "ENC_VOP3" | "ENC_VOP3P" => {
            if d.variant != Variant::Plain {
                return false;
            }
            if n.starts_with("V_CMP")
                || n.starts_with("V_READFIRSTLANE")
                || n.starts_with("V_READLANE")
                || n.starts_with("V_WRITELANE")
                || n.starts_with("V_PERMLANE")
                || n.starts_with("V_MBCNT")
                || n.starts_with("V_MOVREL")
                || n.starts_with("V_SWAPREL")
                || n == "V_CLREXCP"
            {
                return false;
            }
            let (_, sdefs) = scalar_uses_defs(d);
            sdefs.is_empty()
        }
        _ => false,
    }
}

struct OneDwordMatch {
    rfl_pc: u64,
    new_insts: Vec<usize>,
    width: u64,
    rem_reg: Option<u64>,
    fall_exec: FallExec,
}

/// Try collapsing a 1-dword bindless waterfall self-loop in block `b`.
fn try_collapse_1dword_bindless(
    cfg: &Cfg,
    b: usize,
    fallthrough: usize,
    active: &[usize],
    live_in: &[ScalarSet],
    rfl_per_lane: &BTreeSet<u64>,
) -> Option<OneDwordMatch> {
    // Need at least: rfl + cmpx + 1 body inst + footer = 4.
    if active.len() < 4 {
        return None;
    }

    // Allow 0..=4 pure loop-invariant `s_mov_b32`/`s_movk_i32` before `v_readfirstlane_b32`.
    let mut rfl_pos = 0usize;
    while rfl_pos < active.len().min(4) {
        let d = &cfg.insts[active[rfl_pos]];
        if d.inst.name == "V_READFIRSTLANE_B32" {
            break;
        }
        if !is_pure_prefix_scalar(d) {
            return None;
        }
        rfl_pos += 1;
    }
    if rfl_pos + 4 > active.len() {
        return None;
    }

    // 1. `V_READFIRSTLANE_B32 s_key, v_key`
    let rfl_idx = active[rfl_pos];
    let rfl_d = &cfg.insts[rfl_idx];
    if rfl_d.inst.name != "V_READFIRSTLANE_B32"
        || rfl_d.variant != Variant::Plain
        || rfl_per_lane.contains(&rfl_d.pc)
    {
        return None;
    }
    let (s_key, src0) = (field(rfl_d, "VDST")?, field(rfl_d, "SRC0")?);
    if s_key >= 106 || src0 < 256 {
        return None;
    }
    let v_key = src0 - 256;

    // 2. Match either Style 1 (`V_CMPX_EQ_U32` + `S_ANDN2_WREXEC_B64/B32`)
    //    or Style 2 (`V_CMP_EQ_U32` + `S_AND_SAVEEXEC_B64/B32` + `S_XOR_B64/B32`).
    let last_d = &cfg.insts[*active.last()?];
    let (body_start, width, rem_reg, extra_clobbered): (usize, u64, Option<u64>, Vec<u64>) =
        if matches!(last_d.inst.name, "S_ANDN2_WREXEC_B64" | "S_ANDN2_WREXEC_B32") {
            let w = if last_d.inst.name == "S_ANDN2_WREXEC_B64" { 2 } else { 1 };
            if !match_vcmpx_eq_u32(&cfg.insts[active[rfl_pos + 1]], s_key, v_key) {
                return None;
            }
            let (dst, src) = (field(last_d, "SDST")?, field(last_d, "SSRC0")?);
            if dst != src || dst + w > 106 || (w == 2 && dst % 2 != 0) {
                return None;
            }
            if !preheader_inits_reg_from_exec(cfg, b, dst, w) {
                return None;
            }
            let mut clob = vec![dst, SCC_REG];
            if w == 2 {
                clob.push(dst + 1);
            }
            (rfl_pos + 2, w, Some(dst), clob)
        } else if matches!(last_d.inst.name, "S_XOR_B64" | "S_XOR_B32") {
            let w = if last_d.inst.name == "S_XOR_B64" { 2 } else { 1 };
            if rfl_pos + 5 > active.len() {
                return None;
            }
            let mask_reg = match_vcmp_eq_u32(&cfg.insts[active[rfl_pos + 1]], s_key, v_key)?;
            let save_d = &cfg.insts[active[rfl_pos + 2]];
            let want_save = if w == 2 { "S_AND_SAVEEXEC_B64" } else { "S_AND_SAVEEXEC_B32" };
            if save_d.inst.name != want_save || field(save_d, "SSRC0") != Some(mask_reg) {
                return None;
            }
            let iter_reg = field(save_d, "SDST")?;
            if field(last_d, "SDST") != Some(EXEC_LO) {
                return None;
            }
            let (x0, x1) = (field(last_d, "SSRC0")?, field(last_d, "SSRC1")?);
            if !((x0 == EXEC_LO && x1 == iter_reg) || (x1 == EXEC_LO && x0 == iter_reg)) {
                return None;
            }
            let mut clob = vec![mask_reg, iter_reg, SCC_REG];
            if w == 2 {
                clob.push(mask_reg + 1);
                clob.push(iter_reg + 1);
            }
            (rfl_pos + 3, w, None, clob)
        } else {
            return None;
        };

    // 3. Fallthrough must restore EXEC (or end program).
    let fall_exec = find_fallthrough_exec_restore(cfg, fallthrough, width)?;

    // 4. Body must be non-empty, pure, and free of loop-carried scalar dependencies.
    let prefix = &active[..rfl_pos];
    let body = &active[body_start..active.len() - 1];
    if body.is_empty() {
        return None;
    }

    let is_forbidden_reg = |r: u64| {
        r == EXEC_LO
            || (width == 2 && r == EXEC_LO + 1)
            || rem_reg.is_some_and(|rem| r >= rem && r < rem + width)
    };

    let mut defined_scalars = ScalarSet::default();
    let mut upward_used_scalars = ScalarSet::default();

    for &idx in prefix {
        let (suses, sdefs) = scalar_uses_defs(&cfg.insts[idx]);
        if suses.iter().any(|&r| is_forbidden_reg(r)) || sdefs.iter().any(|&r| is_forbidden_reg(r)) {
            return None;
        }
        for u in suses {
            if !defined_scalars.contains(u) {
                upward_used_scalars.insert(u);
            }
        }
        for df in sdefs {
            defined_scalars.insert(df);
        }
    }

    // `v_readfirstlane_b32 s_key, v_key` reads VGPR `v_key` and defines SGPR `s_key`.
    if is_forbidden_reg(s_key) {
        return None;
    }
    defined_scalars.insert(s_key);

    for &idx in body {
        let d = &cfg.insts[idx];
        if !is_pure_waterfall_body_inst(d, rfl_per_lane) {
            return None;
        }
        let (suses, sdefs) = scalar_uses_defs(d);
        if suses.iter().any(|&r| is_forbidden_reg(r)) || sdefs.iter().any(|&r| is_forbidden_reg(r)) {
            return None;
        }
        for u in suses {
            if !defined_scalars.contains(u) {
                upward_used_scalars.insert(u);
            }
        }
        for df in sdefs {
            defined_scalars.insert(df);
        }
    }

    if !upward_used_scalars.is_disjoint(defined_scalars) {
        return None;
    }

    // 5. No clobbered scalar register may be live into `fallthrough`, nor clobber `save_reg`.
    let out_live = live_in[fallthrough];
    let mut clobbered = defined_scalars;
    for r in extra_clobbered {
        clobbered.insert(r);
    }
    if !clobbered.is_disjoint(out_live) {
        return None;
    }
    if let FallExec::Restores { save_reg, .. } = fall_exec {
        for r in save_reg..save_reg + width {
            if clobbered.contains(r) {
                return None;
            }
        }
    }

    let mut new_insts = Vec::with_capacity(prefix.len() + 1 + body.len());
    new_insts.extend_from_slice(prefix);
    new_insts.push(rfl_idx);
    new_insts.extend_from_slice(body);

    Some(OneDwordMatch {
        rfl_pc: rfl_d.pc,
        new_insts,
        width,
        rem_reg,
        fall_exec,
    })
}

/// If collapsed block `b` sat inside an outer loop `pre -> b -> fall` (where `pre` is a
/// loop header, `pre.term == Jump(b)`, `b.preds == [pre]`, `fall.preds == [b]`), strip
/// the now-redundant inner `EXEC` save/restore pair and merge `pre + b + fall` into `pre`
/// so the next fixpoint pass sees the outer loop as a self-loop.
fn try_merge_into_outer_header(
    cfg: &mut Cfg,
    b: usize,
    fallthrough: usize,
    width: u64,
    rem_reg: Option<u64>,
    fall_exec: FallExec,
) {
    let FallExec::Restores {
        blk: rest_blk,
        pos: rest_pos,
        save_reg,
    } = fall_exec
    else {
        return;
    };
    if rest_blk != fallthrough {
        return;
    }
    if cfg.blocks[b].preds.len() != 1 || cfg.blocks[fallthrough].preds.as_slice() != [b] {
        return;
    }
    let pre = cfg.blocks[b].preds[0];
    if pre == b || pre == fallthrough || !cfg.headers.contains(&pre) || cfg.headers.contains(&fallthrough) {
        return;
    }
    if cfg.blocks[pre].term != Term::Jump(b) {
        return;
    }

    // Confirm `pre` saved `save_reg = exec` with no intervening EXEC/save_reg writes.
    let Some(save_pos) = find_tail_save_from_exec(cfg, pre, save_reg, width) else {
        return;
    };

    // Since `b` no longer touches EXEC, `s_mov exec, save_reg` at `rest_pos` in `fallthrough`
    // is an identity on EXEC; remove it.
    cfg.blocks[fallthrough].insts.remove(rest_pos);

    // Check whether `save_reg` and `rem_reg` are dead after `pre` (not read in `b` or `fallthrough`
    // or after `fallthrough`), and strip their dead `s_mov s[..], exec` saves in `pre`.
    let post_live = scalar_live_set(cfg);
    let mut dead_positions = Vec::new();
    let is_dead_after_pre = |reg: u64| -> bool {
        for r in reg..reg + width {
            if post_live[b].contains(r) {
                return false;
            }
        }
        true
    };
    if is_dead_after_pre(save_reg) {
        dead_positions.push(save_pos);
    }
    if let Some(rem) = rem_reg {
        if rem != save_reg && is_dead_after_pre(rem) {
            if let Some(rem_pos) = find_tail_save_from_exec(cfg, pre, rem, width) {
                dead_positions.push(rem_pos);
            }
        }
    }
    dead_positions.sort_unstable();
    dead_positions.dedup();
    for pos in dead_positions.into_iter().rev() {
        cfg.blocks[pre].insts.remove(pos);
    }

    // Merge `b` and `fallthrough` into `pre`.
    let b_insts = std::mem::take(&mut cfg.blocks[b].insts);
    let f_insts = std::mem::take(&mut cfg.blocks[fallthrough].insts);
    let f_term = std::mem::replace(&mut cfg.blocks[fallthrough].term, Term::End);
    cfg.blocks[b].term = Term::End;
    cfg.blocks[b].preds.clear();
    cfg.blocks[fallthrough].preds.clear();

    cfg.blocks[pre].insts.extend(b_insts);
    cfg.blocks[pre].insts.extend(f_insts);
    cfg.blocks[pre].term = f_term.clone();

    let succs: [Option<usize>; 2] = match f_term {
        Term::Jump(t) => [Some(t), None],
        Term::Cond(_, t, f) => [Some(t), Some(f)],
        Term::End => [None, None],
    };
    for s in succs.into_iter().flatten() {
        for p in &mut cfg.blocks[s].preds {
            if *p == fallthrough {
                *p = pre;
            }
        }
    }
    cfg.rpo.retain(|&x| x != b && x != fallthrough);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::rdna2;

    fn enc(name: &str, enc_name: &str, fields: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(name, enc_name, fields, None).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    #[test]
    fn collapses_sampler_waterfall_self_loop_and_preserves_s3_vgpr() {
        let mut code = Vec::new();
        // s_mov_b64 s[32:33], exec
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        // 4x v_readfirstlane_b32 s[8..11], v[85..88]
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        // v_cmp_eq_u64 vcc, s[8:9], v[85:86]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        // v_cmp_eq_u64 s[0:1], s[10:11], v[87:88]
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        // s_and_b64 s[0:1], vcc, s[0:1]
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        // s_and_saveexec_b64 s[34:35], s[0:1]
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        let mimg_pc = code.len() as u64;
        // image_sample_lz v[97:98], v[94:95], s[0:7], s[8:11] dmask:0x3 dim:1
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        // s_xor_b64 exec, exec, s[34:35]
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        // s_cbranch_execnz loop_pc
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough: s_mov_b64 exec, s[32:33]; s_endpgm
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert!(!cfg.headers.is_empty(), "self-loop should be a header before collapse");
        let map = collapse(&mut cfg).ssamp_vgpr;
        assert_eq!(map.get(&mimg_pc), Some(&85), "mimg should read its S# from v[85..88]");
        assert!(cfg.headers.is_empty(), "self-loop header should be removed");
    }

    #[test]
    fn refuses_collapse_when_waterfall_sgpr_is_live_out() {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 85 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 85)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 87)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 97), ("VADDR", 94), ("SRSRC", 0), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        // fallthrough restores exec, then reads s8 (waterfall temp) -> must NOT collapse!
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 8)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let map = collapse(&mut cfg).ssamp_vgpr;
        assert!(map.is_empty(), "must refuse collapse when s8 is live out of loop");
        assert!(!cfg.headers.is_empty(), "loop header must remain");
    }

    #[test]
    fn collapsed_waterfall_translates_and_validates_direct_dxil() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8 + k), ("SRC0", 256 + 10 + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", 8), ("VSRC1", 10)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", 10), ("SRC1", 256 + 12)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", 2), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let dxil = kernel::translate(&code, ko).expect("direct translate with waterfall collapse");
        validate::validate(&dxil).expect("dxil validate");
        let dis = validate::disassemble(&dxil).expect("dxil disassemble");
        assert!(dis.contains("createHandleFromHeap"), "expected sampler heap handle:\n{dis}");
        assert!(!dis.contains("waveReadLaneFirst"), "collapsed waterfall should not emit waveReadLaneFirst:\n{dis}");
        assert!(!dis.contains("waveActiveBallot"), "collapsed waterfall should not emit waveActiveBallot:\n{dis}");

        // Also validate under split-wave64 (no waveActiveBallot from waterfall comparisons).
        let ko_split = kernel::KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let dxil_split = kernel::translate(&code, ko_split).expect("split-wave64 direct translate");
        validate::validate(&dxil_split).expect("split-wave64 dxil validate");
        let dis_split = validate::disassemble(&dxil_split).expect("split-wave64 disassemble");
        assert!(dis_split.contains("createHandleFromHeap"), "expected sampler heap handle in split-wave64:\n{dis_split}");
        assert!(!dis_split.contains("waveActiveBallot"), "collapsed split-wave64 waterfall should not emit waveActiveBallot:\n{dis_split}");
    }

    /// A sampler waterfall over `s[sb..sb+3]` / `v[vb..vb+3]` around one MIMG `name` (SSAMP
    /// `sb / 4`, T# `s[16..23]`, address `v0..`, data `v20..`), then `s_endpgm`. Returns the
    /// code and the MIMG's pc.
    fn waterfall_program(sb: u64, vb: u64, name: &str, extra: &[(&str, u64)]) -> (Vec<u8>, u64) {
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        for k in 0..4u64 {
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", sb + k), ("SRC0", 256 + vb + k)]));
        }
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOPC", &[("SRC0", sb), ("VSRC1", vb)]));
        code.extend(enc("V_CMP_EQ_U64", "ENC_VOP3", &[("VDST", 0), ("SRC0", sb + 2), ("SRC1", 256 + vb + 2)]));
        code.extend(enc("S_AND_B64", "ENC_SOP2", &[("SDST", 0), ("SSRC0", 106), ("SSRC1", 0)]));
        code.extend(enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 0)]));
        let mimg_pc = code.len() as u64;
        let mut fields = vec![("VDATA", 20), ("VADDR", 0), ("SRSRC", 4), ("SSAMP", sb / 4), ("DIM", 1)];
        fields.extend_from_slice(extra);
        code.extend(enc(name, "ENC_MIMG", &fields));
        code.extend(enc("S_XOR_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        (code, mimg_pc)
    }

    #[test]
    fn gather4_waterfall_collapses_only_with_lane_s_words() {
        // `image_gather4_l` reads S# words 0-2 (LOD bias, min/max LOD, mip filter, address
        // modes): collapsed, they must come from v[vb..vb+2], so the map gives the S# base
        let (code, mimg_pc) = waterfall_program(8, 40, "IMAGE_GATHER4_L", &[("DMASK", 0x1)]);
        let mut cfg = Cfg::build(&code).expect("cfg");
        let map = collapse_with(&mut cfg, true);
        assert_eq!(map.get(&mimg_pc), Some(&40), "gather4_l reads its whole S# from v[40..43]");
        assert!(cfg.headers.is_empty());

        // without per-lane S# words the loop must stay (its SGPR S# words would be stale)
        let mut cfg = Cfg::build(&code).expect("cfg");
        let map = collapse_with(&mut cfg, false);
        assert!(map.is_empty(), "a gather4 body must not collapse without per-lane S# words");
        assert!(!cfg.headers.is_empty(), "the waterfall loop must remain");

        // a plain sample reads only word 3, so it still collapses either way
        let (code, mimg_pc) = waterfall_program(8, 40, "IMAGE_SAMPLE_LZ", &[("DMASK", 0x3)]);
        let mut cfg = Cfg::build(&code).expect("cfg");
        assert_eq!(collapse_with(&mut cfg, false).get(&mimg_pc), Some(&40));
    }

    #[test]
    fn collapsed_gather4_l_reads_no_stale_s_sharp_sgprs() {
        // The waterfall's S# SGPRs are dead once the loop is collapsed, so which SGPRs it
        // used must not change the translation. s0..s15 are user SGPRs (root constants) here:
        // before the fix `image_gather4_l` read S# words 0-2 from the user SGPRs s[sb..sb+2]
        // instead of the lane's v[vb..vb+2], and the two shaders differed.
        use super::super::{kernel, validate};
        use crate::gpu::recomp::CsInterface;
        let (a, _) = waterfall_program(8, 40, "IMAGE_GATHER4_L", &[("DMASK", 0x1)]);
        let (b, _) = waterfall_program(12, 40, "IMAGE_GATHER4_L", &[("DMASK", 0x1)]);
        // both loops collapse (the lowering itself may still use waveReadLaneFirst elsewhere,
        // so the disassembly is no proof of the collapse)
        for code in [&a, &b] {
            let mut cfg = Cfg::build(code).expect("cfg");
            assert!(!collapse_with(&mut cfg, true).is_empty(), "the waterfall should be collapsed");
        }
        let cs = CsInterface { threads: [64, 1, 1], user_sgprs: 16, tgid: [false; 3], tg_size: false, tid_components: 1 };
        for split in [false, true] {
            let ko = kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
            let da = kernel::translate_compute(&a, ko, &cs).expect("translate s[8..11] waterfall").dxil;
            let db = kernel::translate_compute(&b, ko, &cs).expect("translate s[12..15] waterfall").dxil;
            validate::validate(&da).expect("dxil validate");
            assert_eq!(da, db, "split={split}: collapsed gather4_l depends on the dead S# SGPRs");
        }
    }

    /// An indexed waterfall pixel shader as the console compiles one (`indexed`): the index
    /// `v42 = pos.x & 7`, `inner` puts a second (texture) waterfall inside the first (sampler)
    /// one, `extra` goes into the (innermost) loop body before the sample. Returns the code and
    /// the pcs of the loops' `v_readfirstlane`s.
    fn indexed_program(inner: bool, extra: &[(&str, &str, &[(&str, u64)])]) -> (Vec<u8>, Vec<u64>) {
        let mut code = Vec::new();
        let mut rfls = Vec::new();
        let br = |code: &mut Vec<u8>, to: usize| {
            let at = code.len();
            let rel = ((to as isize) - ((at + 4) as isize)) / 4;
            code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        };
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 60), ("SSRC0", 126)]));
        code.extend(enc("S_WQM_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 126)]));
        code.extend(enc("V_AND_B32", "ENC_VOP2", &[("VDST", 42), ("SRC0", 135), ("VSRC1", 0)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        let outer = code.len();
        if inner {
            // outer: the sampler at s[2:3] + 16 · index
            code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 44), ("SRC0", 132), ("VSRC1", 42)]));
            rfls.push(code.len() as u64);
            code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 47), ("SRC0", 256 + 44)]));
            code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 47), ("VSRC1", 44)]));
            code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 1), ("OFFSET", 0), ("SOFFSET", 47)]));
            code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 126)]));
            code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 126)]));
        }
        let rem = if inner { 38 } else { 34 };
        let lp = code.len();
        // the texture at s[0:1] + 32 · index
        code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 43), ("SRC0", 133), ("VSRC1", 42)]));
        rfls.push(code.len() as u64);
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 46), ("SRC0", 256 + 43)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 46), ("VSRC1", 43)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 0), ("OFFSET", 0), ("SOFFSET", 46)]));
        for &(n, e, f) in extra {
            code.extend(enc(n, e, f));
        }
        code.extend(enc("IMAGE_SAMPLE", "ENC_MIMG", &[("VDATA", 66), ("VADDR", 0), ("SRSRC", 5), ("SSAMP", 7), ("DMASK", 0xF), ("DIM", 1)]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", rem), ("SSRC0", rem)]));
        br(&mut code, lp);
        if inner {
            code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 36)]));
            code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
            br(&mut code, outer);
        }
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 60)]));
        code.extend(enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 66), ("VSRC1", 67), ("VSRC2", 68), ("VSRC3", 69), ("DONE", 1), ("VM", 1)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));
        (code, rfls)
    }

    #[test]
    fn indexed_waterfalls_are_found_inner_and_outer() {
        for inner in [false, true] {
            let (code, rfls) = indexed_program(inner, &[]);
            let cfg = Cfg::build(&code).expect("cfg");
            let ix = indexed(&cfg);
            assert_eq!(ix.loops.len(), rfls.len(), "inner {inner}: every waterfall is capped");
            assert_eq!(ix.once.len(), rfls.len(), "inner {inner}: every waterfall runs once");
            for pc in rfls {
                assert!(ix.own_rfl.contains(&pc), "inner {inner}: readfirstlane at {pc:#x} gives the lane's own index");
            }
            assert_eq!(ix.own_cmpx.len(), ix.loops.len());
        }
    }

    #[test]
    fn indexed_waterfall_refuses_carried_scalars_and_stores() {
        // a pass count: s50 is read before the pass writes it
        let (code, _) = indexed_program(false, &[("S_ADD_U32", "ENC_SOP2", &[("SDST", 50), ("SSRC0", 50), ("SSRC1", 129)])]);
        assert!(indexed(&Cfg::build(&code).expect("cfg")).once.is_empty(), "a scalar carried from pass to pass");
        assert_eq!(indexed(&Cfg::build(&code).expect("cfg")).loops.len(), 1, "still capped");
        // a store: the lanes' stores would land in another order
        let (code, _) = indexed_program(false, &[("BUFFER_STORE_DWORD", "ENC_MUBUF", &[("VDATA", 1), ("VADDR", 2), ("SRSRC", 4), ("SOFFSET", 128)])]);
        assert!(indexed(&Cfg::build(&code).expect("cfg")).once.is_empty(), "a store in the loop");
        assert_eq!(indexed(&Cfg::build(&code).expect("cfg")).loops.len(), 1, "still capped");
        // a lane read across the wave
        let (code, _) = indexed_program(false, &[("V_READLANE_B32", "ENC_VOP3", &[("VDST", 51), ("SRC0", 256 + 1), ("SRC1", 129)])]);
        assert!(indexed(&Cfg::build(&code).expect("cfg")).once.is_empty(), "a cross-lane read in the loop");
        assert_eq!(indexed(&Cfg::build(&code).expect("cfg")).loops.len(), 1, "still capped");
    }

    #[test]
    fn indexed_waterfall_refuses_a_value_read_after_the_loop() {
        // s46 (the index of the last pass on the console) read after the loop
        let (mut code, _) = indexed_program(false, &[]);
        let end = code.len() - 4;
        let mut tail = code.split_off(end);
        code.extend(enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 70), ("SRC0", 46)]));
        code.append(&mut tail);
        assert!(indexed(&Cfg::build(&code).expect("cfg")).once.is_empty(), "s46 is live after the loop");
        assert_eq!(indexed(&Cfg::build(&code).expect("cfg")).loops.len(), 1, "still capped");
    }

    #[test]
    fn indexed_waterfall_pixel_shader_translates_without_wave_reads() {
        use super::super::{kernel, validate};
        use crate::gpu::dxbc::SigElement;
        use crate::gpu::recomp::PsInterface;
        let el = |name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8| SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 };
        let psi = PsInterface { inputs: vec![el("SV_Position", 0, 1, 3, 0, 0xF)], outputs: vec![el("SV_Target", 0, 64, 3, 0, 0xF)], input_ena: 0x302, attrs: None };
        for inner in [false, true] {
            let (code, _) = indexed_program(inner, &[]);
            let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_pixel(&code, ko, &psi).unwrap_or_else(|e| panic!("inner {inner}: translate PS: {}", &e[..e.len().min(800)]));
            validate::validate(&k.dxil).expect("validate PS");
            let dis = validate::disassemble(&k.dxil).expect("disassemble PS");
            assert!(!dis.contains("waveReadLaneAt") && !dis.contains("waveReadLaneFirst"), "inner {inner}: the waterfall's v_readfirstlane must take the lane's own index:\n{dis}");
            assert!(dis.contains("createHandleFromHeap"), "inner {inner}: the sample reads its descriptor from the heap:\n{dis}");
        }
    }

    #[test]
    fn collapses_nested_1dword_bindless_waterfall_pair() {
        use super::super::{kernel, validate};
        let mut code = Vec::new();
        // Preheader: save exec to s[32:33] and s[34:35]
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        // Outer loop header (sampler offset in v10)
        let outer_pc = code.len();
        let outer_rfl_pc = code.len() as u64;
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 256 + 10)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 20), ("VSRC1", 10)]));
        code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 8), ("SOFFSET", 20), ("OFFSET", 0)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 126)]));
        // Inner loop header (texture offset in v11)
        let inner_pc = code.len();
        let inner_rfl_pc = code.len() as u64;
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 46), ("SRC0", 256 + 11)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 46), ("VSRC1", 11)]));
        code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 4), ("SOFFSET", 46), ("OFFSET", 0)]));
        code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 12), ("VADDR", 0), ("SRSRC", 5), ("SSAMP", 7), ("DMASK", 0x3), ("DIM", 1),
        ]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 38)]));
        let inner_br = code.len();
        let rel_in = ((inner_pc as isize) - ((inner_br + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Outer latch: restore inner exec, advance outer rem
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 36)]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let outer_br = code.len();
        let rel_out = ((outer_pc as isize) - ((outer_br + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        // Outer fallthrough
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        assert_eq!(cfg.headers.len(), 2, "expected 2 nested loop headers before collapse");
        let res = collapse(&mut cfg);
        assert!(cfg.headers.is_empty(), "both nested waterfall loops should collapse: {:?}", cfg.headers);
        assert!(res.rfl_per_lane.contains(&inner_rfl_pc), "inner rfl should be per-lane");
        assert!(res.rfl_per_lane.contains(&outer_rfl_pc), "outer rfl should be per-lane");

        // Must translate & validate cleanly in both non-split and split-wave64 with 0 ballots/readFirst!
        for split in [false, true] {
            let ko = kernel::KernelOptions { wave64: true, split, mem_windows: 1, sampler_base: 0 };
            let dxil = kernel::translate(&code, ko).expect("translate nested bindless waterfall");
            validate::validate(&dxil).expect("validate nested bindless waterfall");
            let dis = validate::disassemble(&dxil).expect("disassemble");
            if !split {
                assert!(!dis.contains("waveReadLaneFirst"), "split=false: unexpected waveReadLaneFirst:\n{dis}");
            }
            assert!(!dis.contains("waveActiveBallot"), "split={split}: unexpected waveActiveBallot:\n{dis}");
        }
    }

    #[test]
    fn refuses_1dword_collapse_on_loop_carried_accumulator_or_live_out_sgpr() {
        // Loop-carried accumulator `s8 = s8 + 1` (like helper_lane_masks_ps_code) must NEVER collapse.
        let mut code = Vec::new();
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        let loop_pc = code.len();
        code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 256 + 2)]));
        code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 4), ("VSRC1", 2)]));
        code.extend(enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)]));
        code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let br_pc = code.len();
        let rel = ((loop_pc as isize) - ((br_pc + 4) as isize)) / 4;
        code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel as i16) as u16 as u64)]));
        code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let mut cfg = Cfg::build(&code).expect("cfg");
        let res = collapse(&mut cfg);
        assert!(res.rfl_per_lane.is_empty(), "must refuse loop-carried accumulator");
        assert!(!cfg.headers.is_empty());
    }

    #[test]
    fn gpu_nested_1dword_bindless_waterfall_matches_uncollapsed() {
        use super::super::{kernel, validate};
        use crate::gpu::recomp::{self, runner};
        use crate::gpu::dxbc;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;

        // Full-screen triangle VS matching `runner::draw_views` (POSITION.xy -> SV_Position).
        let vs_code = {
            use super::super::container::Stage;
            use super::super::graphics::{CompType, GraphicsIo, SemKind, SigElement as GSig, StageInfo};
            use super::super::shader::Shader;
            let mut s = Shader::new(Stage::Vertex, (6, 6));
            let mut io = GraphicsIo::new(Stage::Vertex);
            let pos = io.input(GSig::user("POSITION", 0, CompType::F32, 2));
            let out = io.output(GSig::new("SV_Position", 0, SemKind::Position, CompType::F32, 4));
            let x = io.load_input(&mut s, pos, 0, 0);
            let y = io.load_input(&mut s, pos, 0, 1);
            let z = s.m.f32c(0.0f32.to_bits());
            let o = s.m.f32c(1.0f32.to_bits());
            for (c, &v) in [x, y, z, o].iter().enumerate() {
                io.store_output(&mut s, out, 0, c as u8, v);
            }
            s.finish_graphics(io, StageInfo::Vertex)
        };

        // RDNA2 PS:
        //   input_ena = POS_X | POS_Y -> vx = SV_Position.x, vy = SV_Position.y
        //   s[4:5] = texture descriptor table byte base (0x0000_0000_0000_0100)
        //   s[6:7] = sampler descriptor table byte base (0x0000_0000_0000_0300)
        //   v10 = (u32(vy) & 1) << 4  -> sampler byte offset (0 or 16)
        //   v11 = (u32(vx) & 7) << 5  -> texture byte offset (0, 32, ..., 224)
        //   v14 = 1.25f32, v15 = 0.5f32 -> UV (CLAMP picks right texel, WRAP picks left texel!)
        //   Nested outer-sampler / inner-texture 1-dword bindless waterfall + image_sample_lz -> EXP MRT0.
        let input_ena = (1u32 << 8) | (1u32 << 9);
        let vx = recomp::ps_input_vgpr(input_ena, 8).expect("POS_X vgpr") as u64;
        let vy = recomp::ps_input_vgpr(input_ena, 9).expect("POS_Y vgpr") as u64;
        let mut ps_code = Vec::new();
        let lit = |name: &str, enc_name: &str, fields: &[(&str, u64)], l: u32| {
            rdna2::encode(name, enc_name, fields, Some(l)).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        // v10 = (u32(vy) & 1) << 4
        ps_code.extend(enc("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256 + vy)]));
        ps_code.extend(enc("V_AND_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 129), ("VSRC1", 10)]));
        ps_code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 10), ("SRC0", 132), ("VSRC1", 10)]));
        // v11 = (u32(vx) & 7) << 5
        ps_code.extend(enc("V_CVT_U32_F32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 256 + vx)]));
        ps_code.extend(enc("V_AND_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 135), ("VSRC1", 11)]));
        ps_code.extend(enc("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 11), ("SRC0", 133), ("VSRC1", 11)]));
        // v14 = 1.25f, v15 = 0.5f
        ps_code.extend(lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], 1.25f32.to_bits()));
        ps_code.extend(lit("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 255)], 0.5f32.to_bits()));
        // Outer preheader
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 126)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 32), ("SSRC0", 126)]));
        // Outer loop header (sampler offset in v10)
        let outer_pc = ps_code.len();
        ps_code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 20), ("SRC0", 256 + 10)]));
        ps_code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 20), ("VSRC1", 10)]));
        ps_code.extend(enc("S_LOAD_DWORDX4", "ENC_SMEM", &[("SDATA", 28), ("SBASE", 3), ("SOFFSET", 20), ("OFFSET", 0)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 36), ("SSRC0", 126)]));
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 126)]));
        // Inner loop header (texture offset in v11)
        let inner_pc = ps_code.len();
        ps_code.extend(enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 46), ("SRC0", 256 + 11)]));
        ps_code.extend(enc("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 46), ("VSRC1", 11)]));
        ps_code.extend(enc("S_LOAD_DWORDX8", "ENC_SMEM", &[("SDATA", 20), ("SBASE", 2), ("SOFFSET", 46), ("OFFSET", 0)]));
        ps_code.extend(enc("IMAGE_SAMPLE_LZ", "ENC_MIMG", &[
            ("VDATA", 20), ("VADDR", 14), ("SRSRC", 5), ("SSAMP", 7), ("DMASK", 0xF), ("DIM", 1),
        ]));
        ps_code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 38), ("SSRC0", 38)]));
        let inner_br = ps_code.len();
        let rel_in = ((inner_pc as isize) - ((inner_br + 4) as isize)) / 4;
        ps_code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_in as i16) as u16 as u64)]));
        // Outer latch
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 36)]));
        ps_code.extend(enc("S_ANDN2_WREXEC_B64", "ENC_SOP1", &[("SDST", 34), ("SSRC0", 34)]));
        let outer_br = ps_code.len();
        let rel_out = ((outer_pc as isize) - ((outer_br + 4) as isize)) / 4;
        ps_code.extend(enc("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", (rel_out as i16) as u16 as u64)]));
        // Outer fallthrough + MRT0 export
        ps_code.extend(enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 32)]));
        ps_code.extend(enc("EXP", "ENC_EXP", &[
            ("TGT", 0), ("EN", 0xF), ("VSRC0", 20), ("VSRC1", 21), ("VSRC2", 22), ("VSRC3", 23), ("DONE", 1), ("VM", 1),
        ]));
        ps_code.extend(enc("S_ENDPGM", "ENC_SOPP", &[]));

        let ps_iface = recomp::PsInterface {
            inputs: vec![],
            outputs: vec![dxbc::SigElement {
                name: "SV_Target".into(),
                index: 0,
                system_value: 64,
                component_type: 3,
                register: 0,
                mask: 0xF,
                rw_mask: 0xF,
                stream: 0,
            }],
            input_ena,
            attrs: None,
        };
        let ko = kernel::KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };

        // Translate collapsed (default)
        let k_col = kernel::translate_pixel(&ps_code, ko, &ps_iface).expect("translate collapsed PS");
        validate::validate(&k_col.dxil).expect("validate collapsed PS");
        let dis_col = validate::disassemble(&k_col.dxil).expect("disasm collapsed PS");
        assert!(!dis_col.contains("waveActiveBit"), "collapsed PS should emit 0 ballots:\n{dis_col}");
        assert!(!dis_col.contains("quadReadLaneAt"), "collapsed PS should emit 0 quadReads:\n{dis_col}");

        // Translate uncollapsed (thread-local disable so parallel tests never race)
        TEST_DISABLE.with(|f| f.set(true));
        let k_raw = kernel::translate_pixel(&ps_code, ko, &ps_iface);
        TEST_DISABLE.with(|f| f.set(false));
        let k_raw = k_raw.expect("translate uncollapsed PS");
        validate::validate(&k_raw.dxil).expect("validate uncollapsed PS");

        // Build 8 distinct 2x1 RGBA32F textures: left=(i+1, 10, 100, 1), right=(i+1, 20, 200, 1)
        let textures: Vec<runner::ViewTexture> = (0..8u32)
            .map(|i| {
                let mut data = Vec::new();
                for v in [(i + 1) as f32, 10.0, 100.0, 1.0, (i + 1) as f32, 20.0, 200.0, 1.0] {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                runner::ViewTexture {
                    res: D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 2,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    srv: D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() },
                        },
                    },
                    data,
                    row_bytes: 32,
                }
            })
            .collect();
        // Sampler 0 = CLAMP (u=1.25 -> right texel 20/200), Sampler 1 = WRAP (u=1.25 -> left texel 10/100)
        let samplers = [
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            },
            D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                MaxLOD: f32::MAX,
                ..Default::default()
            },
        ];

        // UMA window 0 descriptor tables:
        //   0x100 (dword 64): 8x T# (8 dwords each); SRV index = 2*i, valid_tsharp requires w3[31:28]>=8 & w1[7:0]==0
        //   0x300 (dword 192): 2x S# (4 dwords each); sampler index in w3[11:0] = j
        let mut mem = vec![0u32; 256];
        for i in 0..8usize {
            let base = 64 + i * 8;
            mem[base] = (2 * i) as u32;
            mem[base + 3] = 9u32 << 28;
        }
        for j in 0..2usize {
            let base = 192 + j * 4;
            mem[base + 3] = j as u32;
        }
        // s[4:5] = 0x100 (T# base), s[6:7] = 0x300 (S# base)
        let mut sgprs = vec![0u32; 16];
        sgprs[4] = 0x100;
        sgprs[6] = 0x300;

        let layout = [runner::VertexElement {
            semantic: "POSITION",
            index: 0,
            format: DXGI_FORMAT_R32G32_FLOAT,
            offset: 0,
        }];
        let verts: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let clear = [-1.0; 4];

        let px_col = match runner::draw_views(&vs_code, &k_col.dxil, &layout, &verts, 8, &sgprs, &mem, &textures, &samplers, 8, clear) {
            Ok(px) => px,
            Err(e) => return runner::skip_test(&e),
        };
        let px_raw = runner::draw_views(&vs_code, &k_raw.dxil, &layout, &verts, 8, &sgprs, &mem, &textures, &samplers, 8, clear)
            .expect("draw uncollapsed PS");

        assert_eq!(px_col.len(), 64);
        assert_eq!(px_col, px_raw, "collapsed GPU output must match uncollapsed bit-for-bit");
        for y in 0..8usize {
            for x in 0..8usize {
                let want = [
                    ((x & 7) + 1) as f32,
                    if y & 1 == 0 { 20.0 } else { 10.0 },
                    if y & 1 == 0 { 200.0 } else { 100.0 },
                    1.0,
                ];
                assert_eq!(px_col[y * 8 + x], want, "pixel ({x},{y}) mismatch");
            }
        }
    }
}

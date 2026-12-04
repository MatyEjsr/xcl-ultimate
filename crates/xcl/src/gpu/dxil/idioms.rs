//! Idioms of a split wave64 compute or mesh program (`docs/wave64-on-wave32.md`, "Idioms"):
//! instruction sequences around a whole-wave value that are exact without its exchange.
//!
//! A local vote: a forward `s_cbranch_execz` over lane work only. A half none of whose lanes
//! is in EXEC loses nothing by skipping that work, whatever the other half's lanes do, so the
//! branch reads each half's own word of EXEC and the compare behind it stays in its half.
//! Where the skipped side ends at `s_or_b64 exec, exec, s` of the EXEC saved before the vote,
//! EXEC there is within `s`, so the result is `s` and does not ask for EXEC whole.
//!
//! A uniform first lane: `v_readfirstlane` of a value every lane of EXEC holds (the compiler's
//! scalar arithmetic through a VGPR). A half with a lane in EXEC reads its own; the halves
//! exchange only when one of them has none.
use std::collections::{BTreeMap, BTreeSet};

use super::cfg::{Cfg, Term};
use super::lower::Lw;
use super::mask_exchange::{self, Uses, EXEC, SCC};
use super::module::{BinOp, Pred, Value};
use crate::gpu::{rdna2::{self, Decoded, Variant}, recomp::x64_masks};

/// `XCL_WAVE64_IDIOMS=0` exchanges every such value.
pub fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = IDIOMS_IN_TEST.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WAVE64_IDIOMS").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
thread_local! {
    pub(super) static IDIOMS_IN_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// SOPK instructions that read and write what their operands say, no more.
pub(super) fn plain_sopk(name: &str) -> bool {
    enabled() && (matches!(name, "S_MOVK_I32" | "S_CMOVK_I32" | "S_ADDK_I32" | "S_MULK_I32" | "S_VERSION") || name.starts_with("S_CMPK_") || name.starts_with("S_WAITCNT_"))
}

struct Vote {
    branch: usize,
    join: u64,
    /// compares of the skipped side: each must stay in its half
    masks: Vec<(usize, u128)>,
    writes_exec: bool,
    /// the join is `s_or_b64 exec, exec, s` of the EXEC saved before the vote: `s` again
    restore: Option<usize>,
}

fn field(d: &Decoded, f: &str) -> Option<u64> {
    rdna2::field_value(d.enc, &d.words, f)
}

fn valu(d: &Decoded) -> bool {
    d.enc.name.starts_with("ENC_VOP") || d.enc.name.starts_with("VOP")
}

/// Every SGPR `d` may write, SCC included.
fn written(d: &Decoded) -> u128 {
    if d.inst.name.contains("MOVREL") {
        return !0;
    }
    let scc = d.ienc.operands.iter().any(|o| o.ty == "OPR_SSRC_SPECIAL_SCC" && o.output);
    rdna2::sgpr_uses(d).1.into_iter().fold(x64_masks::uses(d).1 | if scc { SCC } else { 0 }, |w, r| w | 1 << r)
}

/// The SGPRs an instruction of a skipped side may write, None for one a half cannot skip alone.
fn lane_work(d: &Decoded) -> Option<u128> {
    let n = d.inst.name;
    let ok = match d.enc.name {
        "ENC_SOPP" => matches!(n, "S_NOP" | "S_WAITCNT" | "S_WAITCNT_DEPCTR" | "S_BRANCH") || n.starts_with("S_CBRANCH_"),
        "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" => {
            !["MOVREL", "SETPC", "SWAPPC", "RFE", "CALL", "GETREG", "SETREG", "WREXEC", "GPR_IDX", "SETKILL", "SETHALT"].iter().any(|k| n.contains(k))
        }
        "ENC_SMEM" => (n.starts_with("S_LOAD_") || n.starts_with("S_BUFFER_LOAD_")) && field(d, "GLC") != Some(1) && field(d, "DLC") != Some(1),
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_MIMG" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" | "ENC_EXP" => true,
        _ => valu(d) && !matches!(n, "V_READLANE_B32" | "V_READFIRSTLANE_B32" | "V_WRITELANE_B32") && !n.contains("MOVREL"),
    };
    ok.then(|| written(d))
}

/// Reads of any kind, a lane's own bit of a mask included, and the registers replaced.
fn any_use(d: &Decoded, u: Uses) -> Uses {
    let (whole, written) = x64_masks::uses(d);
    if u.read == !0 {
        return Uses { read: whole | SCC | EXEC, written: written & !SCC, ..Default::default() };
    }
    let mut read = u.read | u.inputs | whole;
    if u.save != 0 {
        read |= EXEC;
    }
    if matches!(d.inst.name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
        read |= 3 << 106;
        if let Some(r) = field(d, "SRC2").filter(|&r| r <= 126) {
            read |= 3 << r;
        }
    }
    Uses { read, written: u.written, ..Default::default() }
}

/// Bit n of `empty`: the pair s[n], s[n + 1] has no lane of a half that has none in EXEC at
/// the vote. The pairs still known empty after `d`, which may write `written`.
fn empty_after(d: &Decoded, u: Uses, written: u128, empty: u128) -> u128 {
    let is = |f: &str| field(d, f).is_some_and(|r| r == 128 || (r <= 126 && empty >> r & 1 == 1));
    let dst = match d.inst.name {
        "S_AND_SAVEEXEC_B64" => field(d, "SDST").filter(|_| empty >> 126 & 1 == 1),
        "S_AND_B64" => field(d, "SDST").filter(|_| is("SSRC0") || is("SSRC1")),
        "S_ANDN2_B64" | "S_MOV_B64" => field(d, "SDST").filter(|_| is("SSRC0")),
        "S_OR_B64" | "S_XOR_B64" => field(d, "SDST").filter(|_| is("SSRC0") && is("SSRC1")),
        _ => mask_exchange::mask_dst(d, u).filter(|_| empty >> 126 & 1 == 1).map(|m| m.trailing_zeros() as u64),
    };
    let keeps_exec = d.inst.name == "S_AND_SAVEEXEC_B64" && empty >> 126 & 1 == 1;
    let mut empty = empty & !(written | written >> 1);
    if let Some(r) = dst.filter(|&r| r <= 126) {
        empty |= 1 << r;
    }
    if keeps_exec {
        empty |= 1 << 126;
    }
    empty
}

/// The vote at `branch` (an `s_cbranch_execz` to the instruction `end`), if the instructions it
/// jumps over are lane work that leaves EXEC without a lane of a half that entered with none
/// and no scalar a later instruction reads (`live`: any read, at the join).
fn vote(cfg: &Cfg, info: &[Uses], x64: &BTreeMap<u64, u128>, branch: usize, end: usize, live: u128) -> Option<Vote> {
    let index_of = |pc: u64| cfg.insts.binary_search_by_key(&pc, |d| d.pc).ok();
    let inside = branch + 1..end;
    let mut alone = true;
    for d in cfg.insts[..branch].iter().chain(&cfg.insts[end..]) {
        match rdna2::branch_target(d).and_then(index_of) {
            Some(t) if inside.contains(&t) => return None,
            Some(t) if t == branch || t == end => alone = false,
            _ => {}
        }
    }
    let mut v = Vote { branch, join: cfg.insts[end].pc, masks: Vec::new(), writes_exec: false, restore: None };
    let mut written_all = 0;
    let mut joins: BTreeMap<usize, u128> = BTreeMap::new();
    let mut empty = Some(1u128 << 126);
    for i in inside {
        let d = &cfg.insts[i];
        let written = lane_work(d)?;
        written_all |= written;
        if let Some(e) = joins.remove(&i) {
            empty = Some(empty.map_or(e, |x| x & e));
        }
        if valu(d) && written != 0 {
            match mask_exchange::cmp_dst(d, info[i]) {
                Some(m) => v.masks.push((i, m)),
                None if x64.get(&d.pc).is_some_and(|live| live & written == 0) => {}
                None => return None,
            }
        }
        let Some(e) = empty else { continue };
        let e = empty_after(d, info[i], written, e);
        if e >> 126 & 1 == 0 {
            return None;
        }
        empty = Some(e);
        if let Some(t) = rdna2::branch_target(d) {
            let t = index_of(t).filter(|&t| t > i && t <= end)?;
            joins.entry(t).and_modify(|x| *x &= e).or_insert(e);
            if d.inst.name == "S_BRANCH" {
                empty = None;
            }
        } else if d.enc.name == "ENC_SOPP" && d.inst.name.starts_with("S_CBRANCH_") {
            return None;
        }
    }
    v.writes_exec = written_all & EXEC != 0;
    let saved = branch.checked_sub(1).map(|i| &cfg.insts[i]).filter(|d| alone && d.inst.name == "S_AND_SAVEEXEC_B64")
        .and_then(|d| field(d, "SDST")).filter(|&s| s <= 122 && s % 2 == 0 && written_all & (3 << s) == 0);
    let j = &cfg.insts[end];
    if let Some(s) = saved.filter(|_| j.inst.name == "S_OR_B64" && field(j, "SDST") == Some(126)) {
        let srcs = (field(j, "SSRC0"), field(j, "SSRC1"));
        if srcs == (Some(126), Some(s)) || srcs == (Some(s), Some(126)) {
            v.restore = Some(end);
        }
    }
    (written_all & !EXEC & live == 0).then_some(v)
}

/// VALU instructions whose result in a lane is a function of their operands in that lane.
fn lane_arithmetic(d: &Decoded) -> bool {
    let n = d.inst.name;
    valu(d) && d.variant == Variant::Plain
        && !["READLANE", "READFIRSTLANE", "WRITELANE", "MBCNT", "PERMLANE", "REL", "SWAP", "INTERP"].iter().any(|k| n.contains(k))
}

/// The `v_readfirstlane`s (by pc) of a value every lane of EXEC holds: lane arithmetic on
/// scalars, on masks with one bit for all of EXEC's lanes and on such values again, with no
/// write of EXEC since the first of it in the block.
pub(super) fn uniform_reads(cfg: &Cfg) -> BTreeSet<u64> {
    let mut reads = BTreeSet::new();
    for b in cfg.blocks.iter().filter(|_| enabled()) {
        let mut vgprs = BTreeSet::new();
        let mut masks = 1u128 << 126;
        for d in b.insts.iter().map(|&i| &cfg.insts[i]) {
            let name = d.inst.name;
            let (mut read, to) = rdna2::vgpr_uses(d);
            if name.contains("MAC") || matches!(name, "V_DOT2C_F32_F16" | "V_DOT4C_I32_I8") || d.ienc.operands.iter().any(|o| o.field == Some("VDST") && o.size < 32) {
                read.extend(&to);
            }
            let mask = |f: &str| field(d, f).is_some_and(|r| matches!(r, 128 | 193) || (r <= 126 && masks >> r & 1 == 1));
            let select = d.ienc.operands.iter().filter(|o| o.input && matches!(o.ty, "OPR_VCC" | "OPR_SREG")).all(|o| o.field.map_or(masks >> 106 & 1 == 1, |f| mask(f)));
            let w = written(d);
            let uniform = lane_arithmetic(d) && select && read.iter().all(|r| vgprs.contains(r));
            if name == "V_READFIRSTLANE_B32" && d.variant == Variant::Plain && read.iter().all(|r| vgprs.contains(r)) {
                reads.insert(d.pc);
            }
            if name.contains("REL") {
                vgprs.clear();
            }
            for r in to {
                if uniform && w == 0 {
                    vgprs.insert(r);
                } else {
                    vgprs.remove(&r);
                }
            }
            let dst = match name {
                "S_CSELECT_B64" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64" | "S_NAND_B64" | "S_NOR_B64" | "S_XNOR_B64" => {
                    field(d, "SDST").filter(|_| mask("SSRC0") && mask("SSRC1"))
                }
                "S_MOV_B64" | "S_NOT_B64" => field(d, "SDST").filter(|_| mask("SSRC0")),
                _ => mask_exchange::mask_dst(d, mask_exchange::uses(d)).filter(|_| uniform).map(|m| m.trailing_zeros() as u64),
            };
            masks &= !(w | w >> 1);
            if w & EXEC != 0 {
                vgprs.clear();
                masks = 0;
            } else if let Some(r) = dst.filter(|&r| r <= 122) {
                masks |= 1 << r;
            }
            masks |= 1 << 126;
        }
    }
    reads
}

impl Lw {
    /// A half's lanes as a mask: `n` of them, from lane 0.
    fn lanes_mask(&mut self, n: Value) -> Value {
        let k = self.c(32);
        let s = self.sub(k, n);
        let s = self.andc(s, 31);
        let ones = self.c(!0);
        let m = self.bin(BinOp::LShr, ones, s);
        let none = self.cmpc(Pred::Eq, n, 0);
        self.selc(none, 0, m)
    }

    /// Split form, `v_readfirstlane` of `v`, which every lane of EXEC (lo, hi) holds: this
    /// half's first running lane of EXEC when both halves have one, the exchange otherwise.
    pub(super) fn read_first_lane_uniform(&mut self, v: Value, lo: Value, hi: Value) -> super::lower::LResult<Value> {
        let u = self.upper;
        let (mine, theirs) = match self.live_exec {
            Some((l, h)) => (self.sel(u, h, l), self.sel(u, l, h)),
            None => {
                let t = self.s.m.i1c(true);
                let n = self.s.wave_all_bit_count(t);
                (self.lanes_mask(n), self.lanes_mask(self.xn))
            }
        };
        let (own, other) = (self.sel(u, hi, lo), self.sel(u, lo, hi));
        let (own, other) = (self.and(own, mine), self.and(other, theirs));
        let l = self.firstbitlow(own);
        let l = self.andc(l, 31);
        let r = self.s.wave_read_lane_at(v, l);
        let out = self.tmp_var();
        self.wr(out, r);
        let (a, b) = (self.cmpc(Pred::Eq, own, 0), self.cmpc(Pred::Eq, other, 0));
        let lone = self.lor(a, b);
        let sites = self.exchange_sites;
        self.guarded(lone, &mut |lw| {
            let l = lw.first_lane(lo, hi);
            let r = lw.read_lane_uniform(v, l);
            lw.wr(out, r);
            Ok(())
        })?;
        self.exchange_sites = sites;
        Ok(self.rd(out))
    }
}

fn entry_at(cfg: &Cfg, entry: &[u128], pc: u64) -> u128 {
    cfg.blocks.iter().zip(entry).filter(|(b, _)| b.pc == pc).fold(0, |a, (_, &e)| a | e)
}

fn candidates(cfg: &Cfg, info: &[Uses]) -> Vec<Vote> {
    let votes: Vec<(usize, usize)> = cfg.blocks.iter().filter_map(|b| {
        let Term::Cond(i, ..) = b.term else { return None };
        let d = &cfg.insts[i];
        let t = rdna2::branch_target(d).filter(|_| d.inst.name == "S_CBRANCH_EXECZ" && d.far_target.is_none())?;
        let end = cfg.insts.binary_search_by_key(&t, |d| d.pc).ok().filter(|&e| e > i)?;
        Some((i, end))
    }).collect();
    // an indirect jump could enter a skipped side
    if votes.is_empty() || cfg.insts.iter().any(|d| d.inst.flags & rdna2::F_INDIRECT != 0 && d.far_target.is_none()) {
        return Vec::new();
    }
    let any: Vec<Uses> = cfg.insts.iter().zip(info).map(|(d, &u)| any_use(d, u)).collect();
    let (live, _) = mask_exchange::demand(cfg, &any);
    let x64 = x64_masks::by_pc(&cfg.insts, false);
    let mut seen = std::collections::BTreeSet::new();
    votes.into_iter().filter(|&(i, _)| seen.insert(i))
        .filter_map(|(i, end)| vote(cfg, info, &x64, i, end, entry_at(cfg, &live, cfg.insts[end].pc)))
        .collect()
}

/// `s_or_b64 exec, exec, s` joins that restore the EXEC saved before a local vote:
/// since EXEC on the skipped side is within `s`, the OR equals `s` without reading EXEC whole.
pub(super) fn restore_joins(cfg: &Cfg, info: &[Uses]) -> Vec<usize> {
    if !enabled() {
        return Vec::new();
    }
    candidates(cfg, info).into_iter().filter_map(|v| v.restore).collect()
}

/// Takes the EXEC read off every branch that is a local vote and gives the whole demand after
/// each instruction (`mask_exchange::demand`). A vote is local while no compare of its skipped
/// side is exchanged (the halves would meet out of step) and, if that side writes EXEC, EXEC is
/// not read whole at the join.
pub(super) fn local_votes(cfg: &Cfg, info: &mut [Uses]) -> Vec<u128> {
    let mut votes = if enabled() { candidates(cfg, info) } else { Vec::new() };
    for i in votes.iter().filter_map(|v| v.restore) {
        info[i].inputs &= !EXEC;
    }
    loop {
        for v in &votes {
            info[v.branch].read &= !EXEC;
        }
        let (entry, after) = mask_exchange::demand(cfg, info);
        let n = votes.len();
        votes.retain(|v| {
            let local = v.masks.iter().all(|&(i, m)| after[i] & m == 0) && !(v.writes_exec && entry_at(cfg, &entry, v.join) & EXEC != 0);
            if !local {
                info[v.branch].read |= EXEC;
            }
            local
        });
        if votes.len() == n {
            return after;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::kernel::{self, KernelOptions};
    use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};

    fn ins(n: &str, enc: &str, operands: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(n, enc, operands, None).unwrap()
    }
    fn cmp(name: &str, k: u64) -> Vec<u8> {
        ins(name, "ENC_VOP3", &[("VDST", 106), ("SRC0", 128 + k), ("SRC1", 256)])
    }
    fn vmov(dst: u64, src: u64) -> Vec<u8> {
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", dst), ("SRC0", src)])
    }
    fn sop2(name: &str, dst: u64, a: u64, b: u64) -> Vec<u8> {
        ins(name, "ENC_SOP2", &[("SDST", dst), ("SSRC0", a), ("SSRC1", b)])
    }
    fn restore() -> Vec<u8> {
        sop2("S_OR_B64", 126, 126, 4)
    }
    /// `if (compare) { body }`: EXEC saved in s4, the join left to the caller
    fn vote_over(compare: Vec<u8>, body: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let body = body.concat();
        let mut v = vec![
            compare,
            ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
            ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", body.len() as u64 / 4)]),
        ];
        v.push(body);
        v
    }
    fn code(parts: &[Vec<u8>]) -> Vec<u8> {
        let mut code = parts.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        code
    }
    fn with_idioms<T>(on: bool, f: impl FnOnce() -> T) -> T {
        IDIOMS_IN_TEST.with(|c| c.set(Some(on)));
        let r = f();
        IDIOMS_IN_TEST.with(|c| c.set(None));
        r
    }
    /// whether the compare at the start of `parts` is exchanged
    fn exchanged(on: bool, parts: &[Vec<u8>]) -> bool {
        let cfg = Cfg::build(&code(parts)).unwrap();
        with_idioms(on, || mask_exchange::plan(&cfg).demand[&0] != 0)
    }
    fn first_lane(dst: u64) -> Vec<u8> {
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", dst), ("SRC0", 256)])
    }

    #[test]
    fn a_vote_over_lane_work_stays_in_each_half() {
        let mut p = vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170)]);
        assert!(!exchanged(true, &p), "no join instruction: the program ends with the narrowed EXEC");
        assert!(exchanged(false, &p));
        p.push(restore());
        p.push(first_lane(10));
        assert!(!exchanged(true, &p), "the restored EXEC is the saved one");
        assert!(exchanged(false, &p));
        let nested = [vmov(4, 170), vote_over(cmp("V_CMP_GT_U32", 4), &[vmov(4, 171)]).concat(), sop2("S_OR_B64", 126, 126, 4)].concat();
        let mut outer = vote_over(cmp("V_CMP_GT_U32", 8), &[nested]);
        outer[1] = ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 6), ("SSRC0", 106)]);
        outer.push(sop2("S_OR_B64", 126, 126, 6));
        outer.push(first_lane(10));
        assert!(!exchanged(true, &outer), "a vote inside a vote");
    }

    #[test]
    fn a_vote_over_more_than_lane_work_is_exchanged() {
        let refused = |body: &[Vec<u8>], after: &[Vec<u8>]| {
            let mut p = vote_over(cmp("V_CMP_GT_U32", 8), body);
            p.push(restore());
            p.extend(after.iter().cloned());
            exchanged(true, &p)
        };
        assert!(!refused(&[vmov(4, 170)], &[]));
        assert!(refused(&[first_lane(10)], &[]), "another lane's value: the halves meet");
        assert!(refused(&[ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 129), ("SRC1", 128)])], &[]), "a write whatever EXEC is");
        assert!(refused(&[ins("S_BARRIER", "ENC_SOPP", &[])], &[]));
        assert!(refused(&[ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)])], &[vmov(5, 8)]), "a scalar read after the join");
        assert!(!refused(&[ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)]), vmov(5, 8)], &[]), "a scalar of the side alone");
        assert!(refused(&[sop2("S_OR_B64", 126, 126, 4), vmov(4, 170)], &[]), "EXEC widened to lanes the vote left out");
        assert!(refused(&[ins("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 193)])], &[]), "every lane back on");
        assert!(refused(&[cmp("V_CMP_GT_U32", 4), sop2("S_ADD_U32", 8, 106, 107), vmov(5, 8)], &[]), "a mask of the side read as a number");
        // the join is something other than the saved EXEC's return: EXEC read whole after it
        let mut p = vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170)]);
        p.push(first_lane(10));
        assert!(exchanged(true, &p));
        // the vote's mask counted
        let mut p = vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170)]);
        p.insert(1, ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)]));
        p.push(vmov(5, 8));
        assert!(exchanged(true, &p));
        // a backward branch into the side
        let mut p = vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170), vmov(5, 170)]);
        p.push(restore());
        p.push(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0xFFFD)]));
        assert!(exchanged(true, &p));
    }

    /// v4 = 5; if (tid < 8) v4 = 42; if (tid > 40) v4 = 17; if (tid == 70) v4 = 43;
    /// then every thread stores v4 with its wave's first lane's v4 << 8
    fn three_votes() -> Vec<u8> {
        let parts = [
            vec![vmov(4, 133)],
            vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170)]), vec![restore()],
            vote_over(cmp("V_CMP_LT_U32", 40), &[vmov(4, 145)]), vec![restore()],
            vote_over(rdna2::encode("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 255), ("SRC1", 256)], Some(70)).unwrap(), &[vmov(4, 171)]), vec![restore()],
            vec![
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256 + 4)]),
                vmov(9, 10),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 9), ("SRC0", 136), ("VSRC1", 9)]),
                ins("V_OR_B32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 256 + 4), ("VSRC1", 9)]),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
                vmov(7, 128),
                ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ],
        ].concat();
        code(&parts)
    }
    const SPLIT: KernelOptions = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };

    #[test]
    fn local_votes_leave_one_exchange_of_four() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // tests the analysis, off by default (#505)
        for threads in [64, 128] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let sites = |on| with_idioms(on, || kernel::translate_compute(&three_votes(), SPLIT, &cs)).unwrap().exchange_sites;
            assert_eq!((sites(true), sites(false)), (1, 4), "{threads} threads: the first lane's value alone is exchanged");
        }
    }

    /// The default (#505): every mask is exchanged, the idioms too, since the analyses that leave
    /// exchanges out put the halves out of step in some programs.
    #[test]
    fn by_default_every_vote_is_exchanged() {
        use crate::gpu::recomp::x64_masks::precise_masks;
        if std::env::var_os("XCL_X64_PRECISE_MASKS").is_some() {
            return; // set for a comparison run: not the default
        }
        assert!(!precise_masks());
        let cs = CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
        let sites = |on| with_idioms(on, || kernel::translate_compute(&three_votes(), SPLIT, &cs)).unwrap().exchange_sites;
        assert_eq!((sites(true), sites(false)), (4, 4));
    }

    #[test]
    fn gpu_split_wave64_local_votes_leave_what_the_exchange_leaves() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = three_votes();
        for threads in [32u32, 48, 64, 128] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let run = |on: bool| {
                let k = with_idioms(on, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap();
                runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap()
            };
            let (mem, mem_off) = (run(true), run(false));
            let v4 = |tid: u32| if tid == 70 { 43 } else if tid > 40 { 17 } else if tid < 8 { 42 } else { 5 };
            for tid in 0..threads {
                assert_eq!(mem[tid as usize], v4(tid) | v4(tid & !63) << 8, "thread {tid} of {threads}");
            }
            assert_eq!(mem[..threads as usize], mem_off[..threads as usize], "{threads} threads");
        }
    }

    #[test]
    fn a_scalar_constant_asks_for_no_mask_whole() {
        let sopk = |n: &str, dst: u64| ins(n, "ENC_SOPK", &[("SDST", dst), ("SIMM16", 7)]);
        let select = ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 128), ("SRC1", 129), ("SRC2", 106)]);
        let around = |k: Vec<u8>| [cmp("V_CMP_GT_U32", 8), k, select.clone()];
        for (n, dst) in [("S_MOVK_I32", 8), ("S_ADDK_I32", 8), ("S_MULK_I32", 8), ("S_CMOVK_I32", 8), ("S_CMPK_EQ_I32", 8)] {
            assert!(!exchanged(true, &around(sopk(n, dst))), "{n}");
            assert!(exchanged(false, &around(sopk(n, dst))), "{n}");
        }
        assert!(exchanged(true, &around(sopk("S_ADDK_I32", 106))), "the mask as a number");
        assert!(exchanged(true, &around(sopk("S_CMPK_EQ_I32", 107))));
        // replacing one word of VCC keeps the other half's own word valid for lane-local V_CNDMASK,
        // while reading the surviving half whole still demands the compare
        assert!(!exchanged(true, &around(sopk("S_MOVK_I32", 107))), "half replaced, lane-only read");
        let mut whole_other = around(sopk("S_MOVK_I32", 107)).to_vec();
        whole_other.push(ins("S_MOV_B32", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 106)]));
        assert!(exchanged(true, &whole_other), "half replaced, surviving half read whole");
        assert!(exchanged(true, &around(ins("S_GETREG_B32", "ENC_SOPK", &[("SDST", 8), ("SIMM16", 1)]))));
    }

    #[test]
    fn a_vote_over_a_wait_stays_in_each_half() {
        let wait = ins("S_WAITCNT_VSCNT", "ENC_SOPK", &[("SDST", 125), ("SIMM16", 0)]);
        let mut p = vote_over(cmp("V_CMP_GT_U32", 8), &[vmov(4, 170), wait]);
        p.push(restore());
        p.push(first_lane(10));
        assert!(!exchanged(true, &p));
        assert!(exchanged(false, &p));
    }

    #[test]
    fn a_first_lane_of_scalar_arithmetic_is_uniform() {
        let read = ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 256 + 1)]);
        let double = ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 1)]);
        let uniform = |before: &[Vec<u8>]| {
            let mut p = before.to_vec();
            p.push(read.clone());
            let cfg = Cfg::build(&code(&p)).unwrap();
            let at = cfg.insts.iter().find(|d| d.inst.name == "V_READFIRSTLANE_B32").unwrap().pc;
            assert!(with_idioms(false, || uniform_reads(&cfg)).is_empty());
            with_idioms(true, || uniform_reads(&cfg)).contains(&at)
        };
        assert!(uniform(&[vmov(1, 3), double.clone()]));
        assert!(!uniform(&[]), "a register from before the block");
        assert!(!uniform(&[vmov(1, 256)]), "the thread's own id");
        assert!(!uniform(&[vmov(1, 3), ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 256 + 1), ("VSRC1", 0)])]));
        assert!(!uniform(&[vmov(1, 3), sop2("S_OR_B64", 126, 126, 4)]), "lanes that were off when it was written");
        assert!(!uniform(&[vmov(1, 3), ins("V_MBCNT_LO_U32_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 193), ("SRC1", 256 + 1)])]), "a lane's rank");
        assert!(!uniform(&[vmov(1, 3), ins("V_WRITELANE_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 129), ("SRC1", 128)])]));
        assert!(!uniform(&[vmov(6, 128), vmov(7, 128), ins("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("VDST", 1), ("SADDR", 125)])]), "memory another wave may write");
        let select = |mask: Vec<u8>| [mask, ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 128), ("SRC1", 129), ("SRC2", 8)])];
        assert!(uniform(&select(sop2("S_CSELECT_B64", 8, 126, 128))), "all of EXEC's lanes or none");
        assert!(!uniform(&select(ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 130), ("SRC1", 256)]))), "a mask of some lanes");
        assert!(uniform(&select(ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 130), ("SRC1", 3)]))), "a compare of scalars");
        assert!(!uniform(&[sop2("S_CSELECT_B64", 8, 126, 128), ins("S_BITSET1_B64", "ENC_SOP1", &[("SDST", 8), ("SSRC0", 129)]), select(vec![])[1].clone()]), "a mask changed in one lane");
        let fmas = ins("V_DIV_FMAS_F32", "ENC_VOP3", &[("VDST", 1), ("SRC0", 129), ("SRC1", 130), ("SRC2", 131)]);
        assert!(uniform(&[sop2("S_CSELECT_B64", 106, 126, 128), fmas.clone()]));
        assert!(!uniform(&[cmp("V_CMP_GT_U32", 8), fmas]), "a mask of some lanes in VCC");
        assert!(!uniform(&[cmp("V_CMP_GT_U32", 8), ins("V_ADD_CO_CI_U32", "VOP3_SDST_ENC", &[("VDST", 1), ("SDST", 125), ("SRC0", 129), ("SRC1", 130), ("SRC2", 106)])]), "a carry in of some lanes");
        assert!(!uniform(&[vmov(1, 256), ins("V_CVT_F16_F32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 3)])]), "the half a 16-bit result keeps");
        assert!(!uniform(&[vmov(1, 256), vmov(2, 3), ins("V_DOT2C_F32_F16", "ENC_VOP2", &[("VDST", 1), ("SRC0", 3), ("VSRC1", 2)])]), "an accumulator");
    }

    /// v1 = tid + 100; then for each of six masks: under it v1 = 2 * (33 + j), s[10 + j] =
    /// the first lane's v1; every thread stores the six, a byte each
    fn six_first_lanes() -> Vec<u8> {
        let lit = |n: &str, enc: &str, f: &[(&str, u64)], l: u32| rdna2::encode(n, enc, f, Some(l)).unwrap();
        let masks = [
            cmp("V_CMP_LT_U32", 40), cmp("V_CMP_GT_U32", 8),
            lit("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 255), ("SRC1", 256)], 200),
            cmp("V_CMP_GT_U32", 60),
            lit("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 255), ("SRC1", 256)], 100),
            lit("V_CMP_GT_U32", "ENC_VOP3", &[("VDST", 106), ("SRC0", 255), ("SRC1", 256)], 80),
        ];
        let mut p = Vec::new();
        for (j, mask) in masks.into_iter().enumerate() {
            let j = j as u64;
            p.extend([
                lit("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 255), ("VSRC1", 0)], 100),
                mask,
                ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 4), ("SSRC0", 106)]),
                vmov(1, 128 + 33 + j),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 129), ("VSRC1", 1)]),
                ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 10 + j), ("SRC0", 256 + 1)]),
                restore(),
            ]);
        }
        for (j, into, shift) in [(11, 10, 8), (12, 10, 16), (13, 10, 24), (15, 14, 8)] {
            p.push(sop2("S_LSHL_B32", j, j, 128 + shift));
            p.push(sop2("S_OR_B32", into, into, j));
        }
        p.extend([
            vmov(4, 10), vmov(5, 14), vmov(7, 128),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 131), ("VSRC1", 0)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 132), ("VSRC1", 6)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 5), ("SADDR", 125)]),
        ]);
        code(&p)
    }

    #[test]
    fn uniform_first_lanes_leave_the_masks_to_exchange() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // tests the analysis, off by default (#505)
        let code = six_first_lanes();
        let cfg = Cfg::build(&code).unwrap();
        assert_eq!(with_idioms(true, || uniform_reads(&cfg)).len(), 6);
        let cs = CsInterface { threads: [128, 1, 1], tid_components: 1, ..Default::default() };
        let sites = |on| with_idioms(on, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap().exchange_sites;
        // With lazy meets on compute, the six masks and six deferred first-lane reads collapse to 2 meets (vs 12 off).
        assert_eq!((sites(true), sites(false)), (2, 12));
    }

    #[test]
    fn gpu_split_wave64_uniform_first_lanes_read_what_the_exchange_reads() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = six_first_lanes();
        let on: [fn(u32) -> bool; 6] = [|t| t > 40, |t| t < 8, |t| t == 200, |t| t < 60, |t| t > 100, |t| t < 80];
        for threads in [32u32, 48, 64, 96, 128] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let run = |idioms: bool| {
                let k = with_idioms(idioms, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap();
                runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; 2 * threads as usize]).unwrap()
            };
            let (mem, mem_off) = (run(true), run(false));
            for tid in 0..threads {
                let wave = tid & !63;
                let first = |j: usize| if (wave..threads.min(wave + 64)).any(on[j]) { 2 * (33 + j as u32) } else { 100 + wave };
                let want = [first(0) | first(1) << 8 | first(2) << 16 | first(3) << 24, first(4) | first(5) << 8];
                assert_eq!(mem[2 * tid as usize..][..2], want, "thread {tid} of {threads}");
            }
            assert_eq!(mem[..2 * threads as usize], mem_off[..2 * threads as usize], "{threads} threads");
        }
    }

    /// What the halves of a pack's wave64 compute and mesh programs exchange, with the idioms
    /// and without, and how often the instructions other idioms would start from occur
    /// (`XCL_SAMPLE_RPF`).
    #[test]
    #[ignore]
    fn retail_wave64_compute_exchange_census() {
        use crate::gpu::recomp::{self, Mode};
        let Ok(path) = std::env::var("XCL_SAMPLE_RPF") else { return };
        let data = std::fs::read(path).unwrap();
        let mut seen = std::collections::BTreeSet::new();
        let mut n: BTreeMap<&str, usize> = BTreeMap::new();
        for r in crate::gpu::pack::scan(&data, 0x40) {
            let Some(blob) = crate::gpu::pack::inflate(&data, &r) else { continue };
            let Some(sh) = crate::gpu::xbox::parse(&blob) else { continue };
            for f in &sh.fssm {
                let Some(p) = f.programs.first() else { continue };
                let code = &f.data[p.offset..p.offset + p.len];
                if !matches!(recomp::interface(&blob, &sh, f), Some(Mode::Compute(_) | Mode::Mesh(_))) || !recomp::fssm_wave64(f, code) || !seen.insert(code.to_vec()) {
                    continue;
                }
                let Ok(mut cfg) = Cfg::build(code) else { continue };
                *n.entry("programs").or_default() += 1;
                if cfg.insts.iter().any(kernel::real_lds_access) {
                    *n.entry("programs with LDS (every mask exchanged)").or_default() += 1;
                    continue;
                }
                super::super::waterfall::collapse(&mut cfg);
                let lowered: Vec<usize> = cfg.rpo.iter().flat_map(|&b| cfg.blocks[b].insts.iter().copied()).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                let masks = |on| with_idioms(on, || mask_exchange::plan(&cfg)).demand.values().filter(|&&d| d != 0).count();
                let (on, off) = (masks(true), masks(false));
                *n.entry("compares exchanged, idioms off").or_default() += off;
                *n.entry("compares exchanged, idioms on").or_default() += on;
                let mut others = 0;
                for &i in &lowered {
                    let d = &cfg.insts[i];
                    let glc = d.enc.name == "ENC_SMEM" && (field(d, "GLC") == Some(1) || field(d, "DLC") == Some(1));
                    let kind = match d.inst.name {
                        "V_READFIRSTLANE_B32" => "v_readfirstlane",
                        "V_READLANE_B32" => "v_readlane",
                        "DS_BPERMUTE_B32" => "ds_bpermute",
                        "S_BCNT1_I32_B64" => "(s_bcnt1_i32_b64)",
                        "V_MBCNT_LO_U32_B32" | "V_MBCNT_HI_U32_B32" => "(v_mbcnt)",
                        "S_FF1_I32_B64" => "(s_ff1_i32_b64)",
                        "S_CBRANCH_VCCZ" | "S_CBRANCH_VCCNZ" => "(s_cbranch_vcc*)",
                        "S_CBRANCH_EXECNZ" => "(s_cbranch_execnz)",
                        _ if glc => "coherent scalar load",
                        _ => continue,
                    };
                    others += usize::from(!kind.starts_with('('));
                    *n.entry(kind).or_default() += 1;
                }
                *n.entry("v_readfirstlane of a value every lane of EXEC holds").or_default() += with_idioms(true, || uniform_reads(&cfg)).len();
                let votes = cfg.blocks.iter().filter(|b| matches!(b.term, Term::Cond(i, ..) if cfg.insts[i].inst.name == "S_CBRANCH_EXECZ")).count();
                *n.entry("(s_cbranch_execz)").or_default() += votes;
                *n.entry("(s_cbranch_execz over lane work)").or_default() += with_idioms(true, || candidates(&cfg, &cfg.insts.iter().map(mask_exchange::uses).collect::<Vec<_>>())).len();
                if off + others > 0 {
                    *n.entry("programs that exchange, idioms off").or_default() += 1;
                }
                if on + others > 0 {
                    *n.entry("programs that exchange, idioms on").or_default() += 1;
                }
            }
        }
        for (k, v) in n {
            println!("{v:>8}  {k}");
        }
    }
}

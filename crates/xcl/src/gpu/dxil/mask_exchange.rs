//! Whole-wave demand through scalar mask operations in a split compute shader.
//! A half-local pair has the right bits in its own dword. Aligned moves and bitwise
//! operations preserve that property, including at CFG joins. A scalar observer
//! needs both words, so it forces the contributing ballots to exchange.
//!
//! A branch on EXEC that only skips code no lane would run is not such an observer
//! (`skip_is_local`): each half takes it on its own word, and the masks that feed it
//! stay in their halves.
//!
//! The lazy form (compute programs) exchanges nothing where a ballot is made. A half's own
//! word of every pair is right at all times; the other word is stale until the halves meet,
//! which they do before the first instruction that reads a stale pair whole, with every
//! stale pair that is read whole later. A `v_readlane` / `v_readfirstlane` keeps its half's
//! value the same way, until its destination is read (`meets`).
use std::collections::{BTreeMap, BTreeSet};

use super::cfg::{Cfg, Term};
use crate::gpu::{rdna2::{self, Decoded, Variant}, recomp::x64_masks};

pub(super) const EXEC: u128 = 3 << 126;
pub(super) const SCC: u128 = 1 << 125; // NULL in the ISA operands, SCC in the lowering
const VCC: u128 = 3 << 106;

#[derive(Default)]
pub(super) struct Plan {
    pub demand: BTreeMap<u64, u128>,
    // A member queues its ballot word. The last member exchanges and writes all destinations.
    pub batch_end: BTreeMap<u64, bool>,
    pub uniform_reads: BTreeSet<u64>,
    pub words: u32,
    // `s_cbranch_execz` / `s_cbranch_execnz` each half decides from its own EXEC word.
    pub local_branch: BTreeSet<u64>,
    // Lazy form: the halves meet before the instruction (or branch) at the address.
    pub meet: BTreeMap<u64, Vec<Item>>,
    // Lazy form: a lane read that keeps its half's value for a later meet: its slot, and
    // whether the half's own EXEC word decides the lane (`v_readfirstlane` under a stale EXEC).
    pub lane: BTreeMap<u64, (u8, bool)>,
    // Lazy form: the instructions a half lowers from what it has alone.
    pub how: BTreeMap<u64, How>,
    // Lazy form: the hardware waves need nothing of one another (`apart`).
    pub apart: bool,
    // Lazy form: the branches at a loop's end that a half takes on its own word of the
    // loop's mask s[r:r+1] (`leave_is_local`).
    pub own_scc: BTreeMap<u64, u8>,
}

/// A compute program's thread id in its group at launch: the components v0..v2 hold (a bit
/// each), and those that are not 0 in every thread.
#[derive(Clone, Copy, Default)]
pub(super) struct Tid {
    pub held: u8,
    pub wide: u8,
}

/// Lazy form: an instruction each half lowers without the other (`known`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum How {
    /// `v_readfirstlane` of a VGPR with one value in every lane: the half's own first lane
    OwnFirst,
    /// a compare for equality of a scalar (operand 0 or 1) with the lane's number: EXEC and
    /// the scalar's bit, no ballot
    LaneBit(u8),
    /// a step of a reduction that the halves make when they meet (`fold`): not lowered
    Folded,
}

/// The operation of a reduction over the wave (`fold`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Fold {
    Or,
    And,
    Xor,
    Add,
    UMin,
    UMax,
    IMin,
    IMax,
}

/// What each half gives the other at a meet of the lazy form.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Item {
    /// its own word of the pair s[r:r+1] (126: EXEC)
    Pair(u8),
    /// what a lane read kept in `slot`, for the register `dst`
    Lane { slot: u8, dst: u8, exec: bool },
    /// its own lane 0 of a reduction in `slot`: `dst` is the two halves' folded with `op`
    Reduce { slot: u8, dst: u8, op: Fold },
}

/// The words of one meet (the exchange slot), and of the lane reads that may wait for one.
pub(super) const MEET_WORDS: u32 = 16;
const LANE_WORDS: usize = 10;

#[derive(Clone, Copy, Default)]
pub(super) struct Uses {
    pub read: u128,
    pub written: u128,
    // Transfer inputs whose whole value is required only when these outputs are observed.
    pub if_live: u128,
    pub inputs: u128,
    pub save: u128,
    // A compare whose mask is a function of EXEC, word by word: no ballot.
    pub uniform: bool,
}

impl Uses {
    pub(super) fn before(self, live: u128) -> u128 {
        let mut before = self.read | (live & !self.written);
        if live & self.if_live != 0 { before |= self.inputs; }
        if live & self.save != 0 { before |= EXEC; }
        before
    }
}

pub(super) fn uses(d: &Decoded) -> Uses {
    uses_rfl(d, &BTreeSet::new())
}

/// `uses` where the `v_readfirstlane`s at `rfl_per_lane` (collapsed 1-dword bindless
/// waterfalls, `waterfall::collapse`) are per-lane copies that read no EXEC.
fn uses_rfl(d: &Decoded, rfl_per_lane: &BTreeSet<u64>) -> Uses {
    let (mut read, regs) = x64_masks::uses(d);
    // A multiword SGPR destination can span NULL (125). write64 skips that
    // dword. Only a real SCC definition may kill demand for SCC here.
    let mut written = regs & !SCC;
    let name = d.inst.name;
    // Relative operands, B32 EXEC updates and special control instructions do not
    // necessarily read/replace the registers described by the ordinary operand list.
    // An LDS access and a swizzle (lanes of the reader's half) read EXEC lane by lane.
    let opaque = || Uses { read: !0, written: 0, if_live: 0, inputs: 0, save: 0, uniform: false };
    let save = name.contains("SAVEEXEC") && name.ends_with("_B64");
    let plain_k = super::idioms::plain_sopk(name) || (super::idioms::enabled() && name == "S_SETREG_IMM32_B32");
    if name.contains("MOVREL") || (name.contains("SETREG") && !plain_k) || name.contains("WREXEC")
        || (name.contains("SAVEEXEC") && !save)
        || matches!(name, "DS_BPERMUTE_B32" | "DS_PERMUTE_B32") || (d.enc.name == "ENC_SOPK" && !plain_k) {
        return opaque();
    }
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    // (A pair with one word overwritten keeps the other: a half's own word of it is still
    // right, and a whole read of either word is a read of that register.)
    for o in d.ienc.operands {
        if o.ty == "OPR_SSRC_SPECIAL_SCC" {
            if o.input { read |= SCC; }
            // Only kill SCC for operations whose lowering unconditionally sets it.
            if o.output && (name.starts_with("S_CMP_") || name.starts_with("S_CMPK_") || save || matches!(name, "S_ADDK_I32" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64" | "S_NAND_B64"
                | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_AND_B32"
                | "S_XOR_B32" | "S_ADD_I32" | "S_SUB_I32" | "S_ADD_U32" | "S_ADDC_U32"
                | "S_LSHL_B32" | "S_LSHR_B32" | "S_ASHR_I32" | "S_LSHL_B64")) { written |= SCC; }
        }
        if o.input && o.field.and_then(field) == Some(253) { read |= SCC; }
    }
    // (SDWA and DPP operands are of the lane or of its row: the half's own EXEC word)
    if d.variant != Variant::Plain && d.enc.name == "ENC_VOPC" { read |= SCC | EXEC; }
    if name == "V_READFIRSTLANE_B32" && !rfl_per_lane.contains(&d.pc) { read |= EXEC; }
    if name.starts_with("S_CBRANCH_VCC") { read |= VCC; }
    if name.starts_with("S_CBRANCH_EXEC") { read |= EXEC; }
    if name.starts_with("S_CBRANCH_SCC") || name.starts_with("S_CMOV")
        || matches!(name, "S_CSELECT_B32" | "S_CSELECT_B64" | "S_ADDC_U32" | "S_SUBB_U32") { read |= SCC; }
    if name == "S_SENDMSG" { read |= 1 << 124; }
    // A mask read in a shifted pair no longer lines up with a producer's native word.
    if matches!(name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
        if let Some(r) = field("SRC2").filter(|&r| r < 127 && r % 2 != 0) { read |= 3 << r; }
    }

    let mut u = Uses { read, written, if_live: 0, inputs: 0, save: 0, uniform: false };
    // every SAVEEXEC_B64 form combines the source and EXEC word by word
    if save || matches!(name, "S_MOV_B64" | "S_AND_B64" | "S_OR_B64" | "S_XOR_B64" | "S_ANDN2_B64" | "S_ORN2_B64"
        | "S_NAND_B64" | "S_NOR_B64" | "S_XNOR_B64" | "S_NOT_B64" | "S_CSELECT_B64") {
        // Odd pairs change which half owns a bit. Pseudo-sources like EXECZ reduce both words.
        let aligned = |r: u64| (r <= 122 || r == 126) && r % 2 == 0;
        let safe_src = |r| aligned(r) || (128..=248).contains(&r) || r == 255;
        if field("SDST").is_some_and(aligned) && ["SSRC0", "SSRC1"].iter().filter_map(|&s| field(s)).all(safe_src) {
            u.read &= SCC; // CSELECT must see the same selector even for a lane-local result
            u.inputs = read & !SCC;
            u.if_live = written;
            if save {
                u.save = written & !(SCC | EXEC);
                u.if_live = SCC | EXEC;
                // (all lanes whatever EXEC was: `s_or_saveexec_b64 sN, -1`)
                if name != "S_OR_SAVEEXEC_B64" || field("SSRC0") != Some(193) { u.inputs |= EXEC; }
            }
        } else if save {
            u.read |= EXEC;
        }
    }
    if super::idioms::enabled() && uniform_compare(d) {
        u.inputs = EXEC;
        u.if_live = written;
        u.uniform = true;
    }
    u
}

/// A compare of scalars alone (`v_cmp_ge_f32 s[2:3], s2, s24`): every lane has the same
/// result, so the mask is EXEC or 0, word by word, without a ballot (`Lw::vopc_write`).
pub(super) fn uniform_compare(d: &Decoded) -> bool {
    let name = d.inst.name;
    let scalar = |f| d.enc.field_width(f) >= 9
        && rdna2::field_value(d.enc, &d.words, f).is_some_and(|v| v <= 124 || (128..=248).contains(&v) || v == 255);
    name.starts_with("V_CMP") && !name.ends_with("64") && d.variant == Variant::Plain && scalar("SRC0") && scalar("SRC1")
}

/// The aligned pair a plain compare writes its mask to.
pub(super) fn mask_dst(d: &Decoded, u: Uses) -> Option<u128> {
    if d.inst.name.starts_with("V_CMPX_") && d.variant == Variant::Plain && u.written == EXEC { return Some(EXEC); }
    let r = u.written.trailing_zeros();
    (d.inst.name.starts_with("V_CMP_") && d.variant == Variant::Plain &&
        r <= 122 && r % 2 == 0 && u.written == 3u128 << r).then_some(u.written)
}

/// The mask of a compare that is a ballot: one half's word, or exchanged.
pub(super) fn cmp_dst(d: &Decoded, u: Uses) -> Option<u128> {
    mask_dst(d, u).filter(|_| !u.uniform)
}

/// Every scalar register `d` may read in any way (whole or lane by lane) and may write.
fn touches(d: &Decoded, u: Uses) -> (u128, u128) {
    if d.inst.name.contains("MOVREL") { return (!0, !0); }
    let bits = |v: Vec<u64>| v.into_iter().filter(|&r| r < 128 && r != 125).fold(0u128, |m, r| m | 1 << r);
    let (r, w) = rdna2::sgpr_uses(d);
    let (mut read, mut write) = (u.read | u.inputs | bits(r), u.written | bits(w));
    // the registers an operand names by its type (VCC read lane by lane too)
    for o in d.ienc.operands {
        let regs = match o.ty {
            "OPR_SSRC_SPECIAL_SCC" => SCC,
            "OPR_VCC" => VCC,
            "OPR_EXEC" | "OPR_SDST_EXEC" => EXEC,
            "OPR_SDST_M0" => 1 << 124,
            _ => 0,
        };
        if o.input { read |= regs; }
        if o.output { write |= regs; }
    }
    if d.enc.name == "ENC_VOPC" { write |= if d.inst.name.starts_with("V_CMPX") { EXEC } else { VCC }; }
    (read, write)
}

/// Whether lowering `d` can make the halves meet (an exchange, a group barrier, an LDS
/// access kept in order) or reach a lane whatever its EXEC bit. `whole` is the demand
/// after `d`, for the mask a plain compare writes.
fn may_meet(d: &Decoded, u: Uses, whole: u128) -> bool {
    let name = d.inst.name;
    if let Some(mask) = cmp_dst(d, u) { return whole & mask != 0; }
    if u.uniform { return false; }
    match d.enc.name {
        "ENC_SOPP" => matches!(name, "S_BARRIER" | "S_SENDMSG"),
        "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" => name.contains("MOVREL"),
        "ENC_SMEM" => ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1)),
        "ENC_MUBUF" | "ENC_MTBUF" | "ENC_MIMG" | "ENC_FLAT" | "ENC_FLAT_GLBL" | "ENC_FLAT_SCRATCH" => false,
        // lane reads across the wave, and every mask writer but the plain compares above
        e if e.starts_with("ENC_VOP") || e.starts_with("VOP") => name.contains("LANE") || touches(d, u).1 != 0,
        _ => true,
    }
}

/// The pairs whose word in a half stays 0 after `d` when those of `z` are 0 before it
/// (bit n: s[2n:2n+1], 63 = EXEC): what a half with no lane in EXEC holds.
fn own_zero(d: &Decoded, u: Uses, wrote: u128, z: u64) -> u64 {
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    let pair = |r: u64| (r % 2 == 0 && (r <= 122 || r == 126)).then_some(r / 2);
    let is = |code: Option<u64>| code == Some(128) || code.and_then(pair).is_some_and(|p| z >> p & 1 != 0);
    let exec = z >> 63 & 1 != 0;
    let mut out = z;
    for r in (0..128).filter(|r| wrote >> r & 1 != 0) { out &= !(1 << (r / 2)); }
    let mut set = |p: u64, zero: bool| if zero { out |= 1 << p } else { out &= !(1 << p) };
    let (a, b) = (is(field("SSRC0")), is(field("SSRC1")));
    match (d.inst.name, field("SDST").and_then(pair)) {
        ("S_MOV_B64" | "S_ANDN2_B64", Some(p)) => set(p, a),
        ("S_AND_B64", Some(p)) => set(p, a || b),
        ("S_OR_B64" | "S_XOR_B64", Some(p)) => set(p, a && b),
        ("S_AND_SAVEEXEC_B64", Some(p)) => {
            set(63, exec || a);
            if p != 63 { set(p, exec); }
        }
        // a compare gives 0 for every lane outside EXEC
        _ => if let Some(mask) = mask_dst(d, u) { set(mask.trailing_zeros() as u64 / 2, exec) },
    }
    out
}

/// Block `b` ends with a branch on EXEC == 0. A half with no lane in EXEC may take the
/// zero side while the other half takes the other, when the wave as a whole would have
/// run the code in between (up to the zero side's target): the half's lanes stay
/// outside EXEC all the way, nothing there meets the other half or reaches a lane
/// whatever its EXEC bit, every path comes to the target, and no scalar register the
/// code writes is read from the target on (the half keeps the values it had; of EXEC
/// its own word is right, so only a whole read of it counts: `whole_in`).
fn skip_is_local(cfg: &Cfg, b: usize, info: &[Uses], touch: &[(u128, u128)], meets: &[bool], live_in: &[u128], whole_in: &[u128]) -> bool {
    let Term::Cond(br, taken, fall) = cfg.blocks[b].term else { return false };
    let (zero, other) = match cfg.insts[br].inst.name {
        "S_CBRANCH_EXECZ" => (taken, fall),
        "S_CBRANCH_EXECNZ" => (fall, taken),
        _ => return false,
    };
    let n = cfg.blocks.len();
    // the zero side ends the program at once: so may the other, at any `s_endpgm`
    let ends = matches!(cfg.blocks[zero].term, Term::End)
        && cfg.blocks[zero].insts.iter().all(|&i| cfg.insts[i].enc.name == "ENC_SOPP" && !meets[i]);
    let mut inside = vec![false; n];
    let mut order = Vec::new();
    let mut stack = vec![other];
    while let Some(x) = stack.pop() {
        if x == zero || std::mem::replace(&mut inside[x], true) { continue; }
        order.push(x);
        match cfg.blocks[x].term {
            Term::End if ends => {}
            Term::End => return false,
            Term::Jump(t) => stack.push(t),
            Term::Cond(_, t, f) => stack.extend([t, f]),
        }
    }
    let mut wrote = 0;
    for &x in &order {
        let term = if let Term::Cond(i, ..) = cfg.blocks[x].term { Some(i) } else { None };
        for &i in cfg.blocks[x].insts.iter().chain(&term) {
            if meets[i] { return false; }
            wrote |= touch[i].1;
        }
    }
    if wrote & (live_in[zero] & !EXEC | whole_in[zero] & EXEC) != 0 { return false; }
    // forward from the branch: the pairs that are 0 in the half on every path
    const X: u64 = 1 << 63;
    let mut at = vec![!0u64; n];
    at[other] = X;
    loop {
        let mut changed = false;
        for &x in &order {
            let mut z = at[x];
            for &i in &cfg.blocks[x].insts {
                let scalar = matches!(cfg.insts[i].enc.name, "ENC_SOPP" | "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" | "ENC_SMEM");
                if !scalar && z & X == 0 { return false; }
                z = own_zero(&cfg.insts[i], info[i], touch[i].1, z);
            }
            let next = match cfg.blocks[x].term {
                Term::End => [None, None],
                Term::Jump(t) => [Some(t), None],
                Term::Cond(_, t, f) => [Some(t), Some(f)],
            };
            for t in next.into_iter().flatten() {
                if t == zero {
                    if z & X == 0 { return false; }
                } else if at[t] & z != at[t] {
                    at[t] &= z;
                    changed = true;
                }
            }
        }
        if !changed { return true; }
    }
}

/// Block `b` ends with `s_andn2_b64 M, M, exec` and a branch on its SCC, the end of a loop
/// that the lanes of EXEC leave: the branch, the block the loop goes on at, the block after
/// the loop, and M.
fn loop_end(cfg: &Cfg, b: usize) -> Option<(usize, usize, usize, u64)> {
    let Term::Cond(br, taken, fall) = cfg.blocks[b].term else { return None };
    let (on, out) = match cfg.insts[br].inst.name {
        "S_CBRANCH_SCC1" => (taken, fall),
        "S_CBRANCH_SCC0" => (fall, taken),
        _ => return None,
    };
    let d = &cfg.insts[*cfg.blocks[b].insts.last()?];
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    let m = field("SDST").filter(|&r| r <= 122 && r % 2 == 0)?;
    (d.inst.name == "S_ANDN2_B64" && field("SSRC0") == Some(m) && field("SSRC1") == Some(126)).then_some((br, on, out, m))
}

/// Block `b` ends a loop that way (`loop_end`). A half with no lane left in M may leave the
/// loop while the other half goes round again, when the wave as a whole would have gone
/// round with the half's lanes outside EXEC all the way: nothing in the loop meets the
/// other half, reads a lane or reaches one whatever its EXEC bit, every path comes to the
/// loop's end again, and no scalar register the loop writes is read after it (EXEC, of
/// which the half that left has the lanes that left with it, is written first thing after
/// the loop).
fn leave_is_local(cfg: &Cfg, b: usize, info: &[Uses], touch: &[(u128, u128)], meets: &[bool], live_in: &[u128]) -> bool {
    let Some((_, on, out, m)) = loop_end(cfg, b) else { return false };
    let scalar = |i: usize| matches!(cfg.insts[i].enc.name, "ENC_SOPP" | "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" | "ENC_SMEM");
    let n = cfg.blocks.len();
    let mut inside = vec![false; n];
    let mut order = Vec::new();
    let mut stack = vec![on];
    while let Some(x) = stack.pop() {
        if x == out || std::mem::replace(&mut inside[x], true) { continue; }
        order.push(x);
        match cfg.blocks[x].term {
            Term::End => return false,
            Term::Jump(t) => stack.push(t),
            Term::Cond(_, t, f) => stack.extend([t, f]),
        }
    }
    if !inside[b] { return false; }
    let mut wrote = 0;
    for &x in &order {
        let term = if let Term::Cond(i, ..) = cfg.blocks[x].term { Some(i) } else { None };
        for &i in cfg.blocks[x].insts.iter().chain(&term) {
            if meets[i] || lane_read(&cfg.insts[i]).is_some() { return false; }
            wrote |= touch[i].1;
        }
    }
    if wrote & live_in[out] != 0 { return false; }
    let fresh = cfg.blocks[out].insts.iter().find_map(|&i| {
        if !scalar(i) || touch[i].0 & EXEC != 0 { Some(false) } else if info[i].written & EXEC == EXEC { Some(true) } else { None }
    });
    if fresh != Some(true) { return false; }
    // forward from the loop's start: the pairs that are 0 in the half on every path
    const X: u64 = 1 << 63;
    let mut at = vec![!0u64; n];
    at[on] = 1 << (m / 2);
    loop {
        let mut changed = false;
        for &x in &order {
            let mut z = at[x];
            for &i in &cfg.blocks[x].insts {
                if !scalar(i) && z & X == 0 { return false; }
                z = own_zero(&cfg.insts[i], info[i], touch[i].1, z);
            }
            let next = match cfg.blocks[x].term {
                Term::End => [None, None],
                Term::Jump(t) => [Some(t), None],
                Term::Cond(_, t, f) => [Some(t), Some(f)],
            };
            for t in next.into_iter().flatten() {
                if t != out && at[t] & z != at[t] {
                    at[t] &= z;
                    changed = true;
                }
            }
        }
        if !changed { return true; }
    }
}

/// The VGPRs, a bit each.
type Vregs = [u128; 2];

fn has(s: &Vregs, v: u64) -> bool {
    v < 256 && s[(v >> 7) as usize] >> (v & 127) & 1 != 0
}

fn put(s: &mut Vregs, v: u64, on: bool) {
    if v < 256 {
        let (w, bit) = (&mut s[(v >> 7) as usize], 1u128 << (v & 127));
        if on { *w |= bit } else { *w &= !bit }
    }
}

/// What holds at a point of a compute program on every path to it, in both halves (a half
/// that takes a branch alone, `skip_is_local`, has no lane in EXEC up to where they join).
#[derive(Clone, Copy, PartialEq, Default)]
struct Known {
    // the pairs with the launch EXEC, every lane there is (bit n: s[2n:2n+1], 63: EXEC)
    launch: u64,
    // EXEC has every lane (`s_or_saveexec_b64 sN, -1`)
    ones: bool,
    // VGPRs with one value in every lane there is, and in every lane of EXEC
    all: Vregs,
    cur: Vregs,
    // VGPRs with the lane's number in every lane of EXEC, and with the lesser of it and 32
    number: Vregs,
    low: Vregs,
    // VGPRs that are 0 in no lane there is but of a thread with component n of its id 0;
    // below 2^10 and below 2^30 in every lane, and 0 less a value below 2^30
    zero: [Vregs; 3],
    small: Vregs,
    mid: Vregs,
    neg: Vregs,
    // the pairs with no lane but that of the group's thread 0 (bit n: s[2n:2n+1], 63: EXEC)
    first: u64,
}

impl Known {
    fn both(self, o: Known) -> Known {
        let and = |a: Vregs, b: Vregs| [a[0] & b[0], a[1] & b[1]];
        Known {
            launch: self.launch & o.launch,
            ones: self.ones && o.ones,
            all: and(self.all, o.all),
            cur: and(self.cur, o.cur),
            number: and(self.number, o.number),
            low: and(self.low, o.low),
            zero: [0, 1, 2].map(|c| and(self.zero[c], o.zero[c])),
            small: and(self.small, o.small),
            mid: and(self.mid, o.mid),
            neg: and(self.neg, o.neg),
            first: self.first & o.first,
        }
    }
}

/// `d` writes EXEC, and only takes lanes out of it.
fn narrows(d: &Decoded) -> bool {
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    match d.inst.name {
        "S_AND_SAVEEXEC_B64" | "S_ANDN1_SAVEEXEC_B64" => true,
        "S_AND_B64" => field("SDST") == Some(126) && (field("SSRC0") == Some(126) || field("SSRC1") == Some(126)),
        "S_ANDN2_B64" => field("SDST") == Some(126) && field("SSRC0") == Some(126),
        n => n.starts_with("V_CMPX_") && d.variant == Variant::Plain,
    }
}

fn writes_exec(d: &Decoded, wrote: u128) -> bool {
    wrote & EXEC != 0 || d.inst.name.contains("WREXEC") || d.inst.name.contains("SAVEEXEC")
}

/// A plain operation of the VALU encodings, lane by lane.
fn valu(d: &Decoded) -> bool {
    (d.enc.name.starts_with("ENC_VOP") || d.enc.name.starts_with("VOP")) && d.variant == Variant::Plain
        && !d.inst.name.contains("LANE") && !d.inst.name.contains("MOVREL")
}

/// `k` after `d` (`touch`: every scalar register it may read and write).
fn known_step(d: &Decoded, u: Uses, touch: (u128, u128), tid: Tid, k: &mut Known) {
    let name = d.inst.name;
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    let pair = |r: u64| (r % 2 == 0 && (r <= 122 || r == 126)).then_some(r / 2);
    let plain = d.variant == Variant::Plain;
    let every = k.launch >> 63 & 1 != 0 || k.ones;
    let (vr, vw) = rdna2::vgpr_uses(d);
    // one value in, one value out: an operation on a lane's own values with no mask in it,
    // and a load from one address (as a scalar load, which each half makes for itself)
    let value = valu(d) && d.enc.name != "ENC_VOPC" && touch.1 == 0 && touch.0 & (VCC | EXEC) == 0
        && !name.contains("MBCNT") && !name.contains("CNDMASK");
    let load = plain && d.enc.name == "ENC_MUBUF" && name.starts_with("BUFFER_LOAD_DWORD")
        && ["GLC", "DLC", "SLC", "LDS", "TFE"].iter().all(|f| field(f) != Some(1));
    let same = (value || load) && vr.iter().all(|&v| has(&k.all, v) || has(&k.cur, v));
    let whole = same && every && vr.iter().all(|&v| has(&k.all, v));
    let m1 = |f| field(f) == Some(193);
    let low = plain && name == "V_MBCNT_LO_U32_B32" && m1("SRC0") && field("SRC1") == Some(128);
    let number = plain && name == "V_MBCNT_HI_U32_B32" && m1("SRC0") && field("SRC1").is_some_and(|v| v >= 256 && has(&k.low, v - 256));
    // what is made of the thread's id (x | y, y << 3, 0 - x), and the compares that only the
    // group's thread 0 passes: `0 == x | y`, `y << 3 == 0 - x`
    let (a, b) = (field("SRC0"), field("VSRC1").map(|v| v + 256).or_else(|| field("SRC1")));
    let reg = |s: &Vregs, c: Option<u64>| c.is_some_and(|c| c >= 256 && has(s, c - 256));
    let below = |c: Option<u64>| reg(&k.small, c) || reg(&k.mid, c);
    let op = if value { name } else { "" };
    let shift = op == "V_LSHLREV_B32" && a.is_some_and(|c| (128..=148).contains(&c)) && reg(&k.small, b);
    let less = op == "V_SUB_NC_U32" && a == Some(128) && below(b);
    let made = |s: &Vregs| match op {
        "V_MOV_B32" => reg(s, a),
        "V_OR_B32" => reg(s, a) || reg(s, b),
        _ => (shift || less) && reg(s, b),
    };
    let zero = [0, 1, 2].map(|c| made(&k.zero[c]));
    let small = op == "V_MOV_B32" && reg(&k.small, a) || op == "V_OR_B32" && reg(&k.small, a) && reg(&k.small, b);
    let mid = !small && (op == "V_MOV_B32" && reg(&k.mid, a) || op == "V_OR_B32" && below(a) && below(b) || shift);
    let neg = op == "V_MOV_B32" && reg(&k.neg, a) || less;
    let mut first = None;
    if let (Some(mask), true) = (mask_dst(d, u), matches!(name, "V_CMP_EQ_I32" | "V_CMP_EQ_U32" | "V_CMPX_EQ_I32" | "V_CMPX_EQ_U32")) {
        let of = |c: Option<u64>| (0..3).filter(|&i| reg(&k.zero[i], c)).fold(0u8, |m, i| m | 1 << i);
        let ids = if a == Some(128) || b == Some(128) || below(a) && reg(&k.neg, b) || below(b) && reg(&k.neg, a) { of(a) | of(b) } else { 0 };
        if tid.wide != 0 && ids & tid.wide == tid.wide { first = Some(mask.trailing_zeros() as u64 / 2); }
    }
    for &v in &vw {
        put(&mut k.all, v, whole);
        put(&mut k.cur, v, same && !whole);
        put(&mut k.low, v, low);
        put(&mut k.number, v, number);
        // (lanes outside EXEC keep what they had)
        let keep = |s: &mut Vregs, on: bool| put(s, v, on && (every || has(s, v)));
        for c in 0..3 { keep(&mut k.zero[c], zero[c]); }
        keep(&mut k.small, small);
        keep(&mut k.mid, mid);
        keep(&mut k.neg, neg);
    }
    // (a pair that is made of one of these, or under such an EXEC, has no other lane either)
    k.first = own_zero(d, u, touch.1, k.first) | first.map_or(0, |p| 1 << p);
    let exec = writes_exec(d, touch.1);
    let was = k.launch;
    for r in (0..128).filter(|r| touch.1 >> r & 1 != 0) { k.launch &= !(1 << (r / 2)); }
    if exec {
        k.launch &= !(1 << 63);
        k.ones = false;
        if !narrows(d) { (k.cur, k.low, k.number) = Default::default(); }
    }
    match (name, field("SDST").and_then(pair)) {
        ("S_MOV_B64", Some(p)) => {
            if field("SSRC0").and_then(pair).is_some_and(|s| was >> s & 1 != 0) { k.launch |= 1 << p; }
            k.ones |= p == 63 && m1("SSRC0");
        }
        (_, Some(p)) if name.contains("SAVEEXEC") && name.ends_with("_B64") => {
            if p != 63 && was >> 63 & 1 != 0 { k.launch |= 1 << p; }
            k.ones = name == "S_OR_SAVEEXEC_B64" && m1("SSRC0");
        }
        _ => {}
    }
}

/// `Known` before every instruction (none: not reached).
fn known(cfg: &Cfg, info: &[Uses], touch: &[(u128, u128)], tid: Tid) -> Vec<Option<Known>> {
    let mut out: Vec<Option<Known>> = vec![None; cfg.blocks.len()];
    let mut before: Vec<Option<Known>> = vec![None; cfg.insts.len()];
    let Some(&entry) = cfg.rpo.first() else { return before };
    for last in [false, true] {
        loop {
            let mut changed = false;
            for &b in &cfg.rpo {
                let mut k = (b == entry).then(|| {
                    let mut k = Known { launch: 1 << 63, ..Default::default() };
                    for c in (0..3).filter(|c| tid.held >> c & 1 != 0) {
                        put(&mut k.zero[c], c as u64, true);
                        put(&mut k.small, c as u64, true);
                    }
                    k
                });
                for o in cfg.blocks[b].preds.iter().filter_map(|&p| out[p]) {
                    k = Some(k.map_or(o, |k| k.both(o)));
                }
                let Some(mut k) = k else { continue };
                let term = if let Term::Cond(i, ..) = cfg.blocks[b].term { Some(i) } else { None };
                for &i in cfg.blocks[b].insts.iter().chain(&term) {
                    // (several copies of one guest block, in an irreducible CFG: what all have)
                    if last { before[i] = Some(before[i].map_or(k, |o: Known| o.both(k))); }
                    known_step(&cfg.insts[i], info[i], touch[i], tid, &mut k);
                }
                changed |= out[b] != Some(k);
                out[b] = Some(k);
            }
            if !changed || last { break; }
        }
    }
    before
}

/// What a half can lower `d` as without the other, with `k` before it; and whether a half
/// with no lane in EXEC is left without the value (`only_lanes_depend`).
fn alone(d: &Decoded, u: Uses, k: &Known) -> Option<(How, bool)> {
    let field = |f| rdna2::field_value(d.enc, &d.words, f);
    let name = d.inst.name;
    if name == "V_READFIRSTLANE_B32" && lane_read(d).is_some() {
        let v = field("SRC0").filter(|&v| v >= 256)? - 256;
        // (an EXEC of one lane at most: every lane of it has the value)
        let one = has(&k.cur, v) || k.first >> 63 & 1 != 0;
        return if has(&k.all, v) { Some((How::OwnFirst, false)) } else if one { Some((How::OwnFirst, true)) } else { None };
    }
    if matches!(name, "V_CMP_EQ_I32" | "V_CMP_EQ_U32" | "V_CMPX_EQ_I32" | "V_CMPX_EQ_U32") && mask_dst(d, u).is_some() {
        let (a, b) = (field("SRC0")?, field("VSRC1").map(|v| v + 256).or_else(|| field("SRC1"))?);
        let scalar = |v: u64| v <= 105 || (128..=208).contains(&v) || v == 255;
        let number = |v: u64| v >= 256 && has(&k.number, v - 256);
        if scalar(a) && number(b) { return Some((How::LaneBit(0), false)); }
        if scalar(b) && number(a) { return Some((How::LaneBit(1), false)); }
    }
    None
}

/// Instruction `i` is a `v_readfirstlane` each half makes of its own first lane in EXEC, of
/// a VGPR with one value in every lane of EXEC: a half with no lane there gets no value.
/// That is as good while only lanes of EXEC come to depend on it: through scalar arithmetic
/// and operations on lanes, EXEC not growing, until every register made of it is dead
/// (`alive`: the registers read after an instruction).
fn only_lanes_depend(cfg: &Cfg, info: &[Uses], touch: &[(u128, u128)], alive: &[u128], i: usize) -> bool {
    // the registers without a value in such a half, after instruction `j`
    let step = |j: usize, mut t: u128| -> Option<u128> {
        let d = &cfg.insts[j];
        if touch[j].0 & t != 0 {
            let scalar = matches!(d.enc.name, "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK") && !d.inst.name.ends_with("64") && info[j].read != !0;
            // (a mask made of scalars alone is EXEC or 0 in both words: the other half's too)
            if scalar || valu(d) && info[j].uniform { t |= touch[j].1 } else if !valu(d) { return None }
        } else {
            t &= !info[j].written;
        }
        t &= alive[j];
        (t == 0 || !writes_exec(d, touch[j].1) || narrows(d)).then_some(t)
    };
    let run = |b: usize, from: usize, mut t: u128| -> Option<u128> {
        let term = if let Term::Cond(j, ..) = cfg.blocks[b].term { Some(j) } else { None };
        for &j in cfg.blocks[b].insts.iter().chain(&term).skip(from) { t = step(j, t)?; }
        Some(t)
    };
    let Some(dst) = lane_read(&cfg.insts[i]) else { return false };
    let mut at: Vec<u128> = vec![0; cfg.blocks.len()];
    let mut work = Vec::new();
    let next = |b: usize, t: u128, at: &mut Vec<u128>, work: &mut Vec<usize>| {
        let to = match cfg.blocks[b].term {
            Term::End => [None, None],
            Term::Jump(x) => [Some(x), None],
            Term::Cond(_, x, y) => [Some(x), Some(y)],
        };
        for x in to.into_iter().flatten() {
            if at[x] | t != at[x] {
                at[x] |= t;
                work.push(x);
            }
        }
    };
    for b in 0..cfg.blocks.len() {
        let Some(n) = cfg.blocks[b].insts.iter().position(|&j| j == i) else { continue };
        let Some(t) = run(b, n + 1, 1 << dst) else { return false };
        next(b, t, &mut at, &mut work);
    }
    while let Some(b) = work.pop() {
        let Some(t) = run(b, 0, at[b]) else { return false };
        next(b, t, &mut at, &mut work);
    }
    true
}

/// The VGPRs that are read after each instruction before every lane of them is written (by
/// a plain operation under an EXEC of every lane).
fn vgprs_alive(cfg: &Cfg, known: &[Option<Known>]) -> Vec<Vregs> {
    let before = |i: usize, mut live: Vregs| -> Vregs {
        let d = &cfg.insts[i];
        if d.inst.name.contains("MOVREL") { return [!0; 2]; }
        let (r, w) = rdna2::vgpr_uses(d);
        let kills = valu(d) && known[i].is_some_and(|k| k.ones);
        for &v in &w { put(&mut live, v, !kills); }
        for &v in &r { put(&mut live, v, true); }
        live
    };
    let mut live_in: Vec<Vregs> = vec![[0; 2]; cfg.blocks.len()];
    let mut alive: Vec<Vregs> = vec![[0; 2]; cfg.insts.len()];
    loop {
        let mut changed = false;
        for &b in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[b];
            let or = |a: Vregs, b: Vregs| [a[0] | b[0], a[1] | b[1]];
            let mut live = match block.term {
                Term::End => [0; 2],
                Term::Jump(t) => live_in[t],
                Term::Cond(i, t, f) => {
                    let after = or(live_in[t], live_in[f]);
                    alive[i] = or(alive[i], after);
                    before(i, after)
                }
            };
            for &i in block.insts.iter().rev() {
                alive[i] = or(alive[i], live);
                live = before(i, live);
            }
            changed |= live_in[b] != live;
            live_in[b] = live;
        }
        if !changed { return alive; }
    }
}

/// The last step of a reduction over the wave, as the console's compiler writes it after the
/// steps inside each half of the lanes: `v_readlane sA, vX, 32`, `vX = op(sA, vX)`,
/// `v_readlane sB, vX, 0` (the instructions `w`), with every lane in EXEC and neither sA nor
/// vX read after. Each half keeps its own lane 0 of vX at the third, and the two are folded
/// when the halves next meet (`Item::Reduce`); the first two are not lowered (`How::Folded`).
fn fold(cfg: &Cfg, w: &[usize], known: &[Option<Known>], alive: &[u128], valive: &[Vregs]) -> Option<Fold> {
    let [d1, d2, d3] = [w[0], w[1], w[2]].map(|i| &cfg.insts[i]);
    let field = |d: &Decoded, f| rdna2::field_value(d.enc, &d.words, f);
    let lane = |d: &Decoded, n: u64| d.inst.name == "V_READLANE_B32" && field(d, "SRC1") == Some(128 + n);
    let (sa, sb) = (lane_read(d1)? as u64, lane_read(d3)? as u64);
    let x = field(d1, "SRC0").filter(|&v| v >= 256)?;
    if !lane(d1, 32) || !lane(d3, 0) || field(d3, "SRC0") != Some(x) || !known[w[0]]?.ones { return None; }
    let op = match d2.inst.name {
        "V_OR_B32" => Fold::Or,
        "V_AND_B32" => Fold::And,
        "V_XOR_B32" => Fold::Xor,
        "V_ADD_NC_U32" => Fold::Add,
        "V_MIN_U32" => Fold::UMin,
        "V_MAX_U32" => Fold::UMax,
        "V_MIN_I32" => Fold::IMin,
        "V_MAX_I32" => Fold::IMax,
        _ => return None,
    };
    let (a, b) = (field(d2, "SRC0")?, field(d2, "VSRC1").map(|v| v + 256).or_else(|| field(d2, "SRC1"))?);
    if !valu(d2) || field(d2, "VDST") != Some(x - 256) || (a, b) != (sa, x) && (a, b) != (x, sa) { return None; }
    ((sa == sb || alive[w[2]] >> sa & 1 == 0) && !has(&valive[w[2]], x - 256)).then_some(op)
}

/// The destination of a lane read whose value can wait for a later meet (lazy form).
fn lane_read(d: &Decoded) -> Option<u8> {
    if !matches!(d.inst.name, "V_READLANE_B32" | "V_READFIRSTLANE_B32") || d.variant != Variant::Plain { return None; }
    match rdna2::sgpr_uses(d).1[..] {
        [r] if r <= 105 => Some(r as u8),
        _ => None,
    }
}

/// Lazy form, what the halves hold apart at a point: the pairs with a stale word in a half
/// (on some path), and the lane reads that wait for a meet (on every path): destination
/// register -> (the read, its slot, with the half's EXEC word).
#[derive(Clone, Default, PartialEq)]
struct Apart {
    stale: u128,
    lane: BTreeMap<u8, (usize, u8, bool)>,
}

/// Lazy form, instruction `i` (`d`) from the state `h`: whether the halves must meet before
/// it, and what they give each other when they do (`meet`). `wait`: `d` is a lane read
/// that keeps its value.
#[allow(clippy::too_many_arguments)]
fn lazy_step(d: &Decoded, i: usize, u: Uses, touch: (u128, u128), after: u128, wait: bool, meet: bool, folds: &BTreeMap<usize, Fold>, h: &mut Apart) -> (bool, Vec<Item>) {
    // right in both halves before `d`: what it reads whole, and what its SCC is made of
    let mut need = u.read & !SCC;
    if after & u.if_live & SCC != 0 { need |= u.inputs; }
    let held = h.lane.keys().fold(0u128, |m, &r| m | 1 << r);
    let words: usize = h.lane.values().map(|&(.., exec)| 1 + exec as usize).sum();
    let must = need & h.stale != 0 || touch.0 & held != 0 || wait && words + 2 > LANE_WORDS;
    let mut items = Vec::new();
    if meet {
        // every stale pair that is read whole from here on comes along
        let pairs = h.stale & (need | u.before(after));
        items.extend((0..128u8).step_by(2).filter(|&r| pairs >> r & 3 != 0).map(Item::Pair));
        let mut lanes: Vec<_> = h.lane.iter().map(|(&dst, &(read, slot, exec))| (slot, dst, exec, read)).collect();
        lanes.sort();
        items.extend(lanes.into_iter().map(|(slot, dst, exec, read)| match folds.get(&read) {
            Some(&op) => Item::Reduce { slot, dst, op },
            None => Item::Lane { slot, dst, exec },
        }));
        for it in &items {
            if let Item::Pair(r) = *it { h.stale &= !(3 << r); }
        }
        h.lane.clear();
    }
    // the pairs `d` leaves with a stale word: a ballot's, and what is made of stale pairs
    if let Some(mask) = cmp_dst(d, u) {
        h.stale |= mask;
    } else if u.if_live | u.save != 0 {
        let (from, exec) = (h.stale & u.inputs != 0, h.stale & EXEC != 0);
        h.stale &= !u.written;
        if from { h.stale |= u.if_live & !SCC; }
        if exec { h.stale |= u.save; }
    } else {
        h.stale &= !u.written;
    }
    h.lane.retain(|&r, _| touch.1 >> r & 1 == 0);
    if let (true, Some(dst)) = (wait, lane_read(d)) {
        let slot = (0..).find(|s| h.lane.values().all(|e| e.1 != *s)).unwrap_or(0);
        let exec = d.inst.name == "V_READFIRSTLANE_B32" && h.stale & EXEC != 0;
        h.lane.insert(dst, (i, slot, exec));
    }
    (must, items)
}

type Meets = (BTreeMap<usize, Vec<Item>>, BTreeMap<usize, (u8, bool)>);

/// Lazy form: the instructions the halves meet before and what with, and the lane reads
/// that wait for a meet. `Err`: the lane reads that cannot wait (on some path their
/// value is still due where on another it is not: `eager` next time), or none when the
/// program is not for the lazy form. `folds`: the lane reads that keep a reduction's half.
#[allow(clippy::too_many_arguments)]
fn lazy_meets(cfg: &Cfg, info: &[Uses], touch: &[(u128, u128)], after: &[u128], live: &[u128], eager: &BTreeSet<usize>, folds: &BTreeMap<usize, Fold>) -> Result<Meets, Vec<usize>> {
    let waits = |i: usize| lane_read(&cfg.insts[i]).is_some() && !eager.contains(&i);
    let run = |b: usize, mut h: Apart, sites: &BTreeSet<usize>, see: &mut dyn FnMut(usize, bool, Vec<Item>, &Apart)| -> Apart {
        let term = if let Term::Cond(i, ..) = cfg.blocks[b].term { Some(i) } else { None };
        for &i in cfg.blocks[b].insts.iter().chain(&term) {
            let (must, items) = lazy_step(&cfg.insts[i], i, info[i], touch[i], after[i], waits(i), sites.contains(&i), folds, &mut h);
            see(i, must, items, &h);
        }
        h
    };
    let Some(&entry) = cfg.rpo.first() else { return Err(Vec::new()) };
    let mut sites = BTreeSet::new();
    // (one more meet a round, the earliest that is missing: a later one may not be needed then)
    for _ in 0..=cfg.insts.len() {
        let mut at: Vec<Option<Apart>> = vec![None; cfg.blocks.len()];
        let mut out = at.clone();
        let mut settled = false;
        for _ in 0..64 {
            let mut changed = false;
            for &b in &cfg.rpo {
                let mut h = (b == entry).then(Apart::default);
                for o in cfg.blocks[b].preds.iter().filter_map(|&p| out[p].as_ref()) {
                    h = Some(match h {
                        None => o.clone(),
                        Some(mut h) => {
                            h.stale |= o.stale;
                            h.lane.retain(|r, e| o.lane.get(r) == Some(e));
                            h
                        }
                    });
                }
                let Some(h) = h else { continue };
                changed |= at[b].as_ref() != Some(&h);
                at[b] = Some(h.clone());
                let o = run(b, h, &sites, &mut |_, _, _, _| {});
                changed |= out[b].as_ref() != Some(&o);
                out[b] = Some(o);
            }
            if !changed {
                settled = true;
                break;
            }
        }
        if !settled { return Err(Vec::new()); }
        let mut first = None;
        for &b in &cfg.rpo {
            let Some(h) = at[b].clone() else { continue };
            run(b, h, &sites, &mut |i, must, _, _| if must && !sites.contains(&i) && first.is_none() { first = Some(i) });
            if first.is_some() { break; }
        }
        if let Some(i) = first {
            sites.insert(i);
            continue;
        }
        // a value still due where paths join, on one of them only
        let mut odd = Vec::new();
        for &b in &cfg.rpo {
            let Some(h) = &at[b] else { continue };
            for o in cfg.blocks[b].preds.iter().filter_map(|&p| out[p].as_ref()) {
                odd.extend(o.lane.iter().filter(|&(r, e)| live[b] >> r & 1 != 0 && h.lane.get(r) != Some(e)).map(|(_, e)| e.0));
            }
        }
        if !odd.is_empty() { return Err(odd); }
        // (several copies of one guest block, in an irreducible CFG, must agree)
        let (mut meet, mut lane): Meets = Default::default();
        let mut same = true;
        for &b in &cfg.rpo {
            let Some(h) = at[b].clone() else { continue };
            run(b, h, &sites, &mut |i, _, items, h| {
                if !items.is_empty() { same &= meet.insert(i, items.clone()).map_or(true, |old| old == items); }
                if let (true, Some(dst)) = (waits(i), lane_read(&cfg.insts[i])) {
                    let e = h.lane.get(&dst).map_or((0, false), |e| (e.1, e.2));
                    same &= lane.insert(i, e).map_or(true, |old| old == e);
                }
            });
        }
        return if same { Ok((meet, lane)) } else { Err(Vec::new()) };
    }
    Err(Vec::new())
}

/// Lazy form: whether the hardware waves of the program need nothing of one another, so that
/// each can run as a console wave of its own with the lanes it has (`Plan::apart`). Nothing
/// meets (`meets`) or numbers the lanes, and a mask that is a wave's own (the launch EXEC, a
/// ballot, what is made of them word by word) is read by its lanes alone: never whole, but
/// by a branch that a half takes alone. The masks the lanes take their bits of are such
/// masks, or 0 or -1: of any other a lane's bit depends on where its wave has the lane.
fn apart(cfg: &Cfg, info: &[Uses], touch: &[(u128, u128)], how: &BTreeMap<usize, How>, meets: &[bool]) -> bool {
    // (own, plain) of `regs`
    fn set(s: &mut (u128, u128), regs: u128, own: bool, plain: bool) {
        s.0 = s.0 & !regs | if own { regs } else { 0 };
        s.1 = s.1 & !regs | if plain { regs } else { 0 };
    }
    let Some(&entry) = cfg.rpo.first() else { return false };
    // before each block, the registers that may hold a wave's own mask, and another value
    let mut at: Vec<Option<(u128, u128)>> = vec![None; cfg.blocks.len()];
    at[entry] = Some((EXEC, !EXEC));
    loop {
        let mut changed = false;
        for &b in &cfg.rpo {
            let Some(mut s) = at[b] else { continue };
            let term = if let Term::Cond(i, ..) = cfg.blocks[b].term { Some(i) } else { None };
            for &i in cfg.blocks[b].insts.iter().chain(&term) {
                let (d, u) = (&cfg.insts[i], info[i]);
                let field = |f| rdna2::field_value(d.enc, &d.words, f);
                if meets[i] || d.variant != Variant::Plain || d.inst.name.contains("MBCNT") || matches!(how.get(&i), Some(How::LaneBit(_) | How::Folded)) {
                    return false;
                }
                // the masks the lanes take their bits of
                let scalar = matches!(d.enc.name, "ENC_SOPP" | "ENC_SOP1" | "ENC_SOP2" | "ENC_SOPC" | "ENC_SOPK" | "ENC_SMEM");
                let mut lanes = if scalar { 0 } else { EXEC };
                if matches!(d.inst.name, "V_CNDMASK_B32" | "V_ADD_CO_CI_U32" | "V_SUB_CO_CI_U32" | "V_SUBREV_CO_CI_U32") {
                    for o in d.ienc.operands.iter().filter(|o| !o.output) {
                        match o.field.and_then(field) {
                            _ if o.ty == "OPR_VCC" => lanes |= VCC,
                            Some(r) if o.field == Some("SRC2") => {
                                if r > 126 || r % 2 != 0 { return false; }
                                lanes |= 3 << r;
                            }
                            _ => {}
                        }
                    }
                }
                if u.read & s.0 != 0 || lanes & s.1 != 0 { return false; }
                let wrote = touch[i].1;
                if let Some(mask) = mask_dst(d, u) {
                    set(&mut s, wrote, false, true);
                    set(&mut s, mask, true, false);
                } else if u.if_live != 0 {
                    // word by word: a wave's own with one source that is, 0 or -1 of those alone
                    let other = ["SSRC0", "SSRC1"].iter().filter_map(|&f| field(f)).any(|c| c > 128 && c != 193);
                    let (own, plain) = (s.0 & u.inputs != 0, s.1 & u.inputs != 0 || other);
                    let exec = (s.0 & EXEC != 0, s.1 & EXEC != 0);
                    set(&mut s, wrote, false, true);
                    set(&mut s, wrote & SCC, own, false);
                    if u.save != 0 {
                        set(&mut s, u.save, exec.0, exec.1);
                        set(&mut s, EXEC, own, plain);
                    } else {
                        set(&mut s, u.written & !SCC, own, plain);
                    }
                } else {
                    set(&mut s, wrote, false, true);
                }
            }
            let next = match cfg.blocks[b].term {
                Term::End => [None, None],
                Term::Jump(t) => [Some(t), None],
                Term::Cond(_, t, f) => [Some(t), Some(f)],
            };
            for t in next.into_iter().flatten() {
                let (own, plain) = at[t].unwrap_or_default();
                let to = Some((own | s.0, plain | s.1));
                changed |= at[t] != to;
                at[t] = to;
            }
        }
        if !changed { return true; }
    }
}

/// Whole demand at each block's entry and after each instruction.
pub(super) fn demand(cfg: &Cfg, info: &[Uses]) -> (Vec<u128>, Vec<u128>) {
    let mut entry = vec![0; cfg.blocks.len()];
    let mut after = vec![0; cfg.insts.len()];
    loop {
        let mut changed = false;
        for &b in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[b];
            let mut live = match block.term {
                Term::End => 0, // compute has no scalar-register return
                Term::Jump(t) => entry[t],
                Term::Cond(i, t, f) => info[i].before(entry[t] | entry[f]),
            };
            for &i in block.insts.iter().rev() {
                // Irreducible CFGs can contain several copies of one guest block.
                // The per-PC lowering must satisfy demand in every copy.
                after[i] |= live;
                live = info[i].before(live);
            }
            changed |= entry[b] != live;
            entry[b] = live;
        }
        if !changed { break; }
    }
    (entry, after)
}

/// Eager mask-exchange plan with `#3563` idioms (used by idiom tests).
#[cfg(test)]
pub(super) fn plan(cfg: &Cfg) -> Plan {
    plan_of(cfg, false, true, false, Tid::default())
}

/// `skip`: also find the EXEC branches the halves take each on their own (compute programs).
/// `batch`: exchange up to three compare ballots together (larger exchange slots).
/// `lazy`: the lazy form (compute programs), with neither demands nor batches.
#[cfg(test)]
pub(super) fn plan_of(cfg: &Cfg, skip: bool, batch: bool, lazy: bool, tid: Tid) -> Plan {
    plan_with_rfl(cfg, skip, batch, lazy, tid, &BTreeSet::new())
}

/// `plan_of` with the `v_readfirstlane`s of collapsed 1-dword bindless waterfalls
/// (`waterfall::Collapsed::rfl_per_lane`): per-lane copies, which read no EXEC. The lazy form
/// keeps none of them for a later meet: a plan that would falls back to the eager form.
pub(super) fn plan_with_rfl(cfg: &Cfg, skip: bool, batch: bool, lazy: bool, tid: Tid, rfl_per_lane: &BTreeSet<u64>) -> Plan {
    let idioms = super::idioms::enabled();
    let (skip, lazy) = (skip && idioms, lazy && idioms);
    let mut base: Vec<_> = cfg.insts.iter().map(|d| uses_rfl(d, rfl_per_lane)).collect();
    let uniform_reads = super::idioms::uniform_reads(cfg);
    if !skip && !lazy {
        let after = super::idioms::local_votes(cfg, &mut base);
        let mut p = Plan { uniform_reads, ..Default::default() };
        for &b in &cfg.rpo {
            let mut group = Vec::with_capacity(3);
            let (mut read, mut written) = (0, 0);
            let finish = |p: &mut Plan, group: &mut Vec<u64>| {
                if group.len() > 1 {
                    p.words = p.words.max(group.len() as u32);
                    let last = group.last();
                    for pc in group.iter() { p.batch_end.insert(*pc, Some(pc) == last); }
                }
                group.clear();
            };
            for &i in &cfg.blocks[b].insts {
                let d = &cfg.insts[i];
                let u = base[i];
                let dst = cmp_dst(d, u);
                if let Some(mask) = dst { p.demand.insert(d.pc, after[i] & mask); }
                let whole = dst.filter(|&mask| batch && mask != EXEC && after[i] & mask != 0);
                if whole.is_none() || group.len() == 3 || written & (u.read | u.written) != 0 || read & u.written != 0 {
                    finish(&mut p, &mut group);
                    (read, written) = (0, 0);
                }
                if let Some(mask) = whole {
                    group.push(d.pc);
                    read |= u.read;
                    written |= mask;
                }
            }
            finish(&mut p, &mut group);
        }
        return p;
    }
    for i in super::idioms::restore_joins(cfg, &base) {
        base[i].inputs &= !EXEC;
    }
    let touch: Vec<_> = cfg.insts.iter().zip(&base).map(|(d, &u)| touches(d, u)).collect();
    // every read: what a half that skipped code must not have missed a write of
    let mut live_in = vec![0u128; cfg.blocks.len()];
    let mut alive = vec![0u128; cfg.insts.len()];
    loop {
        let mut changed = false;
        for &b in cfg.rpo.iter().rev() {
            let block = &cfg.blocks[b];
            let mut live = match block.term {
                Term::End => 0,
                Term::Jump(t) => live_in[t],
                Term::Cond(i, t, f) => {
                    alive[i] |= live_in[t] | live_in[f];
                    touch[i].0 | live_in[t] | live_in[f]
                }
            };
            for &i in block.insts.iter().rev() {
                alive[i] |= live;
                live = touch[i].0 | (live & !base[i].written);
            }
            changed |= live_in[b] != live;
            live_in[b] = live;
        }
        if !changed { break; }
    }
    // lazy form: what a half lowers alone (a lane read that does neither waits nor meets)
    let mut how = BTreeMap::new();
    let mut eager = BTreeSet::new();
    let mut folds = BTreeMap::new();
    if lazy {
        let known = known(cfg, &base, &touch, tid);
        let alone: Vec<_> = cfg.insts.iter().enumerate().map(|(i, d)| alone(d, base[i], known[i].as_ref()?)).collect();
        for (i, a) in alone.into_iter().enumerate() {
            match a {
                Some((How::LaneBit(n), _)) => {
                    base[i] = Uses { inputs: EXEC, if_live: base[i].written, uniform: true, ..base[i] };
                    how.insert(i, How::LaneBit(n));
                }
                Some((How::OwnFirst, none)) if !none || only_lanes_depend(cfg, &base, &touch, &alive, i) => {
                    base[i].read &= !EXEC;
                    eager.insert(i);
                    how.insert(i, How::OwnFirst);
                }
                _ => {}
            }
        }
        // the reductions whose last step waits for a meet
        let valive = vgprs_alive(cfg, &known);
        for w in cfg.blocks.iter().flat_map(|b| b.insts.windows(3)) {
            let Some(op) = fold(cfg, w, &known, &alive, &valive) else { continue };
            how.extend([(w[0], How::Folded), (w[1], How::Folded)]);
            eager.insert(w[0]);
            folds.insert(w[2], op);
        }
    }
    // (block, its branch): an irreducible CFG can hold several copies of one branch
    let branches: Vec<_> = cfg.rpo.iter().filter_map(|&b| match cfg.blocks[b].term {
        Term::Cond(i, ..) if skip && cfg.insts[i].inst.name.starts_with("S_CBRANCH_EXEC") => Some((b, i)),
        _ => None,
    }).collect();
    let mut local: BTreeSet<usize> = branches.iter().map(|&(_, i)| i).collect();
    // (block, its branch, the loop's mask): the ends of loops a half may leave alone
    let ends: Vec<_> = cfg.rpo.iter().filter(|_| lazy).filter_map(|&b| loop_end(cfg, b).map(|(i, _, _, m)| (b, i, m as u8))).collect();
    let mut left: BTreeSet<usize> = ends.iter().map(|&(_, i, _)| i).collect();
    let mut info;
    let mut after;
    let mut meets: Vec<bool>;
    let mut held = Meets::default();
    loop {
        info = base.clone();
        for &i in &local { info[i].read &= !EXEC; }
        for &i in &left { info[i].read &= !SCC; }
        // (a lane read that waits has its half's EXEC word with it instead)
        for (i, d) in cfg.insts.iter().enumerate() {
            if lazy && lane_read(d).is_some() && !eager.contains(&i) { info[i].read &= !EXEC; }
        }
        let (entry, a) = demand(cfg, &info);
        after = a;
        if lazy {
            match lazy_meets(cfg, &info, &touch, &after, &live_in, &eager, &folds) {
                Ok(m) => held = m,
                Err(odd) => {
                    if odd.is_empty() { return plan_with_rfl(cfg, skip, batch, false, tid, rfl_per_lane); }
                    eager.extend(odd);
                    continue;
                }
            }
        }
        // a branch that turns out to need the whole EXEC adds exchanges: look again
        meets = cfg.insts.iter().enumerate().map(|(i, d)| {
            if lazy { held.0.contains_key(&i) || !matches!(how.get(&i), Some(How::OwnFirst | How::Folded)) && may_meet(d, info[i], 0) } else { may_meet(d, info[i], after[i]) }
        }).collect();
        let whole: Vec<_> = branches.iter().filter(|&&(b, i)| {
            local.contains(&i) && !skip_is_local(cfg, b, &info, &touch, &meets, &live_in, &entry)
        }).map(|&(_, i)| i).collect();
        // (by address: every copy of a loop's end is lowered the same)
        let stay: BTreeSet<u64> = ends.iter().filter(|&&(b, i, _)| {
            left.contains(&i) && !leave_is_local(cfg, b, &info, &touch, &meets, &live_in)
        }).map(|&(_, i, _)| cfg.insts[i].pc).collect();
        if whole.is_empty() && stay.is_empty() { break; }
        for i in whole { local.remove(&i); }
        left.retain(|&i| !stay.contains(&cfg.insts[i].pc));
    }
    let mut p = Plan { uniform_reads, ..Default::default() };
    p.local_branch = local.iter().map(|&i| cfg.insts[i].pc).collect();
    p.own_scc = ends.iter().filter(|e| left.contains(&e.1)).map(|&(_, i, m)| (cfg.insts[i].pc, m)).collect();
    if lazy {
        // by address: every copy of an instruction is lowered the same
        let mut same = true;
        let mut hows = BTreeMap::new();
        for &b in &cfg.rpo {
            let term = if let Term::Cond(i, ..) = cfg.blocks[b].term { Some(i) } else { None };
            for &i in cfg.blocks[b].insts.iter().chain(&term) {
                let d = &cfg.insts[i];
                if cmp_dst(d, info[i]).is_some() { p.demand.insert(d.pc, 0); }
                let items = held.0.get(&i).cloned().unwrap_or_default();
                let words = items.iter().map(|it| if let Item::Lane { exec: true, .. } = it { 2 } else { 1 }).sum::<u32>();
                p.words = p.words.max(words.min(MEET_WORDS));
                same &= p.meet.insert(d.pc, items.clone()).map_or(true, |old| old == items);
                if let Some(&e) = held.1.get(&i) { same &= p.lane.insert(d.pc, e).map_or(true, |old| old == e); }
                let h = how.get(&i).copied();
                same &= hows.insert(d.pc, h).map_or(true, |old| old == h);
                p.how.extend(h.map(|h| (d.pc, h)));
            }
        }
        if !same { return plan_with_rfl(cfg, skip, batch, false, tid, rfl_per_lane); }
        if rfl_per_lane.iter().any(|pc| p.lane.contains_key(pc) || p.how.contains_key(pc)) {
            return plan_with_rfl(cfg, skip, batch, false, tid, rfl_per_lane);
        }
        p.meet.retain(|_, items| !items.is_empty());
        p.apart = p.meet.is_empty() && apart(cfg, &info, &touch, &how, &meets);
        return p;
    }
    for &b in &cfg.rpo {
        let mut group = Vec::with_capacity(3);
        let (mut read, mut written) = (0, 0);
        let finish = |p: &mut Plan, group: &mut Vec<u64>| {
            if group.len() > 1 {
                p.words = p.words.max(group.len() as u32);
                let last = group.last();
                for pc in group.iter() { p.batch_end.insert(*pc, Some(pc) == last); }
            }
            group.clear();
        };
        for &i in &cfg.blocks[b].insts {
            let d = &cfg.insts[i];
            let u = info[i];
            let dst = cmp_dst(d, u);
            if let Some(mask) = dst { p.demand.insert(d.pc, after[i] & mask); }
            let whole = dst.filter(|&mask| batch && mask != EXEC && after[i] & mask != 0);
            if whole.is_none() || group.len() == 3 || written & (u.read | u.written) != 0 || read & u.written != 0 {
                finish(&mut p, &mut group);
                (read, written) = (0, 0);
            }
            if let Some(mask) = whole {
                group.push(d.pc);
                read |= u.read;
                written |= mask;
            }
        }
        finish(&mut p, &mut group);
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;
    fn plan(cfg: &Cfg, skip: bool, batch: bool, lazy: bool) -> Plan {
        plan_of(cfg, skip, batch, lazy, Tid::default())
    }
    fn ins(n: &str, enc: &str, operands: &[(&str, u64)]) -> Vec<u8> {
        rdna2::encode(n, enc, operands, None).unwrap()
    }
    fn cmp(dst: u64, src: u64) -> Vec<u8> {
        ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", dst), ("SRC0", src), ("SRC1", 256)])
    }
    fn mov64(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn saveexec(dst: u64, src: u64) -> Vec<u8> {
        ins("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }
    fn program(body: &[Vec<u8>]) -> Cfg {
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        Cfg::build(&code).unwrap()
    }
    fn scalar(dst: u64, src: u64) -> Vec<u8> {
        ins("S_MOV_B32", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }

    #[test]
    fn split_wave64_mask_demands_follow_saved_exec_and_scc() {
        // Save the exact old EXEC, use a local mask as EXEC and restore the saved pair.
        let masked = [cmp(2, 130), mov64(4, 2), saveexec(6, 4), mov64(126, 6)];
        assert!(plan(&program(&masked), true, true, false).demand[&0] == 0);
        let observed = |op| {
            let mut body = masked.to_vec();
            body.insert(3, op);
            plan(&program(&body), true, true, false).demand[&0] != 0
        };
        assert!(observed(scalar(8, 253))); // SCC from the new EXEC
        assert!(observed(scalar(8, 252))); // EXECZ before restoring the saved EXEC
        assert!(observed(ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 256)])));
        assert!(!observed(scalar(8, 6))); // the saved old EXEC is independent of the compare
        // one word of the pair overwritten: the other is still the compare's
        assert!(plan(&program(&[cmp(2, 130), scalar(2, 128), scalar(8, 3)]), true, true, false).demand[&0] != 0);
        assert!(plan(&program(&[cmp(2, 130), scalar(2, 128), scalar(3, 128)]), true, true, false).demand[&0] == 0);
        let across_null = [cmp(2, 130), saveexec(6, 2), mov64(124, 128), scalar(8, 253)];
        assert_ne!(plan(&program(&across_null), true, true, false).demand[&0], 0);
    }

    #[test]
    fn split_wave64_scalar_constant_compares_replace_scc() {
        for k in ["S_CMPK_EQ_I32", "S_ADDK_I32"] {
            let body = [
                cmp(106, 130), saveexec(4, 106),
                ins(k, "ENC_SOPK", &[("SDST", 8), ("SIMM16", 7)]),
                ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]),
                ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 170)]),
            ];
            assert_eq!(super::plan(&program(&body)).demand[&0], 0, "{k}");
        }
    }

    #[test]
    fn split_wave64_compare_batch_requires_independent_operands_and_one_block() {
        let mut body = vec![cmp(2, 128), cmp(4, 132), cmp(6, 160), scalar(10, 2), scalar(10, 4), scalar(10, 7)];
        let p = plan(&program(&body), true, true, false);
        assert_eq!(p.batch_end.values().copied().collect::<Vec<_>>(), [false, false, true]);
        body[0] = cmp(2, 4); // the second compare overwrites the first compare's source
        assert_eq!(plan(&program(&body), true, true, false).batch_end.len(), 2);
        body[0] = cmp(2, 128);
        body[1] = cmp(4, 2); // reads the first destination
        assert_eq!(plan(&program(&body), true, true, false).batch_end.len(), 2);
        body.insert(2, ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)]));
        assert!(plan(&program(&body), true, true, false).batch_end.is_empty());
    }

    fn execz(words: u64) -> Vec<u8> {
        ins("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", words)])
    }
    fn vmov(dst: u64, src: u64) -> Vec<u8> {
        ins("V_MOV_B32", "ENC_VOP1", &[("VDST", dst), ("SRC0", src)])
    }

    #[test]
    fn split_wave64_exec_skip_is_local_when_the_skipped_code_stays_in_its_half() {
        // if (lane == 2) { v4 = 42; s10 = 0 }: s10 is dead after it
        let skip = |inside: Vec<Vec<u8>>, after: Vec<Vec<u8>>| {
            let words = inside.iter().map(|i| i.len() as u64 / 4).sum();
            let mut body = vec![cmp(2, 130), saveexec(6, 2), execz(words)];
            body.extend(inside);
            body.push(mov64(126, 6));
            body.extend(after);
            let p = plan(&program(&body), true, true, false);
            (p.local_branch.contains(&12), p.demand[&0] != 0)
        };
        let then = || vec![vmov(4, 170), scalar(10, 128)];
        assert_eq!(skip(then(), vec![]), (true, false));
        // not for a mesh program (`local_branch` stays empty; #3563's local_votes handles forward votes)
        let body = [cmp(2, 130), saveexec(6, 2), execz(1), vmov(4, 170), mov64(126, 6)];
        let mesh = plan(&program(&body), false, true, false);
        assert!(mesh.local_branch.is_empty() && mesh.demand[&0] == 0);
        // a scalar the skipped code writes is read later: the half that skipped lacks it
        assert_eq!(skip(then(), vec![scalar(11, 10)]), (false, true));
        // the skipped code reads a lane whatever its EXEC bit, or meets the other half
        let first = ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 256)]);
        assert_eq!(skip(vec![vmov(4, 170), first], vec![]), (false, true));
        assert_eq!(skip(vec![ins("S_BARRIER", "ENC_SOPP", &[])], vec![]), (false, true));
        assert_eq!(skip(vec![cmp(8, 131), scalar(10, 8), scalar(10, 128)], vec![]), (false, true));
        // lanes of the half come back into EXEC before the end of the skipped code
        assert_eq!(skip(vec![mov64(126, 6), vmov(4, 170)], vec![]), (false, true));
        // the skipped code changes EXEC and its whole value is read after it
        let narrow = || vec![ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 126), ("SSRC1", 8)])];
        assert!(skip(narrow(), vec![]).0);
        let mut body = vec![cmp(2, 130), saveexec(6, 2), execz(1)];
        body.extend(narrow());
        body.push(scalar(10, 252)); // EXECZ of what the code left
        assert!(!plan(&program(&body), true, true, false).local_branch.contains(&12));
    }

    #[test]
    fn split_wave64_exec_skip_to_the_end_and_scalar_compares_need_no_ballot() {
        // if (lane == 2) { v4 = 42 } with nothing after it: the zero side is `s_endpgm`
        let mut code = [cmp(2, 130), saveexec(6, 2), execz(1), ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 1)])].concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        code.extend([vmov(4, 170), ins("S_ENDPGM", "ENC_SOPP", &[])].concat());
        let p = plan(&Cfg::build(&code).unwrap(), true, true, false);
        assert!(p.local_branch.contains(&12) && p.demand[&0] == 0);
        // s8 == 7 in every lane: EXEC or 0, whole when EXEC is
        let same = ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 8), ("SRC1", 135)]);
        assert!(uniform_compare(&program(&[same.clone()]).insts[0]) && !uniform_compare(&program(&[cmp(2, 130)]).insts[0]));
        let count = ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 2)]);
        let p = plan(&program(&[cmp(4, 130), mov64(126, 4), same.clone(), count.clone()]), true, true, false);
        assert!(p.demand[&0] != 0 && !p.demand.contains_key(&12));
        // its mask is not read whole: neither is the EXEC it is made of
        assert!(plan(&program(&[cmp(4, 130), mov64(126, 4), same]), true, true, false).demand[&0] == 0);
    }

    #[test]
    fn gpu_split_wave64_scalar_compare_and_half_written_pair() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = [
            scalar(8, 135),
            ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 8), ("SRC1", 135)]), // every lane
            ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 4)]),
            vmov(4, 10), // the number of lanes of the wave
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 148), ("SRC1", 256)]), // lanes 21..63
            scalar(2, 133), // lanes 0 and 2 instead of the low word
            ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 260), ("SRC1", 170), ("SRC2", 2)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        let p = plan(&Cfg::build(&code).unwrap(), true, true, false);
        assert!(!p.demand.contains_key(&4) && p.demand[&20] == 0);
        for threads in [32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                let expected = if lane == 0 || lane == 2 || lane >= 32 { 42 } else { threads };
                assert_eq!(v, expected, "lane {lane} of {threads}");
            }
        }
    }

    #[test]
    fn gpu_split_wave64_local_exec_skip_runs_in_one_half_and_meets_again() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let body = [
            vmov(4, 145), // 17
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 167), ("SRC1", 256)]), // lanes 40..63
            saveexec(6, 2), execz(2),
            vmov(4, 170), scalar(10, 133), // only the upper half runs this
            mov64(126, 6),
            cmp(8, 130), // lane 2's mask, which the upper half gets from the lower
            ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 4), ("SRC0", 8), ("VSRC1", 4)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ];
        let p = plan(&program(&body), true, true, false);
        assert!(p.local_branch.contains(&16) && p.demand[&4] == 0 && p.demand[&32] != 0);
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        for threads in [32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                assert_eq!(v, if lane >= 40 { 46 } else { 21 }, "lane {lane} of {threads}");
            }
        }
    }

    fn lane(dst: u64, src: u64, l: u64) -> Vec<u8> {
        ins("V_READLANE_B32", "ENC_VOP3", &[("VDST", dst), ("SRC0", 256 + src), ("SRC1", 128 + l)])
    }
    fn first(dst: u64, src: u64) -> Vec<u8> {
        ins("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", dst), ("SRC0", 256 + src)])
    }
    fn count(dst: u64, src: u64) -> Vec<u8> {
        ins("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", dst), ("SSRC0", src)])
    }

    #[test]
    fn split_wave64_lazy_meets_wait_for_the_first_whole_read() {
        let lazy = |body: &[Vec<u8>]| plan(&program(body), true, true, true);
        // two ballots and what is made of them: one meet, where the count reads it whole
        let or = ins("S_OR_B64", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 2), ("SSRC1", 4)]);
        let p = lazy(&[cmp(2, 130), cmp(4, 131), or.clone(), count(10, 6)]);
        assert!(p.demand.values().all(|&d| d == 0) && p.batch_end.is_empty());
        assert_eq!(p.meet, BTreeMap::from([(20, vec![Item::Pair(6)])]));
        assert_eq!(p.words, 1);
        // a pair that is read whole later comes along; one read lane by lane stays
        let p = lazy(&[cmp(2, 130), cmp(4, 131), or.clone(), count(10, 6), count(11, 2), vmov(4, 170)]);
        assert_eq!(p.meet, BTreeMap::from([(20, vec![Item::Pair(2), Item::Pair(6)])]));
        assert!(lazy(&[cmp(2, 130), saveexec(6, 2), vmov(4, 170), mov64(126, 6)]).meet.is_empty());
        // lane reads keep their values until one is read: all of them at that meet
        let p = lazy(&[lane(8, 0, 32), lane(9, 1, 0), scalar(10, 8), scalar(11, 9)]);
        assert_eq!(p.lane, BTreeMap::from([(0, (0, false)), (8, (1, false))]));
        let both = vec![Item::Lane { slot: 0, dst: 8, exec: false }, Item::Lane { slot: 1, dst: 9, exec: false }];
        assert_eq!(p.meet, BTreeMap::from([(16, both)]));
        // overwritten unread: nothing to give
        assert!(lazy(&[lane(8, 0, 32), scalar(8, 128), scalar(10, 8)]).meet.is_empty());
        // the first lane of a stale EXEC: each half's own, with whether it has one
        let p = lazy(&[cmp(4, 130), mov64(126, 4), first(8, 0), scalar(10, 8)]);
        assert_eq!((p.lane[&12], p.words), ((0, true), 2));
        assert_eq!(p.meet, BTreeMap::from([(16, vec![Item::Lane { slot: 0, dst: 8, exec: true }])]));
        assert_eq!(lazy(&[first(8, 0), scalar(10, 8)]).lane[&0], (0, false));
        // SCC of a stale pair: right before the instruction that makes it
        let and = ins("S_AND_B64", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 2), ("SSRC1", 4)]);
        let p = lazy(&[cmp(2, 130), cmp(4, 131), and.clone(), scalar(10, 253)]);
        assert_eq!(p.meet, BTreeMap::from([(16, vec![Item::Pair(2), Item::Pair(4)])]));
        assert!(lazy(&[cmp(2, 130), cmp(4, 131), and, vmov(4, 170)]).meet.is_empty());
        // a branch on the whole EXEC (the code it skips has a lane read): EXEC before it
        let p = lazy(&[cmp(2, 130), saveexec(6, 2), execz(2), first(12, 0), vmov(4, 12), mov64(126, 6)]);
        assert!(p.local_branch.is_empty());
        assert_eq!(p.meet, BTreeMap::from([(12, vec![Item::Pair(126)]), (20, vec![Item::Lane { slot: 0, dst: 12, exec: false }])]));
        // a value due on one path only does not wait
        let p = lazy(&[lane(8, 0, 32), cmp(2, 130), saveexec(6, 2), execz(1), scalar(8, 128), mov64(126, 6), scalar(10, 8)]);
        assert!(p.lane.is_empty() && !p.meet.values().flatten().any(|it| matches!(it, Item::Lane { .. })));
    }

    #[test]
    fn gpu_split_wave64_lazy_meets_carry_masks_and_lane_reads() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let add = |a: u64, b: u64| ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", a), ("SSRC1", b)]);
        let store = [
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ];
        // masks of lane 2 and of lanes 40..63, counted together; lanes 33 and 5 read; the
        // first lane of the second mask (stale in the lower half) read
        let mut sum = vec![
            cmp(2, 130),
            ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 4), ("SRC0", 167), ("SRC1", 256)]),
            ins("S_OR_B64", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 2), ("SSRC1", 4)]),
            count(10, 6),
            lane(11, 0, 33), lane(12, 0, 5),
            saveexec(8, 4), first(13, 0), mov64(126, 8),
            add(10, 11), add(10, 12), add(10, 13),
            vmov(4, 10),
        ];
        sum.extend(store.clone());
        let p = plan(&program(&sum), true, true, true);
        assert_eq!((p.meet.len(), p.lane.len(), p.words), (2, 3, 4), "{:?}", p.meet);
        // lane 2 alone runs code with a lane read in it: the whole EXEC at the branch
        let mut one = vec![vmov(4, 145), cmp(2, 130), saveexec(6, 2), execz(2), first(12, 0), vmov(4, 12), mov64(126, 6)];
        one.extend(store);
        let p = plan(&program(&one), true, true, true);
        assert!(p.local_branch.is_empty() && p.meet.len() == 2 && p.lane.len() == 1);
        let cases: [(_, [fn(usize) -> u32; 2]); 2] = [(sum, [|_| 6, |_| 103]), (one, [|l| if l == 2 { 2 } else { 17 }; 2])];
        for (body, expected) in cases {
            let mut code = body.concat();
            code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
            for (threads, expected) in [32, 64].into_iter().zip(expected) {
                let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
                let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
                let k = kernel::translate_compute(&code, o, &cs).unwrap();
                let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
                for (l, &v) in mem[..threads as usize].iter().enumerate() {
                    assert_eq!(v, expected(l), "lane {l} of {threads}");
                }
            }
        }
    }

    fn mbcnt(hi: bool, dst: u64, mask: u64, add: u64) -> Vec<u8> {
        ins(if hi { "V_MBCNT_HI_U32_B32" } else { "V_MBCNT_LO_U32_B32" }, "ENC_VOP3", &[("VDST", dst), ("SRC0", mask), ("SRC1", add)])
    }
    fn vadd(dst: u64, a: u64, b: u64) -> Vec<u8> {
        ins("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", dst), ("SRC0", a), ("VSRC1", b)])
    }

    #[test]
    fn split_wave64_halves_lower_alone_what_every_lane_has() {
        let lazy = |body: &[Vec<u8>]| plan(&program(body), true, true, true);
        let own = |p: &Plan, pc: u64| p.how.get(&pc) == Some(&How::OwnFirst);
        // one value in every lane (a scalar's, under the launch EXEC): any lane's is the first's
        let p = lazy(&[vmov(4, 3), vadd(5, 129, 4), first(8, 5), scalar(10, 8)]);
        assert!(own(&p, 8) && p.meet.is_empty() && p.lane.is_empty());
        // a lane's own value is not
        let p = lazy(&[first(8, 0), scalar(10, 8)]);
        assert!(p.how.is_empty() && !p.meet.is_empty());
        // written in a part of EXEC: no longer one value in every lane
        let p = lazy(&[vmov(4, 3), cmp(2, 130), saveexec(6, 2), vmov(4, 256), mov64(126, 6), first(8, 4), scalar(10, 8)]);
        assert!(p.how.is_empty() && !p.meet.is_empty());
        // one value in the lanes of EXEC, which a half may have none of: as good while only
        // lanes of that EXEC come to depend on it
        let part = |rest: &[Vec<u8>]| {
            let mut body = vec![cmp(2, 130), saveexec(6, 2), vmov(4, 1), first(8, 4)];
            body.extend(rest.iter().cloned());
            lazy(&body)
        };
        let add = ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 9), ("SSRC0", 8), ("SSRC1", 8)]);
        let p = part(&[add.clone(), vmov(5, 9), mov64(126, 6)]);
        assert!(own(&p, 16) && p.meet.is_empty(), "{:?}", p.meet);
        // read where EXEC has grown again, a scalar load's address, a branch: the wave's first lane
        let load = ins("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 12), ("SBASE", 2), ("OFFSET", 0), ("SOFFSET", 8)]);
        let br = ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]);
        for rest in [vec![mov64(126, 6), vmov(5, 8)], vec![load], vec![add, br, vmov(5, 130), mov64(126, 6)]] {
            let p = part(&rest);
            assert!(p.how.is_empty() && !p.meet.is_empty(), "{:?}", p.meet);
        }
        // the lane's number compared with a scalar: that lane's bit of EXEC, no ballot
        let number = [mbcnt(false, 4, 193, 128), mbcnt(true, 5, 193, 256 + 4), scalar(10, 130)];
        let eq = ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 10), ("SRC1", 256 + 5)]);
        let mut body = number.to_vec();
        body.extend([eq.clone(), count(11, 2)]);
        let p = lazy(&body);
        assert!(p.how == BTreeMap::from([(20, How::LaneBit(0))]) && p.meet.is_empty() && p.demand.is_empty());
        // (as stale as EXEC is)
        let mut body = number.to_vec();
        body.extend([cmp(6, 130), saveexec(8, 6), eq.clone(), count(11, 2)]);
        let p = lazy(&body);
        assert!(p.how.contains_key(&32) && p.meet == BTreeMap::from([(40, vec![Item::Pair(2)])]), "{:?}", p.meet);
        // lanes that came into EXEC since have no number there
        let mut body = number.to_vec();
        body.extend([cmp(6, 130), saveexec(8, 6), mbcnt(true, 5, 193, 256 + 4), mov64(126, 8), eq, count(11, 2)]);
        let p = lazy(&body);
        assert!(p.how.is_empty() && !p.meet.is_empty());
    }

    /// Reductions over the wave of 37 + x (or, and, xor, add) and 3 - (x >> 3) (minima and
    /// maxima), their last steps: s20..s27.
    fn reductions() -> Vec<Vec<u8>> {
        let mut body = vec![
            vadd(20, 165, 0),
            ins("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 22), ("SRC0", 131), ("VSRC1", 0)]),
            ins("V_SUB_NC_U32", "ENC_VOP2", &[("VDST", 22), ("SRC0", 131), ("VSRC1", 22)]),
            ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)]),
        ];
        let ops = ["V_OR_B32", "V_AND_B32", "V_XOR_B32", "V_ADD_NC_U32", "V_MIN_U32", "V_MAX_U32", "V_MIN_I32", "V_MAX_I32"];
        for (k, op) in ops.into_iter().enumerate() {
            let src = if k < 4 { 20 } else { 22 };
            body.extend([vmov(21, 256 + src), lane(16, 21, 32), ins(op, "ENC_VOP2", &[("VDST", 21), ("SRC0", 16), ("VSRC1", 21)]), lane(20 + k as u64, 21, 0)]);
        }
        body.push(mov64(126, 14));
        body
    }

    #[test]
    fn split_wave64_reduction_folds_the_halves_when_they_meet() {
        let lazy = |body: &[Vec<u8>]| plan(&program(body), true, true, true);
        let folded = |p: &Plan| p.how.values().filter(|&&h| h == How::Folded).count();
        // eight reductions, read after: one meet with the eight
        let mut body = reductions();
        body.extend((0..8).map(|k| vmov(4, 20 + k)));
        let p = lazy(&body);
        let items: Vec<_> = p.meet.values().flatten().collect();
        assert!(p.meet.len() == 1 && items.len() == 8 && folded(&p) == 16, "{:?}", p.meet);
        assert!(matches!(items[4], Item::Reduce { dst: 24, op: Fold::UMin, .. }), "{:?}", items);
        // the VGPR or the upper half's scalar read after, lanes left out, another operation
        let step = |op: &str| [vmov(21, 256 + 20), lane(16, 21, 32), ins(op, "ENC_VOP2", &[("VDST", 21), ("SRC0", 16), ("VSRC1", 21)]), lane(24, 21, 0)];
        let all = ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)]);
        let with = |before: &[Vec<u8>], op: &str, after: &[Vec<u8>]| {
            let mut body = before.to_vec();
            body.extend(step(op));
            body.extend(after.iter().cloned());
            body.push(vmov(4, 24));
            lazy(&body)
        };
        assert_eq!(folded(&with(&[all.clone()], "V_OR_B32", &[])), 2);
        assert_eq!(folded(&with(&[all.clone()], "V_OR_B32", &[vmov(5, 256 + 21)])), 0);
        assert_eq!(folded(&with(&[all.clone()], "V_OR_B32", &[vmov(5, 16)])), 0);
        assert_eq!(folded(&with(&[], "V_OR_B32", &[])), 0);
        assert_eq!(folded(&with(&[all], "V_SUB_NC_U32", &[])), 0);
    }

    #[test]
    fn gpu_split_wave64_reductions_fold_when_the_halves_meet() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // tests the analysis, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        // lane k has reduction k
        let mut body = vec![vmov(4, 128)];
        body.extend(reductions());
        for k in 0..8 {
            body.extend([cmp(2, 128 + k), saveexec(6, 2), vmov(4, 20 + k), mov64(126, 6)]);
        }
        body.extend([
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ]);
        let p = plan(&program(&body), true, true, true);
        assert!(p.meet.len() == 1 && p.how.len() == 16, "{:?} {:?}", p.meet, p.how);
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        // lanes 0 and 32: 37 and 69, 3 and -1; a group without the upper half: lane 0's
        let both = [37 | 69, 37 & 69, 37 ^ 69, 37 + 69, 3, u32::MAX, u32::MAX, 3];
        let lower = [37, 37, 37, 37, 3, 3, 3, 3];
        for (threads, expected) in [(64u32, both), (32, lower)] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (l, &v) in mem[..threads as usize].iter().enumerate() {
                assert_eq!(v, expected.get(l).copied().unwrap_or(0), "lane {l} of {threads}");
            }
        }
    }

    /// The default form (every exchange kept), a reduction as the console's compiler writes it:
    /// the identity into the lanes outside the saved EXEC, then the last steps. A console wave
    /// without threads in its upper half still has lanes 32..63, and they hold the identity:
    /// lane 32 of the exchange is that, not the 0 a missing half gives (`Lw::upper_consts`).
    #[test]
    fn gpu_split_wave64_reduction_reads_the_identity_of_a_missing_upper_half() {
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        // 37 + x and 3 - (x >> 3); v1: the lane in its console wave
        let mut body = vec![
            vmov(4, 128),
            vadd(20, 165, 0),
            ins("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 22), ("SRC0", 131), ("VSRC1", 0)]),
            ins("V_SUB_NC_U32", "ENC_VOP2", &[("VDST", 22), ("SRC0", 131), ("VSRC1", 22)]),
            ins("V_AND_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 191), ("VSRC1", 0)]),
            ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)]),
        ];
        // (operation, source, identity: 0 or -1)
        let ops = [("V_OR_B32", 20, 128), ("V_AND_B32", 20, 193), ("V_XOR_B32", 20, 128), ("V_ADD_NC_U32", 20, 128), ("V_MIN_U32", 22, 193), ("V_MAX_U32", 22, 128)];
        for (k, &(op, src, identity)) in ops.iter().enumerate() {
            body.extend([
                ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 21), ("SRC0", identity), ("SRC1", 256 + src), ("SRC2", 14)]),
                lane(16, 21, 32),
                ins(op, "ENC_VOP2", &[("VDST", 21), ("SRC0", 16), ("VSRC1", 21)]),
                lane(20 + k as u64, 21, 0),
            ]);
        }
        body.push(mov64(126, 14));
        // lane k of each console wave has reduction k
        for k in 0..ops.len() as u64 {
            body.extend([
                ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 128 + k), ("SRC1", 257)]),
                saveexec(6, 2),
                vmov(4, 20 + k),
                mov64(126, 6),
            ]);
        }
        body.extend([
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ]);
        let code = body.concat();
        // lanes 0 and 32: 37 and 69, 3 and -1; lane 64 alone: 101, -5
        let both = [37 | 69, 37 & 69, 37 ^ 69, 37 + 69, 3, u32::MAX];
        let lower = [37, 37, 37, 37, 3, 3];
        let alone = [101, 101, 101, 101, -5i32 as u32, -5i32 as u32];
        for (threads, waves) in [(32u32, vec![lower]), (64, vec![both]), (96, vec![both, alone])] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (l, &v) in mem[..threads as usize].iter().enumerate() {
                assert_eq!(v, waves[l / 64].get(l % 64).copied().unwrap_or(0), "lane {l} of {threads}");
            }
        }
    }

    #[test]
    fn split_wave64_waves_that_need_nothing_of_one_another_run_apart() {
        let lazy = |body: &[Vec<u8>]| plan(&program(body), true, true, true);
        let apart = |body: &[Vec<u8>]| lazy(body).apart;
        let select = ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 128), ("SRC1", 132), ("SRC2", 8)]);
        let all = ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)]);
        let others = ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 6), ("SSRC1", 2)]);
        // if (lane == 2) { v4 = 42 } else { v4 = 1 }, a select by another compare, every lane
        let then = [cmp(2, 130), saveexec(6, 2), execz(1), vmov(4, 170)];
        let mut body = then.to_vec();
        body.extend([others, vmov(4, 129), mov64(126, 6), cmp(8, 131), select.clone(), all, vmov(4, 128), mov64(126, 14)]);
        assert!(apart(&body));
        // the group's thread 0 and its own first lane
        let [body, _] = thread_0(&[first(8, 5), vmov(4, 8), mov64(126, 6)]);
        assert!(plan_of(&program(&body), true, true, true, Tid { held: 3, wide: 3 }).apart);
        // the launch EXEC read whole (both halves have it: no meet), as a value, in SCC
        let p = lazy(&[count(10, 126)]);
        assert!(p.meet.is_empty() && !p.apart);
        assert!(!apart(&[vmov(4, 126)]));
        let both = ins("S_AND_B64", "ENC_SOP2", &[("SDST", 2), ("SSRC0", 126), ("SSRC1", 126)]);
        let p = lazy(&[both, ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)]), vmov(4, 128)]);
        assert!(p.meet.is_empty() && !p.apart);
        // a ballot read whole, a skip that is not the half's own, the lanes' numbers
        assert!(!apart(&[cmp(2, 130), count(10, 2)]));
        let mut body = then.to_vec();
        body.splice(2.., [execz(2), vmov(4, 170), scalar(10, 133), mov64(126, 6), scalar(11, 10)]);
        assert!(!apart(&body));
        assert!(!apart(&[mbcnt(false, 4, 193, 128)]));
        // a mask that is no wave's own: a lane's bit of it is by the lane's number (but of 0 and -1)
        assert!(!apart(&[select]));
        assert!(!apart(&[mov64(126, 4), vmov(4, 128)]));
        assert!(!apart(&[mov64(126, 129), vmov(4, 128)]));
        assert!(apart(&[mov64(126, 193), vmov(4, 128)]));
    }

    #[test]
    fn gpu_split_wave64_waves_apart_run_without_meeting_at_the_start() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // tests the analysis, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        // groups of two halves, of rows, of three hardware waves, with a part of one
        for (threads, shift) in [([64u32, 1, 1], 6u64), ([8, 8, 1], 3), ([32, 3, 1], 5), ([40, 1, 1], 6)] {
            let body = vec![
                // v8: the thread's number in the group
                ins("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 256 + 1), ("SRC1", 128 + shift), ("SRC2", 256)]),
                vmov(4, 145),
                // threads 36..: 42; the others: 17 + 1
                ins("V_CMP_LT_U32", "ENC_VOP3", &[("VDST", 2), ("SRC0", 163), ("SRC1", 256 + 8)]),
                saveexec(6, 2), execz(1), vmov(4, 170),
                ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 126), ("SSRC0", 6), ("SSRC1", 2)]),
                vadd(4, 129, 4),
                mov64(126, 6),
                // thread 2: 4 more, selected by its mask; every lane: 1 more
                ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 10), ("SRC0", 130), ("SRC1", 256 + 8)]),
                ins("V_CNDMASK_B32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 128), ("SRC1", 132), ("SRC2", 10)]),
                vadd(4, 256 + 5, 4),
                ins("S_OR_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 14), ("SSRC0", 193)]),
                vadd(4, 129, 4),
                mov64(126, 14),
                ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 8)]),
                vmov(7, 128),
                ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ];
            let p = plan(&program(&body), true, true, true);
            assert!(p.apart && p.local_branch.len() == 1, "{:?}", p.meet);
            let mut code = body.concat();
            code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
            let cs = CsInterface { threads, tid_components: 2, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let dis = super::super::validate::disassemble(&k.dxil).unwrap();
            assert!(!dis.contains("dx.op.barrier") && !dis.contains("atomicrmw"), "{threads:?}: the waves meet:\n{dis}");
            let n = threads.iter().product::<u32>() as usize;
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; n]).unwrap();
            for (t, &v) in mem[..n].iter().enumerate() {
                let expected = if t >= 36 { 43 } else if t == 2 { 23 } else { 19 };
                assert_eq!(v, expected, "thread {t} of {threads:?}");
            }
        }
    }

    /// A loop that lane l goes round `v5` times (once at least), counted in v4; s20 counts
    /// the rounds. `more`: at the loop's start; `after`: after the loop.
    fn rounds(more: &[Vec<u8>], after: &[Vec<u8>]) -> Vec<Vec<u8>> {
        let mut body = vec![vmov(4, 128), scalar(20, 128), mov64(16, 126), mov64(18, 126), mov64(126, 18)];
        body.extend(more.iter().cloned());
        body.extend([
            vadd(4, 129, 4),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 20), ("SSRC0", 20), ("SSRC1", 129)]),
            ins("V_CMP_GE_U32", "ENC_VOP3", &[("VDST", 0), ("SRC0", 20), ("SRC1", 256 + 5)]),
            saveexec(2, 0),
            ins("S_ANDN2_B64", "ENC_SOP2", &[("SDST", 18), ("SSRC0", 18), ("SSRC1", 126)]),
        ]);
        let words: u64 = body[4..].iter().map(|i| i.len() as u64 / 4).sum();
        body.push(ins("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 0x1_0000 - (words + 1))]));
        body.extend(after.iter().cloned());
        body
    }

    #[test]
    fn split_wave64_half_with_no_lane_left_leaves_a_loop_alone() {
        let lazy = |body: &[Vec<u8>]| plan(&program(body), true, true, true);
        let restore = mov64(126, 16);
        // the lanes that are done leave the loop: a half with none left does not wait
        let p = lazy(&rounds(&[], &[restore.clone(), vmov(6, 256 + 4)]));
        assert!(p.own_scc.values().eq([&18]) && p.meet.is_empty(), "{:?} {:?}", p.own_scc, p.meet);
        // the rounds are read after the loop: the half that left has not counted them all
        let p = lazy(&rounds(&[], &[restore.clone(), vmov(6, 20)]));
        assert!(p.own_scc.is_empty() && !p.meet.is_empty());
        // EXEC is not written after the loop: the lanes that left last are still in it
        let p = lazy(&rounds(&[], &[vmov(6, 256 + 4), restore.clone()]));
        assert!(p.own_scc.is_empty() && !p.meet.is_empty());
        // the loop meets, or runs lanes that have left
        let p = lazy(&rounds(&[cmp(8, 130), count(10, 8)], &[restore.clone()]));
        assert!(p.own_scc.is_empty());
        let p = lazy(&rounds(&[mov64(126, 16), vmov(7, 129), mov64(126, 18)], &[restore.clone()]));
        assert!(p.own_scc.is_empty() && !p.meet.is_empty());
        // not for a mesh program, whose plan is as before
        let p = plan(&program(&rounds(&[], &[restore])), false, true, false);
        assert!(p.own_scc.is_empty());
    }

    #[test]
    fn gpu_split_wave64_half_leaves_a_loop_alone_and_meets_the_other_after_it() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        // lane l: l & 7 rounds, and 8 more in the upper half, which goes round alone then
        let mut body = vec![
            ins("V_AND_B32", "ENC_VOP2", &[("VDST", 5), ("SRC0", 135), ("VSRC1", 0)]),
            ins("V_LSHRREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 133), ("VSRC1", 0)]),
            ins("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 5), ("SRC0", 256 + 6), ("SRC1", 131), ("SRC2", 256 + 5)]),
        ];
        // after the loop the halves meet: the lanes whose count is 3, counted
        body.extend(rounds(&[], &[
            mov64(126, 16),
            ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 8), ("SRC0", 131), ("SRC1", 256 + 5)]),
            count(10, 8),
            vadd(4, 10, 4),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ]));
        let p = plan(&program(&body), true, true, true);
        assert!(p.own_scc.len() == 1 && p.meet.len() == 1, "{:?} {:?}", p.own_scc, p.meet);
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        for threads in [32u32, 64, 128] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (l, &v) in mem[..threads as usize].iter().enumerate() {
                // (the count is 3 in lanes 3, 11, 19 and 27: four of the first console wave)
                let rounds = ((l as u32 & 7) + (l as u32 >> 5) * 8).max(1);
                assert_eq!(v, rounds + if l < 64 { 4 } else { 0 }, "thread {l} of {threads}");
            }
        }
    }

    /// `0 == x | y` and `y << 3 == 0 - x` of the thread's id, and a program after them.
    fn thread_0(then: &[Vec<u8>]) -> [Vec<Vec<u8>>; 2] {
        let or = ins("V_OR_B32", "ENC_VOP2", &[("VDST", 20), ("SRC0", 256 + 1), ("VSRC1", 0)]);
        let zero = ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 20)]);
        let shl = ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 23), ("SRC0", 131), ("VSRC1", 1)]);
        let neg = ins("V_SUB_NC_U32", "ENC_VOP2", &[("VDST", 24), ("SRC0", 128), ("VSRC1", 0)]);
        let eq = ins("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 256 + 23), ("VSRC1", 24)]);
        [vec![or, zero, saveexec(6, 106)], vec![shl, neg, mov64(6, 126), eq]].map(|mut body| {
            body.extend(then.iter().cloned());
            body
        })
    }

    #[test]
    fn split_wave64_first_lane_under_the_groups_thread_0_is_its_own() {
        let of = |body: &[Vec<u8>], tid: Tid| plan_of(&program(body), true, true, true, tid);
        let xy = Tid { held: 3, wide: 3 };
        // EXEC has one lane at most, thread 0's: what it has is the first lane's
        let then = [first(8, 5), vmov(4, 8), mov64(126, 6)];
        for body in thread_0(&then) {
            let p = of(&body, xy);
            assert!(p.how.values().eq([&How::OwnFirst]) && p.meet.is_empty() && p.lane.is_empty(), "{:?} {:?}", p.how, p.meet);
            // a group with threads in z too, a program without the ids: a lane of each
            for tid in [Tid { held: 3, wide: 7 }, Tid::default()] {
                let p = of(&body, tid);
                assert!(p.how.is_empty() && !p.meet.is_empty());
            }
        }
        // x alone is 0 in a column of threads
        let x = ins("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 0)]);
        let mut body = vec![x, saveexec(6, 106)];
        body.extend(then.iter().cloned());
        let p = of(&body, xy);
        assert!(p.how.is_empty() && !p.meet.is_empty());
        // the ids combined in a part of the lanes: the others keep what they had
        let [mut body, _] = thread_0(&then);
        body.splice(0..1, [cmp(10, 130), saveexec(12, 10), body[0].clone(), mov64(126, 12)]);
        let p = of(&body, xy);
        assert!(p.how.is_empty() && !p.meet.is_empty());
        // read where EXEC has its lanes again: the wave's first lane
        let [body, _] = thread_0(&[first(8, 5), mov64(126, 6), vmov(4, 8)]);
        let p = of(&body, xy);
        assert!(p.how.is_empty() && !p.meet.is_empty());
    }

    #[test]
    fn gpu_split_wave64_first_lane_under_the_groups_thread_0() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        // 7 + y: 7 in thread 0 (lane 0), 11 in lane 32
        let [a, b] = thread_0(&[first(9, 21), vadd(22, 9, 22), mov64(126, 6)]);
        let mut body = vec![vmov(22, 128), vadd(21, 135, 1)];
        body.extend(a.into_iter().chain(b));
        body.extend([
            ins("V_LSHL_ADD_U32", "ENC_VOP3", &[("VDST", 6), ("SRC0", 256 + 1), ("SRC1", 131), ("SRC2", 256)]),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 6)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 22), ("SADDR", 125)]),
        ]);
        let p = plan_of(&program(&body), true, true, true, Tid { held: 3, wide: 3 });
        assert!(p.meet.is_empty() && p.lane.is_empty() && p.how.len() == 2, "{:?} {:?}", p.meet, p.how);
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        let cs = CsInterface { threads: [8, 8, 1], tid_components: 2, ..Default::default() };
        let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let k = kernel::translate_compute(&code, o, &cs).unwrap();
        let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; 64]).unwrap();
        for (l, &v) in mem[..64].iter().enumerate() {
            assert_eq!(v, if l == 0 { 14 } else { 0 }, "thread {l}");
        }
    }

    #[test]
    fn gpu_split_wave64_own_first_lane_and_lane_number_compare() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let body = vec![
            vmov(22, 128), vmov(23, 128),
            // 17 in every lane; 22 in lane 2, whose half alone has it
            vmov(20, 145), first(8, 20),
            cmp(2, 130), saveexec(6, 2), vmov(21, 150), first(9, 21), vmov(22, 9), mov64(126, 6),
            // lane 35 by its number: counted, and alone in EXEC
            mbcnt(false, 24, 193, 128), mbcnt(true, 25, 193, 256 + 24), scalar(12, 163),
            ins("V_CMP_EQ_U32", "ENC_VOP3", &[("VDST", 14), ("SRC0", 12), ("SRC1", 256 + 25)]),
            count(13, 14),
            mov64(16, 126), ins("V_CMPX_EQ_U32", "ENC_VOPC", &[("SRC0", 12), ("VSRC1", 25)]), vmov(23, 131), mov64(126, 16),
            vmov(4, 8), vadd(4, 256 + 22, 4), vadd(4, 256 + 23, 4), vadd(4, 13, 4),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            vmov(7, 128),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
        ];
        let p = plan(&program(&body), true, true, true);
        assert!(p.meet.is_empty() && p.lane.is_empty() && p.how.len() == 4, "{:?} {:?}", p.meet, p.how);
        let mut code = body.concat();
        code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
        for threads in [32u32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (l, &v) in mem[..threads as usize].iter().enumerate() {
                let expected = 17 + (threads == 64) as u32 + if l == 2 { 22 } else { 0 } + if l == 35 { 3 } else { 0 };
                assert_eq!(v, expected, "lane {l} of {threads}");
            }
        }
    }

    #[test]
    fn gpu_split_wave64_compare_batch_preserves_both_words() {
        let _precise = crate::gpu::recomp::x64_masks::PreciseForTest::on(); // runs the planned lowerings, off by default (#505)
        use super::super::kernel::{self, KernelOptions};
        use crate::gpu::recomp::{runner, CsInterface, KERNEL_SGPRS};
        match runner::wave32_supported() {
            Ok(true) => {}
            Ok(false) => return runner::skip_test("no wave32"),
            Err(e) => return runner::skip_test(&e),
        }
        let code = [
            cmp(2, 128), cmp(4, 132), cmp(6, 160), // masks of lanes 0, 4, 32
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 2), ("SSRC1", 4)]),
            ins("S_ADD_U32", "ENC_SOP2", &[("SDST", 10), ("SSRC0", 10), ("SSRC1", 7)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 10)]),
            cmp(2, 130), // lane 2 alone takes the following vector write
            mov64(4, 2), saveexec(6, 4),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 170)]),
            mov64(126, 6),
            ins("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)]),
            ins("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)]),
            ins("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 4), ("SADDR", 125)]),
            ins("S_ENDPGM", "ENC_SOPP", &[]),
        ].concat();
        for threads in [32, 64] {
            let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
            let o = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
            let k = kernel::translate_compute(&code, o, &cs).unwrap();
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            for (lane, &v) in mem[..threads as usize].iter().enumerate() {
                let expected = if lane == 2 { 42 } else { 17 + u32::from(threads == 64) };
                assert_eq!(v, expected, "lane {lane} of {threads}");
            }
        }
    }

    #[test]
    fn split_wave64_exec_skip_and_uniform_load_guards_prevent_barrier_and_sendmsg_desync() {
        // Zero-side tail containing S_BARRIER or S_SENDMSG must never be treated as a local skip.
        for tail_op in [ins("S_BARRIER", "ENC_SOPP", &[]), ins("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)])] {
            let mut code = [cmp(2, 130), saveexec(6, 2), execz(1), ins("S_BRANCH", "ENC_SOPP", &[("SIMM16", 2)])].concat();
            code.extend(tail_op);
            code.extend(ins("S_ENDPGM", "ENC_SOPP", &[]));
            code.extend([vmov(4, 170), ins("S_ENDPGM", "ENC_SOPP", &[])].concat());
            let p = plan(&Cfg::build(&code).unwrap(), true, true, true);
            assert!(!p.local_branch.contains(&12), "zero-side barrier/sendmsg tail must not be local");
        }
        // Skipped body containing S_SENDMSG, or writing m0 read by a later S_SENDMSG, is not local.
        let sendmsg = ins("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)]);
        let body_send = [cmp(2, 130), saveexec(6, 2), execz(1), sendmsg.clone(), mov64(126, 6)];
        assert!(!plan(&program(&body_send), true, true, true).local_branch.contains(&12));
        let body_m0 = [cmp(2, 130), saveexec(6, 2), execz(1), scalar(124, 129), mov64(126, 6), sendmsg];
        assert!(!plan(&program(&body_m0), true, true, true).local_branch.contains(&12));
        // Flagged MUBUF loads must not be treated as wave-uniform OwnFirst.
        let mubuf = |extra: &[(&str, u64)]| {
            let mut fields = vec![("VDATA", 5), ("VADDR", 4), ("SRSRC", 1), ("SOFFSET", 128), ("OFFEN", 1)];
            fields.extend_from_slice(extra);
            ins("BUFFER_LOAD_DWORD", "ENC_MUBUF", &fields)
        };
        let plain_load = [vmov(4, 128), mubuf(&[]), first(8, 5), scalar(10, 8)];
        assert_eq!(plan(&program(&plain_load), true, true, true).how.get(&12), Some(&How::OwnFirst));
        for flag in ["GLC", "DLC", "SLC", "LDS", "TFE"] {
            let coh = [vmov(4, 128), mubuf(&[(flag, 1)]), first(8, 5), scalar(10, 8)];
            let p = plan(&program(&coh), true, true, true);
            assert!(p.how.is_empty() && !p.meet.is_empty(), "{flag}=1 must not lower via OwnFirst");
        }
    }
}

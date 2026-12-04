//! Direct RDNA2 -> DXIL 1-pass native `ms_6_6` mesh shader translator (zero HLSL, zero DXC).
//!
//! Runs the 64-lane console waves sequentially in a 64-thread (`2 x wave32`) mesh group so
//! cross-half exchanges and `s_barrier` use double-buffered `GroupMemoryBarrierWithGroupSync()`
//! (`Partner::Barrier`, 1 barrier per exchange, zero spin loops, zero `cmpxchg`).
//!
//! Control-flow safety: a post-dominator least-fixed-point pass (`barrier_agreement`) finds the
//! minimal set of conditional branches and loop caps whose divergence could cause the two
//! time-sliced hardware wave32 halves to execute different barrier counts, and synchronizes
//! ONLY those conditions via `Lw::agree_cond`. Barrier-free branches, barrier-free loops, and
//! barrier-free shaders emit zero `agree_cond` barriers.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use super::cfg::{Cfg, Term};
use super::container::Stage;
use super::graphics::{CompType as GCt, GraphicsIo, SemKind, Sig, SigElement as GSig, StageInfo, Topology};
use super::kernel::{real_lds_access, Kernel, KernelOptions};
use super::lower::{ComputeInit, Lw, MeshCtx, MeshTarget, Partner, VAR_FP16_RM, VAR_LOOP_PASSES, VAR_SCC, VAR_WIN, VAR_XDEAD, VAR_XK};
use super::module::{Block, Pred, RmwOp, Value};
use super::ops::barrier;
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded};
use crate::gpu::recomp::{ranked, MsInterface, IO_MESH_GROUP_BASE};

/// Per-loop iteration cap for native mesh shaders (prevents runaway loops without sharing
/// a single budget counter across barrier-free and barrier-containing loops).
const NATIVE_MESH_LOOP_CAP: u32 = 1 << 12;

/// D3D12 `ms_6_6` threadgroup shared memory (TGSM) hard limit: 28 KiB.
const MAX_MESH_TGSM_BYTES: u32 = 28 * 1024;

/// Static analysis summary of barrier-agreement sites for tests and census diagnostics.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct BarrierStats {
    /// CFG blocks containing an intrinsic barrier/exchange (`S_BARRIER`, `V_READLANE*`,
    /// `DS_BPERMUTE`, whole-live `V_CMP*`/carry ballot, or GLC/DLC SMEM load).
    pub intrinsic_barrier_blocks: usize,
    /// Total intrinsic barrier/exchange instructions in reachable CFG blocks.
    pub intrinsic_barriers: usize,
    /// Intrinsic barrier/exchange instructions inside loops.
    pub intrinsic_loop_barriers: usize,
    /// Conditional branches synchronized via `agree_cond`.
    pub agreed_branches: usize,
    /// Conditional branches inside loops synchronized via `agree_cond`.
    pub agreed_loop_branches: usize,
    /// Loop headers whose cap check required `agree_cond`.
    pub agreed_loop_caps: usize,
    /// Total conditional branches in reachable CFG blocks.
    pub total_branches: usize,
    /// Total loop headers in reachable CFG blocks.
    pub total_loops: usize,
    /// Allocated threadgroup shared memory (TGSM) in bytes.
    pub tgsm_bytes: u32,
}

/// Output element description linking MS exports to the emitted `ms_6_6` vertex signature.
struct LinkedOut {
    sig: Sig,
    comps: u8,
    /// Per-component offset in the lane-private vertex record (`None` = unexported -> 0).
    staged: [Option<u32>; 4],
}

fn gct(component_type: u32) -> GCt {
    match component_type {
        1 => GCt::U32,
        2 => GCt::I32,
        _ => GCt::F32,
    }
}

fn out_comps(e: &SigElement) -> u8 {
    let mask = e.mask & 15;
    if mask == 0 { 4 } else { (8 - mask.leading_zeros()) as u8 }
}

fn ps_reads_prim_id(ins: &[SigElement]) -> bool {
    ins.iter().any(|e| e.system_value == 7 || e.name.eq_ignore_ascii_case("SV_PrimitiveID"))
}

/// Whether `d` can emit a `GroupMemoryBarrierWithGroupSync` under `Partner::Barrier` (`split = true`).
fn is_barrier_inst(
    d: &Decoded,
    split: bool,
    ignore_s_barrier: bool,
    whole_live: &BTreeMap<u64, u128>,
    mask_batch_end: &BTreeMap<u64, bool>,
) -> bool {
    let n = d.inst.name;
    if n == "S_BARRIER" {
        return !ignore_s_barrier;
    }
    if !split {
        return false;
    }
    if matches!(n, "V_READLANE_B32" | "V_READFIRSTLANE_B32" | "DS_BPERMUTE_B32") {
        return true;
    }
    if d.enc.name == "ENC_SMEM"
        && ["GLC", "DLC"].iter().any(|f| rdna2::field_value(d.enc, &d.words, f) == Some(1))
    {
        return true;
    }
    let produces_mask = n.starts_with("V_CMP_")
        || n.starts_with("V_CMPX_")
        || matches!(
            n,
            "V_ADD_CO_U32"
                | "V_SUB_CO_U32"
                | "V_SUBREV_CO_U32"
                | "V_ADD_CO_CI_U32"
                | "V_SUB_CO_CI_U32"
                | "V_SUBREV_CO_CI_U32"
                | "V_MAD_U64_U32"
                | "V_MAD_I64_I32"
                | "V_DIV_SCALE_F64"
        );
    if !produces_mask {
        return false;
    }
    if let Some(&last) = mask_batch_end.get(&d.pc) {
        return last;
    }
    // Use `x64_masks::uses` so implicit `VCC` (ENC_VOPC) and `EXEC` (V_CMPX_*) destinations
    // are accurately resolved instead of treating empty `rdna2::sgpr_uses` as whole-live.
    let (_, written) = crate::gpu::recomp::x64_masks::uses(d);
    if written == 0 {
        // `Dst::Null` (125) is always local in `Lw::write_mask` (never emits a ballot exchange).
        return false;
    }
    let Some(&live) = whole_live.get(&d.pc) else {
        return true;
    };
    let odd_127 = (written & (1u128 << 127)) != 0 && (written & (1u128 << 126)) == 0;
    odd_127 || (written & live) != 0
}

/// Natural loop body and exit set for each header in a reducible CFG.
fn loop_bodies_and_exits(cfg: &Cfg, exit_node: usize) -> (BTreeMap<usize, Vec<bool>>, BTreeMap<usize, BTreeSet<usize>>) {
    let n = cfg.blocks.len();
    let mut pos = vec![usize::MAX; n];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        pos[b] = i;
    }
    let mut bodies = BTreeMap::new();
    let mut exits = BTreeMap::new();
    for &h in &cfg.headers {
        let mut inside = vec![false; n];
        inside[h] = true;
        let mut stack: Vec<usize> = cfg.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&p| pos[p] != usize::MAX && pos[p] >= pos[h])
            .collect();
        while let Some(x) = stack.pop() {
            if !inside[x] {
                inside[x] = true;
                stack.extend(cfg.blocks[x].preds.iter().copied());
            }
        }
        let mut ex = BTreeSet::new();
        for (b, &in_loop) in inside.iter().enumerate() {
            if !in_loop {
                continue;
            }
            match cfg.blocks[b].term {
                Term::Jump(t) => {
                    if !inside[t] {
                        ex.insert(t);
                    }
                }
                Term::Cond(_, t, f) => {
                    if !inside[t] {
                        ex.insert(t);
                    }
                    if !inside[f] {
                        ex.insert(f);
                    }
                }
                Term::End => {
                    ex.insert(exit_node);
                }
            }
        }
        bodies.insert(h, inside);
        exits.insert(h, ex);
    }
    (bodies, exits)
}

/// Immediate post-dominators rooted at `exit_node` (`0..=exit_node`) via Cooper-Harvey-Kennedy.
fn compute_ipdom(num_nodes: usize, exit_node: usize, succs: &[Vec<usize>]) -> Vec<usize> {
    let mut rev_succs = vec![Vec::new(); num_nodes];
    for (u, list) in succs.iter().enumerate() {
        for &v in list {
            rev_succs[v].push(u);
        }
    }
    // Reverse post-order on the reversed graph starting at `exit_node`.
    let mut visited = vec![false; num_nodes];
    let mut post = Vec::with_capacity(num_nodes);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    visited[exit_node] = true;
    while let Some(&mut (u, ref mut k)) = stack.last_mut() {
        if *k < rev_succs[u].len() {
            let v = rev_succs[u][*k];
            *k += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(u);
            stack.pop();
        }
    }
    post.reverse();
    let mut rpo_idx = vec![usize::MAX; num_nodes];
    for (i, &u) in post.iter().enumerate() {
        rpo_idx[u] = i;
    }
    let mut ipdom = vec![usize::MAX; num_nodes];
    ipdom[exit_node] = exit_node;
    let intersect = |mut a: usize, mut b: usize, ipdom: &[usize]| -> usize {
        while a != b {
            while rpo_idx[a] > rpo_idx[b] {
                a = ipdom[a];
            }
            while rpo_idx[b] > rpo_idx[a] {
                b = ipdom[b];
            }
        }
        a
    };
    loop {
        let mut changed = false;
        for &u in &post {
            if u == exit_node {
                continue;
            }
            let mut new_idom = usize::MAX;
            for &s in &succs[u] {
                if ipdom[s] != usize::MAX {
                    new_idom = if new_idom == usize::MAX { s } else { intersect(s, new_idom, &ipdom) };
                }
            }
            if new_idom != usize::MAX && ipdom[u] != new_idom {
                ipdom[u] = new_idom;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    ipdom
}

/// Whether any block reachable from `starts` without passing `stop` (or `exit_node`) has `bar[u]`.
fn region_hits_bar(starts: &[usize], stop: usize, exit_node: usize, succs: &[Vec<usize>], bar: &[bool]) -> bool {
    let mut seen = vec![false; succs.len()];
    let mut q = VecDeque::new();
    for &s in starts {
        if s != stop && s != exit_node && !seen[s] {
            seen[s] = true;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        if bar[u] {
            return true;
        }
        for &v in &succs[u] {
            if v != stop && v != exit_node && !seen[v] {
                seen[v] = true;
                q.push_back(v);
            }
        }
    }
    false
}

struct BarrierPlan {
    /// Per CFG block: whether `Term::Cond` must agree across halves via `agree_cond`.
    must_agree: Vec<bool>,
    /// Per loop header `h`: target block (or `cfg.blocks.len()` for wave exit) when cap hits 0.
    cap_target: BTreeMap<usize, usize>,
    /// Per loop header `h`: whether its cap-exhausted branch must agree via `agree_cond`.
    cap_agree: BTreeSet<usize>,
    /// Per CFG block: whether block emits any barrier (for debug verification).
    bar: Vec<bool>,
    stats: BarrierStats,
}

fn analyze_barriers(
    cfg: &Cfg,
    split: bool,
    ignore_s_barrier: bool,
    whole_live: &BTreeMap<u64, u128>,
    mask_batch_end: &BTreeMap<u64, bool>,
) -> BarrierPlan {
    let n = cfg.blocks.len();
    let exit_node = n;
    let mut rpo_pos = vec![usize::MAX; n];
    for (i, &b) in cfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }
    let (bodies, exits) = loop_bodies_and_exits(cfg, exit_node);
    // Choose each loop's cap target: unique forward exit block when one exists so a barrier-free
    // loop hitting its cap lands at its normal post-loop merge instead of skipping later barriers.
    let mut cap_target = BTreeMap::new();
    for &h in &cfg.headers {
        let tgt = exits
            .get(&h)
            .filter(|ex| ex.len() == 1)
            .and_then(|ex| ex.iter().next().copied())
            .filter(|&e| e != exit_node && rpo_pos[e] > rpo_pos[h])
            .unwrap_or(exit_node);
        cap_target.insert(h, tgt);
    }

    let mut succs = vec![Vec::new(); n + 1];
    for &b in &cfg.rpo {
        match cfg.blocks[b].term {
            Term::Jump(t) => succs[b].push(t),
            Term::Cond(_, t, f) => {
                succs[b].push(t);
                succs[b].push(f);
            }
            Term::End => succs[b].push(exit_node),
        }
        if let Some(&ct) = cap_target.get(&b) {
            if !succs[b].contains(&ct) {
                succs[b].push(ct);
            }
        }
    }

    let in_any_loop = |b: usize| bodies.values().any(|inside| inside[b]);
    let mut bar = vec![false; n];
    let mut intrinsic_barrier_blocks = 0usize;
    let mut intrinsic_barriers = 0usize;
    let mut intrinsic_loop_barriers = 0usize;
    let mut total_branches = 0usize;
    for &b in &cfg.rpo {
        if matches!(cfg.blocks[b].term, Term::Cond(..)) {
            total_branches += 1;
        }
        let il = in_any_loop(b);
        let mut blk_cnt = 0usize;
        for &i in &cfg.blocks[b].insts {
            if is_barrier_inst(&cfg.insts[i], split, ignore_s_barrier, whole_live, mask_batch_end) {
                blk_cnt += 1;
            }
        }
        if blk_cnt > 0 {
            bar[b] = true;
            intrinsic_barrier_blocks += 1;
            intrinsic_barriers += blk_cnt;
            if il {
                intrinsic_loop_barriers += blk_cnt;
            }
        }
    }

    let mut must_agree = vec![false; n];
    let mut cap_agree = BTreeSet::new();

    if split && intrinsic_barrier_blocks > 0 {
        let ipdom = compute_ipdom(n + 1, exit_node, &succs);
        loop {
            let mut changed = false;
            for &b in &cfg.rpo {
                if let Term::Cond(_, t, f) = cfg.blocks[b].term {
                    if !must_agree[b] {
                        let stop = ipdom[b];
                        if region_hits_bar(&[t, f], stop, exit_node, &succs, &bar) {
                            must_agree[b] = true;
                            bar[b] = true;
                            changed = true;
                            break;
                        }
                    }
                }
                if let Some(&ct) = cap_target.get(&b) {
                    if ct == exit_node && !cap_agree.contains(&b) {
                        let loop_has_bar = bodies.get(&b).is_some_and(|inside| {
                            inside.iter().enumerate().any(|(u, &in_l)| in_l && bar[u])
                        });
                        if !loop_has_bar && region_hits_bar(&[b], exit_node, exit_node, &succs, &bar) {
                            cap_agree.insert(b);
                            bar[b] = true;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    let agreed_branches = must_agree.iter().filter(|&&a| a).count();
    let agreed_loop_branches = must_agree
        .iter()
        .enumerate()
        .filter(|&(b, &a)| a && in_any_loop(b))
        .count();

    let agreed_loop_caps = cap_agree.len();

    BarrierPlan {
        must_agree,
        cap_target,
        cap_agree,
        bar,
        stats: BarrierStats {
            intrinsic_barrier_blocks,
            intrinsic_barriers,
            intrinsic_loop_barriers,
            agreed_branches,
            agreed_loop_branches,
            agreed_loop_caps,
            total_branches,
            total_loops: cfg.headers.len(),
            tgsm_bytes: 0,
        },
    }
}

/// Translate an eligible wave64 console mesh shader directly to a 1-pass `ms_6_6` DXIL container
/// (zero HLSL, zero DXC).
pub fn translate(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    rodata: &[(u32, Vec<u32>)],
    ps_inputs: Option<&[SigElement]>,
) -> Result<Kernel, String> {
    translate_with_packing(code, o, ms, rodata, ps_inputs, true)
}

/// [`translate`] with explicit control over console-register PS input packing (`pack_ps_inputs`).
/// Pass `true` when paired with Direct-DXIL `Entry::PixelPacked` (or unlinked), and `false`
/// when paired with an unpacked (e.g. HLSL fallback) pixel shader.
pub fn translate_with_packing(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    rodata: &[(u32, Vec<u32>)],
    ps_inputs: Option<&[SigElement]>,
    pack_ps_inputs: bool,
) -> Result<Kernel, String> {
    translate_with_stats_packing(code, o, ms, rodata, ps_inputs, pack_ps_inputs).map(|(k, _)| k)
}

/// [`translate`] plus static barrier-agreement counts for tests and census diagnostics.
pub fn translate_with_stats(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    rodata: &[(u32, Vec<u32>)],
    ps_inputs: Option<&[SigElement]>,
) -> Result<(Kernel, BarrierStats), String> {
    translate_with_stats_packing(code, o, ms, rodata, ps_inputs, true)
}

fn translate_with_stats_packing(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    rodata: &[(u32, Vec<u32>)],
    ps_inputs: Option<&[SigElement]>,
    pack_ps_inputs: bool,
) -> Result<(Kernel, BarrierStats), String> {
    if !o.wave64 {
        return Err("native MS requires wave64".into());
    }
    if !(ms.threads == 64 || ms.threads == 128) || ms.max_vertices == 0 || ms.max_vertices > 128 || ms.max_primitives == 0 || ms.max_primitives > 128 {
        return Err("native wave64 requires 64 or 128 threads and <= 128 vertices/primitives".into());
    }
    let code = code.to_vec();
    let ms = ms.clone();
    let rodata = rodata.to_vec();
    let ps_inputs = ps_inputs.map(|s| s.to_vec());
    std::thread::Builder::new()
        .name("xcl-dxil-native-ms".into())
        .stack_size(256 << 20)
        .spawn(move || translate_on_this_thread(&code, o, &ms, rodata, ps_inputs.as_deref(), pack_ps_inputs))
        .map_err(|e| format!("translator thread: {e}"))?
        .join()
        .map_err(|e| {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            format!("the direct DXIL native mesh translator panicked: {msg}")
        })?
}

fn translate_on_this_thread(
    code: &[u8],
    o: KernelOptions,
    ms: &MsInterface,
    rodata: Vec<(u32, Vec<u32>)>,
    ps_inputs: Option<&[SigElement]>,
    pack_ps_inputs: bool,
) -> Result<(Kernel, BarrierStats), String> {
    // 1. Decode and screen raw instruction stream (before CFG/waterfall transforms).
    let mut off = 0usize;
    let mut ended = false;
    let mut allocations = 0usize;
    while off + 4 <= code.len() {
        let d = rdna2::decode(&code[off..], off as u64).map_err(|e| format!("decode: {e:?}"))?;
        off += d.len;
        let n = d.inst.name;
        if n == "S_ENDPGM" {
            ended = true;
            continue;
        }
        if real_lds_access(&d) {
            return Err(format!("native wave64 requires zero LDS: {n}"));
        }
        if !n.starts_with("SCRATCH_") && (n.contains("STORE") || n.contains("ATOMIC")) {
            return Err(format!("native wave64 requires no memory writes: {n}"));
        }
        if n == "S_SENDMSG" && rdna2::field_value(d.enc, &d.words, "SIMM16").unwrap_or(0) & 15 == 9 {
            allocations += 1;
        }
    }
    if !ended || allocations != 1 {
        return Err("native wave64 requires one allocation and S_ENDPGM".into());
    }

    // 2. Build linked output plan & compact component-packed export staging map (pruning outputs
    // PS does not read and unmasked components absent from the MS OSG1 element mask).
    let ms_slots = ranked(&ms.outputs, true);
    let mut staged_comp: Vec<[Option<u32>; 4]> = vec![[None; 4]; ms_slots.len()];
    // Dwords 0..4 hold `SV_Position`.
    let mut staged_vert_dwords = 4u32;
    let mut alloc_stage = |idx: usize, comps: u8| -> [Option<u32>; 4] {
        let m = ms_slots[idx].mask & 0xF;
        let mask = if m == 0 { 0xF } else { m };
        for c in 0..comps.min(4) as usize {
            if mask & (1 << c) != 0 && staged_comp[idx][c].is_none() {
                staged_comp[idx][c] = Some(staged_vert_dwords);
                staged_vert_dwords += 1;
            }
        }
        staged_comp[idx]
    };
    // (SigElement descriptor for GraphicsIo, emitted component count, per-component TGSM offsets)
    let mut out_descs: Vec<(GSig, u8, [Option<u32>; 4])> = Vec::new();
    match ps_inputs {
        None => {
            for (k, e) in ms_slots.iter().enumerate() {
                let end = out_comps(e);
                // The low bit of the console register mask is component zero of this semantic.
                let mask = e.mask & 15;
                let first = if mask == 0 { 0 } else { mask.trailing_zeros() as usize };
                let n = end - first as u8;
                let kind = match e.system_value {
                    2 => SemKind::ClipDistance,
                    3 => SemKind::CullDistance,
                    _ => SemKind::Arbitrary,
                };
                let mut s = alloc_stage(k, end);
                s.rotate_left(first);
                out_descs.push((GSig::new(&e.name, e.index, kind, gct(e.component_type), n), n, s));
            }
        }
        Some(ins) => {
            let user_ins = ranked(ins, false);
            let use_packed = pack_ps_inputs && super::lower_gfx::ps_needs_packed_isg1(ins);
            let layout = use_packed.then(|| super::lower_gfx::packed_user_layout(&user_ins));
            for (idx, e) in user_ins.iter().enumerate() {
                let (desc, start_chan, cols) = if let Some(ref lay) = layout {
                    let p = lay[idx];
                    (
                        GSig::user(&e.name, e.index, gct(e.component_type), p.cols).at(p.reg, p.start_chan),
                        p.start_chan,
                        p.cols,
                    )
                } else {
                    (GSig::user(&e.name, e.index, gct(e.component_type), 4), 0u8, 4u8)
                };
                let matched = ms_slots
                    .iter()
                    .position(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&e.name) && o.index == e.index)
                    .map_or([None; 4], |k| {
                        let mut s = alloc_stage(k, start_chan + cols);
                        s.rotate_left(start_chan as usize);
                        s
                    });
                out_descs.push((desc, cols, matched));
            }
            for (k, o) in ms_slots.iter().enumerate() {
                if matches!(o.system_value, 2 | 3) {
                    let n = out_comps(o);
                    let kind = if o.system_value == 2 { SemKind::ClipDistance } else { SemKind::CullDistance };
                    let s = alloc_stage(k, n);
                    out_descs.push((GSig::new(&o.name, o.index, kind, gct(o.component_type), n), n, s));
                }
            }
        }
    }

    // SV_PrimitiveID consumes one scalar per primitive when the linked PS declares it.
    let emit_prim_id = ps_inputs.is_some_and(ps_reads_prim_id);
    // Declare graphics I/O signatures (`SV_Position`, linked vertex outputs, optional `SV_PrimitiveID`).
    let mut io_gfx = GraphicsIo::new(Stage::Mesh);
    let pos_sig = io_gfx.output(GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4));
    let out_elems: Vec<LinkedOut> = out_descs
        .into_iter()
        .map(|(desc, comps, staged)| LinkedOut { sig: io_gfx.output(desc), comps, staged })
        .collect();
    let prim_id_sig = emit_prim_id.then(|| io_gfx.primitive(GSig::new("SV_PrimitiveID", 0, SemKind::PrimitiveId, GCt::U32, 1)));

    let (vertex_rows, prim_rows) = io_gfx.mesh_output_rows();
    let vertex_scalars = 4 + out_elems.iter().map(|e| u32::from(e.comps)).sum::<u32>();
    let output_bytes = 4 * (vertex_scalars * ms.max_vertices.next_multiple_of(32)
        + u32::from(emit_prim_id) * ms.max_primitives.next_multiple_of(32));
    if vertex_rows + prim_rows > 32 || output_bytes > 32 * 1024 {
        return Err("native wave64 mesh output budget".into());
    }

    // 3. Build reducible CFG, collapse waterfall loops, plan mask exchanges.
    let mut cfg = Cfg::build(code)?;
    if !crate::gpu::recomp::emit::image_write_srsrcs(&cfg.insts).is_empty() {
        return Err("native wave64 requires no image writes".into());
    }
    let waterfall = super::waterfall::collapse(&mut cfg);
    // (a collapse merges blocks: the leaders of what is left)
    let leaders: BTreeSet<u64> = cfg.blocks.iter().filter_map(|b| b.insts.first().map(|&i| cfg.insts[i].pc)).collect();
    let split = o.wave64 && o.split;
    let masks = if split && crate::gpu::recomp::x64_masks::precise_masks() && crate::gpu::recomp::emit::x64_mask_plan_wanted() {
        // the eager plan with batches (the collapsed 1-dword waterfalls' per-lane reads kept)
        super::mask_exchange::plan_with_rfl(&cfg, false, true, false, Default::default(), &waterfall.rfl_per_lane)
    } else {
        Default::default()
    };

    let mut lw = Lw::new_native_mesh(&cfg.insts, &leaders, o, ms, masks.words);
    lw.whole_live.extend(masks.demand);
    lw.mask_batch_end = masks.batch_end;
    lw.waterfall_ssamp = waterfall.ssamp_vgpr;
    lw.waterfall_rfl_per_lane = waterfall.rfl_per_lane;
    if cfg.insts.iter().any(|d| d.inst.name == "S_GETPC_B64") {
        lw.rodata = rodata;
    }

    // Only the owning lane reads an export. Keep one vertex and primitive slot per
    // possible wave of output indices, including zero slots above the guest thread count.
    let prim_base = ms.max_vertices.div_ceil(64) * staged_vert_dwords;
    let record_dwords = prim_base + ms.max_primitives.div_ceil(64);
    // Zero-LDS, zero-store sequential-wave native mesh shaders have no shared state
    // synchronized by guest `S_BARRIER` (all cross-half exchanges emit their own barrier
    // and wave 0 completes before wave 1), so `S_BARRIER` is a semantic no-op.
    let ignore_s_barrier = true;
    let mut plan = analyze_barriers(&cfg, split, ignore_s_barrier, &lw.whole_live, &lw.mask_batch_end);
    // Only allocate `xcl_xs` (`4 * xslot`) and enable `Partner::Barrier` when the shader
    // actually performs cross-half exchanges. Barrier-free shaders need neither.
    let needs_barrier = split && plan.stats.intrinsic_barrier_blocks > 0;
    let total_tgsm_words = 6 + if split { 1 + if needs_barrier { 4 * lw.xslot } else { 0 } } else { 0 };
    plan.stats.tgsm_bytes = total_tgsm_words * 4;
    if total_tgsm_words * 4 > MAX_MESH_TGSM_BYTES {
        return Err("native wave64 TGSM budget".into());
    }

    // Entry block (`Block(0)`): TGSM declarations, invariant loads, xcl_counts & xcl_xw init.
    let i32_ty = lw.s.m.i32();
    if needs_barrier {
        lw.partner = Partner::Barrier;
        let x = lw.s.groupshared("xcl_xs", i32_ty, 4 * lw.xslot as u64);
        lw.xs = Some((x, 0));
    }
    let record_ty = lw.s.m.array(record_dwords as u64, i32_ty);
    let record = lw.s.m.alloca(record_ty, 4);
    let counts = lw.s.groupshared("xcl_counts", i32_ty, 6);
    let zero = lw.c(0);
    let gi = lw.s.flattened_thread_id_in_group();
    if split {
        let (xw, at) = lw.xw.expect("split xcl_xw");
        let ai = lw.c(at);
        let p = lw.s.gs_ptr(xw, ai);
        lw.s.m.store(p, zero, 4);
    }
    let c_idx = {
        let k5 = lw.c(5);
        lw.umin(gi, k5)
    };
    let pc_init = lw.s.gs_ptr(counts, c_idx);
    lw.s.m.store(pc_init, zero, 4);

    // Load dispatch-invariant values once in Block(0).
    let io_uav = lw.init.io.expect("MS IO buffer at u1");
    let gid = lw.s.group_id(0);
    let group_base_off = lw.c((IO_MESH_GROUP_BASE * 4) as u32);
    let group_base = lw.s.raw_load(io_uav, group_base_off, 1)[0];
    let console_gid = lw.add(gid, group_base);
    let o3 = lw.c(12);
    let s3_raw = lw.s.raw_load(io_uav, o3, 1)[0];
    let s3_raw = lw.andc(s3_raw, 0xF0FF_FFFF);

    // Initialize unwritten exports to zero before the guest waves execute.
    let entry_block = lw.cur();
    let zero_hdr = lw.s.m.new_block();
    let zero_body = lw.s.m.new_block();
    let after_zero = lw.s.m.new_block();
    lw.s.m.br(zero_hdr);

    lw.s.m.set_block(zero_hdr);
    let zk = lw.s.m.phi(i32_ty);
    lw.s.m.add_incoming(zk, zero, entry_block);
    let z_ok = lw.cmpc(Pred::ULt, zk, record_dwords);
    lw.s.m.cond_br(z_ok, zero_body, after_zero);

    lw.s.m.set_block(zero_body);
    let zp = lw.s.m.gep(record, &[zero, zk]);
    lw.s.m.store(zp, zero, 4);
    let zk_next = lw.addc(zk, 1);
    lw.s.m.add_incoming(zk, zk_next, zero_body);
    lw.s.m.br(zero_hdr);

    lw.s.m.set_block(after_zero);
    lw.s.barrier(barrier::GROUP_SYNC);

    // Assign contiguous 32-lane halves once for the group (1 atomicrmw total).
    let lane = if split {
        let (xw, at) = lw.xw.expect("split xcl_xw");
        let ai = lw.c(at);
        let p = lw.s.gs_ptr(xw, ai);
        let t = lw.s.m.i1c(true);
        let n_act = lw.s.wave_all_bit_count(t);
        let full = lw.cmpc(Pred::Eq, n_act, 32);
        let first = lw.s.wave_is_first_lane();
        let take = lw.land(first, full);
        let k32 = lw.selc(take, 32, zero);
        let got = lw.s.m.atomic_rmw(RmwOp::Add, p, k32);
        let dflt = lw.c(32);
        let base = lw.sel(take, got, dflt);
        let base = lw.s.wave_read_lane_first(base);
        let t = lw.s.m.i1c(true);
        let rank = lw.s.wave_prefix_bit_count(t);
        lw.add(base, rank)
    } else {
        gi
    };
    lw.lane = lane;
    lw.lane31 = lw.andc(lane, 31);
    lw.upper = lw.cmpc(Pred::UGe, lane, 32);
    lw.half = lw.lshrc(lane, 5);
    lw.xn = lw.c(if split { 32 } else { 0 });

    // Register `after_zero` as reachable from `Block(0)` in SSA so lazy SGPR loads walk to Block(0).
    lw.ssa.expect_preds(&mut lw.s, after_zero, 1, &mut |s, v| lw.init.load(s, v));
    lw.edge(entry_block, after_zero);

    // 7. Sequential wave loop header: executes wave 0 then wave 1 (if ms.threads == 128).
    // Sealed with 1 SSA predecessor (`after_zero`) so wave 1 never inherits stale register state
    // from wave 0; every value defined here dominates the RDNA2 CFG (`h0..wave_latch`).
    let num_waves = ms.threads / 64;
    let wave_header = lw.block(Some(1));
    lw.edge(after_zero, wave_header);
    lw.s.m.br(wave_header);

    lw.s.m.set_block(wave_header);
    let wave_i = if num_waves > 1 {
        let phi = lw.s.m.phi(i32_ty);
        lw.s.m.add_incoming(phi, zero, after_zero);
        phi
    } else {
        zero
    };

    let wave_base = lw.shlc(wave_i, 6);
    let slot = lw.add(wave_base, lane);
    let w24 = lw.shlc(wave_i, 24);
    let s3 = lw.or(s3_raw, w24);
    let kt = lw.c(ms.threads);
    let g_base = lw.mul(console_gid, kt);
    let v5 = lw.add(g_base, slot);
    let kv = lw.c(staged_vert_dwords);
    let vtx = lw.mul(wave_i, kv);
    let prm = lw.addc(wave_i, prim_base);
    let vok = lw.cmpc(Pred::ULt, slot, ms.max_vertices);
    let pok = lw.cmpc(Pred::ULt, slot, ms.max_primitives);

    let all_ones = lw.c(u32::MAX);
    // Write wave-dependent initial registers directly in `wave_header` so SSA reads stop here.
    lw.wr(3, s3);
    lw.wr(VAR_SCC, zero);
    lw.wr(126, all_ones);
    lw.wr(127, all_ones);
    lw.wr(super::lower::VAR_VGPR + 5, v5);
    lw.wr(VAR_XK, zero);
    lw.wr(VAR_XDEAD, zero);
    lw.wr(VAR_WIN, zero);
    lw.wr(VAR_FP16_RM, zero);
    let f32_init = lw.c(super::lower_round::MODE_INIT);
    lw.wr(super::lower_round::VAR_F32_MODE, f32_init);

    let loop_cap = lw.c(NATIVE_MESH_LOOP_CAP);
    let mut inside_loops: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (h, around) in super::cfg::loop_parents(&cfg) {
        lw.wr(VAR_LOOP_PASSES + h as u32, loop_cap);
        if let Some(p) = around {
            inside_loops.entry(p).or_default().push(h);
        }
    }

    lw.init.compute = Some(ComputeInit { sgpr: HashMap::new(), vgpr: HashMap::new(), zero });
    lw.mesh = Some(MeshCtx {
        rec: zero,
        vtx,
        prm,
        vok,
        pok,
        outputs: ms.outputs.clone(),
        target: MeshTarget::Native { record, counts, wave: wave_i, staged_comp },
    });

    // Dynamic rounding mode tracking (same as `kernel::translate_on_this_thread`).
    let branchy = cfg.insts.iter().any(|d| rdna2::branch_target(d).is_some());
    (lw.dyn_rm, lw.has_f64_round_op) = super::lower::round_modes(&cfg.insts, !branchy);
    lw.f32_rm = super::lower_round::f32_round_writes(&cfg.insts);

    // 8. Lower the RDNA2 CFG blocks.
    let n = cfg.blocks.len();
    let exit_node = n;
    let entry_idx = *cfg.rpo.first().ok_or("empty program")?;
    let mut extra_cap_preds = vec![0usize; n];
    for &ct in plan.cap_target.values() {
        if ct < n {
            extra_cap_preds[ct] += 1;
        }
    }
    let mut heads: Vec<Option<Block>> = vec![None; n];
    let mut head = |lw: &mut Lw, b: usize| -> Block {
        if let Some(h) = heads[b] {
            return h;
        }
        let preds = cfg.blocks[b].preds.len() + (b == entry_idx) as usize + extra_cap_preds[b];
        let h = lw.block(Some(preds));
        heads[b] = Some(h);
        h
    };
    let h0 = head(&mut lw, entry_idx);
    let wave_latch = lw.block(None);
    lw.br(h0);

    let reloads = super::reload::analyze(&cfg);
    for &b in &cfg.rpo {
        let h = head(&mut lw, b);
        lw.s.m.set_block(h);
        if cfg.headers.contains(&b) {
            let var = VAR_LOOP_PASSES + b as u32;
            let left = lw.rd(var);
            let mut none = lw.cmpc(Pred::Eq, left, 0);
            if plan.cap_agree.contains(&b) {
                none = lw.agree_cond(none);
            }
            let cap_dest = match plan.cap_target[&b] {
                ct if ct == exit_node => wave_latch,
                ct => head(&mut lw, ct),
            };
            let cont = lw.block(Some(1));
            lw.cond_br(none, cap_dest, cont);
            lw.s.m.set_block(cont);
            let one = lw.c(1);
            let next_left = lw.sub(left, one);
            lw.wr(var, next_left);
            for &inner in inside_loops.get(&b).into_iter().flatten() {
                lw.wr(VAR_LOOP_PASSES + inner as u32, loop_cap);
            }
        }
        let blocks_before = lw.s.m.block_count();
        let insts_before = lw.s.m.block_insts(lw.cur()).len();
        for &i in &cfg.blocks[b].insts {
            if ignore_s_barrier && cfg.insts[i].inst.name == "S_BARRIER" {
                continue;
            }
            lw.reload = reloads.get(b, i);
            lw.inst(&cfg.insts[i])?;
        }
        lw.reload = None;
        // Verify our static barrier predicate never under-approximated an emitted barrier.
        if cfg!(debug_assertions) && !plan.bar[b] {
            let cur_b = lw.cur();
            let has_emitted_bar = (blocks_before..lw.s.m.block_count()).any(|bi| {
                lw.s.m.block_insts(Block(bi as u32)).iter().any(|&ii| {
                    matches!(lw.s.m.inst_info(ii), super::module::InstInfo::Call(name, _) if name == "dx.op.barrier")
                })
            }) || lw.s.m.block_insts(cur_b).get(insts_before..).into_iter().flatten().any(|&ii| {
                matches!(lw.s.m.inst_info(ii), super::module::InstInfo::Call(name, _) if name == "dx.op.barrier")
            });
            debug_assert!(!has_emitted_bar, "block {b} (pc {:#x}) emitted a barrier not tracked by BarrierPlan", cfg.blocks[b].pc);
        }
        match cfg.blocks[b].term {
            Term::Jump(t) => {
                let tb = head(&mut lw, t);
                lw.br(tb);
            }
            Term::Cond(i, t, f) => {
                let mut c = lw.branch_cond(&cfg.insts[i])?;
                if plan.must_agree[b] {
                    c = lw.agree_cond(c);
                }
                let (tb, fb) = (head(&mut lw, t), head(&mut lw, f));
                lw.cond_br(c, tb, fb);
            }
            Term::End => lw.br(wave_latch),
        }
    }

    // 9. Wave latch: synchronize TGSM, loop to wave 1 if `num_waves == 2`, else enter epilogue.
    lw.s.m.set_block(wave_latch);
    lw.seal(wave_latch);
    lw.s.barrier(barrier::GROUP_SYNC);
    let epilogue = lw.s.m.new_block();
    if num_waves > 1 {
        let wave_next = lw.addc(wave_i, 1);
        let more = lw.cmpc(Pred::ULt, wave_next, num_waves);
        lw.s.m.add_incoming(wave_i, wave_next, wave_latch);
        lw.s.m.cond_br(more, wave_header, epilogue);
    } else {
        lw.s.m.br(epilogue);
    }

    // 10. Native `ms_6_6` epilogue: SetMeshOutputCounts, vertex loop, primitive loop.
    lw.s.m.set_block(epilogue);
    let load_cnt = |lw: &mut Lw, idx: u32| -> Value {
        let k = lw.c(idx);
        let p = lw.s.gs_ptr(counts, k);
        lw.s.m.load(p, 4)
    };
    let (v_raw, p_raw) = if num_waves > 1 {
        let c0 = load_cnt(&mut lw, 0);
        let c1 = load_cnt(&mut lw, 1);
        let c2 = load_cnt(&mut lw, 2);
        let c3 = load_cnt(&mut lw, 3);
        let c4 = load_cnt(&mut lw, 4);
        let c5 = load_cnt(&mut lw, 5);
        let w0_empty = lw.cmpc(Pred::Eq, c2, 0);
        let w1_empty = lw.cmpc(Pred::Eq, c5, 0);
        let eq_v = lw.cmp(Pred::Eq, c0, c3);
        let eq_p = lw.cmp(Pred::Eq, c1, c4);
        let eq_both = lw.land(eq_v, eq_p);
        let either_empty = lw.lor(w0_empty, w1_empty);
        let agree = lw.lor(either_empty, eq_both);
        let w0_wrote = lw.cmpc(Pred::Ne, c2, 0);
        let ov = lw.sel(w0_wrote, c0, c3);
        let op = lw.sel(w0_wrote, c1, c4);
        (lw.sel(agree, ov, zero), lw.sel(agree, op, zero))
    } else {
        let c0 = load_cnt(&mut lw, 0);
        let c1 = load_cnt(&mut lw, 1);
        let c2 = load_cnt(&mut lw, 2);
        let wrote = lw.cmpc(Pred::Ne, c2, 0);
        (lw.sel(wrote, c0, zero), lw.sel(wrote, c1, zero))
    };
    let mv_c = lw.c(ms.max_vertices);
    let mp_c = lw.c(ms.max_primitives);
    let nv = lw.umin(v_raw, mv_c);
    let np_raw = lw.umin(p_raw, mp_c);
    // D3D12 mesh shader UB guard: if `nv == 0`, no vertex index (including 0) is valid.
    let has_v = lw.cmpc(Pred::Ne, nv, 0);
    let np = lw.sel(has_v, np_raw, zero);
    io_gfx.set_mesh_output_counts(&mut lw.s, nv, np);

    // Vertex output loop: `for (uint i = lane; i < nv; i += 64)`.
    let v_hdr = lw.s.m.new_block();
    let v_body = lw.s.m.new_block();
    let p_hdr = lw.s.m.new_block();
    lw.s.m.br(v_hdr);

    lw.s.m.set_block(v_hdr);
    let vi = lw.s.m.phi(i32_ty);
    lw.s.m.add_incoming(vi, lane, epilogue);
    let v_more = lw.cmp(Pred::ULt, vi, nv);
    lw.s.m.cond_br(v_more, v_body, p_hdr);

    lw.s.m.set_block(v_body);
    let vertex_wave = lw.lshrc(vi, 6);
    let vbase = lw.mul(vertex_wave, kv);
    for c in 0..4u8 {
        let at = lw.addc(vbase, c as u32);
        let p = lw.s.m.gep(record, &[zero, at]);
        let w = lw.s.m.load(p, 4);
        io_gfx.store_vertex_output(&mut lw.s, pos_sig, 0, c, w, vi);
    }
    for elem in &out_elems {
        for c in 0..elem.comps {
            let w = match elem.staged[c as usize] {
                Some(off) => {
                    let at = lw.addc(vbase, off);
                    let p = lw.s.m.gep(record, &[zero, at]);
                    lw.s.m.load(p, 4)
                }
                None => zero,
            };
            io_gfx.store_vertex_output(&mut lw.s, elem.sig, 0, c, w, vi);
        }
    }
    let vi_next = lw.addc(vi, 64);
    lw.s.m.add_incoming(vi, vi_next, v_body);
    lw.s.m.br(v_hdr);

    // Primitive output loop: `for (uint j = lane; j < np; j += 64)`.
    lw.s.m.set_block(p_hdr);
    let pj = lw.s.m.phi(i32_ty);
    lw.s.m.add_incoming(pj, lane, v_hdr);
    let p_more = lw.cmp(Pred::ULt, pj, np);
    let p_body = lw.s.m.new_block();
    let done = lw.s.m.new_block();
    lw.s.m.cond_br(p_more, p_body, done);

    lw.s.m.set_block(p_body);
    let primitive_wave = lw.lshrc(pj, 6);
    let p_at = lw.addc(primitive_wave, prim_base);
    let p_ptr = lw.s.m.gep(record, &[zero, p_at]);
    let packed = lw.s.m.load(p_ptr, 4);
    // RDNA2 EXP PRIM: 9-bit indices at [8:0], [18:10], [28:20]; null_prim at [31].
    let i0 = lw.andc(packed, 0x1FF);
    let s10 = lw.lshrc(packed, 10);
    let i1 = lw.andc(s10, 0x1FF);
    let s20 = lw.lshrc(packed, 20);
    let i2 = lw.andc(s20, 0x1FF);
    let s31 = lw.lshrc(packed, 31);
    let is_null = lw.cmpc(Pred::Ne, s31, 0);
    let oob0 = lw.cmp(Pred::UGe, i0, nv);
    let oob1 = lw.cmp(Pred::UGe, i1, nv);
    let oob2 = lw.cmp(Pred::UGe, i2, nv);
    let bad01 = lw.lor(oob0, oob1);
    let bad012 = lw.lor(bad01, oob2);
    let bad = lw.lor(is_null, bad012);
    let o0 = lw.sel(bad, zero, i0);
    let o1 = lw.sel(bad, zero, i1);
    let o2 = lw.sel(bad, zero, i2);
    io_gfx.emit_indices(&mut lw.s, pj, &[o0, o1, o2]);
    if let Some(sig) = prim_id_sig {
        io_gfx.store_primitive_output(&mut lw.s, sig, 0, 0, pj, pj);
    }
    let pj_next = lw.addc(pj, 64);
    lw.s.m.add_incoming(pj, pj_next, p_body);
    lw.s.m.br(p_hdr);

    lw.s.m.set_block(done);
    lw.s.m.ret();

    if let Some(e) = lw.exchange_error.take() {
        return Err(e);
    }
    let static_samplers: Vec<([u32; 4], bool)> = lw.static_used.iter().map(|&(w, c, _)| (w, c)).collect();
    let info = StageInfo::Mesh {
        numthreads: [64, 1, 1],
        max_vertices: ms.max_vertices,
        max_primitives: ms.max_primitives,
        topology: Topology::Triangle,
        payload_bytes: 0,
    };
    let exchange_sites = lw.exchange_sites;
    let dxil = lw
        .s
        .try_finish_graphics(io_gfx, info)
        .map_err(|e| format!("direct DXIL native mesh builder error: {e}"))?;
    if cfg!(any(test, debug_assertions)) {
        if let Err(e) = super::validate::validate(&dxil) {
            let dis = super::validate::disassemble(&dxil).unwrap_or_else(|d| d);
            return Err(format!("direct DXIL native mesh failed validation: {e}\n--- disassembly ---\n{dis}"));
        }
    }
    Ok((Kernel { dxil, static_samplers, dispatch_chain: None, exchange_sites }, plan.stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::recomp::{dxc, runner, HEAP_WINDOWS};

    fn enc(n: &str, e: &str, f: &[(&str, u64)], lit: Option<u32>) -> Vec<u8> {
        rdna2::encode(n, e, f, lit).unwrap()
    }

    fn default_opts() -> KernelOptions {
        KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 }
    }

    fn basic_fixture() -> (Vec<u8>, MsInterface) {
        let code = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(128 | (128 << 12))),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            enc("S_BARRIER", "ENC_SOPP", &[], None),
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC1", 191), ("SRC0", 261)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 0)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 0)], None),
            enc("S_BFE_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 3)], None),
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC1", 160), ("SRC0", 261)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 0)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 5), ("VSRC0", 5), ("VSRC2", 5)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 10), ("VSRC1", 1), ("VSRC3", 3)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 255)], Some(1 << 10 | 2 << 20)),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 2), ("DONE", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        (code, MsInterface { threads: 128, max_vertices: 128, max_primitives: 128, outputs: vec![] })
    }

    #[test]
    fn direct_dxil_native_mesh_basic_and_barriers() {
        let (code, ms) = basic_fixture();
        let (k, stats) = translate_with_stats(&code, default_opts(), &ms, &[], None).unwrap();
        // Conservatively agrees on every conditional branch whose region reaches a barrier.
        assert_eq!(stats.agreed_branches, 1, "branch guarding barrier must agree_cond: {stats:?}");
        assert_eq!(stats.total_branches, 1);
        if dxc::location().is_err() || !super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            return runner::skip_test("DXC 1.9 validator required");
        }
        super::super::validate::validate(&k.dxil).unwrap();
        let dis = super::super::validate::disassemble(&k.dxil).unwrap();
        for op in ["setMeshOutputCounts", "storeVertexOutput", "emitIndices", "barrier"] {
            assert!(dis.contains(&format!("dx.op.{op}")), "missing {op}:\n{dis}");
        }
        assert!(!dis.contains("dx.op.storePrimitiveOutput"), "unlinked MS should omit SV_PrimitiveID:\n{dis}");
        assert!(!dis.contains("SV_PrimitiveID"), "unlinked MS should omit SV_PrimitiveID signature:\n{dis}");
        assert!(dis.contains("i32 64, i32 1, i32 1"), "expected 64-thread mesh group:\n{dis}");
        assert!(!dis.contains("cmpxchg "), "must emit zero spin-timeout cmpxchg:\n{dis}");
        assert_eq!(dis.matches("atomicrmw ").count(), 1, "only xcl_xw wave-assignment atomic allowed:\n{dis}");
        assert!(!dis.contains("@xcl_xc"), "Partner::Barrier must not allocate spin counters:\n{dis}");
        assert!(!dis.contains("@xcl_bar"), "must not allocate spin safe-barrier counters:\n{dis}");
        assert!(!dis.contains("@xcl_record"), "unexpected shared export record:\n{dis}");
        assert!(dis.contains("@xcl_counts = external addrspace(3) global [6 x i32]"), "missing xcl_counts TGSM:\n{dis}");
        assert!(dis.contains("@xcl_xs = external addrspace(3) global [4 x i32]"), "expected double-buffered 4-word xcl_xs:\n{dis}");

        // Linked PS declaring SV_PrimitiveID in ISG1 must emit storePrimitiveOutput and validate.
        let ps_prim = [SigElement {
            name: "SV_PrimitiveID".into(),
            index: 0,
            system_value: 7,
            component_type: 1,
            register: 1,
            mask: 1,
            rw_mask: 1,
            stream: 0,
        }];
        let k_prim = translate(&code, default_opts(), &ms, &[], Some(&ps_prim)).unwrap();
        super::super::validate::validate(&k_prim.dxil).unwrap();
        let dis_prim = super::super::validate::disassemble(&k_prim.dxil).unwrap();
        assert!(dis_prim.contains("dx.op.storePrimitiveOutput"), "expected SV_PrimitiveID output:\n{dis_prim}");
        assert!(dis_prim.contains("SV_PrimitiveID"), "expected SV_PrimitiveID signature:\n{dis_prim}");
    }

    #[test]
    fn direct_dxil_native_mesh_barrier_agreement_scoping() {
        // 1. Non-GLC SMEM-tainted branches: barrier-free branch + barrier branch + barrier-free loop
        //    + barrier loop + early return before barrier.
        let code = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(128 | (128 << 12))),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            // Non-GLC SMEM loads can observe concurrent CPU/async-compute writes between halves -> tainted!
            enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 4), ("SBASE", 0), ("OFFSET", 0)], None),
            enc("S_LOAD_DWORD", "ENC_SMEM", &[("SDATA", 7), ("SBASE", 0), ("OFFSET", 4)], None),
            // Barrier-free branch on tainted s4 (must NOT agree).
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 261)], None),
            // Barrier-free loop (must NOT agree).
            enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
            enc("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 6), ("SSRC1", 132)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (-3i16 as u16) as u64)], None),
            // Early return on tainted s4 before a later barrier (MUST agree!).
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 130)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 13)], None),
            // Barrier-enclosing branch on tainted s4 (MUST agree).
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 129)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)], None),
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC1", 191), ("SRC0", 261)], None),
            // Barrier-containing loop whose bound depends on tainted s7 (MUST agree on latch).
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC1", 191), ("SRC0", 261)], None),
            enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 8), ("SSRC0", 8), ("SSRC1", 129)], None),
            enc("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 8), ("SSRC1", 7)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (-5i16 as u16) as u64)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 15), ("VSRC0", 5), ("VSRC1", 1), ("VSRC2", 5), ("VSRC3", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 1), ("DONE", 1)], None),
            // Target of early return (S_ENDPGM):
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let ms = MsInterface { threads: 128, max_vertices: 128, max_primitives: 128, outputs: vec![] };
        let (k, stats) = translate_with_stats(&code, default_opts(), &ms, &[], None).unwrap();
        assert_eq!(stats.total_branches, 5, "expected 5 cond branches: {stats:?}");
        assert_eq!(stats.total_loops, 2, "expected 2 loops: {stats:?}");
        assert_eq!(stats.agreed_branches, 3, "only tainted early-return + barrier-branch + barrier-loop latch must agree: {stats:?}");
        assert_eq!(stats.agreed_loop_branches, 1, "only tainted barrier-loop latch agrees: {stats:?}");
        assert_eq!(stats.agreed_loop_caps, 0, "unique-exit barrier-free loop cap needs no agree: {stats:?}");
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k.dxil).unwrap();
        }

        // 1b. Exchanged V_CMP -> S_AND_SAVEEXEC -> S_CBRANCH_EXECZ and V_READFIRSTLANE_B32
        //     already yield bit-identical scalar values across halves -> ZERO agree_cond even when guarding a barrier!
        let uniform_bar = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(128 | (128 << 12))),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            enc("V_CMP_EQ_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 5)], None),
            enc("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", 106)], None),
            enc("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),
            enc("V_READFIRSTLANE_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 261)], None),
            enc("S_MOV_B64", "ENC_SOP1", &[("SDST", 126), ("SSRC0", 10)], None),
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 12), ("SSRC1", 128)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 2)], None),
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 0), ("SRC1", 191), ("SRC0", 261)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 15), ("VSRC0", 5), ("VSRC1", 1), ("VSRC2", 5), ("VSRC3", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 1), ("DONE", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let (ku, su) = translate_with_stats(&uniform_bar, default_opts(), &ms, &[], None).unwrap();
        assert_eq!(su.total_branches, 2);
        assert_eq!(su.agreed_branches, 2, "conservative agree_cond guards every barrier-reaching branch: {su:?}");
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&ku.dxil).unwrap();
        }

        // 2. Completely barrier-free shader with branch + loop + local ENC_VOPC V_CMP/V_CNDMASK + dead S_BARRIER:
        //    ZERO intrinsic barriers, ZERO agree_cond, and ZERO xcl_xs!
        let bar_free = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(128 | (128 << 12))),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            enc("S_BARRIER", "ENC_SOPP", &[], None),
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", 1)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", 261)], None),
            // Loop with local ENC_VOPC compare (implicit VCC -> V_CNDMASK_B32): must NOT count as a barrier!
            enc("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 261), ("VSRC1", 1)], None),
            enc("V_CNDMASK_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 261), ("VSRC1", 1)], None),
            enc("S_ADD_U32", "ENC_SOP2", &[("SDST", 6), ("SSRC0", 6), ("SSRC1", 129)], None),
            enc("S_CMP_LT_U32", "ENC_SOPC", &[("SSRC0", 6), ("SSRC1", 132)], None),
            enc("S_CBRANCH_SCC1", "ENC_SOPP", &[("SIMM16", (-5i16 as u16) as u64)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 15), ("VSRC0", 5), ("VSRC1", 1), ("VSRC2", 5), ("VSRC3", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 1), ("DONE", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let (k2, stats2) = translate_with_stats(&bar_free, default_opts(), &ms, &[], None).unwrap();
        assert_eq!(stats2.intrinsic_barrier_blocks, 0);
        assert_eq!(stats2.agreed_branches, 0);
        assert_eq!(stats2.agreed_loop_caps, 0);
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k2.dxil).unwrap();
            let dis2 = super::super::validate::disassemble(&k2.dxil).unwrap();
            assert!(!dis2.contains("@xcl_xs"), "barrier-free shader should not allocate xcl_xs:\n{dis2}");
            assert_eq!(dis2.matches("call void @dx.op.barrier(").count(), 2, "only entry init + wave latch barriers:\n{dis2}");
        }
    }

    #[test]
    fn direct_dxil_native_mesh_ps_pruning_tgsm_budget_and_screens() {
        let (code, mut ms) = basic_fixture();
        let elem = |index| SigElement {
            name: "TEXCOORD".into(),
            index,
            system_value: 0,
            component_type: 3,
            register: index + 1,
            mask: 15,
            rw_mask: 15,
            stream: 0,
        };
        // 13 float4 outputs exceeded the old shared export budget.
        ms.outputs = (0..13).map(elem).collect();
        translate(&code, default_opts(), &ms, &[], None).unwrap();

        // Linked TEXCOORD1 needs 2 * (4 position + 4 parameter + 1 index) private words.
        let ps_in = [elem(1)];
        let k_pruned = translate(&code, default_opts(), &ms, &[], Some(&ps_in)).unwrap();
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k_pruned.dxil).unwrap();
            let dis = super::super::validate::disassemble(&k_pruned.dxil).unwrap();
            assert!(dis.contains("[18 x i32]"), "expected private staging for 1 PS input:\n{dis}");
        }

        // 24 float2 outputs exceed 32 KiB when expanded to float4. Use high and
        // low source channels and check that the emitted semantics are all two-wide.
        ms.outputs = (0..24)
            .map(|i| SigElement { mask: if i % 2 == 0 { 3 } else { 12 }, ..elem(i) })
            .collect();
        ms.outputs[2].name = "COLOR".into();
        let packed = translate(&code, default_opts(), &ms, &[], None).unwrap();
        let outputs = crate::gpu::dxbc::signature(&packed.dxil, "OSG1").unwrap();
        assert_eq!(outputs.iter().filter(|e| e.system_value == 0 && e.mask.count_ones() == 2).count(), 24);

        // COLOR2 and TEXCOORD3 share a row. The already-interned TEXCOORD name
        // precedes COLOR in OSG1 even though COLOR occupies the lower columns.
        let row = outputs.iter().find(|e| e.name == "COLOR").unwrap().register;
        assert_eq!(outputs.iter().filter(|e| e.register == row).map(|e| e.index).collect::<Vec<_>>(), [3, 2]);

        // A linked PS still declares four components per arbitrary input.
        ms.outputs.truncate(15);
        let prim_in = SigElement {
            name: "SV_PrimitiveID".into(),
            index: 0,
            system_value: 7,
            component_type: 1,
            register: 16,
            mask: 1,
            rw_mask: 1,
            stream: 0,
        };
        let mut ps15_prim: Vec<SigElement> = ms.outputs.clone();
        ps15_prim.push(prim_in.clone());
        assert!(translate(&code, default_opts(), &ms, &[], Some(&ps15_prim)).err().unwrap().contains("budget"));
        let mut ps14_prim: Vec<SigElement> = ms.outputs[..14].to_vec();
        ps14_prim.push(prim_in);
        let k_packed14_prim = translate(&code, default_opts(), &ms, &[], Some(&ps14_prim)).unwrap();
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k_packed14_prim.dxil).unwrap();
            let dis = super::super::validate::disassemble(&k_packed14_prim.dxil).unwrap();
            assert!(dis.contains("SV_PrimitiveID"), "14-output + SV_PrimitiveID PS emits SV_PrimitiveID:\n{dis}");
        }

        // A full-width unlinked signature below the output limit.
        ms.outputs = (0..12).map(elem).collect();
        let k12 = translate(&code, default_opts(), &ms, &[], None).unwrap();
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k12.dxil).unwrap();
        }

        // Screen rejections: LDS, global store, global atomic, missing S_ENDPGM, 2 allocs, bad shape.
        ms.outputs.clear();
        let lds = enc("DS_WRITE_B32", "ENC_DS", &[("ADDR", 5), ("DATA0", 5)], None);
        assert!(translate(&[lds, code.clone()].concat(), default_opts(), &ms, &[], None).err().unwrap().contains("zero LDS"));
        let store = enc("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 5), ("DATA", 5), ("SADDR", 125)], None);
        assert!(translate(&[store, code.clone()].concat(), default_opts(), &ms, &[], None).err().unwrap().contains("no memory writes"));
        let atomic = enc("GLOBAL_ATOMIC_ADD", "ENC_FLAT_GLBL", &[("ADDR", 5), ("DATA", 5), ("SADDR", 125)], None);
        assert!(translate(&[atomic, code.clone()].concat(), default_opts(), &ms, &[], None).err().unwrap().contains("no memory writes"));
        assert!(translate(&code[..code.len() - 4], default_opts(), &ms, &[], None).err().unwrap().contains("S_ENDPGM"));
        let extra = enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None);
        assert!(translate(&[extra, code.clone()].concat(), default_opts(), &ms, &[], None).err().unwrap().contains("one allocation"));
        assert!(translate(&code, default_opts(), &MsInterface { threads: 32, ..ms }, &[], None).is_err());
    }

    #[test]
    fn direct_dxil_native_mesh_packed_ps_fits_budget_and_links_isg1() {
        use super::super::kernel::{translate_pixel, translate_pixel_packed};
        use crate::gpu::dxbc;
        use crate::gpu::recomp::PsInterface;
        let (ms_code, mut ms) = basic_fixture();
        let el = |name: &str, index: u32, ct: u32, reg: u32, mask: u8| SigElement {
            name: name.into(),
            index,
            system_value: 0,
            component_type: ct,
            register: reg,
            mask,
            rw_mask: mask,
            stream: 0,
        };
        // 19 user elements packed into 13 console registers (20-row unpacked -> 14-row packed):
        // includes .xy/.zw pairs, .xyz/.w pairs, ct=1 (U32), ct=6 (F16), and nointerpolation.
        let ps_inputs = vec![
            SigElement { name: "SV_Position".into(), index: 0, system_value: 1, component_type: 3, register: 0, mask: 0xF, rw_mask: 0xF, stream: 0 },
            el("COLOR", 0, 6, 1, 0xF),
            el("COLOR", 1, 6, 2, 0xF),
            el("COLOR", 3, 1, 3, 0x1),
            el("TEXCOORD", 20, 1, 3, 0x2),
            el("TEXCOORD", 0, 3, 4, 0xF),
            el("TEXCOORD", 1, 3, 5, 0x3),
            el("TEXCOORD", 2, 3, 5, 0xC),
            el("TEXCOORD", 3, 3, 6, 0x7),
            el("TEXCOORD", 7, 3, 6, 0x8),
            el("TEXCOORD", 4, 3, 7, 0x7),
            el("TEXCOORD", 8, 3, 7, 0x8),
            el("TEXCOORD", 5, 3, 8, 0x7),
            el("TEXCOORD", 14, 3, 8, 0x8),
            el("TEXCOORD", 6, 3, 9, 0xF),
            el("TEXCOORD", 10, 3, 10, 0x7),
            el("TEXCOORD", 22, 3, 10, 0x8),
            el("TEXCOORD", 11, 3, 11, 0xF),
            el("TEXCOORD", 12, 3, 12, 0xF),
            el("TEXCOORD", 19, 3, 13, 0xF),
        ];
        ms.outputs = ps_inputs.clone();

        // Unpacked (20 rows * 16 * 128 = 40,960 B > 32 KiB) must reject for output budget.
        assert!(
            translate_with_packing(&ms_code, default_opts(), &ms, &[], Some(&ps_inputs), false)
                .err()
                .unwrap()
                .contains("budget")
        );

        // Packed (SV_Position + 13 console regs = 28,672 B <= 32 KiB) must succeed!
        let kms = translate(&ms_code, default_opts(), &ms, &[], Some(&ps_inputs)).expect("packed native MS");

        // Build paired PS reading channels from .zw (attr 4 chan 2), .w (attr 5 chan 3), and flat reg 2 (attr 1).
        let ps_code = [
            enc("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 2), ("ATTR", 1), ("ATTRCHAN", 0)], None),
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 4), ("ATTRCHAN", 2)], None),
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 5), ("ATTRCHAN", 3)], None),
            enc("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", 2), ("ATTRCHAN", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let psi = PsInterface {
            inputs: ps_inputs.clone(),
            outputs: vec![SigElement { name: "SV_Target".into(), index: 0, system_value: 64, component_type: 3, register: 0, mask: 0xF, rw_mask: 0xF, stream: 0 }],
            input_ena: 0x1302, // includes SV_IsFrontFace
            attrs: None,
        };
        let kps = translate_pixel_packed(&ps_code, KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, &psi).expect("packed PS");

        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&kms.dxil).expect("validate packed native MS");
            super::super::validate::validate(&kps.dxil).expect("validate packed PS");
        }

        // Exact D3D12 OSG1 <-> ISG1 linkage verification: every user PS input must match MS output
        // in register, mask, semantic name/index, and component type.
        let (_, ms_osg) = dxbc::signatures(&kms.dxil);
        let (ps_isg, _) = dxbc::signatures(&kps.dxil);
        let user_ps: Vec<_> = ps_isg.iter().filter(|e| e.system_value == 0).collect();
        assert_eq!(user_ps.len(), 19);
        for pe in &user_ps {
            let mo = ms_osg
                .iter()
                .find(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&pe.name) && o.index == pe.index)
                .unwrap_or_else(|| panic!("MS OSG1 missing {}{}", pe.name, pe.index));
            assert_eq!(mo.register, pe.register, "register mismatch on {}{}", pe.name, pe.index);
            assert_eq!(mo.mask & pe.mask, pe.mask, "mask mismatch on {}{}: ms={:#x} ps={:#x}", pe.name, pe.index, mo.mask, pe.mask);
            assert_eq!(mo.component_type, pe.component_type, "component_type mismatch on {}{}", pe.name, pe.index);
        }

        // Unpacked mode (e.g. PS without shared registers or HLSL PS fallback) must match standard translate_pixel bit-for-bit.
        let simple_inputs = vec![
            SigElement { name: "SV_Position".into(), index: 0, system_value: 1, component_type: 3, register: 0, mask: 0xF, rw_mask: 0xF, stream: 0 },
            el("COLOR", 0, 3, 1, 0x7),
            el("TEXCOORD", 0, 3, 2, 0x3),
        ];
        ms.outputs = simple_inputs.clone();
        let simple_psi = PsInterface { inputs: simple_inputs.clone(), ..psi };
        let simple_ps_code = [
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let kms_u = translate(&ms_code, default_opts(), &ms, &[], Some(&simple_inputs)).expect("simple native MS");
        let kps_u = translate_pixel(&simple_ps_code, KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }, &simple_psi).expect("simple PS");
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&kms_u.dxil).expect("validate simple native MS");
            super::super::validate::validate(&kps_u.dxil).expect("validate simple PS");
        }
        let (_, ms_osg_u) = dxbc::signatures(&kms_u.dxil);
        let (ps_isg_u, _) = dxbc::signatures(&kps_u.dxil);
        for pe in ps_isg_u.iter().filter(|e| e.system_value == 0) {
            let mo = ms_osg_u.iter().find(|o| o.system_value == 0 && o.name.eq_ignore_ascii_case(&pe.name) && o.index == pe.index).unwrap();
            assert_eq!((mo.register, mo.mask, mo.component_type), (pe.register, pe.mask, pe.component_type));
        }
    }

    #[test]
    fn gpu_direct_dxil_native_mesh_wave64_matches_two_pass() {
        use super::super::kernel::{translate_mesh, translate_pixel, translate_pixel_packed};
        use crate::gpu::recomp::{emit::mesh_passthrough_for, PsInterface};
        if runner::adapter().is_err() || runner::mesh_shaders_supported() != Ok(true) || dxc::location().is_err() {
            return runner::skip_test("mesh shaders and DXC required");
        }
        if runner::wave64_supported() == Ok(true) || runner::wave32_supported() != Ok(true) {
            return runner::skip_test("split wave64 native mesh fixture requires a wave32-only adapter");
        }
        // 128-thread Wave64 mesh shader (2 sequential waves):
        // - Cross-half V_READLANE_B32 from lane 63 inside a conditional branch (exercises Partner::Barrier + agree_cond)
        // - Reads 3 vertex positions from mem via s16..s19 indexed by linear v5
        // - Exports shared-register PARAM0: TEXCOORD0 (.xy) + TEXCOORD1 (.zw)
        let f = |x: f32| x.to_bits();
        let ms_code = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some((1 << 12) | 3)),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            // Conditional branch guarding a cross-half read from lane 63 (s3 wave_id == 0 -> enter)
            enc("S_BFE_U32", "ENC_SOP2", &[("SDST", 4), ("SSRC0", 3), ("SSRC1", 255)], Some(0x40018)),
            enc("S_CMP_EQ_U32", "ENC_SOPC", &[("SSRC0", 4), ("SSRC1", 128)], None),
            enc("S_CBRANCH_SCC0", "ENC_SOPP", &[("SIMM16", 4)], None),
            // Lane 63 computes 0.75f; lane 0..63 read it via cross-half V_READLANE_B32 (Partner::Barrier)
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some(f(0.75))),
            enc("V_READLANE_B32", "ENC_VOP3", &[("VDST", 5), ("SRC1", 191), ("SRC0", 256 + 14)], None),
            // Load position from mem[0x100 + v5 * 16]
            enc("BUFFER_LOAD_DWORDX4", "ENC_MUBUF", &[("VDATA", 10), ("VADDR", 5), ("SRSRC", 4), ("SOFFSET", 128), ("IDXEN", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 15), ("VSRC0", 10), ("VSRC1", 11), ("VSRC2", 12), ("VSRC3", 13)], None),
            // PARAM0 (reg 1): .xy = (0.25, 0.5), .zw = (s5 = 0.75, 1.0)
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 16), ("SRC0", 255)], Some(f(0.25))),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 17), ("SRC0", 255)], Some(f(0.5))),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 18), ("SRC0", 5)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 19), ("SRC0", 255)], Some(f(1.0))),
            enc("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 15), ("VSRC0", 16), ("VSRC1", 17), ("VSRC2", 18), ("VSRC3", 19)], None),
            enc("V_MOV_B32", "ENC_VOP1", &[("VDST", 21), ("SRC0", 255)], Some((1 << 10) | (2 << 20))),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 21), ("DONE", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let el = |name: &str, index: u32, reg: u32, mask: u8| SigElement {
            name: name.into(),
            index,
            system_value: 0,
            component_type: 3,
            register: reg,
            mask,
            rw_mask: mask,
            stream: 0,
        };
        let sigs = vec![
            SigElement { name: "SV_Position".into(), index: 0, system_value: 1, component_type: 3, register: 0, mask: 0xF, rw_mask: 0xF, stream: 0 },
            el("TEXCOORD", 0, 1, 0x3),
            el("TEXCOORD", 1, 1, 0xC),
        ];
        let ms = MsInterface { threads: 128, max_vertices: 128, max_primitives: 128, outputs: sigs.clone() };
        let psi = PsInterface {
            inputs: sigs.clone(),
            outputs: vec![SigElement { name: "SV_Target".into(), index: 0, system_value: 64, component_type: 3, register: 0, mask: 0xF, rw_mask: 0xF, stream: 0 }],
            input_ena: 0x0002,
            attrs: None,
        };
        let ps_code = [
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 1)], None),
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 2)], None),
            enc("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 3)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();

        let ko_ms = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let ko_ps = KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 };
        let native_ms = translate_with_packing(&ms_code, ko_ms, &ms, &[], Some(&sigs), true).expect("native wave64 MS");
        let packed_ps = translate_pixel_packed(&ps_code, ko_ps, &psi).expect("packed PS");

        let two_pass_cs = translate_mesh(&ms_code, ko_ms, &ms).expect("two-pass CS");
        let passthrough = dxc::compile(&mesh_passthrough_for(&ms, Some(&sigs)), "main", "ms_6_6", &[]).expect("passthrough MS");
        let unpacked_ps = translate_pixel(&ps_code, ko_ps, &psi).expect("unpacked PS");

        let mut sgprs = vec![0u32; 128];
        sgprs[16..20].copy_from_slice(&[0x100, 16 << 16, 3, 0]);
        let mut mem = vec![0u32; 256];
        for (i, (x, y)) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0)].into_iter().enumerate() {
            mem[64 + i * 4..68 + i * 4].copy_from_slice(&[f(x), f(y), f(0.0), f(1.0)]);
        }

        let (expected, _) = runner::mesh_draw(&two_pass_cs.dxil, &passthrough, &unpacked_ps.dxil, 1, ms.record_dwords(), &sgprs, &mem, 16, [0.0; 4]).unwrap();
        assert!(expected.contains(&[0.25, 0.5, 0.75, 1.0]), "two-pass baseline missed expected triangle color");
        let actual = runner::mesh_draw_native(&native_ms.dxil, &packed_ps.dxil, 1, &sgprs, &mem, 16).unwrap();
        assert_eq!(actual, expected, "direct-DXIL Wave64 native MS + packed PS diverged from two-pass");
    }

    #[test]
    fn direct_dxil_native_mesh_heap_windows_rodata_and_bpermute() {
        let code = [
            enc("S_MOV_B32", "ENC_SOP1", &[("SDST", 124), ("SSRC0", 255)], Some(128 | (128 << 12))),
            enc("S_SENDMSG", "ENC_SOPP", &[("SIMM16", 9)], None),
            enc("DS_BPERMUTE_B32", "ENC_DS", &[("VDST", 1), ("ADDR", 5), ("DATA0", 5)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 15), ("VSRC0", 1), ("VSRC1", 1), ("VSRC2", 1), ("VSRC3", 1)], None),
            enc("EXP", "ENC_EXP", &[("TGT", 20), ("EN", 1), ("VSRC0", 1), ("DONE", 1)], None),
            enc("S_ENDPGM", "ENC_SOPP", &[], None),
        ]
        .concat();
        let ms = MsInterface {
            threads: 128,
            max_vertices: 128,
            max_primitives: 128,
            outputs: vec![SigElement {
                name: "SV_ClipDistance".into(),
                index: 0,
                system_value: 2,
                component_type: 3,
                register: 1,
                mask: 3,
                rw_mask: 3,
                stream: 0,
            }],
        };
        let o = KernelOptions { wave64: true, split: true, mem_windows: 16 | HEAP_WINDOWS, sampler_base: 3 };
        let k = translate(&code, o, &ms, &[(0, vec![0x1234_5678])], None).unwrap();
        if dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9)) {
            super::super::validate::validate(&k.dxil).unwrap();
            let dis = super::super::validate::disassemble(&k.dxil).unwrap();
            assert!(dis.contains("@xcl_xs = external addrspace(3) global [128 x i32]"), "ds_bpermute needs 128-word double-buffered xcl_xs:\n{dis}");
            assert!(!dis.contains("cmpxchg "), "no cmpxchg:\n{dis}");
        }
    }

    #[test]
    fn direct_dxil_native_mesh_pack_census() {
        use crate::gpu::{dxbc, pack};
        let Some(path) = std::env::var_os("XCL_SAMPLE_NATIVE_MS_PACK") else { return };
        let data = std::fs::read(path).unwrap();
        let mut blobs = Vec::new();
        for r in pack::scan(&data, 0) {
            let blob = pack::inflate(&data, &r).unwrap();
            if dxbc::psv(&blob).is_some_and(|p| p.kind == Some(13)) {
                blobs.push(blob);
            }
        }
        drop(data);
        let jobs: Vec<_> = blobs.iter().map(|b| (b.as_slice(), None)).collect();
        run_census(&jobs);
    }

    #[test]
    fn direct_dxil_native_mesh_history_census() {
        use crate::hle::d3d12x::gfx_records;
        let Some(path) = std::env::var_os("XCL_SAMPLE_NATIVE_MS_HISTORY") else { return };
        let mut shaders = HashMap::new();
        let mut pairs = BTreeSet::new();
        for bytes in gfx_records::read_history_payloads(std::path::Path::new(&path)).unwrap() {
            match gfx_records::decode(&bytes).unwrap() {
                gfx_records::Entry::Shader(key, blob) => { shaders.insert(key, blob); }
                gfx_records::Entry::MeshPipeline(m) => { pairs.insert(m.shaders); }
                _ => {}
            }
        }
        let inputs: HashMap<_, _> = pairs.iter().map(|p| p[1]).filter(|&p| p != 0)
            .collect::<BTreeSet<_>>().into_iter()
            .map(|p| (p, crate::gpu::dxbc::signatures(&shaders[&p]).0)).collect();
        let jobs: Vec<_> = pairs.iter().map(|[m, p]| {
            (shaders[m].as_slice(), inputs.get(p).map(Vec::as_slice))
        }).collect();
        run_census(&jobs);
    }

    fn run_census(jobs: &[(&[u8], Option<&[SigElement]>)]) {
        use crate::gpu::{recomp, xbox};
        let t0 = std::time::Instant::now();
        let passed = std::sync::atomic::AtomicUsize::new(0);
        let val_errs = std::sync::Mutex::new(Vec::<String>::new());
        let rejects = std::sync::Mutex::new(BTreeMap::<String, usize>::new());
        let all_stats = std::sync::Mutex::new(Vec::<BarrierStats>::new());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let validate_dxil = dxc::location().is_ok() && super::super::validate::validator_version().is_ok_and(|v| v >= (1, 9));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(blob, inputs)) = jobs.get(i) else { break };
                    let sh = xbox::parse(blob).unwrap();
                    let Some(f) = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)) else { continue };
                    let Some(recomp::Mode::Mesh(ms)) = recomp::interface(blob, &sh, f) else { continue };
                    let p = f.programs.first().unwrap();
                    let code = &f.data[p.offset..p.offset + p.len];
                    let o = KernelOptions { wave64: true, split: true, mem_windows: 16 | HEAP_WINDOWS, sampler_base: 0 };
                    match translate_with_stats(code, o, &ms, &f.rodata(p), inputs) {
                        Ok((k, st)) => {
                            if validate_dxil {
                                if let Err(e) = super::super::validate::validate(&k.dxil) {
                                    val_errs.lock().unwrap().push(format!("shader #{i}: {}", e.lines().next().unwrap_or(&e)));
                                    continue;
                                }
                            }
                            passed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            all_stats.lock().unwrap().push(st);
                        }
                        Err(e) if e.starts_with("direct DXIL native mesh failed validation:") => {
                            val_errs.lock().unwrap().push(format!("shader #{i}: {}", e.lines().next().unwrap_or(&e)));
                        }
                        Err(e) => {
                            let key = e.lines().next().unwrap_or(&e).to_owned();
                            *rejects.lock().unwrap().entry(key).or_default() += 1;
                        }
                    }
                });
            }
        });
        let elapsed = t0.elapsed();
        let n_pass = passed.into_inner();
        let errs = val_errs.into_inner().unwrap();
        let rej = rejects.into_inner().unwrap();
        let mut sts = all_stats.into_inner().unwrap();
        let zero_bar = sts.iter().filter(|s| s.intrinsic_barrier_blocks == 0).count();
        let zero_agree = sts.iter().filter(|s| s.agreed_branches == 0 && s.agreed_loop_caps == 0).count();
        let total_br: usize = sts.iter().map(|s| s.total_branches).sum();
        let total_agree: usize = sts.iter().map(|s| s.agreed_branches).sum();
        let total_loop_agree: usize = sts.iter().map(|s| s.agreed_loop_branches).sum();
        let total_cap_agree: usize = sts.iter().map(|s| s.agreed_loop_caps).sum();
        let total_loops: usize = sts.iter().map(|s| s.total_loops).sum();
        let total_intr: usize = sts.iter().map(|s| s.intrinsic_barriers).sum();
        let total_intr_loop: usize = sts.iter().map(|s| s.intrinsic_loop_barriers).sum();
        let total_bar = total_intr + total_agree + total_cap_agree;
        let mut tgsms: Vec<u32> = sts.iter().map(|s| s.tgsm_bytes).collect();
        tgsms.sort_unstable();
        let med_tgsm = tgsms.get(tgsms.len() / 2).copied().unwrap_or(0);
        let max_tgsm = tgsms.last().copied().unwrap_or(0);
        sts.sort_by_key(|s| s.agreed_branches);
        let med_agree = sts.get(sts.len() / 2).map_or(0, |s| s.agreed_branches);
        let max_agree = sts.last().map_or(0, |s| s.agreed_branches);
        println!(
            "direct DXIL native mesh census: passed={n_pass}/{} in {:.2}s ({:.2} ms/shader), val_errs={}, zero_bar={zero_bar}, zero_agree={zero_agree}, branches={total_br} (agreed={total_agree}, in_loop={total_loop_agree}, cap_agreed={total_cap_agree}/{total_loops}, median_agree={med_agree}, max_agree={max_agree}), intr_bar={total_intr} (in_loop={total_intr_loop}), total_bar={total_bar}, tgsm_b=(med={med_tgsm},max={max_tgsm})",
            jobs.len(),
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() * 1000.0 / jobs.len().max(1) as f64,
            errs.len(),
        );
        println!("rejects={rej:?}");
        if !errs.is_empty() {
            println!("first 10 validation errors: {:?}", &errs[..errs.len().min(10)]);
        }
        assert!(errs.is_empty(), "DXIL validation failed on {} shaders", errs.len());
        assert_eq!(n_pass + rej.values().sum::<usize>(), jobs.len(), "unaccounted shaders");
        assert!(n_pass > 0);
    }
}

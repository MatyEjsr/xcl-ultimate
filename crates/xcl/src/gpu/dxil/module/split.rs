//! Partition the optimized compute entry at CFG edges. A dispatch cannot
//! jump back to an earlier dispatch, so a strongly connected component is
//! indivisible. Each crossing edge has its own compact state layout.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{BinOp, Block, CastOp, Module, Op, TypeDef, Value};
use crate::gpu::dxil::shader::{Feature, RawUav, Shader};

#[derive(Debug)]
pub(crate) struct Edge {
    pub from: Block,
    pub to: Block,
    pub live: Vec<Value>,
}

pub(crate) struct Plan {
    pub blocks: Vec<Vec<Block>>,
    pub edges: Vec<Edge>,
}

#[derive(Clone)]
pub struct DispatchChain {
    pub pieces: Vec<Vec<u8>>,
    pub dwords_per_group: u32,
}

struct Scratch {
    uav: RawUav,
    base: Value,
    bytes_per_slot: u32,
}

/// The part of a dispatch a chain runs at once (`pso::record_dispatch_chain`): its groups in X
/// and Y, and the dispatch's group its first one is.
struct Slab {
    width: Value,
    height: Value,
    origin: [Value; 3],
}

impl Slab {
    fn new(s: &mut Shader) -> Self {
        let cb = s.cbv(0, 2, 32);
        let ty = s.m.i32();
        let [size, origin] = [0, 1].map(|row| {
            let row = s.m.i32c(row);
            s.cbuffer_load_legacy(cb, row, ty)
        });
        Self { width: size[0], height: size[1], origin: [origin[0], origin[1], origin[2]] }
    }

    /// The program's value for its copied instruction `v`: a group id is the dispatch's, not the slab's.
    fn group_id(&self, src: &Module, op: &Op, m: &mut Module, v: Value) -> Value {
        match op {
            Op::Call(f, args) if src.funcs[*f as usize].name.starts_with("dx.op.groupId") => match args.get(1).and_then(|&a| src.const_u64(a)) {
                Some(axis @ 0..=2) => m.bin(BinOp::Add, v, self.origin[axis as usize]),
                _ => v,
            },
            _ => v,
        }
    }
}

impl Scratch {
    fn new(s: &mut Shader, slab: &Slab, stride: u32, threads: u32, lane: Value) -> Self {
        let uav = s.raw_uav(0, 2);
        let (width, height) = (slab.width, slab.height);
        let [x, y, z] = [0, 1, 2].map(|axis| s.group_id(axis));
        let row = s.m.bin(BinOp::Mul, z, height);
        let row = s.m.bin(BinOp::Add, row, y);
        let first = s.m.bin(BinOp::Mul, row, width);
        let group = s.m.bin(BinOp::Add, first, x);
        // Give consecutive logical lanes consecutive words for a slot, including
        // the continuation tag in slot zero. A workgroup owns all its slots.
        let group_words = s.m.i32c(stride * threads);
        let first = s.m.bin(BinOp::Mul, group, group_words);
        let index = s.m.bin(BinOp::Add, first, lane);
        let four = s.m.i32c(4);
        Self { uav, base: s.m.bin(BinOp::Mul, index, four), bytes_per_slot: threads * 4 }
    }

    /// Every logical thread participates, including threads whose guest path
    /// skipped this piece. Exactly one thread owns each shared word.
    fn transfer_shared(&self, s: &mut Shader, lane: Value, lanes: u32, arrays: &[(Value, u32, u32)], restore: bool) {
        use crate::gpu::dxil::ops::barrier::GROUP_SYNC;
        if !restore { s.barrier(GROUP_SYNC); }
        for &(global, count, slot) in arrays {
            for page in 0..count.div_ceil(lanes) {
                let remaining = count - page * lanes;
                let mut join = None;
                if remaining < lanes {
                    let n = s.m.i32c(remaining);
                    let active = s.m.cmp(super::Pred::ULt, lane, n);
                    let body = s.m.new_block();
                    let next = s.m.new_block();
                    s.m.cond_br(active, body, next);
                    s.m.set_block(body);
                    join = Some(next);
                }
                let zero = s.m.i32c(0);
                let base = s.m.i32c(page * lanes);
                let index = s.m.bin(BinOp::Add, base, lane);
                let ptr = s.m.gep(global, &[zero, index]);
                let addr = self.at(&mut s.m, slot + page);
                if restore {
                    let v = s.raw_load(self.uav, addr, 1)[0];
                    s.m.store(ptr, v, 4);
                } else {
                    let v = s.m.load(ptr, 4);
                    s.raw_store(self.uav, addr, &[v]);
                }
                if let Some(next) = join {
                    s.m.br(next);
                    s.m.set_block(next);
                }
            }
        }
        if restore { s.barrier(GROUP_SYNC); }
    }

    fn at(&self, m: &mut Module, slot: u32) -> Value {
        let offset = m.i32c(slot * self.bytes_per_slot);
        m.bin(BinOp::Add, self.base, offset)
    }
}

impl Shader {
    /// Whether the entry is larger than one piece of a dispatch chain (`limit` instructions):
    /// what `split_compute` cuts.
    pub(crate) fn larger_than_a_piece(&self, limit: usize) -> bool {
        self.m.blocks.iter().map(|b| self.m.dispatch_block_cost(b)).sum::<usize>() > limit
    }

    /// Partition a full-wave compute entry into a dispatch chain. Single-wave
    /// native wave32 groups identify continuations by `WaveGetLaneIndex()`,
    /// 1-D multi-wave native wave32 groups by `FlattenedThreadIdInGroup()`, and
    /// 2-D/3-D multi-wave or split-wave64 groups by replaying their `tid` prefix.
    pub(crate) fn split_compute(&self, threads: [u32; 3], split_tid: Option<Value>, limit: usize) -> Option<DispatchChain> {
        let total = threads[0].checked_mul(threads[1])?.checked_mul(threads[2])?;
        if total == 0 {
            return None;
        }
        // The guest LDS (with the split form's exchange words at its top) is
        // saved and restored at each cut, and the plan cuts it only where the
        // whole group passes.
        let lds = self.m.globals.iter().position(|g| g.name == "xcl_lds");
        if lds.is_some() && split_tid.is_none() && total != 32 { return None; }
        let has_xs = split_tid.is_some() && self.m.globals.iter().any(|g| g.name == "xcl_xs");
        let has_xc = split_tid.is_some() && self.m.globals.iter().any(|g| g.name == "xcl_xc");
        let uses_spin = split_tid.is_some() && (has_xc || self.m.has_spin_exchange);
        let multi = split_tid.is_some() && total > 64 && (has_xs || lds.is_some());
        // The early-exit-safe barrier of several hardware waves (`Lw::safe_barrier_sync`) polls
        // groupshared words: its live-wave count and arrival state are saved and restored at
        // each cut like the LDS. Its group syncs are in `Block(0)`. Pieces run in the order of
        // the program's flow and keep a loop whole, so a wave polling in a piece waits only
        // for waves that arrive at that barrier in that piece or have already arrived.
        let bar = self.m.globals.iter().position(|g| g.name == "xcl_bar");
        if self.m.globals.iter().any(|g| !g.constant && g.name != "xcl_lds" && g.name != "xcl_bar"
            && !(split_tid.is_some() && matches!(g.name.as_str(), "xcl_xw" | "xcl_xs" | "xcl_wt" | "xcl_xc")))
        {
            return None;
        }
        if !self.larger_than_a_piece(limit) { return None; }
        let mut prefix = Vec::new();
        if let Some(tid) = split_tid {
            let end = self.m.blocks[0].iter().position(|&i| Value::Inst(i) == tid)?;
            prefix.extend_from_slice(&self.m.blocks[0][..=end]);
        }
        let mut consumed = HashSet::new();
        for &i in self.m.blocks.iter().flatten() {
            self.m.insts[i as usize].op.for_each_operand(|v| { consumed.insert(v); });
        }
        let root_is = |v, name| self.m.global_root(v).is_some_and(|g| self.m.globals[g].name == name);
        let mut reads = HashSet::new();
        for (b, block) in self.m.blocks.iter().enumerate() {
            // In a single split console wave each inter-half exchange begins
            // with TGSM stores, one rendezvous, peer loads and a rendezvous.
            // A block ending anywhere inside that sequence cannot be a cut.
            let mut exchange = 0;
            for &i in block {
                if b == 0 && prefix.contains(&i) { continue; }
                match &self.m.insts[i as usize].op {
                    Op::Load(p, _) | Op::Store(p, _, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _)
                        if bar.is_some() && root_is(*p, "xcl_bar") => {}
                    // The helper polls the LDS in a loop, even when the caller is acyclic.
                    Op::Call(f, args) if multi && self.m.funcs[*f as usize].name == super::BARRIER_ARRIVE
                        && root_is(args[0], "xcl_lds") => return None,
                    Op::Store(p, _, _) if lds.is_some() && root_is(*p, "xcl_lds") => {}
                    Op::Load(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) if lds.is_some() && root_is(*p, "xcl_lds") => {
                        reads.insert(Block(b as u32));
                    }
                    Op::Call(f, args) if lds.is_some() && self.m.funcs[*f as usize].name == "dx.op.barrier"
                        && self.m.const_u64(args[1]) == Some(crate::gpu::dxil::ops::barrier::GROUP_SYNC as u64) => {}
                    // the safe barrier's fences, and the group syncs of its set-up
                    Op::Call(f, args) if bar.is_some() && (uses_spin || !has_xs)
                        && self.m.funcs[*f as usize].name == "dx.op.barrier"
                        && matches!(self.m.const_u64(args[1]), Some(m) if m == crate::gpu::dxil::ops::barrier::TGSM_FENCE as u64
                            || (b == 0 && m == crate::gpu::dxil::ops::barrier::GROUP_SYNC as u64)) => {}
                    // (`Or`: a half that leaves marks its counter, `Lw::pair_exit`)
                    Op::AtomicRmw(super::RmwOp::Add | super::RmwOp::Or, p, _) | Op::CmpXchg(p, _, _) if uses_spin && root_is(*p, "xcl_xc") => {}
                    Op::Load(p, _) | Op::Store(p, _, _) if uses_spin && root_is(*p, "xcl_xs") => {}
                    Op::Alloca(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return None,
                    Op::Store(..) if has_xs && !uses_spin && exchange <= 1 => exchange = 1,
                    Op::Load(p, _) if self.m.global_root(*p).is_some_and(|g| self.m.globals[g].constant) => {}
                    Op::Load(..) if has_xs && !uses_spin && matches!(exchange, 2 | 3) => exchange = 3,
                    Op::Load(..) | Op::Store(..) => return None,
                    Op::Call(f, args) if has_xs && !uses_spin && self.m.funcs[*f as usize].name == "dx.op.barrier"
                            && self.m.const_u64(args[1]) == Some(crate::gpu::dxil::ops::barrier::GROUP_SYNC as u64) => {
                        exchange = match exchange { 1 => 2, 3 => 0, _ => return None };
                    }
                    // Copy the ADD at its original site. Its returned i32 uses the
                    // same continuation slots as other scalars if live at a cut.
                    Op::Call(f, args) if self.m.funcs[*f as usize].name == "dx.op.atomicBinOp.i32"
                        && self.m.const_u64(args[2]) == Some(0) => {}
                    // Sub-dword stores use interlocked AND/OR. They return an
                    // old word that nobody observes; every write stays in place.
                    Op::Call(f, args) if self.m.funcs[*f as usize].name == "dx.op.atomicBinOp.i32"
                        && matches!(self.m.const_u64(args[2]), Some(1 | 2))
                        && !consumed.contains(&Value::Inst(i)) => {}
                    Op::Call(f, _) if ["dx.op.barrier", "dx.op.atomic"].iter().any(|p| self.m.funcs[*f as usize].name.starts_with(p)) => return None,
                    _ => {}
                }
            }
            if exchange != 0 { return None; }
        }
        // One console wave follows the guest's scalar control flow: its threads
        // diverge only in guarded per-lane accesses, which hold no barrier or
        // return, so any cut keeps its guest barriers paired. Several waves
        // can branch apart and return apart, so they are cut only where the
        // whole group passes. A loop that reads the LDS (a load or an atomic)
        // may poll it until another wave writes past a cut, so such a loop
        // keeps the program whole.
        let plan = self.m.dispatch_plan(limit, lds.filter(|_| multi).map(|_| &reads))?;
        // Slot zero is the tag. Transported SSA values reuse slots across
        // non-overlapping piece lifetimes (`end < start`), so an outgoing store
        // can never overwrite a value restored by the same piece.
        let mut stride = 1u32;
        let mut slots = BTreeMap::new();
        for value in plan.edges.iter().flat_map(|e| e.live.iter().copied()).collect::<BTreeSet<_>>() {
            let words = self.m.transport_words(value)?;
            if words != 0 {
                slots.insert(value, stride);
                stride = stride.checked_add(words)?;
            }
        }
        (stride, slots) = self.m.reuse_piece_slots(&plan, &slots)?;
        let mut shared = Vec::new();
        if uses_spin {
            for (i, g) in self.m.globals.iter().enumerate().filter(|(_, g)| matches!(g.name.as_str(), "xcl_xc" | "xcl_xs")) {
                let TypeDef::Array(n, _) = self.m.types[g.ty.0 as usize] else { return None };
                shared.push((Value::Global(i as u32), u32::try_from(n).ok()?, stride));
                stride = stride.checked_add(u32::try_from(n).ok()?.div_ceil(total))?;
            }
        }
        for g in [lds, bar].into_iter().flatten() {
            let TypeDef::Array(n, _) = self.m.types[self.m.globals[g].ty.0 as usize] else { return None };
            shared.push((Value::Global(g as u32), u32::try_from(n).ok()?, stride));
            stride = stride.checked_add(u32::try_from(n).ok()?.div_ceil(total))?;
        }
        stride.checked_mul(total)?.checked_mul(4)?;
        let pieces = (0..plan.blocks.len()).map(|i| self.make_piece(&plan, i, stride, &slots, threads, total, &prefix, &shared)).collect::<Option<Vec<_>>>()?;
        Some(DispatchChain { pieces, dwords_per_group: stride.checked_mul(total)? })
    }

    fn make_piece(&self, plan: &Plan, stage: usize, stride: u32, slots: &BTreeMap<Value, u32>, threads: [u32; 3], total: u32, prefix: &[u32], shared: &[(Value, u32, u32)]) -> Option<Vec<u8>> {
        let src = &self.m;
        let mut dst = self.dispatch_piece();
        let mut values = HashMap::new();
        let slab = Slab::new(&mut dst);
        for &id in prefix {
            let def = &src.insts[id as usize];
            let mut op = def.op.clone();
            op.map_operands(|v| *values.get(&v).unwrap_or(&v));
            let v = dst.m.push(op, def.ty);
            values.insert(Value::Inst(id), slab.group_id(src, &def.op, &mut dst.m, v));
        }
        let lane = prefix
            .last()
            .map(|&i| values[&Value::Inst(i)])
            .unwrap_or_else(|| if total == 32 { dst.wave_lane_index() } else { dst.flattened_thread_id_in_group() });
        let scratch = Scratch::new(&mut dst, &slab, stride, total, lane);
        if stage > 0 && !shared.is_empty() {
            // The split form's lane counter is in the LDS: every wave takes
            // its lanes before any restore overwrites it.
            if !prefix.is_empty() && shared.iter().any(|&(g, ..)| src.global_root(g).is_some_and(|g| src.globals[g].name == "xcl_lds")) {
                dst.barrier(crate::gpu::dxil::ops::barrier::GROUP_SYNC);
            }
            scratch.transfer_shared(&mut dst, lane, total, shared, true);
        }
        let dispatch_entry = dst.m.current_block();
        let local: HashMap<_, _> = plan.blocks[stage].iter().map(|&b| (b, dst.m.new_block())).collect();
        let mut hops = HashMap::new();
        let mut exits = HashMap::new();
        let mut cases = Vec::new();
        let mut deferred = BTreeMap::new();
        let mut incoming = BTreeSet::new();
        let done = dst.m.new_block();
        let selector = if stage != 0 { Some(dst.raw_load(scratch.uav, scratch.base, 1)[0]) } else { None };
        for (index, edge) in plan.edges.iter().enumerate() {
            let tag = dst.m.i32c(index as u32 + 1);
            if local.contains_key(&edge.from) {
                exits.insert((edge.from, edge.to), (dst.m.new_block(), tag));
            }
            if let Some(&target) = local.get(&edge.to) {
                incoming.extend(edge.live.iter().copied());
                let hop = dst.m.new_block();
                dst.m.set_block(hop);
                dst.m.br(target);
                cases.push((tag, hop));
                hops.insert((edge.from, edge.to), hop);
            }
        }
        dst.m.set_block(dispatch_entry);
        if let Some(sel) = selector {
            for v in incoming {
                if values.contains_key(&v) { continue; }
                if slots.contains_key(&v) {
                    let id = dst.m.detached_phi(src.insts[inst(v)?].ty);
                    deferred.insert(id, v);
                    values.insert(v, id);
                } else {
                    src.rebuild_static(v, &mut dst.m, &mut values)?;
                }
            }
            dst.m.switch(sel, done, &cases);
        } else {
            dst.m.br(local[&Block(0)]);
        }
        dst.m.set_block(done);
        let checkpoint = !shared.is_empty() && stage + 1 < plan.blocks.len();
        if checkpoint { scratch.transfer_shared(&mut dst, lane, total, shared, false); }
        dst.m.ret();

        // Assign all instruction identities before fixing operands. A loop's
        // phi can use an instruction in a block copied later.
        let mut copied = Vec::new();
        for &block in &plan.blocks[stage] {
            dst.m.set_block(local[&block]);
            for &i in &src.blocks[block.0 as usize] {
                if block == Block(0) && prefix.contains(&i) { continue; }
                let old = &src.insts[i as usize];
                if matches!(old.op, Op::Ret) && stage + 1 < plan.blocks.len() {
                    let zero = dst.m.i32c(0);
                    dst.raw_store(scratch.uav, scratch.base, &[zero]);
                    if checkpoint { dst.m.br(done); continue; }
                }
                let v = dst.m.push(old.op.clone(), old.ty);
                values.insert(Value::Inst(i), slab.group_id(src, &old.op, &mut dst.m, v));
                copied.push((block, inst(v)?));
            }
        }
        for (block, id) in copied {
            let op = &mut dst.m.insts[id].op;
            let mut complete = true;
            op.map_operands(|v| match v {
                Value::Inst(_) => values.get(&v).copied().unwrap_or_else(|| { complete = false; v }),
                _ => v,
            });
            if !complete { return None; }
            let target = |b: Block| local.get(&b).copied().or_else(|| exits.get(&(block, b)).map(|p| p.0));
            match op {
                Op::Phi(inc) => for (_, p) in inc {
                    *p = *local.get(p).or_else(|| hops.get(&(*p, block)))?;
                },
                Op::Br(b) => *b = target(*b)?,
                Op::CondBr(_, t, f) => { *t = target(*t)?; *f = target(*f)?; }
                Op::Switch(_, d, cases) => {
                    *d = target(*d)?;
                    for (_, t) in cases { *t = target(*t)?; }
                }
                _ => {}
            }
        }
        for edge in &plan.edges {
            let Some(&(b, tag)) = exits.get(&(edge.from, edge.to)) else { continue };
            dst.m.set_block(b);
            for &v in &edge.live {
                // The defining piece writes a distinct slot. Later pieces can bypass
                // it or read it without copying it at their own outgoing edges.
                if let Some(&slot) = slots.get(&v) {
                    if !local.contains_key(&src.def_block[inst(v)?]) { continue; }
                    let words = src.pack(v, *values.get(&v)?, &mut dst.m);
                    for (k, word) in words.into_iter().enumerate() {
                        let at = scratch.at(&mut dst.m, slot + k as u32);
                        dst.raw_store(scratch.uav, at, &[word]);
                    }
                }
            }
            dst.raw_store(scratch.uav, scratch.base, &[tag]);
            if checkpoint { dst.m.br(done); } else { dst.m.ret(); }
        }
        src.place_restores(&mut dst, &scratch, slots, &deferred)?;
        dst.m.sink_cheap_piece_ops();
        dst.infer_piece_features();
        // a refused piece leaves the whole program unsplit: say so
        let refused = |e: String| crate::xlog_warn!("compute split: piece {} of {} refused, the program stays whole: {}",
            stage + 1, plan.blocks.len(), e.lines().next().unwrap_or_default());
        if !dst.m.terminated() {
            dst.m.ret();
        }
        dst.m.optimize();
        dst.prune_unused_bindings();
        let blob = dst.finish_optimized(threads, Some(32)).map_err(|e| refused(e.to_string())).ok()?;
        crate::gpu::dxil::validate::validate(&blob).map_err(refused).ok()?;
        Some(blob)
    }

    fn infer_piece_features(&mut self) {
        for f in [Feature::Doubles, Feature::Int64Ops, Feature::DoubleExtensions,
                  Feature::ResourceHeapIndexing, Feature::SamplerHeapIndexing, Feature::WaveOps] {
            self.features.remove(&f);
        }
        // typed UAV loads (`texture_load` without a mip): the whole program's flag stays only on
        // the pieces that have one, the validator wants flags to match usage
        let uav_load = |args: &[Value], m: &Module| args.get(2).is_some_and(|&mip| matches!(mip, Value::Const(c) if matches!(m.consts[c as usize], super::ConstDef::Undef(_))));
        if !self.m.blocks.iter().flatten().any(|&i| matches!(&self.m.insts[i as usize].op,
            Op::Call(f, args) if self.m.funcs[*f as usize].name.starts_with("dx.op.textureLoad") && uav_load(args, &self.m))) {
            self.features.remove(&Feature::TypedUavLoadAdditionalFormats);
        }
        for &i in self.m.blocks.iter().flatten() {
            if let Op::Call(f, args) = &self.m.insts[i as usize].op {
                let name = &self.m.funcs[*f as usize].name;
                if name == super::SCALAR_HEAP_WORD {
                    self.features.insert(Feature::ResourceHeapIndexing);
                } else if name == "dx.op.createHandleFromHeap" {
                    self.features.insert(if self.m.const_u64(args[2]) == Some(0) {
                        Feature::ResourceHeapIndexing
                    } else { Feature::SamplerHeapIndexing });
                } else if name.starts_with("dx.op.wave") || name.starts_with("dx.op.quad") || name == super::SPIN_WAIT {
                    self.features.insert(Feature::WaveOps);
                }
            }
        }
    }
}

fn common_dominator(mut a: usize, mut b: usize, rank: &[Option<u32>], dom: &[Option<usize>]) -> usize {
    while a != b {
        if rank[a] > rank[b] {
            a = dom[a].unwrap();
        } else {
            b = dom[b].unwrap();
        }
    }
    a
}

fn inst(v: Value) -> Option<usize> {
    if let Value::Inst(i) = v { Some(i as usize) } else { None }
}

impl Module {
    fn reuse_piece_slots(&self, plan: &Plan, slots: &BTreeMap<Value, u32>) -> Option<(u32, BTreeMap<Value, u32>)> {
        let mut stage = vec![0; self.blocks.len()];
        for (i, blocks) in plan.blocks.iter().enumerate() {
            for block in blocks { stage[block.0 as usize] = i; }
        }
        let mut last = BTreeMap::new();
        for edge in &plan.edges {
            for &v in &edge.live {
                let end = last.entry(v).or_insert(0);
                *end = (*end).max(stage[edge.to.0 as usize]);
            }
        }
        let mut ranges = Vec::with_capacity(slots.len());
        for &v in slots.keys() {
            let start = stage[self.def_block[inst(v)?].0 as usize];
            ranges.push((start, v, last[&v], self.transport_words(v)? as usize));
        }
        ranges.sort_unstable();
        let mut occupied_until = Vec::new();
        let mut layout = BTreeMap::new();
        for (start, v, end, size) in ranges {
            // A restore can be sunk to the end of its piece, so even values last
            // consumed in the writer's own piece must keep separate slots.
            let index = occupied_until.windows(size).position(|words| words.iter().all(|&e| e < start))
                .unwrap_or(occupied_until.len());
            occupied_until.resize(occupied_until.len().max(index + size), end);
            occupied_until[index..index + size].fill(end);
            layout.insert(v, u32::try_from(index + 1).ok()?);
        }
        Some((u32::try_from(occupied_until.len() + 1).ok()?, layout))
    }

    fn global_root(&self, v: Value) -> Option<usize> {
        match v {
            Value::Global(g) => Some(g as usize),
            Value::Inst(i) => match &self.insts[i as usize].op {
                Op::Gep(p, _) => self.global_root(*p),
                _ => None,
            },
            _ => None,
        }
    }

    // Phi operands are consumed on incoming edges. A forwarding-only input has
    // no placeholder users, so it requires no load in this piece.
    fn place_restores(
        &self,
        dst: &mut Shader,
        scratch: &Scratch,
        slots: &BTreeMap<Value, u32>,
        deferred: &BTreeMap<Value, Value>,
    ) -> Option<()> {
        let (order, rank) = dst.m.block_layout();
        let dom = dst.m.idoms(&order.iter().map(|&b| b as u32).collect::<Vec<_>>());
        let mut uses = HashMap::new();
        for &b in &order {
            for &id in &dst.m.blocks[b] {
                let op = &dst.m.insts[id as usize].op;
                let mut record = |v: Value, p: usize| {
                    if deferred.contains_key(&v) {
                        uses.entry(v).and_modify(|d| *d = common_dominator(*d, p, &rank, &dom)).or_insert(p);
                    }
                };
                if let Op::Phi(edges) = op {
                    for &(v, p) in edges {
                        record(v, p.0 as usize);
                    }
                } else {
                    op.for_each_operand(|v| record(v, b));
                }
            }
        }
        let mut replacements = HashMap::new();
        for (&placeholder, &v) in deferred {
            let Some(&b) = uses.get(&placeholder) else { continue };
            dst.m.set_block(Block(b as u32));
            let terminator = dst.m.blocks[b].pop()?;
            let previous = dst.m.blocks[b].len();
            let slot = slots[&v];
            let words = (slot..slot + self.transport_words(v)?)
                .map(|k| {
                    let at = scratch.at(&mut dst.m, k);
                    dst.raw_load(scratch.uav, at, 1)[0]
                })
                .collect::<Vec<_>>();
            let value = self.unpack(v, &words, &mut dst.m);
            let added = dst.m.blocks[b].split_off(previous);
            // In block zero the scratch address is materialized before the switch.
            // At every other block entry only the leading phis must precede a load.
            let at = if b == 0 {
                previous
            } else {
                dst.m.blocks[b].iter().take_while(|&&i| matches!(dst.m.insts[i as usize].op, Op::Phi(_))).count()
            };
            dst.m.blocks[b].splice(at..at, added);
            dst.m.blocks[b].push(terminator);
            replacements.insert(placeholder, value);
        }
        dst.m.replace_uses(&replacements);
        Some(())
    }

    fn sink_cheap_piece_ops(&mut self) {
        // Only sink a cheap definition whose nonconstant inputs are already used in
        // the destination block. Moving it cannot introduce a new live-in there.
        let (order, _) = self.block_layout();
        let mut uses: HashMap<Value, BTreeSet<usize>> = HashMap::new();
        for &b in &order {
            for &id in &self.blocks[b] {
                let op = &self.insts[id as usize].op;
                if let Op::Phi(inc) = op {
                    for &(v, p) in inc {
                        uses.entry(v).or_default().insert(p.0 as usize);
                    }
                } else {
                    op.for_each_operand(|v| {
                        uses.entry(v).or_default().insert(b);
                    });
                }
            }
        }
        // Moving a producer and then a consumer based on stale use sets may violate
        // dominance. Limit this pass to candidates whose consumers stay in place.
        let eligible = |op: &Op| matches!(op, Op::Cast(CastOp::BitCast | CastOp::Trunc, ..) | Op::Select(..));
        let mut feeds_candidate = HashSet::new();
        for def in &self.insts {
            if eligible(&def.op) {
                def.op.for_each_operand(|v| {
                    feeds_candidate.insert(v);
                });
            }
        }
        for &b in &order {
            for id in self.blocks[b].clone() {
                let val = Value::Inst(id);
                if !eligible(&self.insts[id as usize].op) || feeds_candidate.contains(&val) {
                    continue;
                }
                let Some(sites) = uses.get(&val) else { continue };
                if sites.len() != 1 {
                    continue;
                }
                let t = *sites.first().unwrap();
                if t == b {
                    continue;
                }
                let mut shared = true;
                self.insts[id as usize].op.for_each_operand(|v| {
                    if let Value::Inst(_) = v {
                        shared &= uses.get(&v).is_some_and(|vs| vs.contains(&t))
                            && self.def_block[inst(v).unwrap()].0 as usize != t;
                    }
                });
                if !shared {
                    continue;
                }
                let at =
                    self.blocks[t].iter().take_while(|&&i| matches!(self.insts[i as usize].op, Op::Phi(_))).count();
                self.blocks[b].retain(|&i| i != id);
                self.blocks[t].insert(at, id);
                self.def_block[id as usize] = Block(t as u32);
            }
        }
    }

    /// Only an index is transported. Resource handles and TGSM pointers are
    /// created inside the receiving dispatch, using their original properties.
    fn indexed(&self, v: Value) -> Option<Value> {
        let op = &self.insts[inst(v)?].op;
        if let Op::Gep(Value::Global(g), indices) = op {
            if matches!(self.globals[*g as usize].name.as_str(), "xcl_xs" | "xcl_xc" | "xcl_lds" | "xcl_bar") && indices.len() == 2 && self.const_u64(indices[0]) == Some(0) {
                return Some(indices[1]);
            }
        }
        if let Op::Call(f, a) = op {
            if self.funcs[*f as usize].name == "dx.op.annotateHandle" && matches!(a[2], Value::Const(_)) {
                if let Op::Call(create, args) = &self.insts[inst(a[1])?].op {
                    if self.funcs[*create as usize].name == "dx.op.createHandleFromHeap" && args[2..].iter().all(|v| matches!(v, Value::Const(_))) {
                        return Some(args[1]);
                    }
                }
            }
        }
        None
    }

    fn transport_words(&self, v: Value) -> Option<u32> {
        let def = &self.insts[inst(v)?];
        match &self.types[def.ty.0 as usize] {
            TypeDef::Int(1..=32) | TypeDef::Float => Some(1),
            TypeDef::Int(64) => Some(2),
            TypeDef::Struct(..) if self.static_handle(v) => Some(0),
            _ if self.indexed(v).is_some() => Some(1),
            _ => None,
        }
    }

    fn static_handle(&self, v: Value) -> bool {
        let Value::Inst(i) = v else { return true };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return false };
        match self.funcs[*f as usize].name.as_str() {
            "dx.op.createHandleFromBinding" => args.iter().all(|v| matches!(v, Value::Const(_))),
            "dx.op.annotateHandle" => args.iter().all(|&v| self.static_handle(v)),
            _ => false,
        }
    }

    fn rebuild_static(&self, v: Value, dst: &mut Module, map: &mut HashMap<Value, Value>) -> Option<Value> {
        let Value::Inst(id) = v else { return Some(v) };
        if let Some(&old) = map.get(&v) { return Some(old); }
        let Op::Call(f, args) = &self.insts[id as usize].op else { return None };
        let args: Vec<_> = args.iter().map(|&a| self.rebuild_static(a, dst, map)).collect::<Option<_>>()?;
        let new = dst.call(*f, &args);
        map.insert(v, new);
        Some(new)
    }

    fn pack(&self, original: Value, v: Value, dst: &mut Module) -> Vec<Value> {
        if let Some(index) = dst.indexed(v) { return vec![index]; }
        let ty = self.insts[inst(original).unwrap()].ty;
        let word = dst.i32();
        match self.types[ty.0 as usize] {
            TypeDef::Int(32) => vec![v],
            TypeDef::Int(64) => {
                let shift = dst.const_int(ty, 32);
                let high = dst.bin(BinOp::LShr, v, shift);
                vec![dst.cast(CastOp::Trunc, v, word), dst.cast(CastOp::Trunc, high, word)]
            }
            TypeDef::Float => vec![dst.bitcast(v, word)],
            _ => vec![dst.cast(CastOp::ZExt, v, word)],
        }
    }

    fn unpack(&self, original: Value, words: &[Value], dst: &mut Module) -> Value {
        if self.indexed(original).is_some() {
            match &self.insts[inst(original).unwrap()].op {
                Op::Gep(base, indices) => return dst.gep(*base, &[indices[0], words[0]]),
                Op::Call(f, annotate) => {
                    let Op::Call(create, args) = &self.insts[inst(annotate[1]).unwrap()].op else { unreachable!() };
                    let handle = dst.call(*create, &[args[0], words[0], args[2], args[3]]);
                    return dst.call(*f, &[annotate[0], handle, annotate[2]]);
                }
                _ => unreachable!(),
            }
        }
        let ty = self.insts[inst(original).unwrap()].ty;
        match self.types[ty.0 as usize] {
            TypeDef::Int(32) => words[0],
            TypeDef::Int(64) => {
                let low = dst.cast(CastOp::ZExt, words[0], ty);
                let high = dst.cast(CastOp::ZExt, words[1], ty);
                let shift = dst.const_int(ty, 32);
                let shifted = dst.bin(BinOp::Shl, high, shift);
                dst.bin(BinOp::Or, low, shifted)
            }
            TypeDef::Float => dst.bitcast(words[0], ty),
            _ => dst.cast(CastOp::Trunc, words[0], ty),
        }
    }
}

impl Module {
    /// Preserve symbol and type indices when copying instructions into a
    /// piece. The destination has its own blocks, instructions and metadata.
    pub(in crate::gpu::dxil) fn declarations(&self) -> Self {
        Self {
            types: self.types.clone(),
            type_ids: self.type_ids.clone(),
            consts: self.consts.clone(),
            const_ids: self.const_ids.clone(),
            small_words: self.small_words,
            funcs: self.funcs.clone(),
            func_ids: self.func_ids.clone(),
            globals: self.globals.clone(),
            ..Self::new()
        }
    }

    // Budget for checked heap loads, format conversion and counter retry loops that the
    // driver may inline at every call site.
    fn dispatch_block_cost(&self, block: &[u32]) -> usize {
        let load = self.scalar_load_function(1);
        let encode = self.format_function(super::FORMAT_ENCODER);
        let carry = self.func_ids.get(super::CARRIED_READ_WINDOW).copied();
        let poll = self.func_ids.get(super::SPIN_WAIT).copied();
        let arrive = self.func_ids.get(super::BARRIER_ARRIVE).copied();
        if carry.is_none() && load.is_none() && encode.is_none() && poll.is_none() && arrive.is_none() { return block.len(); }
        let mut cost = block.len();
        for &i in block {
            if let Op::Call(f, _) = self.insts[i as usize].op {
                if Some(f) == load || Some(f) == encode || Some(f) == carry || Some(f) == poll || Some(f) == arrive {
                    if let Some(body) = &self.funcs[f as usize].helper_body {
                        cost += body.instructions.len();
                    }
                }
            }
        }
        cost
    }

    /// `uniform`: the program shares state across its thread group (guest
    /// LDS and barriers). A piece then starts only at a component that every
    /// thread enters exactly once, so the group meets at each cut and a guest
    /// barrier in a piece sees the same threads as in the whole program. A
    /// loop over a block of `uniform` keeps the whole program.
    pub(crate) fn dispatch_plan(&self, limit: usize, uniform: Option<&HashSet<Block>>) -> Option<Plan> {
        let (order, _) = self.block_layout();
        let count = |b: usize| self.dispatch_block_cost(&self.blocks[b]);
        if limit == 0 || order.iter().copied().map(count).sum::<usize>() <= limit {
            return None;
        }
        let mut successors = Vec::new();
        let mut predecessors = vec![Vec::new(); self.blocks.len()];
        for &b in &order {
            for &target in self.successors_in(b, &mut successors).iter() {
                predecessors[target.0 as usize].push(b);
            }
        }

        // In reverse postorder of the original graph, flooding the transpose
        // visits one component at a time in topological order (Kosaraju).
        let has_uav_add = self.insts.iter().any(|d| matches!(&d.op, Op::Call(f, args)
            if self.funcs[*f as usize].name == "dx.op.atomicBinOp.i32" && self.const_u64(args[2]) == Some(0)));
        let mut visited = vec![false; self.blocks.len()];
        let mut blocks = vec![Vec::new()];
        let mut stages = vec![usize::MAX; self.blocks.len()];
        let mut components = Vec::new();
        for &root in &order {
            if visited[root] {
                continue;
            }
            let mut component = Vec::new();
            let mut cost = 0;
            let mut stack = vec![root];
            visited[root] = true;
            while let Some(b) = stack.pop() {
                cost += count(b);
                component.push(b);
                for &p in &predecessors[b] {
                    if !visited[p] {
                        visited[p] = true;
                        stack.push(p);
                    }
                }
            }
            for &b in &component {
                stages[b] = components.len();
            }
            // A polling group could wait for another group's ADD in a later dispatch.
            // Keep the whole pipeline if a loop can read writable global memory.
            if has_uav_add && (component.len() > 1 || predecessors[root].contains(&root))
                && component.iter().any(|&b| self.blocks[b].iter().any(|&i| {
                    let Op::Call(f, _) = &self.insts[i as usize].op else { return false };
                    let name = &self.funcs[*f as usize].name;
                    ["dx.op.atomic", "dx.op.rawBufferLoad.", "dx.op.bufferLoad.", "dx.op.textureLoad."]
                        .iter().any(|prefix| name.starts_with(prefix))
                }))
            {
                return None;
            }
            components.push((cost, component));
        }
        // Components are in topological order. A cut before component `i`
        // is crossed once by every thread when no earlier edge jumps past `i`
        // and no earlier block returns.
        let mut starts = vec![true; components.len()];
        if let Some(pinned) = uniform {
            let mut reach = 0;
            let mut returned = false;
            let mut scratch = Vec::new();
            for (i, (_, component)) in components.iter().enumerate() {
                starts[i] = reach <= i && !returned;
                for &b in component {
                    let next = self.successors_in(b, &mut scratch);
                    let looped = component.len() > 1 || next.contains(&Block(b as u32));
                    if looped && pinned.contains(&Block(b as u32)) { return None; }
                    returned |= next.is_empty();
                    reach = next.iter().map(|t| stages[t.0 as usize]).fold(reach, usize::max);
                }
            }
        }
        let mut i = 0;
        let mut used = 0;
        while i < components.len() {
            let first = i;
            let mut cost = 0;
            while i == first || (i < components.len() && !starts[i]) {
                cost += components[i].0;
                i += 1;
            }
            // An indivisible component or non-uniform span may
            // exceed the soft target and occupy its own piece up to 4x limit.
            let cap = limit.saturating_mul(4);
            if cost > cap { return None; }
            if used != 0 && used + cost > limit {
                blocks.push(Vec::new());
                used = 0;
            }
            used += cost;
            for (_, component) in &components[first..i] {
                for &b in component { stages[b] = blocks.len() - 1; }
            }
        }

        if blocks.len() == 1 { return None; }

        let mut crossing = BTreeSet::new();
        for &b in &order {
            let from = Block(b as u32);
            blocks[stages[b]].push(from);
            for &to in self.successors_in(b, &mut successors).iter() {
                if stages[b] != stages[to.0 as usize] {
                    debug_assert!(stages[b] < stages[to.0 as usize]);
                    crossing.insert((from, to));
                }
            }
        }
        let mut live_in = vec![HashSet::new(); self.blocks.len()];
        let mut phi_input = HashMap::<_, BTreeSet<_>>::new();
        let mut work = Vec::new();
        for &b in &order {
            for &inst in &self.blocks[b] {
                let op = &self.insts[inst as usize].op;
                // A phi reads each operand on its incoming edge, including
                // when the definition is its predecessor's last instruction.
                if let Op::Phi(inputs) = op {
                    for &(value, pred) in inputs {
                        if let Value::Inst(i) = value {
                            let edge = (pred, Block(b as u32));
                            if crossing.contains(&edge) {
                                phi_input.entry(edge).or_default().insert(value);
                            }
                            if self.def_block[i as usize] != pred {
                                work.push((pred.0 as usize, i));
                            }
                        }
                    }
                } else {
                    op.for_each_operand(|v| {
                        if let Value::Inst(i) = v {
                            if self.def_block[i as usize].0 as usize != b {
                                work.push((b, i));
                            }
                        }
                    });
                }
            }
        }
        while let Some((b, value)) = work.pop() {
            if live_in[b].insert(value) {
                for &p in &predecessors[b] {
                    if self.def_block[value as usize].0 as usize != p {
                        work.push((p, value));
                    }
                }
            }
        }
        let edges = crossing.into_iter().map(|(from, to)| {
            let mut live = phi_input.remove(&(from, to)).unwrap_or_default();
            live.extend(live_in[to.0 as usize].iter().copied().map(Value::Inst));
            Edge { from, to, live: live.into_iter().collect() }
        }).collect();
        Some(Plan { blocks, edges })
    }
}

#[cfg(test)]
mod tests {
    use crate::gpu::{
        dxil::{
            container::Stage,
            kernel::{Entry, KernelOptions},
            lower::Lw,
            module::{BinOp, CastOp, Pred, Value},
            shader::{ResClass, Shader},
        },
        recomp::{runner, CsInterface},
    };

    #[test]
    fn piece_budget_counts_each_shared_scalar_load_body() {
        let mut m = super::Module::new();
        let word = m.i32();
        let entry = m.current_block();
        let helper = m.new_block();
        m.set_block(helper);
        let args: [_; 5] = std::array::from_fn(|_| m.phi(word));
        let sum = m.bin(BinOp::Add, args[0], args[1]);
        let result = m.bin(BinOp::And, sum, args[2]);
        let f = m.finish_scalar_load_function(entry, 1, result);
        let zero = m.i32c(0);
        m.call(f, &[zero; 5]);
        m.call(f, &[zero; 5]);
        let block = m.block_insts(entry);
        assert_eq!(m.dispatch_block_cost(block), block.len() + 4);
    }

    #[test]
    fn optimized_piece_prunes_only_unreferenced_static_bindings() {
        let mut shader = Shader::new(Stage::Compute, (6, 6));
        let used = shader.raw_uav(2, 0);
        let _unused = shader.cbv(7, 1, 16);
        let zero = shader.m.i32c(0);
        shader.raw_store(used, zero, &[zero]);
        shader.m.ret();
        shader.m.optimize();

        shader.prune_unused_bindings();

        assert_eq!(shader.bindings.len(), 1);
        assert_eq!(shader.bindings[0].class, ResClass::Uav);
        assert_eq!((shader.bindings[0].space, shader.bindings[0].lower), (0, 2));
    }

    #[test]
    fn oversized_loop_occupies_one_piece_up_to_the_hard_ceiling() {
        use super::{Block, Module};

        let mut m = Module::new();
        let entry = m.entry_block();
        let header = m.new_block();
        let body = m.new_block();
        let exit = m.new_block();
        let word = m.i32();
        let zero = m.i32c(0);
        let one = m.i32c(1);
        m.br(header);
        m.set_block(header);
        let count = m.phi(word);
        m.add_incoming(count, zero, entry);
        let more = m.cmp(Pred::ULt, count, one);
        m.cond_br(more, body, exit);
        m.set_block(body);
        let mut next = count;
        for _ in 0..12 { next = m.bin(BinOp::Add, next, one); }
        m.add_incoming(count, next, body);
        m.br(header);
        m.set_block(exit);
        m.ret();

        // Header (3) + body (13) is exactly four times a target of 4.
        let plan = m.dispatch_plan(4, None).expect("keep the loop in its own piece");
        assert_eq!(plan.blocks, [vec![entry], vec![header, body], vec![exit]]);
        assert!(m.dispatch_plan(3, None).is_none());

        // An oversized first block must not create an empty leading piece.
        // If the program fits wholly in this one component, splitting has no benefit.
        let mut m = Module::new();
        let one = m.i32c(1);
        for _ in 0..4 { m.bin(BinOp::Add, one, one); }
        let end = m.new_block();
        m.br(end);
        m.set_block(end);
        m.ret();
        assert_eq!(m.dispatch_plan(4, None).unwrap().blocks, [vec![Block(0)], vec![end]]);
        let mut m = Module::new();
        let one = m.i32c(1);
        for _ in 0..4 { m.bin(BinOp::Add, one, one); }
        m.ret();
        assert!(m.dispatch_plan(4, None).is_none());
    }

    #[test]
    fn dispatch_chain_carries_uav_add_result_to_later_load() {
        let geometry = [32, 1, 1];
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let offset = lw.shlc(tid, 2);
        let increment = lw.c(7);
        let old = lw.s.raw_atomic(mem, crate::gpu::dxil::ops::AtomicOp::Add, offset, increment);
        let mut value = lw.c(0);
        let i32 = lw.s.m.i32();
        let width = lw.s.wave_lane_count();
        // conditional loads: blocks the optimiser cannot merge into one
        for _ in 0..24 {
            let pred = lw.cur();
            let update = lw.s.m.new_block();
            let join = lw.s.m.new_block();
            let taken = lw.cmp(Pred::ULt, tid, width);
            lw.s.m.cond_br(taken, update, join);
            lw.s.m.set_block(update);
            let current = lw.s.raw_load(mem, offset, 1)[0];
            let added = lw.add(value, current);
            lw.s.m.br(join);
            lw.s.m.set_block(join);
            let merged = lw.s.m.phi(i32);
            lw.s.m.add_incoming(merged, added, update);
            lw.s.m.add_incoming(merged, value, pred);
            value = merged;
        }
        value = lw.add(value, old);
        let dest = lw.addc(offset, 128);
        lw.s.raw_store(mem, dest, &[value]);
        lw.s.m.ret();
        lw.s.m.optimize();
        let plan = lw.s.m.dispatch_plan(32, None).unwrap();
        assert!(plan.edges.iter().any(|edge| edge.live.contains(&old)));
        let chain = lw.s.split_compute(geometry, None, 32).expect("admit a UAV ADD");
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let input: Vec<u32> = (1..=32).chain([0; 32]).collect();
        let expected: Vec<_> = (1..=32).map(|v| v + 7)
            .chain((1..=32).map(|v| v + 24 * (v + 7))).collect();
        assert_eq!(runner::dispatch(&whole, [1, 1, 1], &[], &input).unwrap(), expected);
        assert_eq!(runner::dispatch_split(&chain, [1, 1, 1], &input).unwrap(), expected);
    }

    #[test]
    fn dispatch_chain_declines_uav_add_with_a_polling_loop() {
        use crate::gpu::dxil::{container::Stage, ops::AtomicOp, shader::Shader};
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let mem = s.raw_uav(0, 0);
        let zero = s.m.i32c(0);
        let one = s.m.i32c(1);
        let poll = s.m.new_block();
        let end = s.m.new_block();
        s.m.br(poll);
        s.m.set_block(poll);
        let value = s.raw_load(mem, zero, 1)[0];
        let waiting = s.m.cmp(Pred::Eq, value, zero);
        s.m.cond_br(waiting, poll, end);
        s.m.set_block(end);
        for _ in 0..8 {
            let next = s.m.new_block();
            s.raw_store(mem, zero, &[value]);
            s.m.br(next);
            s.m.set_block(next);
        }
        s.m.ret();
        assert!(s.m.dispatch_plan(16, None).is_some());
        // A different group could be waiting on this very increment.
        s.m.set_insert_before_term(true);
        s.raw_atomic(mem, AtomicOp::Add, zero, one);
        assert!(s.m.dispatch_plan(16, None).is_none());
    }

    /// 64 threads: a single split wave64, whose halves exchange through group-shared counters
    /// its entry zeroes (`Partner::Spin`). A later piece would start them again at zero while
    /// the exchange's running number counts from the program's start, so it stays whole.
    fn compare(threads: u32, extra_adds: u32) {
        let geometry = [threads, 1, 1];
        let split = threads == 64;
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: split, split, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let group = lw.s.group_id(0);
        let count = lw.c(threads);
        let base = lw.mul(group, count);
        let index = lw.add(base, tid);
        let offset = lw.shlc(index, 2);
        let original = lw.s.raw_load(mem, offset, 1)[0];
        // Two different dynamic dwords cross every cut as one i64. With
        // slot-major scratch the high word is a wave width past the low word.
        let i64_ty = lw.s.m.i64();
        let lo = lw.s.m.cast(CastOp::ZExt, original, i64_ty);
        let hi = lw.s.m.cast(CastOp::ZExt, tid, i64_ty);
        let shift = lw.s.m.const_int(i64_ty, 32);
        let hi = lw.s.m.bin(BinOp::Shl, hi, shift);
        let pair = lw.s.m.bin(BinOp::Or, lo, hi);
        let trips = lw.andc(tid, 3);
        let trips = lw.addc(trips, 1);
        let mut value = original;
        let i32 = lw.s.m.i32();
        let zero = lw.c(0);

        // Each loop both consumes the previous loop's result and reuses
        // the original per-lane input. All lanes eventually reconverge.
        let mut large_loop = None;
        for round in 1..=16 {
            let pred = lw.cur();
            // (the edges go to the translator's SSA too: the spin exchange of 64 threads reads
            // its running number through it)
            let body = lw.block(Some(2));
            let exit = lw.block(Some(1));
            lw.br(body);
            lw.s.m.set_block(body);
            let counter = lw.s.m.phi(i32);
            let acc = lw.s.m.phi(i32);
            lw.s.m.add_incoming(counter, zero, pred);
            lw.s.m.add_incoming(acc, value, pred);
            let next = lw.addc(counter, 1);
            value = lw.add(acc, original);
            value = lw.addc(value, round);
            if round == 8 {
                for _ in 0..extra_adds { value = lw.add(value, original); }
                if extra_adds > 0 { large_loop = Some(body); }
            }
            lw.s.m.add_incoming(counter, next, body);
            lw.s.m.add_incoming(acc, value, body);
            let again = lw.cmp(Pred::ULt, next, trips);
            lw.cond_br(again, body, exit);
            lw.s.m.set_block(exit);
            if split && round == 8 {
                let other_half = lw.exchange(lw.half);
                value = lw.add(value, other_half);
            }
        }
        let pair_lo = lw.s.m.cast(CastOp::Trunc, pair, i32);
        let high = lw.s.m.bin(BinOp::LShr, pair, shift);
        let pair_hi = lw.s.m.cast(CastOp::Trunc, high, i32);
        let both = lw.xor(pair_lo, pair_hi);
        value = lw.add(value, both);
        lw.s.raw_store(mem, offset, &[value]);
        lw.s.m.ret();
        lw.s.m.optimize();
        if let Some(oversized) = large_loop {
            let n = lw.s.m.block_insts(oversized).len();
            assert!(n > 40 && n <= 160);
            let plan = lw.s.m.dispatch_plan(40, None).expect("partition around oversized loop");
            assert!(plan.blocks.iter().any(|piece| piece == &[oversized]));
        }
        let chain = lw.s.split_compute(geometry, split.then_some(tid), 40);
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        crate::gpu::dxil::validate::validate(&whole).expect("valid unsplit fixture");
        let chain = Some({
            let chain = chain.expect("split the synthetic program");
            assert!(chain.pieces.len() >= 3);
            let has_memory_binding: Vec<_> = chain.pieces.iter().map(|piece| {
                crate::gpu::dxil::validate::disassemble(piece).unwrap()
                    .contains("ResBind { i32 2, i32 2, i32 0, i8 1 }")
            }).collect();
            assert!(has_memory_binding.iter().any(|&present| present));
            if !split {
                assert!(has_memory_binding.iter().any(|&present| !present),
                    "pieces that only transport scratch must omit the title-memory binding");
            }
            chain
        });
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let initial: Vec<_> = (1..=threads * 3).collect();
        let expected: Vec<_> = initial.iter().enumerate().map(|(i, &v)| {
            let n = (i as u32 % 4) + 1;
            v + n * ((16 + extra_adds) * v + 136) + u32::from(split && i as u32 % threads < 32) + (v ^ (i as u32 % threads))
        }).collect();
        let reference = runner::dispatch(&whole, [3, 1, 1], &[], &initial).unwrap();
        assert_eq!(reference, expected);
        if let Some(chain) = chain {
            let result = runner::dispatch_split(&chain, [3, 1, 1], &initial).unwrap();
            assert_eq!(result, reference);
        }
    }

    fn check_persistent_payload(reuse_hole: bool) {
        use super::Value;

        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        fn mix(lw: &mut Lw, mut v: Value, seed: u32) -> Value {
            let multiplier = lw.c(33);
            for i in 1..=12 {
                let key = lw.c(seed + i);
                v = lw.xor(v, key);
                v = lw.mul(v, multiplier);
            }
            v
        }
        fn expected_mix(v: u32, seed: u32) -> u32 {
            (1..=12).fold(v, |x, i| (x ^ (seed + i)).wrapping_mul(33))
        }

        let geometry = [32, 1, 1];
        let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let offset = lw.shlc(tid, 2);
        let first = lw.s.raw_load(mem, offset, 1)[0];
        let saved = mix(&mut lw, first, 10);
        let middle = lw.s.m.new_block();
        let last = lw.s.m.new_block();
        // every lane takes the middle block; the branch only keeps the optimiser from merging it
        let entry = lw.cur();
        let width = lw.s.wave_lane_count();
        let taken = lw.cmp(Pred::ULt, tid, width);
        lw.s.m.cond_br(taken, middle, last);
        lw.s.m.set_block(middle);
        let replacement = mix(&mut lw, if reuse_hole { first } else { tid }, 30);
        lw.s.raw_store(mem, offset, &[replacement]);
        lw.s.m.br(last);
        lw.s.m.set_block(last);
        let i32 = lw.s.m.i32();
        let arrived = lw.s.m.phi(i32);
        lw.s.m.add_incoming(arrived, replacement, middle);
        lw.s.m.add_incoming(arrived, first, entry);
        let input = if reuse_hole { lw.xor(saved, arrived) } else { saved };
        let output = mix(&mut lw, input, 50);
        lw.s.raw_store(mem, offset, &[output]);
        lw.s.m.ret();
        lw.s.m.optimize();

        let limit = lw.s.m.blocks.iter().map(Vec::len).max().unwrap();
        let plan = lw.s.m.dispatch_plan(limit, None).unwrap();
        assert_eq!(plan.blocks.len(), 3);
        let incoming = plan.edges.iter().find(|edge| edge.to == middle).unwrap();
        let outgoing = plan.edges.iter().find(|edge| edge.from == middle && edge.to == last).unwrap();
        assert!(incoming.live.contains(&saved) && outgoing.live.contains(&saved));
        if reuse_hole {
            // In compact per-edge order, the replacement occupies saved's old
            // slot. A delayed load of saved from that slot would get replacement.
            let slot = |edge: &super::Edge, v| {
                edge.live.iter().filter(|&&x| lw.s.m.transport_words(x) == Some(1)).position(|&x| x == v).unwrap()
            };
            assert_eq!(slot(incoming, saved), slot(outgoing, replacement));
        }

        let chain = lw.s.split_compute(geometry, None, limit).unwrap();
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        let initial: Vec<u32> = (0..32).map(|i| 1009 * i + 77).collect();
        let mut expected: Vec<_> = initial.iter().map(|&v| {
            let saved = expected_mix(v, 10);
            expected_mix(if reuse_hole { saved ^ expected_mix(v, 30) } else { saved }, 50)
        }).collect();
        // The runners read back at least 64 words. Only lanes 0..32 write.
        expected.resize(64, 0);
        assert_eq!(runner::dispatch(&whole, [1, 1, 1], &[], &initial).unwrap(), expected);
        assert_eq!(runner::dispatch_split(&chain, [1, 1, 1], &initial).unwrap(), expected);
    }

    /// A typed UAV load in one piece only: the whole program declares its flag, the other pieces
    /// must not (the validator wants flags to match usage, and a refused piece leaves it whole).
    #[test]
    fn dispatch_chain_declares_typed_uav_loads_only_where_they_are() {
        use crate::gpu::dxil::ops::{CompType, TexKind};

        let geometry = [32, 1, 1];
        let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let offset = lw.shlc(tid, 2);
        let first = lw.s.raw_load(mem, offset, 1)[0];
        let entry = lw.cur();
        let middle = lw.s.m.new_block();
        let last = lw.s.m.new_block();
        let width = lw.s.wave_lane_count();
        let taken = lw.cmp(Pred::ULt, tid, width);
        lw.s.m.cond_br(taken, middle, last);
        lw.s.m.set_block(middle);
        let slot = lw.s.m.i32c(9);
        let texture = lw.s.heap_texture(slot, TexKind::D2, true, CompType::F32, 4, false);
        lw.s.typed_uav_load_additional_formats();
        let texel = lw.s.texture_load(texture, None, &[tid, tid], &[]);
        let i32 = lw.s.m.i32();
        let bits = lw.s.m.cast(CastOp::BitCast, texel[1], i32);
        let loaded = lw.xor(first, bits);
        lw.s.m.br(last);
        lw.s.m.set_block(last);
        let value = lw.s.m.phi(i32);
        lw.s.m.add_incoming(value, loaded, middle);
        lw.s.m.add_incoming(value, first, entry);
        lw.s.raw_store(mem, offset, &[value]);
        lw.s.m.ret();
        lw.s.m.optimize();
        let limit = lw.s.m.blocks.iter().map(Vec::len).max().unwrap();
        let chain = lw.s.split_compute(geometry, None, limit).expect("every piece validates");
        assert!(chain.pieces.len() >= 2);
    }

    #[test]
    fn dispatch_chain_payload_skips_middle_piece() { check_persistent_payload(false); }

    #[test]
    fn dispatch_chain_payload_survives_reused_edge_slot() { check_persistent_payload(true); }

    #[test]
    fn dispatch_chain_four_wave64s_preserves_partner_epochs() {
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let geometry = [16, 16, 1];
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let half = lw.lshrc(tid, 5);
        let group = lw.s.group_id(0);
        let group_base = lw.shlc(group, 8);
        let index = lw.add(group_base, tid);
        let addr = lw.shlc(index, 2);
        let mem = lw.mems[0];
        let initial = lw.s.raw_load(mem, addr, 1)[0];
        let acc = lw.tmp_var();
        lw.wr(acc, initial);
        let odd_wave = lw.andc(tid, 64);
        let odd_wave = lw.nz(odd_wave);
        // Only odd guest waves perform every exchange. A single common
        // exchange count for all guest waves would corrupt their results.
        for round in 1..=12 {
            let mut exchange = |lw: &mut Lw| {
                let payload = lw.addc(half, round);
                let peer = lw.exchange(payload);
                let old = lw.rd(acc);
                let sum = lw.add(old, peer);
                lw.wr(acc, sum);
                Ok(())
            };
            if round % 2 == 1 { lw.guarded(odd_wave, &mut exchange).unwrap(); }
            else { exchange(&mut lw).unwrap(); }
            let next = lw.block(Some(1));
            lw.br(next);
            lw.s.m.set_block(next);
        }
        let v = lw.rd(acc);
        lw.s.raw_store(mem, addr, &[v]);
        lw.s.m.ret();
        lw.s.m.optimize();
        let chain = lw.s.split_compute(geometry, Some(tid), 160).expect("split four guest waves");
        assert!(chain.pieces.len() >= 3);
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        let input: Vec<u32> = (1..=512).collect();
        let expected: Vec<_> = input.iter().enumerate().map(|(i, v)| {
            let tid = i as u32 % 256;
            v + (1..=12).filter(|round| round % 2 == 0 || tid & 64 != 0)
                .map(|round| ((tid / 32) ^ 1) + round).sum::<u32>()
        }).collect();
        let groups = [2, 1, 1];
        let reference = runner::dispatch(&whole, groups, &[], &input).unwrap();
        assert_eq!(reference, expected);
        assert_eq!(runner::dispatch_split(&chain, groups, &input).unwrap(), reference);
    }

    /// Guest waves that returned still participate in the checkpoint rendezvous
    /// while other waves keep advancing their partner counters and slot banks.
    #[test]
    fn dispatch_chain_exited_waves_preserve_other_waves_3d() {
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        println!("CHAIN_EXIT_GPU={}", runner::adapter().unwrap());
        let geometry = [16, 16, 1];
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let half = lw.lshrc(tid, 5);
        let wave = lw.lshrc(tid, 6);
        let [x, y, z] = [0, 1, 2].map(|axis| lw.s.group_id(axis));
        let z = lw.shlc(z, 1);
        let row = lw.add(z, y);
        let row = lw.shlc(row, 1);
        let group = lw.add(row, x);
        let base = lw.shlc(group, 8);
        let index = lw.add(base, tid);
        let addr = lw.shlc(index, 2);
        let mem = lw.mems[0];
        let initial = lw.s.raw_load(mem, addr, 1)[0];
        let acc = lw.tmp_var();
        lw.wr(acc, initial);
        let not_second_wave = lw.cmpc(Pred::Ne, wave, 1);
        for round in 1..=12 {
            if round == 1 || round == 7 {
                let exit = lw.block(Some(1));
                let live = lw.block(Some(1));
                let stops = lw.cmpc(Pred::Eq, wave, if round == 1 { 0 } else { 2 });
                lw.cond_br(stops, exit, live);
                lw.s.m.set_block(exit);
                let old = lw.rd(acc);
                let value = if round == 1 { lw.addc(old, 100_000) } else { old };
                lw.s.raw_store(mem, addr, &[value]);
                lw.s.m.ret();
                lw.s.m.set_block(live);
            }
            let mut exchange = |lw: &mut Lw| {
                let payload = lw.addc(half, round);
                let peer = lw.exchange(payload);
                let old = lw.rd(acc);
                let value = lw.add(old, peer);
                lw.wr(acc, value);
                Ok(())
            };
            if round % 2 == 1 { lw.guarded(not_second_wave, &mut exchange).unwrap(); }
            else { exchange(&mut lw).unwrap(); }
            let next = lw.block(Some(1));
            lw.br(next);
            lw.s.m.set_block(next);
        }
        let value = lw.rd(acc);
        lw.s.raw_store(mem, addr, &[value]);
        lw.s.m.ret();
        lw.s.m.optimize();
        let chain = lw.s.split_compute(geometry, Some(tid), 160).expect("split with exited guest waves");
        assert!(chain.pieces.len() >= 3);
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        crate::gpu::dxil::validate::validate(&whole).expect("valid whole shader");
        let input: Vec<_> = (0..2064u32).map(|i| if i < 2048 { i + 17 } else { 0xdeadbeef }).collect();
        let expected: Vec<_> = input.iter().enumerate().map(|(i, &v)| {
            if i >= 2048 { return v; }
            let tid = i as u32 % 256;
            let peer = (tid / 32) ^ 1;
            match tid / 64 {
                0 => v + 100_000,
                1 => v + 6 * peer + 42,
                2 => v + 6 * peer + 21,
                _ => v + 12 * peer + 78,
            }
        }).collect();
        println!("CHAIN_EXIT_STAGE whole pieces={} scratch_dwords_per_group={}", chain.pieces.len(), chain.dwords_per_group);
        let reference = runner::dispatch(&whole, [2, 2, 2], &[], &input).unwrap();
        assert_eq!(reference, expected, "whole program CPU oracle");
        println!("CHAIN_EXIT_STAGE split");
        let result = runner::dispatch_split(&chain, [2, 2, 2], &input).unwrap();
        assert_eq!(result, expected, "split program CPU oracle");
        println!("CHAIN_EXIT checked_words=2048 guards=16 pieces={} scratch_dwords_per_group={}", chain.pieces.len(), chain.dwords_per_group);
    }

    #[test]
    fn dispatch_chain_wave32_live_loops() { compare(32, 0); }

    /// A guest wave64 split across two hardware wave32s (it stays whole: `compare`).
    #[test]
    fn dispatch_chain_wave64_live_loops_and_exchange() { compare(64, 0); }
    #[test]
    fn dispatch_chain_oversized_loop_matches_whole() {
        compare(32, 48);
        compare(64, 48);
    }

    /// Early exits and forward skips retain their own continuation tags; group
    /// indexing must keep every lane separate across all three dispatch axes. A split wave64
    /// (64 threads) stays whole (`compare`).
    #[test]
    fn dispatch_chain_divergent_forward_edges_3d() {
        let gpu = runner::wave32_supported().unwrap_or(false);
        if gpu {
            println!("CHAIN_GPU={}", runner::adapter().unwrap());
        } else {
            runner::skip_test("no wave32 GPU");
        }
        for threads in [32, 64] {
            let geometry = [threads, 1, 1];
            let split = threads == 64;
            let cs = CsInterface { threads: geometry, ..Default::default() };
            let options = KernelOptions { wave64: split, split, mem_windows: 1, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
            let (tid, _) = lw.setup_lanes_compute(geometry, false);
            let mem = lw.mems[0];
            let [x, y, z] = [0, 1, 2].map(|axis| lw.s.group_id(axis));
            let three = lw.c(3);
            let row = lw.mul(z, three);
            let row = lw.add(row, y);
            let row = lw.shlc(row, 1);
            let group = lw.add(row, x);
            let count = lw.c(threads);
            let base = lw.mul(group, count);
            let index = lw.add(base, tid);
            let offset = lw.shlc(index, 2);
            let original = lw.s.raw_load(mem, offset, 1)[0];
            let mode = lw.andc(tid, 3);
            let trips = lw.addc(mode, 1);
            let zero = lw.c(0);
            let one = lw.c(1);
            let i32 = lw.s.m.i32();
            let early = lw.s.m.new_block();
            let choose = lw.s.m.new_block();
            let first = lw.s.m.new_block();
            let middle = lw.s.m.new_block();
            let second = lw.s.m.new_block();
            let done = lw.s.m.new_block();
            let exits = lw.cmp(Pred::Eq, mode, zero);
            lw.s.m.cond_br(exits, early, choose);
            lw.s.m.set_block(early);
            let marker = lw.addc(index, 100_000);
            lw.s.raw_store(mem, offset, &[marker]);
            lw.s.m.ret();
            lw.s.m.set_block(choose);
            let skips = lw.cmp(Pred::Eq, mode, one);
            lw.s.m.cond_br(skips, middle, first);
            lw.s.m.set_block(first);
            let mut value = original;
            let mut middle_value = None;
            for round in 1..=16 {
                if round == 9 {
                    let previous = lw.cur();
                    lw.s.m.br(middle);
                    lw.s.m.set_block(middle);
                    let joined = lw.s.m.phi(i32);
                    lw.s.m.add_incoming(joined, original, choose);
                    lw.s.m.add_incoming(joined, value, previous);
                    value = joined;
                    middle_value = Some(joined);
                    let stops = lw.cmp(Pred::Eq, mode, three);
                    lw.s.m.cond_br(stops, done, second);
                    lw.s.m.set_block(second);
                }
                let pred = lw.cur();
                let body = lw.s.m.new_block();
                let exit = lw.s.m.new_block();
                lw.s.m.br(body);
                lw.s.m.set_block(body);
                let counter = lw.s.m.phi(i32);
                let acc = lw.s.m.phi(i32);
                lw.s.m.add_incoming(counter, zero, pred);
                lw.s.m.add_incoming(acc, value, pred);
                let next = lw.addc(counter, 1);
                value = lw.add(acc, original);
                value = lw.addc(value, round);
                lw.s.m.add_incoming(counter, next, body);
                lw.s.m.add_incoming(acc, value, body);
                let again = lw.cmp(Pred::ULt, next, trips);
                lw.s.m.cond_br(again, body, exit);
                lw.s.m.set_block(exit);
            }
            let last = lw.cur();
            lw.s.m.br(done);
            lw.s.m.set_block(done);
            let final_value = lw.s.m.phi(i32);
            lw.s.m.add_incoming(final_value, middle_value.unwrap(), middle);
            lw.s.m.add_incoming(final_value, value, last);
            lw.s.raw_store(mem, offset, &[final_value]);
            lw.s.m.ret();
            lw.s.m.optimize();
            let plan = lw.s.m.dispatch_plan(64, None).expect("partition branch fixture");
            let stage = |b| plan.blocks.iter().position(|blocks| blocks.contains(&b)).unwrap();
            assert!(plan.edges.iter().any(|edge| stage(edge.to) > stage(edge.from) + 1), "exercise a forward skip over an intermediate piece");
            let chain = lw.s.split_compute(geometry, split.then_some(tid), 64)
                .expect("split branch fixture");
            assert!(chain.pieces.len() >= 3);
            let chain = Some(chain);
            let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
            crate::gpu::dxil::validate::validate(&whole).expect("valid unsplit fixture");
            if !gpu {
                continue;
            }
            let words = (threads * 12) as usize;
            let initial: Vec<_> = (0..words + 16).map(|i| if i < words { i as u32 + 17 } else { 0xdeadbeef }).collect();
            let expected: Vec<_> = initial.iter().enumerate().map(|(i, &v)| {
                if i >= words { return v; }
                match i as u32 % 4 {
                    0 => 100_000 + i as u32,
                    1 => v + 2 * (8 * v + 100),
                    2 => v + 3 * (16 * v + 136),
                    _ => v + 4 * (8 * v + 36),
                }
            }).collect();
            let reference = runner::dispatch(&whole, [2, 3, 2], &[], &initial).unwrap();
            assert_eq!(reference, expected, "unsplit {threads}");
            if let Some(chain) = chain {
                let result = runner::dispatch_split(&chain, [2, 3, 2], &initial).unwrap();
                assert_eq!(result, expected, "split {threads}");
                if std::env::var_os("XCL_SAMPLE_CHAIN_TIMINGS").is_some() {
                    for depth in [2, 128] {
                        let groups = [2, 3, depth];
                        let words = (threads * 6 * depth) as usize;
                        let initial: Vec<_> = (0..words + 16).map(|i| if i < words { i as u32 + 17 } else { 0xdeadbeef }).collect();
                        let mut expected = initial.clone();
                        for _ in 0..9 {
                            for (i, v) in expected[..words].iter_mut().enumerate() {
                                let (scale, bias): (u32, u32) = match i % 4 {
                                    0 => { *v = 100_000 + i as u32; continue; }
                                    1 => (17, 200),
                                    2 => (49, 408),
                                    _ => (33, 144),
                                };
                                *v = v.wrapping_mul(scale).wrapping_add(bias);
                            }
                        }
                        let mut rows = [Vec::new(), Vec::new()];
                        for round in 0..4 {
                            for pass in 0..2 {
                                let variant = (round + pass) % 2;
                                let samples = if variant == 0 {
                                    runner::dispatch_timed(&whole, groups, &[], &initial, 9).unwrap()
                                } else {
                                    let (out, times) = runner::dispatch_split_samples(&chain, groups, &[], &initial, u64::MAX, 9, true).unwrap();
                                    assert_eq!(out, expected, "timed chain {threads} at depth {depth}");
                                    times
                                };
                                rows[variant].extend_from_slice(&samples[1..]);
                            }
                        }
                        for (variant, row) in rows.iter_mut().enumerate() {
                            row.sort_by(f64::total_cmp);
                            println!("CHAIN_TIME lanes={threads} groups={} variant={variant} n={} median_us={:.3}", 6 * depth,
                                row.len(), 500.0 * (row[row.len()/2 - 1] + row[row.len()/2]));
                        }
                    }
                }
                // in slabs: single groups, a row (and a part of one), a plane, all
                for most in [1, 2, 3, 6, 7, 12] {
                    let result = runner::dispatch_split_by(&chain, [2, 3, 2], &initial, most).unwrap();
                    assert_eq!(result, expected, "split {threads}, {most} groups at once");
                }
                println!("CHAIN_BRANCH threads={threads} pieces={} scratch_words_per_group={} checked_words={words} guards=16", chain.pieces.len(), chain.dwords_per_group);
            }
        }
    }

    /// Single-wave 2D/3D native groups (`total <= lanes`, e.g. `[8, 4, 1]`, `[4, 4, 2]` wave32
    /// and `[8, 8, 1]` native wave64) need no `xcl_wt` groupshared counter or barriers.
    /// Multi-wave 2D/3D native wave32 groups (`[8, 8, 1]`) still emit `xcl_wt` with one barrier
    /// when not sharing `xcl_lds`, and reject splitting if a guest barrier appears outside the prefix.
    #[test]
    fn single_wave_2d_3d_omits_xcl_wt_and_guest_barrier_declines_split() {
        for (geometry, wave64) in [([8, 4, 1], false), ([4, 4, 2], false), ([8, 8, 1], true)] {
            let cs = CsInterface { threads: geometry, ..Default::default() };
            let options = KernelOptions { wave64, split: false, mem_windows: 1, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
            let (tid, gtid) = lw.setup_lanes_compute(geometry, false);
            let mem = lw.mems[0];
            let offset = lw.shlc(tid, 2);
            let sum = lw.add(gtid[0], gtid[1]);
            let sum = lw.add(sum, gtid[2]);
            lw.s.raw_store(mem, offset, &[sum]);
            lw.s.m.ret();
            lw.s.m.optimize();
            assert!(
                lw.s.m.globals.iter().all(|g| g.name != "xcl_wt"),
                "{geometry:?} wave64={wave64} should not emit xcl_wt"
            );
            let has_barrier = lw.s.m.blocks.iter().flatten().any(|&i| {
                matches!(&lw.s.m.insts[i as usize].op, super::Op::Call(f, _) if lw.s.m.funcs[*f as usize].name == "dx.op.barrier")
            });
            assert!(!has_barrier, "{geometry:?} wave64={wave64} should not emit a barrier");
            let dxil = lw.s.finish_optimized(geometry, Some(if wave64 { 64 } else { 32 })).unwrap();
            crate::gpu::dxil::validate::validate(&dxil).expect("valid single-wave 2D/3D shader");
        }

        // Negative control: a multi-wave `[8, 8, 1]` native wave32 shader with a guest barrier
        // outside the `xcl_wt` prefix must stay whole.
        let geometry = [8, 8, 1];
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let offset = lw.shlc(tid, 2);
        let mut v = lw.s.raw_load(mem, offset, 1)[0];
        for round in 1..=20u32 {
            let b = lw.s.m.new_block();
            lw.s.m.br(b);
            lw.s.m.set_block(b);
            v = lw.addc(v, round);
            if round == 10 {
                lw.s.barrier(crate::gpu::dxil::ops::barrier::GROUP_SYNC);
            }
        }
        lw.s.raw_store(mem, offset, &[v]);
        lw.s.m.ret();
        lw.s.m.optimize();
        assert!(lw.s.m.globals.iter().any(|g| g.name == "xcl_wt"));
        assert!(lw.s.split_compute(geometry, Some(tid), 16).is_none());
    }

    /// Native wave32 dispatch splitting across single-wave 2D/3D (`[8, 4, 1]`, `[4, 4, 2]`),
    /// multi-wave 2D (`[8, 8, 1]` with `xcl_wt` prefix), and multi-wave 1D (`[128, 1, 1]`):
    /// every piece validates and GPU readback matches the whole shader and CPU reference
    /// across a 3D dispatch grid with loops, divergent branches, `(gx, gy, gz)`, and wave ops.
    #[test]
    fn dispatch_chain_native_wave32_group_shapes_match_whole() {
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        for (geometry, grid) in [
            ([8, 4, 1], [2, 2, 1]),
            ([4, 4, 2], [2, 1, 2]),
            ([8, 8, 1], [2, 2, 1]),
            ([128, 1, 1], [2, 1, 1]),
        ] {
            let total: u32 = geometry.iter().product();
            let groups: u32 = grid.iter().product();
            let cs = CsInterface { threads: geometry, ..Default::default() };
            let options = KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
            let mut lw = Lw::new(&[], &Default::default(), options, &Entry::Compute(cs));
            let (tid, [gx, gy, gz]) = lw.setup_lanes_compute(geometry, false);
            let split_tid = (geometry[1] * geometry[2] > 1 && total > 32).then_some(tid);
            let mem = lw.mems[0];
            let [wx, wy, wz] = [0, 1, 2].map(|axis| lw.s.group_id(axis));
            let gy_dim = lw.c(grid[1]);
            let gx_dim = lw.c(grid[0]);
            let row = lw.mul(wz, gy_dim);
            let row = lw.add(row, wy);
            let group = lw.mul(row, gx_dim);
            let group = lw.add(group, wx);
            let count = lw.c(total);
            let base = lw.mul(group, count);
            let index = lw.add(base, tid);
            let offset = lw.shlc(index, 2);
            let original = lw.s.raw_load(mem, offset, 1)[0];
            // Encode `(gx, gy, gz)` so any thread-coordinate mismatch fails immediately.
            let gy8 = lw.shlc(gy, 4);
            let gz16 = lw.shlc(gz, 8);
            let coord_tag = lw.or(gx, gy8);
            let coord_tag = lw.or(coord_tag, gz16);
            let mut value = lw.xor(original, coord_tag);
            let zero = lw.c(0);
            let i32 = lw.s.m.i32();
            let mode = lw.andc(tid, 3);
            let trips = lw.addc(mode, 1);
            for round in 1..=12u32 {
                let pred = lw.cur();
                let body = lw.s.m.new_block();
                let exit = lw.s.m.new_block();
                lw.s.m.br(body);
                lw.s.m.set_block(body);
                let counter = lw.s.m.phi(i32);
                let acc = lw.s.m.phi(i32);
                lw.s.m.add_incoming(counter, zero, pred);
                lw.s.m.add_incoming(acc, value, pred);
                let next = lw.addc(counter, 1);
                value = lw.add(acc, original);
                value = lw.addc(value, round);
                lw.s.m.add_incoming(counter, next, body);
                lw.s.m.add_incoming(acc, value, body);
                let again = lw.cmp(Pred::ULt, next, trips);
                lw.s.m.cond_br(again, body, exit);
                lw.s.m.set_block(exit);
                if round == 6 {
                    // Wave-local op in a middle piece: verifies wave membership survives the cut.
                    let w0 = lw.s.wave_read_lane_first(tid);
                    let wave_base = lw.andc(w0, !31);
                    value = lw.add(value, wave_base);
                }
            }
            lw.s.raw_store(mem, offset, &[value]);
            lw.s.m.ret();
            lw.s.m.optimize();

            let chain = lw.s.split_compute(geometry, split_tid, 40).expect("split wave32 group");
            assert!(chain.pieces.len() >= 3, "{geometry:?} expected >= 3 pieces, got {}", chain.pieces.len());
            let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
            crate::gpu::dxil::validate::validate(&whole).expect("valid whole fixture");

            let words = (total * groups) as usize;
            let initial: Vec<u32> = (0..words).map(|i| (i as u32).wrapping_mul(17).wrapping_add(3)).collect();
            let expected: Vec<u32> = initial
                .iter()
                .enumerate()
                .map(|(idx, &orig)| {
                    let t = idx as u32 % total;
                    let tx = t % geometry[0];
                    let ty = (t / geometry[0]) % geometry[1];
                    let tz = t / (geometry[0] * geometry[1]);
                    let tag = tx | (ty << 4) | (tz << 8);
                    let n = (t & 3) + 1;
                    let mut v = orig ^ tag;
                    for round in 1..=12u32 {
                        v = v.wrapping_add(n.wrapping_mul(orig.wrapping_add(round)));
                        if round == 6 {
                            v = v.wrapping_add(t & !31);
                        }
                    }
                    v
                })
                .collect();
            let reference = runner::dispatch(&whole, grid, &[], &initial).unwrap();
            assert_eq!(reference, expected, "whole {geometry:?}");
            let result = runner::dispatch_split(&chain, grid, &initial).unwrap();
            assert_eq!(result, expected, "split {geometry:?}");
            for most in [1, 3, 7] {
                let slabbed = runner::dispatch_split_by(&chain, grid, &initial, most).unwrap();
                assert_eq!(slabbed, expected, "split {geometry:?}, {most} groups at once");
            }
            println!(
                "CHAIN_W32 geometry={geometry:?} grid={grid:?} pieces={} scratch_words_per_group={}",
                chain.pieces.len(),
                chain.dwords_per_group
            );
        }
    }


    /// A program with the guest LDS, as the translator declares it when the
    /// console code has a DS instruction.
    fn lds_lw(geometry: [u32; 3], split: bool) -> Lw {
        let ds = crate::gpu::rdna2::encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 0), ("DATA0", 0)], None).unwrap();
        let ds = crate::gpu::rdna2::decode(&ds, 0).unwrap();
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: split, split, mem_windows: 1, sampler_base: 0 };
        let lw = Lw::new(std::slice::from_ref(&ds), &Default::default(), options, &Entry::Compute(cs));
        assert!(lw.lds.is_some());
        lw
    }

    /// One loop per round, run `(tid & 3) + 1` times by each lane: `v += trips * (x + round)`.
    fn lane_loops(lw: &mut Lw, rounds: std::ops::RangeInclusive<u32>, mut v: Value, x: Value, trips: Value) -> Value {
        let i32 = lw.s.m.i32();
        let zero = lw.c(0);
        for round in rounds {
            let pred = lw.cur();
            let body = lw.s.m.new_block();
            let exit = lw.s.m.new_block();
            lw.s.m.br(body);
            lw.s.m.set_block(body);
            let counter = lw.s.m.phi(i32);
            let acc = lw.s.m.phi(i32);
            lw.s.m.add_incoming(counter, zero, pred);
            lw.s.m.add_incoming(acc, v, pred);
            let next = lw.addc(counter, 1);
            v = lw.add(acc, x);
            v = lw.addc(v, round);
            lw.s.m.add_incoming(counter, next, body);
            lw.s.m.add_incoming(acc, v, body);
            let again = lw.cmp(Pred::ULt, next, trips);
            lw.s.m.cond_br(again, body, exit);
            lw.s.m.set_block(exit);
        }
        v
    }

    fn lds_read(lw: &mut Lw, index: Value) -> Value {
        let g = lw.lds.unwrap();
        let p = lw.s.gs_ptr(g, index);
        lw.s.m.load(p, 4)
    }

    fn lds_write(lw: &mut Lw, index: Value, v: Value) {
        let g = lw.lds.unwrap();
        let p = lw.s.gs_ptr(g, index);
        lw.s.m.store(p, v, 4);
    }

    fn guest_barrier(lw: &mut Lw) {
        lw.s.barrier(crate::gpu::dxil::ops::barrier::GROUP_SYNC);
    }

    /// Every thread enters each piece of `plan` once, at one block, and only
    /// the last piece returns: the group meets at every cut.
    fn uniform_cuts(plan: &super::Plan, m: &crate::gpu::dxil::module::Module) -> bool {
        let stage = |b| plan.blocks.iter().position(|blocks| blocks.contains(&b)).unwrap();
        let last = plan.blocks.len() - 1;
        let returns = plan.blocks[..last].iter().flatten().any(|&b| m.successors(b.0 as usize).is_empty());
        let skips = plan.edges.iter().any(|e| stage(e.to) != stage(e.from) + 1);
        let entries = (1..=last).any(|k| plan.edges.iter().filter(|e| stage(e.to) == k).map(|e| e.to).collect::<std::collections::BTreeSet<_>>().len() != 1);
        !returns && !skips && !entries
    }

    /// Negative control: without the group-uniform rule, some plan of `m` has
    /// a cut that not every thread crosses. With it, none does.
    fn cuts_only_where_the_group_meets(m: &crate::gpu::dxil::module::Module) {
        let limits = 40..=160;
        assert!(limits.clone().filter_map(|limit| m.dispatch_plan(limit, None)).any(|plan| !uniform_cuts(&plan, m)),
            "the fixture has cuts the group does not pass together");
        let plans: Vec<_> = limits.filter_map(|limit| m.dispatch_plan(limit, Some(&Default::default()))).collect();
        assert!(plans.iter().any(|plan| plan.blocks.len() >= 3));
        assert!(plans.iter().all(|plan| uniform_cuts(plan, m)), "a cut the group does not pass together");
    }

    /// The guest LDS crosses cuts: written and counted with an LDS atomic before
    /// a guest barrier, read by other threads (other halves and waves) after
    /// several cuts, written and read again across a second barrier. Lanes take
    /// different loop counts; with several waves, odd and even waves take
    /// different branches, where the group may not be cut.
    fn lds_chain(geometry: [u32; 3], split: bool) {
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let threads = geometry.iter().product::<u32>();
        let shaped = geometry[1] * geometry[2] > 1;
        let multi = threads > 64;
        let mut lw = lds_lw(geometry, split);
        let (tid, gtid) = lw.setup_lanes_compute(geometry, true);
        if !split {
            assert!(!lw.s.m.funcs.iter().any(|f| f.name == "dx.op.barrier"), "single-wave lane setup has a group barrier");
        }
        let mem = lw.mems[0];
        let group = lw.s.group_id(0);
        let count = lw.c(threads);
        let base = lw.mul(group, count);
        let index = lw.add(base, tid);
        let offset = lw.shlc(index, 2);
        let x = lw.s.raw_load(mem, offset, 1)[0];
        // the halves' exchange keeps its state in the translator's SSA, which
        // knows only the entry block here
        let peer_half = split.then(|| {
            let half = lw.half;
            lw.exchange(half)
        });
        let mode = lw.andc(tid, 3);
        let trips = lw.addc(mode, 1);
        let three = lw.c(3);
        let a = lw.mul(x, three);
        let a = lw.addc(a, 1);
        lds_write(&mut lw, tid, a);
        let counter = lw.c(4000);
        let zero = lw.c(0);
        lds_write(&mut lw, counter, zero);
        guest_barrier(&mut lw);
        let g = lw.lds.unwrap();
        let p = lw.s.gs_ptr(g, counter);
        lw.s.m.atomic_rmw(crate::gpu::dxil::module::RmwOp::Add, p, x);
        guest_barrier(&mut lw);
        let mut v = lane_loops(&mut lw, 1..=8, x, x, trips);
        let other = lw.addc(tid, 33);
        let n = lw.c(threads);
        let other = lw.bin(BinOp::URem, other, n);
        let peer = lds_read(&mut lw, other);
        let sum = lds_read(&mut lw, counter);
        v = lw.add(v, peer);
        v = lw.add(v, sum);
        if multi {
            let odd = lw.andc(tid, 64);
            let odd = lw.nz(odd);
            let (xb, yb, join) = (lw.s.m.new_block(), lw.s.m.new_block(), lw.s.m.new_block());
            lw.s.m.cond_br(odd, xb, yb);
            lw.s.m.set_block(xb);
            let vx = lane_loops(&mut lw, 20..=21, v, x, trips);
            let xe = lw.cur();
            lw.s.m.br(join);
            lw.s.m.set_block(yb);
            let vy = lane_loops(&mut lw, 30..=31, v, x, trips);
            let ye = lw.cur();
            lw.s.m.br(join);
            lw.s.m.set_block(join);
            let i32 = lw.s.m.i32();
            v = lw.s.m.phi(i32);
            lw.s.m.add_incoming(v, vx, xe);
            lw.s.m.add_incoming(v, vy, ye);
        }
        if let Some(peer_half) = peer_half {
            v = lw.add(v, peer_half);
        }
        guest_barrier(&mut lw);
        lds_write(&mut lw, tid, v);
        guest_barrier(&mut lw);
        v = lane_loops(&mut lw, 9..=16, v, x, trips);
        let last = lw.c(threads - 1);
        let mirror = lw.sub(last, tid);
        let mirrored = lds_read(&mut lw, mirror);
        v = lw.add(v, mirrored);
        if shaped {
            let five = lw.c(5);
            let y = lw.mul(gtid[1], three);
            let z = lw.mul(gtid[2], five);
            let coord = lw.add(gtid[0], y);
            let coord = lw.add(coord, z);
            v = lw.add(v, coord);
        }
        lw.s.raw_store(mem, offset, &[v]);
        lw.s.m.ret();
        lw.s.m.optimize();

        let limit = if multi { 80 } else { 56 };
        let chain = lw.s.split_compute(geometry, split.then_some(tid), limit).expect("split the LDS program");
        assert!(chain.pieces.len() >= 3, "{} pieces", chain.pieces.len());
        if multi {
            cuts_only_where_the_group_meets(&lw.s.m);
        }
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        crate::gpu::dxil::validate::validate(&whole).expect("valid unsplit fixture");
        let groups = 3;
        let words = (threads * groups) as usize;
        let input: Vec<u32> = (0..words + 16).map(|i| if i < words { (i as u32).wrapping_mul(2654435761) >> 8 } else { 0xdeadbeef }).collect();
        let mut expected = input.clone();
        for g in 0..groups as usize {
            let n = threads as usize;
            let x = &input[g * n..(g + 1) * n];
            let loops = |t: usize, rounds: std::ops::RangeInclusive<u32>| rounds.map(|r| ((t as u32 & 3) + 1).wrapping_mul(x[t].wrapping_add(r))).fold(0u32, u32::wrapping_add);
            let sum = x.iter().fold(0u32, |a, &b| a.wrapping_add(b));
            let stored: Vec<u32> = (0..n).map(|t| {
                let mut v = x[t].wrapping_add(loops(t, 1..=8));
                v = v.wrapping_add(x[(t + 33) % n].wrapping_mul(3).wrapping_add(1)).wrapping_add(sum);
                if multi { v = v.wrapping_add(loops(t, if t & 64 != 0 { 20..=21 } else { 30..=31 })); }
                if split { v = v.wrapping_add((t as u32 >> 5 & 1) ^ 1); }
                v
            }).collect();
            for t in 0..n {
                expected[g * n + t] = stored[t].wrapping_add(loops(t, 9..=16)).wrapping_add(stored[n - 1 - t]);
                if shaped {
                    let [width, height, _] = geometry;
                    let lane = t as u32;
                    let coord = lane % width + 3 * (lane / width % height) + 5 * (lane / (width * height));
                    expected[g * n + t] = expected[g * n + t].wrapping_add(coord);
                }
            }
        }
        let reference = runner::dispatch(&whole, [groups, 1, 1], &[], &input).unwrap();
        assert_eq!(reference, expected, "whole program, {geometry:?}");
        let result = runner::dispatch_split(&chain, [groups, 1, 1], &input).unwrap();
        assert_eq!(result, expected, "split program, {geometry:?}");
        println!("CHAIN_LDS group={geometry:?} split={split} pieces={} scratch_dwords_per_group={} checked_words={words} guards=16", chain.pieces.len(), chain.dwords_per_group);
    }

    #[test]
    fn dispatch_chain_lds_wave32() { lds_chain([32, 1, 1], false); }

    #[test]
    fn dispatch_chain_split_lds_wave32_8x4x1() { lds_chain([8, 4, 1], false); }

    #[test]
    fn dispatch_chain_split_lds_wave32_4x8x1() { lds_chain([4, 8, 1], false); }

    #[test]
    fn dispatch_chain_split_lds_wave32_2x4x4() { lds_chain([2, 4, 4], false); }

    #[test]
    fn dispatch_chain_lds_wave64_split() { lds_chain([64, 1, 1], true); }

    #[test]
    fn dispatch_chain_split_lds_wave64_8x4x2() { lds_chain([8, 4, 2], true); }

    /// Four hardware waves (two split console wave64s, no LDS) meet at early-exit-safe barriers
    /// (`Lw::safe_barrier_sync`) between loops whose trips differ by wave and branches taken by
    /// one console wave, so the plan cuts where the waves do not pass together. The barrier's
    /// words cross the cuts: between the last two barriers they count the four waves, after the
    /// last they hold its generation, and every result is the whole program's.
    #[test]
    fn dispatch_chain_safe_barrier_crosses_cuts() {
        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let geometry = [128, 1, 1];
        let barrier = crate::gpu::rdna2::encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap();
        let barrier = crate::gpu::rdna2::decode(&barrier, 0).unwrap();
        let cs = CsInterface { threads: geometry, ..Default::default() };
        let options = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };
        let mut lw = Lw::new(std::slice::from_ref(&barrier), &Default::default(), options, &Entry::Compute(cs));
        assert!(lw.lds.is_none() && lw.s.m.globals.iter().any(|g| g.name == "xcl_bar"));
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        lw.safe_barrier_init();
        let (bar, at) = lw.safe_bar.unwrap();
        let mem = lw.mems[0];
        let group = lw.s.group_id(0);
        let count = lw.c(128);
        let base = lw.mul(group, count);
        let index = lw.add(base, tid);
        let offset = lw.shlc(index, 2);
        let x = lw.s.raw_load(mem, offset, 1)[0];
        let wave = lw.lshrc(tid, 5);
        let trips = lw.andc(wave, 3);
        let trips = lw.addc(trips, 1);
        let mut v = x;
        // (the barrier reads a translator variable: its blocks are the translator's, `Lw::block`)
        fn wave_loops(lw: &mut Lw, rounds: std::ops::RangeInclusive<u32>, mut v: Value, x: Value, trips: Value) -> Value {
            let i32 = lw.s.m.i32();
            for round in rounds {
                let zero = lw.c(0);
                let pred = lw.cur();
                let (body, exit) = (lw.block(Some(2)), lw.block(Some(1)));
                lw.br(body);
                lw.s.m.set_block(body);
                let counter = lw.s.m.phi(i32);
                let acc = lw.s.m.phi(i32);
                lw.s.m.add_incoming(counter, zero, pred);
                lw.s.m.add_incoming(acc, v, pred);
                let next = lw.addc(counter, 1);
                v = lw.add(acc, x);
                v = lw.addc(v, round);
                lw.s.m.add_incoming(counter, next, body);
                lw.s.m.add_incoming(acc, v, body);
                let again = lw.cmp(Pred::ULt, next, trips);
                lw.cond_br(again, body, exit);
                lw.s.m.set_block(exit);
            }
            v
        }
        for (k, rounds) in [1..=6, 7..=12, 13..=18].into_iter().enumerate() {
            v = wave_loops(&mut lw, rounds, v, x, trips);
            let second = lw.andc(tid, 64);
            let second = lw.nz(second);
            let (yes, no, join) = (lw.block(Some(1)), lw.block(Some(1)), lw.block(Some(2)));
            lw.cond_br(second, yes, no);
            lw.s.m.set_block(yes);
            let vy = wave_loops(&mut lw, 40..=43, v, x, trips);
            let ye = lw.cur();
            lw.br(join);
            lw.s.m.set_block(no);
            let vn = wave_loops(&mut lw, 50..=51, v, x, trips);
            let ne = lw.cur();
            lw.br(join);
            lw.s.m.set_block(join);
            let i32 = lw.s.m.i32();
            v = lw.s.m.phi(i32);
            lw.s.m.add_incoming(v, vy, ye);
            lw.s.m.add_incoming(v, vn, ne);
            if k == 2 {
                let alive = lw.c(at);
                let alive = lw.s.gs_ptr(bar, alive);
                let alive = lw.s.m.load(alive, 4);
                let seven = lw.c(7);
                let alive = lw.mul(alive, seven);
                v = lw.add(v, alive);
            }
            lw.safe_barrier_sync();
        }
        let state = lw.c(at + 1);
        let state = lw.s.gs_ptr(bar, state);
        let state = lw.s.m.load(state, 4);
        v = lw.add(v, state);
        lw.s.raw_store(mem, offset, &[v]);
        lw.safe_barrier_exit();
        lw.s.m.ret();
        lw.s.m.optimize();

        let limit = (40..=240).step_by(8).find(|&limit| {
            lw.s.m.dispatch_plan(limit, None).is_some_and(|plan| plan.blocks.len() >= 3 && !uniform_cuts(&plan, &lw.s.m))
        }).expect("cuts the waves do not pass together");
        let chain = lw.s.split_compute(geometry, Some(tid), limit).expect("split the safe-barrier program");
        assert!(chain.pieces.len() >= 3, "{} pieces", chain.pieces.len());
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        crate::gpu::dxil::validate::validate(&whole).expect("valid unsplit fixture");
        let groups = 3;
        let words = (128 * groups) as usize;
        let input: Vec<u32> = (0..words + 16).map(|i| if i < words { (i as u32).wrapping_mul(2654435761) >> 8 } else { 0xdeadbeef }).collect();
        let mut expected = input.clone();
        for (i, e) in expected.iter_mut().enumerate().take(words) {
            let t = (i % 128) as u32;
            let (x, trips) = (input[i], (t >> 5 & 3) + 1);
            let loops = |rounds: std::ops::RangeInclusive<u32>| rounds.map(|r| trips.wrapping_mul(x.wrapping_add(r))).fold(0u32, u32::wrapping_add);
            let branch = || if t & 64 != 0 { loops(40..=43) } else { loops(50..=51) };
            let mut v = x;
            for rounds in [1..=6, 7..=12, 13..=18] {
                v = v.wrapping_add(loops(rounds)).wrapping_add(branch());
            }
            // four waves alive, and three barriers passed with none waiting
            *e = v.wrapping_add(4 * 7).wrapping_add(3 << 12);
        }
        let reference = runner::dispatch(&whole, [groups, 1, 1], &[], &input).unwrap();
        assert_eq!(reference, expected, "whole program");
        let result = runner::dispatch_split(&chain, [groups, 1, 1], &input).unwrap();
        assert_eq!(result, expected, "split program");
        println!("CHAIN_SAFE_BARRIER limit={limit} pieces={} scratch_dwords_per_group={} checked_words={words} guards=16", chain.pieces.len(), chain.dwords_per_group);
    }

    #[test]
    fn dispatch_chain_split_refuses_two_wave32s() {
        let geometry = [8, 8, 1];
        let mut lw = lds_lw(geometry, false);
        let (tid, _) = lw.setup_lanes_compute(geometry, true);
        let value = lane_loops(&mut lw, 1..=16, tid, tid, tid);
        let mem = lw.mems[0];
        let offset = lw.shlc(tid, 2);
        lw.s.raw_store(mem, offset, &[value]);
        lw.s.m.ret();
        lw.s.m.optimize();
        assert!(lw.s.m.dispatch_plan(56, None).is_some(), "fixture has cuts");
        assert!(lw.s.split_compute(geometry, None, 56).is_none());
    }

    #[test]
    fn dispatch_chain_lds_two_wave64s() { lds_chain([128, 1, 1], true); }

    #[test]
    fn dispatch_chain_lds_three_wave64s() { lds_chain([192, 1, 1], true); }

    #[test]
    fn dispatch_chain_lds_four_wave64s() { lds_chain([256, 1, 1], true); }

    /// Guest wave 0 returns early and the other waves meet at guest barriers
    /// afterwards. A cut after the return would leave wave 0 waiting at the
    /// piece exit while the others wait at a guest barrier: the plan keeps
    /// everything from the return on in the last piece.
    #[test]
    fn dispatch_chain_lds_cuts_before_a_guest_wave_returns() {
        let threads = 256;
        let geometry = [threads, 1, 1];
        let mut lw = lds_lw(geometry, true);
        let (tid, _) = lw.setup_lanes_compute(geometry, false);
        let mem = lw.mems[0];
        let group = lw.s.group_id(0);
        let count = lw.c(threads);
        let base = lw.mul(group, count);
        let index = lw.add(base, tid);
        let offset = lw.shlc(index, 2);
        let x = lw.s.raw_load(mem, offset, 1)[0];
        let mode = lw.andc(tid, 3);
        let trips = lw.addc(mode, 1);
        lds_write(&mut lw, tid, x);
        guest_barrier(&mut lw);
        let mut v = lane_loops(&mut lw, 1..=14, x, x, trips);
        let wave = lw.lshrc(tid, 6);
        let first = lw.cmpc(Pred::Eq, wave, 0);
        let (exit, live) = (lw.s.m.new_block(), lw.s.m.new_block());
        lw.s.m.cond_br(first, exit, live);
        lw.s.m.set_block(exit);
        lw.s.raw_store(mem, offset, &[v]);
        lw.s.m.ret();
        lw.s.m.set_block(live);
        v = lane_loops(&mut lw, 15..=16, v, x, trips);
        guest_barrier(&mut lw);
        lds_write(&mut lw, tid, v);
        guest_barrier(&mut lw);
        v = lane_loops(&mut lw, 17..=18, v, x, trips);
        let other = lw.c(255);
        let other = lw.sub(other, tid);
        let peer = lds_read(&mut lw, other);
        v = lw.add(v, peer);
        lw.s.raw_store(mem, offset, &[v]);
        lw.s.m.ret();
        lw.s.m.optimize();

        let limit = 64;
        let m = &lw.s.m;
        let ret = |b: &super::Block| m.successors(b.0 as usize).is_empty();
        let barrier = |b: &super::Block| m.blocks[b.0 as usize].iter().any(|&i| matches!(&m.insts[i as usize].op,
            super::Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.barrier"));
        // the guest barriers that wave 0 skips by returning
        let fork = (0..m.blocks.len()).find(|&b| { let s = m.successors(b); s.len() == 2 && s.iter().any(ret) }).unwrap();
        let mut after = std::collections::BTreeSet::new();
        let mut work = m.successors(fork);
        while let Some(b) = work.pop() {
            if after.insert(b) { work.extend(m.successors(b.0 as usize)); }
        }
        // one of them in a piece that wave 0 still has to pass
        let late_barrier = |plan: &super::Plan| plan.blocks[..plan.blocks.len() - 1].iter().flatten()
            .any(|b| after.contains(b) && barrier(b));
        assert!((40..=160).filter_map(|limit| m.dispatch_plan(limit, None)).any(|plan| late_barrier(&plan)),
            "the negative control cuts after the return");
        assert!((40..=160).filter_map(|limit| m.dispatch_plan(limit, Some(&Default::default()))).all(|plan| !late_barrier(&plan)));
        cuts_only_where_the_group_meets(m);
        let plan = m.dispatch_plan(limit, Some(&Default::default())).unwrap();
        assert!(plan.blocks.len() >= 3, "{} pieces", plan.blocks.len());

        if !runner::wave32_supported().unwrap_or(false) {
            runner::skip_test("no wave32 GPU");
            return;
        }
        let chain = lw.s.split_compute(geometry, Some(tid), limit).expect("split before the return");
        assert_eq!(chain.pieces.len(), plan.blocks.len());
        let whole = lw.s.finish_optimized(geometry, Some(32)).unwrap();
        let input: Vec<u32> = (0..512 + 16).map(|i| if i < 512 { i * 7 + 3 } else { 0xdeadbeef }).collect();
        let mut expected = input.clone();
        for g in 0..2 {
            let x = &input[g * 256..(g + 1) * 256];
            let loops = |t: usize, rounds: std::ops::RangeInclusive<u32>| rounds.map(|r| ((t as u32 & 3) + 1) * (x[t] + r)).sum::<u32>();
            let stored: Vec<u32> = (0..256).map(|t| x[t] + loops(t, 1..=14) + loops(t, 15..=16)).collect();
            for t in 0..256 {
                expected[g * 256 + t] = if t < 64 { x[t] + loops(t, 1..=14) }
                    else { stored[t] + loops(t, 17..=18) + if 255 - t < 64 { x[255 - t] } else { stored[255 - t] } };
            }
        }
        let reference = runner::dispatch(&whole, [2, 1, 1], &[], &input).unwrap();
        assert_eq!(reference, expected, "whole program");
        assert_eq!(runner::dispatch_split(&chain, [2, 1, 1], &input).unwrap(), expected, "split program");
    }

    /// Another guest wave may poll the LDS in a loop (with an atomic or a
    /// plain load) until a write that a cut would defer: such a group of
    /// several waves stays whole. One wave cannot wait for another.
    #[test]
    fn dispatch_chain_lds_poll_loop_keeps_several_waves_whole() {
        for (threads, looped, atomic) in [(128, true, true), (128, true, false), (128, false, true), (64, true, true), (64, true, false)] {
            let geometry = [threads, 1, 1];
            let mut lw = lds_lw(geometry, true);
            let (tid, _) = lw.setup_lanes_compute(geometry, false);
            let mem = lw.mems[0];
            let offset = lw.shlc(tid, 2);
            let x = lw.s.raw_load(mem, offset, 1)[0];
            let mode = lw.andc(tid, 3);
            let trips = lw.addc(mode, 1);
            let mut v = lane_loops(&mut lw, 1..=6, x, x, trips);
            let g = lw.lds.unwrap();
            let zero = lw.c(0);
            let p = lw.s.gs_ptr(g, zero);
            if looped {
                let pred = lw.cur();
                let body = lw.s.m.new_block();
                let exit = lw.s.m.new_block();
                lw.s.m.br(body);
                lw.s.m.set_block(body);
                let i32 = lw.s.m.i32();
                let old = lw.s.m.phi(i32);
                lw.s.m.add_incoming(old, zero, pred);
                let got = if atomic { lw.s.m.atomic_rmw(crate::gpu::dxil::module::RmwOp::Add, p, zero) } else { lw.s.m.load(p, 4) };
                lw.s.m.add_incoming(old, got, body);
                let wait = lw.cmp(Pred::ULt, got, x);
                lw.s.m.cond_br(wait, body, exit);
                lw.s.m.set_block(exit);
                v = lw.add(v, old);
            } else {
                let got = lw.s.m.atomic_rmw(crate::gpu::dxil::module::RmwOp::Add, p, x);
                v = lw.add(v, got);
            }
            v = lane_loops(&mut lw, 7..=12, v, x, trips);
            lw.s.raw_store(mem, offset, &[v]);
            lw.s.m.ret();
            lw.s.m.optimize();
            let chain = lw.s.split_compute(geometry, Some(tid), 48);
            // one guest wave cannot wait for another
            assert_eq!(chain.is_some(), !(looped && threads > 64), "{threads} threads, LDS polled in a loop: {looped}, atomic: {atomic}");
        }
    }
}

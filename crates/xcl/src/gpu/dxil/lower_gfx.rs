//! Vertex and pixel shader entries for the direct translator (the recompiler's
//! `Mode::Vertex` / `Mode::Pixel`, `recomp/emit.rs` `finish` / `export_graphics`
//! / `interp`): signatures declared exactly as the HLSL entry structs declare
//! them (so they pack and link alike, also against an HLSL-path partner stage),
//! initial VGPRs from the inputs, exports into output temporaries stored once
//! at the end (unwritten components are 0, as `(XclOut)0`), `v_interp_*` as
//! the PC rasteriser's interpolated inputs, and the PS `discard` of lanes
//! without a DONE export.

use std::collections::{BTreeMap, HashMap};

use super::graphics::{CompType as GCt, GraphicsIo, Interp, SemKind, Sig, SigElement as GSig};
use super::lower::{err, LResult, Lw};
use super::module::{CastOp, Pred, Value};
use crate::gpu::dxbc::SigElement;
use crate::gpu::rdna2::{self, Decoded};
use crate::gpu::recomp::{elements_at, ps_attribute_slot, ps_input_vgpr, ps_slot_attribute, ranked, vs_param_register, PsInterface, VsInterface};

/// An output element: its signature handle, components and the temporaries holding them.
pub struct GfxOut {
    pub sig: Sig,
    pub comps: u8,
    pub float: bool,
    pub vars: Vec<u32>,
}

pub struct GfxCtx {
    pub io: GraphicsIo,
    pub vs: Option<VsInterface>,
    pub ps: Option<PsInterface>,
    /// VS: SV_Position, then the params `p<k>` (`ranked(outputs, true)`)
    pub pos: Option<GfxOut>,
    pub params: Vec<GfxOut>,
    /// PS: the inputs `a<k>` (`ranked(inputs, false)`): `(sig, component_type, start_chan, cols)`,
    /// SV_Target<i> by index, depth
    pub ps_in: Vec<(Sig, u32, u8, u8)>,
    pub targets: BTreeMap<u32, (GfxOut, u32)>,
    pub depth: Option<GfxOut>,
    /// PS: SV_Coverage output (declared on finish only when an `exp mrtz` writes the sample mask)
    pub has_coverage: bool,
    pub ps_writes_mask: bool,
    pub mask_var: u32,
    /// PS: DONE=1 / VM=1 export tracking (`live_vm_var` wins whenever any VM=1 export exists)
    pub ps_done: bool,
    pub ps_vm: bool,
    pub live_var: u32,
    pub live_vm_var: u32,
}

fn gct(component_type: u32) -> GCt {
    match component_type {
        1 => GCt::U32,
        2 => GCt::I32,
        _ => GCt::F32,
    }
}

/// Components of an output element: clip / cull distances by their mask, the rest 4.
fn out_comps(e: &SigElement) -> u8 {
    if matches!(e.system_value, 2 | 3) {
        8 - e.mask.leading_zeros() as u8
    } else {
        4
    }
}

/// Compact, console-register-preserving placement of a user signature element (`system_value == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PackedElem {
    /// DXIL signature row (`1..`, after `SV_Position` at row 0).
    pub reg: u32,
    /// First console channel (`0..4`) covered by this element (`mask.trailing_zeros()`).
    pub start_chan: u8,
    /// Number of contiguous DXIL columns (`1..=4`) covering `mask`.
    pub cols: u8,
}

/// Whether console-register packing saves at least one signature row over unpacked 4-comp elements
/// (i.e. two or more user inputs share a console register with compatible interpolation class).
pub(crate) fn ps_needs_packed_isg1(ps_inputs: &[SigElement]) -> bool {
    let user = ranked(ps_inputs, false);
    if user.len() <= 1 {
        return false;
    }
    let layout = packed_user_layout(&user);
    let max_reg = layout.iter().map(|p| p.reg).max().unwrap_or(0);
    (max_reg as usize) < user.len()
}

/// Deterministic, console-register-preserving layout for `ranked(sig, false)` user elements.
///
/// Groups elements sharing `(e.register, e.component_type == 3)` into the same dense DXIL row
/// (`1, 2, ...`, after `SV_Position` at row 0), placing each element at its console start column
/// `mask.trailing_zeros()` with width covering its mask span (`hi - start + 1`).
///
/// Because `setup_pixel` derives `Interp` purely from `(e.register, e.component_type == 3)`
/// (`ps_slot_attribute` maps by `e.register`), elements in the same row are guaranteed to have
/// identical `Interp` modes while using only `SigElement` fields so MS OSG1 and PS ISG1 compute
/// the bit-for-bit identical placement. Overlapping spans fall back cleanly to a fresh row.
pub(crate) fn packed_user_layout(elems: &[&SigElement]) -> Vec<PackedElem> {
    let mut group_row: HashMap<(u32, bool), u32> = HashMap::new();
    let mut row_used: Vec<u8> = vec![0xF]; // row 0 reserved for SV_Position
    let mut out = Vec::with_capacity(elems.len());
    for e in elems {
        let raw_m = e.mask & 0xF;
        let (start_chan, cols) = if raw_m == 0 {
            (0u8, 4u8)
        } else {
            let s = raw_m.trailing_zeros() as u8;
            let hi = 7 - raw_m.leading_zeros() as u8;
            (s, hi - s + 1)
        };
        let span_mask = (((1u16 << cols) - 1) as u8) << start_chan;
        let key = (e.register, e.component_type == 3);
        let placed = if let Some(&r) = group_row.get(&key) {
            if row_used[r as usize] & span_mask == 0 {
                row_used[r as usize] |= span_mask;
                PackedElem { reg: r, start_chan, cols }
            } else {
                let r = row_used.len() as u32;
                row_used.push(0xF);
                PackedElem { reg: r, start_chan: 0, cols: 4 }
            }
        } else {
            let r = row_used.len() as u32;
            row_used.push(span_mask);
            group_row.insert(key, r);
            PackedElem { reg: r, start_chan, cols }
        };
        out.push(placed);
    }
    out
}

impl Lw {
    fn gfx(&mut self) -> &mut GfxCtx {
        self.gfx.as_mut().expect("graphics entry")
    }

    fn out_vars(&mut self, n: u8) -> Vec<u32> {
        let z = self.c(0);
        (0..n)
            .map(|_| {
                let t = self.tmp_var();
                self.wr(t, z);
                t
            })
            .collect()
    }

    /// Lane setup of the graphics stages (the HLSL VS / PS entry's): a wave64 program
    /// uses the hardware lane; a wave32 program in 64-lane hardware runs each half as
    /// its own wave (`xcl_w32`, `xcl_half`).
    pub fn setup_lanes_gfx(&mut self) {
        let hw = self.s.wave_lane_index();
        if self.wave64 {
            self.lane = hw;
        } else {
            let n = self.s.wave_lane_count();
            let w32 = self.cmpc(Pred::UGt, n, 32);
            let h = self.lshrc(hw, 5);
            let z = self.c(0);
            let half = self.sel(w32, h, z);
            let hnz = self.nz(half);
            self.gfx_half = Some(hnz);
            self.lane = self.andc(hw, 31);
        }
        let lane = self.lane;
        self.lane31 = self.andc(lane, 31);
        self.upper = self.cmpc(Pred::UGe, lane, 32);
        self.half = self.lshrc(lane, 5);
    }

    /// VS entry: signatures, initial registers.
    pub fn setup_vertex(&mut self, vs: &VsInterface, used_vgprs: &std::collections::BTreeSet<u64>) {
        let mut io = GraphicsIo::new(super::container::Stage::Vertex);
        let inputs: Vec<SigElement> = vs.inputs.iter().filter(|e| e.system_value == 0 && !e.name.starts_with("SV_")).cloned().collect();
        let mut attr: HashMap<u32, Sig> = HashMap::new();
        for e in &inputs {
            let s = io.input(GSig::user(&e.name, e.index, gct(e.component_type), 4));
            attr.insert(e.register, s);
        }
        let vid = io.input(GSig::new("SV_VertexID", 0, SemKind::VertexId, GCt::U32, 1));
        let iid = io.input(GSig::new("SV_InstanceID", 0, SemKind::InstanceId, GCt::U32, 1));
        let pos_sig = io.output(GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4));
        let mut outs = Vec::new();
        for e in ranked(&vs.outputs, true) {
            let n = out_comps(e);
            let kind = match e.system_value {
                2 => SemKind::ClipDistance,
                3 => SemKind::CullDistance,
                _ => SemKind::Arbitrary,
            };
            let s = io.output(GSig::new(&e.name, e.index, kind, gct(e.component_type), n));
            outs.push((s, n, e.component_type == 3));
        }
        // initial VGPRs: v0 = vertex id, v3 = instance id, the fetch shader's attribute VGPRs
        let mut vgpr = HashMap::new();
        let vidv = io.load_input(&mut self.s, vid, 0, 0);
        let iidv = io.load_input(&mut self.s, iid, 0, 0);
        for &v in used_vgprs {
            let sv_at = vs.inputs.iter().find(|e| matches!(e.system_value, 6 | 8) && vs.input_vgpr(e.register) == Some(v));
            let val = if v == 0 {
                Some(vidv)
            } else if v == 3 {
                Some(iidv)
            } else if let Some(e) = sv_at {
                Some(if e.system_value == 6 { vidv } else { iidv })
            } else {
                inputs.iter().find_map(|e| {
                    vs.input_vgpr(e.register).filter(|&b| v >= b && v < b + 4).map(|b| (attr[&e.register], (v - b) as u8))
                }).map(|(s, c)| {
                    let x = io.load_input(&mut self.s, s, 0, c);
                    let i32 = self.s.m.i32();
                    self.s.m.bitcast(x, i32)
                })
            };
            if let Some(x) = val {
                vgpr.insert(v as u32, x);
            }
        }
        self.gfx_common_init(vgpr);
        let pos = GfxOut { sig: pos_sig, comps: 4, float: true, vars: self.out_vars(4) };
        let params = outs.into_iter().map(|(sig, n, float)| GfxOut { sig, comps: n, float, vars: self.out_vars(n) }).collect();
        self.gfx = Some(GfxCtx { io, vs: Some(vs.clone()), ps: None, pos: Some(pos), params, ps_in: Vec::new(), targets: BTreeMap::new(), depth: None, has_coverage: false, ps_writes_mask: false, mask_var: 0, ps_done: false, ps_vm: false, live_var: 0, live_vm_var: 0 });
    }

    /// PS entry: signatures, initial registers (`modes`: the interpolation of each
    /// attribute from the I/J pair its `v_interp` uses, `emit::ps_attr_modes`).
    /// When `pack_inputs` is true and console inputs share registers, user inputs are
    /// narrowed and packed via [`packed_user_layout`] to match 1-pass native MS OSG1.
    pub fn setup_pixel(&mut self, ps: &PsInterface, modes: &BTreeMap<u32, String>, pack_inputs: bool) {
        let mut io = GraphicsIo::new(super::container::Stage::Pixel);
        let conservative = ps.outputs.iter().any(|e| matches!(e.system_value, 67 | 68));
        let mut pos_e = GSig::new("SV_Position", 0, SemKind::Position, GCt::F32, 4);
        if conservative {
            pos_e = pos_e.interp(Interp::LinearNoperspectiveCentroid);
        }
        let pos = io.input(pos_e);
        let user_inputs = ranked(&ps.inputs, false);
        let packed = (pack_inputs && ps_needs_packed_isg1(&ps.inputs)).then(|| packed_user_layout(&user_inputs));
        let mut ps_in = Vec::new();
        for (k, e) in user_inputs.iter().enumerate() {
            let attr = ps_slot_attribute(ps, k);
            let m = attr.and_then(|a| modes.get(&(a as u32))).cloned().unwrap_or_default();
            let float = e.component_type == 3;
            let interp = if !float {
                Interp::Constant
            } else {
                match m.as_str() {
                    "sample" => Interp::LinearSample,
                    "centroid" => Interp::LinearCentroid,
                    "noperspective" => Interp::LinearNoperspective,
                    "noperspective centroid" => Interp::LinearNoperspectiveCentroid,
                    "noperspective sample" => Interp::LinearNoperspectiveSample,
                    "nointerpolation" => Interp::Constant,
                    _ => Interp::Linear,
                }
            };
            let (sig_elem, start_chan, cols) = if let Some(ref lay) = packed {
                let p = lay[k];
                (GSig::user(&e.name, e.index, gct(e.component_type), p.cols).at(p.reg, p.start_chan).interp(interp), p.start_chan, p.cols)
            } else {
                (GSig::user(&e.name, e.index, gct(e.component_type), 4).interp(interp), 0u8, 4u8)
            };
            let s = io.input(sig_elem);
            ps_in.push((s, e.component_type, start_chan, cols));
        }
        // DXIL wants SV_IsFrontFace as uint (`bool` in HLSL becomes uint 0 / 0xFFFFFFFF)
        let ff = (ps.input_ena >> 12 & 1 == 1).then(|| io.input(GSig::new("SV_IsFrontFace", 0, SemKind::IsFrontFace, GCt::U32, 1).interp(Interp::Constant)));
        let mut targets = BTreeMap::new();
        let mut depth = None;
        let mut has_coverage = false;
        for e in &ps.outputs {
            match e.system_value {
                64 => {
                    let s = io.output(GSig::new("SV_Target", e.index, SemKind::Target, gct(e.component_type), 4));
                    targets.insert(e.index, (GfxOut { sig: s, comps: 4, float: e.component_type == 3, vars: Vec::new() }, e.component_type));
                }
                65 | 67 | 68 => {
                    let kind = match e.system_value {
                        65 => SemKind::Depth,
                        67 => SemKind::DepthGreaterEqual,
                        _ => SemKind::DepthLessEqual,
                    };
                    let s = io.output(GSig::new(match kind {
                        SemKind::Depth => "SV_Depth",
                        SemKind::DepthGreaterEqual => "SV_DepthGreaterEqual",
                        _ => "SV_DepthLessEqual",
                    }, 0, kind, GCt::F32, 1));
                    depth = Some(GfxOut { sig: s, comps: 1, float: true, vars: Vec::new() });
                }
                66 => has_coverage = true,
                _ => {}
            }
        }
        // initial VGPRs: the system values SPI_PS_INPUT_ENA enables
        let mut vgpr = HashMap::new();
        let sys = |bit: u32| ps_input_vgpr(ps.input_ena, bit);
        for (bit, c) in [(8u32, 0u8), (9, 1), (10, 2), (11, 3)] {
            if let Some(v) = sys(bit) {
                let x = io.load_input(&mut self.s, pos, 0, c);
                let i32 = self.s.m.i32();
                vgpr.insert(v as u32, self.s.m.bitcast(x, i32));
            }
        }
        if let (Some(v), Some(ff)) = (sys(12), ff) {
            let x = io.load_input(&mut self.s, ff, 0, 0);
            let b = self.nz(x);
            let one = self.c(0x3F80_0000);
            let z = self.c(0);
            vgpr.insert(v as u32, self.sel(b, one, z));
        }
        if let Some(v) = sys(14) {
            vgpr.insert(v as u32, io.coverage(&mut self.s));
        }
        self.gfx_common_init(vgpr);
        for (o, _) in targets.values_mut() {
            o.vars = self.out_vars(4);
        }
        if let Some(d) = depth.as_mut() {
            d.vars = self.out_vars(1);
        }
        let mask_var = self.tmp_var();
        let all_samples = self.c(0xFFFF_FFFF);
        self.wr(mask_var, all_samples);
        let live_var = self.tmp_var();
        let live_vm_var = self.tmp_var();
        let f = self.c(0);
        self.wr(live_var, f);
        self.wr(live_vm_var, f);
        self.gfx = Some(GfxCtx { io, vs: None, ps: Some(ps.clone()), pos: None, params: Vec::new(), ps_in, targets, depth, has_coverage, ps_writes_mask: false, mask_var, ps_done: false, ps_vm: false, live_var, live_vm_var });
    }

    /// SGPRs from `io`, SCC 0, EXEC = `ballot(true)`.
    fn gfx_common_init(&mut self, vgpr: HashMap<u32, Value>) {
        let zero = self.c(0);
        let mut sgpr = HashMap::new();
        sgpr.insert(super::lower::VAR_SCC, zero);
        let t = self.s.m.i1c(true);
        let (lo, hi) = self.ballot(t);
        sgpr.insert(126, lo);
        sgpr.insert(127, hi);
        self.init.compute = Some(super::lower::ComputeInit { sgpr, vgpr, zero });
    }

    /// The end of a graphics stage: the PS discard, then every output component.
    pub fn finish_gfx(&mut self) {
        let mut g = self.gfx.take().expect("graphics entry");
        if g.ps_vm || g.ps_done {
            let live = self.rd(if g.ps_vm { g.live_vm_var } else { g.live_var });
            let dead = self.cmpc(Pred::Eq, live, 0);
            g.io.discard(&mut self.s, dead);
        }
        if g.ps.is_some() && !g.ps_writes_mask && g.targets.is_empty() && g.depth.is_none() {
            let s = g.io.output(GSig::new("SV_Target", 7, SemKind::Target, GCt::F32, 4));
            let z = self.c(0);
            let zf = self.f(z);
            for c in 0..4u8 {
                g.io.store_output(&mut self.s, s, 0, c, zf);
            }
        }
        let mut all: Vec<&GfxOut> = Vec::new();
        all.extend(g.pos.iter());
        all.extend(g.params.iter());
        all.extend(g.targets.values().map(|(o, _)| o));
        all.extend(g.depth.iter());
        let stores: Vec<(Sig, u8, bool, u32)> = all.iter().flat_map(|o| o.vars.iter().enumerate().map(move |(c, &v)| (o.sig, c as u8, o.float, v))).collect();
        for (sig, c, float, var) in stores {
            let v = self.rd(var);
            let v = if float { self.f(v) } else { v };
            g.io.store_output(&mut self.s, sig, 0, c, v);
        }
        if g.ps_writes_mask {
            let sig = g.io.output(GSig::new("SV_Coverage", 0, SemKind::Coverage, GCt::U32, 1));
            let v = self.rd(g.mask_var);
            g.io.store_output(&mut self.s, sig, 0, 0, v);
        }
        self.gfx = Some(g);
    }

    /// `out[c] = v` in active lanes.
    fn set_out(&mut self, var: u32, v: Value) {
        let a = self.act();
        let old = self.rd(var);
        let n = self.sel(a, v, old);
        self.wr(var, n);
    }

    /// Graphics exports (`export_graphics`).
    pub fn export_gfx(&mut self, d: &Decoded, en: u64, tgt: u64, compr: bool, srcs: &[Value]) -> LResult<()> {
        let done = Self::fv(d, "DONE") == 1;
        let vm = Self::fv(d, "VM") == 1;
        let enabled = |c: usize| if compr { en >> (c / 2 * 2) & 3 != 0 } else { en >> c & 1 == 1 };
        let comp = |lw: &mut Lw, c: usize| -> Value {
            if compr {
                let r = srcs[c / 2];
                if c % 2 == 0 {
                    lw.andc(r, 0xFFFF)
                } else {
                    lw.lshrc(r, 16)
                }
            } else {
                srcs[c]
            }
        };
        let pixel = self.gfx().ps.is_some();
        if !pixel {
            match tgt {
                12 => {
                    let vars = self.gfx().pos.as_ref().expect("pos").vars.clone();
                    for (c, &var) in vars.iter().enumerate() {
                        if enabled(c) {
                            let v = comp(self, c);
                            self.set_out(var, v);
                        }
                    }
                }
                13..=15 => {}
                32..=63 => {
                    let vs = self.gfx().vs.clone().expect("vs");
                    let k = (tgt - 32) as usize;
                    let at = vs_param_register(&vs, k).map(|r| elements_at(&vs.outputs, true, r)).unwrap_or_default();
                    for j in at {
                        let (vars, n) = {
                            let o = &self.gfx().params[j];
                            (o.vars.clone(), o.comps)
                        };
                        for c in 0..n as usize {
                            if enabled(c) {
                                let v = comp(self, c);
                                self.set_out(vars[c], v);
                            }
                        }
                    }
                }
                _ => return err(d, "export target"),
            }
            return Ok(());
        }
        match tgt {
            0..=7 => {
                let t = self.gfx().targets.get(&(tgt as u32)).map(|(o, ct)| (o.vars.clone(), *ct));
                if let Some((vars, ct)) = t {
                    for (c, &var) in vars.iter().enumerate() {
                        if !enabled(c) {
                            continue;
                        }
                        let raw = comp(self, c);
                        let v = match (ct, compr) {
                            (3, true) => {
                                let f = self.s.f16_to_f32(raw);
                                self.bits(f)
                            }
                            (2, true) => self.sx16(raw),
                            _ => raw,
                        };
                        self.set_out(var, v);
                    }
                }
            }
            8 => {
                let dv = self.gfx().depth.as_ref().map(|o| o.vars[0]);
                if let (true, Some(var)) = (en & 1 == 1, dv) {
                    self.set_out(var, srcs[0]);
                }
                // the sample mask: z of the 32-bit formats, VSRC1 [15:0] of the compressed one
                // (Mesa, ac_nir_lower_ps_late.c, emit_ps_mrtz_export)
                if enabled(2) && self.gfx().has_coverage {
                    let mv = self.gfx().mask_var;
                    self.gfx().ps_writes_mask = true;
                    let v = comp(self, 2);
                    self.set_out(mv, v);
                }
            }
            9 => {}
            _ => return err(d, "export target"),
        }
        if vm {
            self.gfx().ps_vm = true;
            let lv = self.gfx().live_vm_var;
            let a = self.act();
            let (one, z) = (self.c(1), self.c(0));
            let v = self.sel(a, one, z);
            self.wr(lv, v);
        }
        if done {
            self.gfx().ps_done = true;
            let lv = self.gfx().live_var;
            let one = self.c(1);
            self.set_out(lv, one);
        }
        Ok(())
    }

    /// `v_interp_*`: the attribute comes interpolated from the PC rasteriser.
    pub fn interp_gfx(&mut self, d: &Decoded, name: &str) -> LResult<()> {
        let Some(ps) = self.gfx.as_ref().and_then(|g| g.ps.clone()) else { return err(d, "interpolation outside PS") };
        let f = |n: &str| rdna2::field_value(d.enc, &d.words, n).unwrap_or(0);
        let (vdst, ij, attr, chan) = if d.enc.name == "ENC_VINTRP" {
            (f("VDST"), f("VSRC"), f("ATTR"), f("ATTRCHAN"))
        } else {
            let s1 = f("SRC1");
            (f("VDST"), if s1 >= 256 { s1 - 256 } else { s1 }, f("SRC0") & 0x3F, f("SRC0") >> 6 & 3)
        };
        let Some(slot) = ps_attribute_slot(&ps, attr as usize, chan as usize) else { return err(d, "attribute outside ISG1") };
        let load = |lw: &mut Lw| -> (Value, u32) {
            let g = lw.gfx.as_mut().expect("gfx");
            let (sig, ct, start_chan, cols) = g.ps_in[slot];
            let c = chan as u8;
            if c < start_chan || c >= start_chan + cols {
                let z = if matches!(ct, 1 | 2) { lw.s.m.i32c(0) } else { lw.s.m.f32c(0) };
                return (z, ct);
            }
            (g.io.load_input(&mut lw.s, sig, 0, c - start_chan), ct)
        };
        let as_f32 = |lw: &mut Lw, x: Value, ct: u32| -> Value {
            let f32 = lw.s.m.f32();
            match ct {
                1 => lw.s.m.cast(CastOp::UIToFP, x, f32),
                2 => lw.s.m.cast(CastOp::SIToFP, x, f32),
                _ => x,
            }
        };
        let dst = super::lower::Dst::V(vdst);
        match name {
            "v_interp_p1_f32" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16" => {}
            "v_interp_p2_f32" => {
                let (x, ct) = load(self);
                let xf = as_f32(self, x, ct);
                let v = self.bits(xf);
                self.write32(&dst, v);
            }
            "v_interp_mov_f32" => {
                if ij != 2 {
                    return err(d, "v_interp_mov p10/p20");
                }
                let (x, _) = load(self);
                let v = self.bits(x);
                self.write32(&dst, v);
            }
            "v_interp_p2_f16" => {
                let (x, ct) = load(self);
                let xf = as_f32(self, x, ct);
                let h = self.to_f16(xf);
                let cur = self.vreg(vdst);
                let hi = rdna2::field_value(d.enc, &d.words, "OP_SEL").unwrap_or(0) >> 3 & 1 == 1;
                let v = if hi {
                    let l = self.andc(cur, 0xFFFF);
                    let hs = self.shlc(h, 16);
                    self.or(l, hs)
                } else {
                    let hh = self.andc(cur, 0xFFFF_0000);
                    self.or(hh, h)
                };
                self.write32(&dst, v);
            }
            _ => return err(d, "interpolation"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::kernel::{translate_pixel, translate_vertex, KernelOptions};
    use super::super::validate;
    use crate::gpu::dxbc::SigElement;
    use crate::gpu::rdna2::encode;
    use crate::gpu::recomp::{dxc, runner, translate, Mode, Options, PsInterface, VsInterface};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32_FLOAT;

    fn prog(list: &[(&str, &str, &[(&str, u64)], Option<u32>)]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, enc, fields, lit) in list {
            out.extend(encode(name, enc, fields, *lit).unwrap_or_else(|e| panic!("{name}: {e}")));
        }
        out.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
        out
    }

    fn sig(name: &str, index: u32, sv: u32, ct: u32, reg: u32, mask: u8) -> SigElement {
        SigElement { name: name.into(), index, system_value: sv, component_type: ct, register: reg, mask, rw_mask: mask, stream: 0 }
    }

    fn ko() -> KernelOptions {
        KernelOptions { wave64: true, split: false, mem_windows: 1, sampler_base: 0 }
    }

    fn interp_ps_iface(ct: u32) -> PsInterface {
        PsInterface {
            inputs: vec![sig("SV_Position", 0, 1, 3, 0, 0xF), sig("TEXCOORD", 0, 0, ct, 1, 0xF)],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x302,
            attrs: None,
        }
    }

    #[test]
    fn ps_interp_p2_converts_int_inputs_and_mov_keeps_raw_bits() {
        const V: u64 = 256;
        let p2_f32 = prog(&[
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let p2_f16_lo = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let p2_f16_hi = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let mov_f32 = prog(&[
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 4), ("VSRC2", 4), ("VSRC3", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let cases: &[(&str, &[u8], u32, Option<&str>)] = &[
            ("p2_f32 uint", &p2_f32, 1, Some("uitofp i32")),
            ("p2_f32 sint", &p2_f32, 2, Some("sitofp i32")),
            ("p2_f32 f32", &p2_f32, 3, None),
            ("p2_f16 lo uint", &p2_f16_lo, 1, Some("uitofp i32")),
            ("p2_f16 lo sint", &p2_f16_lo, 2, Some("sitofp i32")),
            ("p2_f16 hi uint", &p2_f16_hi, 1, Some("uitofp i32")),
            ("p2_f16 hi sint", &p2_f16_hi, 2, Some("sitofp i32")),
            ("p2_f16 f32", &p2_f16_lo, 3, None),
            ("mov_f32 uint", &mov_f32, 1, None),
            ("mov_f32 sint", &mov_f32, 2, None),
            ("mov_f32 f32", &mov_f32, 3, None),
        ];
        for &(label, code, ct, want_cast) in cases {
            let k = translate_pixel(code, ko(), &interp_ps_iface(ct)).unwrap_or_else(|e| panic!("{label}: {e}"));
            validate::validate(&k.dxil).unwrap_or_else(|e| panic!("{label} validate: {e}"));
            if dxc::create_instance().is_some() {
                let ir = validate::disassemble(&k.dxil).unwrap_or_else(|e| panic!("{label} disasm: {e}"));
                match want_cast {
                    Some(op) => assert!(ir.contains(op), "{label}: expected {op:?} in DXIL IR:\n{ir}"),
                    None => assert!(!ir.contains("uitofp") && !ir.contains("sitofp"), "{label}: unexpected int-to-float cast in DXIL IR:\n{ir}"),
                }
            }
        }
    }

    #[test]
    fn gpu_ps_interp_int_component_types_match_hlsl() {
        if !super::super::graphics::tests::draw_ready() {
            return;
        }
        if dxc::location().is_err() {
            return runner::skip_test("no DXC");
        }
        const V: u64 = 256;
        let vs_code = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 0), ("SRC0", V + 4)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 1), ("SRC0", V + 5)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 3), ("SRC0", 242)], None),
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 0), ("VSRC1", 1), ("VSRC2", 2), ("VSRC3", 3), ("DONE", 1)], None),
            // attr0 (UINT): (5u, 7u, 1.0f bits, 0u)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 8), ("SRC0", 255)], Some(5)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 9), ("SRC0", 255)], Some(7)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 10), ("SRC0", 255)], Some(1.0f32.to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 11), ("SRC0", 128)], None),
            ("EXP", "ENC_EXP", &[("TGT", 32), ("EN", 0xF), ("VSRC0", 8), ("VSRC1", 9), ("VSRC2", 10), ("VSRC3", 11)], None),
            // attr1 (SINT): (-3i, -4i, -2.5f bits, 0i)
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 12), ("SRC0", 255)], Some((-3i32) as u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 13), ("SRC0", 255)], Some((-4i32) as u32)),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 14), ("SRC0", 255)], Some((-2.5f32).to_bits())),
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 15), ("SRC0", 128)], None),
            ("EXP", "ENC_EXP", &[("TGT", 33), ("EN", 0xF), ("VSRC0", 12), ("VSRC1", 13), ("VSRC2", 14), ("VSRC3", 15)], None),
        ]);
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 1, 1, 0xF),
                sig("TEXCOORD", 1, 0, 2, 2, 0xF),
            ],
            attr_base: 4,
            params: None,
        };
        let psi = PsInterface {
            inputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("TEXCOORD", 0, 0, 1, 1, 0xF),
                sig("TEXCOORD", 1, 0, 2, 2, 0xF),
            ],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x302,
            attrs: None,
        };
        let ps_f32 = prog(&[
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 0), ("ATTRCHAN", 0)], None),
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 1), ("ATTRCHAN", 0)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 2), ("ATTR", 0), ("ATTRCHAN", 2)], None),
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 7), ("VSRC", 2), ("ATTR", 1), ("ATTRCHAN", 2)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);
        let ps_f16 = prog(&[
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 4), ("SRC0", 128)], None),
            // attr0.y (UINT 7u) -> lo16, attr1.y (SINT -4i) -> hi16
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 0 | (1 << 6)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 0)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 4), ("SRC0", 1 | (1 << 6)), ("SRC1", V + 1), ("SRC2", V + 4), ("OP_SEL", 8)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("COMPR", 1), ("VSRC0", 4), ("VSRC1", 4), ("DONE", 1), ("VM", 1)], None),
        ]);
        let vo = Options { mode: Mode::Vertex(vsi.clone()), wave64: true, ..Default::default() };
        let po = Options { mode: Mode::Pixel(psi.clone()), wave64: true, ..Default::default() };
        let hvs = dxc::compile(&translate(&vs_code, &vo).unwrap().hlsl, "main", "vs_6_6", &[]).unwrap();
        let dvs = translate_vertex(&vs_code, ko(), &vsi).unwrap().dxil;
        let verts = [-1.0f32, -1.0, -1.0, 3.0, 3.0, -1.0];
        let layout = [runner::VertexElement { semantic: "POSITION", index: 0, format: DXGI_FORMAT_R32G32_FLOAT, offset: 0 }];
        for (label, ps_code, expect) in [
            ("p2_f32 + mov_f32", &ps_f32, [5.0f32, -3.0, 1.0, -2.5]),
            ("p2_f16 lo + hi", &ps_f16, [7.0f32, -4.0, 7.0, -4.0]),
        ] {
            let hps = dxc::compile(&translate(ps_code, &po).unwrap().hlsl, "main", "ps_6_6", &[]).unwrap();
            let dps = translate_pixel(ps_code, ko(), &psi).unwrap().dxil;
            let hlsl_px = runner::draw(&hvs, &hps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            let dxil_px = runner::draw(&dvs, &dps, &layout, &verts, 8, &[], &[], 4, [0.0; 4]).unwrap();
            assert_eq!(hlsl_px[0], expect, "{label} HLSL baseline");
            assert_eq!(dxil_px, hlsl_px, "{label} direct DXIL vs HLSL");
        }
    }

    #[test]
    fn ps_packed_isg1_narrows_shared_registers_and_validates() {
        use super::super::kernel::translate_pixel_packed;
        use crate::gpu::dxbc;
        const V: u64 = 256;
        // Reads from shared console registers:
        //   reg 1: COLOR0 (.xyzw, f32)
        //   reg 2: TEXCOORD0 (.xy, f32) + TEXCOORD1 (.zw, f32) -> shares 1 packed row!
        //   reg 3: TEXCOORD2 (.xyz, f32) + TEXCOORD3 (.w, f32) -> shares 1 packed row!
        //   reg 4: TEXCOORD4 (.xy, f32) + NORMAL0 (.zw, uint) -> mixed interp class splits cleanly!
        //   reg 5: COLOR1 (.xyz, f16 ct=6) -> read at OOB chan=3 via V_INTERP_P2_F16 must not panic!
        let psi = PsInterface {
            inputs: vec![
                sig("SV_Position", 0, 1, 3, 0, 0xF),
                sig("COLOR", 0, 0, 3, 1, 0xF),
                sig("TEXCOORD", 0, 0, 3, 2, 0x3),
                sig("TEXCOORD", 1, 0, 3, 2, 0xC),
                sig("TEXCOORD", 2, 0, 3, 3, 0x7),
                sig("TEXCOORD", 3, 0, 3, 3, 0x8),
                sig("TEXCOORD", 4, 0, 3, 4, 0x3),
                sig("NORMAL", 0, 0, 1, 4, 0xC),
                sig("COLOR", 1, 0, 6, 5, 0x7),
            ],
            outputs: vec![sig("SV_Target", 0, 64, 3, 0, 0xF)],
            input_ena: 0x1302, // includes SV_IsFrontFace (bit 12)
            attrs: None,
        };
        let code = prog(&[
            // attr 1 (reg 2) chan 2 (.z -> TEXCOORD1 col 0)
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 4), ("VSRC", 1), ("ATTR", 1), ("ATTRCHAN", 2)], None),
            // attr 2 (reg 3) chan 3 (.w -> TEXCOORD3 col 0)
            ("V_INTERP_P2_F32", "ENC_VINTRP", &[("VDST", 5), ("VSRC", 1), ("ATTR", 2), ("ATTRCHAN", 3)], None),
            // attr 3 (reg 4) chan 2 (.z -> NORMAL0 col 0, flat)
            ("V_INTERP_MOV_F32", "ENC_VINTRP", &[("VDST", 6), ("VSRC", 2), ("ATTR", 3), ("ATTRCHAN", 2)], None),
            // attr 4 (reg 5) chan 3 (.w -> OOB on COLOR1 mask=0x7): returns 0 without panicking
            ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
            ("V_INTERP_P2_F16", "ENC_VOP3", &[("VDST", 7), ("SRC0", 4 | (3 << 6)), ("SRC1", V + 1), ("SRC2", V + 7), ("OP_SEL", 0)], None),
            ("EXP", "ENC_EXP", &[("TGT", 0), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 6), ("VSRC3", 7), ("DONE", 1), ("VM", 1)], None),
        ]);

        let packed = translate_pixel_packed(&code, ko(), &psi).expect("translate_pixel_packed");
        let unpacked = translate_pixel(&code, ko(), &psi).expect("translate_pixel");
        validate::validate(&packed.dxil).expect("validate packed PS");
        validate::validate(&unpacked.dxil).expect("validate unpacked PS");

        let (p_isg, _) = dxbc::signatures(&packed.dxil);
        fn find<'a>(isg: &'a [SigElement], name: &str, idx: u32) -> &'a SigElement {
            isg.iter().find(|e| e.name.eq_ignore_ascii_case(name) && e.index == idx).unwrap_or_else(|| panic!("missing {name}{idx}"))
        }
        // Packed ISG1 shares rows for console-packed f32 pairs and preserves start column masks.
        assert_eq!(find(&p_isg, "TEXCOORD", 0).register, find(&p_isg, "TEXCOORD", 1).register);
        assert_eq!(find(&p_isg, "TEXCOORD", 0).mask, 0x3);
        assert_eq!(find(&p_isg, "TEXCOORD", 1).mask, 0xC);
        assert_eq!(find(&p_isg, "TEXCOORD", 2).register, find(&p_isg, "TEXCOORD", 3).register);
        assert_eq!(find(&p_isg, "TEXCOORD", 2).mask, 0x7);
        assert_eq!(find(&p_isg, "TEXCOORD", 3).mask, 0x8);
        // Mixed f32/u32 in console reg 4 must split into distinct rows to avoid DXIL interp conflicts.
        assert_ne!(find(&p_isg, "TEXCOORD", 4).register, find(&p_isg, "NORMAL", 0).register);
        // Total user rows dropped from 8 unpacked to 6 packed (reg 1..=6).
        let max_user_reg = p_isg.iter().filter(|e| e.system_value == 0).map(|e| e.register).max().unwrap();
        assert_eq!(max_user_reg, 6);

        // Standard translate_pixel stays unpacked (1 row per element, mask=0xF) to keep full
        // VS->PS and HLSL/two-pass linkage compatibility.
        let (u_isg, _) = dxbc::signatures(&unpacked.dxil);
        assert_ne!(find(&u_isg, "TEXCOORD", 0).register, find(&u_isg, "TEXCOORD", 1).register);
        assert_eq!(find(&u_isg, "TEXCOORD", 1).mask, 0xF);
        let u_max_user = u_isg.iter().filter(|e| e.system_value == 0).map(|e| e.register).max().unwrap();
        assert_eq!(u_max_user, 8);

        // Verify Direct VS OSG1 links bit-for-bit against standard Direct PS ISG1 (CPU-only check).
        let vsi = VsInterface {
            inputs: vec![sig("POSITION", 0, 0, 3, 0, 0x3)],
            outputs: psi.inputs.clone(),
            attr_base: 4,
            params: None,
        };
        let vs_code = prog(&[
            ("EXP", "ENC_EXP", &[("TGT", 12), ("EN", 0xF), ("VSRC0", 4), ("VSRC1", 5), ("VSRC2", 4), ("VSRC3", 5), ("DONE", 1)], None),
        ]);
        let dvs = translate_vertex(&vs_code, ko(), &vsi).expect("translate_vertex");
        validate::validate(&dvs.dxil).expect("validate VS");
        let (_, vs_osg) = dxbc::signatures(&dvs.dxil);
        for pe in u_isg.iter().filter(|e| e.system_value == 0) {
            let vo = find(&vs_osg, &pe.name, pe.index);
            assert_eq!((vo.register, vo.mask, vo.component_type), (pe.register, pe.mask, pe.component_type), "VS->PS mismatch on {}{}", pe.name, pe.index);
        }
    }
}

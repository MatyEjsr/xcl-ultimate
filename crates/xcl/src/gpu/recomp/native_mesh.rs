//! Eligibility and output layout for the single-wave native mesh entry.

use std::fmt::Write;

use super::{ranked, MsInterface};
use crate::gpu::rdna2::{decode, field_value};

pub(super) fn preflight(code: &[u8], ms: &MsInterface, wave64: bool) -> Result<(), &'static str> {
    if wave64 || ms.threads != 32 || !(1..=32).contains(&ms.max_vertices) || !(1..=32).contains(&ms.max_primitives) {
        return Err("requires one wave32 and at most one vertex and primitive per lane");
    }
    let params = ranked(&ms.outputs, true);
    if !ms.outputs.iter().any(|e| e.system_value == 1 && e.mask == 15)
        || params.iter().any(|e| e.component_type != 3 || e.system_value != 0)
        || !fits_output(ms.max_vertices, ms.max_primitives, params.len())
    {
        return Err("unsupported mesh output signature");
    }
    let mut offset = 0;
    let mut counts = 0;
    let mut position = false;
    let mut primitive = false;
    while offset < code.len() {
        let d = decode(&code[offset..], offset as u64).map_err(|_| "cannot decode mesh program")?;
        offset += d.len;
        if d.inst.name.contains("_STORE")
            || d.inst.name.contains("_ATOMIC")
            || crate::gpu::dxil::kernel::real_lds_access(&d)
        {
            return Err("mesh program may write shared memory");
        }
        if crate::gpu::rdna2::vgpr_uses(&d).0.contains(&5) {
            return Err("uses the two-pass linear group index");
        }
        let field = |name| field_value(d.enc, &d.words, name).unwrap_or_default();
        if d.inst.name == "S_SENDMSG" && field("SIMM16") & 0xf == 9 {
            counts += 1;
        }
        if d.enc.name == "ENC_EXP" {
            match (field("TGT"), field("EN"), field("COMPR")) {
                (9, _, 0) | (32..=63, _, 0) => {}
                (12, 15, 0) => position = true,
                (20, 1, 0) => primitive = true,
                _ => return Err("unsupported mesh export"),
            }
        }
    }
    if counts != 1 || !position || !primitive {
        return Err("requires one allocation request, position and primitive exports");
    }
    Ok(())
}

fn fits_output(max_vertices: u32, max_primitives: u32, params: usize) -> bool {
    // D3D12 rounds the vertex count to a multiple of 32 for the 32 KiB output budget.
    // Budget float4 attributes and, conservatively, the uint3 triangle index for each primitive.
    const ROWS: usize = 32;
    params < ROWS
        && (params + 1) * 16 * max_vertices.next_multiple_of(32) as usize + 12 * max_primitives as usize <= 32 * 1024
}

pub(super) fn entry(h: &mut String, ms: &MsInterface) {
    h.push_str("struct XclVert { float4 pos : SV_Position;\n");
    for (k, e) in ranked(&ms.outputs, true).into_iter().enumerate() {
        let _ = writeln!(h, "    float4 p{k} : {};", e.semantic());
    }
    let _ = writeln!(
        h,
        "}};\n[outputtopology(\"triangle\")]\n[numthreads(32, 1, 1)]\nvoid main(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, out vertices XclVert verts[{}], out indices uint3 tris[{}])\n{{",
        ms.max_vertices, ms.max_primitives,
    );
    let words = ms.vert_dwords();
    let _ = writeln!(h, "    uint xcl_vertex[{words}];\n    [unroll] for (uint i = 0u; i < {words}u; ++i) xcl_vertex[i] = 0u;");
    h.push_str("    uint xcl_primitive = 0x80000000u;\n    uint xcl_counts = 0u;\n");
}

pub(super) fn finish(h: &mut String, ms: &MsInterface) {
    h.push_str("    uint counts = WaveReadLaneAt(xcl_counts, 0u);\n");
    let _ = writeln!(h, "    uint nv = min(counts & 0x3ffu, {}u);", ms.max_vertices);
    let _ = writeln!(h, "    uint np = nv == 0u ? 0u : min((counts >> 12) & 0x7ffu, {}u);", ms.max_primitives);
    h.push_str("    SetMeshOutputCounts(nv, np);\n    if (xcl_slot < nv) {\n        XclVert v;\n");
    for (k, field) in std::iter::once("pos".to_string()).chain((0..ranked(&ms.outputs, true).len()).map(|k| format!("p{k}"))).enumerate() {
        let i = 4 * k;
        let _ = writeln!(h, "        v.{field} = asfloat(uint4(xcl_vertex[{i}], xcl_vertex[{}], xcl_vertex[{}], xcl_vertex[{}]));", i + 1, i + 2, i + 3);
    }
    h.push_str(
        "        verts[xcl_slot] = v;\n    }\n    if (xcl_slot < np) {\n        uint p = xcl_primitive;\n        uint3 x = uint3(p & 0x1ffu, (p >> 10) & 0x1ffu, (p >> 20) & 0x1ffu);\n        tris[xcl_slot] = select((p >> 31) != 0u || any(x >= nv), uint3(0u, 0u, 0u), x);\n    }\n",
    );
}

#[cfg(test)]
#[test]
fn native_mesh_output_budget_includes_alignment_and_row_limit() {
    assert!(fits_output(32, 32, 31));
    assert!(fits_output(33, 1, 30));
    assert!(!fits_output(33, 1, 31));
    assert!(!fits_output(1, 1, 32));
}

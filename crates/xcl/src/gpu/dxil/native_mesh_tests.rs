//! CPU/DXC-only feasibility gates for moving the NGG compute pass into ms_6_6.
//! These validate the output ABI and resource limits, not execution equivalence.

use crate::gpu::recomp::{dxc, runner};

// A 128-thread group with dynamic LDS reads (so DXC cannot shrink the allocation),
// vertex exports, triangle indices and a per-primitive attribute. No GPU is created.
fn source(words: u32, wave: Option<u32>, mesh: bool) -> String {
    let shared = format!(r#"
RWByteAddressBuffer io : register(u0);
groupshared uint lds[{words}];
struct Vertex {{ float4 position : SV_Position; }};
struct Primitive {{ uint id : SV_PrimitiveID; }};
"#);
    let wave = wave.map(|n| format!("[WaveSize({n})]\n")).unwrap_or_default();
    let body = format!(r#"
    for (uint i = gi; i < {words}u; i += 128u) lds[i] = i;
    GroupMemoryBarrierWithGroupSync();
    uint value = lds[io.Load(gi * 4u) % {words}u];
"#);
    if mesh {
        format!(r#"{shared}{wave}
[outputtopology("triangle")]
[numthreads(128, 1, 1)]
void main(uint gi : SV_GroupIndex, out vertices Vertex vertices[128],
          out indices uint3 triangles[128], out primitives Primitive primitives[128]) {{
{body}
    SetMeshOutputCounts(128, 128);
    vertices[gi].position = float4(float(value), float(gi), 0, 1);
    triangles[gi] = uint3(gi, (gi + 1u) % 128u, (gi + 2u) % 128u);
    primitives[gi].id = value;
}}
"#)
    } else {
        format!("{shared}{wave}[numthreads(128, 1, 1)]\nvoid main(uint gi : SV_GroupIndex) {{\n{body}    io.Store(gi * 4u, value);\n}}")
    }
}

#[test]
fn native_mesh_128_thread_output_abi_and_lds_limit() {
    if dxc::location().is_err() { return runner::skip_test("no DXC"); }
    let mesh = dxc::compile(&source(7168, None, true), "main", "ms_6_6", &[]).unwrap();
    let text = super::validate::disassemble(&mesh).unwrap();
    for intrinsic in ["dx.op.setMeshOutputCounts", "dx.op.storeVertexOutput", "dx.op.emitIndices", "dx.op.storePrimitiveOutput"] {
        assert!(text.contains(intrinsic), "missing {intrinsic}:\n{text}");
    }
    assert!(text.contains("[7168 x i32]"), "LDS allocation optimized away:\n{text}");
    // Today's translator reserves 8192 words whenever the program uses LDS. A
    // change of entry profile alone cannot carry that allocation into a mesh stage.
    let code = [
        crate::gpu::rdna2::encode("DS_WRITE_B32", "ENC_DS", &[("ADDR", 5), ("DATA0", 5)], None).unwrap(),
        crate::gpu::rdna2::encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap(),
    ].concat();
    let ms = crate::gpu::recomp::MsInterface { threads: 128, max_vertices: 128, max_primitives: 128, outputs: vec![] };
    for split in [false, true] {
        let compiled = super::kernel::translate_mesh(&code, super::kernel::KernelOptions {
            wave64: true, split, mem_windows: 1, sampler_base: 0,
        }, &ms).unwrap();
        let translated = super::validate::disassemble(&compiled.dxil).unwrap();
        assert!(translated.contains("[8192 x i32]"), "translator LDS contract changed:\n{translated}");
    }
    dxc::compile(&source(8192, Some(32), false), "main", "cs_6_6", &[]).unwrap();
    for words in [7169, 8192] {
        let err = dxc::compile(&source(words, None, true), "main", "ms_6_6", &[]).unwrap_err();
        assert!(err.contains("Shared Memory") && err.contains("28672"), "unexpected diagnostic: {err}");
    }
}

#[test]
fn native_mesh_sm66_cannot_request_compute_wave_size() {
    if dxc::location().is_err() { return runner::skip_test("no DXC"); }
    for wave in [32, 64] {
        // WaveSize is a compute-stage attribute at SM 6.6, even when the requested
        // hardware width would exist. Native MS must select a supported device
        // contract separately; removing this attribute does not emulate wave64.
        dxc::compile(&source(128, Some(wave), false), "main", "cs_6_6", &[]).unwrap();
        let err = dxc::compile(&source(128, Some(wave), true), "main", "ms_6_6", &[]).unwrap_err();
        assert!(err.contains("WaveSize") && (err.contains("compute") || err.contains("CS")), "unexpected diagnostic: {err}");
    }
}

/// Optional read-only census. Shape/output counts are necessary conditions, not
/// proof that a program's control flow, LDS or wave64 operations can run natively.
#[test]
fn native_mesh_sample_census() {
    use crate::gpu::{dxbc, pack, rdna2, recomp, xbox};
    use crate::hle::d3d12x::{gfx_records, real};
    use std::collections::{BTreeMap, BTreeSet};
    let Some(path) = std::env::var_os("XCL_SAMPLE_NATIVE_MS_PACK") else { return };
    let pairs: BTreeSet<[u64; 2]> = std::env::var_os("XCL_SAMPLE_NATIVE_MS_HISTORY").map(|p| {
        gfx_records::read_history_payloads(std::path::Path::new(&p)).unwrap().iter()
            .filter_map(|p| match gfx_records::decode(p).unwrap() {
                gfx_records::Entry::MeshPipeline(m) => Some(m.shaders),
                _ => None,
            }).collect()
    }).unwrap_or_default();
    let used: BTreeSet<_> = pairs.iter().map(|p| p[0]).collect();
    let pixels: BTreeSet<_> = pairs.iter().map(|p| p[1]).filter(|&k| k != 0).collect();
    let mut inputs = BTreeMap::new();
    let mut meshes = BTreeMap::new();
    let data = std::fs::read(path).unwrap();
    let mut shapes = BTreeMap::new();
    let mut counts = [[0usize; 5]; 2]; // all pack records, unique recorded shaders
    let mut found = BTreeSet::new();
    for r in pack::scan(&data, 0) {
        let blob = pack::inflate(&data, &r).expect("shader record inflate");
        if !pixels.is_empty() && dxbc::psv(&blob).is_some_and(|p| p.kind == Some(0)) {
            let key = real::shader_key(&blob);
            if pixels.contains(&key) { inputs.insert(key, dxbc::signatures(&blob).0); }
        }
        let Some(psv) = dxbc::psv(&blob).filter(|p| p.kind == Some(13)) else { continue };
        let sh = xbox::parse(&blob).expect("MS container");
        assert_eq!(sh.stage, "MS");
        let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)).unwrap();
        let recomp::Mode::Mesh(ms) = recomp::interface(&blob, &sh, f).unwrap() else { panic!("MS interface") };
        let p = f.programs.first().unwrap();
        let code = &f.data[p.offset..p.offset + p.len];
        let wave64 = recomp::fssm_wave64(f, code);
        let mut lds = false;
        let mut off = 0;
        while off < code.len() {
            let d = rdna2::decode(&code[off..], off as u64).expect("MS instruction");
            lds |= super::kernel::real_lds_access(&d);
            off += d.len;
        }
        // Use original maxima: interface() clamps them to 256 for the fallback.
        let shape = ms.threads <= 128 && psv.ms_max_vertices <= 256 && psv.ms_max_primitives <= 256;
        let rows = 1 + recomp::emit::passthrough_elements(&ms, None);
        let output_fit = shape && (u32::from(psv.ms_max_vertices).div_ceil(32) * 32) as usize * 16 * rows <= 32768;
        *shapes.entry((wave64, ms.threads, psv.ms_max_vertices, psv.ms_max_primitives)).or_insert(0usize) += 1;
        let key = real::shader_key(&blob);
        let recorded = used.contains(&key) && found.insert(key);
        if recorded { meshes.insert(key, (ms, shape)); }
        for (i, count) in counts.iter_mut().enumerate() {
            if i == 1 && !recorded { continue; }
            for (n, yes) in [true, shape, output_fit, wave64, lds].into_iter().enumerate() {
                count[n] += usize::from(yes);
            }
        }
    }
    println!("native MS census [total, shape fits, unpruned vertex output fits, wave64, uses LDS]: all={:?}, recorded={:?}; recorded keys={}, unmatched={}", counts[0], counts[1], used.len(), used.len() - found.len());
    println!("native MS shapes (wave64, threads, max vertices, max primitives): {shapes:?}");
    let mut linked_fit = 0usize;
    for [m, p] in &pairs {
        let (ms, shape) = meshes.get(m).expect("recorded MS missing");
        let ps = if *p == 0 { None } else { Some(inputs.get(p).expect("recorded PS missing").as_slice()) };
        let rows = 1 + recomp::emit::passthrough_elements(ms, ps);
        linked_fit += usize::from(*shape && ms.max_vertices.div_ceil(32) as usize * 32 * 16 * rows <= 32768);
    }
    println!("recorded unique MS/PS pairs: {}; conservative linked vertex output fits: {linked_fit}", pairs.len());
    assert!(counts[0][0] > 0, "no mesh shader records");
    assert_eq!(found, used, "recorded mesh shaders missing from pack");
}

#[test]
fn native_mesh_paired_linkage_census() {
    use crate::gpu::{dxbc, pack, recomp, xbox};
    use crate::hle::d3d12x::{gfx_records, real};
    use std::collections::{BTreeMap, BTreeSet};
    let Some(path) = std::env::var_os("XCL_SAMPLE_NATIVE_MS_PACK") else { return };
    let Some(hist) = std::env::var_os("XCL_SAMPLE_NATIVE_MS_HISTORY") else { return };
    let pairs: BTreeSet<[u64; 2]> = gfx_records::read_history_payloads(std::path::Path::new(&hist))
        .unwrap()
        .iter()
        .filter_map(|p| match gfx_records::decode(p).unwrap() {
            gfx_records::Entry::MeshPipeline(m) => Some(m.shaders),
            _ => None,
        })
        .collect();
    let used_m: BTreeSet<_> = pairs.iter().map(|p| p[0]).collect();
    let used_p: BTreeSet<_> = pairs.iter().map(|p| p[1]).filter(|&k| k != 0).collect();
    let data = std::fs::read(path).unwrap();
    let mut ps_blobs = BTreeMap::new();
    let mut ms_blobs = BTreeMap::new();
    for r in pack::scan(&data, 0) {
        let blob = pack::inflate(&data, &r).unwrap();
        let Some(psv) = dxbc::psv(&blob) else { continue };
        let key = real::shader_key(&blob);
        match psv.kind {
            Some(0) if used_p.contains(&key) => { ps_blobs.insert(key, blob); }
            Some(13) if used_m.contains(&key) => { ms_blobs.insert(key, blob); }
            _ => {}
        }
    }
    drop(data);

    let validate_dxil = recomp::dxc::location().is_ok()
        && super::validate::validator_version().is_ok_and(|v| v >= (1, 9));
    // Translate each unique recorded PS once (packed when shared console regs exist, else standard).
    let mut ps_compiled: BTreeMap<u64, (Vec<dxbc::SigElement>, Option<(Vec<dxbc::SigElement>, bool)>)> = BTreeMap::new();
    let mut ps_val_errs = 0usize;
    for (&key, blob) in &ps_blobs {
        let (ins, _) = dxbc::signatures(blob);
        let sh = xbox::parse(blob).unwrap();
        let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 5)).unwrap();
        let p = f.programs.first().unwrap();
        let code = &f.data[p.offset..p.offset + p.len];
        let Some(recomp::Mode::Pixel(psi)) = recomp::interface(blob, &sh, f) else {
            ps_compiled.insert(key, (ins, None));
            continue;
        };
        let want_packed = super::lower_gfx::ps_needs_packed_isg1(&ins);
        let w64 = recomp::fssm_wave64(f, code);
        let ko = super::kernel::KernelOptions { wave64: w64, split: false, mem_windows: 4 | recomp::HEAP_WINDOWS, sampler_base: 0 };
        let entry = if want_packed { super::kernel::Entry::PixelPacked(psi) } else { super::kernel::Entry::Pixel(psi) };
        match super::kernel::translate_entry_rodata_rt32(code, ko, entry, &f.rodata(p), 0) {
            Ok(k) => {
                if validate_dxil && super::validate::validate(&k.dxil).is_err() {
                    ps_val_errs += 1;
                }
                let (emitted_isg, _) = dxbc::signatures(&k.dxil);
                ps_compiled.insert(key, (ins, Some((emitted_isg, want_packed))));
            }
            Err(_) => {
                ps_compiled.insert(key, (ins, None));
            }
        }
    }

    let mut ms_passed = 0usize;
    let mut ms_passed_unpacked = 0usize;
    let mut ms_val_errs = 0usize;
    let mut link_checked = 0usize;
    let mut link_errs = 0usize;
    let mut rejects: BTreeMap<String, usize> = BTreeMap::new();
    let ko_ms = super::kernel::KernelOptions { wave64: true, split: true, mem_windows: 16 | recomp::HEAP_WINDOWS, sampler_base: 0 };
    for &[m, p] in &pairs {
        let blob = &ms_blobs[&m];
        let sh = xbox::parse(blob).unwrap();
        let f = sh.fssm.iter().find(|f| f.stages.first().is_some_and(|s| s.hw == 7)).unwrap();
        let recomp::Mode::Mesh(ms) = recomp::interface(blob, &sh, f).unwrap() else { continue };
        let prog = f.programs.first().unwrap();
        let code = &f.data[prog.offset..prog.offset + prog.len];
        let rodata = f.rodata(prog);
        let (ps_ins, ps_state) = if p != 0 {
            let (ins, st) = &ps_compiled[&p];
            (Some(ins.as_slice()), st.as_ref())
        } else {
            (None, None)
        };
        if super::native_mesh::translate_with_packing(code, ko_ms, &ms, &rodata, ps_ins, false).is_ok() {
            ms_passed_unpacked += 1;
        }
        let pack_flag = ps_state.is_some_and(|&(_, packed)| packed);
        match super::native_mesh::translate_with_packing(code, ko_ms, &ms, &rodata, ps_ins, pack_flag) {
            Ok(k) => {
                ms_passed += 1;
                if validate_dxil && super::validate::validate(&k.dxil).is_err() {
                    ms_val_errs += 1;
                }
                if let Some((ps_isg, _)) = ps_state {
                    link_checked += 1;
                    let (_, ms_osg) = dxbc::signatures(&k.dxil);
                    for pe in ps_isg.iter().filter(|e| e.system_value == 0) {
                        let ok = ms_osg.iter().any(|o| {
                            o.system_value == 0
                                && o.name.eq_ignore_ascii_case(&pe.name)
                                && o.index == pe.index
                                && o.register == pe.register
                                && (o.mask & pe.mask) == pe.mask
                                && o.component_type == pe.component_type
                        });
                        if !ok {
                            link_errs += 1;
                            break;
                        }
                    }
                }
            }
            Err(e) => {
                *rejects.entry(e.lines().next().unwrap_or(&e).to_owned()).or_default() += 1;
            }
        }
    }
    println!(
        "PAIRED CENSUS ({} pairs): unpacked_pass={ms_passed_unpacked} packed_pass={ms_passed} ps_val_errs={ps_val_errs} ms_val_errs={ms_val_errs} link_checked={link_checked} link_errs={link_errs} rejects={rejects:?}",
        pairs.len()
    );
    assert_eq!(ps_val_errs, 0, "PS DXIL validation errors");
    assert_eq!(ms_val_errs, 0, "MS DXIL validation errors");
    assert_eq!(link_errs, 0, "MS OSG1 <-> PS ISG1 linkage mismatches");
    assert!(ms_passed > ms_passed_unpacked, "packed narrowing must rescue budget-rejected MS/PS pairs");
}

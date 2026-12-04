//! Lone halves: a wave64 compute or mesh program whose result does not depend on how its waves
//! are cut runs each 32-lane half as a hardware wave of its own on a GPU with 32-lane waves only
//! (`kernel::lone_halves`, `recomp::partition::classify_group`), where every other one keeps
//! the split form.

use super::kernel::{self, KernelOptions, Lone, LONE_HALVES};
use super::validate;
use crate::gpu::rdna2::{self, encode};
use crate::gpu::recomp::partition::{classify_group, Tier};
use crate::gpu::recomp::{runner, CsInterface, MsInterface, KERNEL_SGPRS};

type I = (&'static str, &'static str, &'static [(&'static str, u64)], Option<u32>);
const V: u64 = 256;
const EXEC: u64 = 126;
const VCC: u64 = 106;

fn prog(list: &[I]) -> Vec<u8> {
    let mut v = Vec::new();
    for (n, e, f, l) in list {
        v.extend(encode(n, e, f, *l).unwrap_or_else(|x| panic!("{n}: {x}")));
    }
    v.extend(encode("S_ENDPGM", "ENC_SOPP", &[], None).unwrap());
    v
}

fn decoded(code: &[u8]) -> Vec<rdna2::Decoded> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < code.len() {
        let d = rdna2::decode(&code[off..], off as u64).unwrap();
        off += d.len;
        out.push(d);
    }
    rdna2::resolve_far_jumps(&mut out);
    out
}

/// `f` with this thread's wave64 compute and mesh programs translated as `lone` says.
fn with<T>(lone: Lone, f: impl FnOnce() -> T) -> T {
    LONE_HALVES.with(|c| c.set(lone));
    let r = f();
    LONE_HALVES.with(|c| c.set(Lone::Never));
    r
}

const SPLIT: KernelOptions = KernelOptions { wave64: true, split: true, mem_windows: 1, sampler_base: 0 };

// mem[4 · v0] = v2 (v0: the thread's index in the group)
const STORE: [I; 3] = [
    ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 6), ("SRC0", 130), ("VSRC1", 0)], None),
    ("V_MOV_B32", "ENC_VOP1", &[("VDST", 7), ("SRC0", 128)], None),
    ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", &[("ADDR", 6), ("DATA", 2), ("SADDR", 125)], None),
];

/// A thread's own work behind the votes a compiler makes of it: a loop each lane leaves after
/// max(1, index & 7) passes (`exec &= still; execnz`), then an `if` (saveexec, `execz` over its
/// body). mem[index] = index · passes (+ 1000 where index & 16).
fn per_thread() -> Vec<u8> {
    let mut p: Vec<I> = vec![
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 135), ("VSRC1", 0)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 128)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", 10), ("SSRC0", EXEC)], None),
        // the loop (5 words)
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", V), ("VSRC1", 2)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 193), ("VSRC1", 1)], None),
        ("V_CMP_LT_I32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 1)], None),
        ("S_AND_B64", "ENC_SOP2", &[("SDST", EXEC), ("SSRC0", EXEC), ("SSRC1", VCC)], None),
        ("S_CBRANCH_EXECNZ", "ENC_SOPP", &[("SIMM16", 0xFFFB)], None),
        ("S_MOV_B64", "ENC_SOP1", &[("SDST", EXEC), ("SSRC0", 10)], None),
        // if (index & 16) v2 += 1000 (the body: 2 words)
        ("V_AND_B32", "ENC_VOP2", &[("VDST", 3), ("SRC0", 144), ("VSRC1", 0)], None),
        ("V_CMP_LT_U32", "ENC_VOPC", &[("SRC0", 128), ("VSRC1", 3)], None),
        ("S_AND_SAVEEXEC_B64", "ENC_SOP1", &[("SDST", 12), ("SSRC0", VCC)], None),
        ("S_CBRANCH_EXECZ", "ENC_SOPP", &[("SIMM16", 2)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 255), ("VSRC1", 2)], Some(1000)),
        ("S_OR_B64", "ENC_SOP2", &[("SDST", EXEC), ("SSRC0", EXEC), ("SSRC1", 12)], None),
    ];
    p.extend(STORE);
    prog(&p)
}

fn per_thread_result(index: u32) -> u32 {
    index * (index & 7).max(1) + if index & 16 != 0 { 1000 } else { 0 }
}

/// mem[index] = the wave's lane count: a half alone counts its own lanes.
fn lane_count() -> Vec<u8> {
    let mut p: Vec<I> = vec![
        ("S_BCNT1_I32_B64", "ENC_SOP1", &[("SDST", 0), ("SSRC0", EXEC)], None),
        ("V_MOV_B32", "ENC_VOP1", &[("VDST", 2), ("SRC0", 0)], None),
    ];
    p.extend(STORE);
    prog(&p)
}

#[test]
fn the_cut_decides_which_programs_run_as_lone_halves() {
    for threads in [48, 64, 128, 256] {
        assert_eq!(classify_group(&decoded(&per_thread()), threads).tier, Tier::Exact, "{threads} threads");
        let p = classify_group(&decoded(&lane_count()), threads);
        assert_eq!((p.tier, p.reasons.into_iter().collect::<Vec<_>>()), (Tier::MayDiffer, vec!["lane-count"]), "{threads} threads");
    }
}

/// A compute program with a group barrier keeps the lanes outside a dispatch's thread limits,
/// so one of its halves can run without a lane: it keeps the split form, whose halves share
/// the ballot. A mesh program has no such limits.
#[test]
fn a_compute_program_with_a_group_barrier_keeps_the_split_form() {
    // (the barrier at the start, where every half reaches it)
    let mut code = encode("S_BARRIER", "ENC_SOPP", &[], None).unwrap();
    code.extend(per_thread());
    let insts = decoded(&code);
    assert_eq!(classify_group(&insts, 64).tier, Tier::Exact);
    assert_eq!(kernel::split_reasons(&insts, 64, true).into_iter().collect::<Vec<_>>(), vec!["barrier"]);
    assert!(kernel::split_reasons(&insts, 64, false).is_empty());
    assert!(kernel::split_reasons(&decoded(&per_thread()), 64, true).is_empty());
    if !kernel::native_wave32_wanted() {
        return;
    }
    let exchange = |d: &str| d.contains("@xcl_xs = ") || d.contains("@xcl_xc = ");
    let cs = CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
    let k = with(Lone::Auto, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap();
    let Ok(dis) = validate::disassemble(&k.dxil) else {
        return runner::skip_test("no DXC");
    };
    assert!(exchange(&dis), "the split form's exchange words:\n{dis}");
}

/// Lone halves have the thread counter of the split form and none of its exchange: no slot
/// words, no arrival counters, no wait. A program that counts its wave's lanes keeps all of it.
#[test]
fn lone_halves_exchange_nothing() {
    if !kernel::native_wave32_wanted() {
        return;
    }
    let exchange = |d: &str| d.contains("@xcl_xs = ") || d.contains("@xcl_xc = ");
    for threads in [64u32, 128] {
        let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
        let dis = |code: &[u8], lone: Lone| {
            let k = with(lone, || kernel::translate_compute(code, SPLIT, &cs)).unwrap_or_else(|e| panic!("{threads} threads, {lone:?}: {e}"));
            validate::disassemble(&k.dxil).map(|d| (d, k.dxil.len()))
        };
        let Ok((lone, lone_bytes)) = dis(&per_thread(), Lone::Auto) else {
            return runner::skip_test("no DXC");
        };
        let (split, split_bytes) = dis(&per_thread(), Lone::Never).unwrap();
        assert!(exchange(&split), "{threads} threads: the split form's exchange words:\n{split}");
        assert!(lone.contains("@xcl_xw = ") && !exchange(&lone), "{threads} threads: the thread counter alone:\n{lone}");
        assert!(lone_bytes < split_bytes, "{threads} threads: {lone_bytes} bytes as lone halves, {split_bytes} split");
        let (counted, _) = dis(&lane_count(), Lone::Auto).unwrap();
        assert!(exchange(&counted), "{threads} threads: a lane count needs the other half's word:\n{counted}");
    }
    // a mesh program's compute pass alike
    let ms = MsInterface { outputs: vec![], threads: 128, max_vertices: 128, max_primitives: 128 };
    let mesh = |lone: Lone| validate::disassemble(&with(lone, || kernel::translate_mesh(&per_thread(), SPLIT, &ms)).unwrap_or_else(|e| panic!("mesh, {lone:?}: {e}")).dxil).unwrap();
    assert!(exchange(&mesh(Lone::Never)) && !exchange(&mesh(Lone::Auto)));
}

/// The lone halves leave what the split form leaves, which is the console's: full waves, a
/// group whose last wave has a lower half only (96 threads) or a part of one (48, 80), and
/// groups of two dimensions, where the GPU's waves are not the console's without the counter.
#[test]
fn gpu_lone_halves_leave_what_the_split_form_leaves() {
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(e) => return runner::skip_test(&e),
    }
    let code = per_thread();
    for threads in [64u32, 128, 96, 48, 80, 256] {
        let cs = CsInterface { threads: [threads, 1, 1], tid_components: 1, ..Default::default() };
        let want: Vec<u32> = (0..threads).map(per_thread_result).collect();
        for lone in [Lone::Always, Lone::Never] {
            let k = with(lone, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap_or_else(|e| panic!("{threads} threads, {lone:?}: {e}"));
            let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; threads as usize]).unwrap();
            assert_eq!(&mem[..threads as usize], &want[..], "{threads} threads, {lone:?}");
        }
    }
    // index = v0 + 8 · v1 + 64 · v2
    let mut flat: Vec<I> = vec![
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 1), ("SRC0", 131), ("VSRC1", 1)], None),
        ("V_LSHLREV_B32", "ENC_VOP2", &[("VDST", 2), ("SRC0", 134), ("VSRC1", 2)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 0), ("SRC0", V + 1), ("VSRC1", 0)], None),
        ("V_ADD_NC_U32", "ENC_VOP2", &[("VDST", 0), ("SRC0", V + 2), ("VSRC1", 0)], None),
    ];
    let body = per_thread();
    let mut code = prog(&flat.drain(..).collect::<Vec<_>>());
    code.truncate(code.len() - 4);
    code.extend(body);
    let cs = CsInterface { threads: [8, 8, 4], tid_components: 3, ..Default::default() };
    let want: Vec<u32> = (0..256).map(per_thread_result).collect();
    for lone in [Lone::Always, Lone::Never] {
        let k = with(lone, || kernel::translate_compute(&code, SPLIT, &cs)).unwrap_or_else(|e| panic!("8 x 8 x 4, {lone:?}: {e}"));
        let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &vec![0; 256]).unwrap();
        assert_eq!(&mem[..256], &want[..], "8 x 8 x 4, {lone:?}");
    }
}

/// What the classifier keeps out is not the console's as lone halves: a wave's lane count is a
/// half's own there (so the proof is what makes the form exact, not the form).
#[test]
fn gpu_a_lane_count_is_a_halfs_own_in_lone_halves() {
    match runner::wave32_supported() {
        Ok(true) => {}
        Ok(false) => return runner::skip_test("no wave32"),
        Err(e) => return runner::skip_test(&e),
    }
    let cs = CsInterface { threads: [64, 1, 1], tid_components: 1, ..Default::default() };
    for (lone, count) in [(Lone::Auto, 64), (Lone::Never, 64), (Lone::Always, 32)] {
        if lone == Lone::Auto && !kernel::native_wave32_wanted() {
            continue;
        }
        let k = with(lone, || kernel::translate_compute(&lane_count(), SPLIT, &cs)).unwrap_or_else(|e| panic!("{lone:?}: {e}"));
        let mem = runner::dispatch(&k.dxil, [1; 3], &[0; KERNEL_SGPRS], &[0; 64]).unwrap();
        assert_eq!(&mem[..64], &[count; 64][..], "{lone:?}");
    }
}

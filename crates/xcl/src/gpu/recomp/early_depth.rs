//! `XCL_EARLY_DEPTH=1`: a console pixel shader whose `DB_SHADER_CONTROL` runs the depth and
//! stencil tests (and the depth write) before the program (`DEPTH_BEFORE_SHADER`) gets the
//! PC's early depth-stencil test too: `[earlydepthstencil]` on the HLSL path, the DXIL shader
//! flag ForceEarlyDepthStencil (bit 3) on the direct path. Without it the PC tests after the
//! program wherever the program writes to unordered views or discards, and its UAV writes land
//! for pixels the depth test then rejects. A transparent pass that keeps its nearest depth with
//! UAV atomics (glass), resolved later into the scene depth with the depth test off, then puts
//! glass behind hair in front of the hair, and the haze / in-scattering pass that reads that
//! depth shades those pixels at the wrong distance (hazy or black windows, eyeglasses). A program
//! that writes depth or stencil itself (`DB_SHADER_CONTROL` bits 0..2, or an `SV_Depth*` /
//! `SV_StencilRef` output) keeps the late test, which the early one would not take. Off by
//! default; part of the translation (the translated cache's identity carries it, `pso.rs`).
//!
//! The console's `DB_SHADER_CONTROL` sits in the FSSM's PS stage data, 0x114 bytes after the PS
//! input table (`ps_input_table`: right after the record count and SPI_PS_INPUT_ENA).
//!
//! Ported from VIctory-Hydra (<https://github.com/ToLIManl/VIctory-Hydra>, GPL-3.0-or-later,
//! commit 60d36c7) via austinayers/xcl (<https://codeberg.org/austinayers/xcl>, commit 7f04c0b7):
//! `crates/victory-shader/src/emit/mod.rs` `early_depth` / `early_depth_of` / `DEPTH_BEFORE_SHADER`,
//! `emit/lower.rs` (the flag on a pixel program), and the `DB_SHADER_CONTROL` field of
//! `crates/victory-shader/src/native.rs` `ps_io`; adapted to XCL's FSSM offsets, signature
//! elements and both translators. Ported 2026-12-04.

use crate::gpu::dxbc::SigElement;

/// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`: the depth and stencil tests (and the depth write)
/// run before the program, as `[earlydepthstencil]` asks.
pub const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
/// `DB_SHADER_CONTROL`'s Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE and
/// STENCIL_OP_VAL_EXPORT_ENABLE: the program writes depth or stencil.
const DEPTH_STENCIL_EXPORT: u32 = 0b111;

#[cfg(test)]
thread_local! {
    /// tests: `wanted` on this thread whatever the environment says
    pub(crate) static TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `XCL_EARLY_DEPTH=1` (read once).
pub fn wanted() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST.with(|c| c.get()) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_EARLY_DEPTH").is_ok_and(|v| v.trim() == "1"))
}

/// The console's `DB_SHADER_CONTROL` of the pixel program of an FSSM (None: an unknown
/// sub-version, or too short).
pub fn ps_db_shader_control(fssm: &[u8]) -> Option<u32> {
    let at = 0x130 + super::fssm_shift(fssm)? + 0x114;
    fssm.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
}

/// What the translators get for a pixel program of `fssm` (`Options::ps_db_shader_control`,
/// `with_db_shader_control`): its `DB_SHADER_CONTROL` with the switch on, else 0.
pub fn for_fssm(fssm: &[u8]) -> u32 {
    if wanted() { ps_db_shader_control(fssm).unwrap_or(0) } else { 0 }
}

/// Whether a pixel program with `db_shader_control` (0: the switch is off) and these outputs
/// gets the early depth-stencil test: the console tests before it, and it writes neither depth
/// nor stencil (`SV_Depth` 65, `SV_DepthGreaterEqual` 67, `SV_DepthLessEqual` 68,
/// `SV_StencilRef` 69).
pub fn given(db_shader_control: u32, outputs: &[SigElement]) -> bool {
    db_shader_control & DEPTH_BEFORE_SHADER != 0
        && db_shader_control & DEPTH_STENCIL_EXPORT == 0
        && !outputs.iter().any(|e| matches!(e.system_value, 65 | 67 | 68 | 69))
}

thread_local! {
    /// the direct DXIL path: `for_fssm` of the pixel shader being translated
    static DB_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `with_db_shader_control`'s value on this thread (0 outside it).
pub fn db_here() -> u32 {
    DB_HERE.with(|c| c.get())
}

/// Runs `f` (a pixel shader's direct DXIL translation) with `db` (`for_fssm`) as its
/// `DB_SHADER_CONTROL` (`dxil::kernel` hands it to its translator thread).
pub fn with_db_shader_control<T>(db: u32, f: impl FnOnce() -> T) -> T {
    let old = DB_HERE.with(|c| c.replace(db));
    let r = f();
    DB_HERE.with(|c| c.set(old));
    r
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::recomp::{Mode, Options, PsInterface};

    fn el(name: &str, sv: u32, reg: u32) -> SigElement {
        SigElement { name: name.into(), index: 0, system_value: sv, component_type: 3, register: reg, mask: 0xF, rw_mask: 0xF, stream: 0 }
    }

    /// The shader flags of a DXIL container (`!{i32 0, i64 <flags>` in its disassembly).
    fn dxil_flags(dis: &str) -> u64 {
        let at = dis.find("!{i32 0, i64 ").map(|i| i + "!{i32 0, i64 ".len());
        at.map(|i| dis[i..].chars().take_while(char::is_ascii_digit).collect::<String>()).and_then(|n| n.parse().ok()).unwrap_or(0)
    }

    /// Glass behind hair: a pixel shader whose console code tests depth before it runs gets the
    /// early depth-stencil test on both translators with `XCL_EARLY_DEPTH=1`, and keeps the late
    /// one with the switch off, where the console tests after it, or where it writes depth or
    /// stencil. `DB_SHADER_CONTROL` comes from the FSSM's PS stage data.
    #[test]
    fn early_depth_given_where_the_console_tests_depth_before_the_pixel_shader() {
        let target = [el("SV_Target", 64, 0)];
        // a transparent pass: early Z then late Z, kill, run for no-op colour writes, depth
        // before the program
        let glass = 0x1450;
        assert!(given(glass, &target));
        assert!(!given(0, &target), "the switch off (0) or the console testing after the program");
        assert!(!given(0x50, &target), "early Z then late Z alone is the hardware's choice");
        assert!(!given(glass | 1, &target) && !given(glass | 4, &target), "a depth / stencil export");
        for sv in [65, 67, 68, 69] {
            assert!(!given(glass, &[el("SV_Target", 64, 0), el("SV_Depth", sv, 1)]), "depth / stencil output {sv}");
        }
        assert!(given(glass, &[el("SV_Target", 64, 0), el("SV_Coverage", 66, 1)]));

        // DB_SHADER_CONTROL in the FSSM: 0x114 after the PS input table, both sub-versions
        for (sub, table) in [(5u32, 0x130usize), (6, 0x138)] {
            let mut f = vec![0u8; 0x400];
            f[0x10..0x14].copy_from_slice(&sub.to_le_bytes());
            f[table + 0x114..table + 0x118].copy_from_slice(&glass.to_le_bytes());
            assert_eq!(ps_db_shader_control(&f), Some(glass), "sub-version {sub}");
            TEST.with(|c| c.set(Some(true)));
            assert_eq!(for_fssm(&f), glass);
            TEST.with(|c| c.set(Some(false)));
            assert_eq!(for_fssm(&f), 0, "switch off");
            TEST.with(|c| c.set(None));
        }
        assert_eq!(ps_db_shader_control(&[0u8; 0x400]), None, "unknown sub-version");

        // v_mov_b32 v0, 1.0; exp mrt0 v0, v0, v0, v0 done vm; s_endpgm
        let code: Vec<u8> = [0x7E00_02F2u32, 0xF800_180F, 0, 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect();
        let psi = PsInterface { inputs: vec![el("SV_Position", 1, 0)], outputs: target.to_vec(), input_ena: 0x2, attrs: None };

        // the HLSL path
        let hlsl = |db: u32| {
            let o = Options { mode: Mode::Pixel(psi.clone()), wave64: false, ps_db_shader_control: db, ..Default::default() };
            crate::gpu::recomp::translate(&code, &o).expect("HLSL PS").hlsl
        };
        assert!(hlsl(glass).contains("[earlydepthstencil]\nXclOut main("), "{}", hlsl(glass));
        assert!(!hlsl(0).contains("earlydepthstencil"));
        assert!(!hlsl(0x50).contains("earlydepthstencil"));

        // the direct DXIL path (its test build validates through DXC, on the CPU)
        if crate::gpu::recomp::dxc::location().is_err() {
            crate::gpu::recomp::runner::skip_test("no DXC");
            return;
        }
        let ko = crate::gpu::dxil::kernel::KernelOptions { wave64: false, split: false, mem_windows: 1, sampler_base: 0 };
        let flags = |db: u32| {
            let k = with_db_shader_control(db, || crate::gpu::dxil::kernel::translate_pixel_rt32(&code, ko, &psi, 0)).expect("direct DXIL PS");
            dxil_flags(&crate::gpu::dxil::validate::disassemble(&k.dxil).expect("disassembly"))
        };
        assert_ne!(flags(glass) & 8, 0, "ForceEarlyDepthStencil");
        assert_eq!(flags(0) & 8, 0, "switch off: the late test");
        assert_eq!(flags(0x50) & 8, 0, "the console tests after the program");
        assert_eq!(db_here(), 0, "restored after the translation");
    }
}

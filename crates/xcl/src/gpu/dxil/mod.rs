//! Direct DXIL emission: console GPU code → DXIL containers without HLSL or
//! DXC. Design and roadmap: `docs/specs/2026-11-24-direct-dxil.md`.
//!
//! Layers, bottom up:
//! * [`bitstream`] — LLVM bitstream writer (unabbreviated records only);
//! * [`module`] — an LLVM 3.7 module (types, constants, one entry function,
//!   metadata) and its bitcode;
//! * [`shader`] — DXIL on top: `dx.op` intrinsics, resource handles,
//!   entry-point metadata, shader flags;
//! * [`container`] — the DXBC container (`SFI0`, signatures, `PSV0`,
//!   `DXIL`) and its digest, so no SDK DLL is needed at run time;
//! * [`validate`] — `dxil.dll` validator and DXC disassembler as test oracles.

pub mod bitstream;
pub mod cfg;
mod compact;
pub mod container;
pub mod coverage;
pub mod graphics;
pub mod kernel;
mod lanes;
mod idioms;
mod mask_exchange;
pub mod lower;
mod lower_geom;
mod lower_gfx;
pub(crate) mod lower_image;
mod lower_mem;
mod lower_round;
mod lower_valu;
mod lower_wide;
mod lower_window;
pub mod module;
pub mod native_mesh;
pub mod ops;
pub mod ops_core;
mod prelude;
pub mod reload;
pub mod shader;
pub mod ssa;
pub mod validate;
mod waterfall;

/// The shader-cache tags of `XCL_WATERFALL_LANE_OWN` / `XCL_WATERFALL_CAP` when not at their
/// defaults (`waterfall::switch_tags`), and of `XCL_COMPACT_EXIT_LOADS` (`compact::exit_loads_tag`),
/// made once.
pub(crate) fn waterfall_switch_tags() -> &'static [&'static str] {
    static T: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    T.get_or_init(|| waterfall::switch_tags().into_iter().chain(compact::exit_loads_tag()).map(|s| &*Box::leak(s.into_boxed_str())).collect())
}

#[cfg(test)]
mod compact_tests;
#[cfg(test)]
mod core_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod ops_tests;
#[cfg(test)]
mod bitreader_tests;
#[cfg(test)]
mod robustness_tests;
#[cfg(test)]
mod lone_tests;
#[cfg(test)]
mod fuzz_tests;
#[cfg(test)]
mod msaa_tests;
#[cfg(test)]
mod native_mesh_tests;
#[cfg(test)]
mod round_tests;
#[cfg(test)]
mod geometry_tests;
#[cfg(test)]
mod select_tests;

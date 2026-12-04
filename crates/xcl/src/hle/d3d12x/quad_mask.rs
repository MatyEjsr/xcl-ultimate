//! The console's quad sample mask (`OMSetSampleMaskX`, command list #142 of the newer layout).
//!
//! The console list takes a 64-bit sample mask for the pixels of each 2x2 quad: 16 bits a pixel
//! (one per sample), pixel `i` of the quad in bits `16 i ..`. A retail title fades between the
//! levels of detail of an object with it: the old and the new one are drawn with complementary
//! masks, a quarter of each quad more every few frames. XCL took the call as a console method it
//! does not know (logged, nothing done), so both levels were drawn whole, one over the other.
//!
//! With `XCL_SAMPLE_MASK=1` the mask is kept per list and a draw (DrawInstanced,
//! DrawIndexedInstanced, DispatchMesh, a drawing ExecuteIndirect) under a mask that leaves the
//! quad's first pixel out is not recorded; one that keeps it draws whole. The mask is read at quad
//! resolution: of two draws under complementary masks exactly one runs, so an object fading
//! between two levels shows one of them whole until the fade is past half, instead of both
//! overlapping. A mask that leaves every pixel out draws nothing, as on the console. The PC's
//! pipelines have one sample mask each and no per-pixel one, so a faithful port needs a second
//! pixel shader that discards the pixels the mask leaves out; this is the cheap half of it.
//! Off (the default), the call is the logged no-op it was.
//!
//! Provenance: after VIctory-Hydra (GPL-3.0, commit 60d36c7) `crates/victory-gpu/src/list.rs`
//! `sample_mask_x` (the method's slot and arguments) and `crates/victory-gpu/src/draw.rs`
//! `State::pixel_mask` (pixel `i` = sample 0 at bit `16 i`; what the title uses it for), whose
//! masked draws take a pixel shader that discards the left-out pixels
//! (`crates/victory-shader/src/emit/lower.rs` `with_pixel_mask`); written for XCL's list state
//! (`bind`) as a draw-or-skip at quad resolution, 2026-12-02.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::LazyLock;

/// The console list slot of `OMSetSampleMaskX` in the newer layout (`real::QUEUE_SHIFTED`).
pub(super) const SLOT: usize = 142;

/// `XCL_SAMPLE_MASK=1`: draws follow the console's quad sample mask (off by default).
pub(super) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XCL_SAMPLE_MASK").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// Which pixels of a 2x2 quad `mask` keeps (bit `i`: pixel `i` keeps one of its samples at least).
pub(super) fn pixels(mask: u64) -> u8 {
    (0..4).fold(0u8, |p, i| p | u8::from((mask >> (16 * i)) & 0xFFFF != 0) << i)
}

/// Whether a draw under `mask` is recorded: when the quad's first pixel is kept (the mask read at
/// quad resolution). All pixels kept: drawn; none: not drawn.
pub(super) fn draws(mask: u64) -> bool {
    pixels(mask) & 1 != 0
}

/// Draws left out under a mask, for the log.
static SKIPPED: AtomicU64 = AtomicU64::new(0);

/// A draw on a list whose mask leaves it out was not recorded.
pub(super) fn note_skipped() {
    let n = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 16 {
        crate::xlog_info!("D3D12.X: {n} draws left out under the console's quad sample mask (XCL_SAMPLE_MASK=1)");
    }
}

/// Command list #142 `OMSetSampleMaskX(mask)` of the newer layout (registered with
/// `XCL_SAMPLE_MASK=1` only). On the older layout the slot holds another method: nothing is done.
pub(super) unsafe extern "system" fn sample_mask_x(this: *mut c_void, mask: u64) -> usize {
    if !super::real::QUEUE_SHIFTED.load(Ordering::Acquire) {
        return 0;
    }
    static SEEN: AtomicBool = AtomicBool::new(false);
    if pixels(mask) != 0xF && !SEEN.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("D3D12.X: OMSetSampleMaskX({mask:#018x}): a quad sample mask that leaves pixels out – draws under it follow it at quad resolution");
    }
    super::bind::set_quad_skip(this, !draws(mask));
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 64-bit mask of quad pixels `p` (bit `i`: pixel `i`), every sample of a kept pixel set.
    fn mask_of(p: u8) -> u64 {
        (0..4).fold(0u64, |m, i| if p >> i & 1 != 0 { m | 0xFFFF << (16 * i) } else { m })
    }

    #[test]
    fn quad_sample_mask_reads_one_pixel_per_16_bits() {
        assert_eq!(pixels(u64::MAX), 0xF);
        assert_eq!(pixels(0), 0);
        // sample 0 of each pixel alone (a one-sample target)
        assert_eq!(pixels(1 | 1 << 16 | 1 << 32 | 1 << 48), 0xF);
        assert_eq!(pixels(1 << 16 | 1 << 48), 0b1010);
        // another sample of pixel 2 alone
        assert_eq!(pixels(1 << 37), 0b0100);
        for p in 0..16u8 {
            assert_eq!(pixels(mask_of(p)), p);
        }
    }

    #[test]
    fn quad_sample_mask_draws_one_of_two_complementary_masks() {
        assert!(draws(u64::MAX), "all pixels: drawn");
        assert!(!draws(0), "no pixel: nothing drawn");
        for p in 0..16u8 {
            let (a, b) = (draws(mask_of(p)), draws(mask_of(!p & 0xF)));
            assert!(a != b, "pixels {p:04b} and their complement: exactly one is drawn ({a}, {b})");
        }
        // a fade in quarters: of the four one-pixel masks exactly one draws
        assert_eq!((0..4).filter(|&i| draws(mask_of(1 << i))).count(), 1);
    }
}

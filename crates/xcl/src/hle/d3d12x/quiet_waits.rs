//! Full waits with nothing to wait for, left out (`XCL_QUIET_WAITS=1`, off by default).
//!
//! The console's cache flushes and barriers (FlushGpuCacheRangeX / FlushShaderCacheRangeX,
//! FlushPipelineX, the enhanced barrier groups) have no ranges on the PC: each is a UAV barrier
//! on every resource, where the GPU drains all its work (`list_x::flush_barrier`,
//! `list_x::uav_barrier_x`). A title waits after each of its compute passes, often two or three
//! times in a row with nothing between them, and a wait with no work recorded since the last one
//! drains nothing new but still costs the GPU an idle gap.
//!
//! With the switch on, every title call on a console list goes through `before_list_call`: a call
//! that may record work (a draw, a dispatch, a copy, a clear, a resolve, a transition barrier –
//! which may record alias copies –, a Reset, a Close, any slot not known to record nothing) marks
//! the list as written; the calls that only set state the PC list does not see leave it as it is.
//! A full wait on a list with nothing written since its last full wait is left out; any other
//! is recorded and leaves the list quiet. A list starts written (the first wait of each recording
//! is kept), so is one that was Reset or released.
//!
//! Provenance: after VIctory-Hydra (GPL-3.0, commit 60d36c7) `crates/victory-gpu/src/draw.rs`
//! `quiet_waits` / `State::wait_needed` / `State::drew` / `State::wrote` and
//! `crates/victory-gpu/src/list.rs` `barrier_groups` / `wait_needed` (`VICTORY_QUIET_WAITS`),
//! written for XCL's console list slots, 2026-12-02. Nova-victory-scarlett's notes measured
//! that on NVIDIA the cost of these waits is their number, not their scope.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::LazyLock;

/// `XCL_QUIET_WAITS=1`: full waits with nothing written since the last one are left out.
pub(super) fn enabled() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XCL_QUIET_WAITS").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// Lists that are quiet now (nothing written since their last full wait), by a hash of the list:
/// a slot holds one list. Two lists on one slot take it from each other, and the one that lost
/// it waits as it would without the switch.
const QUIET_SLOTS: usize = 1024;
static QUIET: [AtomicUsize; QUIET_SLOTS] = [const { AtomicUsize::new(0) }; QUIET_SLOTS];

fn quiet_slot(list: usize) -> &'static AtomicUsize {
    let mut h = (list >> 4).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 29;
    &QUIET[h % QUIET_SLOTS]
}

/// Something may have been written on `list`: its next full wait is recorded.
pub(super) fn wrote(list: *mut c_void) {
    let _ = quiet_slot(list as usize).compare_exchange(list as usize, 0, Ordering::AcqRel, Ordering::Relaxed);
}

fn is_quiet(list: usize) -> bool {
    quiet_slot(list).load(Ordering::Acquire) == list
}

/// Full waits left out, for the log.
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// A full wait is about to be recorded on `list`: whether it is (true: record it; the list is
/// quiet from then on). Without the switch: always true.
pub(super) fn wait_needed(list: *mut c_void) -> bool {
    if !enabled() {
        return true;
    }
    let l = list as usize;
    if is_quiet(l) {
        let n = LEFT_OUT.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 64 {
            crate::xlog_info!("D3D12.X: {n} full waits with nothing written since the last one left out (XCL_QUIET_WAITS=1)");
        }
        return false;
    }
    quiet_slot(l).store(l, Ordering::Release);
    true
}

/// Console list slots whose calls record nothing on the GPU (the list stays quiet): QueryInterface,
/// AddRef, the private data / name / device / type ones, topology, viewports, scissors, blend
/// factor, stencil reference, SetPipelineState, the root signatures and root arguments (kept by
/// XCL, `bind::put_in`), the markers and events, and of the newer layout the shading rates,
/// OMSetSampleMaskX and AllocateFromCommandAllocatorX; and the full waits themselves, which decide
/// on their own (`wait_needed`): FlushPipelineX, FlushGpuCacheRangeX / FlushShaderCacheRangeX and
/// the barrier groups. Every other slot – Release, Close, Reset, ResourceBarrier, render targets,
/// buffers, heaps – may record work.
pub(super) fn keeps_quiet(slot: usize, newer_layout: bool) -> bool {
    if matches!(slot, 0 | 1 | 3..=8 | 20..=25 | 33..=46 | 56..=58) {
        return true;
    }
    if newer_layout {
        matches!(slot, 69 | 126..=128 | 131 | 132 | 142 | 146 | 148)
    } else {
        slot == 67
    }
}

/// In front of every command list slot with `XCL_QUIET_WAITS=1` (`real::class_for`): a call that
/// may record work marks its list as written (whoever calls: marking is always safe).
pub(super) unsafe extern "system" fn before_list_call(_caller: usize, slot: u64, frame: *const u64) -> usize {
    let newer = super::real::QUEUE_SHIFTED.load(Ordering::Acquire);
    if !keeps_quiet(slot as usize, newer) {
        wrote(*frame.add(0x80 / 8) as *mut c_void);
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quiet_waits_keep_state_slots_and_mark_work_slots() {
        for newer in [false, true] {
            // state only: SetPipelineState, root signature and arguments, viewports, markers
            for slot in [1, 20, 21, 25, 33, 36, 40, 46, 57] {
                assert!(keeps_quiet(slot, newer), "slot {slot} (newer {newer}) records nothing");
            }
            // work: Release, Reset, Close, draws, dispatch, copies, ResourceBarrier, heaps,
            // vertex buffers, render targets, clears
            for slot in [2, 9, 10, 12, 13, 14, 15, 17, 26, 32, 48, 50, 51, 53] {
                assert!(!keeps_quiet(slot, newer), "slot {slot} (newer {newer}) may record work");
            }
        }
        // the full waits of each layout decide on their own; the other layout's slot is work
        assert!(keeps_quiet(67, false) && !keeps_quiet(67, true), "older FlushPipelineX; newer FillMemory");
        assert!(keeps_quiet(69, true) && !keeps_quiet(69, false), "newer FlushPipelineX; older a write");
        for slot in [131, 132, 146, 142] {
            assert!(keeps_quiet(slot, true));
        }
        // ExecuteIndirect and DispatchMesh are work: older #59 / #127, newer #61 / #129 (the
        // newer #127 is RSSetShadingRateImage)
        for (slot, newer) in [(59, false), (127, false), (59, true), (61, true), (129, true)] {
            assert!(!keeps_quiet(slot, newer), "slot {slot} (newer {newer})");
        }
    }

    #[test]
    fn quiet_waits_leave_out_a_second_wait_with_nothing_between() {
        // `wait_needed` reads the switch; the slot logic it uses is tested here directly
        let a = 0x1_2345_6780usize;
        let b = a + 0x10;
        assert!(!is_quiet(a));
        quiet_slot(a).store(a, Ordering::Release);
        assert!(is_quiet(a), "after a recorded wait the list is quiet");
        wrote(b as *mut c_void);
        assert!(is_quiet(a), "another list's work leaves it quiet");
        wrote(a as *mut c_void);
        assert!(!is_quiet(a), "its own work makes the next wait needed");
        // two lists on one slot: the one that lost it waits (never a wait left out wrongly)
        let c = (1..1 << 20).map(|k| a + (k << 4)).find(|&c| std::ptr::eq(quiet_slot(c), quiet_slot(a))).unwrap();
        quiet_slot(a).store(a, Ordering::Release);
        quiet_slot(c).store(c, Ordering::Release);
        assert!(!is_quiet(a) && is_quiet(c));
        wrote(c as *mut c_void);
        assert!(!is_quiet(a) && !is_quiet(c));
    }
}

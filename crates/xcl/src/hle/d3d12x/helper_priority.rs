//! The helpers a submitting thread hands part of its submit to and waits for (`worker_pool`'s
//! `xcl-copy-*`, `look_overlap`'s thread) run at that thread's priority while they do it.
//!
//! They start at the normal priority, and a console title runs its render and submit threads
//! above it: with the CPUs busy (a retail world: the title's threads, DirectStorage's
//! decompression, driver compiles, the driver's own background threads on 12 logical CPUs) each
//! title thread at its higher priority went before the helper its submitting thread waited for,
//! and the submit waited for the helper's turn (a world's submits waited 45 - 337 ms in 2 s for
//! the look's side part). What a helper does for a submit runs at the priority the submit would
//! have run it at on its own thread: never below normal, never time-critical.
//! `XCL_HELPER_PRIORITY=0`: the helpers stay at the normal priority, as before. Logs its setting
//! once.

use std::sync::OnceLock;
use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_NORMAL};

/// The priority a helper starts at (Windows' default for a new thread).
pub(super) const START: i32 = THREAD_PRIORITY_NORMAL;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HELPER_PRIORITY").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_HELPER_PRIORITY{}: the threads a submit hands work to and waits for (copy workers, the look's side thread) {}",
            if on { "" } else { "=0" },
            if on { "run at the submitting thread's priority (normal to highest) while they do it; =0: at normal" } else { "run at the normal priority" }
        );
        on
    })
}

/// The priority a helper takes for work handed out by a thread at `caller` (None: `caller` is
/// Windows' error return, nothing is changed): the caller's, at least normal and at most highest
/// (a time-critical title thread's helper does not starve the system's).
fn level_for(caller: i32) -> Option<i32> {
    // (THREAD_PRIORITY_ERROR_RETURN is i32::MAX)
    (caller != i32::MAX).then(|| caller.clamp(THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_HIGHEST))
}

/// The priority the calling (submitting) thread's helpers take for the work it hands out now
/// (None: leave them as they are: switched off, or not known).
pub(super) fn for_helpers() -> Option<i32> {
    if !on() {
        return None;
    }
    level_for(unsafe { GetThreadPriority(GetCurrentThread()) })
}

/// The calling helper thread, at `current` now, takes `wanted` (`for_helpers` of the thread that
/// handed it its work) if that differs.
pub(super) fn adopt(current: &mut i32, wanted: Option<i32>) {
    if let Some(w) = wanted.filter(|&w| w != *current) {
        if unsafe { SetThreadPriority(GetCurrentThread(), w) } != 0 {
            *current = w;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_TIME_CRITICAL};

    #[test]
    fn helpers_follow_the_submitter_between_normal_and_highest() {
        assert_eq!(level_for(THREAD_PRIORITY_NORMAL), Some(THREAD_PRIORITY_NORMAL));
        assert_eq!(level_for(THREAD_PRIORITY_ABOVE_NORMAL), Some(THREAD_PRIORITY_ABOVE_NORMAL));
        assert_eq!(level_for(THREAD_PRIORITY_HIGHEST), Some(THREAD_PRIORITY_HIGHEST));
        assert_eq!(level_for(THREAD_PRIORITY_TIME_CRITICAL), Some(THREAD_PRIORITY_HIGHEST), "never time-critical");
        for low in [THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_IDLE] {
            assert_eq!(level_for(low), Some(THREAD_PRIORITY_NORMAL), "never below normal ({low})");
        }
        assert_eq!(level_for(i32::MAX), None, "the error return changes nothing");
    }

    #[test]
    fn a_helper_takes_the_priority_it_is_handed_and_keeps_it_otherwise() {
        std::thread::spawn(|| {
            let mut current = START;
            adopt(&mut current, None);
            assert_eq!(current, START);
            adopt(&mut current, Some(THREAD_PRIORITY_ABOVE_NORMAL));
            assert_eq!(current, THREAD_PRIORITY_ABOVE_NORMAL);
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, THREAD_PRIORITY_ABOVE_NORMAL);
            adopt(&mut current, Some(THREAD_PRIORITY_NORMAL));
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, THREAD_PRIORITY_NORMAL);
        })
        .join()
        .unwrap();
    }
}

//! The priorities the title's threads ask for (`SetThreadPriority`, `GetThreadPriority`).
//!
//! On the console the title has its cores to itself, so a thread it runs at THREAD_PRIORITY_IDLE
//! (a streaming thread, say) runs whenever its other threads wait. On the PC an idle-priority
//! thread (base 1 in the normal class) runs only when no other thread on its CPUs wants one – XCL's
//! own workers, the driver's, other programs' – or when Windows' starvation boost lifts it for a
//! moment every few seconds. Whether a title's late streaming comes from that is not measured yet.
//!
//! `XCL_TITLE_PRIORITIES=1` (off by default, for an A/B run): a title thread that asks for the
//! idle priority runs at the lowest one instead (base 6), where a title thread that asks for the
//! lowest already runs. It then takes turns with XCL's preload and backlog pipeline workers (also
//! at the lowest) and stays behind everything at below normal and up: XCL's normal-band pipeline
//! builds (`dxc::idle_priority`), copies, looks and DirectStorage work, and the title's own
//! threads. A wake boost (+1) brings it to 7, still under a normal thread pinned to the same CPU.
//! Every other value passes to Windows as it is (the realtime class's -7..-3 and 3..6 are refused
//! there as before). `GetThreadPriority` answers idle while the thread is still at the lowest it
//! was given. Unset or `0`: both calls go straight to Windows, with no bookkeeping.
//!
//! With the switch on, each thread's first ask of idle or the lowest is logged with the priority
//! it got: at info when raised, at debug otherwise; other asks are noted and logged only while
//! the debug level is on (and at debug when Windows refused one). Lock order: `THREADS` is a leaf.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation as fnd;
use windows_sys::Win32::System::Threading as thr;
use windows_sys::Win32::System::Threading::{
    THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_BELOW_NORMAL,
    THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL, THREAD_PRIORITY_TIME_CRITICAL,
};

use super::{BOOL, HANDLE};

/// (THREAD_PRIORITY_ERROR_RETURN)
const ERROR_RETURN: i32 = i32::MAX;
/// the priority an idle ask runs at (`XCL_TITLE_PRIORITIES`)
const RAISED: i32 = THREAD_PRIORITY_LOWEST;
/// threads remembered at most; past it the map starts over (threads gone leave their entry)
const MAX_THREADS: usize = 4096;

/// `XCL_TITLE_PRIORITIES`: whether a title thread asking for the idle priority runs at the lowest
/// (off unless set to something other than `0`).
pub fn raise_low() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = raise_low_from(std::env::var("XCL_TITLE_PRIORITIES").ok().as_deref());
        crate::xlog_info!(
            "kernelx: title threads asking for the idle priority run {} (XCL_TITLE_PRIORITIES={})",
            if on { "at the lowest" } else { "at idle" },
            on as u8
        );
        on
    })
}

/// `XCL_TITLE_PRIORITIES` from its value (unset, empty or `0`: off).
fn raise_low_from(v: Option<&str>) -> bool {
    v.map_or(false, |v| !matches!(v.trim(), "" | "0"))
}

/// The priority a title thread that asks for `asked` runs at (`raise`: `raise_low`).
pub fn title_priority(asked: i32, raise: bool) -> i32 {
    if raise && asked == THREAD_PRIORITY_IDLE {
        RAISED
    } else {
        asked
    }
}

/// What `GetThreadPriority` answers for a thread that runs at `now`, whose last granted ask was
/// for `asked` and got `given`: the ask while the thread is still at what it was given.
fn reported_priority(now: i32, last: Option<(i32, i32)>) -> i32 {
    match last {
        Some((asked, given)) if now == given && now != ERROR_RETURN => asked,
        _ => now,
    }
}

/// A priority's name for the log.
fn name(p: i32) -> &'static str {
    match p {
        THREAD_PRIORITY_IDLE => "idle",
        THREAD_PRIORITY_LOWEST => "lowest",
        THREAD_PRIORITY_BELOW_NORMAL => "below normal",
        THREAD_PRIORITY_NORMAL => "normal",
        THREAD_PRIORITY_ABOVE_NORMAL => "above normal",
        THREAD_PRIORITY_HIGHEST => "highest",
        THREAD_PRIORITY_TIME_CRITICAL => "time-critical",
        THREAD_MODE_BACKGROUND_BEGIN => "background begin",
        THREAD_MODE_BACKGROUND_END => "background end",
        ERROR_RETURN => "unknown",
        -7..=-3 | 3..=6 => "realtime-class value",
        _ => "invalid",
    }
}

/// The bit of `logged` for an ask of `p` (one for every value outside -15..15).
fn log_bit(p: i32) -> u32 {
    if (-15..=15).contains(&p) {
        1 << (p + 15)
    } else {
        1 << 31
    }
}

/// A title thread's asks.
struct Thread {
    /// its creation time (a thread id is used again once its thread is gone)
    created: u64,
    /// its last granted ask that changed its priority, and what it got
    last: Option<(i32, i32)>,
    /// the asks logged so far (`log_bit`)
    logged: u32,
}

/// Title threads by id (`MAX_THREADS` at most).
static THREADS: Mutex<BTreeMap<u32, Thread>> = Mutex::new(BTreeMap::new());
/// whether some thread runs at another priority than it asked for (`GetThreadPriority` looks)
static ANY_GIVEN_OTHER: AtomicBool = AtomicBool::new(false);

/// Thread `h`'s id and creation time, None when Windows does not say.
unsafe fn identity(h: HANDLE) -> Option<(u32, u64)> {
    let id = thr::GetThreadId(h);
    if id == 0 {
        return None;
    }
    let zero = fnd::FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
    if thr::GetThreadTimes(h, &mut created, &mut exited, &mut kernel, &mut user) == 0 {
        return Some((id, 0));
    }
    Some((id, (created.dwHighDateTime as u64) << 32 | created.dwLowDateTime as u64))
}

/// Thread `h`'s name, if it has one.
unsafe fn thread_name(h: HANDLE) -> String {
    let mut p: *mut u16 = std::ptr::null_mut();
    if thr::GetThreadDescription(h, &mut p) < 0 || p.is_null() {
        return String::new();
    }
    let s = crate::util::from_wide_ptr(p).unwrap_or_default();
    fnd::LocalFree(p as *mut std::ffi::c_void);
    s
}

/// Thread `h` asked for `asked` and was given `given` (`granted`: Windows took it, else it failed
/// with `error`). Remembers a granted ask and logs each thread's first ask of each priority.
unsafe fn note(h: HANDLE, asked: i32, given: i32, granted: bool, error: u32) {
    let Some((id, created)) = identity(h) else { return };
    let first = {
        let mut threads = THREADS.lock().unwrap_or_else(|e| e.into_inner());
        if threads.len() >= MAX_THREADS && !threads.contains_key(&id) {
            threads.clear();
        }
        let t = threads.entry(id).or_insert(Thread { created, last: None, logged: 0 });
        if t.created != created {
            *t = Thread { created, last: None, logged: 0 };
        }
        if granted && (-15..=15).contains(&asked) {
            t.last = Some((asked, given));
            if asked != given {
                ANY_GIVEN_OTHER.store(true, Ordering::Relaxed);
            }
        }
        let bit = log_bit(asked);
        let first = t.logged & bit == 0;
        t.logged |= bit;
        first
    };
    if !first {
        return;
    }
    let got = thr::GetThreadPriority(h);
    let who = match thread_name(h) {
        n if n.is_empty() => format!("thread {id}"),
        n => format!("thread {id} ({n})"),
    };
    if !granted {
        crate::xlog_debug!("kernelx: {who} asked for priority {asked} ({}): Windows refused {given} (error {error}), runs at {got} ({})", name(asked), name(got));
    } else if given != asked {
        crate::xlog_info!("kernelx: {who} asked for priority {asked} ({}), runs at {got} ({}) (XCL_TITLE_PRIORITIES)", name(asked), name(got));
    } else {
        crate::xlog_debug!("kernelx: {who} asked for priority {asked} ({}), runs at {got} ({})", name(asked), name(got));
    }
}

/// `SetThreadPriority` with `raise` (`raise_low`) in place of the switch. Off: Windows' call alone.
unsafe fn set_priority(h: HANDLE, asked: i32, raise: bool) -> BOOL {
    if !raise {
        return thr::SetThreadPriority(h, asked);
    }
    let given = title_priority(asked, raise);
    let ok = thr::SetThreadPriority(h, given);
    // (only an ask that lands at `RAISED` has to be remembered for `get_priority`: any other leaves
    // the thread elsewhere, where Windows' answer is the right one)
    if given == RAISED || crate::log::enabled(crate::log::Level::Debug) {
        let e = fnd::GetLastError();
        note(h, asked, given, ok != 0, e);
        fnd::SetLastError(e);
    }
    ok
}

/// `GetThreadPriority` with `raise` (`raise_low`) in place of the switch.
unsafe fn get_priority(h: HANDLE, raise: bool) -> i32 {
    let now = thr::GetThreadPriority(h);
    // (only a raised thread answers other than Windows: it runs at `RAISED`)
    if !raise || now != RAISED || !ANY_GIVEN_OTHER.load(Ordering::Relaxed) {
        return now;
    }
    super::keep_last_error(|| {
        let Some((id, created)) = identity(h) else { return now };
        let last = THREADS.lock().unwrap_or_else(|e| e.into_inner()).get(&id).filter(|t| t.created == created).and_then(|t| t.last);
        reported_priority(now, last)
    })
}

pub unsafe extern "system" fn SetThreadPriority(h: HANDLE, priority: i32) -> BOOL {
    set_priority(h, priority, raise_low())
}

pub unsafe extern "system" fn GetThreadPriority(h: HANDLE) -> i32 {
    get_priority(h, raise_low())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_is_on_unless_zero() {
        assert!(!raise_low_from(None));
        assert!(!raise_low_from(Some("")));
        assert!(!raise_low_from(Some("0")));
        assert!(!raise_low_from(Some(" 0 ")));
        assert!(raise_low_from(Some("1")));
        assert!(raise_low_from(Some(" 1 ")));
    }

    /// Idle runs at the lowest; the rest as asked (the realtime class's values among them: Windows
    /// refuses those as before, never lowering a thread).
    #[test]
    fn idle_runs_at_the_lowest() {
        assert_eq!(title_priority(THREAD_PRIORITY_IDLE, true), THREAD_PRIORITY_LOWEST);
        for p in (-7..=-3).chain([THREAD_PRIORITY_LOWEST]) {
            assert_eq!(title_priority(p, true), p, "{p}");
        }
        for p in [
            THREAD_PRIORITY_BELOW_NORMAL,
            THREAD_PRIORITY_NORMAL,
            THREAD_PRIORITY_ABOVE_NORMAL,
            THREAD_PRIORITY_HIGHEST,
            THREAD_PRIORITY_TIME_CRITICAL,
            THREAD_MODE_BACKGROUND_BEGIN,
            THREAD_MODE_BACKGROUND_END,
            3,
            6,
            -8,
            -14,
            -16,
            16,
        ] {
            assert_eq!(title_priority(p, true), p, "{p}");
        }
    }

    /// `XCL_TITLE_PRIORITIES=0`: every priority as asked.
    #[test]
    fn switched_off_passes_every_priority() {
        for p in (-16..=16).chain([THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END]) {
            assert_eq!(title_priority(p, false), p, "{p}");
        }
    }

    /// GetThreadPriority answers the ask while the thread runs at what it was given.
    #[test]
    fn reads_back_the_ask() {
        let b = RAISED;
        assert_eq!(reported_priority(b, Some((THREAD_PRIORITY_IDLE, b))), THREAD_PRIORITY_IDLE);
        assert_eq!(reported_priority(b, Some((b, b))), b);
        assert_eq!(reported_priority(b, None), b);
        // (someone set it since, past XCL: Windows' answer)
        assert_eq!(reported_priority(THREAD_PRIORITY_NORMAL, Some((THREAD_PRIORITY_IDLE, b))), THREAD_PRIORITY_NORMAL);
        assert_eq!(reported_priority(ERROR_RETURN, Some((THREAD_PRIORITY_IDLE, b))), ERROR_RETURN);
    }

    #[test]
    fn log_bits_are_apart() {
        let bits: Vec<u32> = (-15..=15).map(log_bit).collect();
        for (i, a) in bits.iter().enumerate() {
            assert_eq!(a.count_ones(), 1);
            assert!(bits[i + 1..].iter().all(|b| b != a));
        }
        assert_eq!(log_bit(THREAD_MODE_BACKGROUND_BEGIN), 1 << 31);
        assert_eq!(name(THREAD_PRIORITY_IDLE), "idle");
        assert_eq!(name(-5), "realtime-class value");
        assert_eq!(name(-9), "invalid");
    }

    /// On a thread of its own: an idle ask runs at the lowest and reads back as idle; a lowest,
    /// below-normal or highest one as asked; with the switch off, idle is idle.
    #[test]
    fn a_thread_asking_for_idle_runs_at_the_lowest() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert_eq!(set_priority(me, THREAD_PRIORITY_IDLE, true), 1);
            assert_eq!(thr::GetThreadPriority(me), THREAD_PRIORITY_LOWEST);
            assert_eq!(get_priority(me, true), THREAD_PRIORITY_IDLE);
            assert_eq!(set_priority(me, THREAD_PRIORITY_LOWEST, true), 1);
            assert_eq!(thr::GetThreadPriority(me), THREAD_PRIORITY_LOWEST);
            assert_eq!(get_priority(me, true), THREAD_PRIORITY_LOWEST);
            assert_eq!(set_priority(me, THREAD_PRIORITY_IDLE, true), 1);
            assert_eq!(get_priority(me, true), THREAD_PRIORITY_IDLE);
            assert_eq!(set_priority(me, THREAD_PRIORITY_BELOW_NORMAL, true), 1);
            assert_eq!(get_priority(me, true), THREAD_PRIORITY_BELOW_NORMAL);
            assert_eq!(set_priority(me, THREAD_PRIORITY_HIGHEST, true), 1);
            assert_eq!(thr::GetThreadPriority(me), THREAD_PRIORITY_HIGHEST);
            assert_eq!(get_priority(me, true), THREAD_PRIORITY_HIGHEST);
            assert_eq!(set_priority(me, THREAD_PRIORITY_IDLE, false), 1);
            assert_eq!(thr::GetThreadPriority(me), THREAD_PRIORITY_IDLE);
            assert_eq!(get_priority(me, false), THREAD_PRIORITY_IDLE);
        })
        .join()
        .unwrap();
    }

    /// A refused ask (an invalid value, a realtime-class one) leaves the thread and what it reads
    /// back as they were, with Windows' error.
    #[test]
    fn a_refused_ask_changes_nothing() {
        std::thread::spawn(|| unsafe {
            let me = thr::GetCurrentThread();
            assert_eq!(set_priority(me, THREAD_PRIORITY_IDLE, true), 1);
            for p in [-9, -4] {
                fnd::SetLastError(0);
                assert_eq!(set_priority(me, p, true), 0, "{p}");
                assert_eq!(fnd::GetLastError(), fnd::ERROR_INVALID_PARAMETER, "{p}");
                assert_eq!(thr::GetThreadPriority(me), THREAD_PRIORITY_LOWEST, "{p}");
                assert_eq!(get_priority(me, true), THREAD_PRIORITY_IDLE, "{p}");
            }
        })
        .join()
        .unwrap();
    }
}

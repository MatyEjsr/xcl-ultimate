//! `XCL_LOOK_OVERLAP` (on unless `0`): one thread of its own runs the part of a submit's refresh
//! that needs no written page while the submitting thread looks for CPU writes (`title_textures`),
//! instead of after the look. A retail title's world spent 12-15 ms of every submit in the look
//! (kernel time walking ~9.6 GB of page tables, one call at a time however many threads call),
//! and then the sparse windows' own work, the texture page mappings and the whole uploads of new
//! textures one after the other on the same thread.
//!
//! `alongside(side, main)` runs `side` on the thread and `main` on the caller, and returns once
//! both are done, so `side` may borrow from the caller's stack (as `worker_pool::run` does). When
//! the thread is not there or busy, `side` runs first on the caller.
//!
//! Lock order: `SLOT` is a leaf: nothing is locked while it is held, and `side` runs without it.
//! What `side` itself may lock is the caller's business (`title_textures::refresh_parts`: never a
//! lock the look holds for long, `REFRESH` or `ONE_LOOK`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The job handed to the thread: the caller's closure, valid until `alongside` has seen it done.
struct Job {
    f: *const (dyn Fn() + Sync),
    /// the priority the thread takes for it (`helper_priority::for_helpers` of the caller)
    priority: Option<i32>,
}

// SAFETY: the pointer is only used while `alongside` (which holds the closure) waits for it.
unsafe impl Send for Job {}

struct Slot {
    /// the job not taken yet
    job: Option<Job>,
    /// jobs handed out and jobs finished (`alongside` waits for its own number), and the last job
    /// whose outcome its caller took (`wait_for`): `panicked` and `ended` are the last job's only,
    /// so no job is handed out before the one before it was taken
    given: u64,
    done: u64,
    collected: u64,
    /// the last job panicked, and when it ended
    panicked: bool,
    ended: Option<Instant>,
}

static SLOT: Mutex<Slot> = Mutex::new(Slot { job: None, given: 0, done: 0, collected: 0, panicked: false, ended: None });
static WAKE: Condvar = Condvar::new();
static DONE: Condvar = Condvar::new();

/// `XCL_LOOK_OVERLAP=0`: the refresh runs all of its parts on the submitting thread, as before.
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LOOK_OVERLAP").map_or(true, |v| v.trim() != "0"))
}

fn worker() {
    let mut priority = super::helper_priority::START;
    loop {
        let job = {
            let mut s = SLOT.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = s.job.take() {
                    break j;
                }
                s = WAKE.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        // (the caller waits for it: it runs at the caller's priority)
        super::helper_priority::adopt(&mut priority, job.priority);
        // SAFETY: `alongside` waits for `done` to reach its number before the closure goes away
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job.f)() }));
        let mut s = SLOT.lock().unwrap_or_else(|e| e.into_inner());
        s.done += 1;
        s.panicked = ran.is_err();
        s.ended = Some(Instant::now());
        DONE.notify_all();
    }
}

/// The thread, started with the first use (false: it could not be).
fn started() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| std::thread::Builder::new().name("xcl-look-overlap".into()).spawn(worker).is_ok())
}

/// How `alongside` went.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Overlap {
    /// `side` ran on the thread (false: first, on the caller)
    pub on_thread: bool,
    /// how long the caller waited for `side` after `main` was done
    pub waited: Duration,
}

/// Hands `side` to the thread: its number, None when the thread is not there or busy.
fn hand_out(side: &(dyn Fn() + Sync)) -> Option<u64> {
    if !started() {
        return None;
    }
    let priority = super::helper_priority::for_helpers();
    let mut s = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    // (one job at a time: the caller holds `REFRESH`, so another is never there; were it, the
    // caller does its own. Also until the last job's caller took its outcome: a job handed out
    // before would put its own in `panicked` and `ended` first)
    if s.job.is_some() || s.done != s.given || s.collected != s.given {
        return None;
    }
    // SAFETY: the pointer outlives the thread's use of it (`Wait` waits for it, also on a panic
    // of `main`)
    let erased: *const (dyn Fn() + Sync) = unsafe { std::mem::transmute::<&(dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(side) };
    s.job = Some(Job { f: erased, priority });
    s.given += 1;
    WAKE.notify_one();
    Some(s.given)
}

/// Until job `ticket` is done: when it ended, and whether it panicked.
fn wait_for(ticket: u64) -> (Instant, bool) {
    let mut s = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    while s.done < ticket {
        s = DONE.wait(s).unwrap_or_else(|e| e.into_inner());
    }
    s.collected = ticket;
    (s.ended.unwrap_or_else(Instant::now), std::mem::take(&mut s.panicked))
}

/// A job handed out: waited for when dropped unless `wait` was (a panic of `main` too, so the
/// closure it borrows outlives the thread's use of it).
struct Wait {
    ticket: u64,
    waited: bool,
}

impl Wait {
    fn wait(mut self) -> (Instant, bool) {
        self.waited = true;
        wait_for(self.ticket)
    }
}

impl Drop for Wait {
    fn drop(&mut self) {
        if !self.waited {
            wait_for(self.ticket);
        }
    }
}

/// `side` on the thread and `main` on the caller, at the same time; returns `main`'s result once
/// both are done. A panic of `side` panics here, after `main` is done (its work was not done:
/// nothing may go on as if it was).
pub(super) fn alongside<R>(side: &(dyn Fn() + Sync), main: impl FnOnce() -> R) -> (R, Overlap) {
    let Some(ticket) = hand_out(side) else {
        // (first, on the caller; a panic of it, too, once `main` is done)
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(side));
        let r = main();
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        return (r, Overlap::default());
    };
    let pending = Wait { ticket, waited: false };
    let r = main();
    let main_done = Instant::now();
    let (ended, panicked) = pending.wait();
    if panicked {
        panic!("look_overlap: the refresh's side part panicked on its thread");
    }
    (r, Overlap { on_thread: true, waited: ended.saturating_duration_since(main_done) })
}

/// `XCL_LOOK_OVERLAP_LATE` (on unless `0`; only with `XCL_LOOK_OVERLAP`): the submit joins the side
/// part after its own sparse update and page mappings (`title_textures::refresh_parts`), not right
/// after the look, so what the side part takes past the look runs alongside those instead of being
/// waited for. A retail title's world waited 1.23 ms a submit for it after the look (2.26 ms on the
/// side thread; up to 262 ms in one submit while it streamed), with the submit's own sparse update
/// 3.6-3.8 ms after it. `0`: joined right after the look, as before.
pub(super) fn late() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && parse_late(std::env::var("XCL_LOOK_OVERLAP_LATE").ok().as_deref());
        crate::xlog_info!(
            "D3D12.X: XCL_LOOK_OVERLAP_LATE={}: {}",
            u8::from(on),
            if on {
                "a submit joins its look's side part after its own sparse update and page mappings, not right after the look (0: right after the look, as before)"
            } else {
                "a submit joins its look's side part right after the look, as before (1: after its own sparse update and page mappings)"
            }
        );
        on
    })
}

fn parse_late(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

/// A side part handed out by `begin`: `join` waits for it (dropped without, it is waited for all
/// the same, and a panic of it comes back unless the caller is panicking already), so the closure
/// it borrows (`'a`) outlives the thread's use of it.
pub(super) struct Pending<'a> {
    wait: Option<Wait>,
    _side: std::marker::PhantomData<&'a (dyn Fn() + Sync)>,
}

impl Pending<'_> {
    /// Until the side part is done: how it went (`waited`: from this call on). A panic of the side
    /// part panics here.
    pub(super) fn join(mut self) -> Overlap {
        let Some(w) = self.wait.take() else { return Overlap::default() };
        let from = Instant::now();
        let (ended, panicked) = w.wait();
        if panicked {
            panic!("look_overlap: the refresh's side part panicked on its thread");
        }
        Overlap { on_thread: true, waited: ended.saturating_duration_since(from) }
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if let Some(w) = self.wait.take() {
            let (_, panicked) = w.wait();
            if panicked && !std::thread::panicking() {
                panic!("look_overlap: the refresh's side part panicked on its thread");
            }
        }
    }
}

/// `side` on the thread and `main` on the caller, as `alongside`, but returns once `main` is done:
/// the caller joins `side` later (`Pending::join`) and may do more of its own work meanwhile. When
/// the thread is not there or busy, `side` runs first on the caller (a panic of it comes back once
/// `main` is done, as in `alongside`), and `join` returns at once.
pub(super) fn begin<'a, R>(side: &'a (dyn Fn() + Sync), main: impl FnOnce() -> R) -> (Pending<'a>, R) {
    let Some(ticket) = hand_out(side) else {
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(side));
        let r = main();
        if let Err(panic) = ran {
            std::panic::resume_unwind(panic);
        }
        return (Pending { wait: None, _side: std::marker::PhantomData }, r);
    };
    // (made before `main` runs: a panic of `main` drops it, which waits for `side`)
    let pending = Pending { wait: Some(Wait { ticket, waited: false }), _side: std::marker::PhantomData };
    let r = main();
    (pending, r)
}

/// What the side parts of the refreshes did, for the line (`note`): [refreshes that overlapped,
/// those whose side part ran on the caller, µs on the side, µs waited for it after the look,
/// textures sent whole, their bytes]
static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A refresh's side part took `side` and sent `textures` new textures (`bytes`); `how`: how
/// `alongside` went. One line every 1024 refreshes (and at the 64th).
pub(super) fn note(how: Overlap, side: Duration, textures: usize, bytes: u64) {
    let add = |k: usize, v: u64| TOTALS[k].fetch_add(v, Ordering::Relaxed) + v;
    let n = add(0, 1);
    add(1, (!how.on_thread) as u64);
    add(2, side.as_micros() as u64);
    add(3, how.waited.as_micros() as u64);
    add(4, textures as u64);
    add(5, bytes);
    if n == 64 || n % 1024 == 0 {
        let t: [u64; 6] = std::array::from_fn(|k| TOTALS[k].load(Ordering::Relaxed));
        let per = |v: u64| v as f64 / t[0].max(1) as f64 / 1e3;
        crate::xlog_info!(
            "D3D12.X: look overlap (XCL_LOOK_OVERLAP=0: after the look, as before): {} submits so far ran the sparse windows' own work, the texture page mappings and {} new textures ({} MB, whole) while their look ran: {:.2} ms a submit on the side thread, {:.2} ms of it waited for after the look ({} ran first on the submitting thread)",
            t[0],
            t[4],
            t[5] >> 20,
            per(t[2]),
            per(t[3]),
            t[1]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// Both parts run once, `main`'s result comes back, and `side` may borrow the caller's stack:
    /// it is done by the time `alongside` returns, also when it is slower than `main`.
    #[test]
    fn both_parts_run_once_and_side_is_done_on_return() {
        for round in 0..50u64 {
            let side_runs = AtomicUsize::new(0);
            let seen = Mutex::new(Vec::new());
            let (r, how) = alongside(
                &|| {
                    if round % 2 == 0 {
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    seen.lock().unwrap().push(round);
                    side_runs.fetch_add(1, Ordering::SeqCst);
                },
                || round * 3,
            );
            assert_eq!(r, round * 3);
            assert_eq!(side_runs.load(Ordering::SeqCst), 1, "round {round}");
            assert_eq!(*seen.lock().unwrap(), [round]);
            if how.on_thread && round % 2 == 0 {
                assert!(how.waited <= Duration::from_secs(5));
            }
        }
    }

    /// With the thread there, `side` runs on it while `main` runs on the caller.
    #[test]
    fn side_runs_on_its_own_thread_at_the_same_time() {
        let caller = std::thread::current().id();
        let side_thread = Mutex::new(None);
        // (`main` waits for `side` to have begun: only possible when they run at once)
        let begun = AtomicUsize::new(0);
        let (_, how) = alongside(
            &|| {
                *side_thread.lock().unwrap() = Some(std::thread::current().id());
                begun.store(1, Ordering::SeqCst);
            },
            || {
                let t = Instant::now();
                while begun.load(Ordering::SeqCst) == 0 && t.elapsed() < Duration::from_secs(5) {
                    std::thread::yield_now();
                }
            },
        );
        if how.on_thread {
            assert_eq!(begun.load(Ordering::SeqCst), 1);
            assert_ne!(side_thread.lock().unwrap().unwrap(), caller);
        } else {
            assert_eq!(side_thread.lock().unwrap().unwrap(), caller);
        }
    }

    /// A panic of `side` panics `alongside` once `main` is done, and the thread takes the next job.
    #[test]
    fn a_panic_of_the_side_part_comes_back_to_the_caller() {
        let main_done = AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            alongside(&|| panic!("side"), || {
                main_done.store(1, Ordering::SeqCst);
            })
        }));
        assert!(r.is_err());
        assert_eq!(main_done.load(Ordering::SeqCst), 1);
        let n = AtomicUsize::new(0);
        alongside(&|| {
            n.fetch_add(1, Ordering::SeqCst);
        }, || ());
        assert_eq!(n.load(Ordering::SeqCst), 1);
    }

    /// `begin`: `main` runs and returns at once; `side` has run once when `join` returns, also
    /// when the caller does more work between the two.
    #[test]
    fn begin_then_join_runs_side_once_by_the_join() {
        for round in 0..50u64 {
            let side_runs = AtomicUsize::new(0);
            let side = || {
                if round % 2 == 0 {
                    std::thread::sleep(Duration::from_millis(1));
                }
                side_runs.fetch_add(1, Ordering::SeqCst);
            };
            let (pending, r) = begin(&side, || round + 1);
            assert_eq!(r, round + 1);
            // (the caller's own work between the two)
            std::hint::black_box((0..1000u64).sum::<u64>());
            let how = pending.join();
            assert_eq!(side_runs.load(Ordering::SeqCst), 1, "round {round}");
            assert!(how.waited <= Duration::from_secs(5));
        }
    }

    /// A `Pending` dropped without `join` (an early return) still waits for `side`, and the thread
    /// takes the next job.
    #[test]
    fn a_pending_dropped_without_join_waits_for_the_side_part() {
        let done = AtomicUsize::new(0);
        {
            let side = || {
                std::thread::sleep(Duration::from_millis(2));
                done.fetch_add(1, Ordering::SeqCst);
            };
            let (pending, ()) = begin(&side, || ());
            drop(pending);
            assert_eq!(done.load(Ordering::SeqCst), 1);
        }
        let n = AtomicUsize::new(0);
        let side = || {
            n.fetch_add(1, Ordering::SeqCst);
        };
        let (pending, ()) = begin(&side, || ());
        pending.join();
        assert_eq!(n.load(Ordering::SeqCst), 1);
    }

    /// A panic of the side part comes back at `join`.
    #[test]
    fn a_panic_of_a_begun_side_part_comes_back_at_the_join() {
        let r = std::panic::catch_unwind(|| {
            let side = || panic!("side");
            let (pending, ()) = begin(&side, || ());
            pending.join()
        });
        assert!(r.is_err());
    }

    #[test]
    fn late_join_is_on_unless_zero() {
        assert!(parse_late(None));
        assert!(parse_late(Some("1")));
        assert!(parse_late(Some(" 1 ")));
        assert!(!parse_late(Some("0")));
        assert!(!parse_late(Some(" 0")));
    }

    /// A job's outcome stays its caller's: no job is handed out between a job's end and its caller
    /// taking whether it panicked (another's would put its own outcome there first).
    #[test]
    fn a_finished_job_keeps_its_outcome_until_its_caller_takes_it() {
        let side: &(dyn Fn() + Sync) = &|| panic!("side");
        let t = Instant::now();
        // (other tests may have the thread meanwhile)
        let ticket = loop {
            if let Some(ticket) = hand_out(side) {
                break ticket;
            }
            assert!(started() && t.elapsed() < Duration::from_secs(10), "the thread takes no job");
            std::thread::yield_now();
        };
        let done = || SLOT.lock().unwrap_or_else(|e| e.into_inner()).done >= ticket;
        while !done() {
            assert!(t.elapsed() < Duration::from_secs(10), "the job never ended");
            std::thread::yield_now();
        }
        assert_eq!(hand_out(&|| ()), None, "a job handed out before the outcome was taken");
        let (_, panicked) = wait_for(ticket);
        assert!(panicked);
    }
}

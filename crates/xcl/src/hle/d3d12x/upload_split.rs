//! Diagnostic (`XCL_TEXTURE_SPLIT`, on unless `0`): where the time of the submits' texture uploads
//! (`title_textures::upload_all`, on the submitting thread and in the side part of a look) and of
//! the side parts themselves (`XCL_LOOK_OVERLAP`) goes. A retail title's run showed one submit's
//! "texture uploads" at 2,041 ms for 1,652 textures and side parts of 1,647 ms the submit waited
//! for, with nothing saying whether that was the CPU reading and detiling the title's memory, the
//! driver, or the waits for the GPU to give back upload buffers (`title_textures::reclaim`).
//!
//! The parts are added on the thread that does them (thread-local, so the side thread's and the
//! submitting thread's calls are told apart), then into the totals when a call ends (`Call`). A
//! line every 2 s (`line`) has the totals; a call or a side part of 250 ms or more gets a line of
//! its own (one a second at most).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// the parts of the uploads, in ns or a count
pub(super) const CALLS: usize = 0;
pub(super) const TOTAL_NS: usize = 1;
pub(super) const SELECTED: usize = 2;
pub(super) const COMPARE_NS: usize = 3;
pub(super) const COMPARED: usize = 4;
pub(super) const UNCHANGED: usize = 5;
pub(super) const LEVEL_NS: usize = 6;
pub(super) const LEVELS: usize = 7;
pub(super) const LEVELS_SHARED: usize = 8;
pub(super) const LEVEL_PAGES_NS: usize = 9;
pub(super) const MAPPINGS_NS: usize = 10;
pub(super) const TAKE_NS: usize = 11;
pub(super) const TAKE_MISSES: usize = 12;
pub(super) const TAKE_NEW_BYTES: usize = 13;
pub(super) const FILL_NS: usize = 14;
pub(super) const FILL_BYTES: usize = 15;
pub(super) const RECORD_NS: usize = 16;
pub(super) const SIGNAL_NS: usize = 17;
pub(super) const SOFT_NS: usize = 18;
pub(super) const SOFT_WAITS: usize = 19;
pub(super) const SOFT_SKIPPED: usize = 20;
pub(super) const HARD_NS: usize = 21;
pub(super) const HARD_WAITS: usize = 22;
pub(super) const BATCHES: usize = 23;
pub(super) const UPLOADED: usize = 24;
pub(super) const OWN_WAIT_NS: usize = 25;
/// waits for the queue's upload state (`title_textures::submit_on`), held by another thread
pub(super) const STATE_LOCK_NS: usize = 26;
/// upload buffers given back after a batch (`texture_upload::give_back`: a release of a buffer
/// can wait for the video memory manager)
pub(super) const GIVE_BACK_NS: usize = 27;
const FIELDS: usize = 28;

/// the same of the calls made on the side thread (`SideCall`)
static SUM: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];
static SIDE_SUM: [AtomicU64; FIELDS] = [const { AtomicU64::new(0) }; FIELDS];
/// the most bytes of upload buffers in flight on one queue seen after a batch (taken at each line)
static IN_FLIGHT_MOST: AtomicU64 = AtomicU64::new(0);
/// the device calls, CPU time and page faults of the submitting thread's calls (`device_calls`)
static DEVICE: super::device_calls::Totals = super::device_calls::Totals::new();

/// the side parts: [count, ns, sparse ns, page mappings ns, stream recheck ns, unmapped ns, new
/// textures ns, new textures, their bytes, ns waited for after the look]
const SP_N: usize = 0;
const SP_NS: usize = 1;
const SP_SPARSE: usize = 2;
const SP_VRAM: usize = 3;
const SP_STREAM: usize = 4;
const SP_UNMAPPED: usize = 5;
const SP_TEX: usize = 6;
const SP_TEXTURES: usize = 7;
const SP_BYTES: usize = 8;
const SP_WAIT: usize = 9;
const SP_FIELDS: usize = 10;
static SIDE: [AtomicU64; SP_FIELDS] = [const { AtomicU64::new(0) }; SP_FIELDS];

thread_local! {
    static LOCAL: [Cell<u64>; FIELDS] = const { [const { Cell::new(0) }; FIELDS] };
    /// a reclaim on this thread slept (`slept`)
    static SLEPT: Cell<bool> = const { Cell::new(false) };
    /// this thread runs a side part (`side_thread`)
    static ON_SIDE: Cell<bool> = const { Cell::new(false) };
}

/// `XCL_TEXTURE_SPLIT=0`: no lines (the counters are a few clock reads a batch either way).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TEXTURE_SPLIT").map_or(true, |v| v.trim() != "0");
        if on {
            crate::xlog_info!("texture upload split: a line every 2 s splits the submits' texture uploads and the looks' side parts by what they do, and a call of 250 ms or more gets a line of its own (XCL_TEXTURE_SPLIT=0: off)");
        }
        on
    })
}

/// `d` into this thread's `field`.
#[inline]
pub(super) fn add(field: usize, d: Duration) {
    count(field, d.as_nanos() as u64);
}

/// `n` into this thread's `field`.
#[inline]
pub(super) fn count(field: usize, n: u64) {
    LOCAL.with(|l| l[field].set(l[field].get().wrapping_add(n)));
}

/// The time since `t0` into this thread's `field`.
#[inline]
pub(super) fn since(field: usize, t0: Instant) {
    add(field, t0.elapsed());
}

/// A reclaim of upload buffers on this thread slept for the GPU (`take_slept` reads it).
pub(super) fn slept() {
    SLEPT.with(|s| s.set(true));
}

/// Whether a reclaim on this thread slept since the last call.
pub(super) fn take_slept() -> bool {
    SLEPT.with(|s| s.replace(false))
}

/// `bytes` of upload buffers are in flight on one queue after a batch.
pub(super) fn in_flight(bytes: u64) {
    IN_FLIGHT_MOST.fetch_max(bytes, Ordering::Relaxed);
}

/// This thread runs a side part while `f` runs (its uploads count as the side's).
pub(super) fn side_thread<R>(f: impl FnOnce() -> R) -> R {
    let was = ON_SIDE.with(|s| s.replace(true));
    let r = f();
    ON_SIDE.with(|s| s.set(was));
    r
}

fn snapshot() -> [u64; FIELDS] {
    LOCAL.with(|l| std::array::from_fn(|k| l[k].get()))
}

/// One call of the uploads, from its start: what it did on this thread goes into the totals when
/// it is dropped.
pub(super) struct Call {
    t0: Instant,
    before: [u64; FIELDS],
    /// what the thread spent in device calls, on the CPU and in page faults from here on
    probe: super::device_calls::Probe,
}

impl Call {
    pub(super) fn begin(selected: usize) -> Self {
        let before = snapshot();
        count(SELECTED, selected as u64);
        Call { t0: Instant::now(), before, probe: super::device_calls::Probe::now() }
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        add(TOTAL_NS, self.t0.elapsed());
        count(CALLS, 1);
        let now = snapshot();
        let d: [u64; FIELDS] = std::array::from_fn(|k| now[k].wrapping_sub(self.before[k]));
        let side = ON_SIDE.with(|s| s.get());
        let sum = if side { &SIDE_SUM } else { &SUM };
        for (k, v) in d.iter().enumerate() {
            if *v != 0 {
                sum[k].fetch_add(*v, Ordering::Relaxed);
            }
        }
        let spent = self.probe.since();
        if !side {
            DEVICE.add(&spent);
        }
        if d[TOTAL_NS] >= SLOW.as_nanos() as u64 && on() && once_a_second(&SLOW_CALL_AT) {
            crate::xlog_info!("texture upload split: one call took {} on the {} thread: {}; {}", ms(d[TOTAL_NS]), if side { "side" } else { "submitting" }, parts(&d), spent.text());
        }
    }
}

/// a call or side part this long gets a line of its own
const SLOW: Duration = Duration::from_millis(250);
static SLOW_CALL_AT: AtomicU64 = AtomicU64::new(0);
static SLOW_SIDE_AT: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

/// Whether a second went by since `at` was last taken (and takes it).
fn once_a_second(at: &AtomicU64) -> bool {
    let (now, last) = (now_ms(), at.load(Ordering::Relaxed));
    (last == 0 || now.saturating_sub(last) >= 1000) && at.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

fn ms(ns: u64) -> String {
    format!("{:.1} ms", ns as f64 / 1e6)
}

/// The parts of `x` (a call's, or the totals), named.
fn parts(x: &[u64; FIELDS]) -> String {
    let named = [COMPARE_NS, LEVEL_NS, LEVEL_PAGES_NS, MAPPINGS_NS, OWN_WAIT_NS, TAKE_NS, FILL_NS, RECORD_NS, SIGNAL_NS, SOFT_NS, HARD_NS, STATE_LOCK_NS, GIVE_BACK_NS].iter().map(|&k| x[k]).fold(0u64, u64::saturating_add);
    format!(
        "{} textures selected, {} uploaded in {} batches ({:.1} MB) = compare {} ({} textures, {} unchanged) + level checks {} ({} textures, {} on the workers) + level pages {} + tile mappings before copies {} + wait for XCL's own uploads {} + upload buffers {} ({} made, {:.1} MB) + fill {} ({:.1} MB) + record and execute {} + signal {} + waits for the GPU to give back upload buffers: soft {} ({} batches; {} more over the soft cap did not wait, XCL_UPLOAD_SOFT_WAIT) and hard {} ({} batches) + wait for the queue's upload state {} + upload buffers given back {} + rest {}",
        x[SELECTED],
        x[UPLOADED],
        x[BATCHES],
        x[FILL_BYTES] as f64 / 1048576.0,
        ms(x[COMPARE_NS]),
        x[COMPARED],
        x[UNCHANGED],
        ms(x[LEVEL_NS]),
        x[LEVELS],
        x[LEVELS_SHARED],
        ms(x[LEVEL_PAGES_NS]),
        ms(x[MAPPINGS_NS]),
        ms(x[OWN_WAIT_NS]),
        ms(x[TAKE_NS]),
        x[TAKE_MISSES],
        x[TAKE_NEW_BYTES] as f64 / 1048576.0,
        ms(x[FILL_NS]),
        x[FILL_BYTES] as f64 / 1048576.0,
        ms(x[RECORD_NS]),
        ms(x[SIGNAL_NS]),
        ms(x[SOFT_NS]),
        x[SOFT_WAITS],
        x[SOFT_SKIPPED],
        ms(x[HARD_NS]),
        x[HARD_WAITS],
        ms(x[STATE_LOCK_NS]),
        ms(x[GIVE_BACK_NS]),
        ms(x[TOTAL_NS].saturating_sub(named)),
    )
}

/// What a side part did, by step.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Side {
    pub sparse: Duration,
    pub vram: Duration,
    pub stream: Duration,
    pub unmapped: Duration,
    pub textures: Duration,
    pub new_textures: usize,
    pub bytes: u64,
}

/// A side part took `took` (`steps`), and the submit waited `waited` for it after its look.
pub(super) fn side(took: Duration, waited: Duration, steps: &Side) {
    let add = |k: usize, v: u64| {
        SIDE[k].fetch_add(v, Ordering::Relaxed);
    };
    add(SP_N, 1);
    add(SP_NS, took.as_nanos() as u64);
    add(SP_SPARSE, steps.sparse.as_nanos() as u64);
    add(SP_VRAM, steps.vram.as_nanos() as u64);
    add(SP_STREAM, steps.stream.as_nanos() as u64);
    add(SP_UNMAPPED, steps.unmapped.as_nanos() as u64);
    add(SP_TEX, steps.textures.as_nanos() as u64);
    add(SP_TEXTURES, steps.new_textures as u64);
    add(SP_BYTES, steps.bytes);
    add(SP_WAIT, waited.as_nanos() as u64);
    if took >= SLOW && on() && once_a_second(&SLOW_SIDE_AT) {
        let x = [1, took.as_nanos() as u64, steps.sparse.as_nanos() as u64, steps.vram.as_nanos() as u64, steps.stream.as_nanos() as u64, steps.unmapped.as_nanos() as u64, steps.textures.as_nanos() as u64, steps.new_textures as u64, steps.bytes, waited.as_nanos() as u64];
        crate::xlog_info!("texture upload split: one side part took {}: {}", ms(x[SP_NS]), side_parts(&x));
    }
}

fn side_parts(x: &[u64; SP_FIELDS]) -> String {
    let named = [SP_SPARSE, SP_VRAM, SP_STREAM, SP_UNMAPPED, SP_TEX].iter().map(|&k| x[k]).fold(0u64, u64::saturating_add);
    format!(
        "sparse windows' own update {} + page mappings {} + stream recheck {} + unmapped {} + new textures {} ({} textures, {:.1} MB) + rest {}; the submits waited {} for it after their looks",
        ms(x[SP_SPARSE]),
        ms(x[SP_VRAM]),
        ms(x[SP_STREAM]),
        ms(x[SP_UNMAPPED]),
        ms(x[SP_TEX]),
        x[SP_TEXTURES],
        x[SP_BYTES] as f64 / 1048576.0,
        ms(x[SP_NS].saturating_sub(named)),
        ms(x[SP_WAIT]),
    )
}

/// The line, when 2 s went by since the last and something was uploaded or a side part ran.
pub(super) fn line() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    if !on() {
        return;
    }
    let (now, last) = (now_ms(), LAST.load(Ordering::Relaxed));
    if last == 0 {
        let _ = LAST.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
        return;
    }
    if now.saturating_sub(last) < 2000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let main: [u64; FIELDS] = std::array::from_fn(|k| SUM[k].swap(0, Ordering::Relaxed));
    let side_calls: [u64; FIELDS] = std::array::from_fn(|k| SIDE_SUM[k].swap(0, Ordering::Relaxed));
    let sides: [u64; SP_FIELDS] = std::array::from_fn(|k| SIDE[k].swap(0, Ordering::Relaxed));
    let most = IN_FLIGHT_MOST.swap(0, Ordering::Relaxed);
    if main[CALLS] == 0 && side_calls[CALLS] == 0 && sides[SP_N] == 0 {
        return;
    }
    let device = DEVICE.take();
    crate::xlog_info!(
        "texture upload split ({:.1} s): on the submitting thread {} in {} calls: {} ({}); in the side parts {} in {} calls: {}; most upload buffers in flight on a queue {} MB; {} side parts took {}: {}",
        now.saturating_sub(last) as f64 / 1e3,
        ms(main[TOTAL_NS]),
        main[CALLS],
        parts(&main),
        device.text(),
        ms(side_calls[TOTAL_NS]),
        side_calls[CALLS],
        parts(&side_calls),
        most >> 20,
        sides[SP_N],
        ms(sides[SP_NS]),
        side_parts(&sides),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call's parts are its own thread's, from its start to its end, and the rest is what they
    /// do not hold.
    #[test]
    fn a_call_counts_its_own_threads_parts() {
        count(FILL_BYTES, 5);
        let before = snapshot();
        {
            let _c = Call::begin(3);
            add(FILL_NS, Duration::from_millis(2));
            count(UPLOADED, 2);
        }
        let after = snapshot();
        assert_eq!(after[SELECTED] - before[SELECTED], 3);
        assert_eq!(after[UPLOADED] - before[UPLOADED], 2);
        assert_eq!(after[CALLS] - before[CALLS], 1);
        assert_eq!(after[FILL_NS] - before[FILL_NS], 2_000_000);
        let x: [u64; FIELDS] = std::array::from_fn(|k| if k == TOTAL_NS { 10_000_000 } else if k == FILL_NS { 4_000_000 } else { 0 });
        assert!(parts(&x).ends_with("+ rest 6.0 ms"), "{}", parts(&x));
    }

    #[test]
    fn side_parts_name_the_rest() {
        let x = [1, 10_000_000, 1_000_000, 2_000_000, 0, 0, 3_000_000, 4, 1 << 20, 500_000];
        let s = side_parts(&x);
        assert!(s.contains("new textures 3.0 ms (4 textures, 1.0 MB) + rest 4.0 ms"), "{s}");
        assert!(s.ends_with("waited 0.5 ms for it after their looks"), "{s}");
    }
}

//! Stage 0 of an asynchronous submit refresh (L4), `XCL_ASYNC_REFRESH=count`: counters only, no
//! behaviour change. Whether a refresh moved off the title's submit could save its ~25 ms depends
//! on what the submits carry and on how soon the title waits for them, so this counts, every
//! 10 s: the title submits (ExecuteCommandLists) with no sparse or texture effects (the ones such a
//! refresh could leave running), each reason a submit is not one of them, the page mappings and
//! Signals between submits, parked sparse tiles flushed by the refreshes, shared-view epoch
//! checks that found the heap still in use, and the time from a submit to the title's first CPU
//! wait (`SetEventOnCompletion`) on a fence signalled after it on the same queue. Off (any other
//! value, or unset): every hook is one load of a `OnceLock`.
//!
//! Lock order: `TRACK` is a leaf. It is taken inside a queue's lease (title Signals) and in the
//! fence hooks, nothing else is taken or called while it is held, and the line is logged after it
//! is released.

use std::cell::Cell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Why a submit is not one a refresh could leave running (the first four: any effect published
/// after the submit that the next refresh would depend on) or would still wait (the rest).
pub(super) const SPARSE_WRITES: u16 = 1 << 0;
pub(super) const SPARSE_IMM: u16 = 1 << 1;
pub(super) const TEXTURE_WRITES: u16 = 1 << 2;
pub(super) const TEXTURE_TRANSITIONS: u16 = 1 << 3;
pub(super) const CPU_WRITES: u16 = 1 << 4;
pub(super) const WRITE64_SIGNALS: u16 = 1 << 5;
pub(super) const HAS_WAITS: u16 = 1 << 6;
pub(super) const CPU_WAITS: u16 = 1 << 7;
pub(super) const RESUBMITS: u16 = 1 << 8;
const REASONS: usize = 9;
const REASON_NAMES: [&str; REASONS] =
    ["sparse_writes", "sparse_imm", "texture_writes", "texture_transitions", "cpu_writes", "write64_signals", "has_waits", "CPU waits", "resubmits"];
/// the reasons that make a submit ineligible for the first asynchronous form (L4 v1)
const NOT_ELIGIBLE: u16 = SPARSE_WRITES | SPARSE_IMM | TEXTURE_WRITES | TEXTURE_TRANSITIONS;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Count,
    /// a value naming a form that is not built
    NotBuilt,
}

fn parse(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        None | Some("") | Some("0") => Mode::Off,
        Some(v) if v.eq_ignore_ascii_case("count") => Mode::Count,
        Some(_) => Mode::NotBuilt,
    }
}

/// `XCL_ASYNC_REFRESH=count`
pub(super) fn counting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("XCL_ASYNC_REFRESH").ok();
        match parse(v.as_deref()) {
            Mode::Off => false,
            Mode::Count => {
                crate::xlog_info!("D3D12.X: XCL_ASYNC_REFRESH=count: what an asynchronous submit refresh could take off the submit is counted every 10 s (no behaviour change)");
                true
            }
            Mode::NotBuilt => {
                crate::xlog_warn!("D3D12.X: XCL_ASYNC_REFRESH={}: only `count` is built; off", v.unwrap_or_default());
                false
            }
        }
    })
}

// counters of the current window
const SUBMITS: usize = 0;
const ELIGIBLE: usize = 1;
const CLEAN: usize = 2;
const REASON0: usize = 3;
const PAGE_MAPPINGS: usize = REASON0 + REASONS;
const PAGE_MAPPING_GAPS: usize = PAGE_MAPPINGS + 1;
const SIGNALS: usize = PAGE_MAPPINGS + 2;
const SIGNAL_GAPS: usize = PAGE_MAPPINGS + 3;
const REFRESHES: usize = PAGE_MAPPINGS + 4;
const PARKED_FLUSHES: usize = PAGE_MAPPINGS + 5;
const PARKED_TILES: usize = PAGE_MAPPINGS + 6;
const EPOCH_CHECKS: usize = PAGE_MAPPINGS + 7;
const EPOCH_SKIPS: usize = PAGE_MAPPINGS + 8;
const N: usize = PAGE_MAPPINGS + 9;

struct Counts {
    n: [AtomicU64; N],
    /// page mappings and Signals since the last submit
    page_mappings_since: AtomicU64,
    signals_since: AtomicU64,
}

impl Counts {
    const fn new() -> Self {
        Self { n: [const { AtomicU64::new(0) }; N], page_mappings_since: AtomicU64::new(0), signals_since: AtomicU64::new(0) }
    }

    fn add(&self, k: usize, v: u64) {
        self.n[k].fetch_add(v, Ordering::Relaxed);
    }

    fn submit(&self, reasons: u16) {
        self.add(SUBMITS, 1);
        if reasons & NOT_ELIGIBLE == 0 {
            self.add(ELIGIBLE, 1);
        }
        if reasons == 0 {
            self.add(CLEAN, 1);
        }
        for i in (0..REASONS).filter(|i| reasons & (1 << i) != 0) {
            self.add(REASON0 + i, 1);
        }
        if self.page_mappings_since.swap(0, Ordering::Relaxed) > 0 {
            self.add(PAGE_MAPPING_GAPS, 1);
        }
        if self.signals_since.swap(0, Ordering::Relaxed) > 0 {
            self.add(SIGNAL_GAPS, 1);
        }
    }

    fn page_mapping(&self) {
        self.add(PAGE_MAPPINGS, 1);
        self.page_mappings_since.fetch_add(1, Ordering::Relaxed);
    }

    fn signal(&self) {
        self.add(SIGNALS, 1);
        self.signals_since.fetch_add(1, Ordering::Relaxed);
    }

    fn take(&self) -> [u64; N] {
        std::array::from_fn(|k| self.n[k].swap(0, Ordering::Relaxed))
    }
}

/// the title's submits no CPU wait has measured yet, kept per queue
const QUEUE_KEPT: usize = 256;
/// the Signals after a submit, kept per fence
const FENCE_KEPT: usize = 16;
const SAMPLES_KEPT: usize = 1 << 16;

/// Time from a title submit to the title's first CPU wait on a fence the same queue signals after
/// it (one sample per submit).
#[derive(Default)]
struct EclWaits {
    seq: u64,
    /// per queue: (sequence, when submitted)
    queues: HashMap<usize, VecDeque<(u64, Instant)>>,
    fences: HashMap<usize, FenceSignals>,
    /// microseconds
    samples: Vec<u32>,
    waits: u64,
    matched: u64,
    reached: u64,
    /// submits dropped unmeasured (more than `QUEUE_KEPT` on a queue)
    dropped: u64,
}

#[derive(Default)]
struct FenceSignals {
    /// the highest value a wait (or the cap) already took out: a wait at or below it was
    /// satisfied by a Signal already taken, not by a later one, so it measures nothing
    settled: u64,
    /// (value, queue, sequence of that queue's last submit then)
    kept: VecDeque<(u64, usize, u64)>,
}

#[derive(Debug, Default, PartialEq)]
struct WaitSummary {
    samples: usize,
    median_us: u32,
    p90_us: u32,
    /// waits seen, those on a fence signalled after a submit, those already reached; submits dropped
    waits: u64,
    matched: u64,
    reached: u64,
    dropped: u64,
}

impl EclWaits {
    fn submitted(&mut self, queue: usize, at: Instant) {
        self.seq += 1;
        let kept = self.queues.entry(queue).or_default();
        if kept.len() == QUEUE_KEPT {
            kept.pop_front();
            self.dropped += 1;
        }
        kept.push_back((self.seq, at));
    }

    fn signalled(&mut self, queue: usize, fence: usize, value: u64) {
        let Some(&(upto, _)) = self.queues.get(&queue).and_then(|k| k.back()) else { return };
        if self.fences.len() >= 4096 && !self.fences.contains_key(&fence) {
            self.fences.clear();
        }
        let f = self.fences.entry(fence).or_default();
        if value <= f.settled {
            // the fence went back or repeats a value (or another one has its address)
            *f = FenceSignals::default();
        }
        if f.kept.len() == FENCE_KEPT {
            if let Some((v, _, _)) = f.kept.pop_front() {
                f.settled = f.settled.max(v);
            }
        }
        f.kept.push_back((value, queue, upto));
    }

    /// A title CPU wait for `fence` to reach `value` (`reached`: it already had).
    fn waited(&mut self, fence: usize, value: u64, reached: bool, at: Instant) {
        self.waits += 1;
        let Some(f) = self.fences.get_mut(&fence) else { return };
        if value <= f.settled {
            return;
        }
        let Some(i) = f.kept.iter().position(|&(v, _, _)| v >= value) else { return };
        let (v, queue, upto) = f.kept[i];
        f.kept.drain(..=i);
        f.settled = f.settled.max(v);
        let Some(submits) = self.queues.get_mut(&queue) else { return };
        let mut any = false;
        while let Some(&(seq, t)) = submits.front() {
            if seq > upto {
                break;
            }
            submits.pop_front();
            if self.samples.len() < SAMPLES_KEPT {
                self.samples.push(at.saturating_duration_since(t).as_micros().min(u32::MAX as u128) as u32);
            }
            any = true;
        }
        if any {
            self.matched += 1;
            self.reached += reached as u64;
        }
    }

    /// The window's summary; its samples and counts start again.
    fn take(&mut self) -> WaitSummary {
        let mut samples = std::mem::take(&mut self.samples);
        let (median_us, p90_us) = (percentile(&mut samples, 50), percentile(&mut samples, 90));
        let s = WaitSummary { samples: samples.len(), median_us, p90_us, waits: self.waits, matched: self.matched, reached: self.reached, dropped: self.dropped };
        (self.waits, self.matched, self.reached, self.dropped) = (0, 0, 0, 0);
        s
    }
}

fn percentile(samples: &mut [u32], p: usize) -> u32 {
    if samples.is_empty() {
        return 0;
    }
    samples.sort_unstable();
    samples[(samples.len() - 1) * p / 100]
}

struct Track {
    waits: EclWaits,
    window: Option<Instant>,
}

static COUNTS: Counts = Counts::new();
static TRACK: Mutex<Option<Track>> = Mutex::new(None);
const WINDOW: Duration = Duration::from_secs(10);

thread_local! {
    /// the reasons found so far in this thread's submit
    static MARKS: Cell<u16> = const { Cell::new(0) };
}

/// A title submit starts on this thread.
pub(super) fn begin_submit() {
    if counting() {
        MARKS.with(|m| m.set(0));
    }
}

/// `reasons` hold for this thread's submit.
pub(super) fn mark(reasons: u16) {
    if counting() && reasons != 0 {
        MARKS.with(|m| m.set(m.get() | reasons));
    }
}

/// This thread's submit on `queue` went to the driver.
pub(super) fn submitted(queue: usize) {
    if !counting() {
        return;
    }
    COUNTS.submit(MARKS.with(|m| m.replace(0)));
    let now = Instant::now();
    let due = {
        let mut g = TRACK.lock().unwrap_or_else(|e| e.into_inner());
        let t = g.get_or_insert_with(|| Track { waits: EclWaits::default(), window: None });
        t.waits.submitted(queue, now);
        let start = *t.window.get_or_insert(now);
        if now.duration_since(start) < WINDOW {
            None
        } else {
            t.window = Some(now);
            Some((now.duration_since(start), t.waits.take()))
        }
    };
    if let Some((took, waits)) = due {
        crate::xlog_info!("{}", line(&COUNTS.take(), &waits, took));
    }
}

/// The title's `CopyPageMappingsBatchX`.
pub(super) fn page_mappings() {
    if counting() {
        COUNTS.page_mapping();
    }
}

/// The title's queue Signal (or SignalX) of `fence` with `value` on `queue`.
pub(super) fn title_signal(queue: usize, fence: usize, value: u64) {
    if !counting() {
        return;
    }
    COUNTS.signal();
    if let Some(t) = TRACK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        t.waits.signalled(queue, fence, value);
    }
}

/// A title thread waits on the CPU for `fence` to reach `value` (`completed`: the value the fence
/// has now; only asked for while counting).
pub(super) fn title_fence_wait(fence: usize, value: u64, completed: impl FnOnce() -> u64) {
    if !counting() {
        return;
    }
    let reached = completed() >= value;
    let now = Instant::now();
    if let Some(t) = TRACK.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        t.waits.waited(fence, value, reached, now);
    }
}

/// A sparse refresh reached its flush of parked tiles with `parked` of them.
pub(super) fn sparse_refresh(parked: usize) {
    if counting() {
        COUNTS.add(REFRESHES, 1);
        if parked > 0 {
            COUNTS.add(PARKED_FLUSHES, 1);
            COUNTS.add(PARKED_TILES, parked as u64);
        }
    }
}

/// A shared-view epoch check (`skipped`: the heap was still in use, the mutation did not run).
pub(super) fn epoch_check(skipped: bool) {
    if counting() {
        COUNTS.add(EPOCH_CHECKS, 1);
        COUNTS.add(EPOCH_SKIPS, skipped as u64);
    }
}

fn line(c: &[u64; N], w: &WaitSummary, took: Duration) -> String {
    let pct = |n: u64| if c[SUBMITS] == 0 { 0.0 } else { n as f64 * 100.0 / c[SUBMITS] as f64 };
    let reasons: Vec<String> = (0..REASONS).map(|i| format!("{} {}", REASON_NAMES[i], c[REASON0 + i])).collect();
    let ms = |us: u32| us as f64 / 1000.0;
    format!(
        "D3D12.X: async refresh (count), last {:.1} s: {} submits, {} eligible ({:.1}%: no sparse or texture effects), {} with no reason at all ({:.1}%); submits with: {}; between submits: CopyPageMappingsBatchX {} calls (in {} gaps), title Signals {} (in {} gaps); parked flushes {} of {} sparse refreshes ({} tiles); shared-view epoch skips {} of {} checks; submit to the title's next CPU wait on a fence signalled after it: median {:.2} ms, p90 {:.2} ms ({} submits; {} waits, {} on such a fence, {} of them already reached; {} submits dropped unmeasured)",
        took.as_secs_f64(), c[SUBMITS], c[ELIGIBLE], pct(c[ELIGIBLE]), c[CLEAN], pct(c[CLEAN]), reasons.join(", "),
        c[PAGE_MAPPINGS], c[PAGE_MAPPING_GAPS], c[SIGNALS], c[SIGNAL_GAPS], c[PARKED_FLUSHES], c[REFRESHES], c[PARKED_TILES],
        c[EPOCH_SKIPS], c[EPOCH_CHECKS], ms(w.median_us), ms(w.p90_us), w.samples, w.waits, w.matched, w.reached, w.dropped,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_count_turns_counting_on() {
        for (v, mode) in [(None, Mode::Off), (Some(""), Mode::Off), (Some("0"), Mode::Off), (Some(" Count "), Mode::Count), (Some("1"), Mode::NotBuilt), (Some("join"), Mode::NotBuilt)] {
            assert_eq!(parse(v), mode, "{v:?}");
        }
    }

    #[test]
    fn each_reason_is_counted_separately() {
        let c = Counts::new();
        c.submit(0);
        c.submit(CPU_WRITES | HAS_WAITS);
        c.submit(SPARSE_IMM | TEXTURE_WRITES | RESUBMITS);
        c.submit(TEXTURE_TRANSITIONS);
        let n = c.take();
        assert_eq!(n[SUBMITS], 4);
        // the first two: no sparse or texture effects
        assert_eq!(n[ELIGIBLE], 2);
        assert_eq!(n[CLEAN], 1);
        // sparse_writes, sparse_imm, texture_writes, texture_transitions, cpu_writes, write64_signals,
        // has_waits, CPU waits, resubmits
        assert_eq!(n[REASON0..REASON0 + REASONS], [0, 1, 1, 1, 1, 0, 1, 0, 1]);
        assert_eq!(1 << (REASONS - 1), RESUBMITS);
        // the window starts again
        assert!(c.take().iter().all(|&v| v == 0));
    }

    #[test]
    fn page_mappings_and_signals_count_the_gaps_they_fall_in() {
        let c = Counts::new();
        c.page_mapping();
        c.page_mapping();
        c.signal();
        c.submit(0);
        c.submit(0);
        c.signal();
        c.submit(0);
        let n = c.take();
        assert_eq!((n[PAGE_MAPPINGS], n[PAGE_MAPPING_GAPS]), (2, 1));
        assert_eq!((n[SIGNALS], n[SIGNAL_GAPS]), (2, 2));
    }

    #[test]
    fn a_wait_measures_the_submits_before_the_signal_it_waits_for() {
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let mut w = EclWaits::default();
        w.submitted(1, t0);
        w.submitted(1, ms(2));
        w.signalled(1, 0xf, 5);
        // after the Signal: not measured by a wait for 5
        w.submitted(1, ms(4));
        w.waited(0xf, 5, false, ms(7));
        // a second wait for the same value measures nothing again, nor does one for a lower value
        // once a later Signal is kept
        w.waited(0xf, 5, true, ms(8));
        w.signalled(1, 0xf, 6);
        w.waited(0xf, 5, true, ms(8));
        w.waited(0xf, 4, true, ms(8));
        // a fence never signalled after a submit
        w.waited(0xe, 1, false, ms(9));
        let s = w.take();
        assert_eq!(s.samples, 2);
        assert_eq!((s.median_us, s.p90_us), (5000, 5000));
        assert_eq!((s.waits, s.matched, s.reached, s.dropped), (5, 1, 0, 0));
        // the third submit is measured by the later Signal's wait
        w.waited(0xf, 6, true, ms(10));
        let s = w.take();
        assert_eq!((s.samples, s.median_us, s.matched, s.reached), (1, 6000, 1, 1));
    }

    #[test]
    fn a_signal_on_another_queue_does_not_measure_a_submit() {
        let t0 = Instant::now();
        let mut w = EclWaits::default();
        w.submitted(1, t0);
        // queue 2 submitted nothing: its Signal is not kept
        w.signalled(2, 0xf, 1);
        w.waited(0xf, 1, false, t0 + Duration::from_millis(1));
        assert_eq!(w.take().samples, 0);
        w.submitted(2, t0);
        w.signalled(2, 0xf, 2);
        // a wait for a lower value is satisfied by the first Signal at or above it
        w.waited(0xf, 1, false, t0 + Duration::from_millis(3));
        let s = w.take();
        assert_eq!((s.samples, s.median_us), (1, 3000));
        // queue 1's submit is still unmeasured
        assert_eq!(w.queues[&1].len(), 1);
    }

    #[test]
    fn unmeasured_submits_are_bounded() {
        let t0 = Instant::now();
        let mut w = EclWaits::default();
        for _ in 0..QUEUE_KEPT + 3 {
            w.submitted(1, t0);
        }
        assert_eq!(w.queues[&1].len(), QUEUE_KEPT);
        for v in 0..FENCE_KEPT as u64 + 2 {
            w.signalled(1, 0xf, v);
        }
        assert_eq!(w.fences[&0xf].kept.len(), FENCE_KEPT);
        // a wait for a Signal the cap dropped measures nothing
        w.waited(0xf, 1, false, t0);
        assert_eq!(w.queues[&1].len(), QUEUE_KEPT);
        // a fence that went back starts again
        w.signalled(1, 0xf, 0);
        assert_eq!(w.fences[&0xf].kept.len(), 1);
        assert_eq!(w.take().dropped, 3);
    }

    #[test]
    fn percentiles_of_the_samples() {
        let mut s = [9, 1, 5, 3, 7, 2, 8, 4, 6, 10];
        assert_eq!((percentile(&mut [], 50), percentile(&mut s, 50), percentile(&mut s, 90)), (0, 5, 9));
    }

    #[test]
    fn the_line_names_every_counter() {
        let c = Counts::new();
        c.submit(SPARSE_WRITES);
        c.submit(0);
        let mut n = c.take();
        n[PARKED_FLUSHES] = 3;
        n[REFRESHES] = 7;
        n[EPOCH_SKIPS] = 1;
        n[EPOCH_CHECKS] = 2;
        let w = WaitSummary { samples: 4, median_us: 1500, p90_us: 9000, waits: 5, matched: 2, reached: 1, dropped: 0 };
        let l = line(&n, &w, Duration::from_secs(10));
        assert!(l.contains("2 submits, 1 eligible (50.0%"), "{l}");
        assert!(l.contains("sparse_writes 1, sparse_imm 0"), "{l}");
        assert!(l.contains("parked flushes 3 of 7 sparse refreshes"), "{l}");
        assert!(l.contains("shared-view epoch skips 1 of 2 checks"), "{l}");
        assert!(l.contains("median 1.50 ms, p90 9.00 ms (4 submits"), "{l}");
    }
}

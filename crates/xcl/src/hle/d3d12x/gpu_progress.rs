//! `XCL_HANG_SUBMITS`: how far the GPU got through each queue's submits, read from the progress
//! fence `list_x::note_submitted` already signals after every chunk of the title's work (no fence
//! and no Signal of its own).
//!
//! The watch thread (`watch::start`) polls it ten times a second: a submit the fence has passed
//! is done, and its service time – from when it was sent or the one before it was seen done,
//! whichever is later, to when it was seen done – says how long the GPU was on it, without the
//! time it queued behind earlier work (which grows whenever the CPU runs ahead). Once a minute a
//! line per queue gives the minute's service times beside the video memory in use. At a removal
//! (`at_removal`, from the last values polled: a removed device's fence reads u64::MAX) a line
//! per queue names the oldest unfinished submit – the one the GPU was on – and the frame it was
//! sent in, which `watch::remember_hang` takes the hang's shaders from.
//!
//! `XCL_HANG_SUBMITS=0`: nothing is polled, kept or logged.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether the submits are followed (`XCL_HANG_SUBMITS=0`: no). Read once.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HANG_SUBMITS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12: XCL_HANG_SUBMITS {}: {}",
            if on { "on" } else { "off" },
            if on { "the GPU's progress through each queue's submits is followed, for the service times and what it was on at a hang" } else { "the GPU's progress is not followed" }
        );
        on
    })
}

/// unfinished submits kept per queue (as `list_x::Progress`)
const MAX_RECORDS: usize = 4096;
/// service times shown at a removal
const LAST: usize = 16;

/// A submit signalled on a queue's progress fence: its value, when it was sent (ms, `ms_of`) and
/// the frame (`present::activity`) it was sent in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Rec {
    pub seq: u64,
    pub at: u64,
    pub frame: u64,
}

#[derive(Default)]
struct Queue {
    /// its id in the log (`q<id>`)
    id: usize,
    /// the submits not seen done yet, oldest first
    records: VecDeque<Rec>,
    /// the last submit copied from `list_x`
    copied: u64,
    /// the fence's value at the last poll that read it, and whether one did
    done: u64,
    polled: bool,
    /// when the last submit was seen done (ms)
    done_at: u64,
    /// when the fence was last read (ms)
    read_at: u64,
    /// this minute's service times (ms, frame)
    minute: Vec<(u64, u64)>,
    /// the last `LAST` service times (ms)
    last: VecDeque<u64>,
    /// the submit a long-unfinished line was logged for, and the step of `LONG_MS` it reached
    long: (u64, usize),
}

/// A submit still unfinished this long (ms) after the one before it was done gets a line at each
/// step (Windows removes the device when GPU work cannot be preempted for 2 s; a wait for another
/// queue's work counts here too, and does not remove the device).
const LONG_MS: [u64; 5] = [2_000, 5_000, 10_000, 20_000, 40_000];

/// The step of `LONG_MS` that `ms` reached past `logged` (the steps logged already), if any.
fn long_step(ms: u64, logged: usize) -> Option<usize> {
    let step = LONG_MS.iter().rposition(|&t| ms >= t)?;
    (step + 1 > logged).then_some(step + 1)
}

static QUEUES: Mutex<Option<HashMap<usize, Queue>>> = Mutex::new(None);

/// the video memory at the last minute's line: local, non-local in use and the local budget (MB)
static VIDEO: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// milliseconds since the first use
fn ms_of(at: Instant) -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    at.saturating_duration_since(*T0.get_or_init(Instant::now)).as_millis() as u64
}

/// `rec` after the records, at most `MAX_RECORDS` (the oldest go).
fn push_bounded(records: &mut VecDeque<Rec>, rec: Rec) {
    records.push_back(rec);
    while records.len() > MAX_RECORDS {
        records.pop_front();
    }
}

/// The fence read `done` at `now`: the records it passed go, each with its service time (from
/// when it was sent or the one before it was seen done, the later, to `now`) and frame. A removed
/// device's u64::MAX changes nothing.
fn finish(records: &mut VecDeque<Rec>, done_at: &mut u64, done: u64, now: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if done == u64::MAX {
        return out;
    }
    while let Some(r) = records.front().copied().filter(|r| r.seq <= done) {
        records.pop_front();
        out.push((now.saturating_sub(r.at.max(*done_at)), r.frame));
        *done_at = now;
    }
    out
}

/// The first record the fence value `done` has not passed: the submit the GPU was on (none for
/// a removed device's u64::MAX).
fn oldest_unfinished(records: &VecDeque<Rec>, done: u64) -> Option<Rec> {
    (done != u64::MAX).then(|| records.iter().find(|r| r.seq > done).copied()).flatten()
}

/// The submits sent since the last copy into `QUEUES` (tried for up to `patience`), with the
/// fences to read.
fn copy_new(patience: Duration) -> Vec<(usize, windows::Win32::Graphics::Direct3D12::ID3D12Fence)> {
    let copied: HashMap<usize, u64> = QUEUES.lock().unwrap_or_else(|e| e.into_inner()).iter().flat_map(|m| m.iter()).map(|(&q, s)| (q, s.copied)).collect();
    let Some(rows) = super::list_x::progress_since(|q| copied.get(&q).copied().unwrap_or(0), patience) else { return Vec::new() };
    let mut g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    let m = g.get_or_insert_with(HashMap::new);
    let mut fences = Vec::with_capacity(rows.len());
    let mut new_queues = Vec::new();
    for (id, q, fence, recs) in rows {
        if !m.contains_key(&q) {
            new_queues.push((id, q));
        }
        let s = m.entry(q).or_default();
        s.id = id;
        for (seq, at, frame) in recs {
            if seq > s.copied {
                push_bounded(&mut s.records, Rec { seq, at: ms_of(at), frame });
                s.copied = seq;
            }
        }
        fences.push((q, fence));
    }
    drop(g);
    // (which of the title's queues each `q<id>` is: its type, priority and GPU timeout)
    for (id, q) in new_queues {
        let what = super::device_x::title_queue_text(q).unwrap_or_else(|| "not made through the console's CreateCommandQueue".into());
        crate::xlog_info!("D3D12: GPU progress: q{id} is queue {q:#x}: {what}");
    }
    fences
}

/// One poll (the watch thread, ten times a second): the new submits, the fences (read with no
/// lock held), and once a minute a line per queue.
pub(super) fn poll() {
    if !enabled() {
        return;
    }
    let fences = copy_new(Duration::ZERO);
    let read: Vec<(usize, u64)> = fences.iter().map(|(q, f)| (*q, unsafe { super::real::fence_completed(f) })).collect();
    let now = ms_of(Instant::now());
    let mut long_lines = Vec::new();
    {
        let mut g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(HashMap::new);
        for (q, done) in read {
            let Some(s) = m.get_mut(&q) else { continue };
            if done == u64::MAX {
                continue;
            }
            if let Some(r) = oldest_unfinished(&s.records, done) {
                let on = now.saturating_sub(r.at.max(s.done_at));
                super::gpu_times::note_unfinished(on);
                let logged = if s.long.0 == r.seq { s.long.1 } else { 0 };
                if let Some(step) = long_step(on, logged) {
                    s.long = (r.seq, step);
                    let queued = s.records.iter().filter(|x| x.seq > done).count();
                    long_lines.push((q, s.id, r, on, queued));
                }
            }
            let finished = finish(&mut s.records, &mut s.done_at, done, now);
            for &(ms, frame) in &finished {
                s.minute.push((ms, frame));
                s.last.push_back(ms);
                while s.last.len() > LAST {
                    s.last.pop_front();
                }
            }
            s.done = done;
            s.polled = true;
            s.read_at = now;
        }
    }
    // (at most 256 such lines in a run)
    static LONG_LINES: AtomicU64 = AtomicU64::new(0);
    for (q, id, r, on, queued) in long_lines {
        if LONG_LINES.fetch_add(1, Ordering::Relaxed) >= 256 {
            break;
        }
        let what = super::device_x::title_queue_text(q).unwrap_or_else(|| "a queue not made through the console's CreateCommandQueue".into());
        crate::xlog_warn!(
            "D3D12: GPU progress: q{id} submit #{} (frame {}) unfinished for {on} ms since the one before was done, past the 2 s GPU timeout (a wait for another queue counts too); {queued} unfinished on the queue; {what}; local video memory {} MB over the governor's line",
            r.seq,
            r.frame,
            super::vram_budget::over_budget() >> 20
        );
    }
    static NEXT_LINE: AtomicU64 = AtomicU64::new(60_000);
    if now >= NEXT_LINE.load(Ordering::Relaxed) {
        NEXT_LINE.store(now + 60_000, Ordering::Relaxed);
        minute_lines();
    }
}

/// (count, median, p99, slowest, the slowest's frame) of service times
fn stats(times: &[(u64, u64)]) -> Option<(usize, u64, u64, u64, u64)> {
    if times.is_empty() {
        return None;
    }
    let mut ms: Vec<u64> = times.iter().map(|t| t.0).collect();
    ms.sort_unstable();
    let slowest = times.iter().max_by_key(|t| t.0).copied().unwrap_or_default();
    Some((ms.len(), ms[ms.len() / 2], ms[(ms.len() * 99 / 100).min(ms.len() - 1)], slowest.0, slowest.1))
}

fn video_text() -> String {
    let [local, non_local, budget] = [0, 1, 2].map(|k| VIDEO[k].load(Ordering::Relaxed));
    if budget == 0 {
        return "video not known".into();
    }
    format!("video {local}/{budget} MB local, {non_local} MB non-local")
}

fn minute_lines() {
    // (a DXGI factory per call: once a minute, on the watch thread)
    if let Some((local, non_local, budget)) = super::real::video_memory() {
        for (k, v) in [local, non_local, budget].into_iter().enumerate() {
            VIDEO[k].store(v >> 20, Ordering::Relaxed);
        }
    }
    let rows: Vec<(usize, Option<(usize, u64, u64, u64, u64)>)> = {
        let mut g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        g.iter_mut().flat_map(|m| m.values_mut()).map(|s| (s.id, stats(&std::mem::take(&mut s.minute)))).collect()
    };
    let video = video_text();
    let mut rows: Vec<String> = rows
        .into_iter()
        .filter_map(|(id, st)| st.map(|(n, med, p99, max, frame)| format!("q{id} {n} submits in 60 s, service median {med} ms, p99 {p99} ms, slowest {max} ms (frame {frame})")))
        .collect();
    rows.sort();
    for row in rows {
        crate::xlog_info!("D3D12: GPU progress: {row}; {video}");
    }
}

/// What the GPU was on at a removal, by queue: (queue id, the oldest unfinished submit). One
/// line per queue into the log. Made from the last fence values polled (no driver call), with
/// the submits sent since copied first; nothing when the submits were not followed.
pub(super) fn at_removal() -> Vec<(usize, Rec)> {
    static DONE: AtomicBool = AtomicBool::new(false);
    if !enabled() {
        return Vec::new();
    }
    let _ = copy_new(Duration::from_millis(100));
    let now = ms_of(Instant::now());
    let mut out = Vec::new();
    let mut lines = Vec::new();
    {
        let g = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let mut queues: Vec<&Queue> = g.iter().flat_map(|m| m.values()).collect();
        queues.sort_by_key(|s| s.id);
        for s in queues {
            if !s.polled {
                lines.push(format!("q{} its progress was never read (no poll of the watch thread)", s.id));
                continue;
            }
            match oldest_unfinished(&s.records, s.done) {
                Some(r) => {
                    let last: Vec<String> = s.last.iter().map(|ms| ms.to_string()).collect();
                    // (what was queued behind it: how far ahead of the GPU the title was)
                    let behind: Vec<&Rec> = s.records.iter().filter(|x| x.seq > s.done).collect();
                    let newest = behind.last().map_or(String::new(), |n| format!(", newest #{} (frame {})", n.seq, n.frame));
                    lines.push(format!(
                        "q{} oldest unfinished submit #{} (frame {}) sent {} ms ago, GPU on it for {} ms (fence read {} ms ago); {} unfinished on the queue{newest}; last {} service times {} ms",
                        s.id,
                        r.seq,
                        r.frame,
                        now.saturating_sub(r.at),
                        now.saturating_sub(r.at.max(s.done_at)),
                        now.saturating_sub(s.read_at),
                        behind.len(),
                        last.len(),
                        if last.is_empty() { "none".into() } else { last.join(" ") }
                    ));
                    out.push((s.id, r));
                }
                None => lines.push(format!("q{} had finished every submit at the last poll ({} ms ago)", s.id, now.saturating_sub(s.read_at))),
            }
        }
    }
    if !DONE.swap(true, Ordering::AcqRel) {
        let video = video_text();
        if lines.is_empty() {
            crate::xlog_error!("D3D12: at the removal: no queue's progress known; {video}");
        }
        for line in lines {
            crate::xlog_error!("D3D12: at the removal: {line}; {video}");
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(seq: u64, at: u64, frame: u64) -> Rec {
        Rec { seq, at, frame }
    }

    #[test]
    fn the_oldest_unfinished_submit_is_the_first_the_fence_has_not_passed() {
        let records: VecDeque<Rec> = [rec(3, 10, 1), rec(4, 20, 1), rec(5, 30, 2)].into_iter().collect();
        assert_eq!(oldest_unfinished(&records, 3), Some(rec(4, 20, 1)));
        assert_eq!(oldest_unfinished(&records, 0), Some(rec(3, 10, 1)));
        assert_eq!(oldest_unfinished(&records, 5), None, "all done");
        assert_eq!(oldest_unfinished(&records, u64::MAX), None, "a removed device's fence says nothing");
    }

    #[test]
    fn service_time_leaves_the_queueing_out() {
        // three submits sent at 0, 10 and 20 ms; the GPU finishes the first at 100, the next two
        // by 700: the first was 100 ms on the GPU, the second from 100 (when the first was seen
        // done) to 700, the third (seen done in the same poll) 0
        let mut records: VecDeque<Rec> = [rec(1, 0, 7), rec(2, 10, 7), rec(3, 20, 8)].into_iter().collect();
        let mut done_at = 0;
        assert_eq!(finish(&mut records, &mut done_at, 1, 100), vec![(100, 7)]);
        assert_eq!(finish(&mut records, &mut done_at, 3, 700), vec![(600, 7), (0, 8)]);
        assert!(records.is_empty());
        // one sent long after the last was done is timed from when it was sent
        records.push_back(rec(4, 5000, 9));
        assert_eq!(finish(&mut records, &mut done_at, 4, 5040), vec![(40, 9)]);
        // a removed device's fence finishes nothing
        records.push_back(rec(5, 6000, 9));
        assert_eq!(finish(&mut records, &mut done_at, u64::MAX, 9000), vec![]);
        assert_eq!(records.len(), 1);
    }

    #[test]
    fn a_long_unfinished_submit_is_logged_once_per_step() {
        assert_eq!(long_step(1_999, 0), None);
        assert_eq!(long_step(2_000, 0), Some(1));
        assert_eq!(long_step(4_000, 1), None, "the 2 s step was logged");
        assert_eq!(long_step(5_000, 1), Some(2));
        assert_eq!(long_step(12_000, 0), Some(3), "a late first look logs the step reached");
        assert_eq!(long_step(100_000, 5), None);
    }

    #[test]
    fn the_records_are_bounded() {
        let mut records = VecDeque::new();
        for seq in 1..=(MAX_RECORDS as u64 + 10) {
            push_bounded(&mut records, rec(seq, seq, 0));
        }
        assert_eq!(records.len(), MAX_RECORDS);
        assert_eq!(records.front().map(|r| r.seq), Some(11));
    }

    #[test]
    fn stats_give_the_median_p99_and_slowest() {
        assert_eq!(stats(&[]), None);
        let times: Vec<(u64, u64)> = (1..=100).map(|ms| (ms, ms / 10)).collect();
        assert_eq!(stats(&times), Some((100, 51, 100, 100, 10)));
    }
}

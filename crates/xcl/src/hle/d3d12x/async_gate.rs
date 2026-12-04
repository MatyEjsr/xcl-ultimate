//! `XCL_ASYNC_GATE`: while local video memory is over the governor's line, a title submit to one
//! of its async compute queues first waits (on the CPU, bounded) until that queue's submits of
//! earlier frames are done, so the GPU has at most `XCL_ASYNC_GATE_FRAMES` frames of each async
//! compute queue's work queued.
//!
//! Prime's own14 / own15 runs of a retail title ended in DXGI_ERROR_DEVICE_HUNG at the same place
//! each time, with the direct queue and three async compute queues all on one frame for 2.4–3.4 s,
//! local video memory 0.4–1.2 GB over its budget and the async queues' service p99 2.2 s in the
//! minute before. Whether the async queues had more frames queued behind the stuck one was not
//! logged (`gpu_progress` says now); this keeps them from running ahead while memory pages.
//!
//! Nothing waits on the GPU, and the wait is on the queue's own earlier submits only: a cycle
//! through another queue or a CPU signal the title gives after this submit can only make it run
//! to its bound (`XCL_ASYNC_GATE_MS`). Gates that ran to their bound eight times in 10 s stop
//! gating for 60 s (logged), so such a title loses at most a few seconds.
//!
//! `XCL_ASYNC_GATE`: `over` (default: only while over the line), `always`, `0` / `off`.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Over,
    Always,
}

fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("off") | Some("false") => Mode::Off,
        Some("always") | Some("all") => Mode::Always,
        _ => Mode::Over,
    }
}

struct Config {
    mode: Mode,
    /// frames of a queue's work let be unfinished, this one's included (at least 1)
    frames: u64,
    /// the most one submit waits
    bound: Duration,
}

fn config() -> &'static Config {
    static C: OnceLock<Config> = OnceLock::new();
    C.get_or_init(|| {
        let mode = parse_mode(std::env::var("XCL_ASYNC_GATE").ok().as_deref());
        let frames = std::env::var("XCL_ASYNC_GATE_FRAMES").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1).clamp(1, 8);
        let bound = Duration::from_millis(std::env::var("XCL_ASYNC_GATE_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(500).clamp(1, 5_000));
        crate::xlog_info!(
            "D3D12: XCL_ASYNC_GATE {}: {} (XCL_ASYNC_GATE_FRAMES={frames}, XCL_ASYNC_GATE_MS={})",
            match mode {
                Mode::Off => "off",
                Mode::Over => "over",
                Mode::Always => "always",
            },
            match mode {
                Mode::Off => "the title's async compute queues run as far ahead as it submits".to_string(),
                Mode::Over => format!("while local video memory is over the governor's line, a submit to an async compute queue first waits until that queue has at most {frames} frame(s) of work unfinished, this one's included"),
                Mode::Always => format!("a submit to an async compute queue first waits until that queue has at most {frames} frame(s) of work unfinished, this one's included"),
            },
            bound.as_millis()
        );
        Config { mode, frames, bound }
    })
}

/// The frame before which a queue's submits must be done for a submit in `frame`, with `frames`
/// frames let be unfinished (this one's included): 1 → the earlier frames' all done.
fn limit_frame(frame: u64, frames: u64) -> u64 {
    frame.saturating_sub(frames.saturating_sub(1))
}

/// What the gates did since the last line (every 10 s).
#[derive(Default)]
struct Stats {
    since: Option<Instant>,
    checked: u64,
    waited: u64,
    waited_ms: u64,
    longest: (u64, usize),
    gave_up: u64,
    /// the bound reached in this 10 s (for the pause), and until when the gates pause
    paused_until: Option<Instant>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

/// gates that reach their bound this often in 10 s pause the gates for `PAUSE`
const GAVE_UP_PAUSE: u64 = 8;
const PAUSE: Duration = Duration::from_secs(60);
const LINE_EVERY: Duration = Duration::from_secs(10);

/// Before the title's submit to `queue` (`real::q_execute_command_lists`, outside every lease).
pub(super) fn before_submit(queue: usize) {
    let c = config();
    if c.mode == Mode::Off {
        return;
    }
    let over = super::vram_budget::over_budget();
    if c.mode == Mode::Over && over == 0 {
        return;
    }
    if !super::list_x::is_title_compute_queue(queue) {
        return;
    }
    let now = Instant::now();
    if STATS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|s| s.paused_until).is_some_and(|t| now < t) {
        return;
    }
    let frame = super::present::activity().0;
    let target = super::list_x::progress_before_frame(queue, limit_frame(frame, c.frames));
    let mut waited = None;
    let mut gave_up = false;
    if let Some((id, fence, target)) = &target {
        let done = unsafe { super::real::fence_completed(fence) };
        if done != u64::MAX && done < *target {
            let t0 = Instant::now();
            loop {
                std::thread::sleep(Duration::from_millis(1));
                let done = unsafe { super::real::fence_completed(fence) };
                if done == u64::MAX || done >= *target {
                    break;
                }
                if t0.elapsed() >= c.bound {
                    gave_up = true;
                    break;
                }
            }
            waited = Some((t0.elapsed().as_millis() as u64, *id));
        }
    }
    note(c, over, waited, gave_up);
}

fn note(c: &Config, over: u64, waited: Option<(u64, usize)>, gave_up: bool) {
    let now = Instant::now();
    let line = {
        let mut g = STATS.lock().unwrap_or_else(|e| e.into_inner());
        let s = g.get_or_insert_with(Stats::default);
        let since = *s.since.get_or_insert(now);
        s.checked += 1;
        if let Some((ms, id)) = waited {
            s.waited += 1;
            s.waited_ms += ms;
            if ms > s.longest.0 {
                s.longest = (ms, id);
            }
        }
        if gave_up {
            s.gave_up += 1;
        }
        let pause = s.gave_up >= GAVE_UP_PAUSE;
        if pause {
            s.paused_until = Some(now + PAUSE);
        }
        if pause || now.duration_since(since) >= LINE_EVERY {
            let line = format!(
                "D3D12: XCL_ASYNC_GATE ({:.1} s): {} async compute submits gated (local video memory {} MB over the governor's line at the last), {} waited for their queue's earlier frames ({} ms in all{}), {} went on after {} ms{}",
                now.duration_since(since).as_secs_f64(),
                s.checked,
                over >> 20,
                s.waited,
                s.waited_ms,
                if s.waited > 0 { format!(", longest {} ms on q{}", s.longest.0, s.longest.1) } else { String::new() },
                s.gave_up,
                c.bound.as_millis(),
                if pause { format!("; {GAVE_UP_PAUSE} reached the bound: the gates pause for {} s (a queue's earlier work waits for something submitted after it)", PAUSE.as_secs()) } else { String::new() }
            );
            let paused_until = s.paused_until;
            *s = Stats { paused_until, ..Stats::default() };
            Some(line)
        } else {
            None
        }
    };
    if let Some(line) = line {
        crate::xlog_info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_mode_is_over_unless_turned_off_or_always() {
        assert_eq!(parse_mode(None), Mode::Over);
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some(" OFF ")), Mode::Off);
        assert_eq!(parse_mode(Some("always")), Mode::Always);
        assert_eq!(parse_mode(Some("over")), Mode::Over);
    }

    #[test]
    fn the_limit_leaves_the_frames_let_be_unfinished() {
        // one frame: every earlier frame's submits are done first
        assert_eq!(limit_frame(100, 1), 100);
        // two: the frame before may still run
        assert_eq!(limit_frame(100, 2), 99);
        assert_eq!(limit_frame(0, 3), 0);
    }
}

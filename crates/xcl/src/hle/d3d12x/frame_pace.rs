//! How fast the title shows frames, and the background work that waits while it is slow.
//!
//! In a retail world on a 12-thread CPU the title showed 1 - 2 frames a second (the submitting
//! thread is the bottleneck), and at the device's removal the threads running were a backlog
//! worker in a driver compile of a pipeline nobody had used yet (`pso_async::Backlog`, ~80 000
//! of them queued), NVIDIA's four background compile threads and DirectStorage's decompression.
//! The preparation had built every pipeline the world used, so that driver work only took CPU,
//! memory bandwidth and the driver's own locks from the frames.
//!
//! `XCL_PSO_AHEAD_MIN_FPS` (default 25; 0: off): once the title has shown a frame, work ahead of
//! a pipeline's first use (the backlog's translations, DXC compiles and driver builds) goes only
//! while the title shows at least that many frames a second, measured over a second at a time.
//! A slower second (or one with no frame) pauses it at once; it goes on after `RESUME` of fast
//! seconds in a row, so a scene that flickers around the line does not start a driver compile
//! each time. Pipelines a title thread waits for, used ones and those of earlier runs are not
//! held here.
//!
//! `XCL_DRIVER_BACKGROUND` (`ID3D12Device6::SetBackgroundProcessingMode`): `auto` (default) asks
//! the driver to stop its background shader recompiles (`DISABLE_BACKGROUND_WORK`) while the
//! frames are slow and allows them again once they are fast; `disable`: stopped for the whole
//! run; `0`: never asked (the driver's default). Windows takes the request only in Developer
//! mode: otherwise the first call fails, the log says so once, and it is not asked again.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The frame rate is measured over at least this long.
const WINDOW: Duration = Duration::from_secs(1);

/// Fast frames for this long in a row before paused work goes on.
const RESUME: Duration = Duration::from_secs(3);

const DEFAULT_MIN_FPS: f64 = 25.0;

/// `XCL_PSO_AHEAD_MIN_FPS`: a number of frames a second (0 or less: no pause); unset or not a
/// number: `DEFAULT_MIN_FPS`.
fn min_fps_of(v: Option<&str>) -> f64 {
    v.and_then(|v| v.trim().parse::<f64>().ok()).filter(|f| f.is_finite()).map_or(DEFAULT_MIN_FPS, |f| f.max(0.0))
}

fn min_fps() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| {
        let v = min_fps_of(std::env::var("XCL_PSO_AHEAD_MIN_FPS").ok().as_deref());
        if v > 0.0 {
            crate::xlog_info!(
                "XCL_PSO_AHEAD_MIN_FPS={v}: pipelines no run used yet are translated and built ahead of their first use only while the title shows {v} frames a second or more (paused at once below it, on again after {} s over it); =0: always",
                RESUME.as_secs()
            );
        } else {
            crate::xlog_info!("XCL_PSO_AHEAD_MIN_FPS=0: work ahead of a pipeline's first use goes whatever the frame rate");
        }
        v
    })
}

/// A change of `Pace::slow`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Change {
    None,
    /// the frames went under the line at this rate
    Slowed(f64),
    /// they were over it for `RESUME`, the last second at this rate
    Recovered(f64),
}

/// The frame rate over the last window, and whether the title counts as slow.
#[derive(Debug)]
struct Pace {
    /// when the window started and the frames shown by then
    at: Option<(Instant, u64)>,
    slow: bool,
    /// the start of the run of fast windows while `slow`
    fast_since: Option<Instant>,
}

impl Pace {
    const fn new() -> Self {
        Self { at: None, slow: false, fast_since: None }
    }

    /// `presents` frames shown by `now`. Before the first frame (startup, the preparation) and
    /// with `min_fps` 0 the title is never slow.
    fn sample(&mut self, now: Instant, presents: u64, min_fps: f64) -> Change {
        if min_fps <= 0.0 || presents == 0 {
            return Change::None;
        }
        let Some((at, seen)) = self.at else {
            self.at = Some((now, presents));
            return Change::None;
        };
        let elapsed = now.saturating_duration_since(at);
        if elapsed < WINDOW {
            return Change::None;
        }
        let fps = presents.saturating_sub(seen) as f64 / elapsed.as_secs_f64();
        self.at = Some((now, presents));
        if fps < min_fps {
            self.fast_since = None;
            if !self.slow {
                self.slow = true;
                return Change::Slowed(fps);
            }
        } else if self.slow {
            // (the window that just ended was fast from its start)
            let since = *self.fast_since.get_or_insert(at);
            if now.saturating_duration_since(since) >= RESUME {
                self.slow = false;
                self.fast_since = None;
                return Change::Recovered(fps);
            }
        }
        Change::None
    }
}

static PACE: Mutex<Pace> = Mutex::new(Pace::new());
/// `Pace::slow`, for readers that do not take the lock
static SLOW: AtomicBool = AtomicBool::new(false);
/// changes of `SLOW` so far (the log shows the first ones, then powers of two)
static CHANGES: AtomicU64 = AtomicU64::new(0);

/// The frame rate looked at again (once a window is over; nothing when another thread is at it).
/// `driver`: the driver is asked for its background mode too (`XCL_DRIVER_BACKGROUND`) – only
/// from the present, never from a backlog worker, which holds the backlog's lock (a title
/// thread's bind takes it) while it asks whether it may go on.
fn poll(driver: bool) {
    let min = min_fps();
    let mode = background_mode();
    if min <= 0.0 && mode != BackgroundMode::Disable {
        return;
    }
    let Ok(mut p) = PACE.try_lock() else { return };
    let change = p.sample(Instant::now(), super::present::presents(), min);
    let slow = p.slow;
    SLOW.store(slow, Ordering::Relaxed);
    if change != Change::None {
        let n = CHANGES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            match change {
                Change::Slowed(fps) => crate::xlog_info!(
                    "frame pace: {fps:.1} frames a second, under {min} (XCL_PSO_AHEAD_MIN_FPS): work ahead of pipelines' first use paused{} [change {n}]",
                    if mode == BackgroundMode::WhileSlow { ", the driver asked to stop its background recompiles" } else { "" }
                ),
                Change::Recovered(fps) => crate::xlog_info!(
                    "frame pace: {fps:.1} frames a second for {} s: work ahead of pipelines' first use goes on{} [change {n}]",
                    RESUME.as_secs(),
                    if mode == BackgroundMode::WhileSlow { ", the driver's background recompiles allowed again" } else { "" }
                ),
                Change::None => {}
            }
        }
    }
    // (under the lock: a change and its driver call stay in order; a change seen by a backlog
    // worker reaches the driver with the next frame)
    if !driver {
        return;
    }
    match mode {
        BackgroundMode::Leave => {}
        BackgroundMode::WhileSlow => set_driver_background(!slow),
        BackgroundMode::Disable => set_driver_background(false),
    }
}

/// A frame was shown (`present`): the frame rate is looked at again once a window is over.
pub(super) fn on_present() {
    poll(true);
}

/// Work ahead of a pipeline's first use may go now (`XCL_PSO_AHEAD_MIN_FPS`): the frames are not
/// slow. Looks at the frame rate again first, so a title that stopped showing frames counts as
/// slow from the next window on.
pub(super) fn ahead_allowed() -> bool {
    poll(false);
    !SLOW.load(Ordering::Relaxed)
}

/// What `XCL_DRIVER_BACKGROUND` asks of the driver's background shader recompiles.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BackgroundMode {
    /// never asked: the driver's default
    Leave,
    /// stopped while the frames are slow (`Pace::slow`), allowed again once they are fast
    WhileSlow,
    /// stopped for the whole run (from the first frame)
    Disable,
}

fn background_mode_of(v: Option<&str>) -> BackgroundMode {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") | Some("auto") | Some("slow") => BackgroundMode::WhileSlow,
        Some("0") | Some("off") | Some("allowed") | Some("leave") => BackgroundMode::Leave,
        Some("1") | Some("disable") | Some("always") => BackgroundMode::Disable,
        Some(_) => BackgroundMode::WhileSlow,
    }
}

fn background_mode() -> BackgroundMode {
    static V: OnceLock<BackgroundMode> = OnceLock::new();
    *V.get_or_init(|| {
        let mode = background_mode_of(std::env::var("XCL_DRIVER_BACKGROUND").ok().as_deref());
        match mode {
            BackgroundMode::Leave => crate::xlog_info!("XCL_DRIVER_BACKGROUND=0: the driver's background shader recompiles are left to the driver"),
            BackgroundMode::WhileSlow => crate::xlog_info!(
                "XCL_DRIVER_BACKGROUND=auto: the driver is asked to stop its background shader recompiles while the frames are slow (XCL_PSO_AHEAD_MIN_FPS) and to allow them once fast (Windows takes it in Developer mode only); =disable: for the whole run, =0: never asked"
            ),
            BackgroundMode::Disable => crate::xlog_info!(
                "XCL_DRIVER_BACKGROUND=disable: the driver is asked to stop its background shader recompiles for the whole run (Windows takes it in Developer mode only)"
            ),
        }
        mode
    })
}

/// What the driver was last asked: 0 nothing (its default, allowed), 1 allowed, 2 stopped,
/// 3 the request failed (not asked again).
static DRIVER_ASKED: AtomicU8 = AtomicU8::new(0);

/// The driver's background shader recompiles allowed or stopped, if that is not what it was
/// asked last (nothing before the device is there, nor after a failed request).
fn set_driver_background(allow: bool) {
    let want = if allow { 1 } else { 2 };
    let asked = DRIVER_ASKED.load(Ordering::Relaxed);
    // (never asked and allowed: the driver's default already)
    if asked == want || asked == 3 || (asked == 0 && allow) {
        return;
    }
    let raw = super::real::device_raw();
    if raw.is_null() {
        return;
    }
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::{
        ID3D12Device, ID3D12Device6, D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED, D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
        D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
    };
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return };
    let dev6 = match dev.cast::<ID3D12Device6>() {
        Ok(d) => d,
        Err(e) => {
            DRIVER_ASKED.store(3, Ordering::Relaxed);
            crate::xlog_info!("XCL_DRIVER_BACKGROUND: the device has no ID3D12Device6 ({e}); the driver's background recompiles are left to it");
            return;
        }
    };
    let mode = if allow { D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED } else { D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK };
    match unsafe { dev6.SetBackgroundProcessingMode(mode, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, None, None) } {
        Ok(()) => {
            if asked == 0 {
                crate::xlog_info!("XCL_DRIVER_BACKGROUND: the driver took the request to stop its background shader recompiles");
            }
            DRIVER_ASKED.store(want, Ordering::Relaxed);
        }
        Err(e) => {
            DRIVER_ASKED.store(3, Ordering::Relaxed);
            crate::xlog_info!(
                "XCL_DRIVER_BACKGROUND: the driver did not take the request to {} its background shader recompiles ({:#010x}: Windows takes it only in Developer mode); not asked again",
                if allow { "allow" } else { "stop" },
                e.code().0 as u32
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secs(s: f64) -> Duration {
        Duration::from_secs_f64(s)
    }

    #[test]
    fn the_minimum_frame_rate_is_read_with_a_default() {
        assert_eq!(min_fps_of(None), 25.0);
        assert_eq!(min_fps_of(Some(" 0 ")), 0.0, "0: off");
        assert_eq!(min_fps_of(Some("12.5")), 12.5);
        assert_eq!(min_fps_of(Some("-3")), 0.0);
        assert_eq!(min_fps_of(Some("fast")), 25.0);
        assert_eq!(min_fps_of(Some("NaN")), 25.0);
    }

    #[test]
    fn the_background_mode_is_read_with_auto_by_default() {
        assert_eq!(background_mode_of(None), BackgroundMode::WhileSlow);
        assert_eq!(background_mode_of(Some("auto")), BackgroundMode::WhileSlow);
        assert_eq!(background_mode_of(Some(" 0 ")), BackgroundMode::Leave);
        assert_eq!(background_mode_of(Some("OFF")), BackgroundMode::Leave);
        assert_eq!(background_mode_of(Some("disable")), BackgroundMode::Disable);
        assert_eq!(background_mode_of(Some("1")), BackgroundMode::Disable);
    }

    #[test]
    fn nothing_is_slow_before_the_first_frame_or_when_switched_off() {
        let t = Instant::now();
        let mut p = Pace::new();
        for k in 0..10 {
            assert_eq!(p.sample(t + secs(k as f64), 0, 25.0), Change::None);
        }
        assert!(!p.slow, "no frame yet: startup and the preparation");
        let mut off = Pace::new();
        assert_eq!(off.sample(t, 1, 0.0), Change::None);
        assert_eq!(off.sample(t + secs(5.0), 2, 0.0), Change::None);
        assert!(!off.slow);
    }

    #[test]
    fn a_slow_second_pauses_at_once() {
        let t = Instant::now();
        let mut p = Pace::new();
        assert_eq!(p.sample(t, 100, 25.0), Change::None, "the first window starts");
        assert_eq!(p.sample(t + secs(0.5), 115, 25.0), Change::None, "under a window: not measured yet");
        assert_eq!(p.sample(t + secs(1.0), 130, 25.0), Change::None, "30 a second");
        assert_eq!(p.sample(t + secs(2.0), 132, 25.0), Change::Slowed(2.0));
        assert!(p.slow);
        assert_eq!(p.sample(t + secs(3.0), 133, 25.0), Change::None, "still slow: no second change");
    }

    #[test]
    fn no_frame_at_all_counts_as_slow() {
        let t = Instant::now();
        let mut p = Pace::new();
        p.sample(t, 50, 25.0);
        assert_eq!(p.sample(t + secs(4.0), 50, 25.0), Change::Slowed(0.0));
    }

    #[test]
    fn work_goes_on_only_after_fast_seconds_in_a_row() {
        let t = Instant::now();
        let mut p = Pace::new();
        p.sample(t, 10, 25.0);
        assert_eq!(p.sample(t + secs(1.0), 12, 25.0), Change::Slowed(2.0));
        assert_eq!(p.sample(t + secs(2.0), 42, 25.0), Change::None, "1 s fast");
        assert_eq!(p.sample(t + secs(3.0), 72, 25.0), Change::None, "2 s fast");
        assert_eq!(p.sample(t + secs(4.0), 80, 25.0), Change::None, "a slow second starts the run again");
        assert!(p.slow);
        assert_eq!(p.sample(t + secs(5.0), 110, 25.0), Change::None);
        assert_eq!(p.sample(t + secs(6.0), 140, 25.0), Change::None);
        assert_eq!(p.sample(t + secs(7.0), 170, 25.0), Change::Recovered(30.0), "3 s fast in a row");
        assert!(!p.slow);
    }

    #[test]
    fn a_long_gap_between_looks_is_measured_as_one_window() {
        let t = Instant::now();
        let mut p = Pace::new();
        p.sample(t, 1, 25.0);
        // 10 s with 300 frames: 30 a second on average
        assert_eq!(p.sample(t + secs(10.0), 301, 25.0), Change::None);
        assert!(!p.slow);
    }
}

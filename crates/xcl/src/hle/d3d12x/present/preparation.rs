//! Pre-entry shader preparation in the same HWND that later owns the DXGI swap chain.
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::Foundation::{RECT, WAIT_OBJECT_0};
use windows_sys::Win32::Graphics::Gdi::*;
use windows_sys::Win32::System::Threading::WaitForSingleObject;
use windows_sys::Win32::UI::WindowsAndMessaging::*;
use crate::config::Boot;
use crate::shaders::{LaunchPreparation, prepare_for_launch};
use crate::util::wide;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static SCREEN: Mutex<Option<Screen>> = Mutex::new(None);
const READY: u32 = WM_APP + 0x40;

struct Screen {
    progress: Arc<LaunchPreparation>,
    start: Instant,
    clock: StallClock,
    ready: bool,
    /// Space or Enter stops the preload (`LaunchPreparation::stop`): not for a staged corpus, or
    /// with `XCL_PRELOAD_KEY=0`
    key_stops: bool,
    /// The workers' pass on the screen (its workers, total and kind) and when it began: the ETA
    /// counts from there
    phase: Option<((usize, usize, bool), Instant)>,
}

impl Screen {
    fn release(&mut self) -> bool {
        self.ready = !self.progress.cancel.load(Ordering::Relaxed) &&
            (!self.progress.corpus.load(Ordering::Acquire) || self.progress.check_corpus_complete().is_ok());
        self.ready
    }
}

pub(super) fn active() -> bool { ACTIVE.load(Ordering::Acquire) }

pub(crate) fn before_guest(boot: &Boot) -> Result<(), String> {
    // This handle was opened by the launcher on itself, then inherited by this host.
    let parent = std::env::var("XCL_PREPARATION_PARENT").ok()
        .and_then(|s| s.parse::<usize>().ok()).filter(|&h| h != 0)
        .map(|h| unsafe { OwnedHandle::from_raw_handle(h as _) });
    let menu = std::env::var_os("XCL_PREPARATION_MENU").is_some();
    std::env::remove_var("XCL_PREPARATION_PARENT");
    std::env::remove_var("XCL_PREPARATION_MENU");
    let start = Instant::now();
    let root = &boot.game_root;
    let corpus = root.join(".xcl/pso-corpus").try_exists().map_err(|e| e.to_string())?;
    let prepare = std::env::var("XCL_PREPARE").ok();
    // (`XCL_PREPARE=0` looks at no file: a cache or game folder it cannot read fails no launch
    // that skips preparation)
    let off = !corpus && prepare_off(prepare.as_deref());
    let history = !off && crate::hle::d3d12x::gfx_records::path().try_exists().map_err(|e| e.to_string())?;
    let null = boot.config.graphics.eq_ignore_ascii_case("null");
    let shader_files = !off && (root.join("shaders.rpf").try_exists().map_err(|e| e.to_string())? || root.join("shaders").is_dir());
    // (one line at every start: whether the game is preloaded before it starts, and why)
    let (preload, why) = preload_decision(corpus, prepare.as_deref(), history, null, shader_files);
    crate::xlog_info!("Preloading the game: {} – {why}", if preload { "yes" } else { "no" });
    // `XCL_PREPARE=0`: the title starts at once and builds what it uses as it goes (it stands
    // still for those builds): for a look at a change without the wait
    if !preload && prepare_off(prepare.as_deref()) {
        crate::xlog_info!("Shader preparation left out (XCL_PREPARE=0): the title builds what it uses as it goes");
        return Ok(());
    }
    if !preload { return Ok(()); }
    // (the shader records earlier runs of the title used go first and alone: the rest are built
    // when the title asks for them; `XCL_PREPARE_ALL=1` prepares every record)
    let only = Some(crate::hle::d3d12x::pso_async::earlier_used_shaders())
        .filter(|used| !used.is_empty() && !std::env::var("XCL_PREPARE_ALL").is_ok_and(|v| v.trim() == "1"));
    if let Some(used) = &only {
        crate::xlog_info!("Shader preparation: only the {} shaders earlier runs used (XCL_PREPARE_ALL=1: every record)", used.len());
    }
    let progress = Arc::new(LaunchPreparation { adapter: boot.config.d3d12_adapter.clone(), only, ..Default::default() });
    // (a staged corpus is mandatory: neither the cap nor the key stops it)
    let cap = (!corpus).then(|| preload_cap(std::env::var("XCL_PRELOAD_MAX_S").ok().as_deref())).flatten();
    let key_stops = !corpus && !std::env::var("XCL_PRELOAD_KEY").is_ok_and(|v| v.trim() == "0");
    if !corpus {
        crate::xlog_info!(
            "Shader preparation: {}; {} (XCL_PRELOAD_KEY=0: off): the title then starts and builds the rest at first use",
            cap.map_or("no time cap on the preload (XCL_PRELOAD_MAX_S=0)".to_string(), |c| format!("the preload stops after {} s (XCL_PRELOAD_MAX_S; 0: no cap)", c.as_secs())),
            if key_stops { "Space or Enter in the window stops it" } else { "no key stops it" }
        );
    }
    let hwnd = if super::enabled() {
        *SCREEN.lock().unwrap() = Some(Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), ready: false, key_stops, phase: None });
        ACTIVE.store(true, Ordering::Release);
        let Some(hwnd) = super::ensure_window() else {
            ACTIVE.store(false, Ordering::Release);
            *SCREEN.lock().unwrap() = None;
            return Err("Could not create the presentation window for pipeline preparation".into());
        };
        crate::xlog_info!("Shader preparation window {:#x}", hwnd.0 as usize);
        Some(hwnd)
    } else { None };
    let result = std::thread::scope(|scope| {
        // (history preparation builds pipelines on this thread: the workers' stack)
        let worker = crate::shaders::worker_thread("xcl-prepare".into())
            .spawn_scoped(scope, || prepare_for_launch(root, &progress))
            .expect("the shader preparation thread");
        // (a line every 5 s: a log that stands still for long reads as a frozen process)
        let (began, mut said) = (Instant::now(), Instant::now());
        while !worker.is_finished() {
            if let Some(cap) = cap.filter(|&cap| began.elapsed() >= cap) {
                if progress.request_stop(cap.as_secs().max(1)) {
                    crate::xlog_info!("Shader preparation: the preload reached its cap of {} s (XCL_PRELOAD_MAX_S): the title starts now", cap.as_secs());
                }
            }
            if said.elapsed() >= Duration::from_secs(5) {
                said = Instant::now();
                let workers = progress.workers.load(Ordering::Relaxed);
                let graphics = progress.graphics.load(Ordering::Relaxed);
                let corpus = progress.corpus.load(Ordering::Acquire);
                crate::xlog_info!(
                    "Shader preparation: {} of {} {} {} after {} s",
                    progress.done.load(Ordering::Relaxed),
                    progress.total.load(Ordering::Relaxed),
                    if corpus { "pipeline recipes" } else if graphics { "graphics pipelines" } else { "records" },
                    if corpus { "confirmed by the graphics driver".into() } else if graphics { format!("processed by {workers} workers") } else if workers != 0 { format!("checked for pipelines by {workers} workers") } else { "processed".into() },
                    began.elapsed().as_secs()
                );
            }
            if let Some(parent) = &parent {
                if unsafe { WaitForSingleObject(parent.as_raw_handle(), 80) } == WAIT_OBJECT_0 {
                    // The launcher was stopped during preparation. Do not leave an orphan compile or start the title.
                    std::process::exit(2);
                }
            } else { std::thread::sleep(Duration::from_millis(80)); }
        }
        worker.join().map_err(|_| "Shader preparation worker stopped unexpectedly")?
    });
    let mut result = if progress.cancel.load(Ordering::Relaxed) { Err("Shader preparation cancelled".into()) } else { result };
    // (one line at the end too: how the preload went)
    crate::xlog_info!("Preloading the game: {} after {} s", match &result {
        Err(e) => format!("did not finish ({e})"),
        Ok(()) if progress.stopped() => format!("stopped ({}), the rest build in game", progress.stop_cause()),
        Ok(()) => "done".into(),
    }, start.elapsed().as_secs());
    if let Some(hwnd) = hwnd {
        if result.is_ok() {
            // Complete painting on the window's owner thread before the guest can draw.
            if unsafe { SendMessageW(hwnd.0, READY, 0, 0) } == 0 {
                result = Err("Shader preparation cancelled".into());
            }
        } else if let Err(e) = &result {
            if menu && !progress.cancel.load(Ordering::Relaxed) {
                unsafe { MessageBoxW(hwnd.0, wide(e).as_ptr(), wide("XCL – Shader preparation failed").as_ptr(), MB_OK | MB_ICONERROR); }
            }
        }
        ACTIVE.store(false, Ordering::Release);
        *SCREEN.lock().unwrap() = None;
    }
    result
}

/// `XCL_PRELOAD_MAX_S`: the longest the preload may run before the title starts (1200 s; 0:
/// no cap).
fn preload_cap(value: Option<&str>) -> Option<Duration> {
    let s = value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(1200);
    (s != 0).then(|| Duration::from_secs(s))
}

fn prepare_off(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "0")
}

/// Whether the shaders and pipelines earlier runs used are built before the title starts, and
/// why, for the line at every start: a staged corpus always is; `XCL_PREPARE=0` leaves the rest
/// out (unset or any other value: on); a null renderer, or a title with neither shader files nor
/// a pipeline history, has nothing to build.
fn preload_decision(corpus: bool, prepare: Option<&str>, history: bool, null: bool, shader_files: bool) -> (bool, String) {
    let setting = match prepare {
        None => "XCL_PREPARE unset: on by default".to_string(),
        Some(v) => format!("XCL_PREPARE={}", v.trim()),
    };
    if corpus { return (true, format!("a staged pipeline corpus is prepared whatever the setting ({setting})")); }
    if prepare_off(prepare) {
        return (false, format!("{setting} (set by the launcher or the environment): the title builds every pipeline at its first use"));
    }
    if !history && null { return (false, format!("the null renderer builds no pipelines ({setting})")); }
    if !history && !shader_files { return (false, format!("no shaders.rpf, shaders folder or pipeline history of an earlier run ({setting})")); }
    (true, format!("{setting}; {}", if history { "the pipelines earlier runs used are built first" } else { "no pipeline history yet: the title's shaders are translated" }))
}

pub(super) unsafe fn on_message(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> Option<LRESULT> {
    if !active() { return None; }
    match msg {
        WM_PAINT => {
            let mut guard = SCREEN.lock().unwrap();
            if let Some(s) = guard.as_mut() { paint(hwnd, s); }
        }
        WM_ERASEBKGND => return Some(LRESULT(1)),
        WM_TIMER if wp.0 == super::COMPILE_TIMER => { InvalidateRect(hwnd.0, std::ptr::null(), 0); }
        WM_CLOSE => {
            if let Some(s) = SCREEN.lock().unwrap().as_ref() { s.progress.cancel.store(true, Ordering::Relaxed); }
            InvalidateRect(hwnd.0, std::ptr::null(), 0);
        }
        WM_KEYDOWN if stop_key(wp.0, lp.0) => {
            // (the lock is let go before the log line)
            let stopped = SCREEN.lock().unwrap().as_ref().filter(|s| s.key_stops && !s.ready).is_some_and(|s| s.progress.request_stop(0));
            if stopped { crate::xlog_info!("Shader preparation: the preload was stopped by a key: the title starts now"); }
            InvalidateRect(hwnd.0, std::ptr::null(), 0);
        }
        READY => {
            {
                let mut view = SCREEN.lock().unwrap();
                let s = view.as_mut()?;
                if !s.release() { return Some(LRESULT(0)); }
            }
            RedrawWindow(hwnd.0, std::ptr::null(), std::ptr::null_mut(), RDW_INVALIDATE | RDW_UPDATENOW);
            crate::hle::kbm::attach(hwnd.0);
            ACTIVE.store(false, Ordering::Release);
            return Some(LRESULT(1));
        }
        _ => return None,
    }
    Some(LRESULT(0))
}

unsafe fn fill(dc: HDC, rect: RECT, color: u32) {
    let brush = CreateSolidBrush(color);
    FillRect(dc, &rect, brush);
    DeleteObject(brush);
}

unsafe fn text(dc: HDC, rect: RECT, value: &str, size: i32, weight: i32, color: u32, align: u32) {
    let font = CreateFontW(-size, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET as _, 0, 0, CLEARTYPE_QUALITY as _, 0, wide("Segoe UI").as_ptr());
    let old = SelectObject(dc, font);
    SetTextColor(dc, color);
    let utf = wide(value);
    let mut rect = rect;
    DrawTextW(dc, utf.as_ptr(), (utf.len()-1) as i32, &mut rect, DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_END_ELLIPSIS | align);
    SelectObject(dc, old);
    DeleteObject(font);
}

/// A projected wireframe whose illuminated columns follow confirmed progress.
unsafe fn draw_surface(dc: HDC, rect: RECT, pct: usize) {
    use windows_sys::Win32::Foundation::POINT;
    const COLS: i32 = 24;
    const ROWS: i32 = 8;
    let vertex = |col: i32, row: i32| {
        let u = col as f64 / COLS as f64;
        let v = row as f64 / ROWS as f64;
        let hill = |x: f64, z: f64, height: f64| height * (-20.0*(u-x).powi(2) - 6.0*(v-z).powi(2)).exp();
        let elevation = hill(0.35, 0.41, 0.53) + hill(0.68, 0.55, 0.34);
        POINT { x: rect.left + ((rect.right-rect.left) as f64*(0.80*u + 0.19*(1.0-v))) as i32,
                y: rect.top + ((rect.bottom-rect.top) as f64*(0.42 + 0.55*v - elevation)) as i32 }
    };
    let shadow = CreatePen(PS_SOLID, 1, 0x4d4734);
    let lit = CreatePen(PS_SOLID, 1, 0x97cc86);
    let base = CreateSolidBrush(0x28251b);
    let old_pen = SelectObject(dc, shadow);
    let old_brush = SelectObject(dc, base);
    for row in 0..ROWS {
        for col in 0..COLS {
            let points = [vertex(col,row),vertex(col+1,row),vertex(col+1,row+1),vertex(col,row+1)];
            SelectObject(dc, if 100*(col+1) as usize <= COLS as usize*pct { lit } else { shadow });
            Polygon(dc, points.as_ptr(), points.len() as i32);
            MoveToEx(dc, points[0].x, points[0].y, std::ptr::null_mut());
            LineTo(dc, points[2].x, points[2].y);
        }
    }
    SelectObject(dc, old_brush);
    SelectObject(dc, old_pen);
    DeleteObject(base); DeleteObject(shadow); DeleteObject(lit);
}

unsafe fn paint(hwnd: HWND, s: &mut Screen) {
    let mut ps: PAINTSTRUCT = std::mem::zeroed();
    let dest = BeginPaint(hwnd.0, &mut ps);
    let mut rc = RECT::default();
    GetClientRect(hwnd.0, &mut rc);
    if rc.right > 0 && rc.bottom > 0 {
        let dc = CreateCompatibleDC(dest);
        let bitmap = CreateCompatibleBitmap(dest, rc.right, rc.bottom);
        let old = SelectObject(dc, bitmap);
        SetBkMode(dc, TRANSPARENT as i32);
        fill(dc, rc, 0x201815);
        let scale = |px: i32| (px * GetDeviceCaps(dc, LOGPIXELSY as i32).max(96)) / 96;
        let width = scale(560).min((rc.right - scale(40)).max(1));
        let x = (rc.right - width) / 2;
        let art = if rc.bottom >= scale(300) && width >= scale(300) { scale(132) } else { 0 };
        let top = ((rc.bottom - scale(180) - art) / 2).max(0);
        let y = top + art;
        let row = |top, bottom| RECT { left: x, right: x+width, top: y+scale(top), bottom: y+scale(bottom) };
        let done = s.progress.done.load(Ordering::Relaxed);
        let total = s.progress.total.load(Ordering::Relaxed);
        let pct = percent(done, total, s.ready);
        if art != 0 {
            draw_surface(dc, RECT { left: x, right: x+width, top, bottom: y-scale(14) }, pct);
        }
        let (quiet, last) = s.clock.sample(done, s.start.elapsed());
        let workers = s.progress.workers.load(Ordering::Relaxed);
        let graphics = workers != 0 && s.progress.graphics.load(Ordering::Relaxed);
        let corpus = s.progress.corpus.load(Ordering::Acquire);
        let stopped = s.progress.stopped();
        let heading = if s.progress.cancel.load(Ordering::Relaxed) { "Cancelling preparation".into() } else if s.ready { "Ready to launch".into() }
            else if stopped { "Starting the game".into() }
            else if corpus { "Preparing pipeline cache".into() } else if graphics { format!("Preloading the game ({done} of {total} pipelines)") }
            else if workers != 0 { "Preloading the game".into() } else { "Preparing shaders".to_string() };
        let mut title = row(0,48);
        title.right -= scale(84);
        text(dc, title, &heading, if heading.len() > 24 { scale(22) } else { scale(31) }, 600, 0xf7f5f1, DT_LEFT);
        text(dc, row(0,48), &format!("{pct}%"), scale(27), 600, 0xdfd09a, DT_RIGHT);
        let bar = row(62,72);
        fill(dc, bar, 0x4b4038);
        fill(dc, RECT {right: x+(width as i64 * pct as i64/100) as i32, ..bar}, 0xbdb458);
        // (the ETA of a workers' pass counts from its start)
        let pass = (workers, total, graphics);
        if workers == 0 { s.phase = None; } else if s.phase.is_none_or(|(p, _)| p != pass) { s.phase = Some((pass, Instant::now())); }
        let left = s.phase.and_then(|(_, began)| eta(done, total, began.elapsed())).map(|d| format!("    ·    {}", eta_text(d))).unwrap_or_default();
        let count = if corpus { format!("{done} of {total} pipeline recipes confirmed by the driver") }
            else if total == 0 { "Reading shader records…".into() }
            else if graphics { format!("{done} of {total} graphics pipelines processed by {workers} worker processes{left}") }
            else if workers != 0 { format!("{done} of {total} records checked by {workers} worker processes{left}") }
            else { format!("{done} of {total} records processed") };
        text(dc, row(87,112), &count, scale(17), 400, 0xe1dcd7, DT_LEFT);
        let elapsed = s.start.elapsed().as_secs();
        let mut times = format!("Elapsed {}:{:02}    ·    {quiet} s since last progress", elapsed / 60, elapsed % 60);
        if let Some(ago) = last { times.push_str(&format!("    ·    Last stall ended {ago} s ago")); }
        text(dc, row(117,145), &times, scale(14), 400, 0xb4aaa4, DT_LEFT);
        if s.key_stops && !stopped && !s.ready && !corpus {
            text(dc, row(150,175), "Space or Enter: start the game now (the rest builds in game)", scale(14), 400, 0x8f8780, DT_LEFT);
        }
        BitBlt(dest, 0, 0, rc.right, rc.bottom, dc, 0, 0, SRCCOPY);
        SelectObject(dc, old);
        DeleteObject(bitmap);
        DeleteDC(dc);
    }
    EndPaint(hwnd.0, &ps);
}

#[derive(Default)]
struct StallClock {
    done: usize,
    advanced_at: Duration,
    last_stall_ended: Option<Duration>,
}

impl StallClock {
    fn sample(&mut self, done: usize, now: Duration) -> (u64, Option<u64>) {
        if done != self.done {
            if now - self.advanced_at >= Duration::from_secs(5) {
                self.last_stall_ended = Some(now);
            }
            self.done = done;
            self.advanced_at = now;
        }
        ((now - self.advanced_at).as_secs(), self.last_stall_ended.map(|end| (now - end).as_secs()))
    }
}

/// Space or Enter pressed now (VK_SPACE, VK_RETURN): not an auto-repeat (bit 30 of `lp`, the key
/// was down already), so a key held from the launch, an Enter that started the game, does not
/// stop the preload as the window takes the focus.
fn stop_key(wp: usize, lp: isize) -> bool {
    (wp == 0x20 || wp == 0x0d) && lp & (1 << 30) == 0
}

/// What is left of a pass that has done `done` of `total` in `elapsed`, at the pace so far (None:
/// nothing done yet, or all of it).
fn eta(done: usize, total: usize, elapsed: Duration) -> Option<Duration> {
    if done == 0 || done >= total { return None; }
    Some(elapsed.mul_f64((total - done) as f64 / done as f64))
}

fn eta_text(left: Duration) -> String {
    match left.as_secs() {
        s if s < 60 => "under a minute left".into(),
        s if s < 90 * 60 => format!("about {} min left", s.div_ceil(60)),
        s => format!("about {:.1} h left", s as f64 / 3600.0),
    }
}

fn percent(done: usize, total: usize, ready: bool) -> usize {
    if ready { 100 } else { done.saturating_mul(100).checked_div(total).unwrap_or(0).min(99) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_advances_during_a_stall_and_remembers_recovery() {
        let mut clock = StallClock::default();
        let s = Duration::from_secs;
        assert_eq!(clock.sample(0, s(1)), (1, None));
        assert_eq!(clock.sample(0, s(5)), (5, None));
        assert_eq!(clock.sample(2, s(6)), (0, Some(0)));
        assert_eq!(clock.sample(2, s(8)), (2, Some(2)));
        assert_eq!(clock.sample(3, s(9)), (0, Some(3)));
        assert_eq!(clock.sample(3, s(15)), (6, Some(9)));
        assert_eq!(clock.sample(4, s(16)), (0, Some(0)));
    }

    #[test]
    fn close_before_the_ready_message_cancels_the_handoff() {
        let progress = Arc::new(LaunchPreparation::default());
        let mut screen = Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), ready: false, key_stops: true, phase: None };
        progress.cancel.store(true, Ordering::Relaxed);
        assert!(!screen.release());
        assert!(!screen.ready);
    }

    #[test]
    fn corpus_handoff_requires_every_native_completion() {
        let progress = Arc::new(LaunchPreparation::default());
        let mut screen = Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), ready: false, key_stops: false, phase: None };
        assert!(progress.check_corpus_complete().is_err());
        progress.begin_corpus(0);
        assert!(!screen.release());
        progress.begin_corpus(3);
        progress.complete_corpus(2).unwrap();
        progress.complete_corpus(1).unwrap();
        assert_eq!(progress.done.load(Ordering::Acquire), 2);
        assert!(progress.complete_corpus(4).is_err());
        assert!(!screen.release());
        progress.complete_corpus(3).unwrap();
        assert!(screen.release());
        progress.cancel.store(true, Ordering::Release);
        assert!(!screen.release());
    }

    /// A stop (the cap or the key) starts the title: unlike a close it does not hold the handoff.
    #[test]
    fn a_stopped_preload_still_hands_over_and_a_close_does_not() {
        let progress = Arc::new(LaunchPreparation::default());
        let mut screen = Screen { progress: progress.clone(), start: Instant::now(), clock: StallClock::default(), ready: false, key_stops: true, phase: None };
        assert!(progress.request_stop(0));
        assert!(!progress.request_stop(1200), "one stop");
        assert!(progress.stopped());
        assert_eq!(progress.stop_cause(), "key");
        assert!(screen.release());
        progress.cancel.store(true, Ordering::Relaxed);
        assert!(!screen.release());
        let capped = LaunchPreparation::default();
        assert!(capped.request_stop(1200));
        assert_eq!(capped.stop_cause(), "cap 1200 s");
    }

    #[test]
    fn only_a_fresh_space_or_enter_stops_the_preload() {
        assert!(stop_key(0x20, 1));
        assert!(stop_key(0x0d, 0x001c_0001));
        assert!(!stop_key(0x0d, 0x401c_0001), "an auto-repeat of a key held from the launch");
        assert!(!stop_key(0x20, 1 << 30));
        assert!(!stop_key(0x41, 1));
    }

    #[test]
    fn the_preload_cap_defaults_to_twenty_minutes_and_zero_lifts_it() {
        assert_eq!(preload_cap(None), Some(Duration::from_secs(1200)));
        assert_eq!(preload_cap(Some(" 90 ")), Some(Duration::from_secs(90)));
        assert_eq!(preload_cap(Some("0")), None);
        assert_eq!(preload_cap(Some("soon")), Some(Duration::from_secs(1200)));
    }

    #[test]
    fn the_preload_runs_unless_xcl_prepare_is_zero_or_nothing_is_there() {
        let (on, why) = preload_decision(false, None, true, false, true);
        assert!(on);
        assert!(why.contains("XCL_PREPARE unset: on by default"), "{why}");
        assert!(preload_decision(false, Some("1"), false, false, true).0);
        assert!(preload_decision(false, Some(""), true, false, false).0, "only 0 turns it off");
        let (on, why) = preload_decision(false, Some(" 0 "), true, false, true);
        assert!(!on);
        assert!(why.contains("XCL_PREPARE=0"), "{why}");
        assert!(preload_decision(true, Some("0"), false, true, false).0, "a staged corpus is always prepared");
        // (with XCL_PREPARE=0 `before_guest` looks at no file: the reason is the setting)
        let (on, why) = preload_decision(false, Some("0"), false, false, false);
        assert!(!on && why.contains("XCL_PREPARE=0") && !why.contains("no shaders.rpf"), "{why}");
        assert!(!preload_decision(false, None, false, true, true).0);
        assert!(!preload_decision(false, None, false, false, false).0);
        assert!(preload_decision(false, None, true, true, false).0, "a history is built even without shader files");
    }

    #[test]
    fn the_eta_follows_the_pace_of_the_pass() {
        let s = Duration::from_secs;
        assert_eq!(eta(0, 100, s(10)), None);
        assert_eq!(eta(100, 100, s(10)), None);
        assert_eq!(eta(25, 100, s(60)), Some(s(180)));
        assert_eq!(eta_text(s(30)), "under a minute left");
        assert_eq!(eta_text(s(180)), "about 3 min left");
        assert_eq!(eta_text(s(181)), "about 4 min left");
        assert_eq!(eta_text(s(3 * 3600)), "about 3.0 h left");
    }

    #[test]
    fn only_a_successful_join_releases_the_last_percent() {
        assert_eq!(percent(0, 0, false), 0);
        assert_eq!(percent(1, 4, false), 25);
        assert_eq!(percent(4, 4, false), 99);
        assert_eq!(percent(4, 4, true), 100);
    }
}

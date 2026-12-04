//! One admission gate for pipeline builds on XCL's compile threads (`xcl-pso*`), taken when a
//! build starts on its worker (`pso_async::run_build`), before its translation, DXC and driver
//! compiles: those used to be gated only at DXC (by commit) and at the driver's huge compiles, so
//! a retail world ran 15 - 16 slow driver compiles at once with 1 GB of RAM free (5,052 s of
//! driver time in 636 s, CPU at 97 %).
//!
//! A build is `Wanted` (a title thread waits for it), `Used` (its pipeline is bound, drawn
//! without, or in the bands of builds a bind needs soon) or `Background` (ahead of any use).
//! Wanted builds always go; at least `used_floor` used ones go whatever the RAM (RAM is short
//! because of the title's own heaps, not the compiles: a floor that waited for RAM held back the
//! draw-skipped pipelines for the whole run); more of them up to `cpu_slots` while the physical
//! memory free is over `reserve`; background builds only while nothing else waits, with two CPU
//! slots to spare, and one per GiB free over the reserve, two at most. Used builds are held only
//! once the builds a title thread waits for have workers of their own (`lane_seen`): until then a
//! normal worker held with a used build is one fewer to take a wanted one from the queue.
//! `XCL_COMPILE_GATE=0`: no gate, as before.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const GIB: u64 = 1 << 30;

/// Background builds at once at most (`background_room`).
const BACKGROUND_MOST: usize = 2;

/// How often a build held at the gate looks at its class and the memory again.
const LOOK: Duration = Duration::from_millis(50);

/// What a build on a compile thread is for (asked again while it waits: a build a title thread
/// comes to wait for goes at once).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Class {
    /// a title thread waits for it: always admitted
    Wanted,
    /// its pipeline is bound or drawn without until built, or it is in the bands of builds a
    /// bind needs soon
    Used,
    /// ahead of its pipeline's use: preload, backlog, speculative
    Background,
}

impl Class {
    fn index(self) -> usize {
        self as usize
    }
}

/// Builds admitted and running, and builds held at the gate, by `Class`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct Counts {
    pub(crate) running: [usize; 3],
    pub(crate) waiting: [usize; 3],
}

impl Counts {
    const fn new() -> Self {
        Self { running: [0; 3], waiting: [0; 3] }
    }

    fn total(&self) -> usize {
        self.running.iter().sum()
    }
}

/// What an admission is decided by.
#[derive(Clone, Copy, Debug)]
struct Limits {
    cpu_slots: usize,
    /// the slots of used builds (`used_slots`: `cpu_slots` grown while draws are skipped,
    /// `XCL_COMPILE_GROW`)
    used_slots: usize,
    used_floor: usize,
    /// physical memory free (None: not known)
    avail: Option<u64>,
    reserve: u64,
    /// builds a title thread waits for have workers of their own (`held_used`): used builds may
    /// be held
    lane: bool,
    /// used builds queued for a worker that takes them only with a place here
    /// (`XCL_PSO_TAKE_AT_GATE`, `USED_QUEUED`; 0 with it off)
    used_queued: usize,
    /// slots of slow driver compiles lent to the next builds (`XCL_COMPILE_SLOW_RELEASE`,
    /// `slow_room`; 0 with it off)
    slow: usize,
}

/// Whether a build of `class` goes now.
fn admits(class: Class, c: &Counts, l: &Limits) -> bool {
    match class {
        Class::Wanted => true,
        Class::Used => {
            !l.lane
                || c.running[Class::Used.index()] < l.used_floor
                || (c.total().saturating_sub(l.slow) < l.used_slots && l.avail.is_none_or(|free| free > l.reserve))
        }
        Class::Background => background_room(c, l) > 0,
    }
}

/// Background builds that may start now: none while a wanted or used one waits; otherwise while
/// two CPU slots stay spare, and one for every GiB free over the reserve, `BACKGROUND_MOST` at
/// most (that many when the memory free is not known).
fn background_room(c: &Counts, l: &Limits) -> usize {
    if c.waiting[Class::Wanted.index()] + c.waiting[Class::Used.index()] > 0 {
        return 0;
    }
    // (used builds waiting in the build queue, `XCL_PSO_TAKE_AT_GATE`, are the ones that waited
    // here before: a slot that frees goes to them. A rule of "only while the gate has no room for
    // them" would add nothing: with no room for a used build the slots or the RAM are full, and
    // `by_cpu` or `by_ram` closes the room already; it was the race for a freed slot between a
    // held background build and a used one that `waiting[Used]` settled.)
    if l.used_queued > 0 {
        return 0;
    }
    // (one more goes while the builds running and it leave a slot spare: total + 2 <= slots)
    let by_cpu = l.cpu_slots.saturating_sub(1).saturating_sub(c.total());
    let by_ram = l.avail.map_or(BACKGROUND_MOST as u64, |free| (free.saturating_sub(l.reserve) / GIB).min(BACKGROUND_MOST as u64)) as usize;
    by_cpu.min(by_ram.saturating_sub(c.running[Class::Background.index()]))
}

/// The gate (`XCL_COMPILE_GATE`, on by default; `=0`: builds start as before). Logs its settings
/// once.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_GATE").map_or(true, |v| v.trim() != "0");
        if on {
            crate::xlog_info!(
                "XCL_COMPILE_GATE: pipeline builds start through one gate: {} CPU slots of {} (XCL_COMPILE_CPUS), {} used builds whatever the RAM (XCL_COMPILE_USED_FLOOR), {} MB of RAM kept free (XCL_COMPILE_RAM_RESERVE_MB); =0: off",
                cpu_slots(),
                logical_cpus(),
                used_floor(),
                reserve() >> 20
            );
        } else {
            crate::xlog_info!("XCL_COMPILE_GATE=0: pipeline builds start without the compile gate");
        }
        on
    })
}

/// A title runs (the gate's defaults are for one; `xcl shaders` runs none).
pub(crate) fn title_running() -> bool {
    crate::state::boot().is_some()
}

fn logical_cpus() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Logical CPUs the compiles may keep busy with a title running: all but half of them, at least
/// four left to the title, never fewer than 2 (6 on a 12-thread CPU).
fn cpu_slots_of(logical: usize) -> usize {
    logical.saturating_sub(logical.div_euclid(2).max(4)).max(2)
}

/// Builds at once on the compile threads (`XCL_COMPILE_CPUS`, default `cpu_slots_of`); with no
/// title running, the compile threads.
pub(crate) fn cpu_slots() -> usize {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    let set = *V.get_or_init(|| std::env::var("XCL_COMPILE_CPUS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0));
    match set {
        Some(n) => n,
        None if title_running() => cpu_slots_of(logical_cpus()),
        None => crate::gpu::recomp::dxc::compile_threads(),
    }
}

/// Used builds that go whatever the RAM (`XCL_COMPILE_USED_FLOOR`, default 2).
fn used_floor() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| std::env::var("XCL_COMPILE_USED_FLOOR").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Physical memory the gate keeps free besides the compiles (`XCL_COMPILE_RAM_RESERVE_MB`,
/// default 4096 with a title running, 1536 without).
pub(crate) fn reserve() -> u64 {
    static V: OnceLock<Option<u64>> = OnceLock::new();
    let set = *V.get_or_init(|| std::env::var("XCL_COMPILE_RAM_RESERVE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()));
    set.unwrap_or(if title_running() { 4096 } else { 1536 }) << 20
}

/// Physical memory free now (None: not known), asked of Windows at most every 20 ms.
pub(crate) fn avail_phys() -> Option<u64> {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    /// ms since `EPOCH` + 1 of the last answer (0: none yet)
    static AT: AtomicU64 = AtomicU64::new(0);
    /// the last answer (`u64::MAX`: not known)
    static FREE: AtomicU64 = AtomicU64::new(u64::MAX);
    let now = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1;
    let at = AT.load(Ordering::Acquire);
    if at == 0 || now.saturating_sub(at) >= 20 {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
        m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
        let free = if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { m.ullAvailPhys.min(u64::MAX - 1) } else { u64::MAX };
        FREE.store(free, Ordering::Release);
        AT.store(now, Ordering::Release);
    }
    Some(FREE.load(Ordering::Acquire)).filter(|&free| free != u64::MAX)
}

fn limits() -> Limits {
    let used_queued = if take_at_gate() { USED_QUEUED.load(Ordering::Acquire) } else { 0 };
    let (avail, reserve) = (avail_phys(), reserve());
    let slow = slow_release().map_or(0, |r| slow_now(&r, avail, reserve));
    Limits { cpu_slots: cpu_slots(), used_slots: used_slots(), used_floor: used_floor(), avail, reserve, lane: held_used(), used_queued, slow }
}

/// Ids of counted places (`Holding::Counted`), from 1.
fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// `XCL_COMPILE_SLOW_RELEASE`'s settings.
#[derive(Clone, Copy, Debug)]
struct SlowRelease {
    /// a driver compile is slow past this (`XCL_COMPILE_SLOW_MS`)
    after: Duration,
    /// slots lent at most (`XCL_COMPILE_SLOW_EXTRA`)
    extra: usize,
}

/// The slot of a driver compile past `XCL_COMPILE_SLOW_MS` (default 1500; a huge one from its
/// start) goes to the next used build while it runs, `XCL_COMPILE_SLOW_EXTRA` (default 2) at
/// most and one per 512 MB free over the reserve (`slow_room`): a world PSO's own driver compile
/// takes 3 - 8 s and a huge one minutes, and short builds waited behind them for a slot. On the
/// same CPUs they now time-slice with them: it fixes the wait, it adds no CPU
/// (`XCL_COMPILE_SLOW_RELEASE`, on by default with the gate; `=0`: off). Logs its settings once.
/// None: off.
fn slow_release() -> Option<SlowRelease> {
    static V: OnceLock<Option<SlowRelease>> = OnceLock::new();
    let v = *V.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_SLOW_RELEASE").map_or(true, |v| v.trim() != "0");
        let num = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default);
        let r = SlowRelease { after: Duration::from_millis(num("XCL_COMPILE_SLOW_MS", 1500)), extra: num("XCL_COMPILE_SLOW_EXTRA", 2) as usize };
        if on {
            crate::xlog_info!(
                "XCL_COMPILE_SLOW_RELEASE: a driver compile past {} ms (XCL_COMPILE_SLOW_MS; a huge one from its start) leaves its compile slot to the next build, {} at once at most (XCL_COMPILE_SLOW_EXTRA) and one per 512 MB free over the reserve; =0: off",
                r.after.as_millis(),
                r.extra
            );
        } else {
            crate::xlog_info!("XCL_COMPILE_SLOW_RELEASE=0: a slow driver compile keeps its compile slot");
        }
        on.then_some(r)
    });
    v.filter(|_| enabled())
}

/// A driver compile on a thread holding a counted place (`driver_phase`): the place's id, since
/// when, whether it is huge, and whether it was counted as slow yet (`count_slow`).
struct InDriver {
    id: u64,
    since: Instant,
    huge: bool,
    noted: bool,
}

/// The driver compiles of counted places running now (`driver_phase`). Its lock is taken alone.
static IN_DRIVER: Mutex<Vec<InDriver>> = Mutex::new(Vec::new());

/// Of `in_driver` at `now`, the compiles that are slow (past `after`, a huge one from its start),
/// and how many of them are newly so (each marked `noted`).
fn count_slow(in_driver: &mut [InDriver], now: Instant, after: Duration) -> (usize, usize) {
    let (mut slow, mut new) = (0, 0);
    for d in in_driver.iter_mut() {
        if d.huge || now.saturating_duration_since(d.since) >= after {
            slow += 1;
            if !d.noted {
                d.noted = true;
                new += 1;
            }
        }
    }
    (slow, new)
}

/// The slots `slow` slow driver compiles lend now: `extra` at most, and one per 512 MB free over
/// the reserve (`avail` None: not known, `extra`).
fn slow_room(slow: usize, extra: usize, avail: Option<u64>, reserve: u64) -> usize {
    let by_ram = avail.map_or(usize::MAX, |free| (free.saturating_sub(reserve) / (512 << 20)) as usize);
    slow.min(extra).min(by_ram)
}

/// `slow_room` now; logs the compiles newly slow at powers of two of their count.
fn slow_now(r: &SlowRelease, avail: Option<u64>, reserve: u64) -> usize {
    static SLOW_SO_FAR: AtomicUsize = AtomicUsize::new(0);
    let (slow, new) = count_slow(&mut IN_DRIVER.lock().unwrap_or_else(|e| e.into_inner()), Instant::now(), r.after);
    let room = slow_room(slow, r.extra, avail, reserve);
    if new > 0 {
        let before = SLOW_SO_FAR.fetch_add(new, Ordering::Relaxed);
        let n = before + new;
        // (a power of two passed)
        if (before + 1..=n).any(usize::is_power_of_two) {
            crate::xlog_info!(
                "XCL_COMPILE_SLOW_RELEASE: a driver compile past {} ms left its slot to the next build ({n} so far, {slow} slow now, {room} slots lent, {} MB free)",
                r.after.as_millis(),
                avail.map_or(0, |free| free >> 20)
            );
        }
    }
    room
}

/// A driver compile on this thread until dropped (`driver_phase`).
#[must_use]
pub(crate) struct DriverPhase(Option<u64>);

/// Before a cold driver compile on a thread holding a counted place (others: nothing): it counts
/// as slow past `XCL_COMPILE_SLOW_MS`, or from now when `huge` (`slow_release`). Takes only its
/// own lock.
pub(crate) fn driver_phase(huge: bool) -> DriverPhase {
    let Holding::Counted(_, id) = HOLDING.get() else { return DriverPhase(None) };
    if slow_release().is_none() {
        return DriverPhase(None);
    }
    IN_DRIVER.lock().unwrap_or_else(|e| e.into_inner()).push(InDriver { id, since: Instant::now(), huge, noted: false });
    DriverPhase(Some(id))
}

impl Drop for DriverPhase {
    fn drop(&mut self) {
        if let Some(id) = self.0 {
            let mut in_driver = IN_DRIVER.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(at) = in_driver.iter().rposition(|d| d.id == id) {
                in_driver.swap_remove(at);
            }
        }
    }
}

/// The slots of used builds now (`grow`; 0: not grown, `cpu_slots`).
static SLOTS_NOW: AtomicUsize = AtomicUsize::new(0);

/// The slots used builds are admitted to now: `cpu_slots`, grown while draws are skipped
/// (`XCL_COMPILE_GROW`). Background builds keep `cpu_slots`.
fn used_slots() -> usize {
    match SLOTS_NOW.load(Ordering::Acquire) {
        0 => cpu_slots(),
        n => n,
    }
}

/// The slots of used builds and the compile CPU set (`compile_cpu_set`) grow by one while draws
/// are skipped, used builds wait for a slot and CPUs are idle, up to `XCL_COMPILE_CPUS_MOST`
/// (default all logical CPUs but 2), and shrink back on busy CPUs, short RAM or no skips
/// (`next_slots`, sampled every 500 ms by `xcl-compile-grow`): the compile threads below the
/// normal priority ran on 3 cores of 6 (6 slots) whatever the CPUs the title left idle
/// (`XCL_COMPILE_GROW`, on by default with the gate and a title; `=0`: fixed, as before). Logs its
/// settings once. The most slots (None: off).
fn grow_most() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    *V.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_GROW").map_or(true, |v| v.trim() != "0");
        let logical = logical_cpus();
        let most = std::env::var("XCL_COMPILE_CPUS_MOST").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(logical.saturating_sub(2)).min(logical);
        if on {
            crate::xlog_info!(
                "XCL_COMPILE_GROW: compile slots and their CPUs grow from {} up to {most} of {logical} (XCL_COMPILE_CPUS_MOST) while draws are skipped, used builds wait for a slot and CPUs are idle; =0: off",
                cpu_slots()
            );
        } else {
            crate::xlog_info!("XCL_COMPILE_GROW=0: the compile slots and their CPUs stay at {}", cpu_slots());
        }
        on.then_some(most)
    })
}

/// What `next_slots` is told, sampled every `GROW_EVERY`.
#[derive(Clone, Copy, Debug)]
struct GrowSample {
    /// logical CPUs idle over the last sample
    idle: f64,
    /// draws or dispatches were skipped in the last 2 s
    skipping: bool,
    /// used builds wait for a slot (held at the gate, or queued with no room: `reserves`)
    demand_waits: bool,
    /// physical memory free (None: not known) and the gate's reserve
    free: Option<u64>,
    reserve: u64,
}

/// `next_slots`'s streaks: samples in a row for a grow, for a shrink, with no skips.
#[derive(Clone, Copy, Debug, Default)]
struct GrowStreak {
    up: u32,
    down: u32,
    quiet: u32,
}

const GROW_EVERY: Duration = Duration::from_millis(500);
/// Samples with no skips before the slots shrink (10 s).
const GROW_QUIET: u32 = 20;

/// The slots of used builds after a sample (`cur` now, `base` = `cpu_slots`, `most` =
/// `XCL_COMPILE_CPUS_MOST`): one more after 2 samples in a row with 2 CPUs idle or more, draws
/// skipped, used builds waiting for a slot and 1 GiB free over the reserve; one fewer after 2
/// samples in a row with less than 1 CPU idle, at once with less than 512 MB free over the
/// reserve, and every sample once no draw was skipped for 10 s; never below `base` or over `most`.
fn next_slots(cur: usize, base: usize, most: usize, s: &GrowSample, g: &mut GrowStreak) -> usize {
    let shrink = cur.saturating_sub(1).max(base);
    g.quiet = if s.skipping { 0 } else { g.quiet.saturating_add(1) };
    if s.free.is_some_and(|free| free < s.reserve + (512 << 20)) || g.quiet >= GROW_QUIET {
        (g.up, g.down) = (0, 0);
        return shrink.min(most.max(base));
    }
    if s.idle < 1.0 {
        g.up = 0;
        g.down += 1;
        if g.down >= 2 {
            g.down = 0;
            return shrink;
        }
        return cur.clamp(base, most.max(base));
    }
    g.down = 0;
    if s.idle >= 2.0 && s.skipping && s.demand_waits && s.free.is_some_and(|free| free > s.reserve + GIB) {
        g.up += 1;
        if g.up >= 2 {
            g.up = 0;
            return (cur + 1).clamp(base, most.max(base));
        }
    } else {
        g.up = 0;
    }
    cur.clamp(base, most.max(base))
}

/// The system's idle, kernel and user time so far (100 ns; kernel includes idle).
fn system_times() -> Option<(u64, u64, u64)> {
    use windows_sys::Win32::Foundation::FILETIME;
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut idle, mut kernel, mut user) = (zero, zero, zero);
    if unsafe { windows_sys::Win32::System::Threading::GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ft = |f: FILETIME| (f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64;
    Some((ft(idle), ft(kernel), ft(user)))
}

/// Starts the sampler of `XCL_COMPILE_GROW` (`xcl-compile-grow`: not a gated thread) once, with
/// the gate on and a title running; `skipped` gives the draws and dispatches skipped so far.
pub(crate) fn start_grow(skipped: fn() -> u64) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    if !title_running() || !enabled() {
        return;
    }
    STARTED.call_once(|| {
        let Some(most) = grow_most() else { return };
        let base = cpu_slots();
        if most <= base {
            return;
        }
        let _ = std::thread::Builder::new().name("xcl-compile-grow".into()).spawn(move || grow(base, most, skipped));
    });
}

/// (`start_grow`) Samples every `GROW_EVERY` and changes the slots of used builds and the compile
/// CPU set by `next_slots`. Takes the gate's lock only to read its counts; places the compile
/// threads again (`place_all`) holding no lock.
fn grow(base: usize, most: usize, skipped: fn() -> u64) {
    let logical = logical_cpus();
    let mut before = system_times();
    // (the draws skipped so far at each of the last 4 samples: 2 s)
    let mut seen = std::collections::VecDeque::from([skipped()]);
    let mut streak = GrowStreak::default();
    static CHANGES: AtomicUsize = AtomicUsize::new(0);
    loop {
        std::thread::sleep(GROW_EVERY);
        let now = system_times();
        let idle = match (before, now) {
            (Some((i0, k0, u0)), Some((i1, k1, u1))) if (k1 + u1) > (k0 + u0) => {
                i1.saturating_sub(i0) as f64 / ((k1 + u1) - (k0 + u0)) as f64 * logical as f64
            }
            _ => 0.0,
        };
        before = now;
        let total = skipped();
        let skipped_2s = total.saturating_sub(*seen.front().unwrap_or(&total));
        seen.push_back(total);
        if seen.len() > 4 {
            seen.pop_front();
        }
        let l = limits();
        let c = *GATE.lock();
        let s = GrowSample {
            idle,
            skipping: skipped_2s > 0,
            demand_waits: c.waiting[Class::Used.index()] > 0 || (l.used_queued > 0 && !reserves(Class::Used, &c, &l)),
            free: l.avail,
            reserve: l.reserve,
        };
        let cur = used_slots();
        let next = next_slots(cur, base, most, &s, &mut streak);
        if next == cur {
            continue;
        }
        SLOTS_NOW.store(next, Ordering::Release);
        let sets = compile_cpu_sets();
        let cpus = |n: usize| sets.at(n).len();
        SET_SLOTS.store(next, Ordering::Release);
        place_all();
        // (room for more: builds held at the gate and workers idle with a build look again)
        GATE.changed.notify_all();
        if next > cur {
            if let Some(f) = ON_RELEASE.get() {
                f();
            }
        }
        let n = CHANGES.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            crate::xlog_info!(
                "XCL_COMPILE_GROW: compile slots {cur} -> {next}, CPUs {} -> {} (idle {idle:.1} of {logical}, {skipped_2s} draws and dispatches skipped in 2 s, {} used builds queued, {} MB free)",
                cpus(cur),
                cpus(next),
                l.used_queued,
                l.avail.map_or(0, |free| free >> 20)
            );
        }
    }
}

/// Pipeline workers take a build from the build queue only with a place at the gate for it
/// (`reserve_place`), instead of taking it and waiting here with it: 5 of the 11 normal workers were
/// held at the gate with a build each, a pipeline drawn now waited behind them in no order (one
/// for 74 s), and a held build kept its worker whether or not it was still drawn
/// (`XCL_PSO_TAKE_AT_GATE`, on by default with the gate; `=0`: as before). Logs its setting once.
pub(crate) fn take_at_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var("XCL_PSO_TAKE_AT_GATE").map_or(true, |v| v.trim() != "0");
        if on {
            crate::xlog_info!("XCL_PSO_TAKE_AT_GATE: pipeline workers take a build only when the compile gate has room for it; =0: off");
        } else {
            crate::xlog_info!("XCL_PSO_TAKE_AT_GATE=0: pipeline workers take a build and wait at the compile gate with it");
        }
        on
    });
    on && enabled()
}

/// Builds of the build queue's `BoundSoon` and `Foreground` bands queued now (not stale, not
/// taken), kept by the queue (`BuildQueue::with_used_count`): with `take_at_gate` they wait
/// there, not here, and keep background builds back as held ones do (`background_room`).
pub(crate) static USED_QUEUED: AtomicUsize = AtomicUsize::new(0);

/// Called when a counted place goes back (`Gate::release`): wakes a worker idle in the build
/// queue with a build it could not take a place for (`reserve_place`). Set once
/// (`pso_async::start_normal_workers`); it may take no lock (`Gate::release` runs under the
/// huge-compile slots' lock through `suspend`).
static ON_RELEASE: OnceLock<fn()> = OnceLock::new();

pub(crate) fn on_release(f: fn()) {
    let _ = ON_RELEASE.set(f);
}

/// Whether a build of `class` gets a place at take (`reserve_place`): a wanted one always; a used one
/// when `admits` lets it in with no used build held here (those were first).
fn reserves(class: Class, c: &Counts, l: &Limits) -> bool {
    class == Class::Wanted || (c.waiting[class.index()] == 0 && admits(class, c, l))
}

/// Places taken at take so far (`reserve_place`), and the looks of idle workers that found no room
/// for the build at the head of the queue (each idle worker looks every 50 ms meanwhile).
static RESERVED: AtomicUsize = AtomicUsize::new(0);
static RESERVE_REFUSED: AtomicUsize = AtomicUsize::new(0);

/// A place at the gate for the build a worker is about to take from the build queue
/// (`take_at_gate`), counted as `class` from now on: the build's `admit` lets it through. None
/// while the gate has no room for it (`reserves`): the build stays queued. Let through uncounted
/// on a thread that is not a gated compile thread, on one holding a place already, and with the
/// gate off. Called under the build queue's lock (lock order: the queue's, then the gate's).
pub(crate) fn reserve_place(class: Class) -> Option<Ticket> {
    if HOLDING.get() != Holding::Nothing || !gated_thread(std::thread::current().name()) || !enabled() {
        return Some(Ticket::through());
    }
    let l = limits();
    let mut c = GATE.lock();
    if !reserves(class, &c, &l) {
        drop(c);
        RESERVE_REFUSED.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    c.running[class.index()] += 1;
    let shot = *c;
    drop(c);
    HOLDING.set(Holding::Counted(class, next_id()));
    let n = RESERVED.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        crate::xlog_info!(
            "XCL_PSO_TAKE_AT_GATE: {n} builds taken with a place at the compile gate so far, {} looks found no room for the next one; running wanted/used/background {:?}, waiting at the gate {:?}, {} used builds queued, {} MB of RAM free",
            RESERVE_REFUSED.load(Ordering::Relaxed),
            shot.running,
            shot.waiting,
            l.used_queued,
            l.avail.map_or(0, |free| free >> 20)
        );
    }
    Some(Ticket { class: Some(class), before: Some(Holding::Nothing), held: None, nudge: true })
}

/// A worker of the reserved wanted lane (`wanted_lane`) has started or built (`note_lane`).
static LANE: AtomicBool = AtomicBool::new(false);

/// The calling thread is a wanted-lane worker: used builds may be held from now on (`held_used`).
/// Logs it once.
fn note_lane() {
    if !LANE.load(Ordering::Acquire) && !LANE.swap(true, Ordering::AcqRel) {
        crate::xlog_info!("XCL_COMPILE_GATE: builds a title thread waits for have workers of their own (xcl-pso-w*): used builds over the floor now wait for RAM and CPU slots");
    }
}

/// Whether used builds may be held at the gate: only once a wanted-lane worker was seen
/// (`note_lane`). The normal workers take wanted builds from the queue too, and one held with a
/// used build is one fewer to take them: with RAM short 9 of 11 were held, and a build a title
/// thread came to wait for waited for one of the 2 running to end. Without the lane
/// (`XCL_PSO_WANTED_WORKERS=0`, or not built in) used builds are not held, as before the gate
/// (`XCL_COMPILE_GATE_WAITS_LANE`, on by default; `=0`: held from the start). Logs its setting once.
fn held_used() -> bool {
    static WAITS: OnceLock<bool> = OnceLock::new();
    let waits = *WAITS.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_GATE_WAITS_LANE").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_COMPILE_GATE_WAITS_LANE{}: used builds are held at the compile gate {}",
            if on { "" } else { "=0" },
            if on { "only once the wanted lane (xcl-pso-w*) runs" } else { "from the start" }
        );
        on
    });
    !waits || LANE.load(Ordering::Acquire)
}

/// A thread that goes through the gate: XCL's pipeline build threads, but not the reserved lane
/// of builds a title thread waits for (`xcl-pso-w<k>`), whose builds are never held.
pub(crate) fn gated_thread(name: Option<&str>) -> bool {
    name.is_some_and(|n| n.starts_with("xcl-pso") && !wanted_lane(n))
}

/// `xcl-pso-w<k>`, and the lane's helpers `xcl-pso-wh<k>` (not `xcl-pso-whole`).
fn wanted_lane(name: &str) -> bool {
    name.strip_prefix("xcl-pso-w").map(|k| k.strip_prefix('h').unwrap_or(k)).is_some_and(|k| k.starts_with(|c: char| c.is_ascii_digit()))
}

struct Gate {
    counts: Mutex<Counts>,
    changed: Condvar,
}

static GATE: Gate = Gate { counts: Mutex::new(Counts::new()), changed: Condvar::new() };

impl Gate {
    fn lock(&self) -> std::sync::MutexGuard<'_, Counts> {
        self.counts.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A counted place goes back; `nudge`: a worker idle in the build queue looks again
    /// (`ON_RELEASE`; not for a place reserved and never used, or idle workers would wake each
    /// other for good with the queue empty).
    fn release(&self, class: Class, nudge: bool) {
        let mut c = self.lock();
        c.running[class.index()] = c.running[class.index()].saturating_sub(1);
        drop(c);
        self.changed.notify_all();
        if nudge {
            #[cfg(test)]
            NUDGES.set(NUDGES.get() + 1);
            if let Some(f) = ON_RELEASE.get() {
                f();
            }
        }
    }
}

/// Wakes so far (`wake`): a build held at the gate that read its class before the last one looks
/// again at once instead of waiting.
static WAKES: AtomicU64 = AtomicU64::new(0);

/// A build's class may have changed (a title thread came to wait for it, or stopped): the builds
/// held at the gate and at the driver-compile count look at it again now, not on their next 50 ms
/// look – with the frame's wait budget a title thread waits a few ms for a build, so a held one
/// was never seen as wanted. Takes the gates' locks: never call it holding either.
pub(crate) fn wake() {
    WAKES.fetch_add(1, Ordering::AcqRel);
    // (through each lock: a build that read its class before the wake is either not yet asleep,
    // and sees `WAKES` changed, or asleep and told)
    drop(GATE.lock());
    GATE.changed.notify_all();
    drop(DRIVER.running.lock().unwrap_or_else(|e| e.into_inner()));
    DRIVER.changed.notify_all();
}

/// The admitted builds and those held now.
#[cfg(test)]
fn snapshot() -> Counts {
    *GATE.lock()
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Holding {
    Nothing,
    /// this thread runs a build the gate admitted (counted as that class), its place's id
    /// (`next_id`: `driver_phase`)
    Counted(Class, u64),
    /// this thread works for a build admitted (or let through) elsewhere: a piece helper
    Under,
}

thread_local! {
    /// what this thread holds of the gate: a build it starts meanwhile (or a piece of one) is not
    /// admitted again, or a build would wait for its own slot
    static HOLDING: Cell<Holding> = const { Cell::new(Holding::Nothing) };
}

#[cfg(test)]
thread_local! {
    /// releases on this thread that woke the build queue (`Gate::release`)
    static NUDGES: Cell<u64> = const { Cell::new(0) };
}

/// A build's place at the gate until dropped (`admit`).
#[must_use]
pub(crate) struct Ticket {
    /// the class it is counted as (None: let through, not counted)
    class: Option<Class>,
    /// what this thread held before (None: unchanged)
    before: Option<Holding>,
    /// how long it was held at the gate (None: not at all)
    held: Option<Duration>,
    /// its release wakes a worker idle in the build queue (`Gate::release`)
    nudge: bool,
}

impl Ticket {
    /// Let through, not counted.
    pub(crate) const fn through() -> Self {
        Self { class: None, before: None, held: None, nudge: false }
    }

    /// A place reserved (`reserve_place`) and not used: given back without waking a worker.
    pub(crate) fn unused(mut self) {
        self.nudge = false;
    }

    /// How long the build was held at the gate (None: it went at once).
    pub(crate) fn held(&self) -> Option<Duration> {
        self.held
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        if let Some(class) = self.class {
            GATE.release(class, self.nudge);
        }
        if let Some(before) = self.before {
            HOLDING.set(before);
        }
    }
}

/// The build this thread starts goes when the gate admits it as `class()` (asked again every
/// 50 ms while it waits, and at once on a `wake`); `waiting` is called once if it has to wait;
/// `drawn` says for the log of held builds whether the title draws without it now (`note_held`).
/// Let through at once when the gate is off, on a thread that is not a gated compile thread (a
/// title thread is never held here), and on a thread already holding a place (`HOLDING`).
pub(crate) fn admit(class: impl Fn() -> Class, drawn: impl Fn() -> bool, waiting: impl FnOnce()) -> Ticket {
    let me = std::thread::current();
    if HOLDING.get() != Holding::Nothing || !gated_thread(me.name()) || !enabled() {
        if me.name().is_some_and(wanted_lane) {
            note_lane();
        }
        return Ticket::through();
    }
    let mut waiting = Some(waiting);
    let mut seen = WAKES.load(Ordering::Acquire);
    let mut now = class();
    let mut held_as: Option<Class> = None;
    let mut since: Option<Instant> = None;
    loop {
        // (outside the gate's lock: the memory query)
        let l = limits();
        let mut c = GATE.lock();
        if let Some(was) = held_as.take() {
            c.waiting[was.index()] = c.waiting[was.index()].saturating_sub(1);
        }
        if admits(now, &c, &l) {
            c.running[now.index()] += 1;
            let shot = *c;
            drop(c);
            let held = since.map(|t| t.elapsed());
            if let Some(held) = held {
                // (a build let in may leave room for a background one held behind it)
                GATE.changed.notify_all();
                note_held(now, drawn(), held, &shot, &l);
            }
            HOLDING.set(Holding::Counted(now, next_id()));
            return Ticket { class: Some(now), before: Some(Holding::Nothing), held, nudge: true };
        }
        c.waiting[now.index()] += 1;
        held_as = Some(now);
        if since.is_none() {
            since = Some(Instant::now());
            if let Some(w) = waiting.take() {
                // (not under the gate's lock)
                drop(c);
                w();
                c = GATE.lock();
            }
        }
        // (a wake since its class was read: looked at again at once, `wake`)
        if WAKES.load(Ordering::Acquire) == seen {
            drop(GATE.changed.wait_timeout(c, LOOK).unwrap_or_else(|e| e.into_inner()));
        } else {
            drop(c);
        }
        seen = WAKES.load(Ordering::Acquire);
        now = class();
    }
}

/// While it lives, this thread's admitted build (if any) is not counted: it waits for a huge
/// driver-compile slot (`real::big_compile_turn`), holding no CPU, and the builds behind it go
/// meanwhile. Counted again when dropped, without waiting: it holds that slot by then.
pub(crate) struct Suspended(Option<Class>);

pub(crate) fn suspend() -> Suspended {
    match HOLDING.get() {
        Holding::Counted(class, _) => {
            GATE.release(class, true);
            Suspended(Some(class))
        }
        _ => Suspended(None),
    }
}

impl Drop for Suspended {
    fn drop(&mut self) {
        if let Some(class) = self.0 {
            GATE.lock().running[class.index()] += 1;
        }
    }
}

/// This thread works for a build admitted elsewhere (a helper building its pieces) until the
/// ticket returned is dropped: nothing it builds meanwhile is admitted again.
pub(crate) fn work_under() -> Ticket {
    let before = HOLDING.replace(Holding::Under);
    Ticket { class: None, before: Some(before), held: None, nudge: false }
}

/// Builds held at the gate so far and their time held, and those of them the title drew without
/// when let in (`drawn`), logged at powers of two.
fn note_held(class: Class, drawn: bool, held: Duration, c: &Counts, l: &Limits) {
    static HELD: AtomicUsize = AtomicUsize::new(0);
    static HELD_MS: AtomicU64 = AtomicU64::new(0);
    static HELD_DRAWN: AtomicUsize = AtomicUsize::new(0);
    let n = HELD.fetch_add(1, Ordering::Relaxed) + 1;
    let ms = HELD_MS.fetch_add(held.as_millis() as u64, Ordering::Relaxed) + held.as_millis() as u64;
    let drawn_n = HELD_DRAWN.fetch_add(drawn as usize, Ordering::Relaxed) + drawn as usize;
    if n.is_power_of_two() {
        crate::xlog_info!(
            "XCL_COMPILE_GATE: {n} builds held at the compile gate so far ({drawn_n} drawn without when let in), {} s in all (this one {class:?}{}, {} ms), {} taken with a place reserved at take; running wanted/used/background {:?}, waiting at the gate {:?}, {} MB of RAM free",
            ms / 1000,
            if drawn { ", drawn without" } else { "" },
            held.as_millis(),
            RESERVED.load(Ordering::Relaxed),
            c.running,
            c.waiting,
            l.avail.map_or(0, |free| free >> 20)
        );
    }
}

/// Work ahead of any use (the build queue's `Speculative` and `Preload` bands, the backlog's
/// translations and builds ahead, piece width) follows the gate (`background_open`) while a title
/// runs (`XCL_QUEUE_BG_THROTTLE`, on by default with the gate; `=0`: by commit, as before). Logs its
/// setting once.
pub(crate) fn throttles() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = std::env::var("XCL_QUEUE_BG_THROTTLE").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_QUEUE_BG_THROTTLE{}: preload and ahead work {} the compile gate's background room",
            if on { "" } else { "=0" },
            if on { "waits for" } else { "does not wait for" }
        );
        on
    });
    on && title_running() && enabled()
}

/// A background build may start now (`background_room`).
pub(crate) fn background_open() -> bool {
    let l = limits();
    background_room(&GATE.lock(), &l) > 0
}

/// Driver compiles at once on gated compile threads (`driver_turn`): `XCL_DRIVER_AT_ONCE`,
/// default the slots of used builds now (`used_slots`) and the slots slow compiles may lend
/// (`XCL_COMPILE_SLOW_EXTRA`); 0: not counted. Logs its setting once.
fn driver_at_once() -> Option<usize> {
    static V: OnceLock<Option<usize>> = OnceLock::new();
    let set = *V.get_or_init(|| {
        let set = std::env::var("XCL_DRIVER_AT_ONCE").ok().and_then(|v| v.trim().parse::<usize>().ok());
        match set {
            Some(0) => crate::xlog_info!("XCL_DRIVER_AT_ONCE=0: driver compiles on the pipeline workers are not counted"),
            _ => crate::xlog_info!(
                "XCL_DRIVER_AT_ONCE: {} driver compiles at once on the pipeline workers{}, {DRIVER_WANTED_EXTRA} more for builds a title thread waits for; =0: not counted",
                set.unwrap_or_else(|| cpu_slots() + slow_release().map_or(0, |r| r.extra)),
                if set.is_some() { "" } else { " (the compile slots now, XCL_COMPILE_GROW, and XCL_COMPILE_SLOW_EXTRA more)" }
            ),
        }
        set
    });
    match set {
        Some(0) => None,
        Some(n) => Some(n),
        // (the slots now: grown ones too, `XCL_COMPILE_GROW`, or the driver count would be the
        // next cap)
        None => Some(used_slots() + slow_release().map_or(0, |r| r.extra)),
    }
}

/// Driver compiles that only a build a title thread waits for may take, over `driver_at_once`.
const DRIVER_WANTED_EXTRA: usize = 2;

/// Whether one more driver compile goes with `running` going on (`most`: `driver_at_once`).
fn driver_admits(running: usize, wanted: bool, most: usize) -> bool {
    running < most + if wanted { DRIVER_WANTED_EXTRA } else { 0 }
}

struct DriverGate {
    running: Mutex<usize>,
    changed: Condvar,
}

static DRIVER: DriverGate = DriverGate { running: Mutex::new(0), changed: Condvar::new() };

thread_local! {
    /// this thread holds a driver compile's place (`driver_turn`): one it starts inside it goes
    static DRIVER_HELD: Cell<bool> = const { Cell::new(false) };
}

/// A driver compile's place until dropped (`driver_turn`).
#[must_use]
pub(crate) struct DriverSlot(bool);

impl Drop for DriverSlot {
    fn drop(&mut self) {
        if self.0 {
            DRIVER_HELD.set(false);
            *DRIVER.running.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
            DRIVER.changed.notify_one();
        }
    }
}

/// Before a driver compile on a gated compile thread: its turn among `driver_at_once` (2 more
/// while `wanted()`, asked again every 50 ms and at once on a `wake`). NVIDIA's compiler ran 15 - 16 slow compiles at once
/// below the huge-compile size, which nothing counted. Title threads, the wanted lane and a thread
/// already in a driver compile go at once; `waiting()` runs once if it waits and its result is
/// kept until then (a stall span). Lock order: the huge-compile slots (`real::big_compile_turn`),
/// then this.
pub(crate) fn driver_turn<G>(wanted: impl Fn() -> bool, waiting: impl FnOnce() -> G) -> DriverSlot {
    if DRIVER_HELD.get() || !gated_thread(std::thread::current().name()) {
        return DriverSlot(false);
    }
    let Some(most) = driver_at_once() else { return DriverSlot(false) };
    let mut waiting = Some(waiting);
    let mut held = None;
    let mut running = DRIVER.running.lock().unwrap_or_else(|e| e.into_inner());
    while !driver_admits(*running, wanted(), most) {
        if let Some(w) = waiting.take() {
            drop(running);
            held = Some(w());
            running = DRIVER.running.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        running = DRIVER.changed.wait_timeout(running, LOOK).unwrap_or_else(|e| e.into_inner()).0;
    }
    *running += 1;
    drop(running);
    drop(held);
    DRIVER_HELD.set(true);
    DriverSlot(true)
}

/// Compile threads below the normal priority run only on the last `cpu_slots` logical CPUs
/// (`compile_cpu_set`, whole cores) and anywhere once raised to it (`place`): the title's render
/// threads keep the others, even when the balance-set manager boosts a starved compile thread
/// (`XCL_COMPILE_CPUSETS`, on by default; `=0`: anywhere, as before). Logs its setting once.
fn cpu_sets_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_CPUSETS").map_or(true, |v| v.trim() != "0");
        if on {
            crate::xlog_info!("XCL_COMPILE_CPUSETS: compile threads below the normal priority run on {} of {} logical CPUs; =0: on any", compile_cpu_set().len(), logical_cpus());
        } else {
            crate::xlog_info!("XCL_COMPILE_CPUSETS=0: compile threads run on any CPU");
        }
        on
    })
}

/// A logical CPU of the system's CPU sets.
#[derive(Clone, Copy, Debug)]
struct CpuSet {
    id: u32,
    group: u16,
    core: u8,
    logical: u8,
}

/// The CPU set ids of the last cores holding `slots` logical CPUs (whole cores: SMT siblings go
/// together), none when that would be all of them.
fn pick_cpu_sets(cpus: &[CpuSet], slots: usize) -> Vec<u32> {
    let mut cpus = cpus.to_vec();
    cpus.sort_by_key(|c| (c.group, c.logical));
    let mut picked: Vec<u32> = Vec::new();
    let mut cores: Vec<(u16, u8)> = Vec::new();
    for c in cpus.iter().rev() {
        if !cores.contains(&(c.group, c.core)) {
            if picked.len() >= slots {
                break;
            }
            cores.push((c.group, c.core));
            picked.extend(cpus.iter().filter(|o| (o.group, o.core) == (c.group, c.core)).map(|o| o.id));
        }
    }
    if picked.len() >= cpus.len() {
        return Vec::new();
    }
    picked.sort_unstable();
    picked
}

/// The compile CPU sets for each count of slots from `cpu_slots` up to the most they grow to
/// (`grow_most`), whole cores each (`pick_cpu_sets`).
struct CpuSets {
    base: usize,
    sets: Vec<Vec<u32>>,
}

impl CpuSets {
    fn of(cpus: &[CpuSet], base: usize, most: usize) -> Self {
        Self { base, sets: (base..=most.max(base)).map(|n| pick_cpu_sets(cpus, n)).collect() }
    }

    /// The set for `slots` slots (the nearest there is).
    fn at(&self, slots: usize) -> &[u32] {
        let k = slots.saturating_sub(self.base).min(self.sets.len().saturating_sub(1));
        self.sets.get(k).map_or(&[], |s| s.as_slice())
    }
}

/// The slots the compile CPU set is for now (`grow`; 0: `CpuSets::base`).
static SET_SLOTS: AtomicUsize = AtomicUsize::new(0);

/// The CPU sets of compile threads below the normal priority now (`compile_cpu_sets` for
/// `SET_SLOTS`; empty: not known, or all of them).
fn compile_cpu_set() -> &'static [u32] {
    let sets = compile_cpu_sets();
    sets.at(match SET_SLOTS.load(Ordering::Acquire) {
        0 => sets.base,
        n => n,
    })
}

/// `CpuSets` of this process's CPU sets, from `cpu_slots` up to all logical CPUs.
fn compile_cpu_sets() -> &'static CpuSets {
    static SETS: OnceLock<CpuSets> = OnceLock::new();
    SETS.get_or_init(|| CpuSets::of(&system_cpu_sets(), cpu_slots(), logical_cpus()))
}

/// This process's CPU sets (empty: not known).
fn system_cpu_sets() -> Vec<CpuSet> {
    use windows_sys::Win32::System::SystemInformation::{CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut len = 0u32;
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut len, GetCurrentProcess(), 0) };
    if len == 0 {
        return Vec::new();
    }
    // (u64s: the records' alignment)
    let mut buf = vec![0u64; (len as usize).div_ceil(8)];
    if unsafe { GetSystemCpuSetInformation(buf.as_mut_ptr().cast(), len, &mut len, GetCurrentProcess(), 0) } == 0 {
        return Vec::new();
    }
    let bytes = buf.as_ptr().cast::<u8>();
    let mut cpus = Vec::new();
    let mut at = 0usize;
    while at + std::mem::size_of::<SYSTEM_CPU_SET_INFORMATION>() <= len as usize {
        let info = unsafe { &*bytes.add(at).cast::<SYSTEM_CPU_SET_INFORMATION>() };
        if info.Size == 0 {
            break;
        }
        if info.Type == CpuSetInformation {
            let c = unsafe { info.Anonymous.CpuSet };
            cpus.push(CpuSet { id: c.Id, group: c.Group, core: c.CoreIndex, logical: c.LogicalProcessorIndex });
        }
        at += info.Size as usize;
    }
    cpus
}

/// Compile threads that `place` moves (`join_compile_threads`): their ids.
static COMPILE_THREADS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

/// This thread's entry in `COMPILE_THREADS` (its id; 0: none), taken out when it ends.
struct Joined(Cell<u32>);

impl Drop for Joined {
    fn drop(&mut self) {
        let me = self.0.get();
        if me != 0 {
            COMPILE_THREADS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&t| t != me);
        }
    }
}

thread_local! {
    static JOINED: Joined = const { Joined(Cell::new(0)) };
}

/// The calling thread is a compile thread (a DXC or pipeline worker, a piece helper): from now on
/// it is placed by its priority (`place`), now too. The reserved wanted lane (`xcl-pso-w<k>`) is
/// not.
pub(crate) fn join_compile_threads() {
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    if std::thread::current().name().is_some_and(wanted_lane) {
        note_lane();
        return;
    }
    let me = unsafe { GetCurrentThreadId() };
    let new = JOINED.with(|j| j.0.replace(me) == 0);
    if new {
        COMPILE_THREADS.lock().unwrap_or_else(|e| e.into_inner()).push(me);
    }
    place_own();
}

/// The calling compile thread is placed by the priority it has now (nothing on another thread).
/// A raise or lower on another thread (`dxc::set_thread_priority`, which places it too) between
/// reading the priority and placing it is not undone: placed again by the new one (`settle`).
pub(crate) fn place_own() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    if JOINED.with(|j| j.0.get()) == 0 {
        return;
    }
    let h = unsafe { GetCurrentThread() };
    settle(|| unsafe { GetThreadPriority(h) }, |priority| unsafe { place(h, priority) });
}

/// Times `settle` places a thread at most: a priority changed this often meanwhile is placed
/// again by whoever changed it.
const SETTLE_TRIES: usize = 4;

/// Places (`put`) by the priority `read` gives, then reads it again and places again while it
/// changed meanwhile (at most `SETTLE_TRIES` places): a concurrent raise placed before this
/// thread's place is not undone by it.
fn settle(mut read: impl FnMut() -> i32, mut put: impl FnMut(i32)) {
    let mut priority = read();
    for _ in 0..SETTLE_TRIES {
        put(priority);
        let now = read();
        if now == priority {
            return;
        }
        priority = now;
    }
}

/// Compile thread `thread` (an id; nothing for another thread) was set to `priority`: placed by
/// the priority it has (`place_by_own`).
pub(crate) fn place_thread(thread: u32, priority: i32) {
    if !COMPILE_THREADS.lock().unwrap_or_else(|e| e.into_inner()).contains(&thread) {
        return;
    }
    place_by_own(thread, priority);
}

/// Places compile thread `thread` by the priority it has when placed, read again while it changes
/// (`settle`; `given` if it cannot be read): a thread raised to normal meanwhile (a title thread
/// came to wait for its build) is not confined again by a regrow or a stale caller.
fn place_by_own(thread: u32, given: i32) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetThreadPriority, OpenThread, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_INFORMATION, THREAD_SET_LIMITED_INFORMATION};
    unsafe {
        let h = OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_SET_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if !h.is_null() {
            // (THREAD_PRIORITY_ERROR_RETURN is i32::MAX)
            settle(|| Some(GetThreadPriority(h)).filter(|&p| p != i32::MAX).unwrap_or(given), |priority| place(h, priority));
            CloseHandle(h);
        }
    }
}

/// Every compile thread placed again by its own priority (`grow`: the compile CPU set changed).
/// The list is copied first: no lock is held while placing.
fn place_all() {
    use windows_sys::Win32::System::Threading::THREAD_PRIORITY_NORMAL;
    let threads = COMPILE_THREADS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for thread in threads {
        place_by_own(thread, THREAD_PRIORITY_NORMAL);
    }
}

/// Compile threads below the normal priority have a low memory priority (`place`): under memory
/// pressure their pages are taken before the title's (`XCL_COMPILE_MEMPRIO`, on by default; `=0`:
/// normal, as before). Logs its setting once.
fn memory_priority_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_COMPILE_MEMPRIO").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "XCL_COMPILE_MEMPRIO{}: compile threads below the normal priority have {} memory priority",
            if on { "" } else { "=0" },
            if on { "a low" } else { "the normal" }
        );
        on
    })
}

/// Thread `h` below the normal priority runs on the compile CPU set, at a low memory priority; at
/// it or above, anywhere at the normal memory priority.
unsafe fn place(h: windows_sys::Win32::Foundation::HANDLE, priority: i32) {
    use windows_sys::Win32::System::Threading::{
        SetThreadInformation, SetThreadSelectedCpuSets, ThreadMemoryPriority, MEMORY_PRIORITY_INFORMATION, MEMORY_PRIORITY_LOW,
        MEMORY_PRIORITY_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    let below = priority < THREAD_PRIORITY_NORMAL;
    if memory_priority_on() {
        let info = MEMORY_PRIORITY_INFORMATION { MemoryPriority: if below { MEMORY_PRIORITY_LOW } else { MEMORY_PRIORITY_NORMAL } };
        SetThreadInformation(h, ThreadMemoryPriority, (&info as *const MEMORY_PRIORITY_INFORMATION).cast(), std::mem::size_of::<MEMORY_PRIORITY_INFORMATION>() as u32);
    }
    // (no set at all, or none for the slots grown to: all CPUs, `grow`)
    if cpu_sets_on() && !compile_cpu_sets().at(compile_cpu_sets().base).is_empty() {
        let set = compile_cpu_set();
        if below && !set.is_empty() {
            SetThreadSelectedCpuSets(h, set.as_ptr(), set.len() as u32);
        } else {
            SetThreadSelectedCpuSets(h, std::ptr::null(), 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(avail: Option<u64>) -> Limits {
        Limits { cpu_slots: 6, used_slots: 6, used_floor: 2, avail, reserve: 4 * GIB, lane: true, used_queued: 0, slow: 0 }
    }

    fn counts(running: [usize; 3], waiting: [usize; 3]) -> Counts {
        Counts { running, waiting }
    }

    #[test]
    fn the_cpu_slots_leave_half_the_cpus_and_at_least_four_to_the_title() {
        assert_eq!(cpu_slots_of(12), 6);
        assert_eq!(cpu_slots_of(16), 8);
        assert_eq!(cpu_slots_of(8), 4);
        assert_eq!(cpu_slots_of(6), 2);
        assert_eq!(cpu_slots_of(4), 2);
        assert_eq!(cpu_slots_of(1), 2);
        assert_eq!(cpu_slots_of(32), 16);
    }

    #[test]
    fn wanted_builds_always_go() {
        let full = counts([9, 9, 9], [0, 5, 5]);
        assert!(admits(Class::Wanted, &full, &limits(Some(0))));
        assert!(admits(Class::Wanted, &full, &limits(None)));
    }

    #[test]
    fn two_used_builds_go_whatever_the_ram() {
        // (own10: about 1 GB free for minutes; the floor keeps late pipelines moving)
        let l = limits(Some(GIB));
        assert!(admits(Class::Used, &counts([0, 0, 0], [0; 3]), &l));
        assert!(admits(Class::Used, &counts([3, 1, 2], [0; 3]), &l));
        assert!(!admits(Class::Used, &counts([0, 2, 0], [0; 3]), &l));
        // (with the CPUs all busy too)
        assert!(admits(Class::Used, &counts([5, 1, 0], [0; 3]), &l));
    }

    #[test]
    fn used_builds_are_not_held_until_the_wanted_lane_runs() {
        // (no worker of its own for wanted builds: a normal worker held with a used build could
        // not take one)
        let no_lane = Limits { lane: false, ..limits(Some(GIB)) };
        assert!(admits(Class::Used, &counts([0, 9, 0], [0; 3]), &no_lane));
        // background builds keep their rules
        assert_eq!(background_room(&counts([0; 3], [0; 3]), &no_lane), 0);
        assert!(!admits(Class::Background, &counts([0; 3], [0; 3]), &no_lane));
        // with it: the floor
        assert!(!admits(Class::Used, &counts([0, 9, 0], [0; 3]), &limits(Some(GIB))));
    }

    #[test]
    fn more_used_builds_go_up_to_the_cpu_slots_while_ram_is_free() {
        let plenty = limits(Some(12 * GIB));
        assert!(admits(Class::Used, &counts([0, 5, 0], [0; 3]), &plenty));
        assert!(!admits(Class::Used, &counts([0, 6, 0], [0; 3]), &plenty));
        assert!(!admits(Class::Used, &counts([2, 3, 1], [0; 3]), &plenty));
        // just at the reserve: not over it
        assert!(!admits(Class::Used, &counts([0, 3, 0], [0; 3]), &limits(Some(4 * GIB))));
        // not known: the CPU slots alone
        assert!(admits(Class::Used, &counts([0, 5, 0], [0; 3]), &limits(None)));
    }

    #[test]
    fn background_builds_wait_for_anything_else_waiting() {
        let plenty = limits(Some(16 * GIB));
        assert_eq!(background_room(&counts([0; 3], [0; 3]), &plenty), 2);
        assert_eq!(background_room(&counts([0; 3], [0, 1, 0]), &plenty), 0);
        assert_eq!(background_room(&counts([0; 3], [1, 0, 0]), &plenty), 0);
        // (other background builds waiting do not close it)
        assert_eq!(background_room(&counts([0; 3], [0, 0, 3]), &plenty), 2);
    }

    #[test]
    fn background_builds_leave_two_cpu_slots_spare() {
        let plenty = limits(Some(16 * GIB));
        // total + 2 <= 6 before one more goes
        assert_eq!(background_room(&counts([0, 4, 0], [0; 3]), &plenty), 1);
        assert!(admits(Class::Background, &counts([0, 4, 0], [0; 3]), &plenty));
        assert!(!admits(Class::Background, &counts([0, 5, 0], [0; 3]), &plenty));
        assert!(!admits(Class::Background, &counts([1, 3, 1], [0; 3]), &plenty));
    }

    #[test]
    fn background_builds_take_one_gib_each_over_the_reserve_two_at_most() {
        let c = counts([0; 3], [0; 3]);
        assert_eq!(background_room(&c, &limits(Some(GIB))), 0);
        assert_eq!(background_room(&c, &limits(Some(4 * GIB))), 0);
        assert_eq!(background_room(&c, &limits(Some(5 * GIB))), 1);
        assert_eq!(background_room(&c, &limits(Some(64 * GIB))), 2);
        assert_eq!(background_room(&counts([0, 0, 1], [0; 3]), &limits(Some(5 * GIB))), 0);
        assert_eq!(background_room(&counts([0, 0, 1], [0; 3]), &limits(Some(64 * GIB))), 1);
        assert_eq!(background_room(&counts([0, 0, 2], [0; 3]), &limits(Some(64 * GIB))), 0);
        // not known: the cap
        assert_eq!(background_room(&c, &limits(None)), 2);
    }

    #[test]
    fn reserve_used_follows_admits() {
        let plenty = limits(Some(12 * GIB));
        // a wanted build always has a place
        assert!(reserves(Class::Wanted, &counts([0, 9, 0], [0, 3, 0]), &limits(Some(0))));
        // a used one as `admits` says
        for (c, l) in [
            (counts([0, 5, 0], [0; 3]), plenty),
            (counts([0, 6, 0], [0; 3]), plenty),
            (counts([0, 1, 0], [0; 3]), limits(Some(GIB))),
            (counts([0, 3, 0], [0; 3]), limits(Some(GIB))),
        ] {
            assert_eq!(reserves(Class::Used, &c, &l), admits(Class::Used, &c, &l), "{c:?}");
        }
        // but not past a used build held at the gate: that one goes first
        assert!(admits(Class::Used, &counts([0, 2, 0], [0, 1, 0]), &plenty));
        assert!(!reserves(Class::Used, &counts([0, 2, 0], [0, 1, 0]), &plenty));
    }

    #[test]
    fn background_room_is_closed_while_used_jobs_are_queued_and_slots_are_full() {
        let plenty = limits(Some(16 * GIB));
        // two slots free: a background build would take one of them ahead of a used build
        // queued for it (the one held at the gate before it was let in)
        assert_eq!(background_room(&counts([0, 2, 0], [0; 3]), &plenty), 2);
        assert_eq!(background_room(&counts([0, 2, 0], [0; 3]), &Limits { used_queued: 1, ..plenty }), 0);
        assert!(!admits(Class::Background, &counts([0, 2, 0], [0; 3]), &Limits { used_queued: 1, ..plenty }));
        // slots full: none either way
        assert_eq!(background_room(&counts([0, 6, 0], [0; 3]), &Limits { used_queued: 1, ..plenty }), 0);
        assert_eq!(background_room(&counts([0, 6, 0], [0; 3]), &plenty), 0);
    }

    #[test]
    fn an_unused_reservation_wakes_no_worker() {
        std::thread::Builder::new()
            .name("xcl-pso-test-reserve".into())
            .spawn(|| {
                if !enabled() {
                    return;
                }
                let before = NUDGES.get();
                let ticket = reserve_place(Class::Wanted).expect("a wanted build always has a place");
                assert!(matches!(HOLDING.get(), Holding::Counted(Class::Wanted, _)));
                // (its build is let through)
                assert!(admit(|| Class::Used, || false, || panic!("reserved: not held")).class.is_none());
                ticket.unused();
                assert_eq!(HOLDING.get(), Holding::Nothing);
                assert_eq!(NUDGES.get(), before, "a place never used wakes nobody: idle workers would wake each other for good");
                drop(reserve_place(Class::Wanted));
                assert_eq!(NUDGES.get(), before + 1, "a used place wakes a worker idle with a build it could not take");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn driver_compiles_are_counted_with_two_more_for_wanted_builds() {
        assert!(driver_admits(5, false, 6));
        assert!(!driver_admits(6, false, 6));
        assert!(driver_admits(6, true, 6));
        assert!(driver_admits(7, true, 6));
        assert!(!driver_admits(8, true, 6));
    }

    #[test]
    fn compile_cpus_are_the_last_whole_cores() {
        // 6 cores with 2 threads each, siblings next to each other (ids 256 + logical)
        let smt: Vec<CpuSet> = (0..12u8).map(|l| CpuSet { id: 256 + l as u32, group: 0, core: l / 2, logical: l }).collect();
        assert_eq!(pick_cpu_sets(&smt, 6), (262..268).collect::<Vec<_>>());
        // an odd count takes the whole core
        assert_eq!(pick_cpu_sets(&smt, 3), (264..268).collect::<Vec<_>>());
        // all of them: no set
        assert!(pick_cpu_sets(&smt, 12).is_empty());
        assert!(pick_cpu_sets(&smt, 11).is_empty());
        // no SMT, given out of order
        let plain: Vec<CpuSet> = [3u8, 0, 2, 1].iter().map(|&l| CpuSet { id: 100 + l as u32, group: 0, core: l, logical: l }).collect();
        assert_eq!(pick_cpu_sets(&plain, 2), vec![102, 103]);
        assert!(pick_cpu_sets(&[], 2).is_empty());
    }

    fn sample(idle: f64, skipping: bool, demand_waits: bool, free_gib: u64) -> GrowSample {
        GrowSample { idle, skipping, demand_waits, free: Some(free_gib * GIB), reserve: 4 * GIB }
    }

    #[test]
    fn slots_grow_only_while_skipping_with_demand_waiting_idle_cpus_and_ram() {
        let mut g = GrowStreak::default();
        let go = sample(3.0, true, true, 8);
        assert_eq!(next_slots(6, 6, 10, &go, &mut g), 6, "one sample is not enough");
        assert_eq!(next_slots(6, 6, 10, &go, &mut g), 7);
        assert_eq!(next_slots(7, 6, 10, &go, &mut g), 7, "a streak again for the next");
        assert_eq!(next_slots(7, 6, 10, &go, &mut g), 8);
        // never over the most
        let mut g = GrowStreak::default();
        for _ in 0..4 {
            assert_eq!(next_slots(10, 6, 10, &go, &mut g), 10);
        }
        // each condition missing: no grow, and the streak starts again
        for no in [sample(1.5, true, true, 8), sample(3.0, false, true, 8), sample(3.0, true, false, 8), sample(3.0, true, true, 5)] {
            let mut g = GrowStreak::default();
            assert_eq!(next_slots(6, 6, 10, &go, &mut g), 6);
            assert_eq!(next_slots(6, 6, 10, &no, &mut g), 6, "{no:?}");
            assert_eq!(next_slots(6, 6, 10, &go, &mut g), 6, "{no:?} broke the streak");
        }
        // RAM not known: no grow
        let mut g = GrowStreak::default();
        let unknown = GrowSample { free: None, ..go };
        assert_eq!(next_slots(6, 6, 10, &unknown, &mut g), 6);
        assert_eq!(next_slots(6, 6, 10, &unknown, &mut g), 6);
    }

    #[test]
    fn slots_shrink_on_busy_cpu_low_ram_or_no_skips() {
        // busy CPUs: after two samples
        let mut g = GrowStreak::default();
        let busy = sample(0.5, true, true, 8);
        assert_eq!(next_slots(8, 6, 10, &busy, &mut g), 8);
        assert_eq!(next_slots(8, 6, 10, &busy, &mut g), 7);
        // RAM under the reserve + 512 MB: at once
        let mut g = GrowStreak::default();
        let short = GrowSample { free: Some(4 * GIB + (256 << 20)), ..sample(3.0, true, true, 0) };
        assert_eq!(next_slots(8, 6, 10, &short, &mut g), 7);
        // no skips for 10 s: then every sample
        let mut g = GrowStreak::default();
        let quiet = sample(3.0, false, false, 8);
        for _ in 1..GROW_QUIET {
            assert_eq!(next_slots(8, 6, 10, &quiet, &mut g), 8);
        }
        assert_eq!(next_slots(8, 6, 10, &quiet, &mut g), 7);
        assert_eq!(next_slots(7, 6, 10, &quiet, &mut g), 6);
        // never below the base
        assert_eq!(next_slots(6, 6, 10, &quiet, &mut g), 6);
        let mut g = GrowStreak::default();
        assert_eq!(next_slots(6, 6, 10, &busy, &mut g), 6);
        assert_eq!(next_slots(6, 6, 10, &busy, &mut g), 6);
    }

    #[test]
    fn grown_cpu_sets_take_whole_cores() {
        // 6 cores with 2 threads each, siblings next to each other (ids 256 + logical)
        let smt: Vec<CpuSet> = (0..12u8).map(|l| CpuSet { id: 256 + l as u32, group: 0, core: l / 2, logical: l }).collect();
        let sets = CpuSets::of(&smt, 6, 12);
        assert_eq!(sets.at(6), (262..268).collect::<Vec<_>>().as_slice());
        assert_eq!(sets.at(7), (260..268).collect::<Vec<_>>().as_slice(), "a 7th slot takes a whole core");
        assert_eq!(sets.at(8), (260..268).collect::<Vec<_>>().as_slice());
        assert_eq!(sets.at(10), (258..268).collect::<Vec<_>>().as_slice());
        assert!(sets.at(11).is_empty(), "all of them: no set");
        // (out of range: the nearest)
        assert_eq!(sets.at(2), sets.at(6));
        assert!(sets.at(40).is_empty());
    }

    #[test]
    fn a_thread_at_normal_priority_is_not_confined_by_a_regrow() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadSelectedCpuSets, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_NORMAL};
        std::thread::Builder::new()
            .name("xcl-test-regrow".into())
            .spawn(|| {
                let set = compile_cpu_set();
                if !cpu_sets_on() || set.is_empty() {
                    return;
                }
                let selected = || {
                    let mut ids = [0u32; 256];
                    let mut n = 0u32;
                    assert_ne!(unsafe { GetThreadSelectedCpuSets(GetCurrentThread(), ids.as_mut_ptr(), ids.len() as u32, &mut n) }, 0);
                    n as usize
                };
                join_compile_threads();
                assert_eq!(selected(), 0, "at normal: anywhere");
                // a regrow places every compile thread again: by its own priority
                place_all();
                assert_eq!(selected(), 0, "a regrow does not confine a thread at normal");
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
                place_all();
                assert_eq!(selected(), compile_cpu_set().len(), "below normal: on the compile CPUs");
                unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
                // (told a stale priority: placed by the one it has)
                place_thread(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, THREAD_PRIORITY_BELOW_NORMAL);
                assert_eq!(selected(), 0, "raised meanwhile: not confined again");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn a_slow_compile_leaves_its_slot_up_to_the_extra() {
        let plenty = limits(Some(16 * GIB));
        let lent = |slow| Limits { slow: slow_room(slow, 2, plenty.avail, plenty.reserve), ..plenty };
        assert!(!admits(Class::Used, &counts([0, 6, 0], [0; 3]), &lent(0)));
        assert!(admits(Class::Used, &counts([0, 6, 0], [0; 3]), &lent(1)));
        assert!(!admits(Class::Used, &counts([0, 7, 0], [0; 3]), &lent(1)));
        // 3 slow: 2 lent at most
        assert!(admits(Class::Used, &counts([0, 7, 0], [0; 3]), &lent(3)));
        assert!(!admits(Class::Used, &counts([0, 8, 0], [0; 3]), &lent(3)));
        // background builds do not get them
        assert_eq!(background_room(&counts([0, 6, 0], [0; 3]), &lent(3)), 0);
        // the RAM over the reserve still decides past the floor
        let short = Limits { slow: 2, ..limits(Some(4 * GIB)) };
        assert!(!admits(Class::Used, &counts([0, 6, 0], [0; 3]), &short));
    }

    #[test]
    fn slow_extra_follows_the_ram_over_the_reserve() {
        let reserve = 4 * GIB;
        assert_eq!(slow_room(2, 2, Some(reserve + (700 << 20)), reserve), 1);
        assert_eq!(slow_room(2, 2, Some(reserve + (100 << 20)), reserve), 0);
        assert_eq!(slow_room(2, 2, Some(GIB), reserve), 0);
        assert_eq!(slow_room(2, 2, Some(reserve + 8 * GIB), reserve), 2);
        assert_eq!(slow_room(5, 2, None, reserve), 2, "not known: the extra");
        assert_eq!(slow_room(0, 2, None, reserve), 0);
    }

    #[test]
    fn huge_compiles_count_as_slow_from_their_start() {
        let now = Instant::now();
        let after = Duration::from_millis(1500);
        let at = |ago_ms: u64, huge: bool, id: u64| InDriver { id, since: now.checked_sub(Duration::from_millis(ago_ms)).unwrap_or(now), huge, noted: false };
        let mut v = vec![at(0, true, 1), at(0, false, 2), at(100, false, 3)];
        assert_eq!(count_slow(&mut v, now, after), (1, 1), "only the huge one");
        assert_eq!(count_slow(&mut v, now, after), (1, 0), "counted as new once");
        assert_eq!(count_slow(&mut v, now + Duration::from_millis(1450), after), (2, 1), "the one 100 ms older passed 1.5 s");
        assert_eq!(count_slow(&mut v, now + Duration::from_secs(2), after), (3, 1));
        // a counted place registers its compile, and takes it out when dropped
        std::thread::Builder::new()
            .name("xcl-pso-test-slow".into())
            .spawn(|| {
                if slow_release().is_none() {
                    return;
                }
                assert!(driver_phase(true).0.is_none(), "no place: nothing");
                let ticket = admit(|| Class::Wanted, || false, || panic!("a wanted build never waits"));
                let Holding::Counted(_, id) = HOLDING.get() else { panic!("counted") };
                let phase = driver_phase(true);
                assert_eq!(phase.0, Some(id));
                let listed = |id| IN_DRIVER.lock().unwrap().iter().filter(|d| d.id == id && d.huge).count();
                assert_eq!(listed(id), 1);
                drop(phase);
                assert_eq!(listed(id), 0);
                drop(ticket);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn the_wanted_lane_and_title_threads_are_not_gated() {
        assert!(gated_thread(Some("xcl-pso-3")));
        assert!(gated_thread(Some("xcl-pso-h1")));
        assert!(gated_thread(Some("xcl-pso-pre-0")));
        assert!(gated_thread(Some("xcl-pso-ahead-2")));
        assert!(gated_thread(Some("xcl-pso-piece")));
        // (`xcl-pso-whole` is a late builder, not the wanted lane)
        assert!(gated_thread(Some("xcl-pso-whole")));
        assert!(!gated_thread(Some("xcl-pso-w0")));
        assert!(!gated_thread(Some("xcl-pso-w12")));
        // (and the lane's helpers)
        assert!(!gated_thread(Some("xcl-pso-wh0")));
        assert!(!gated_thread(Some("xcl-pso-wh1")));
        assert!(gated_thread(Some("xcl-pso-wh")));
        assert!(!gated_thread(Some("xcl-dxc-1")));
        assert!(!gated_thread(Some("main")));
        assert!(!gated_thread(None));
    }

    #[test]
    fn a_priority_raised_while_placing_is_placed_again_not_undone() {
        // raised to normal (0) by another thread between the read and the place
        let reads = std::cell::RefCell::new(vec![-2, 0, 0].into_iter());
        let mut placed = Vec::new();
        settle(|| reads.borrow_mut().next().unwrap(), |p| placed.push(p));
        assert_eq!(placed, [-2, 0]);
        // unchanged: placed once
        let mut placed = Vec::new();
        settle(|| 0, |p| placed.push(p));
        assert_eq!(placed, [0]);
        // changed on every read: bounded
        let n = std::cell::Cell::new(0);
        let mut placed = Vec::new();
        settle(|| { n.set(n.get() + 1); n.get() }, |p| placed.push(p));
        assert_eq!(placed.len(), SETTLE_TRIES);
    }

    #[test]
    fn a_held_build_woken_after_it_read_its_class_looks_again_at_once() {
        std::thread::Builder::new()
            .name("xcl-pso-test-wake".into())
            .spawn(|| {
                if !enabled() {
                    return;
                }
                // held as a background build (if the gate holds one now), then a title thread
                // comes to wait for it before the worker sleeps: no 50 ms look
                let wanted = AtomicBool::new(false);
                let ticket = admit(
                    || if wanted.load(Ordering::Acquire) { Class::Wanted } else { Class::Background },
                    || false,
                    || {
                        wanted.store(true, Ordering::Release);
                        wake();
                    },
                );
                if let Some(held) = ticket.held() {
                    assert_eq!(ticket.class, Some(Class::Wanted));
                    assert!(held < LOOK, "held {held:?} after the wake");
                }
            })
            .unwrap()
            .join()
            .unwrap();
        let seen = WAKES.load(Ordering::Acquire);
        wake();
        assert_ne!(WAKES.load(Ordering::Acquire), seen);
    }

    #[test]
    fn a_thread_holding_a_place_is_let_through_and_a_suspended_one_is_counted_back() {
        std::thread::Builder::new()
            .name("xcl-pso-test-gate".into())
            .spawn(|| {
                if !enabled() {
                    return;
                }
                let before = snapshot().running[Class::Wanted.index()];
                let ticket = admit(|| Class::Wanted, || false, || panic!("a wanted build never waits"));
                assert!(ticket.held().is_none());
                let Holding::Counted(Class::Wanted, id) = HOLDING.get() else { panic!("counted as wanted") };
                // (a build started under it is let through, uncounted)
                let inner = admit(|| Class::Background, || false, || panic!("nested builds are not held"));
                assert!(inner.class.is_none());
                drop(inner);
                {
                    let _parked = suspend();
                    assert_eq!(HOLDING.get(), Holding::Counted(Class::Wanted, id), "the same place");
                }
                drop(ticket);
                assert_eq!(HOLDING.get(), Holding::Nothing);
                // (other tests may hold wanted places meanwhile: this one's went back)
                assert!(snapshot().running[Class::Wanted.index()] <= before + 1);
                let under = work_under();
                assert_eq!(HOLDING.get(), Holding::Under);
                assert!(admit(|| Class::Background, || false, || panic!("a piece helper is not held")).class.is_none());
                drop(under);
                assert_eq!(HOLDING.get(), Holding::Nothing);
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

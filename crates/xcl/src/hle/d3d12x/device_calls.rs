//! `XCL_DEVICE_CALLS` (on unless `0`): the device-level calls XCL makes or passes on for the title
//! – tile mappings, heap and resource creation, residency, Map / Unmap, XCL's own
//! ExecuteCommandLists, Signal and Wait, the release of heaps and upload buffers – each timed,
//! with its arguments, into a ring of the last `RING` calls of all threads, into this thread's
//! totals by kind (`Probe`, for the upload splits' "rest"), and into a list of the calls in
//! flight now.
//!
//! A retail title's device was removed twice 47–144 s into its open world with nothing that
//! named a cause: `GetDeviceRemovedReason` gave DXGI_ERROR_DEVICE_REMOVED (not HUNG), DRED had
//! no page fault and no list in flight, and the first failure in the log was a
//! `CreatePlacedResource` that only found the device gone. A driver failure inside a call that
//! returns nothing (`UpdateTileMappings`, `CopyTileMappings`, `ExecuteCommandLists`, `Unmap`)
//! has no HRESULT to return it with: the runtime removes the device instead. So here
//! * an HRESULT failure gets a line of its own (the first few of each kind), with the arguments;
//! * the device's state is asked after every tile-mapping call, XCL's Execute, Signal and Wait
//!   (and right before its Execute) and every failure, and after any other call at most every
//!   `XCL_DEVICE_CALLS_POLL_MS` (5 ms by default): the first call
//!   after which it is found removed is named, with the ring and the calls in flight, in one
//!   line (`dump`; `log_device_removed` gives the same if the removal was found elsewhere);
//! * a call of `XCL_DEVICE_CALLS_SLOW_MS` (50 ms by default) or more gets a line (a few a second).
//! * `XCL_DEVICE_CALLS_TITLE_EXECUTE=1` keeps native title submits in a separate ring without
//!   polling the device. A returned call is a CPU receipt, not GPU completion.
//!
//! It also checks the tile mappings before they go (`check_tiles`): a region outside its
//! resource, a heap range outside its heap, a range or region of no tiles, tile counts of the
//! regions and the ranges that differ, a heap that denies the resource's kind – such a call is
//! refused and logged instead of being sent (`XCL_TILE_CHECK=0`: sent as before).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// the calls the ring keeps
const RING: usize = 32;
/// the rare calls (`Op::rare`) kept apart: a burst of tile mappings fills `RING` in a few ms
const RARE_RING: usize = 64;
/// title submits kept separately so neither stream displaces the other
const TITLE_RING: usize = 32;
/// arguments kept per call
pub(crate) const ARGS: usize = 10;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    UpdateTileMappings,
    CopyTileMappings,
    CreateHeap,
    CreatePlaced,
    CreateCommitted,
    CreateReserved,
    MakeResident,
    Evict,
    EnqueueMakeResident,
    SetResidencyPriority,
    Map,
    Unmap,
    ReleaseHeap,
    ReleaseBuffer,
    Execute,
    Signal,
    Wait,
    TitleExecute,
}

pub(crate) const OPS: usize = 18;

const ALL: [Op; OPS] = [
    Op::UpdateTileMappings,
    Op::CopyTileMappings,
    Op::CreateHeap,
    Op::CreatePlaced,
    Op::CreateCommitted,
    Op::CreateReserved,
    Op::MakeResident,
    Op::Evict,
    Op::EnqueueMakeResident,
    Op::SetResidencyPriority,
    Op::Map,
    Op::Unmap,
    Op::ReleaseHeap,
    Op::ReleaseBuffer,
    Op::Execute,
    Op::Signal,
    Op::Wait,
    Op::TitleExecute,
];

impl Op {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Op::UpdateTileMappings => "UpdateTileMappings",
            Op::CopyTileMappings => "CopyTileMappings",
            Op::CreateHeap => "CreateHeap",
            Op::CreatePlaced => "CreatePlacedResource",
            Op::CreateCommitted => "CreateCommittedResource",
            Op::CreateReserved => "CreateReservedResource",
            Op::MakeResident => "MakeResident",
            Op::Evict => "Evict",
            Op::EnqueueMakeResident => "EnqueueMakeResident",
            Op::SetResidencyPriority => "SetResidencyPriority",
            Op::Map => "Map",
            Op::Unmap => "Unmap",
            Op::ReleaseHeap => "heap Release",
            Op::ReleaseBuffer => "upload buffer Release",
            Op::Execute => "ExecuteCommandLists (XCL's)",
            Op::Signal => "Signal (XCL's)",
            Op::Wait => "Wait (XCL's)",
            Op::TitleExecute => "ExecuteCommandLists (title)",
        }
    }

    /// The names of the arguments kept (`Args`), in order.
    fn labels(self) -> &'static [&'static str] {
        match self {
            Op::UpdateTileMappings => &["res", "heap", "regions", "ranges", "sub", "x", "region tiles", "first flag", "heap offset", "range tiles"],
            Op::CopyTileMappings => &["dst", "dst sub", "dst x", "src", "src sub", "src x", "tiles", "flags"],
            Op::CreateHeap => &["bytes", "type", "alignment", "flags"],
            Op::CreatePlaced => &["heap", "offset", "dim", "width", "height", "depth", "mips", "format", "flags"],
            Op::CreateCommitted => &["heap type", "heap flags", "dim", "width", "height", "depth", "mips", "format", "flags"],
            Op::CreateReserved => &["dim", "width", "height", "depth", "mips", "format", "flags"],
            Op::MakeResident | Op::Evict => &["objects", "first"],
            Op::EnqueueMakeResident => &["flags", "objects", "first", "fence", "value"],
            Op::SetResidencyPriority => &["objects", "first", "priority"],
            Op::Map | Op::Unmap => &["res", "sub", "begin", "end"],
            Op::ReleaseHeap => &["heap"],
            Op::ReleaseBuffer => &["res", "bytes"],
            Op::Execute => &["queue", "lists", "first"],
            Op::Signal | Op::Wait => &["queue", "fence", "value"],
            Op::TitleExecute => &["queue", "chunk", "lists", "first"],
        }
    }

    /// The calls after which the device's state is always asked: a driver failure in them has
    /// no HRESULT to come back with. XCL's own ExecuteCommandLists, Signal and Wait too (and
    /// before its ExecuteCommandLists, `begin`): a removal found at an upload's submit was not
    /// pinned to the Wait, the Signal or the submit itself (a few µs each).
    /// The calls kept in a ring of their own too (`RARE_RING`): heap creation and release,
    /// residency and reserved resources, the ones a burst of mappings pushes out of `RING`.
    fn rare(self) -> bool {
        matches!(self, Op::CreateHeap | Op::ReleaseHeap | Op::Evict | Op::MakeResident | Op::EnqueueMakeResident | Op::SetResidencyPriority | Op::CreateReserved)
    }

    fn always_polled(self) -> bool {
        matches!(self, Op::UpdateTileMappings | Op::CopyTileMappings | Op::Execute | Op::Signal | Op::Wait)
    }
}

pub(crate) type Args = [u64; ARGS];

/// `XCL_DEVICE_CALLS=0`: none of this (the calls go as before, untimed).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_DEVICE_CALLS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_DEVICE_CALLS {}: {}",
            if on { "on" } else { "off" },
            if on {
                format!(
                    "XCL's device-level calls are timed and kept (the last {RING}, with their arguments); a failure, a call of {} ms or more and the first call after which the device is found removed get a line (its state asked after every tile mapping and XCL's Execute, Signal and Wait, before its Execute, else every {} ms)",
                    slow_ms(),
                    poll_ms()
                )
            } else {
                "the device-level calls are not timed or kept".to_string()
            }
        );
        on
    })
}

fn env_ms(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// `XCL_DEVICE_CALLS_POLL_MS`: the device's state is asked at most this often after the calls
/// not always polled (`Op::always_polled`).
fn poll_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| env_ms("XCL_DEVICE_CALLS_POLL_MS", 5))
}

/// `XCL_DEVICE_CALLS_SLOW_MS`: a call this long gets a line.
fn slow_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| env_ms("XCL_DEVICE_CALLS_SLOW_MS", 50).max(1))
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    op: Op,
    args: Args,
    /// how long it took (in flight: when it started, ms since `T0`)
    ns: u64,
    thread: u32,
    /// when it ended (ms since `T0`)
    at_ms: u64,
    /// its HRESULT (0: none or S_OK)
    hr: i32,
    /// a check made right before the call was sent (`begin` of an Execute), not after it
    before: bool,
}

struct Log {
    ring: [Option<Entry>; RING],
    next: usize,
    rare: [Option<Entry>; RARE_RING],
    rare_next: usize,
    title: [Option<Entry>; TITLE_RING],
    title_next: usize,
    /// the calls in flight (ns: their start in ms since `T0`)
    in_flight: Vec<Entry>,
}

impl Log {
    const fn new() -> Self {
        Self {
            ring: [None; RING], next: 0, rare: [None; RARE_RING], rare_next: 0,
            title: [None; TITLE_RING], title_next: 0, in_flight: Vec::new(),
        }
    }

    fn record(&mut self, entry: Entry) {
        if entry.op == Op::TitleExecute {
            self.title[self.title_next % TITLE_RING] = Some(entry);
            self.title_next = self.title_next.wrapping_add(1);
            return;
        }
        self.ring[self.next % RING] = Some(entry);
        self.next = self.next.wrapping_add(1);
        if entry.op.rare() {
            self.rare[self.rare_next % RARE_RING] = Some(entry);
            self.rare_next = self.rare_next.wrapping_add(1);
        }
    }
}

static LOG: Mutex<Log> = Mutex::new(Log::new());
static T0: OnceLock<Instant> = OnceLock::new();

fn now_ms() -> u64 {
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

thread_local! {
    /// this thread's [ns, count] per `Op`
    static SPENT: [Cell<u64>; 2 * OPS] = const { [const { Cell::new(0) }; 2 * OPS] };
}

fn thread_id() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// One call, from its start: `end` / `end_hr` (or its drop) times it and keeps it.
pub(crate) struct Call {
    op: Op,
    args: Args,
    t0: Option<Instant>,
}

/// A call of `op` with `args` starts (None when `XCL_DEVICE_CALLS=0`: nothing kept).
pub(crate) fn begin(op: Op, args: Args) -> Call {
    if !on() {
        return Call { op, args, t0: None };
    }
    let start = now_ms();
    let thread = thread_id();
    // (the device's state before XCL's submit too: found removed here, it was not the submit)
    if op == Op::Execute {
        poll(true, &Entry { op, args, ns: 0, thread, at_ms: start, hr: 0, before: true });
    }
    if let Ok(mut g) = LOG.lock() {
        g.in_flight.push(Entry { op, args, ns: start, thread, at_ms: start, hr: 0, before: false });
    }
    Call { op, args, t0: Some(Instant::now()) }
}

pub(crate) fn begin_title_execute(queue: usize, chunk: usize, lists: &[*mut std::ffi::c_void]) -> Option<Call> {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XCL_DEVICE_CALLS_TITLE_EXECUTE").is_ok_and(|v| v.trim() == "1") && on()) {
        return None;
    }
    let first = lists.first().map_or(0, |&list| list as u64);
    Some(begin(Op::TitleExecute, args(&[queue as u64, chunk as u64, lists.len() as u64, first])))
}

impl Call {
    /// It returned `hr`.
    pub(crate) fn end_hr(mut self, hr: i32) {
        self.finish(hr);
    }

    /// It returned nothing (or nothing to judge it by).
    pub(crate) fn end(mut self) {
        self.finish(0);
    }

    /// It turned out to be nothing to keep (a Release that was not the last one).
    pub(crate) fn cancel(mut self) {
        if self.t0.take().is_none() {
            return;
        }
        let (op, thread) = (self.op, thread_id());
        if let Ok(mut g) = LOG.lock() {
            if let Some(i) = g.in_flight.iter().rposition(|e| e.thread == thread && e.op == op) {
                g.in_flight.swap_remove(i);
            }
        }
    }

    fn finish(&mut self, hr: i32) {
        let Some(t0) = self.t0.take() else { return };
        let ns = t0.elapsed().as_nanos() as u64;
        let (op, args, thread, at_ms) = (self.op, self.args, thread_id(), now_ms());
        if op != Op::TitleExecute {
            // (`try_with`: a Release can come from a thread's TLS destructors as it ends)
            let _ = SPENT.try_with(|s| {
                let k = op as usize;
                s[2 * k].set(s[2 * k].get().wrapping_add(ns));
                s[2 * k + 1].set(s[2 * k + 1].get().wrapping_add(1));
            });
        }
        let entry = Entry { op, args, ns, thread, at_ms, hr, before: false };
        if let Ok(mut g) = LOG.lock() {
            if let Some(i) = g.in_flight.iter().rposition(|e| e.thread == thread && e.op == op) {
                g.in_flight.swap_remove(i);
            }
            g.record(entry);
        }
        if op == Op::TitleExecute {
            return;
        }
        if hr < 0 {
            failed(&entry);
        }
        if ns >= slow_ms() * 1_000_000 {
            slow(&entry);
        }
        poll(hr < 0 || op.always_polled() || ns >= slow_ms() * 1_000_000, &entry);
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        self.finish(0);
    }
}

/// `f` as one call of `op` with `args` (it returns nothing to judge it by).
pub(crate) fn timed<R>(op: Op, args: Args, f: impl FnOnce() -> R) -> R {
    let c = begin(op, args);
    let r = f();
    c.end();
    r
}

/// `f` as one call of `op` with `args` that returns an HRESULT.
pub(crate) fn timed_hr(op: Op, args: Args, f: impl FnOnce() -> i32) -> i32 {
    let c = begin(op, args);
    let hr = f();
    c.end_hr(hr);
    hr
}

/// A device creation method of `method`'s name with arguments `a` (as `real`'s `creator!` gets
/// them) starts: heaps and resources are kept, the other creations are not.
pub(crate) unsafe fn create_call(method: &str, a: &[usize]) -> Option<Call> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_DESC, D3D12_HEAP_PROPERTIES, D3D12_RESOURCE_DESC};
    if !on() {
        return None;
    }
    let arg = |k: usize| a.get(k).copied().unwrap_or(0);
    // (D3D12_RESOURCE_DESC1 starts as D3D12_RESOURCE_DESC does)
    let res = |p: usize| -> [u64; 7] {
        if p == 0 {
            return [0; 7];
        }
        let d: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(p as *const D3D12_RESOURCE_DESC);
        [d.Dimension.0 as u64, d.Width, d.Height as u64, d.DepthOrArraySize as u64, d.MipLevels as u64, d.Format.0 as u64, d.Flags.0 as u32 as u64]
    };
    let (op, args): (Op, Args) = if method.starts_with("CreateHeap") {
        let p = arg(0);
        if p == 0 {
            (Op::CreateHeap, [0; ARGS])
        } else {
            let d: D3D12_HEAP_DESC = std::ptr::read_unaligned(p as *const D3D12_HEAP_DESC);
            (Op::CreateHeap, [d.SizeInBytes, d.Properties.Type.0 as u64, d.Alignment, d.Flags.0 as u32 as u64, 0, 0, 0, 0, 0, 0])
        }
    } else if method.starts_with("CreatePlacedResource") {
        let r = res(arg(2));
        (Op::CreatePlaced, [arg(0) as u64, arg(1) as u64, r[0], r[1], r[2], r[3], r[4], r[5], r[6], 0])
    } else if method.starts_with("CreateCommittedResource") {
        let p = arg(0);
        let ty = if p == 0 { 0 } else { std::ptr::read_unaligned(p as *const D3D12_HEAP_PROPERTIES).Type.0 as u64 };
        let r = res(arg(2));
        (Op::CreateCommitted, [ty, arg(1) as u32 as u64, r[0], r[1], r[2], r[3], r[4], r[5], r[6], 0])
    } else if method.starts_with("CreateReservedResource") {
        let r = res(arg(0));
        (Op::CreateReserved, [r[0], r[1], r[2], r[3], r[4], r[5], r[6], 0, 0, 0])
    } else {
        return None;
    };
    Some(begin(op, args))
}

/// Arguments of up to `ARGS` values, the rest 0.
pub(crate) fn args(v: &[u64]) -> Args {
    std::array::from_fn(|k| v.get(k).copied().unwrap_or(0))
}

fn value(v: u64) -> String {
    if v >= 0x1_0000 {
        format!("{v:#x}")
    } else {
        v.to_string()
    }
}

fn describe(e: &Entry) -> String {
    let args: Vec<String> = e.op.labels().iter().zip(e.args.iter()).map(|(l, v)| format!("{l} {}", value(*v))).collect();
    format!("{}({})", e.op.name(), args.join(", "))
}

fn describe_done(e: &Entry, now: u64) -> String {
    if e.before {
        return format!("{} (not sent yet) on thread {}, {} ms ago", describe(e), e.thread, now.saturating_sub(e.at_ms));
    }
    format!(
        "{} {:.2} ms on thread {}{}, {} ms ago",
        describe(e),
        e.ns as f64 / 1e6,
        e.thread,
        if e.hr < 0 { format!(" -> {:#x}", e.hr as u32) } else { String::new() },
        now.saturating_sub(e.at_ms)
    )
}

/// failure lines so far, per `Op`
static FAILURES: [AtomicU32; OPS] = [const { AtomicU32::new(0) }; OPS];

fn failed(e: &Entry) {
    let n = FAILURES[e.op as usize].fetch_add(1, Ordering::Relaxed);
    if n < 4 {
        crate::xlog_warn!(
            "device calls: {} failed: {:#x} after {:.2} ms on thread {}{}",
            describe(e),
            e.hr as u32,
            e.ns as f64 / 1e6,
            e.thread,
            if n == 3 { " (the last such line for this call)" } else { "" }
        );
    }
}

static SLOW_AT: AtomicU64 = AtomicU64::new(0);
static SLOW_LINES: AtomicU32 = AtomicU32::new(0);
static SLOW_HIDDEN: AtomicU64 = AtomicU64::new(0);

fn slow(e: &Entry) {
    // (at most 4 lines a second, the others counted into the next one)
    let sec = e.at_ms / 1000;
    let at = SLOW_AT.load(Ordering::Relaxed);
    if at != sec && SLOW_AT.compare_exchange(at, sec, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        SLOW_LINES.store(0, Ordering::Relaxed);
    }
    if SLOW_LINES.fetch_add(1, Ordering::Relaxed) >= 4 {
        SLOW_HIDDEN.fetch_add(1, Ordering::Relaxed);
        return;
    }
    let hidden = SLOW_HIDDEN.swap(0, Ordering::Relaxed);
    crate::xlog_info!(
        "device calls: slow: {} took {:.1} ms on thread {}{}",
        describe(e),
        e.ns as f64 / 1e6,
        e.thread,
        if hidden > 0 { format!(" ({hidden} more slow calls without a line before it)") } else { String::new() }
    );
}

/// when the device's state was last asked (ms since `T0`, +1; 0: never) and after which call
static POLLED_AT: AtomicU64 = AtomicU64::new(0);
static POLLED_AFTER: Mutex<Option<Entry>> = Mutex::new(None);
static FOUND: AtomicBool = AtomicBool::new(false);

/// After `e`: whether the device was removed, asked now when `force` or when `poll_ms` went by.
fn poll(force: bool, e: &Entry) {
    if FOUND.load(Ordering::Relaxed) {
        return;
    }
    let now = now_ms() + 1;
    let last = POLLED_AT.load(Ordering::Relaxed);
    if !force && last != 0 && now.saturating_sub(last) < poll_ms() {
        return;
    }
    if !force && POLLED_AT.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    POLLED_AT.store(now, Ordering::Relaxed);
    let Some(reason) = removed_reason() else {
        if let Ok(mut g) = POLLED_AFTER.lock() {
            *g = Some(*e);
        }
        return;
    };
    if FOUND.swap(true, Ordering::AcqRel) {
        return;
    }
    let before = POLLED_AFTER.lock().ok().and_then(|g| *g);
    let now = now_ms();
    let before = match before {
        Some(b) => format!("the check before found it working {} ms ago, after {}", now.saturating_sub(b.at_ms), describe_done(&b, now)),
        None => "no check before found it working".to_string(),
    };
    crate::xlog_error!(
        "device calls: the device is found removed ({reason:#x}) right {} {}; {before}; {}",
        if e.before { "before" } else { "after" },
        describe_done(e, now),
        dump_text()
    );
}

/// The device's removal reason (None: not removed, or no device).
pub(crate) fn removed_reason() -> Option<u32> {
    use windows::core::Interface;
    let raw = super::real::device_raw();
    let dev = unsafe { windows::Win32::Graphics::Direct3D12::ID3D12Device::from_raw_borrowed(&raw) }?;
    unsafe { dev.GetDeviceRemovedReason() }.err().map(|e| e.code().0 as u32)
}

/// The calls in flight and the ring, oldest first.
fn dump_text() -> String {
    let now = now_ms();
    let Ok(g) = LOG.lock() else { return "device calls: the log is poisoned".into() };
    let in_flight: Vec<String> = g.in_flight.iter().map(|e| format!("{} on thread {} for {} ms", describe(e), e.thread, now.saturating_sub(e.ns))).collect();
    let n = g.next;
    let ring: Vec<String> = (n.saturating_sub(RING)..n).filter_map(|i| g.ring[i % RING].as_ref()).map(|e| describe_done(e, now)).collect();
    let r = g.rare_next;
    let rare: Vec<String> = (r.saturating_sub(RARE_RING)..r).filter_map(|i| g.rare[i % RARE_RING].as_ref()).map(|e| describe_done(e, now)).collect();
    let mut dump = format!(
        "in flight now: [{}]; the last {} calls, oldest first: [{}]; the last {} heap, residency and reserved-resource calls, oldest first: [{}]",
        in_flight.join("; "),
        ring.len(),
        ring.join("; "),
        rare.len(),
        rare.join("; ")
    );
    if g.title_next != 0 {
        let n = g.title_next;
        let returned: Vec<_> = (n.saturating_sub(TITLE_RING)..n).filter_map(|i| g.title[i % TITLE_RING].as_ref()).map(|e| describe_done(e, now)).collect();
        dump.push_str(&format!("; the last {} native title chunks returned by the PC, oldest first: [{}]", returned.len(), returned.join("; ")));
    }
    dump
}

/// The device was found removed (`real::log_device_removed`): the calls in flight and the last
/// ones, unless a call here found it first and gave them.
pub(crate) fn at_removal() {
    if !on() || FOUND.swap(true, Ordering::AcqRel) {
        return;
    }
    crate::xlog_error!("device calls at the removal (no call of XCL's found it first): {}", dump_text());
}

/// What this thread spent in the calls, by kind, plus its CPU time and the process's page faults:
/// taken at a start and compared at the end (`Probe::since`).
#[derive(Clone, Copy)]
pub(crate) struct Probe {
    spent: [u64; 2 * OPS],
    cpu_ns: (u64, u64),
    faults: u64,
    t0: Instant,
}

/// What happened between a `Probe` and now: per-`Op` [ns, count], this thread's CPU time (user,
/// kernel) and the process's page faults, and the wall time.
#[derive(Clone, Copy)]
pub(crate) struct Spent {
    pub calls: [u64; 2 * OPS],
    pub user_ns: u64,
    pub kernel_ns: u64,
    pub faults: u64,
    pub wall_ns: u64,
}

impl Default for Spent {
    fn default() -> Self {
        Spent { calls: [0; 2 * OPS], user_ns: 0, kernel_ns: 0, faults: 0, wall_ns: 0 }
    }
}

impl Probe {
    pub(crate) fn now() -> Self {
        Probe { spent: SPENT.with(|s| std::array::from_fn(|k| s[k].get())), cpu_ns: thread_cpu_ns(), faults: page_faults(), t0: Instant::now() }
    }

    pub(crate) fn since(&self) -> Spent {
        let now = SPENT.with(|s| std::array::from_fn(|k| s[k].get().wrapping_sub(self.spent[k])));
        let cpu = thread_cpu_ns();
        Spent {
            calls: now,
            user_ns: cpu.0.saturating_sub(self.cpu_ns.0),
            kernel_ns: cpu.1.saturating_sub(self.cpu_ns.1),
            faults: page_faults().saturating_sub(self.faults),
            wall_ns: self.t0.elapsed().as_nanos() as u64,
        }
    }
}

/// Totals of `Spent`s (the 2 s lines), taken with `take`.
pub(crate) struct Totals([AtomicU64; 2 * OPS + 4]);

impl Totals {
    pub(crate) const fn new() -> Self {
        Totals([const { AtomicU64::new(0) }; 2 * OPS + 4])
    }

    pub(crate) fn add(&self, s: &Spent) {
        for (k, v) in s.calls.iter().enumerate() {
            if *v != 0 {
                self.0[k].fetch_add(*v, Ordering::Relaxed);
            }
        }
        self.0[2 * OPS].fetch_add(s.user_ns, Ordering::Relaxed);
        self.0[2 * OPS + 1].fetch_add(s.kernel_ns, Ordering::Relaxed);
        self.0[2 * OPS + 2].fetch_add(s.faults, Ordering::Relaxed);
        self.0[2 * OPS + 3].fetch_add(s.wall_ns, Ordering::Relaxed);
    }

    pub(crate) fn take(&self) -> Spent {
        let x: [u64; 2 * OPS + 4] = std::array::from_fn(|k| self.0[k].swap(0, Ordering::Relaxed));
        Spent { calls: std::array::from_fn(|k| x[k]), user_ns: x[2 * OPS], kernel_ns: x[2 * OPS + 1], faults: x[2 * OPS + 2], wall_ns: x[2 * OPS + 3] }
    }
}

impl Spent {
    /// "device calls in it: CreatePlacedResource 700.1 ms (30), …; on the CPU 120.0 ms (kernel
    /// 80.0) of 905.3 ms; page faults of the process 12345" – the calls of 0.1 ms or more, the
    /// longest first.
    pub(crate) fn text(&self) -> String {
        let mut v: Vec<(Op, u64, u64)> = ALL.iter().map(|&op| (op, self.calls[2 * op as usize], self.calls[2 * op as usize + 1])).filter(|e| e.1 >= 100_000).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        let calls: Vec<String> = v.iter().map(|(op, ns, n)| format!("{} {:.1} ms ({n})", op.name(), *ns as f64 / 1e6)).collect();
        format!(
            "device calls in it: {}; on the CPU {:.1} ms (kernel {:.1}) of {:.1} ms; page faults of the process {}",
            if calls.is_empty() { "none of 0.1 ms or more".to_string() } else { calls.join(", ") },
            (self.user_ns + self.kernel_ns) as f64 / 1e6,
            self.kernel_ns as f64 / 1e6,
            self.wall_ns as f64 / 1e6,
            self.faults
        )
    }
}

/// This thread's (user, kernel) CPU time in ns (to the scheduler's tick).
fn thread_cpu_ns() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut x, mut k, mut u) = (z, z, z, z);
    let ok = unsafe { windows_sys::Win32::System::Threading::GetThreadTimes(windows_sys::Win32::System::Threading::GetCurrentThread(), &mut c, &mut x, &mut k, &mut u) };
    if ok == 0 {
        return (0, 0);
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) * 100;
    (t(u), t(k))
}

/// The process's page faults so far (soft and hard).
fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    if unsafe { K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return 0;
    }
    c.PageFaultCount as u64
}

// ---------------------------------------------------------------------------------------------
// tile mappings: what D3D12 takes for an invalid call, refused before it is sent

/// `XCL_TILE_CHECK=0`: tile mappings go unchecked, as before.
pub(crate) fn tile_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TILE_CHECK").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_TILE_CHECK {}: {}",
            if on { "on" } else { "off" },
            if on {
                "a tile mapping outside its resource or heap, of no tiles, with region and range tile counts that differ, or onto a heap that denies the resource's kind is refused and logged, not sent"
            } else {
                "tile mappings are sent unchecked"
            }
        );
        on
    })
}

/// A region of an `UpdateTileMappings` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Region {
    pub sub: u32,
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub tiles: u32,
    pub use_box: bool,
    pub w: u32,
    pub h: u32,
    pub d: u32,
}

/// A heap range of an `UpdateTileMappings` call (`flag`: D3D12_TILE_RANGE_FLAGS).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Range {
    pub flag: i32,
    pub offset: u32,
    pub count: u32,
}

pub(crate) const RANGE_NONE: i32 = 0;
pub(crate) const RANGE_NULL: i32 = 1;
pub(crate) const RANGE_SKIP: i32 = 2;
pub(crate) const RANGE_REUSE_SINGLE_TILE: i32 = 4;

/// Where a subresource's tiles are: its first tile in the resource and its size in tiles
/// (`packed`: the packed mips, `w` tiles of them in a row).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SubTiles {
    pub start: u64,
    pub w: u32,
    pub h: u32,
    pub d: u32,
    pub packed: bool,
}

/// What a check found wrong with a call that is still sent: regions that overlap (the later one
/// wins, which D3D12 allows).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Notes {
    pub overlap: bool,
}

/// The tile mapping of `regions` of a resource of `total` tiles (`sub`: where a subresource's
/// tiles are, None: no such subresource) onto `ranges` of a heap of `heap_tiles` tiles (None: no
/// heap): Err with why when D3D12 would take it for an invalid call.
pub(crate) fn check_tiles(total: u64, sub: &mut dyn FnMut(u32) -> Option<SubTiles>, regions: &[Region], heap_tiles: Option<u64>, ranges: &[Range]) -> Result<Notes, String> {
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(regions.len());
    let mut region_tiles = 0u64;
    for (i, r) in regions.iter().enumerate() {
        if r.tiles == 0 {
            return Err(format!("region {i} has no tiles"));
        }
        let s = sub(r.sub).ok_or_else(|| format!("region {i}: subresource {} is not in the resource", r.sub))?;
        region_tiles += r.tiles as u64;
        if r.use_box {
            if s.packed {
                return Err(format!("region {i}: a box in the packed mips (subresource {})", r.sub));
            }
            if r.w == 0 || r.h == 0 || r.d == 0 || r.w as u64 * r.h as u64 * r.d as u64 != r.tiles as u64 {
                return Err(format!("region {i}: box {}x{}x{} for {} tiles", r.w, r.h, r.d, r.tiles));
            }
            if r.x as u64 + r.w as u64 > s.w as u64 || r.y as u64 + r.h as u64 > s.h as u64 || r.z as u64 + r.d as u64 > s.d as u64 {
                return Err(format!("region {i}: box at ({}, {}, {}) of {}x{}x{} leaves subresource {} of {}x{}x{} tiles", r.x, r.y, r.z, r.w, r.h, r.d, r.sub, s.w, s.h, s.d));
            }
            // (rows of the box are not one span: the overlap check takes its first and last tile)
            let first = s.start + r.x as u64 + r.y as u64 * s.w as u64 + r.z as u64 * s.w as u64 * s.h as u64;
            let last = s.start + (r.x + r.w - 1) as u64 + (r.y + r.h - 1) as u64 * s.w as u64 + (r.z + r.d - 1) as u64 * s.w as u64 * s.h as u64;
            spans.push((first, last + 1));
            continue;
        }
        let first = if s.packed {
            if r.y != 0 || r.z != 0 || r.x >= s.w {
                return Err(format!("region {i}: ({}, {}, {}) is not among the {} packed tiles of subresource {}", r.x, r.y, r.z, s.w, r.sub));
            }
            s.start + r.x as u64
        } else {
            if r.x >= s.w.max(1) || r.y >= s.h.max(1) || r.z >= s.d.max(1) {
                return Err(format!("region {i}: ({}, {}, {}) is outside subresource {} of {}x{}x{} tiles", r.x, r.y, r.z, r.sub, s.w, s.h, s.d));
            }
            s.start + r.x as u64 + r.y as u64 * s.w as u64 + r.z as u64 * s.w as u64 * s.h as u64
        };
        let end = first + r.tiles as u64;
        if end > total {
            return Err(format!("region {i}: tiles {first}..{end} of a resource of {total}"));
        }
        spans.push((first, end));
    }
    if !ranges.is_empty() {
        let mut range_tiles = 0u64;
        for (i, g) in ranges.iter().enumerate() {
            if g.count == 0 {
                return Err(format!("range {i} has no tiles"));
            }
            range_tiles += g.count as u64;
            match g.flag {
                RANGE_NULL | RANGE_SKIP => {}
                RANGE_NONE | RANGE_REUSE_SINGLE_TILE => {
                    let Some(heap) = heap_tiles else {
                        return Err(format!("range {i} ({}) with no heap", if g.flag == RANGE_NONE { "tiles of a heap" } else { "one reused tile" }));
                    };
                    let end = g.offset as u64 + if g.flag == RANGE_NONE { g.count as u64 } else { 1 };
                    if end > heap {
                        return Err(format!("range {i}: heap tiles {}..{end} of a heap of {heap}", g.offset));
                    }
                }
                f => return Err(format!("range {i}: flags {f:#x}")),
            }
        }
        if range_tiles != region_tiles {
            return Err(format!("the regions have {region_tiles} tiles and the ranges {range_tiles}"));
        }
    }
    spans.sort_unstable();
    let overlap = spans.windows(2).any(|w| w[1].0 < w[0].1);
    Ok(Notes { overlap })
}

/// Whether a heap with `heap_flags` (D3D12_HEAP_FLAGS) may hold tiles of a resource of
/// `dimension` with `resource_flags` (Err: why not).
pub(crate) fn heap_takes(heap_flags: i32, dimension: i32, resource_flags: i32) -> Result<(), String> {
    const DENY_BUFFERS: i32 = 0x4;
    const DENY_RT_DS_TEXTURES: i32 = 0x40;
    const DENY_NON_RT_DS_TEXTURES: i32 = 0x80;
    // (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET 0x1, ALLOW_DEPTH_STENCIL 0x2)
    let rt_ds = resource_flags & 0x3 != 0;
    if dimension == 1 {
        if heap_flags & DENY_BUFFERS != 0 {
            return Err(format!("a buffer's tiles onto a heap that denies buffers (heap flags {heap_flags:#x})"));
        }
    } else if rt_ds {
        if heap_flags & DENY_RT_DS_TEXTURES != 0 {
            return Err(format!("a render target's or depth buffer's tiles onto a heap that denies them (heap flags {heap_flags:#x})"));
        }
    } else if heap_flags & DENY_NON_RT_DS_TEXTURES != 0 {
        return Err(format!("a texture's tiles onto a heap that denies textures (heap flags {heap_flags:#x})"));
    }
    Ok(())
}

static REFUSED: AtomicU64 = AtomicU64::new(0);
static OVERLAPS: AtomicU64 = AtomicU64::new(0);

/// A tile mapping (`what`) was refused (`why`): a line for the first 16 and at powers of two.
pub(crate) fn refused(what: &str, why: &str) {
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 16 || n.is_power_of_two() {
        crate::xlog_warn!("device calls: {what} refused, not sent ({n} so far, XCL_TILE_CHECK=0: sent anyway): {why}");
    }
}

/// A tile mapping (`what`) maps some tiles twice (sent: the later region wins).
pub(crate) fn overlapped(what: &str) {
    let n = OVERLAPS.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("device calls: {what} maps some tiles twice in one call ({n} such calls so far; sent: the later region wins)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(total: u32) -> impl FnMut(u32) -> Option<SubTiles> {
        move |s| (s == 0).then_some(SubTiles { start: 0, w: total, h: 1, d: 1, packed: false })
    }

    fn region(x: u32, tiles: u32) -> Region {
        Region { x, tiles, ..Default::default() }
    }

    fn range(flag: i32, offset: u32, count: u32) -> Range {
        Range { flag, offset, count }
    }

    #[test]
    fn a_mapping_inside_its_resource_and_heap_goes() {
        let r = check_tiles(16, &mut buffer(16), &[region(0, 4), region(8, 8)], Some(32), &[range(RANGE_NONE, 0, 4), range(RANGE_NONE, 20, 8)]);
        assert_eq!(r, Ok(Notes { overlap: false }));
    }

    #[test]
    fn a_region_past_the_resource_is_refused() {
        let r = check_tiles(16, &mut buffer(16), &[region(10, 8)], Some(32), &[range(RANGE_NONE, 0, 8)]);
        assert!(r.unwrap_err().contains("tiles 10..18 of a resource of 16"));
        let r = check_tiles(16, &mut buffer(16), &[region(16, 1)], Some(32), &[range(RANGE_NONE, 0, 1)]);
        assert!(r.is_err(), "a start past the end");
    }

    #[test]
    fn a_range_past_the_heap_is_refused() {
        let r = check_tiles(16, &mut buffer(16), &[region(0, 8)], Some(32), &[range(RANGE_NONE, 30, 8)]);
        assert!(r.unwrap_err().contains("heap tiles 30..38 of a heap of 32"));
        let r = check_tiles(16, &mut buffer(16), &[region(0, 8)], Some(32), &[range(RANGE_REUSE_SINGLE_TILE, 31, 8)]);
        assert_eq!(r, Ok(Notes::default()), "one reused tile: the last of the heap is in it");
        let r = check_tiles(16, &mut buffer(16), &[region(0, 8)], Some(32), &[range(RANGE_REUSE_SINGLE_TILE, 32, 8)]);
        assert!(r.is_err());
    }

    #[test]
    fn no_tiles_and_counts_that_differ_are_refused() {
        assert!(check_tiles(16, &mut buffer(16), &[region(0, 0)], Some(32), &[]).unwrap_err().contains("no tiles"));
        assert!(check_tiles(16, &mut buffer(16), &[region(0, 4)], Some(32), &[range(RANGE_NONE, 0, 0), range(RANGE_NONE, 0, 4)]).unwrap_err().contains("range 0 has no tiles"));
        assert!(check_tiles(16, &mut buffer(16), &[region(0, 4)], Some(32), &[range(RANGE_NONE, 0, 3)]).unwrap_err().contains("4 tiles and the ranges 3"));
    }

    #[test]
    fn heap_tiles_with_no_heap_are_refused_and_null_ranges_need_none() {
        assert!(check_tiles(16, &mut buffer(16), &[region(0, 4)], None, &[range(RANGE_NONE, 0, 4)]).is_err());
        assert_eq!(check_tiles(16, &mut buffer(16), &[region(0, 4)], None, &[range(RANGE_NULL, 0, 2), range(RANGE_SKIP, 0, 2)]), Ok(Notes::default()));
        assert!(check_tiles(16, &mut buffer(16), &[region(0, 4)], None, &[range(8, 0, 4)]).unwrap_err().contains("flags"));
    }

    #[test]
    fn overlapping_regions_are_noted_and_sent() {
        let r = check_tiles(16, &mut buffer(16), &[region(0, 4), region(2, 4)], Some(32), &[range(RANGE_NONE, 0, 8)]);
        assert_eq!(r, Ok(Notes { overlap: true }));
    }

    #[test]
    fn texture_subresources_are_found_by_their_tiling() {
        // subresource 0: 4x4 tiles from 0; 1: 2x2 from 16; 2: packed, 3 tiles from 20 (23 in all)
        let mut tex = |s: u32| match s {
            0 => Some(SubTiles { start: 0, w: 4, h: 4, d: 1, packed: false }),
            1 => Some(SubTiles { start: 16, w: 2, h: 2, d: 1, packed: false }),
            2 => Some(SubTiles { start: 20, w: 3, h: 1, d: 1, packed: true }),
            _ => None,
        };
        let sub = |sub: u32, tiles: u32| Region { sub, tiles, ..Default::default() };
        assert!(check_tiles(23, &mut tex, &[sub(1, 7)], Some(64), &[]).is_ok(), "on through the packed mips");
        assert!(check_tiles(23, &mut tex, &[sub(1, 8)], Some(64), &[]).is_err());
        assert!(check_tiles(23, &mut tex, &[sub(2, 3)], Some(64), &[]).is_ok());
        assert!(check_tiles(23, &mut tex, &[sub(3, 1)], Some(64), &[]).unwrap_err().contains("subresource 3"));
        let boxed = Region { sub: 0, x: 2, y: 2, tiles: 4, use_box: true, w: 2, h: 2, d: 1, ..Default::default() };
        assert!(check_tiles(23, &mut tex, &[boxed], Some(64), &[]).is_ok());
        assert!(check_tiles(23, &mut tex, &[Region { x: 3, ..boxed }], Some(64), &[]).is_err(), "a box past the subresource's edge");
        assert!(check_tiles(23, &mut tex, &[Region { tiles: 3, ..boxed }], Some(64), &[]).is_err(), "a box of other than its tiles");
        assert!(check_tiles(23, &mut tex, &[Region { sub: 2, x: 0, y: 0, ..boxed }], Some(64), &[]).is_err(), "a box in the packed mips");
    }

    #[test]
    fn heaps_that_deny_a_resource_kind_take_none_of_its_tiles() {
        assert!(heap_takes(0x4, 1, 0).is_err());
        assert!(heap_takes(0xC0, 1, 0).is_ok(), "a buffers-only heap takes buffers");
        assert!(heap_takes(0xC0, 3, 0).is_err(), "and no textures");
        assert!(heap_takes(0x40, 3, 0).is_ok());
        assert!(heap_takes(0x40, 3, 0x1).is_err());
        assert!(heap_takes(0x80, 3, 0x2).is_ok());
    }

    #[test]
    fn spent_text_names_the_longest_calls_first() {
        let mut s = Spent { wall_ns: 905_300_000, user_ns: 20_000_000, kernel_ns: 100_000_000, faults: 7, ..Default::default() };
        s.calls[2 * Op::CreatePlaced as usize] = 700_100_000;
        s.calls[2 * Op::CreatePlaced as usize + 1] = 30;
        s.calls[2 * Op::Map as usize] = 3_000_000;
        s.calls[2 * Op::Map as usize + 1] = 4;
        s.calls[2 * Op::Signal as usize] = 50_000;
        s.calls[2 * Op::Signal as usize + 1] = 9;
        let t = s.text();
        assert!(t.starts_with("device calls in it: CreatePlacedResource 700.1 ms (30), Map 3.0 ms (4); on the CPU 120.0 ms (kernel 100.0) of 905.3 ms; page faults of the process 7"), "{t}");
    }

    #[test]
    fn heap_and_residency_calls_are_kept_apart_from_the_burst() {
        let rare: Vec<Op> = ALL.iter().copied().filter(|op| op.rare()).collect();
        assert_eq!(rare, [Op::CreateHeap, Op::CreateReserved, Op::MakeResident, Op::Evict, Op::EnqueueMakeResident, Op::SetResidencyPriority, Op::ReleaseHeap]);
        assert!([Op::Execute, Op::Signal, Op::Wait, Op::UpdateTileMappings].iter().all(|op| op.always_polled()));
    }

    #[test]
    fn title_execute_tail_preserves_device_calls_and_identifies_physical_chunk() {
        let mut log = Log::new();
        let signal = Entry { op: Op::Signal, args: args(&[0x12340000, 0x650000, 4]), ns: 20, thread: 8, at_ms: 1, hr: 0, before: false };
        log.record(signal);
        for chunk in 1..=TITLE_RING + 1 {
            log.record(Entry {
                op: Op::TitleExecute, args: args(&[0x12340000, chunk as u64, 3, 0x56780000]),
                ..signal
            });
        }
        assert_eq!(log.next, 1);
        assert_eq!(log.ring[0].unwrap().op, Op::Signal);
        assert_eq!(log.title_next, TITLE_RING + 1);
        assert_eq!(describe(&log.title[1].unwrap()), "ExecuteCommandLists (title)(queue 0x12340000, chunk 2, lists 3, first 0x56780000)");
        assert_eq!(log.title[0].unwrap().args[1], (TITLE_RING + 1) as u64);
    }

    #[test]
    fn calls_are_described_with_their_arguments() {
        let e = Entry { op: Op::CreateHeap, args: [0x40_0000, 1, 0, 0xC0, 0, 0, 0, 0, 0, 0], ns: 2_500_000, thread: 7, at_ms: 10, hr: 0x887a0005u32 as i32, before: false };
        assert_eq!(describe(&e), "CreateHeap(bytes 0x400000, type 1, alignment 0, flags 192)");
        assert!(describe_done(&e, 15).ends_with("2.50 ms on thread 7 -> 0x887a0005, 5 ms ago"), "{}", describe_done(&e, 15));
        let x = Entry { op: Op::Execute, args: args(&[0x478de40, 1, 0x1234_5678]), ns: 0, thread: 8, at_ms: 10, hr: 0, before: true };
        assert_eq!(describe_done(&x, 12), "ExecuteCommandLists (XCL's)(queue 0x478de40, lists 1, first 0x12345678) (not sent yet) on thread 8, 2 ms ago");
    }
}

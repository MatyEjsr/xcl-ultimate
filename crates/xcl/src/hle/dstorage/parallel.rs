//! Bounded preparation of file-backed requests. The queue thread owns cancellation checks and
//! retirement, in queue order; workers read and decode into private buffers.
//!
//! By default (`XCL_DS_POOL_ALL`, on) every file request the pool can hold goes to it: plain
//! reads, zlib, BCPack after zlib or alone, into virtual memory or physical pages. The queue's
//! other entries (status, signal, event, refused requests, requests too large for the budget)
//! wait in the same FIFO and run on the queue thread at their turn, while the requests behind
//! them are already read and decoded. `XCL_DS_POOL_ALL=0`: only zlib into virtual memory, and
//! any other entry first waits for all of them (the pool as it was).

use super::{
    bcpack_unpack, cpu_range, dest_checks, in_sparse_memory, note_request, read_exact_at, still_writable, writable, write_page_destination, Entry, FileInner,
    QueueInner, Request, E_ABORT, E_ACCESS_VIOLATION, E_END_OF_FILE, E_FILE_HANDLE, E_ZLIB_DATA,
};
use crate::util::{HRESULT, S_OK};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};
use windows_sys::Win32::Foundation::{E_OUTOFMEMORY, HANDLE};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Decode a zlib stream into a caller-provided contiguous buffer with no output growth.
/// Miniz validates the zlib checksum and uses an inline DecompressorOxide as its codec state.
fn decompress_zlib_into(compressed: &[u8], output: &mut [u8]) -> Result<(), HRESULT> {
    match miniz_oxide::inflate::decompress_slice_iter_to_slice(output, std::iter::once(compressed), true, false) {
        Ok(written) if written == output.len() => Ok(()),
        _ => Err(E_ZLIB_DATA),
    }
}

const CODEC_STATE_BYTES: usize = std::mem::size_of::<miniz_oxide::inflate::core::DecompressorOxide>();

struct StagingBudget {
    max: usize,
    used: Mutex<usize>,
    capacity: Condvar,
    #[cfg(test)]
    metrics: TestCounters,
}

impl StagingBudget {
    /// `bytes` of the budget while no more than `limit` (at most `max`) is in use with them.
    fn try_reserve(self: &Arc<Self>, bytes: usize, limit: usize) -> Option<Reservation> {
        let mut used = self.used.lock().unwrap();
        if bytes > limit.min(self.max).saturating_sub(*used) {
            return None;
        }
        *used += bytes;
        Some(Reservation { budget: Arc::clone(self), bytes })
    }

    fn wait_for_capacity(&self, bytes: usize, limit: usize, closed: &AtomicBool) {
        let used = self.used.lock().unwrap();
        let limit = limit.min(self.max);
        drop(self.capacity.wait_while(used, |used| bytes > limit.saturating_sub(*used) && !closed.load(Ordering::Acquire)).unwrap());
    }

    fn wake_waiters(&self) {
        let _used = self.used.lock().unwrap();
        self.capacity.notify_all();
    }
}

/// Reserved bytes travel with their owners through the decode queue and FIFO retirement.
struct Reservation {
    budget: Arc<StagingBudget>,
    bytes: usize,
}

impl Reservation {
    fn split(&mut self, bytes: usize) -> Self {
        self.bytes -= bytes;
        Self { budget: Arc::clone(&self.budget), bytes }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut used = self.budget.used.lock().unwrap();
        *used -= self.bytes;
        self.budget.capacity.notify_all();
    }
}

struct StagingBuffer {
    bytes: Box<[u8]>,
    // Drop the box before releasing its charge to other queues.
    _allocation: Reservation,
}

#[cfg(test)]
impl Drop for StagingBuffer {
    fn drop(&mut self) {
        self._allocation.budget.metrics.staged.fetch_sub(self.bytes.len(), Ordering::Relaxed);
    }
}

impl StagingBuffer {
    fn new(reservation: Reservation) -> Result<Self, HRESULT> {
        let len = reservation.bytes;
        let bytes = if len == 0 {
            Box::default()
        } else {
            let layout = std::alloc::Layout::array::<u8>(len).map_err(|_| E_OUTOFMEMORY)?;
            // SAFETY: global allocator and the u8 slice's box use the same nonempty
            // layout. alloc_zeroed initializes every byte, and ownership moves to Box.
            let raw = unsafe { std::alloc::alloc_zeroed(layout) };
            if raw.is_null() {
                return Err(E_OUTOFMEMORY);
            }
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(raw, len)) }
        };
        #[cfg(test)]
        {
            let metrics = &reservation.budget.metrics;
            let staged = metrics.staged.fetch_add(len, Ordering::Relaxed) + len;
            metrics.peak_staged.fetch_max(staged, Ordering::Relaxed);
        }
        Ok(Self { bytes, _allocation: reservation })
    }

    /// `bytes` made by a decoder, charged to `reservation` (which covers them) until dropped.
    fn from_vec(bytes: Vec<u8>, reservation: Reservation) -> Self {
        let bytes = bytes.into_boxed_slice();
        #[cfg(test)]
        {
            let metrics = &reservation.budget.metrics;
            let staged = metrics.staged.fetch_add(bytes.len(), Ordering::Relaxed) + bytes.len();
            metrics.peak_staged.fetch_max(staged, Ordering::Relaxed);
        }
        Self { bytes, _allocation: reservation }
    }
}

/// What the pool makes of a request's source bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// zlib, into a buffer of `max(stage1, destination)` bytes (zero past what it inflates to)
    Zlib,
    /// uncompressed: the bytes read are the payload
    Copy,
    /// BCPack (after zlib when `zlib`): blocks rebuilt by `bcpack_unpack`
    Bcpack { zlib: bool },
}

/// How the pool takes a request: what it does, its first stage's size and its staging cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Plan {
    kind: Kind,
    stage1_len: usize,
    cost: usize,
}

/// Whether the pool takes `req` (None: the queue thread runs it) with `max` bytes of staging at
/// most. Without `all`, only zlib into virtual memory, as the pool did first. Memory sources
/// (their bytes may be written by an earlier request still in the pool), the hardware swizzle and
/// BCPack modes without a decoder stay on the queue thread.
fn plan(req: &Request, all: bool, max: usize) -> Option<Plan> {
    if req.memory_source() || req.swizzle() != 0 {
        return None;
    }
    let n = req.destination_size as usize;
    let src = req.source_size as usize;
    let stage1_len = if req.intermediate_size == 0 { n } else { req.intermediate_size as usize };
    let bc = req.bcpack();
    let (kind, cost) = if bc == 0 && req.zlib() {
        if !all && req.dest_physical_pages() {
            return None;
        }
        (Kind::Zlib, src.checked_add(stage1_len.max(n))?.checked_add(CODEC_STATE_BYTES)?)
    } else if !all {
        return None;
    } else if bc == 0 {
        (Kind::Copy, src)
    } else if crate::hle::bcpack::can_decode(bc) {
        // (the inflated stream and the codec state while it is unpacked, then the blocks)
        let stage1 = if req.zlib() { stage1_len.checked_add(CODEC_STATE_BYTES)? } else { 0 };
        (Kind::Bcpack { zlib: req.zlib() }, src.checked_add(stage1)?.checked_add(n)?)
    } else {
        return None;
    };
    (cost <= max).then_some(Plan { kind, stage1_len, cost })
}

/// The payload of a request whose source bytes are `compressed`, as `kind` makes it.
fn prepare(kind: Kind, req: &Request, compressed: StagingBuffer, output: Option<Reservation>, target_size: usize) -> Result<StagingBuffer, HRESULT> {
    match kind {
        Kind::Copy => Ok(compressed),
        Kind::Zlib => {
            let mut output = StagingBuffer::new(output.ok_or(E_ABORT)?)?;
            decompress_zlib_into(&compressed.bytes, &mut output.bytes[..target_size])?;
            Ok(output)
        }
        Kind::Bcpack { zlib } => {
            let output = output.ok_or(E_ABORT)?;
            // the stages in the console's order, with the queue thread's checks (`execute`)
            let stage1: Cow<'_, [u8]> = if zlib {
                let d = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&compressed.bytes, target_size).map_err(|_| E_ZLIB_DATA)?;
                if d.len() != target_size && req.intermediate_size != 0 {
                    return Err(E_ZLIB_DATA);
                }
                Cow::Owned(d)
            } else {
                Cow::Borrowed(&compressed.bytes[..])
            };
            let blocks = bcpack_unpack(req, &stage1, req.destination_size as usize)?;
            Ok(StagingBuffer::from_vec(blocks, output))
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TestEvent {
    BeforeDecode(u64),
    Prepared(u64),
    BeforeRetire(u64),
    Retired(u64),
    BudgetWait,
}

#[cfg(test)]
pub(super) type TestHook = Arc<dyn Fn(TestEvent) + Send + Sync>;

/// Where a task's compressed bytes are read from (by the worker, `read_source`).
struct Source {
    file: Arc<FileInner>,
    /// the request's file handle (the one the title opened), when the worker has none of its own
    handle: Arc<std::fs::File>,
    offset: u64,
}

/// Handles of their own the workers open on a file, by `FileInner::id`: reads of one file on one
/// handle wait for each other (a synchronous handle takes one I/O at a time), so each worker
/// opens the file again to keep several of its reads in flight. At most `OWN_HANDLES` per worker.
const OWN_HANDLES: usize = 16;

thread_local! {
    static OWN: std::cell::RefCell<HashMap<u32, Option<Arc<std::fs::File>>>> = std::cell::RefCell::new(HashMap::new());
}

/// The compressed bytes of `source` into `into`, on this worker's own handle of the file if it
/// could open one (else the request's).
fn read_source(source: &Source, into: &mut [u8]) -> Result<(), HRESULT> {
    let own = OWN.with(|own| {
        let mut own = own.borrow_mut();
        if !own.contains_key(&source.file.id) && own.len() >= OWN_HANDLES {
            own.clear();
        }
        own.entry(source.file.id)
            .or_insert_with(|| String::from_utf16(&source.file.path).ok().and_then(|name| std::fs::File::open(name).ok()).map(Arc::new))
            .clone()
    });
    read_exact_at(own.as_deref().unwrap_or(&source.handle), source.offset, into, source.file.read_bytes.as_deref())
}

struct DecompressTask {
    seq: u64,
    kind: Kind,
    req: Request,
    /// filled by the worker from `source`
    compressed: StagingBuffer,
    source: Source,
    /// the bytes of what the decoder makes (none for a copy: its source bytes are its payload)
    output: Option<Reservation>,
    codec_state: Option<Reservation>,
    target_size: usize,
    tx: mpsc::Sender<DecompressResult>,
    #[cfg(test)]
    hook: Option<TestHook>,
}

struct DecompressResult {
    seq: u64,
    result: Result<StagingBuffer, HRESULT>,
}

/// Lanes of the pool's work by the priority of the DirectStorage queue it came from: low,
/// normal, high, realtime (`DSTORAGE_PRIORITY` -1 … 2).
const LANES: usize = 4;
/// The first lane whose work a worker does above normal thread priority (high and realtime).
const HIGH_LANE: usize = 2;

/// The lane of work from a queue of `priority`; all in one (the pool's FIFO as it was) without
/// `XCL_DS_PRIORITY`.
fn lane(priority: i8, lanes: bool) -> usize {
    if lanes {
        (priority.clamp(-1, 2) + 1) as usize
    } else {
        0
    }
}

/// The staging a queue of `priority` may fill of a budget of `max` bytes: a low or normal queue
/// leaves a quarter to the high and realtime ones (with its look-ahead it could otherwise hold all
/// of it while a high-priority request waits); all of it without `XCL_DS_PRIORITY`.
fn budget_limit(max: usize, priority: i8, lanes: bool) -> usize {
    if lanes && priority < 1 {
        max - max / 4
    } else {
        max
    }
}

/// Work by lane, first in first out within one: the highest lane's first.
struct Lanes<T> {
    lanes: [VecDeque<T>; LANES],
}

impl<T> Lanes<T> {
    fn new() -> Self {
        Self { lanes: std::array::from_fn(|_| VecDeque::new()) }
    }

    fn push(&mut self, lane: usize, item: T) {
        self.lanes[lane.min(LANES - 1)].push_back(item);
    }

    fn pop(&mut self) -> Option<(usize, T)> {
        (0..LANES).rev().find_map(|lane| self.lanes[lane].pop_front().map(|item| (lane, item)))
    }

    fn is_empty(&self) -> bool {
        self.lanes.iter().all(VecDeque::is_empty)
    }
}

struct PoolQueue {
    tasks: Lanes<DecompressTask>,
    shutdown: bool,
}

struct SharedPool {
    queue: Mutex<PoolQueue>,
    work_available: Condvar,
    budget: Arc<StagingBudget>,
    /// work by queue priority, high and realtime above normal thread priority (`XCL_DS_PRIORITY`)
    lanes: bool,
}

pub(super) struct DecompressPool {
    shared: Arc<SharedPool>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// every request it can hold, with the look-ahead past other entries (`XCL_DS_POOL_ALL`)
    all: bool,
}

impl DecompressPool {
    fn new(workers: usize, budget_bytes: usize, all: bool, lanes: bool) -> Option<Arc<Self>> {
        if workers == 0 {
            return None;
        }
        let mut pool = Self {
            shared: Arc::new(SharedPool {
                queue: Mutex::new(PoolQueue { tasks: Lanes::new(), shutdown: false }),
                work_available: Condvar::new(),
                budget: Arc::new(StagingBudget {
                    max: budget_bytes,
                    used: Mutex::new(0),
                    capacity: Condvar::new(),
                    #[cfg(test)]
                    metrics: TestCounters::default(),
                }),
                lanes,
            }),
            workers: Vec::with_capacity(workers),
            all,
        };
        for id in 0..workers {
            let shared = Arc::clone(&pool.shared);
            match std::thread::Builder::new().name(format!("xcl-ds-decomp-{id}")).spawn(move || Self::worker_loop(shared)) {
                Ok(worker) => pool.workers.push(worker),
                Err(err) => {
                    crate::xlog_warn!("DirectStorage: could not start decompression workers ({err}); using sequential requests");
                    return None;
                }
            }
        }
        Some(Arc::new(pool))
    }

    fn worker_loop(shared: Arc<SharedPool>) {
        // (above normal while it works for a high or realtime queue)
        let mut raised = false;
        loop {
            let (lane, task) = {
                let queue = shared.queue.lock().unwrap();
                let mut queue = shared.work_available.wait_while(queue, |q| q.tasks.is_empty() && !q.shutdown).unwrap();
                let Some(task) = queue.tasks.pop() else { break };
                task
            };
            let raise = shared.lanes && lane >= HIGH_LANE;
            if raise != raised {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
                unsafe { SetThreadPriority(GetCurrentThread(), if raise { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL }) };
                raised = raise;
            }
            #[cfg(test)]
            let counters = &shared.budget.metrics;
            let DecompressTask { seq, kind, req, mut compressed, source, output, codec_state, target_size, tx, #[cfg(test)] hook } = task;
            // A worker owns each reservation until the associated allocation goes away.
            // Convert a panicking task into a completion so its queue cannot wait forever.
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                read_source(&source, &mut compressed.bytes)?;
                #[cfg(test)]
                if let Some(hook) = hook {
                    hook(TestEvent::BeforeDecode(seq));
                }
                let _codec_state = codec_state;
                #[cfg(test)]
                counters.started.fetch_add(1, Ordering::Relaxed);
                let result = prepare(kind, &req, compressed, output, target_size);
                #[cfg(test)]
                counters.completed.fetch_add(1, Ordering::Relaxed);
                result
            }))
            .unwrap_or(Err(E_ABORT));
            let _ = tx.send(DecompressResult { seq, result });
        }
    }

    fn dispatch(&self, task: DecompressTask, priority: i8) {
        let mut queue = self.shared.queue.lock().unwrap();
        queue.tasks.push(lane(priority, self.shared.lanes), task);
        self.shared.work_available.notify_one();
    }

    #[cfg(test)]
    fn metrics(&self) -> TestMetrics {
        let budget = &self.shared.budget;
        let counters = &budget.metrics;
        TestMetrics {
            budget_bytes: budget.max,
            current_staging_bytes: counters.staged.load(Ordering::Relaxed),
            peak_staging_bytes: counters.peak_staged.load(Ordering::Relaxed),
            jobs_started: counters.started.load(Ordering::Relaxed),
            jobs_completed: counters.completed.load(Ordering::Relaxed),
            budget_waits: counters.budget_waits.load(Ordering::Relaxed),
        }
    }
}

impl Drop for DecompressPool {
    fn drop(&mut self) {
        self.shared.queue.lock().unwrap().shutdown = true;
        self.shared.work_available.notify_all();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

// The process owns the global pool after its first use. A scoped owner, such as
// an isolated test pool, shuts down and joins its workers on the last drop.
static DECOMPRESS_POOL: OnceLock<Option<Arc<DecompressPool>>> = OnceLock::new();

/// Whether file-backed zlib requests are decoded by the shared pool: yes unless
/// `XCL_DSTORAGE_PARALLEL_DECOMPRESS` is `0` or `false`. Each queue thread decoding its requests
/// one at a time leaves the other cores idle while a title streams its world in.
fn parallel_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|value| value == "0" || value.eq_ignore_ascii_case("false"))
}

/// Whether the pool takes every file request it can hold and looks ahead past the queue's other
/// entries: yes unless `XCL_DS_POOL_ALL` is `0` or `false`. A title that streams its textures into
/// physical pages, with BCPack, or with a status entry after each request otherwise has them
/// read and decoded one at a time on the queue's thread.
fn pool_all_enabled(value: Option<&str>) -> bool {
    !value.is_some_and(|value| value.trim() == "0" || value.trim().eq_ignore_ascii_case("false"))
}

/// Whether the pool's workers take the work of high and realtime queues first, above normal thread
/// priority, and low and normal queues leave a quarter of the staging to them: yes unless
/// `XCL_DS_PRIORITY` is `0` or `false`. One FIFO for all queues lets a background queue's burst
/// hold back the title's urgent reads.
fn priority_enabled(value: Option<&str>) -> bool {
    pool_all_enabled(value)
}

/// `priority_enabled` for this run.
pub(super) fn priority_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| priority_enabled(std::env::var("XCL_DS_PRIORITY").ok().as_deref()))
}

/// The pool's workers and staging budget (MiB) when the environment names none: with every
/// request in the pool (plain reads wait on the disk, a BCPack texture with its inflated stream
/// needs more than 32 MiB), half the logical processors from 4 to 8 and 128 MiB; else 4 and 32.
fn pool_defaults(all: bool, processors: usize) -> (usize, usize) {
    if all {
        ((processors / 2).clamp(4, 8), 128)
    } else {
        (4, 32)
    }
}

pub(super) fn pool_for(queue: &QueueInner) -> Option<Arc<DecompressPool>> {
    if queue.source_memory {
        return None;
    }
    #[cfg(test)]
    if let Some(pool) = queue.pool_override.get() {
        return pool.clone();
    }
    DECOMPRESS_POOL.get_or_init(|| {
        if !parallel_enabled(std::env::var("XCL_DSTORAGE_PARALLEL_DECOMPRESS").ok().as_deref()) {
            return None;
        }
        let all = pool_all_enabled(std::env::var("XCL_DS_POOL_ALL").ok().as_deref());
        let (workers, budget_mib) = pool_defaults(all, std::thread::available_parallelism().map_or(4, |n| n.get()));
        let workers = std::env::var("XCL_DSTORAGE_WORKERS").ok().and_then(|value| value.parse().ok()).unwrap_or(workers).clamp(1, 16);
        let budget_mib = std::env::var("XCL_DSTORAGE_MEMORY_BUDGET_MIB").ok().and_then(|value| value.parse().ok()).unwrap_or(budget_mib).clamp(1, 1024);
        let lanes = priority_on();
        crate::xlog_info!(
            "DirectStorage: decode pool of {workers} workers, {budget_mib} MiB staging: {}; {}",
            if all { "every file request (plain, zlib, BCPack; virtual memory or physical pages), read ahead past status and signal entries (XCL_DS_POOL_ALL=0: zlib into virtual memory only)" } else { "zlib into virtual memory only (XCL_DS_POOL_ALL=0)" },
            if lanes { "high and realtime queues' work first, above normal thread priority, with a quarter of the staging kept for them (XCL_DS_PRIORITY=0: one FIFO)" } else { "one FIFO for all queues (XCL_DS_PRIORITY=0)" }
        );
        DecompressPool::new(workers, budget_mib * 1024 * 1024, all, lanes)
    }).clone()
}

pub(super) fn wake_waiters(_queue: &QueueInner) {
    #[cfg(test)]
    let pool = _queue.pool_override.get().or_else(|| DECOMPRESS_POOL.get());
    #[cfg(not(test))]
    let pool = DECOMPRESS_POOL.get();
    if let Some(Some(pool)) = pool {
        pool.shared.budget.wake_waiters();
    }
}

#[cfg(test)]
#[derive(Default)]
struct TestCounters {
    staged: AtomicUsize,
    peak_staged: AtomicUsize,
    started: AtomicUsize,
    completed: AtomicUsize,
    budget_waits: AtomicUsize,
}

#[cfg(test)]
struct TestMetrics {
    budget_bytes: usize,
    current_staging_bytes: usize,
    peak_staging_bytes: usize,
    jobs_started: usize,
    jobs_completed: usize,
    budget_waits: usize,
}

struct InFlightTask {
    seq: u64,
    req: Request,
    file: Option<Arc<FileInner>>,
    /// the destination page list snapshot taken at enqueue (`Entry::Request`)
    dest_pages: Option<Vec<usize>>,
    dest_on_stack: bool,
    /// started while an entry before it was still to run (the look-ahead): a cancel that comes
    /// before it retires still drops it, as when it would only have started after that entry
    recheck: bool,
}

/// An entry of the queue on its way through the pipeline, in queue order.
enum Slot {
    /// a request the pool prepares (or that failed before a worker took it)
    Pooled(InFlightTask),
    /// any other entry: run on the queue thread at its turn (`QueueInner::run_entry`)
    Inline(Entry),
}

/// The most entries a queue keeps in its pipeline before it waits for the oldest (the staging
/// budget bounds the bytes, this the bookkeeping of many small requests and entries).
const LOOKAHEAD_MOST: usize = 512;

/// What the pool did, for the activity line (`line`) and the log: requests prepared by kind,
/// those to physical pages, those started ahead of an entry still to run, requests the queue
/// thread ran itself (too large for the budget, memory sources, …), requests cancelled after they
/// were started ahead, and the microseconds queue threads waited for a worker.
#[derive(Clone, Copy)]
#[repr(usize)]
enum Stat {
    Copy,
    Zlib,
    Bcpack,
    Pages,
    Ahead,
    Inline,
    CancelledLate,
    WaitUs,
    /// from high and realtime queues, taken first (`XCL_DS_PRIORITY`)
    High,
    /// destination checks the working set answered (`super::writable`)
    WsChecks,
    /// destination checks left to VirtualQuery, and their microseconds
    QueryChecks,
    QueryUs,
}

pub(super) const STATS: usize = 12;
static POOL_STATS: [AtomicU64; STATS] = [const { AtomicU64::new(0) }; STATS];

fn count(stat: Stat, n: u64) {
    POOL_STATS[stat as usize].fetch_add(n, Ordering::Relaxed);
}

/// The pool's counters so far (`line`), with the destination checks of all queues.
pub(super) fn counters() -> [u64; STATS] {
    let checks = dest_checks();
    std::array::from_fn(|i| match i {
        i if i == Stat::WsChecks as usize => checks[0],
        i if i == Stat::QueryChecks as usize => checks[1],
        i if i == Stat::QueryUs as usize => checks[2],
        i => POOL_STATS[i].load(Ordering::Relaxed),
    })
}

/// One line of what the pool did between two `counters` (None: nothing).
pub(super) fn line(now: &[u64; STATS], before: &[u64; STATS]) -> Option<String> {
    let d: [u64; STATS] = std::array::from_fn(|i| now[i].saturating_sub(before[i]));
    let pooled = d[Stat::Copy as usize] + d[Stat::Zlib as usize] + d[Stat::Bcpack as usize];
    let checks = d[Stat::WsChecks as usize] + d[Stat::QueryChecks as usize];
    if pooled + d[Stat::Inline as usize] + checks == 0 {
        return None;
    }
    Some(format!(
        "{pooled} requests prepared by the workers ({} plain, {} zlib, {} BCPack; {} into physical pages, {} ahead of a status, signal or event still to run, {} from high or realtime queues first), {} run on the queue thread, {} cancelled after an early start; queue threads waited {:.1} ms for workers",
        d[Stat::Copy as usize],
        d[Stat::Zlib as usize],
        d[Stat::Bcpack as usize],
        d[Stat::Pages as usize],
        d[Stat::Ahead as usize],
        d[Stat::High as usize],
        d[Stat::Inline as usize],
        d[Stat::CancelledLate as usize],
        d[Stat::WaitUs as usize] as f64 / 1000.0,
    ) + &format!(
        "; destinations checked {} times in the working set, {} by VirtualQuery ({:.1} ms)",
        d[Stat::WsChecks as usize],
        d[Stat::QueryChecks as usize],
        d[Stat::QueryUs as usize] as f64 / 1000.0,
    ))
}

/// The totals in the log now and then (at 1024 prepared requests and each power of two after),
/// so a run without `XCL_ACTIVITY` shows them too.
fn note_prepared(kind: Kind, pages: bool, ahead: bool, high: bool) {
    count(
        match kind {
            Kind::Copy => Stat::Copy,
            Kind::Zlib => Stat::Zlib,
            Kind::Bcpack { .. } => Stat::Bcpack,
        },
        1,
    );
    if pages {
        count(Stat::Pages, 1);
    }
    if ahead {
        count(Stat::Ahead, 1);
    }
    if high {
        count(Stat::High, 1);
    }
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n >= 1024 && n.is_power_of_two() {
        if let Some(l) = line(&counters(), &[0; STATS]) {
            crate::xlog_info!("DirectStorage pool so far: {l}");
        }
    }
}

struct Pipeline<'a> {
    queue: &'a QueueInner,
    pool: Arc<DecompressPool>,
    tx: mpsc::Sender<DecompressResult>,
    rx: mpsc::Receiver<DecompressResult>,
    in_flight: VecDeque<Slot>,
    completed: HashMap<u64, Result<StagingBuffer, HRESULT>>,
    outstanding_workers: usize,
    /// `Slot::Inline` entries in `in_flight`
    inline: usize,
    /// `Slot::Pooled` tasks in `in_flight` with `recheck`
    rechecks: usize,
}

impl<'a> Pipeline<'a> {
    fn new(queue: &'a QueueInner, pool: Arc<DecompressPool>) -> Self {
        let (tx, rx) = mpsc::channel();
        Self { queue, pool, tx, rx, in_flight: VecDeque::new(), completed: HashMap::new(), outstanding_workers: 0, inline: 0, rechecks: 0 }
    }

    /// The staging this queue may fill (`budget_limit`).
    fn limit(&self) -> usize {
        budget_limit(self.pool.shared.budget.max, self.queue.priority, self.pool.shared.lanes)
    }

    /// Whether a cancel check may forget the rules older requests need: not while an entry or a
    /// request started ahead is still to be checked at its turn.
    fn may_prune(&self) -> bool {
        self.inline == 0 && self.rechecks == 0
    }

    fn retire_ready(&mut self, since_status: &mut HRESULT) {
        loop {
            match self.in_flight.front() {
                None => break,
                Some(Slot::Inline(_)) => {
                    let Some(Slot::Inline(entry)) = self.in_flight.pop_front() else { unreachable!() };
                    self.inline -= 1;
                    // (it sees a closed queue itself)
                    self.queue.run_entry(entry, since_status, None);
                }
                Some(Slot::Pooled(front)) => {
                    let Some(result) = self.completed.remove(&front.seq) else { break };
                    let Some(Slot::Pooled(task)) = self.in_flight.pop_front() else { unreachable!() };
                    if task.recheck {
                        self.rechecks -= 1;
                    }
                    if !self.queue.closed.load(Ordering::Acquire) {
                        self.retire_one(task, result, since_status);
                    }
                }
            }
        }
    }

    fn accept(&mut self, result: DecompressResult, since_status: &mut HRESULT) {
        let seq = result.seq;
        self.outstanding_workers -= 1;
        self.completed.insert(seq, result.result);
        self.retire_ready(since_status);
        #[cfg(test)]
        notify_test(self.queue, TestEvent::Prepared(seq));
    }

    fn collect_ready(&mut self, since_status: &mut HRESULT) {
        self.retire_ready(since_status);
        while let Ok(result) = self.rx.try_recv() {
            self.accept(result, since_status);
        }
    }

    fn wait_for_result(&mut self, since_status: &mut HRESULT) {
        // All dispatched workers send a completion even if an individual decoder panics.
        // In particular, do not block on this channel for a queue containing only ready errors.
        if self.outstanding_workers != 0 {
            let t = std::time::Instant::now();
            if let Ok(result) = self.rx.recv() {
                count(Stat::WaitUs, t.elapsed().as_micros() as u64);
                self.accept(result, since_status);
                return;
            }
            self.outstanding_workers = 0;
        }
        for slot in &self.in_flight {
            if let Slot::Pooled(task) = slot {
                self.completed.entry(task.seq).or_insert(Err(E_ABORT));
            }
        }
        self.retire_ready(since_status);
    }

    fn reserve(&mut self, cost: usize, since_status: &mut HRESULT) -> Option<Reservation> {
        loop {
            self.collect_ready(since_status);
            if self.queue.closed.load(Ordering::Acquire) {
                return None;
            }
            let limit = self.limit();
            let budget = &self.pool.shared.budget;
            if let Some(reservation) = budget.try_reserve(cost, limit) {
                return Some(reservation);
            }
            #[cfg(test)]
            {
                budget.metrics.budget_waits.fetch_add(1, Ordering::Relaxed);
                notify_test(self.queue, TestEvent::BudgetWait);
            }
            if self.in_flight.is_empty() {
                // With no local reservations left, another queue owns the bytes.
                budget.wait_for_capacity(cost, limit, &self.queue.closed);
            } else {
                self.wait_for_result(since_status);
            }
        }
    }

    fn drain(&mut self, since_status: &mut HRESULT) {
        if self.in_flight.is_empty() {
            return;
        }
        self.collect_ready(since_status);
        while !self.in_flight.is_empty() {
            self.wait_for_result(since_status);
        }
    }

    /// Wait for the oldest entries while the pipeline holds `LOOKAHEAD_MOST` (look-ahead only).
    fn bound(&mut self, since_status: &mut HRESULT) {
        if !self.pool.all {
            return;
        }
        while self.in_flight.len() >= LOOKAHEAD_MOST {
            self.collect_ready(since_status);
            if self.in_flight.len() >= LOOKAHEAD_MOST {
                self.wait_for_result(since_status);
            }
        }
    }

    /// The next entry of the queue: a request the pool takes goes to a worker, any other entry
    /// waits for its turn in the pipeline (or, without the look-ahead, for all before it).
    fn push(&mut self, entry: Entry, since_status: &mut HRESULT) {
        let max = self.limit();
        let planned = match &entry {
            Entry::Request { req, .. } => plan(req, self.pool.all, max),
            _ => None,
        };
        match (entry, planned) {
            (Entry::Request { seq, req, file, dest_pages, dest_on_stack, .. }, Some(plan)) => {
                if !self.queue.closed.load(Ordering::Acquire) {
                    self.start(InFlightTask { seq, req, file, dest_pages, dest_on_stack, recheck: false }, plan, since_status);
                }
            }
            (entry, _) if self.pool.all => {
                if matches!(entry, Entry::Request { .. }) {
                    count(Stat::Inline, 1);
                }
                self.bound(since_status);
                self.in_flight.push_back(Slot::Inline(entry));
                self.inline += 1;
                self.retire_ready(since_status);
            }
            (entry, _) => {
                self.drain(since_status);
                self.queue.run_entry(entry, since_status, None);
            }
        }
    }

    fn start(&mut self, mut task: InFlightTask, plan: Plan, since_status: &mut HRESULT) {
        let seq = task.seq;
        let req = task.req;
        if self.queue.cancelled(seq, req.tag, self.may_prune()) {
            return;
        }
        self.bound(since_status);
        let Some(mut reservation) = self.reserve(plan.cost, since_status) else { return };
        // A request waiting for budget has not started. Check once more before preparing it;
        // one started behind an entry still to run is checked again when it retires.
        if self.queue.closed.load(Ordering::Acquire) || self.queue.cancelled(seq, req.tag, self.may_prune()) {
            return;
        }
        task.recheck = self.inline > 0;
        note_request(&req);
        let loaded = (|| {
            let n = req.destination_size as usize;
            // (a page list is read when the request retires, `write_page_destination`)
            if !req.dest_physical_pages() {
                let at = cpu_range(req.destination as usize, n).ok_or(E_ACCESS_VIOLATION)?;
                if !in_sparse_memory(at, n) && !writable(at, n) {
                    return Err(E_ACCESS_VIOLATION);
                }
            }
            let file = task.file.clone().ok_or(E_FILE_HANDLE)?;
            let handle = file.handle().ok_or(E_FILE_HANDLE)?;
            // A range past the end of the file fails here, as when this thread read it: no worker
            // takes it (the worker's read reports any other error).
            if handle.metadata().is_ok_and(|meta| req.offset.saturating_add(req.source_size as u64) > meta.len()) {
                return Err(E_END_OF_FILE);
            }
            let input = StagingBuffer::new(reservation.split(req.source_size as usize))?;
            Ok((input, Source { file, handle, offset: req.offset }))
        })();
        let recheck = task.recheck;
        let pages = req.dest_physical_pages();
        self.in_flight.push_back(Slot::Pooled(task));
        if recheck {
            self.rechecks += 1;
        }
        match loaded {
            Ok((compressed, source)) => {
                note_prepared(plan.kind, pages, recheck, self.pool.shared.lanes && lane(self.queue.priority, true) >= HIGH_LANE);
                let codec_state = matches!(plan.kind, Kind::Zlib | Kind::Bcpack { zlib: true }).then(|| reservation.split(CODEC_STATE_BYTES));
                let output = (plan.kind != Kind::Copy).then_some(reservation);
                self.outstanding_workers += 1;
                self.pool.dispatch(DecompressTask {
                    seq,
                    kind: plan.kind,
                    req,
                    compressed,
                    source,
                    output,
                    codec_state,
                    target_size: plan.stage1_len,
                    tx: self.tx.clone(),
                    #[cfg(test)]
                    hook: self.queue.test_hook.get().cloned(),
                }, self.queue.priority);
            }
            Err(hr) => {
                self.completed.insert(seq, Err(hr));
                drop(reservation);
            }
        }
    }

    fn retire_one(&self, task: InFlightTask, result: Result<StagingBuffer, HRESULT>, since_status: &mut HRESULT) {
        #[cfg(test)]
        notify_test(self.queue, TestEvent::BeforeRetire(task.seq));
        // (cancelled since it was started ahead: dropped without an error, as at its start)
        if task.recheck && self.queue.cancelled(task.seq, task.req.tag, false) {
            count(Stat::CancelledLate, 1);
            #[cfg(test)]
            notify_test(self.queue, TestEvent::Retired(task.seq));
            return;
        }
        let result = result.and_then(|payload| {
            let n = task.req.destination_size as usize;
            if task.req.dest_physical_pages() {
                // (the list the title has now, as the queue thread reads it when it runs one)
                return unsafe { write_page_destination(&task.req, task.dest_pages.as_deref(), task.dest_on_stack, &payload.bytes[..n]) };
            }
            // (a GPU view's bytes go to its CPU view; the pair may have gone meanwhile)
            let at = cpu_range(task.req.destination as usize, n).ok_or(E_ACCESS_VIOLATION)?;
            // The title can unmap the destination while a decoder runs. The late
            // check resolves lazy pages, and the kernel copy handles a subsequent unmap.
            if (in_sparse_memory(at, n) || still_writable(at, n)) && (n == 0 || write_destination(at, &payload.bytes[..n])) {
                crate::hle::d3d12x::title_textures::note_known_write(at, n);
                Ok(())
            } else {
                Err(E_ACCESS_VIOLATION)
            }
        });
        if let Err(hr) = result {
            self.queue.update_error(hr, task.req, task.file.as_deref(), since_status);
        }
        #[cfg(test)]
        notify_test(self.queue, TestEvent::Retired(task.seq));
    }
}

#[link(name = "ntdll", kind = "raw-dylib")]
extern "system" {
    fn NtWriteVirtualMemory(process: HANDLE, at: *mut c_void, data: *const c_void, len: usize, done: *mut usize) -> i32;
}

fn write_destination(at: usize, bytes: &[u8]) -> bool {
    // (the kernel copy fails on a read-only block of the watch trap instead of faulting: given
    // back and kept writable until it is done)
    let _trap = crate::hle::d3d12x::watch_trap::guard(at, bytes.len());
    let (mut done, t) = (0, crate::hle::vm_stats::start());
    // Use the current-process handle so an access fault is returned as a status.
    let status = unsafe {
        NtWriteVirtualMemory(GetCurrentProcess(), at as *mut c_void, bytes.as_ptr().cast(), bytes.len(), &mut done)
    };
    crate::hle::vm_stats::done(t, crate::hle::vm_stats::Kind::Copy, bytes.len());
    status >= 0 && done == bytes.len()
}

#[cfg(test)]
fn notify_test(queue: &QueueInner, event: TestEvent) {
    if let Some(hook) = queue.test_hook.get() {
        hook(event);
    }
}

/// The queue thread's loop: each entry in queue order through the pipeline. Without the
/// look-ahead (`XCL_DS_POOL_ALL=0`) only file-backed zlib with a virtual destination uses the pool,
/// and the pipeline drains before handling any other entry or ending a batch, so retirement,
/// statuses and fences retain upstream FIFO semantics even if the producer never submits again.
/// With it, every entry keeps its place in the pipeline's FIFO (statuses, signals and events run
/// when all before them have retired) and the thread waits for workers only when no batch is
/// waiting, so a submit that comes while the pool works joins in at once.
pub(super) fn run(queue: &QueueInner, pool: Arc<DecompressPool>, rx: mpsc::Receiver<Vec<Entry>>) {
    let all = pool.all;
    let mut pipeline = Pipeline::new(queue, pool);
    let mut since_status = S_OK;
    if !all {
        for batch in rx {
            for entry in batch {
                pipeline.push(entry, &mut since_status);
            }
            pipeline.drain(&mut since_status);
        }
        return;
    }
    loop {
        let batch = if pipeline.in_flight.is_empty() {
            match rx.recv() {
                Ok(batch) => batch,
                Err(_) => break,
            }
        } else {
            match rx.try_recv() {
                Ok(batch) => batch,
                Err(mpsc::TryRecvError::Empty) => {
                    pipeline.wait_for_result(&mut since_status);
                    continue;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    pipeline.drain(&mut since_status);
                    break;
                }
            }
        };
        for entry in batch {
            pipeline.push(entry, &mut since_status);
        }
        pipeline.collect_ready(&mut since_status);
    }
}

#[cfg(test)]
#[path = "parallel_tests.rs"]
mod tests;

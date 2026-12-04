//! Write32/64BitValueBottomOfPipeX into memory the GPU does not see: done by the CPU once the GPU
//! has finished the work before them.
//!
//! A console title marks its GPU progress with bottom-of-pipe writes into its own memory and
//! waits on them (a retail game: plain `VirtualAlloc` memory, outside XCL's unified memory).
//! The PC GPU cannot write there; dropped, the title waited for ever after its second frame.
//! Here each queue gets a fence and completion worker of XCL's: after a submission whose lists
//! carry such writes the queue signals its fence, and its worker thread does the writes in
//! submission order when the GPU is there – what bottom of pipe means, without one stalled queue
//! blocking another queue's writes.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows_sys::Win32::System::Threading as th;

/// A bottom-of-pipe write into memory outside unified memory, applied by the CPU once the
/// queue's fence reaches the submission that recorded it.
#[derive(Clone)]
pub(super) enum Write {
    /// Immediate dwords to store starting at `va`.
    Immediate(usize, Vec<u32>),
    /// A 64-bit value resolved by the GPU into a persistently mapped READBACK buffer slot
    /// (`src`), copied atomically to `va` once the queue's fence completes. Holding `_buf` keeps
    /// the mapping alive until the worker finishes.
    ReadbackU64 { va: usize, src: usize, _buf: ID3D12Resource },
}

struct Job {
    fence: ID3D12Fence,
    value: u64,
    writes: Vec<Write>,
    done: Option<mpsc::Sender<()>>,
    queued: Instant,
    warned: bool,
}

// SAFETY: the fence is a free-threaded COM object; the writes are plain data
unsafe impl Send for Job {}

/// queue → its fence, the last value signalled, and its dedicated completion worker
struct QueueFence {
    fence: ID3D12Fence,
    value: u64,
    tx: mpsc::Sender<Job>,
    failed: bool,
}

unsafe impl Send for QueueFence {}

static FENCES: Mutex<Option<HashMap<usize, QueueFence>>> = Mutex::new(None);
static NEXT_WORKER_ID: AtomicU32 = AtomicU32::new(0);

/// Forget a retired queue's cached fence and worker channel before its address can be reused.
/// Submitted jobs own fence clones, so extracting this entry cannot let their writes run early;
/// dropping its sender lets the queue's worker exit once its queued writes drain.
pub(super) fn forget_queue(id: super::present::QueueId) {
    forget_raw(id.raw());
}

/// `forget_queue` by the queue's raw address.
fn forget_raw(queue: usize) {
    let gone = {
        let mut fences = FENCES.lock().unwrap();
        fences.as_mut().and_then(|fences| fences.remove(&queue))
    };
    drop(gone);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProducerStatus { Pending, Complete, Removed }

fn completion(completed: u64, wanted: u64) -> ProducerStatus {
    if completed == u64::MAX { ProducerStatus::Removed }
    else if completed >= wanted { ProducerStatus::Complete }
    else { ProducerStatus::Pending }
}

// Completion safety from #3104; wakeups and timeouts only request another fence observation.
fn wait_for_producer(wanted: u64, mut poll: impl FnMut() -> u64, mut wait: impl FnMut()) -> ProducerStatus {
    loop {
        let state = completion(poll(), wanted);
        if state != ProducerStatus::Pending { return state; }
        wait();
    }
}

fn keep_if_marked<T>(work: T, marked: bool) -> Option<T> {
    if marked { Some(work) } else { std::mem::forget(work); None }
}

fn send_or_retain<T>(sender: &mpsc::Sender<T>, work: T) -> bool {
    match sender.send(work) {
        Ok(()) => true,
        Err(e) => { std::mem::forget(e.0); false }
    }
}

fn mark_submission(value: &mut u64, failed: &mut bool, signal: impl FnOnce(u64) -> bool) -> bool {
    if *failed { return false; }
    let marked = value.checked_add(1).filter(|v| *v != u64::MAX).is_some_and(|next| {
        *value = next;
        signal(next)
    });
    *failed = !marked;
    marked
}

/// A queue's own worker: it does that queue's writes in submission order, so a queue still
/// waiting on its GPU work does not hold back the writes of another queue that is done.
fn spawn_queue_worker() -> mpsc::Sender<Job> {
    let (tx, rx) = mpsc::channel::<Job>();
    let id = NEXT_WORKER_ID.fetch_add(1, Ordering::Relaxed);
    let spawned = std::thread::Builder::new().name(format!("xcl-cpu-writes-{id}")).spawn(move || unsafe {
        // Title threads spin on the values written here (`xcl-fences` has why it is high).
        th::SetThreadPriority(th::GetCurrentThread(), th::THREAD_PRIORITY_HIGHEST);
        let event = th::CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
        let mut removed = false;
        for job in rx {
            // Protect the current in-flight payload if the worker unwinds before completion.
            let mut job = std::mem::ManuallyDrop::new(job);
            if !removed {
                let fence = job.fence.clone();
                let value = job.value;
                let mut registered = false;
                let mut event_failed = event.is_null();
                let state = wait_for_producer(value, || {
                    let done = super::real::fence_completed(&fence);
                    let state = completion(done, value);
                    if state != ProducerStatus::Complete && !job.warned
                        && (state == ProducerStatus::Removed || job.queued.elapsed() >= Duration::from_secs(10)) {
                        job.warned = true;
                        crate::xlog_warn!("D3D12.X: holding {} CPU writes on worker {id}: producer {:?}, fence at {done}, wanted {value}", job.writes.len(), state);
                    }
                    done
                }, || {
                    if !event_failed && !registered {
                        event_failed = th::ResetEvent(event) == 0
                            || fence.SetEventOnCompletion(value, HANDLE(event as *mut c_void)).is_err();
                        registered = !event_failed;
                    }
                    if event_failed {
                        std::thread::sleep(Duration::from_millis(2));
                    } else {
                        let wake = th::WaitForSingleObject(event, 50);
                        event_failed = wake != windows_sys::Win32::Foundation::WAIT_OBJECT_0
                            && wake != windows_sys::Win32::Foundation::WAIT_TIMEOUT;
                    }
                });
                removed = state == ProducerStatus::Removed;
            }
            let job = std::mem::ManuallyDrop::into_inner(job);
            if removed {
                // No completion receipt on removal. Retain each payload once, without scanning
                // prior jobs or preventing this queue's channel from draining on retirement.
                drop(job.done);
                std::mem::forget(job.writes);
                continue;
            }
            for w in &job.writes {
                match w {
                    Write::Immediate(va, words) => write_now(*va, words),
                    Write::ReadbackU64 { va, src, .. } => {
                        let value = (*(*src as *const AtomicU64)).load(Ordering::Acquire);
                        write_u64_now(*va, value);
                    }
                }
            }
            if let Some(done) = job.done { let _ = done.send(()); }
        }
        // After removal an outstanding registration is not proved complete either.
        // Keep its event alive with the retained in-flight payloads until process exit.
        if !event.is_null() && !removed {
            windows_sys::Win32::Foundation::CloseHandle(event);
        }
    });
    if let Err(e) = spawned {
        crate::xlog_error!("D3D12.X: no thread for the writes after the GPU: {e}");
    }
    tx
}

/// Where the CPU writes for the GPU at `va`: at the CPU view behind a GPU view of the title's
/// memory in a view window (the CPU cannot touch the GPU view; its tiles show the CPU view, and
/// the write reaches them as any CPU write does), else at `va`.
fn cpu_at(va: usize) -> usize {
    cpu_at_in(va, |a| super::view_want::is_view(a as u64))
}

/// `cpu_at`, with `in_view` saying which addresses lie in a view window.
fn cpu_at_in(va: usize, in_view: impl Fn(usize) -> bool) -> usize {
    if in_view(va) {
        super::view_want::cpu(va as u64) as usize
    } else {
        va
    }
}

/// The dwords at `va`, if the memory is still there and writable.
unsafe fn write_now(va: usize, words: &[u32]) {
    write_now_in(va, words, &|a, n| if super::view_want::is_view(a as u64) { super::view_want::cpu_run(a as u64, n as u64).map(|c| c as usize) } else { Some(a) });
}

/// `write_now`, with `run` giving where the CPU writes `[a, a + n)` (`cpu_at`) when that is one
/// piece, None when the range covers pages of a GPU view kept apart (the queue's page mappings):
/// then the dwords are written in two calls, split at the first 64 KiB page boundary, each part
/// where its own pages are.
unsafe fn write_now_in(va: usize, words: &[u32], run: &dyn Fn(usize, usize) -> Option<usize>) {
    let bytes = 4 * words.len();
    let asked = va;
    let Some(va) = run(va, bytes) else {
        let first = ((va | 0xFFFF) - va + 1).div_ceil(4);
        if first < words.len() {
            write_now_in(va, &words[..first], run);
            write_now_in(va + 4 * first, &words[first..], run);
        }
        return;
    };
    if !crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(va, bytes)) && !writable_now(va, bytes) {
        return;
    }
    for (i, &w) in words.iter().enumerate() {
        (*((va + 4 * i) as *const AtomicU32)).store(w, Ordering::Release);
    }
    note_placed(asked, va, bytes);
}

/// A write for the GPU at `va` was made at `at`, where XCL keeps the page the queue's page
/// mappings put at `va` (`kernelx::mirrors`): it is told as XCL's own write there
/// (`title_textures::note_known_write`) – that place may be a home, which is not write-watched,
/// and the tiles and textures that show the page would not see it. One atomic load while nothing
/// is mapped.
fn note_placed(va: usize, at: usize, bytes: usize) {
    use crate::hle::kernelx::mirrors::{any_mapped, shows, Shows};
    if at != va && any_mapped() && matches!(shows(va), Shows::Page { .. }) {
        super::title_textures::note_known_write(at, bytes);
    }
}

/// Whether `[va, va + 8)` is 8-byte aligned, committed, and writable without `PAGE_GUARD`.
unsafe fn u64_writable_now(va: usize) -> bool {
    if va == 0 || !va.is_multiple_of(8) {
        return false;
    }
    let Some(end) = va.checked_add(8) else { return false };
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(va, 8)) {
        return true;
    }
    writable_now(va, end - va)
}

/// `XCL_CPU_WRITES_QUERY=1`: the old checks – a VirtualQuery when a write is recorded and another
/// before it is made – in place of the working set first (`writable`, `writable_now`).
fn query_always() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_CPU_WRITES_QUERY").is_ok_and(|v| v.trim() == "1"))
}

/// What one page's working-set flags (`PSAPI_WORKING_SET_EX_BLOCK`) say about writing it: bit 0
/// Valid (the page is in the working set), bits 4-14 Win32Protection, bit 31 Bad. Some(true): a
/// valid page, read-write or execute-read-write without `PAGE_GUARD`; Some(false): a valid page
/// the CPU may not write (read-only, write-copy, no access, guard); None: the working set does
/// not say – the page is not resident (paged out, never touched, decommitted or free; a guard
/// page is never valid until its guard is gone) or marked bad. Shared, ShareCount and Locked do
/// not change what a write may do.
fn page_writable(flags: usize) -> Option<bool> {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_READWRITE};
    let protect = (flags >> 4 & 0x7FF) as u32;
    if flags & 1 == 0 || flags & 1 << 31 != 0 || protect == 0 {
        return None;
    }
    Some(protect & PAGE_GUARD == 0 && matches!(protect & 0xFF, PAGE_READWRITE | PAGE_EXECUTE_READWRITE))
}

/// `page_writable` of all the pages of a range: Some(false) if one may not be written, Some(true)
/// if all may, else None.
fn pages_writable(flags: impl IntoIterator<Item = usize>) -> Option<bool> {
    let mut all = Some(true);
    for f in flags {
        match page_writable(f) {
            Some(false) => return Some(false),
            None => all = None,
            Some(true) => {}
        }
    }
    all
}

/// `pages_writable` of `[va, va + bytes)` from one `QueryWorkingSetEx` (as
/// `frame::resident_and_writable`): it does not walk the address space as VirtualQuery does, and
/// touches no page. None for a range of more than 16 pages or a failed query.
fn working_set_writable(va: usize, bytes: usize) -> Option<bool> {
    use crate::hle::vm_stats::os::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION;
    const MAX_PAGES: usize = 16;
    let end = va.checked_add(bytes.max(1))?;
    let first = va >> 12;
    let pages = ((end - 1) >> 12) - first + 1;
    if pages > MAX_PAGES {
        return None;
    }
    let mut ws: [PSAPI_WORKING_SET_EX_INFORMATION; MAX_PAGES] = unsafe { std::mem::zeroed() };
    for (k, e) in ws[..pages].iter_mut().enumerate() {
        e.VirtualAddress = ((first + k) << 12) as *mut c_void;
    }
    let size = std::mem::size_of_val(&ws[..pages]) as u32;
    if unsafe { K32QueryWorkingSetEx(th::GetCurrentProcess(), ws.as_mut_ptr() as *mut c_void, size) } == 0 {
        return None;
    }
    pages_writable(ws[..pages].iter().map(|e| unsafe { e.VirtualAttributes.Flags }))
}

/// Whether VirtualQuery finds `[va, va + bytes)` in one committed region, read-write or
/// execute-read-write, and (`refuse_guard`: before a write is made) without `PAGE_GUARD`.
unsafe fn query_writable(va: usize, bytes: usize, refuse_guard: bool) -> bool {
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_READWRITE};
    let Some(end) = va.checked_add(bytes) else { return false };
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT {
        return false;
    }
    (!refuse_guard || m.Protect & PAGE_GUARD == 0)
        && m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
        && (m.BaseAddress as usize).saturating_add(m.RegionSize) >= end
}

/// Whether the worker may write `[va, va + bytes)` now: the working set answers for resident
/// pages; a page it does not know (valid but paged out or never touched, a guard page, gone) is
/// left to VirtualQuery, so a committed page that is not resident is still written and a guard
/// or read-only one is not.
unsafe fn writable_now(va: usize, bytes: usize) -> bool {
    // (the GPU's work lands here: never a read-only block of the watch trap)
    super::watch_trap::gpu_lands(va, bytes);
    if !query_always() {
        if let Some(ok) = working_set_writable(va, bytes) {
            return ok;
        }
    }
    query_writable(va, bytes, true)
}

/// An 8-byte aligned 64-bit value at `va`, if the memory is still there and writable.
unsafe fn write_u64_now(va: usize, value: u64) {
    let (asked, va) = (va, cpu_at(va));
    if u64_writable_now(va) {
        (*(va as *const AtomicU64)).store(value, Ordering::Release);
        note_placed(asked, va, 8);
    }
}

/// Advance an 8-byte aligned 64-bit value at `va` to at least `value` (`fetch_max`), if the memory
/// is still committed and writable (a GPU view's at its CPU view, `cpu_at`). Best-effort check
/// before the atomic write (same TOCTOU trade-off as `write_u64_now`: a concurrent title decommit
/// between check and store is unguarded).
pub(super) unsafe fn max_u64_now(va: usize, value: u64) {
    let (asked, va) = (va, cpu_at(va));
    if u64_writable_now(va) {
        (*(va as *const AtomicU64)).fetch_max(value, Ordering::AcqRel);
        note_placed(asked, va, 8);
    }
}

/// Whether `[va, va + bytes)` is memory the CPU can write for the GPU later (a GPU view's at its
/// CPU view, `cpu_at`). Not a safety check – the worker checks again before each write
/// (`writable_now`) – so the recording thread asks only the working set: false for a resident
/// page the CPU may not write, true otherwise (a page it does not know is queued, and written or
/// not by the worker). `XCL_CPU_WRITES_QUERY=1`: VirtualQuery decides, as before.
pub(super) fn writable(va: usize, bytes: usize) -> bool {
    let va = cpu_at(va);
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(va, bytes)) {
        return true;
    }
    crate::hle::kernelx::lazy::ensure(va, bytes);
    super::watch_trap::gpu_lands(va, bytes);
    if query_always() {
        // (a guard page is queued, as before: the worker checks for the guard before it writes)
        return unsafe { query_writable(va, bytes, false) };
    }
    va != 0 && va.checked_add(bytes).is_some() && working_set_writable(va, bytes) != Some(false)
}

/// Receipt published only after the worker has applied every deferred store in a submission.
pub(super) struct Completion(mpsc::Receiver<()>);

impl Completion {
    pub(super) fn wait(self) -> bool {
        let _stall = crate::stall::span(crate::stall::StallKind::MemorySynchronization);
        self.0.recv().is_ok()
    }
}

#[cfg(test)]
pub(super) fn completion_pair_for_test() -> (Completion, mpsc::Sender<()>) {
    let (tx, rx) = mpsc::channel();
    (Completion(rx), tx)
}

/// Schedule `writes` from lists just submitted to `queue` after the GPU has finished them.
unsafe fn schedule(queue: *mut c_void, writes: Vec<Write>, completion: bool) -> Option<Completion> {
    if writes.is_empty() || queue.is_null() {
        return None;
    }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return None };
    let (done, receipt) = if completion {
        let (tx, rx) = mpsc::channel();
        (Some(tx), Some(Completion(rx)))
    } else {
        (None, None)
    };
    let count = writes.len();
    let sent = {
        let mut g = FENCES.lock().unwrap();
        let m = g.get_or_insert_with(HashMap::new);
        let entry = match m.entry(queue as usize) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                let mut dev: Option<ID3D12Device> = None;
                if q.GetDevice(&mut dev).is_err() {
                    std::mem::forget(writes);
                    return None;
                }
                let Some(dev) = dev else { std::mem::forget(writes); return None };
                let Ok(fence) = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) else { std::mem::forget(writes); return None };
                v.insert(QueueFence { fence, value: 0, tx: spawn_queue_worker(), failed: false })
            }
        };
        let marked = mark_submission(&mut entry.value, &mut entry.failed, |value| super::real::native_queue_signal(q, &entry.fence, value).is_ok());
        let Some(writes) = keep_if_marked(writes, marked) else {
            return None;
        };
        let job = Job { fence: entry.fence.clone(), value: entry.value, writes, done, queued: Instant::now(), warned: false };
        // Match channel order to the accepted signals, including concurrent submitters.
        // Sending on this unbounded channel cannot wait for GPU/title completion.
        send_or_retain(&entry.tx, job)
    };
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| crate::xlog_info!("D3D12.X: bottom-of-pipe writes outside unified memory are done by the CPU after the GPU ({} in the first submission)", count));
    if !sent { return None; }
    receipt
}

pub(super) unsafe fn after(queue: *mut c_void, writes: Vec<Write>) {
    let _ = schedule(queue, writes, false);
}

pub(super) unsafe fn after_with_completion(queue: *mut c_void, writes: Vec<Write>) -> Option<Completion> {
    schedule(queue, writes, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::*;

    struct FakeJob {
        fence: Rc<Cell<u64>>,
        wanted: u64,
        word: u32,
        dropped: Rc<Cell<usize>>,
    }

    impl Drop for FakeJob {
        fn drop(&mut self) { self.dropped.set(self.dropped.get() + 1); }
    }

    fn fake_job(fence: &Rc<Cell<u64>>, wanted: u64, word: u32, dropped: &Rc<Cell<usize>>) -> FakeJob {
        FakeJob { fence: fence.clone(), wanted, word, dropped: dropped.clone() }
    }

    #[test]
    fn pending_cpu_writes_retain_resources_until_confirmed_completion() {
        let fence = Rc::new(Cell::new(2));
        let dropped = Rc::new(Cell::new(0));
        let job = fake_job(&fence, 3, 17, &dropped);
        let destination = Cell::new(0);
        let wakes = Cell::new(0);
        let (done, receipt) = mpsc::channel();
        let state = wait_for_producer(job.wanted, || job.fence.get(), || {
            // Simulate stale event wakes/timeouts without blocking a real queue or sleeping.
            assert_eq!(destination.get(), 0);
            assert_eq!(dropped.get(), 0);
            assert!(matches!(receipt.try_recv(), Err(mpsc::TryRecvError::Empty)));
            wakes.set(wakes.get() + 1);
            if wakes.get() == 100 { fence.set(3); }
        });
        assert_eq!(state, ProducerStatus::Complete);
        destination.set(job.word);
        done.send(()).unwrap();
        drop(job);
        assert_eq!(wakes.get(), 100);
        assert_eq!(destination.get(), 17);
        assert_eq!(dropped.get(), 1);
        assert!(receipt.try_recv().is_ok());
    }

    #[test]
    fn pending_cpu_write_does_not_block_another_workers_completion() {
        let slow = Cell::new(0);
        let fast = Cell::new(2);
        let mut writes = Vec::new();
        let state = wait_for_producer(1, || slow.get(), || {
            assert_eq!(wait_for_producer(2, || fast.get(), || panic!("completed producer waited")), ProducerStatus::Complete);
            writes.push(21);
            slow.set(1);
        });
        assert_eq!(state, ProducerStatus::Complete);
        writes.push(11);
        assert_eq!(writes, [21, 11]);
    }

    #[test]
    fn device_removal_never_publishes_or_releases_cpu_writes() {
        let fence = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(0));
        let job = fake_job(&fence, 1, 11, &dropped);
        let waits = Cell::new(0);
        let state = wait_for_producer(job.wanted, || job.fence.get(), || {
            // An event registration/wait failure falls back to a recheck, never a publication.
            waits.set(waits.get() + 1);
            fence.set(u64::MAX);
        });
        assert_eq!(state, ProducerStatus::Removed);
        assert_eq!(waits.get(), 1);
        assert!(keep_if_marked(job, state == ProducerStatus::Complete).is_none());
        assert_eq!(dropped.get(), 0);
        assert_eq!(wait_for_producer(0, || u64::MAX, || panic!("removed producer waited")), ProducerStatus::Removed);
    }

    #[test]
    fn failed_producer_signal_retains_resources_and_poisoned_queue_cannot_publish() {
        let fence = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(0));
        let (mut value, mut failed) = (0, false);
        let marked = mark_submission(&mut value, &mut failed, |next| { assert_eq!(next, 1); false });
        assert!(keep_if_marked(fake_job(&fence, value, 11, &dropped), marked).is_none());
        assert_eq!(dropped.get(), 0);
        assert!(!mark_submission(&mut value, &mut failed, |_| panic!("failed producer retried")));
        assert_eq!(value, 1);
        let (mut terminal, mut failed) = (u64::MAX - 1, false);
        assert!(!mark_submission(&mut terminal, &mut failed, |_| panic!("signalled removal sentinel")));
        assert!(failed);
    }

    #[test]
    fn unavailable_cpu_write_worker_retains_inflight_resources() {
        let fence = Rc::new(Cell::new(0));
        let dropped = Rc::new(Cell::new(0));
        let (tx, rx) = mpsc::channel();
        drop(rx);
        assert!(!send_or_retain(&tx, fake_job(&fence, 1, 1, &dropped)));
        assert_eq!(dropped.get(), 0);
        let (tx, rx) = mpsc::channel();
        assert!(send_or_retain(&tx, fake_job(&fence, 1, 1, &dropped)));
        drop(rx.recv().unwrap());
        assert_eq!(dropped.get(), 1);
    }

    /// The value lands after the queue has done what came before it.
    #[test]
    fn writes_land_after_the_queue() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: IDXGIFactory4 = CreateDXGIFactory1().unwrap();
                let warp: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
                D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("WARP D3D12 device");
            }
            let dev = dev.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let cell = Box::new([0u32; 2]);
            let va = cell.as_ptr() as usize;
            assert!(writable(va, 8));
            let completion = after_with_completion(q.as_raw(), vec![Write::Immediate(va, vec![7, 9])]).expect("scheduled CPU write");
            assert!(completion.wait());
            assert_eq!(*cell, [7, 9]);
            forget_raw(q.as_raw() as usize);
        }
    }

    /// A write for the GPU into a GPU view of the title's memory is made at the CPU view behind
    /// it (the CPU cannot touch the GPU view: such a write was not done); any other address, and
    /// every one without view windows, is written where it is.
    #[test]
    fn a_write_into_a_gpu_view_is_made_at_its_cpu_view() {
        use crate::hle::kernelx::mirrors;
        const SIZE: usize = 71 << 16;
        // (addresses far above anything Windows hands out: only the pairing is used)
        let (c, g) = (0x7260_0000_0000usize, 0x7268_0000_0000usize);
        mirrors::reserved(c, SIZE, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(g, SIZE, 0x2040_2000, 0x801));
        let view = |a: usize| (g..g + SIZE).contains(&a);
        assert_eq!(cpu_at_in(g + 0x4_5678, view), c + 0x4_5678);
        assert_eq!(cpu_at_in(c + 0x10, view), c + 0x10);
        assert_eq!(cpu_at_in(g + 0x10, |_| false), g + 0x10, "no view windows: as it was");
        mirrors::released(c);
    }

    /// Dwords for the GPU over two pages of a GPU view whose pages are kept apart land, each,
    /// where its own page is; a write that is one piece is made in one.
    #[test]
    fn a_write_over_pages_kept_apart_is_made_page_by_page() {
        unsafe {
            const PAGE: usize = 0x1_0000;
            // (two pages of a view, kept in two buffers of their own)
            let (mut one, mut two) = (vec![0u32; 8], vec![0u32; 8]);
            let (p1, p2) = (one.as_mut_ptr() as usize, two.as_mut_ptr() as usize);
            let g = 0x7268_0000_0000usize;
            let place = |a: usize| if a < g + PAGE { p1 + 16 + (a - (g + PAGE - 16)) } else { p2 + (a - (g + PAGE)) };
            let calls = std::cell::Cell::new(0);
            let run = |a: usize, n: usize| {
                calls.set(calls.get() + 1);
                ((a ^ (a + n.max(1) - 1)) < PAGE).then(|| place(a))
            };
            write_now_in(g + PAGE - 8, &[1, 2, 3, 4, 5], &run);
            assert_eq!(one[4..], [0, 0, 1, 2]);
            assert_eq!(two[..4], [3, 4, 5, 0]);
            assert_eq!(calls.get(), 3, "split once, at the page boundary");
            write_now_in(g + PAGE + 4, &[6, 7], &run);
            assert_eq!(two[..4], [3, 6, 7, 0]);
            assert_eq!(calls.get(), 4, "inside one page: one piece");
        }
    }

    /// A write for the GPU into a GPU-view page the queue's page mappings named is made where its
    /// page is kept – here its home, which is not write-watched – and told as XCL's own write
    /// there; one into a page never named is made at the CPU view, as before, and not told.
    #[test]
    fn a_write_where_a_mapped_page_is_kept_is_a_known_write() {
        use crate::hle::kernelx::{self, mirrors::{self, PAGE}};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            if crate::gpu::uma::get().is_none() {
                return crate::gpu::recomp::runner::skip_test("no unified memory");
            }
            // a pair of views of a size of the test's own, and a physical page at its home: the pool
            let size = 211 * PAGE;
            let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
            let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(cpu != 0 && gpu != 0);
            mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
            assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
            let (mut n, mut pages) = (1usize, [0usize; 1]);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages.as_mut_ptr()) as usize;
            assert_ne!(home, 0);
            // pool page 0 at view page 1
            let ranges: [[u32; 3]; 1] = [[0, 0, 1]];
            let batch = [(gpu + PAGE) as u64, 1, ranges.as_ptr() as u64];
            assert!(mirrors::apply_batches(1, batch.as_ptr() as usize, home, 1).is_some());
            let run = |a: usize, n: usize| super::super::view_want::cpu_run(a as u64, n as u64).map(|c| c as usize);
            let known = |at: usize| super::super::title_textures::known_in(at, PAGE);
            write_now_in(gpu + PAGE + 0x40, &[1, 2], &run);
            assert_eq!(*((home + 0x40) as *const [u32; 2]), [1, 2]);
            assert_eq!(known(home), vec![(home + 0x40, 8)]);
            // a page never named: the CPU view, write-watched as the title's
            assert_eq!(VirtualAlloc(cpu as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu);
            write_now_in(gpu + 0x40, &[3], &run);
            assert_eq!(*((cpu + 0x40) as *const u32), 3);
            assert!(known(cpu).is_empty());
            super::super::title_textures::forget_known_in(home, PAGE);
            kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
            mirrors::released(cpu);
            VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The working-set flags of a page: valid read-write (or execute-read-write) pages may be
    /// written, valid read-only, write-copy, no-access or guard pages may not, and the rest is
    /// left to VirtualQuery – whatever the Shared, ShareCount or Locked bits say.
    #[test]
    fn working_set_flags_say_what_may_be_written() {
        use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY};
        let valid = |protect: u32| 1 | (protect as usize) << 4;
        assert_eq!(page_writable(valid(PAGE_READWRITE)), Some(true));
        assert_eq!(page_writable(valid(PAGE_EXECUTE_READWRITE)), Some(true));
        assert_eq!(page_writable(valid(PAGE_READWRITE) | 1 << 15 | 0b111 << 1 | 1 << 22), Some(true), "shared, share count, locked");
        for p in [PAGE_READONLY, PAGE_EXECUTE_READ, PAGE_WRITECOPY, PAGE_NOACCESS, PAGE_READWRITE | PAGE_GUARD] {
            assert_eq!(page_writable(valid(p)), Some(false), "protect {p:#x}");
        }
        assert_eq!(page_writable(0), None, "not in the working set");
        assert_eq!(page_writable((PAGE_READWRITE as usize) << 4), None, "not valid");
        assert_eq!(page_writable(valid(PAGE_READWRITE) | 1 << 31), None, "bad");
        assert_eq!(page_writable(1), None, "valid without a protection");
        assert_eq!(pages_writable([valid(PAGE_READWRITE), valid(PAGE_READWRITE)]), Some(true));
        assert_eq!(pages_writable([valid(PAGE_READWRITE), 0]), None);
        assert_eq!(pages_writable([0, valid(PAGE_READONLY)]), Some(false));
    }

    /// A resident read-write page is known writable from the working set; a committed page out of
    /// the working set is not known there, is queued when recorded and written by the worker after
    /// its own check; read-only and guard pages are never written.
    #[test]
    fn writes_check_the_working_set_then_virtual_query() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, VirtualUnlock, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE};
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), 4 << 12, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            let (resident, paged_out, read_only, guard) = (p, p + (1 << 12), p + (2 << 12), p + (3 << 12));
            std::ptr::write_volatile(resident as *mut u32, 1);
            std::ptr::write_volatile(paged_out as *mut u32, 1);
            std::ptr::write_volatile(read_only as *mut u32, 1);
            // (unlocking a page that is not locked takes it out of the working set; it fails)
            VirtualUnlock(paged_out as *const c_void, 1 << 12);
            let mut old = 0;
            assert_ne!(VirtualProtect(read_only as *const c_void, 1 << 12, PAGE_READONLY, &mut old), 0);
            assert_ne!(VirtualProtect(guard as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            let place = |a: usize, _: usize| Some(a);

            assert_eq!(working_set_writable(resident + 8, 8), Some(true));
            assert!(writable(resident + 8, 8));
            write_now_in(resident + 8, &[7, 9], &place);
            assert_eq!(*((resident + 8) as *const [u32; 2]), [7, 9]);

            assert_ne!(working_set_writable(paged_out + 8, 8), Some(false));
            assert!(writable(paged_out + 8, 8), "queued: the worker decides");
            VirtualUnlock(paged_out as *const c_void, 1 << 12);
            write_now_in(paged_out + 8, &[5], &place);
            VirtualUnlock(paged_out as *const c_void, 1 << 12);
            write_u64_now(paged_out + 16, 11);
            assert_eq!(*(paged_out as *const u32), 1);
            assert_eq!(*((paged_out + 8) as *const u32), 5);
            assert_eq!(*((paged_out + 16) as *const u64), 11);

            assert_eq!(working_set_writable(read_only + 8, 4), Some(false));
            assert!(!writable(read_only + 8, 4));
            write_now_in(read_only + 8, &[5], &place);
            write_u64_now(read_only + 16, 11);
            assert_eq!(*((read_only + 8) as *const [u32; 4]), [0; 4]);

            assert_ne!(working_set_writable(guard + 8, 4), Some(true));
            assert!(!query_writable(guard + 8, 4, true));
            assert!(query_writable(guard + 8, 4, false), "recorded with XCL_CPU_WRITES_QUERY=1");
            write_now_in(guard + 8, &[5], &place);
            write_u64_now(guard + 16, 11);
            assert_ne!(VirtualProtect(guard as *const c_void, 1 << 12, PAGE_READWRITE, &mut old), 0);
            assert_ne!(old & PAGE_GUARD, 0, "the guard was left");
            assert_eq!(*((guard + 8) as *const [u32; 4]), [0; 4], "nothing written");

            assert!(!writable(0, 4));
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A ReadbackU64 write copies the 64-bit value from the mapped readback buffer after the queue finishes.
    #[test]
    fn readback_u64_lands_after_the_queue() {
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                };
                if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                    crate::gpu::recomp::runner::skip_test("no GPU");
                    return;
                }
            }
            let dev = dev.unwrap();
            let q: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 8,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut rb: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
            let rb = rb.unwrap();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            rb.Map(0, None, Some(&mut ptr)).unwrap();
            let expected = 0x1234_5678_9ABC_DEF0u64;
            (*(ptr as *const AtomicU64)).store(expected, Ordering::Release);

            let dst = Box::new(0u64);
            let va = dst.as_ref() as *const u64 as usize;
            assert!(writable(va, 8));
            after(q.as_raw(), vec![Write::ReadbackU64 { va, src: ptr as usize, _buf: rb }]);
            let t = std::time::Instant::now();
            while (*(va as *const AtomicU64)).load(Ordering::Acquire) != expected {
                assert!(t.elapsed().as_secs() < 5, "readback value never written");
                std::thread::yield_now();
            }
            assert_eq!(*dst, expected);
            forget_raw(q.as_raw() as usize);
        }
    }

    /// A queue waiting on an unsignaled fence must not head-of-line block another queue's
    /// bottom-of-pipe writes. Uses a dedicated WARP device so the intentional GPU-side fence
    /// wait cannot interfere with sibling GPU tests sharing the default hardware device under
    /// `--test-threads=4`.
    #[test]
    fn blocked_queue_does_not_stall_another_queues_writes() {
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            };
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                crate::gpu::recomp::runner::skip_test("no GPU");
                return;
            }
            let dev = dev.unwrap();
            let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
            let blocker: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            q1.Wait(&blocker, 1).unwrap();

            let cell1 = Box::new(0u32);
            let cell2 = Box::new(0u32);
            let va1 = cell1.as_ref() as *const u32 as usize;
            let va2 = cell2.as_ref() as *const u32 as usize;

            // Always release the blocked queue and drain its worker before `cell1`/`cell2` drop,
            // even if an assertion fails.
            struct Guard {
                blocker: ID3D12Fence,
                q1_raw: usize,
                q2_raw: usize,
                va1: usize,
            }
            impl Drop for Guard {
                fn drop(&mut self) {
                    unsafe {
                        let _ = self.blocker.Signal(1);
                        let t = std::time::Instant::now();
                        while (*(self.va1 as *const AtomicU32)).load(Ordering::Acquire) != 11 && t.elapsed().as_secs() < 5 {
                            std::thread::yield_now();
                        }
                    }
                    forget_raw(self.q1_raw);
                    forget_raw(self.q2_raw);
                }
            }

            let guard = Guard { blocker: blocker.clone(), q1_raw: q1.as_raw() as usize, q2_raw: q2.as_raw() as usize, va1 };
            after(q1.as_raw(), vec![Write::Immediate(va1, vec![11])]);
            after(q2.as_raw(), vec![Write::Immediate(va2, vec![22])]);

            let t = std::time::Instant::now();
            while (*(va2 as *const AtomicU32)).load(Ordering::Acquire) != 22 && t.elapsed().as_secs() < 2 {
                std::thread::yield_now();
            }
            let q2_val = (*(va2 as *const AtomicU32)).load(Ordering::Acquire);
            let q1_before_signal = (*(va1 as *const AtomicU32)).load(Ordering::Acquire);

            blocker.Signal(1).unwrap();
            let t = std::time::Instant::now();
            while (*(va1 as *const AtomicU32)).load(Ordering::Acquire) != 11 && t.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            let q1_after_signal = (*(va1 as *const AtomicU32)).load(Ordering::Acquire);
            drop(guard);

            assert_eq!(q2_val, 22, "q2 write stalled behind blocked q1");
            assert_eq!(q1_before_signal, 0, "q1 write landed before its fence was signaled");
            assert_eq!(q1_after_signal, 11, "q1 write never landed after unblocking");
        }
    }
}

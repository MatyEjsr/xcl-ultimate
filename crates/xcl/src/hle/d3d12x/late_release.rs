//! The title's last `Release` of a resource, put off until the GPU is past the work in flight.
//!
//! D3D12 on the PC asks that an object outlives the GPU work that uses it. A console title
//! keeps to that by its own count of finished frames – but XCL's submits are not the title's:
//! texture uploads go out with a later submit, tile mappings on a queue of XCL's own. A retail
//! title's final `Release` of a resource then came while a queue still had work on it (debug
//! layer: "CORRUPTION: … is referenced by GPU operations in-flight", id 921).
//!
//! The last reference is held here instead. Each batch of held resources gets a fence value
//! signalled on every queue with work on it; the batch goes once all of them have passed it.
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

/// a batch is not closed more often than this (a `Signal` a queue each time)
const SEAL_EVERY: Duration = Duration::from_millis(10);
/// how often the thread here looks for batches that can go
const TICK: Duration = Duration::from_millis(4);

/// What is let go when the queues are past it.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Dead {
    /// an adopted resource's last reference and optional owned sparse block. The block is
    /// queued for decommit only after this reference goes, outside the driver callback.
    Resource(usize, Option<usize>),
    /// a pipeline state XCL owns (`hold_pipeline`)
    Pipeline(usize),
    /// a heap XCL owns (`hold_heap`)
    Heap(usize),
    /// a reference of XCL's own to a superseded target, whose tiles then leave the shared pages
    /// (`hold_unmap`)
    Unmap(usize),
    /// a block of unified memory XCL no longer binds (`hold_block`): handed back to its owner
    /// (`take_passed_blocks`), never freed here
    Block(usize),
}

struct Batch {
    dead: Vec<Dead>,
    /// (fence, value) a queue: all reached = nothing submitted before the batch closed is left
    marks: Vec<(ID3D12Fence, u64)>,
    /// when it was closed (`held_line`: how long the queues have kept the oldest one)
    sealed_at: Instant,
}

#[derive(Default)]
struct Held {
    /// queue → its fence here and the last value signalled on it
    fences: HashMap<usize, (ID3D12Fence, u64)>,
    open: Vec<Dead>,
    sealed: VecDeque<Batch>,
    last_seal: Option<Instant>,
    /// a batch is being closed (its signals are made with the lock released)
    sealing: bool,
}

// (the interface pointers are only used under the lock)
unsafe impl Send for Held {}

// #3125's completion rules, preserving this branch's unlocked, two-phase sealing.
fn next_mark(value: u64) -> Option<u64> {
    value.checked_add(1).filter(|&next| next != u64::MAX)
}

fn marks_completed<F>(marks: &[(F, u64)], mut completed: impl FnMut(&F) -> u64) -> bool {
    marks.iter().all(|(f, value)| {
        let done = completed(f);
        done != u64::MAX && done >= *value
    })
}

impl Held {
    fn is_empty(&self) -> bool {
        self.open.is_empty() && self.sealed.is_empty() && !self.sealing
    }

    /// Take the open batch before looking up queues. Only one seal may prepare and signal
    /// fences at a time, since concurrent submit leases could reorder their marks.
    fn reserve_seal(&mut self, seal_now: bool) -> Option<Seal> {
        if !seal_due(self.open.is_empty(), self.sealing, seal_now, self.last_seal.map(|t| t.elapsed())) {
            return None;
        }
        // Take the exact batch before looking up queues: a concurrent release onto a newly
        // registered queue must stay in the next batch, after this snapshot's signals.
        let seal = Seal { dead: std::mem::take(&mut self.open), signals: Vec::new(), retiring: Vec::new(), was_sealed: self.last_seal };
        self.last_seal = Some(Instant::now());
        self.sealing = true;
        Some(seal)
    }

    unsafe fn prepare_seal(&mut self, seal: &mut Seal, queues: &[ID3D12CommandQueue], retiring: &[(ID3D12Fence, u64)], blocked: bool) -> Option<()> {
        if blocked { return None; }
        let mut signals = Vec::with_capacity(queues.len());
        for q in queues {
            let key = q.as_raw() as usize;
            if !self.fences.contains_key(&key) {
                let mut dev: Option<ID3D12Device> = None;
                let made = q.GetDevice(&mut dev).ok().and(dev).and_then(|d| d.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok());
                // (no fence: the device is gone – the batch stays open, and held)
                self.fences.insert(key, (made?, 0));
            }
            let (fence, value) = self.fences.get_mut(&key).unwrap();
            // (a value whose signal fails is never used: a later one passes it)
            *value = next_mark(*value)?;
            signals.push((q.clone(), fence.clone(), *value));
        }
        seal.signals = signals;
        seal.retiring = retiring.to_vec();
        Some(())
    }

    #[cfg(test)]
    unsafe fn begin_seal_for(&mut self, queues: &[ID3D12CommandQueue], retiring: &[(ID3D12Fence, u64)], blocked: bool, seal_now: bool) -> Option<Seal> {
        let mut seal = self.reserve_seal(seal_now)?;
        if self.prepare_seal(&mut seal, queues, retiring, blocked).is_some() {
            Some(seal)
        } else {
            self.end_seal(seal, false);
            None
        }
    }

    #[cfg(test)]
    unsafe fn begin_seal(&mut self, queues: &[ID3D12CommandQueue], seal_now: bool) -> Option<Seal> {
        self.begin_seal_for(queues, &[], false, seal_now)
    }

    /// The signals of `seal` were made (`ok`) or not (the batch goes back to the open one).
    fn end_seal(&mut self, seal: Seal, ok: bool) {
        self.sealing = false;
        if ok {
            let marks = seal.signals.into_iter().map(|(_, f, v)| (f, v)).chain(seal.retiring).collect();
            self.sealed.push_back(Batch { dead: seal.dead, marks, sealed_at: Instant::now() });
        } else {
            self.last_seal = seal.was_sealed;
            self.open.splice(0..0, seal.dead);
        }
    }

    /// Take out the batches every queue is past: what to release now.
    unsafe fn take_gone(&mut self) -> Vec<Dead> {
        let mut gone = Vec::new();
        while self.sealed.front().is_some_and(|b| marks_completed(&b.marks, |f| super::real::fence_completed(f))) {
            gone.extend(self.sealed.pop_front().unwrap().dead);
        }
        gone
    }

    /// `begin_seal`, the signals, `end_seal` and `take_gone` in one, for a `Held` nobody else uses.
    #[cfg(test)]
    unsafe fn drain(&mut self, queues: &[ID3D12CommandQueue], seal_now: bool) -> Vec<Dead> {
        if let Some(seal) = self.begin_seal(queues, seal_now) {
            let ok = seal.signal(true);
            self.end_seal(seal, ok);
        }
        self.take_gone()
    }
}

/// Whether the open batch is closed now: there is one, no other seal is under way, and it is
/// `seal_now` or the last seal is `SEAL_EVERY` back.
fn seal_due(open_is_empty: bool, sealing: bool, seal_now: bool, since_last: Option<Duration>) -> bool {
    !open_is_empty && !sealing && (seal_now || since_last.is_none_or(|t| t >= SEAL_EVERY))
}

/// A batch being closed: `signals` (queue, fence, value) are made outside the lock.
struct Seal {
    dead: Vec<Dead>,
    signals: Vec<(ID3D12CommandQueue, ID3D12Fence, u64)>,
    retiring: Vec<(ID3D12Fence, u64)>,
    was_sealed: Option<Instant>,
}

impl Seal {
    unsafe fn signal(&self, wait_for_turn: bool) -> bool {
        self.signals.iter().all(|(queue, fence, value)| {
            let signal = || super::real::native_queue_signal(queue, fence, *value);
            if wait_for_turn {
                signal().is_ok()
            } else {
                // A caller can hold a lock the queue's submitter needs. Keep this batch open
                // for the worker if another thread has the turn, as on a native signal failure.
                super::queue_submit::try_with(queue.as_raw() as usize, signal).is_some_and(|result| result.is_ok())
            }
        })
    }
}

static HELD: Mutex<Option<Held>> = Mutex::new(None);

/// Heaps `drain_known` held again behind a recycled texture's unmapping (`XCL_HEAP_RELEASE_GATE`),
/// by address: each is held again once, then goes (a leaf lock; the heap is alive while listed).
static HELD_AGAIN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);

/// Whether heap `h`, every queue past it, is held again (`after_recycle`: a recycled texture's
/// unmapping went out before it in this pass): once, not if it was held again before. False
/// forgets it in `again`: it goes now.
fn hold_again_once(again: &mut Option<std::collections::HashSet<usize>>, h: usize, after_recycle: bool) -> bool {
    let set = again.get_or_insert_with(std::collections::HashSet::new);
    if after_recycle && set.insert(h) {
        return true;
    }
    set.remove(&h);
    false
}

/// What is held now, by kind (`Dead` in its order: resources, pipelines, heaps, unmaps, blocks),
/// and the bytes of the heaps (ram-heaps.11). Counted before the push and after the release, so
/// never below what is held.
static HELD_N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static HELD_HEAP_BYTES: AtomicU64 = AtomicU64::new(0);

/// Where `dead` is counted in `HELD_N`.
fn kind_of(dead: &Dead) -> usize {
    match dead {
        Dead::Resource(..) => 0,
        Dead::Pipeline(_) => 1,
        Dead::Heap(_) => 2,
        Dead::Unmap(_) => 3,
        Dead::Block(_) => 4,
    }
}

/// One more `dead` is held.
fn note_held(dead: &Dead) {
    HELD_N[kind_of(dead)].fetch_add(1, Ordering::Relaxed);
}

/// `by` less in `n`, not below 0 (a test may push to `HELD` without counting).
fn count_down(n: &AtomicU64, by: u64) {
    let _ = n.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(by)));
}

/// The line on what is held now (counts by kind, the heaps' MB, the batches closed and how long
/// the queues have kept the oldest of them), for `memory_report::split_lines`; None when nothing is.
pub(super) fn held_line() -> Option<String> {
    held_line_of(sealed_of(HELD.lock().unwrap().as_ref()))
}

/// `held_line` for the device-removal report, which may run in the unhandled-exception filter on
/// a thread that faulted while holding `HELD`, or with `HELD` poisoned: never waits for the lock
/// (held elsewhere: the closed batches are left at 0) and never panics on it.
pub(super) fn held_line_at_removal() -> Option<String> {
    let sealed = match HELD.try_lock() {
        Ok(g) => sealed_of(g.as_ref()),
        Err(std::sync::TryLockError::Poisoned(e)) => sealed_of(e.into_inner().as_ref()),
        Err(std::sync::TryLockError::WouldBlock) => (0, None),
    };
    held_line_of(sealed)
}

/// The batches closed in `held` and the age of the oldest.
fn sealed_of(held: Option<&Held>) -> (usize, Option<Duration>) {
    held.map_or((0, None), |h| (h.sealed.len(), h.sealed.front().map(|b| b.sealed_at.elapsed())))
}

fn held_line_of((batches, oldest): (usize, Option<Duration>)) -> Option<String> {
    let n: [u64; 5] = std::array::from_fn(|k| HELD_N[k].load(Ordering::Relaxed));
    (n.iter().any(|&k| k > 0) || batches > 0).then(|| held_text(n, HELD_HEAP_BYTES.load(Ordering::Relaxed), batches, oldest))
}

/// The bytes of the heaps held now (XCL's reclaimed pool heaps, arenas and small-texture heaps),
/// for `memory_report`.
pub(super) fn held_heap_bytes() -> u64 {
    HELD_HEAP_BYTES.load(Ordering::Relaxed)
}

fn held_text(n: [u64; 5], heap_bytes: u64, batches: usize, oldest: Option<Duration>) -> String {
    format!(
        "late releases held: {} resources, {} pipelines, {} heaps ({} MB), {} unmaps, {} blocks; {batches} batches closed, the oldest {} ms",
        n[0],
        n[1],
        n[2],
        heap_bytes >> 20,
        n[3],
        n[4],
        oldest.map_or(0, |t| t.as_millis())
    )
}

/// Remove cached state for a retired queue before its final owner can be released. Sealed
/// batches own their fence clones, so they remain gated. The removed fence drops unlocked.
pub(super) fn forget_queue(id: super::present::QueueId) {
    let gone = {
        let mut held = HELD.lock().unwrap();
        held.as_mut().and_then(|held| held.fences.remove(&id.raw()))
    };
    drop(gone);
}

/// Whether last releases are held (`XCL_LATE_RELEASE=0` turns it off).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_LATE_RELEASE").is_ok_and(|v| v.trim() == "0"))
}

/// how long a last `Release` itself waits for queues with nothing to do to say so
const IDLE_WAIT: Duration = Duration::from_micros(300);
/// how long queues that had work then are taken to have some: the next releases leave theirs to the
/// thread at once (a title that streams releases many at a time, each with a `Signal` on every queue
/// and `IDLE_WAIT` of its own)
const BUSY_FOR: Duration = Duration::from_millis(5);

/// Whether queues that were found busy are still taken to be.
#[derive(Default)]
struct Busy(Mutex<Option<Instant>>);

impl Busy {
    fn is(&self, now: Instant) -> bool {
        self.0.lock().unwrap().is_some_and(|until| now < until)
    }

    fn found(&self, now: Instant) {
        *self.0.lock().unwrap() = Some(now + BUSY_FOR);
    }
}

static BUSY: Busy = Busy(Mutex::new(None));

thread_local! {
    static IN_LIST_RESET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Set while this thread is inside a native command list `Reset`. D3D12Core holds its allocator/list
/// lock there and may release objects (DRED's breadcrumb buffer) into `hold`; a look at the queues
/// would take a queue's submit lease, which a thread waiting on that same lock holds. Releases made
/// there are left to the late-release thread.
pub(super) struct InListReset(bool);

impl InListReset {
    pub(super) fn enter() -> Self {
        Self(IN_LIST_RESET.with(|c| c.replace(true)))
    }
}

impl Drop for InListReset {
    fn drop(&mut self) {
        IN_LIST_RESET.with(|c| c.set(self.0));
    }
}

pub(super) fn in_list_reset() -> bool {
    IN_LIST_RESET.with(|c| c.get())
}

/// A driver Release callback during one of XCL's native Resets leaves its cleanup to
/// the late-release worker, as it does during a title-list Reset.
pub(super) fn own_list_reset<R>(reset: impl FnOnce() -> R) -> R {
    let _in_reset = InListReset::enter();
    reset()
}

thread_local! {
    /// resources whose last release on this thread goes now (`release_now`)
    static RELEASE_NOW: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` (which releases the resources at `addrs`) with their last releases on this thread made
/// now, not held: the caller knows every queue is past all work that used them (an XCL buffer whose
/// GPU fences passed, `bind::let_go`). Other resources released meanwhile are held as before.
pub(super) fn release_now<T>(addrs: &[usize], f: impl FnOnce() -> T) -> T {
    if addrs.is_empty() {
        return f();
    }
    RELEASE_NOW.with(|s| s.borrow_mut().extend_from_slice(addrs));
    struct Clear(usize);
    impl Drop for Clear {
        fn drop(&mut self) {
            RELEASE_NOW.with(|s| {
                let mut s = s.borrow_mut();
                let keep = s.len().saturating_sub(self.0);
                s.truncate(keep);
            });
        }
    }
    let _clear = Clear(addrs.len());
    f()
}

/// Whether the last release of `res` on this thread goes now (`release_now`).
pub(super) fn is_release_now(res: usize) -> bool {
    RELEASE_NOW.with(|s| s.try_borrow().is_ok_and(|s| s.contains(&res)))
}

/// Whether `hold` leaves the release to the thread without a look at the queues.
fn leaves_to_thread(pinned: bool, queues_busy: bool, in_list_reset: bool) -> bool {
    !pinned || queues_busy || in_list_reset
}

/// `res` (an adopted resource) holds one reference that is now this module's. With `pinned` (it may
/// be over pages that are freed next) and no work in flight it goes before this returns (the queues
/// pass a fence value at once): a title that frees the memory under a resource right after its last
/// `Release` finds it unpinned, as before. Otherwise the thread here lets it go – the driver takes
/// ~100 us to end a texture, and a title ends thousands of them when it changes places.
pub unsafe fn hold(res: usize, pinned: bool, sparse_block: Option<usize>) {
    super::real::title_memory_held(res);
    note_held(&Dead::Resource(res, sparse_block));
    HELD.lock().unwrap().get_or_insert_with(Held::default).open.push(Dead::Resource(res, sparse_block));
    let start = Instant::now();
    let busy = leaves_to_thread(pinned, BUSY.is(start), in_list_reset());
    if !busy {
        drain_known(true);
        while start.elapsed() < IDLE_WAIT && HELD.lock().unwrap().as_ref().is_some_and(|h| !h.is_empty()) {
            std::hint::spin_loop();
            drain_known(false);
        }
        if HELD.lock().unwrap().as_ref().is_none_or(Held::is_empty) && !super::vram::pending_recycles() {
            return;
        }
        BUSY.found(Instant::now());
    }
    {
        static N: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
        let n = N[0].fetch_add(1, Ordering::Relaxed) + 1;
        let left = N[1].fetch_add(busy as u64, Ordering::Relaxed) + busy as u64;
        if n.is_power_of_two() && n >= 1024 {
            crate::xlog_info!("D3D12.X: {n} last releases left to the thread so far, {left} of them without a look at the queues");
        }
    }
    start_thread();
}

/// A thread of its own lets the held ones go: the title may release a resource and then wait
/// for its memory without another submit (an imported heap pins the pages under its resources –
/// unmapping them stood still while one was held "until the next submit").
fn start_thread() {
    static THREAD: std::sync::Once = std::sync::Once::new();
    THREAD.call_once(|| {
        let _ = std::thread::Builder::new().name("xcl-late-release".into()).spawn(|| loop {
            std::thread::sleep(TICK);
            unsafe { drain_known_waiting(false, true) };
        });
    });
}

/// A pipeline state XCL owns (raw pointer, 0 = none) is let go: the compute pass of a two-pass
/// pipeline, the real pipeline behind a title's stand-in. Lists in flight may bind it (the title
/// released its own pipeline, not XCL's, and D3D12 asks that a pipeline outlives the work that
/// runs it), so it is released as a resource's last reference is: once every queue is past a
/// fence value signalled after this. `XCL_LATE_RELEASE=0`: now.
pub fn hold_pipeline(p: usize) {
    if p == 0 {
        return;
    }
    if !enabled() {
        return super::pso_async::release(p);
    }
    note_held(&Dead::Pipeline(p));
    HELD.lock().unwrap().get_or_insert_with(Held::default).open.push(Dead::Pipeline(p));
    start_thread();
}

/// A heap XCL owns that reserved resources mapped tiles of (`vram`'s page pools) is let go: a
/// resource the title released maps them until it goes here, and work queued before still reads
/// them – with the heap gone under that work the GPU faults. So it goes as such a resource does,
/// and not before those held earlier: once every queue is past a fence value signalled after this.
/// `XCL_LATE_RELEASE=0`: now.
pub fn hold_heap(heap: ID3D12Heap) {
    if !enabled() {
        return drop(heap);
    }
    HELD_HEAP_BYTES.fetch_add(unsafe { heap.GetDesc().SizeInBytes }, Ordering::Relaxed);
    note_held(&Dead::Heap(0));
    HELD.lock().unwrap().get_or_insert_with(Held::default).open.push(Dead::Heap(heap.into_raw() as usize));
    start_thread();
}

/// A target superseded by a newer placement over its pages (`placements`) leaves the shared pages
/// once every queue is past a fence value signalled after this: work submitted before may still
/// draw to it or read it. `XCL_LATE_RELEASE=0`: now.
pub fn hold_unmap(res: ID3D12Resource) {
    if !enabled() {
        unsafe { super::placements::unmap_if_superseded(&res) };
        return drop(res);
    }
    note_held(&Dead::Unmap(0));
    HELD.lock().unwrap().get_or_insert_with(Held::default).open.push(Dead::Unmap(res.into_raw() as usize));
    start_thread();
}

/// A block of unified memory XCL made and no longer binds (a `list_x` mirror) goes back once every
/// queue is past a fence value signalled after this: work submitted before may still read it. It
/// is not freed here (that takes the sparse windows' lock, which a caller of `hold` may hold) but
/// handed to its owner's thread (`take_passed_blocks`). False: late releases are off
/// (`XCL_LATE_RELEASE=0`) and the block is not taken.
pub fn hold_block(addr: usize) -> bool {
    if !enabled() {
        return false;
    }
    note_held(&Dead::Block(addr));
    HELD.lock().unwrap().get_or_insert_with(Held::default).open.push(Dead::Block(addr));
    start_thread();
    true
}

/// blocks of `hold_block` every queue is past (a leaf lock)
static PASSED_BLOCKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The blocks of `hold_block` every queue is past since the last call: the GPU reads none of them.
pub fn take_passed_blocks() -> Vec<usize> {
    std::mem::take(&mut *PASSED_BLOCKS.lock().unwrap())
}

/// `XCL_LATE_RELEASE_MAPPING_QUEUE` (on; `=0` off, as before): each batch also waits for the
/// texture pools' tile-mapping queue (`vram::mapping_queues`). A title's placed texture is a
/// reserved resource whose tiles `UpdateTileMappings` maps on that queue; the title's queues wait
/// for those mappings only before their next submit (`vram::before_execute`). The seal's signal on
/// an idle title queue passed at once, so a texture released soon after it was placed was
/// destroyed while its mapping update could still be queued behind others – a queue that lags
/// when video memory pages slowly. D3D12 asks that a resource outlives the queue operations that
/// name it; a destroyed one under a pending page-table update is a removal the kernel reports
/// with no page fault and no hang. Read once.
fn mapping_queue_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_LATE_RELEASE_MAPPING_QUEUE").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_LATE_RELEASE_MAPPING_QUEUE={} - {}",
            on as u8,
            if on { "a last release also waits for the texture pools' tile-mapping queue" } else { "a last release waits for the title's, sparse and upload queues only (as before)" }
        );
        on
    })
}

/// `more` appended to `into`, less those whose `key` is already there (a queue signalled twice in
/// one seal would only cost a second signal, but is not needed).
fn push_new<T>(into: &mut Vec<T>, more: Vec<T>, key: impl Fn(&T) -> usize) {
    for m in more {
        if !into.iter().any(|q| key(q) == key(&m)) {
            into.push(m);
        }
    }
}

/// Release what every queue XCL knows of is past: the title's, the tile-mapping ones (sparse and
/// the texture pools'), the upload ones.
pub unsafe fn drain_known(seal_now: bool) {
    drain_known_waiting(seal_now, false);
}

unsafe fn drain_known_waiting(seal_now: bool, wait_for_turn: bool) {
    super::vram::drain_recycled();
    if HELD.lock().unwrap().as_ref().is_none_or(Held::is_empty) {
        return;
    }
    let seal = match HELD.lock().unwrap().as_mut() {
        Some(h) => h.reserve_seal(seal_now),
        None => return,
    };
    if let Some(mut seal) = seal {
        // A last resource release can follow its queue's last Release. Snapshot only after
        // reserving this batch, outside HELD. Never wait for a Preparing retirement here.
        let mut queues = Vec::new();
        let prepared = if let Some(completion) = super::present::try_queue_completion_snapshot() {
            queues = completion.active;
            queues.extend(super::sparse::queue());
            queues.extend(super::title_textures::upload_queues());
            if mapping_queue_on() {
                push_new(&mut queues, super::vram::mapping_queues(), |q| q.as_raw() as usize);
            }
            HELD.lock().unwrap().as_mut().is_some_and(|h| {
                h.prepare_seal(&mut seal, &queues, &completion.retiring, completion.blocked).is_some()
            })
        } else {
            false
        };
        // Signal with HELD unlocked. A failed snapshot, preparation or signal puts this
        // exact batch back ahead of releases that arrived while it was being sealed.
        let ok = prepared && seal.signal(wait_for_turn);
        if let Some(h) = HELD.lock().unwrap().as_mut() {
            h.end_seal(seal, ok);
        }
        // Keep a snapshot reference while end_seal drops its copies. A final queue release
        // can reenter retirement and acquire HELD, so release the snapshot outside the lock.
        drop(queues);
    }
    let gone = match HELD.lock().unwrap().as_mut() {
        Some(h) => h.take_gone(),
        None => return,
    };
    // (`XCL_HEAP_RELEASE_GATE`: a recycled texture's NULL mapping went out in this pass, after
    // the seals of the heaps behind it: those are held again, for a seal past that mapping)
    let mut recycled = false;
    let mut held_again = 0u64;
    // (outside the lock: a release may end other objects, whose releases come back here)
    for dead in gone {
        let (res, sparse_block) = match dead {
            Dead::Resource(res, sparse_block) => (res, sparse_block),
            Dead::Pipeline(p) => {
                super::pso_async::release(p);
                count_down(&HELD_N[1], 1);
                continue;
            }
            Dead::Heap(h) => {
                let heap = ID3D12Heap::from_raw(h as *mut c_void);
                count_down(&HELD_HEAP_BYTES, heap.GetDesc().SizeInBytes);
                // (once only: the seal it is held again behind comes after that mapping. Held
                // again each time a recycle came before it in a pass, a heap could stay held for
                // as long as the title kept parking textures)
                if hold_again_once(&mut HELD_AGAIN.lock().unwrap(), h, recycled && super::vram::heap_release_gate()) {
                    count_down(&HELD_N[2], 1);
                    hold_heap(heap);
                    held_again += 1;
                    continue;
                }
                drop(heap);
                count_down(&HELD_N[2], 1);
                continue;
            }
            Dead::Unmap(r) => {
                // (then the reference goes: the title's last one may have gone meanwhile)
                let r = ID3D12Resource::from_raw(r as *mut c_void);
                super::placements::unmap_if_superseded(&r);
                drop(r);
                count_down(&HELD_N[3], 1);
                continue;
            }
            Dead::Block(p) => {
                PASSED_BLOCKS.lock().unwrap().push(p);
                count_down(&HELD_N[4], 1);
                continue;
            }
        };
        // (while the object is: another made at its address next is not the title's this was)
        super::real::title_memory_gone(res);
        // (its views in the shared heap become null views before the object goes)
        super::real::resource_ending(res);
        // A placed buffer's tiles stay pinned until here: the held object maps them, and work
        // queued before its release reads them through it. Unpinned right before the object goes
        // (the queues are past that work), not after: then another thread could have made a
        // buffer at the same address, whose tiles this would unpin. (`forget_buffer` takes no
        // lock of this module's and does not wait for the sparse state's.)
        super::sparse::forget_buffer(res);
        super::placements::gone(res);
        super::small_tex::gone(res);
        if sparse_block.is_none() && super::vram::recycle_ready(res) {
            recycled = true;
            count_down(&HELD_N[0], 1);
            continue;
        }
        // (`XCL_HEAP_RELEASE_GATE`: the tiles it maps stop holding their heaps; right before it
        // goes, not after, as with `forget_buffer`)
        super::vram::forget_mappings(res);
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::real::orig_fn(res as *mut c_void, 2));
        let remaining = f(res as *mut c_void);
        if let Some(p) = sparse_block {
            // Drains can run inside a D3D12 callback while another thread holds STATE.
            // Only enqueue here; sparse's next alloc/before_execute performs the decommit.
            if remaining == 0 {
                super::sparse::release_owned_block(p);
            } else {
                // Unexpected native references can outlive this batch. Keep the backing
                // reservation rather than handing its address to another resource.
                crate::xlog_warn!("D3D12.X: retired resource {res:#x} still has {remaining} references; retaining sparse block {p:#x}");
            }
        }
        count_down(&HELD_N[0], 1);
    }
    if held_again > 0 {
        super::vram::note_heaps_held_again(held_again);
    }
    super::vram::drain_recycled();
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    #[test]
    fn removal_does_not_complete_a_held_batch() {
        let complete = |marks: &[(u64, u64)]| marks_completed(marks, |f| *f);
        assert!(complete(&[]));
        assert!(complete(&[(3, 3), (8, 7)]));
        assert!(!complete(&[(3, 3), (6, 7)]));
        assert!(!complete(&[(3, 3), (u64::MAX, 7)]));
        assert!(!complete(&[(u64::MAX, 0)]), "removal is not completion even for zero");
    }

    #[test]
    fn late_release_marks_never_signal_the_removal_sentinel_or_wrap() {
        assert_eq!(next_mark(0), Some(1));
        assert_eq!(next_mark(u64::MAX - 2), Some(u64::MAX - 1));
        assert_eq!(next_mark(u64::MAX - 1), None);
        assert_eq!(next_mark(u64::MAX), None);
    }

    #[test]
    fn a_caller_seal_leaves_its_batch_open_when_another_thread_has_the_queue_turn() {
        // These small COM stand-ins count native signals without creating a graphics device.
        static SIGNALED: AtomicU64 = AtomicU64::new(0);
        unsafe extern "system" fn reference(_: *mut c_void) -> u32 { 1 }
        unsafe extern "system" fn signal(_: *mut c_void, _: *mut c_void, value: u64) -> i32 {
            SIGNALED.store(value, Ordering::SeqCst);
            0
        }
        unsafe extern "system" fn completed(_: *mut c_void) -> u64 {
            SIGNALED.load(Ordering::SeqCst)
        }
        SIGNALED.store(0, Ordering::SeqCst);
        let mut slots = [0usize; 16];
        slots[1] = reference as *const () as usize;
        slots[2] = reference as *const () as usize;
        slots[14] = signal as *const () as usize;
        slots[std::mem::offset_of!(ID3D12Fence_Vtbl, GetCompletedValue) / std::mem::size_of::<usize>()] = completed as *const () as usize;
        let mut queue_object = [slots.as_ptr() as usize];
        let mut fence_object = [slots.as_ptr() as usize];
        let queue_raw = queue_object.as_mut_ptr() as *mut c_void;
        let fence_raw = fence_object.as_mut_ptr() as *mut c_void;
        let queue = unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue_raw).unwrap() };
        let fence = unsafe { ID3D12Fence::from_raw_borrowed(&fence_raw).unwrap() };
        let key = queue_raw as usize;
        let mut held = Held::default();
        let dead = Dead::Resource(0x1000, Some(0x5000));
        held.open.push(dead);
        let mut seal = held.reserve_seal(true).unwrap();
        seal.signals.push((queue.clone(), fence.clone(), 1));

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let owner = std::thread::spawn(move || {
            super::super::queue_submit::with(key, || {
                entered_tx.send(()).unwrap();
                let _ = done_rx.recv_timeout(Duration::from_secs(2));
            });
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let signaled = unsafe { seal.signal(false) };
        let _ = done_tx.send(());
        owner.join().unwrap();
        assert!(!signaled, "the caller must defer while another thread holds the queue turn");
        assert_eq!(SIGNALED.load(Ordering::SeqCst), 0);
        held.end_seal(seal, signaled);
        assert_eq!(held.open, vec![dead], "a deferred signal keeps the sparse backing with the resource");
        assert!(held.sealed.is_empty());

        let mut worker_seal = held.reserve_seal(true).unwrap();
        worker_seal.signals.push((queue.clone(), fence.clone(), 2));
        let signaled = unsafe { worker_seal.signal(true) };
        assert!(signaled);
        held.end_seal(worker_seal, signaled);
        assert_eq!(unsafe { held.take_gone() }, vec![dead]);
        assert!(unsafe { held.take_gone() }.is_empty());
        super::super::queue_submit::release(key, || 0);
    }

    #[test]
    fn a_retiring_queues_mark_stays_with_the_held_sparse_block() {
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let dead = Dead::Resource(0x1000, Some(0x5000));
            let mut held = Held::default();
            held.open.push(dead);
            assert!(held.begin_seal_for(&[], &[], true, true).is_none(), "a preparing or failed retirement must keep the batch open");
            assert_eq!(held.open, vec![dead]);
            // No active queues remain, but the installed retirement mark is still pending.
            let seal = held.begin_seal_for(&[], &[(fence.clone(), 1)], false, true).unwrap();
            assert!(seal.signal(true));
            held.end_seal(seal, true);
            assert!(held.take_gone().is_empty(), "an empty active set is not retirement completion");
            fence.Signal(1).unwrap();
            assert_eq!(held.take_gone(), vec![dead]);
            assert!(held.take_gone().is_empty(), "released exactly once");
        }
    }

    /// A held resource stays while a queue has not got past the work submitted before it was
    /// released, and goes once the queue has.
    #[test]
    fn a_held_resource_goes_when_the_queue_is_past_its_batch() {
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).unwrap();
            // the queue stands still, as with work in flight: it waits for a fence nobody has signalled
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            let mut res: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4096,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
            let raw = res.unwrap().into_raw() as usize;

            let mut held = Held::default();
            held.open.push(Dead::Resource(raw, None));
            let queues = [queue.clone()];
            assert!(held.drain(&queues, false).is_empty(), "the queue has not passed the batch's fence value");
            std::thread::sleep(Duration::from_millis(100));
            assert!(held.drain(&queues, false).is_empty(), "still in flight: still held");
            assert!(!held.is_empty());

            gate.Signal(1).unwrap();
            let start = Instant::now();
            let mut gone = Vec::new();
            while gone.is_empty() && start.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(5));
                gone = held.drain(&queues, false);
            }
            assert_eq!(gone, vec![Dead::Resource(raw, None)], "released once the queue is past the batch");
            assert!(held.is_empty());
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
    }

    /// Queues found busy are taken to be for a moment, and looked at again after it.
    #[test]
    fn busy_queues_are_looked_at_again_after_a_moment() {
        let busy = Busy::default();
        let t = Instant::now();
        assert!(!busy.is(t), "never looked at");
        busy.found(t);
        assert!(busy.is(t) && busy.is(t + BUSY_FOR / 2));
        assert!(!busy.is(t + BUSY_FOR));
        busy.found(t + BUSY_FOR);
        assert!(busy.is(t + BUSY_FOR + BUSY_FOR / 2));
    }

    #[test]
    fn an_own_list_reset_runs_with_the_guard_set() {
        assert!(!in_list_reset());
        assert!(own_list_reset(|| leaves_to_thread(true, false, in_list_reset())));
        assert!(!in_list_reset());
    }

    /// A release made inside a native list Reset is left to the thread: a look at the queues there
    /// takes a submit lease that a thread waiting on the Reset's lock may hold.
    #[test]
    fn a_release_inside_a_list_reset_is_left_to_the_thread() {
        assert!(!leaves_to_thread(true, false, false), "pinned, idle queues, outside a Reset: looked at");
        assert!(leaves_to_thread(true, false, true), "inside a Reset: left to the thread");
        assert!(leaves_to_thread(false, false, false) && leaves_to_thread(true, true, false));
        assert!(!in_list_reset());
        {
            let _outer = InListReset::enter();
            assert!(in_list_reset());
            drop(InListReset::enter());
            assert!(in_list_reset(), "a nested guard restores the outer state");
        }
        assert!(!in_list_reset());
        let r = std::panic::catch_unwind(|| {
            let _g = InListReset::enter();
            panic!("inside");
        });
        assert!(r.is_err() && !in_list_reset(), "a panic does not leave it set");
    }

    /// The resources named to `release_now` go at once inside it on its thread alone, nested scopes
    /// keep the outer ones, and nothing stays named after it (a panic too).
    #[test]
    fn release_now_names_its_resources_on_its_thread_only() {
        assert!(!is_release_now(0x1000));
        release_now(&[0x1000, 0x2000], || {
            assert!(is_release_now(0x1000) && is_release_now(0x2000) && !is_release_now(0x3000));
            release_now(&[0x3000], || assert!(is_release_now(0x3000) && is_release_now(0x1000)));
            assert!(!is_release_now(0x3000) && is_release_now(0x2000), "the inner scope's alone gone");
            std::thread::spawn(|| assert!(!is_release_now(0x1000), "another thread's releases are held")).join().unwrap();
        });
        assert!(!is_release_now(0x1000) && !is_release_now(0x2000));
        let r = std::panic::catch_unwind(|| release_now(&[0x4000], || panic!("inside")));
        assert!(r.is_err() && !is_release_now(0x4000), "a panic does not leave it named");
        release_now(&[], || assert!(!is_release_now(0)));
    }

    /// With no queue at all nothing can be in flight: the next drain lets the batch go.
    #[test]
    fn without_queues_a_batch_goes_at_once() {
        let mut held = Held::default();
        held.open.push(Dead::Resource(0x1000, None));
        held.open.push(Dead::Pipeline(0x2000));
        assert_eq!(unsafe { held.drain(&[], false) }, vec![Dead::Resource(0x1000, None), Dead::Pipeline(0x2000)]);
        assert!(held.is_empty());
    }

    /// A pipeline state XCL lets go goes into a batch (a list in flight may bind it), and the
    /// thread here releases it once the queues are past – through its COM Release. (That a batch
    /// waits for a busy queue is `a_held_resource_goes_when_the_queue_is_past_its_batch`.)
    #[test]
    fn a_pipeline_xcl_lets_go_is_released_by_the_thread() {
        use std::sync::atomic::AtomicU32;
        #[repr(C)]
        struct Fake {
            vt: *const usize,
            refs: AtomicU32,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            (*(this as *const Fake)).refs.fetch_sub(1, Ordering::SeqCst) - 1
        }
        let vt = [0usize, add_ref as usize, release as usize];
        let fake = Box::new(Fake { vt: vt.as_ptr(), refs: AtomicU32::new(1) });
        let p = &*fake as *const Fake as usize;
        hold_pipeline(p);
        assert!(enabled());
        // (a queue XCL knows of may still be busy: the batch waits for its fence)
        let start = Instant::now();
        while fake.refs.load(Ordering::SeqCst) != 0 && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(fake.refs.load(Ordering::SeqCst), 0, "released once the queues are past");
        hold_pipeline(0);
    }

    /// Inside a native list Reset `hold` makes no look at the queues: the last release is not made on
    /// the calling thread (the late-release thread lets it go, at its own time).
    #[test]
    fn hold_inside_a_list_reset_leaves_the_release_to_the_thread() {
        use std::sync::atomic::AtomicU32;
        use std::thread::ThreadId;
        #[repr(C)]
        struct Fake {
            vt: *const usize,
            refs: AtomicU32,
            released_on: Mutex<Option<ThreadId>>,
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            (*(this as *const Fake)).refs.fetch_add(1, Ordering::SeqCst) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let f = &*(this as *const Fake);
            *f.released_on.lock().unwrap() = Some(std::thread::current().id());
            f.refs.fetch_sub(1, Ordering::SeqCst) - 1
        }
        // (an adopted object: the original table sits before the one the object points at)
        let orig = [0usize, add_ref as usize, release as usize];
        let ext = [orig.as_ptr() as usize, 0, 0, 0];
        let fake = Box::new(Fake { vt: unsafe { ext.as_ptr().add(1) }, refs: AtomicU32::new(1), released_on: Mutex::new(None) });
        let p = &*fake as *const Fake as usize;
        {
            let _in_reset = InListReset::enter();
            unsafe { hold(p, true, None) };
        }
        assert_ne!(*fake.released_on.lock().unwrap(), Some(std::thread::current().id()), "not released by the caller");
        let start = Instant::now();
        while fake.refs.load(Ordering::SeqCst) != 0 && start.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(fake.refs.load(Ordering::SeqCst), 0, "the thread lets it go");
        assert_ne!(*fake.released_on.lock().unwrap(), Some(std::thread::current().id()));
    }

    /// The removal report's line comes back on the thread that holds `HELD` (a fault there reaches
    /// the exception filter with it held), without waiting for it.
    #[test]
    fn the_removal_line_does_not_wait_for_the_held_lock() {
        let guard = HELD.lock().unwrap_or_else(|e| e.into_inner());
        let _ = held_line_at_removal();
        drop(guard);
    }

    /// A queue already in the seal's list is not added again; new ones keep their order.
    #[test]
    fn a_mapping_queue_already_known_is_not_signalled_twice() {
        let mut queues = vec![10usize, 20];
        push_new(&mut queues, vec![20, 30, 30], |&q| q);
        assert_eq!(queues, [10, 20, 30]);
        push_new(&mut queues, Vec::new(), |&q| q);
        assert_eq!(queues, [10, 20, 30]);
    }

    /// Closing a batch takes the open one out (what is released meanwhile is behind later signals),
    /// and a batch whose signals failed goes back, in order.
    #[test]
    fn what_is_held_is_counted_by_kind() {
        let kinds: Vec<usize> = [Dead::Resource(1, None), Dead::Pipeline(2), Dead::Heap(3), Dead::Unmap(4), Dead::Block(5)].iter().map(kind_of).collect();
        assert_eq!(kinds, [0, 1, 2, 3, 4]);
        assert_eq!(
            held_text([300, 2, 3, 40, 5], 48 << 20, 2, Some(Duration::from_millis(1500))),
            "late releases held: 300 resources, 2 pipelines, 3 heaps (48 MB), 40 unmaps, 5 blocks; 2 batches closed, the oldest 1500 ms"
        );
        let n = AtomicU64::new(1);
        count_down(&n, 2);
        assert_eq!(n.load(Ordering::Relaxed), 0, "never below 0");
    }

    #[test]
    fn a_batch_whose_signals_failed_goes_back_in_order() {
        let mut held = Held::default();
        held.open.push(Dead::Resource(0x1000, Some(0x5000)));
        let seal = unsafe { held.begin_seal(&[], true) }.expect("a batch to close");
        assert!(held.open.is_empty() && held.sealed.is_empty());
        held.open.push(Dead::Resource(0x2000, None));
        held.end_seal(seal, false);
        assert_eq!(held.open, vec![Dead::Resource(0x1000, Some(0x5000)), Dead::Resource(0x2000, None)], "resource and its block back, in order");
        assert!(held.sealed.is_empty());
        let seal = unsafe { held.begin_seal(&[], true) }.unwrap();
        held.end_seal(seal, true);
        assert!(held.open.is_empty() && held.sealed.len() == 1);
        assert!(unsafe { held.begin_seal(&[], true) }.is_none(), "nothing open");
    }

    /// A batch in the middle of its seal still counts as held (a pinned `hold` waits for it), and
    /// only one seal runs at a time: the open batch waits for the next one.
    #[test]
    fn a_seal_in_flight_counts_as_held_and_is_the_only_one() {
        let mut held = Held::default();
        held.open.push(Dead::Resource(0x1000, None));
        let mut seal = held.reserve_seal(true).unwrap();
        assert!(held.open.is_empty() && held.sealed.is_empty());
        assert!(!held.is_empty(), "the batch in the seal is not lost to is_empty");
        held.open.push(Dead::Resource(0x2000, None));
        assert!(held.reserve_seal(true).is_none(), "no second seal at once");
        assert!(unsafe { held.prepare_seal(&mut seal, &[], &[], false) }.is_some());
        assert_eq!(seal.dead, vec![Dead::Resource(0x1000, None)]);
        assert_eq!(held.open, vec![Dead::Resource(0x2000, None)], "left open for the next one");
        held.end_seal(seal, true);
        assert!(!held.is_empty());
        let seal = unsafe { held.begin_seal(&[], true) }.expect("free again");
        held.end_seal(seal, true);
        assert!(!seal_due(true, false, true, None) && !seal_due(false, true, true, None));
        assert!(seal_due(false, false, true, Some(Duration::ZERO)));
        assert!(!seal_due(false, false, false, Some(Duration::ZERO)) && seal_due(false, false, false, Some(SEAL_EVERY)));
    }

    /// A heap held again behind a recycled texture's unmapping is held again once only: under a
    /// steady run of recycles before it in each pass it would otherwise never go.
    #[test]
    fn a_heap_is_held_again_once_only() {
        let mut again = None;
        assert!(!hold_again_once(&mut again, 0x10, false), "no recycle before it: it goes");
        assert!(hold_again_once(&mut again, 0x10, true), "held again behind the recycle");
        assert!(!hold_again_once(&mut again, 0x10, true), "a recycle before it again: it goes now");
        assert!(again.as_ref().is_some_and(|s| s.is_empty()), "forgotten once it goes");
        assert!(hold_again_once(&mut again, 0x10, true), "a new heap at the same address: once again");
    }
}

//! GPU-owned textures in title memory, aliased as on the console.
//!
//! A console title places render targets, depth buffers and UAV textures at addresses of its
//! own memory and reuses that memory: transient targets of a frame share it, and it creates
//! several resource objects over the same address expecting one memory (seen on XDefiant: 16
//! placements at an occupied address in its first seconds, also of other formats and sizes).
//! A committed PC resource per placement breaks that – what the GPU writes through one never
//! shows in the other. So these textures are placed in *arenas*: D3D12 default heaps (video
//! memory) standing for ranges of the title's address space (32 MiB+), at the offset of their
//! address in it. Resources at one address then share memory as on the console (the same
//! description: the same PC layout, so the same texels). The CPU never sees these textures
//! (on the console it could, but GPU-owned targets are not CPU-written).
//!
//! Arenas cost video memory for whole ranges, and a placement straddling two made a third over
//! both while the two lived on with their resources: a retail game's streaming targets, packed
//! back to back over 3.5 GB of its addresses, made 15 GB of arenas in two seconds – past the
//! card's memory and the system's commit, and the device was removed. So the first choice is
//! the console's own model (`Pages`): a 64 KiB page of video memory for each 64 KiB page of
//! the title's address a target covers, and each target a reserved (tiled) resource whose tiles
//! are mapped onto the pages of its addresses. Targets at one address share pages, a page
//! exists once however many targets cover it, and what no target covers takes nothing.
//! Arenas remain for what cannot be tiled (an address not 64 KiB aligned, a resource the
//! driver does not make reserved: D32S8, MSAA): heaps of the placement's size, shared by
//! placements inside them, let go 2 s after their last resource (256 MiB ones: 2.8 GB of D32S8).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

/// A heap of video memory for placements at title addresses `[base, base + size)`.
struct Arena<H> {
    dev: usize,
    base: usize,
    size: usize,
    /// the heap's alignment (a placement that needs more does not go in)
    align: usize,
    heap: H,
    /// resources placed in it
    users: u32,
    /// when the last of them went
    idle_since: Option<std::time::Instant>,
    id: u64,
}

/// The arenas, apart from D3D12 (`H`: the heap; numbers in the tests).
struct Arenas<H> {
    list: Vec<Arena<H>>,
    next_id: u64,
}

impl<H: Clone> Arenas<H> {
    const fn new() -> Self {
        Arenas { list: Vec::new(), next_id: 0 }
    }

    /// Return expired heaps for `dev` (preserving insertion order) to retire/drop outside `ARENAS.lock()`.
    fn sweep_dropped_for(&mut self, dev: usize, now: std::time::Instant) -> Vec<H> {
        let is_expired = |a: &Arena<H>| a.dev == dev && a.users == 0 && a.idle_since.is_some_and(|t| now.duration_since(t) >= IDLE);
        if !self.list.iter().any(is_expired) {
            return Vec::new();
        }
        let mut dropped = Vec::new();
        let mut kept = Vec::with_capacity(self.list.len());
        for a in self.list.drain(..) {
            if is_expired(&a) {
                dropped.push(a.heap);
            } else {
                kept.push(a);
            }
        }
        self.list = kept;
        dropped
    }

    /// Place `bytes` at `va` (`align`) on `dev`; returns `(placement, expired_heaps)` without dropping inside `ARENAS.lock()`.
    fn take_for(&mut self, dev: usize, va: usize, bytes: usize, align: usize, now: std::time::Instant, make: impl FnOnce(usize, usize) -> Option<H>) -> (Option<(H, usize, u64)>, Vec<H>) {
        let expired = self.sweep_dropped_for(dev, now);
        let fits = |a: &Arena<H>| a.dev == dev && a.align >= align && a.base <= va && va + bytes <= a.base + a.size && (va - a.base) % align == 0;
        let i = match self.list.iter().rposition(fits) {
            Some(i) => i,
            None => {
                let size = bytes.div_ceil(align) * align;
                let Some(heap) = make(size, align) else { return (None, expired) };
                self.next_id += 1;
                self.list.push(Arena { dev, base: va, size, align, heap, users: 0, idle_since: None, id: self.next_id });
                self.list.len() - 1
            }
        };
        let a = &mut self.list[i];
        a.users += 1;
        a.idle_since = None;
        (Some((a.heap.clone(), va - a.base, a.id)), expired)
    }

    /// A resource in arena `id` released.
    fn release(&mut self, id: u64, now: std::time::Instant) {
        if let Some(a) = self.list.iter_mut().find(|a| a.id == id) {
            a.users = a.users.saturating_sub(1);
            if a.users == 0 {
                a.idle_since = Some(now);
            }
        }
    }

    fn bytes(&self) -> usize { self.list.iter().map(|a| a.size).sum() }
    fn bytes_for(&self, dev: usize) -> usize {
        self.list.iter().filter(|a| a.dev == dev).fold(0, |bytes, a| bytes.saturating_add(a.size))
    }
}

// D3D12 heaps are free-threaded
unsafe impl Send for Arenas<ID3D12Heap> {}

static ARENAS: Mutex<Arenas<ID3D12Heap>> = Mutex::new(Arenas::new());
/// resource → its arena's id
static ARENA_OF: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
/// bytes of every arena made
static MADE_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// (bytes of the arenas in use, bytes of all arenas made) – `XCL_ACTIVITY`
pub fn arena_bytes() -> (usize, usize) {
    (ARENAS.lock().unwrap().bytes(), MADE_BYTES.load(std::sync::atomic::Ordering::Relaxed))
}

pub(super) fn arena_bytes_for(device: usize) -> usize {
    ARENAS.lock().unwrap().bytes_for(device)
}

/// `(union, sum)` of the byte ranges `(base, size)`: the title addresses they cover once, and their
/// bytes counted for each; `sum - union` is memory standing twice for the same title addresses.
fn cover(ranges: &mut [(usize, usize)]) -> (usize, usize) {
    ranges.sort_unstable();
    let (mut union, mut sum, mut end) = (0usize, 0usize, 0usize);
    for &(base, size) in ranges.iter() {
        let top = base.saturating_add(size);
        sum = sum.saturating_add(size);
        if top > end {
            union += top - base.max(end);
            end = top;
        }
    }
    (union, sum)
}

/// The governor's 10 s line about the title's GPU-owned textures (`XCL_VRAM_GOVERNOR_LINE`): on the
/// target pages by kind, each page counted for every texture on it and once (equal: no two live
/// textures share a page, the title's aliases are not live at once), the extra tiles past the
/// console size by texture size, and the arenas over the title's addresses (bytes standing twice
/// for addresses two arenas cover: placements the arenas did not keep aliased).
pub(super) fn targets_line(device: usize) -> String {
    let mb = |n: usize| n * PAGE >> 20;
    let (mut by_texture, mut extra_items) = ([0usize; 4], Vec::new());
    let mut once = KindSplit::default();
    {
        let g = PAGES.lock().unwrap();
        if let Some(Some(p)) = g.get(&device) {
            once.add(p.pages.values(), p.extra_pages.values());
            for t in p.targets.values() {
                let levels = t.levels.as_ref().map_or(&[][..], |l| &l.group_tiles);
                by_texture[page_kind(t.desc.flags, t.levels.is_some())] += held_pages(&t.used, &t.used_extra, levels);
                let extra = t.used_extra.len() + levels.iter().map(|(_, e)| e.len()).sum::<usize>();
                if extra > 0 {
                    extra_items.push((t.desc.width, t.desc.height, t.desc.format, extra));
                }
            }
        }
    }
    let mut arenas: Vec<(usize, usize)> = ARENAS.lock().unwrap().list.iter().filter(|a| a.dev == device).map(|a| (a.base, a.size)).collect();
    let n_arenas = arenas.len();
    let (union, sum) = cover(&mut arenas);
    let extra: Vec<String> = super::size_census::size_census(&extra_items)
        .iter()
        .take(5)
        .map(|((w, h), n, pages, _)| format!("{w}x{h} ×{n} {}", mb(*pages)))
        .collect();
    format!(
        "vram governor (10 s): GPU-owned textures MB, by texture / each page once: render target or UAV {} / {}, depth {} / {} (equal: the title's aliases share their pages, none stand twice); extra tiles past the console size {} (the PC's 64 KiB tiles over the right and bottom edges, the packed mips and unaligned starts: they hold texels, kept), by size {}; arenas {} MB in {n_arenas} over {} MB of title addresses ({} MB over addresses another arena covers too)",
        mb(by_texture[2]), mb(once.by_kind[2]), mb(by_texture[3]), mb(once.by_kind[3]), mb(once.extra),
        if extra.is_empty() { "none".to_string() } else { extra.join(", ") },
        sum >> 20, union >> 20, sum.saturating_sub(union) >> 20
    )
}
static PLACED_TEXTURES: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// `XCL_TEXTURE_BUDGET_EVICT=1`: retain CPU-side identities for live texture SRVs. This is
/// preparation only: recorded command lists can still name older descriptor contents, so these
/// records do not make descriptor replacement or texture eviction GPU-safe.
#[inline]
pub(super) fn srv_tracking_enabled() -> bool {
    #[cfg(test)]
    if SRV_TRACKING_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TEXTURE_BUDGET_EVICT").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: XCL_TEXTURE_BUDGET_EVICT=1 - tracking live texture SRV metadata only; texture mappings and descriptors are unchanged");
        }
        on
    })
}

#[cfg(test)]
static SRV_TRACKING_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct SharedViewEpoch(u64);

enum EpochRetirement<R> {
    Reserved,
    Receipt(R),
    Poisoned,
}

struct SharedViewEpochs<R> {
    next: u64,
    poisoned: bool,
    pending: Vec<(SharedViewEpoch, EpochRetirement<R>)>,
}

impl<R> SharedViewEpochs<R> {
    const fn new() -> Self {
        Self { next: 0, poisoned: false, pending: Vec::new() }
    }

    fn reserve(&mut self) -> SharedViewEpoch {
        self.next = self.next.checked_add(1).expect("shared view heap epoch overflow");
        let epoch = SharedViewEpoch(self.next);
        self.pending.push((epoch, EpochRetirement::Reserved));
        epoch
    }

    fn cancel(&mut self, epoch: SharedViewEpoch) {
        match self.pending.iter().position(|entry| entry.0 == epoch) {
            Some(i) if matches!(self.pending[i].1, EpochRetirement::Reserved) => {
                self.pending.remove(i);
            }
            _ => self.poisoned = true,
        }
    }

    fn attach(&mut self, epoch: SharedViewEpoch, receipt: R) {
        match self.pending.iter_mut().find(|entry| entry.0 == epoch) {
            Some((_, state @ EpochRetirement::Reserved)) => *state = EpochRetirement::Receipt(receipt),
            _ => self.poisoned = true,
        }
    }

    fn poison(&mut self, epoch: SharedViewEpoch) {
        match self.pending.iter_mut().find(|entry| entry.0 == epoch) {
            Some((_, state @ EpochRetirement::Reserved)) => *state = EpochRetirement::Poisoned,
            _ => self.poisoned = true,
        }
    }

    fn sweep(&mut self, complete: impl Fn(&R) -> bool) {
        self.pending.retain(|(_, state)| !matches!(state, EpochRetirement::Receipt(receipt) if complete(receipt)));
    }

    fn quiescent(&mut self, complete: impl Fn(&R) -> bool) -> bool {
        self.sweep(complete);
        !self.poisoned && self.pending.is_empty()
    }
}

fn with_quiescent_epochs<R, T>(
    tracking_enabled: bool,
    epochs: &Mutex<SharedViewEpochs<R>>,
    complete: impl Fn(&R) -> bool,
    mutation: impl FnOnce() -> T,
) -> Option<T> {
    if !tracking_enabled {
        return None;
    }
    let mut epochs = epochs.lock().unwrap();
    if !epochs.quiescent(complete) {
        return None;
    }
    let result = mutation();
    drop(epochs);
    Some(result)
}

static SHARED_VIEW_EPOCHS: Mutex<SharedViewEpochs<super::alloc_pool::SubmissionReceipt>> =
    Mutex::new(SharedViewEpochs::new());

pub(super) fn reserve_shared_view_epoch() -> SharedViewEpoch {
    let mut epochs = SHARED_VIEW_EPOCHS.lock().unwrap();
    epochs.sweep(super::alloc_pool::SubmissionReceipt::is_complete);
    epochs.reserve()
}

pub(super) fn cancel_shared_view_epoch(epoch: SharedViewEpoch) {
    SHARED_VIEW_EPOCHS.lock().unwrap().cancel(epoch);
}

pub(super) fn attach_shared_view_epoch(epoch: SharedViewEpoch, receipt: super::alloc_pool::SubmissionReceipt) {
    SHARED_VIEW_EPOCHS.lock().unwrap().attach(epoch, receipt);
}

pub(super) fn poison_shared_view_epoch(epoch: SharedViewEpoch) {
    SHARED_VIEW_EPOCHS.lock().unwrap().poison(epoch);
}

/// Run a descriptor mutation only while every tracked shared-view submission is retired, holding
/// the epoch lock until the mutation ends so a new reservation cannot cross the check. This lock
/// is outermost: the closure may take descriptor backing/tracker locks, but must not submit GPU
/// work or call anything that reserves another shared-view epoch.
///
/// A missing post-execute receipt permanently returns `None`, so an untracked submission (or a
/// reused queue address) can never be mistaken for quiescence.
#[allow(dead_code)] // consumed by the later descriptor-rewrite stage
pub(super) fn with_quiescent_shared_view_heap<T>(mutation: impl FnOnce() -> T) -> Option<T> {
    let tracking = srv_tracking_enabled();
    let r = with_quiescent_epochs(tracking, &SHARED_VIEW_EPOCHS, super::alloc_pool::SubmissionReceipt::is_complete, mutation);
    if tracking {
        super::async_refresh::epoch_check(r.is_none());
    }
    r
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct SrvSlot {
    heap_generation: u64,
    slot: u32,
}

impl SrvSlot {
    fn of(slot: &super::console_heap::Slot) -> Self {
        Self { heap_generation: slot.generation, slot: slot.k }
    }
}

/// Numeric COM identities are never dereferenced here. Resource and heap lifetime hooks remove
/// them; a later descriptor-generation design must still prove queue-fence safety before use.
#[derive(Clone, Copy)]
#[cfg_attr(not(test), allow(dead_code))]
struct TrackedSrv {
    generation: u64,
    device: usize,
    resource: usize,
    pc_srv: u64,
    shared_srv: u64,
    index: u32,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    /// Exact XCL ABI descriptor bytes written for this logical generation. Only shared-heap slots
    /// are tracked: their global word-0 index makes an unhooked raw overwrite observable.
    words: [u32; 8],
}

#[derive(Default)]
struct TrackedSrvs {
    next_generation: u64,
    by_slot: HashMap<SrvSlot, TrackedSrv>,
}

impl TrackedSrvs {
    fn write(&mut self, slot: SrvSlot, entry: Option<TrackedSrv>) {
        self.by_slot.remove(&slot);
        if let Some(mut entry) = entry {
            self.next_generation = self.next_generation.wrapping_add(1).max(1);
            entry.generation = self.next_generation;
            self.by_slot.insert(slot, entry);
        }
    }

    fn copy_range(
        &mut self,
        device: usize,
        copies: &[(SrvSlot, u64, u64, u32, SrvSlot, bool, [u32; 8], [u32; 8])],
    ) {
        let sources: Vec<_> = copies.iter().map(|(src, _, _, _, _, track_source, ..)|
            track_source.then(|| self.by_slot.get(src).copied()).flatten()).collect();
        for ((_, pc_srv, shared_srv, index, dst, _, source_words, destination_words), source) in copies.iter().zip(sources) {
            let entry = source.filter(|entry| entry.words == *source_words).map(|mut entry| {
                entry.device = device;
                entry.pc_srv = *pc_srv;
                entry.shared_srv = *shared_srv;
                entry.index = *index;
                entry.words = *destination_words;
                entry
            });
            self.write(*dst, entry);
        }
    }

    fn forget_heap(&mut self, generation: u64) {
        self.by_slot.retain(|slot, _| slot.heap_generation != generation);
    }

    fn forget_resource(&mut self, resource: usize) {
        self.by_slot.retain(|_, entry| entry.resource != resource);
    }

    /// Apply raw-memory observations made without this lock. A concurrent tracked overwrite has
    /// another logical generation and is omitted from this snapshot rather than judged against
    /// words observed for its predecessor.
    fn reconcile_observed(&mut self, observed: &[(SrvSlot, u64, Option<[u32; 8]>)]) -> Vec<(SrvSlot, TrackedSrv)> {
        let mut snapshot = Vec::new();
        for &(slot, generation, words) in observed {
            let Some(entry) = self.by_slot.get(&slot).copied().filter(|entry| entry.generation == generation) else { continue };
            if words == Some(entry.words) {
                snapshot.push((slot, entry));
            } else {
                self.by_slot.remove(&slot);
            }
        }
        snapshot
    }
}

static TRACKED_SRVS: Mutex<Option<TrackedSrvs>> = Mutex::new(None);
static TRACKED_SRV_WRITES: Mutex<()> = Mutex::new(());
static TRACKED_SRV_LIFETIMES: Mutex<()> = Mutex::new(());

pub(super) type TrackedSrvWriteGuard = std::sync::MutexGuard<'static, ()>;
pub(super) type TrackedSrvLifetimeGuard = std::sync::MutexGuard<'static, ()>;

/// Serialize an entire hooked descriptor mutation while tracking is enabled. Operation tokens
/// alone order hook starts, not native/console writes that complete in the opposite order.
pub(super) fn lock_tracked_srv_write() -> Option<TrackedSrvWriteGuard> {
    srv_tracking_enabled().then(|| TRACKED_SRV_WRITES.lock().unwrap())
}

/// Exclude final native resource Release while a tracked entry is turned into a strong owner.
/// This is deliberately distinct from `TRACKED_SRV_WRITES`: descriptor hooks hold the write gate
/// across driver calls which may make a temporary, non-final resource Release.
pub(super) fn lock_tracked_srv_lifetime() -> Option<TrackedSrvLifetimeGuard> {
    srv_tracking_enabled().then(|| TRACKED_SRV_LIFETIMES.lock().unwrap())
}

/// Record the descriptor currently in `slot`. `None` clears an SRV overwritten by another view.
pub(super) fn track_srv(
    device: usize,
    resource: usize,
    slot: &super::console_heap::Slot,
    desc: Option<D3D12_SHADER_RESOURCE_VIEW_DESC>,
    words: [u32; 8],
) {
    if !srv_tracking_enabled() || slot.shared_srv == 0 {
        return;
    }
    let texture_view = desc.is_none_or(|v| {
        v.ViewDimension != D3D12_SRV_DIMENSION_BUFFER && v.ViewDimension != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE
    });
    let entry = (resource != 0 && texture_view && is_placed_texture(resource)).then_some(TrackedSrv {
        generation: 0,
        device,
        resource,
        pc_srv: slot.pc_srv,
        shared_srv: slot.shared_srv,
        index: slot.index,
        desc,
        words,
    });
    TRACKED_SRVS.lock().unwrap().get_or_insert_with(Default::default).write(SrvSlot::of(slot), entry);
}

pub(super) fn clear_tracked_srv(slot: &super::console_heap::Slot) {
    if srv_tracking_enabled() {
        TRACKED_SRVS.lock().unwrap().get_or_insert_with(Default::default).write(SrvSlot::of(slot), None);
    }
}

pub(super) fn copy_tracked_srvs(
    device: usize,
    copies: &[(super::console_heap::Slot, super::console_heap::Slot, [u32; 8], [u32; 8])],
) {
    if !srv_tracking_enabled() || copies.is_empty() {
        return;
    }
    let copies: Vec<_> = copies
        .iter()
        .map(|(src, dst, source_words, destination_words)|
            (SrvSlot::of(src), dst.pc_srv, dst.shared_srv, dst.index, SrvSlot::of(dst),
                src.shared_srv != 0 && dst.shared_srv != 0, *source_words, *destination_words))
        .collect();
    TRACKED_SRVS.lock().unwrap().get_or_insert_with(Default::default).copy_range(device, &copies);
}

pub(super) fn forget_srv_heap(generation: u64) {
    if !srv_tracking_enabled() {
        return;
    }
    let _write = lock_tracked_srv_write();
    if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
        tracked.forget_heap(generation);
    }
}

/// Remove candidates for a descriptor heap that reached final native `Release`, while the heap
/// lifetime gate still excludes snapshots. Do not take `TRACKED_SRV_WRITES`: a descriptor hook
/// may hold it across a driver call which reenters a temporary heap Release.
pub(super) fn forget_srv_heap_after_release(
    generation: u64, lifetime: Option<&super::console_heap::HeapLifetimeGuard>,
) {
    debug_assert!(!srv_tracking_enabled() || lifetime.is_some());
    if lifetime.is_some() {
        if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
            tracked.forget_heap(generation);
        }
    }
}

fn forget_tracked_srvs_locked(resource: usize) {
    if let Some(tracked) = TRACKED_SRVS.lock().unwrap().as_mut() {
        tracked.forget_resource(resource);
    }
}

#[cfg(test)]
fn forget_tracked_srvs(resource: usize) {
    if !srv_tracking_enabled() {
        return;
    }
    let _write = lock_tracked_srv_write();
    forget_tracked_srvs_locked(resource);
}

/// Clone an owner for one exact tracked resource while final `Release` is excluded. The tracker
/// mutex makes the snapshot coherent; this does not take the descriptor-write gate. A later
/// mutator must take that gate and revalidate the logical generation, as well as lease the exact
/// heap generation, before using `pc_srv` or `shared_srv`.
#[allow(dead_code)] // consumed by the later descriptor-rewrite stage
fn lease_tracked_srv_resource(slot: SrvSlot, generation: u64) -> Option<(TrackedSrv, ID3D12Resource, super::console_heap::ViewSlotLease)> {
    let (entry, resource) = lease_tracked_srv_resource_with(slot, generation, |resource| {
        let raw = resource as *mut std::ffi::c_void;
        unsafe { ID3D12Resource::from_raw_borrowed(&raw).cloned() }
    })?;
    let heap = super::console_heap::lease_view_slot(
        slot.heap_generation, slot.slot, entry.pc_srv, entry.shared_srv, entry.index,
    )?;
    Some((entry, resource, heap))
}

fn lease_tracked_srv_resource_with<T>(
    slot: SrvSlot, generation: u64, lease: impl FnOnce(usize) -> Option<T>,
) -> Option<(TrackedSrv, T)> {
    if !srv_tracking_enabled() {
        return None;
    }
    let _lifetime = TRACKED_SRV_LIFETIMES.lock().unwrap();
    let entry = TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()?
        .by_slot
        .get(&slot)
        .copied()
        .filter(|entry| entry.generation == generation)?;
    let owner = lease(entry.resource)?;
    Some((entry, owner))
}

/// Execute one point-in-time mutation of an exact tracked SRV generation. Queue quiescence is
/// held outermost so no new shared-view submission can cross the mutation. Strong resource and
/// heap owners are acquired before `WRITE`, then the tracker generation and all eight console
/// words are revalidated immediately before `mutate` runs. The tracker mutex is not held across
/// `mutate`; `WRITE` is, so the closure must call only unhooked descriptor operations and must not
/// submit work or reserve another shared-view epoch.
///
/// Title code can write console descriptor memory without using a hook. Such a write can race
/// after the point-in-time word check, so this primitive deliberately promises no stronger
/// atomicity than the title's descriptor-lifetime rules. A mismatch fails closed and forgets only
/// the stale generation. Strong owners are dropped after `WRITE` and the tracker lock are gone.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
fn with_exact_tracked_srv_mutation<T>(
    slot: SrvSlot,
    generation: u64,
    mutate: impl FnOnce(&TrackedSrv, &ID3D12Resource, &super::console_heap::ViewSlotLease) -> T,
) -> Option<T> {
    with_exact_tracked_srv_mutation_on(
        slot,
        generation,
        lease_tracked_srv_resource,
        |slot| super::console_heap::exact_view_slot_words(slot.heap_generation, slot.slot),
        mutate,
    )
}

fn with_exact_tracked_srv_mutation_on<T, Resource, Heap>(
    slot: SrvSlot,
    generation: u64,
    lease: impl FnOnce(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(SrvSlot) -> Option<[u32; 8]>,
    mutate: impl FnOnce(&TrackedSrv, &Resource, &Heap) -> T,
) -> Option<T> {
    with_quiescent_shared_view_heap(|| {
        let (snapshot, resource, heap) = lease(slot, generation)?;
        let result = {
            let _write = lock_tracked_srv_write()?;
            let valid = {
                let mut tracked = TRACKED_SRVS.lock().unwrap();
                let current = tracked.as_mut()?.by_slot.get(&slot).copied()?;
                if current.generation != generation {
                    return None;
                }
                // This is TRACKED_SRVS -> HEAPS. Final heap cleanup drops HEAPS before taking
                // TRACKED_SRVS, and descriptor-hook lookups also take them sequentially, so there
                // is no nested inverse while the exact words are observed.
                if observe_words(slot) != Some(current.words) {
                    tracked.as_mut()?.by_slot.remove(&slot);
                    return None;
                }
                // The generation identifies the complete immutable tracker snapshot. Drop this
                // mutex before the supplied operation; WRITE keeps hooked mutations excluded.
                current
            };
            debug_assert_eq!(valid.generation, snapshot.generation);
            Some(mutate(&valid, &resource, &heap))
        };
        // `resource` and `heap` drop here, after the tracker and WRITE guards above.
        result
    })
    .flatten()
}

/// One exact tracked descriptor and the native owners which make its resource and heap safe to
/// use during a batch mutation.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
struct ExactSrvMutation<'a, Resource, Heap> {
    entry: TrackedSrv,
    resource: &'a Resource,
    heap: &'a Heap,
}

/// Execute one point-in-time mutation of a batch of tracked SRV generations. One quiescent epoch
/// and one descriptor-write exclusion cover the whole batch; missing leases and stale candidates
/// fail closed independently, in the caller's deterministic order. The operation is not called if
/// no candidate survives revalidation. The supplied operation has the same restrictions as
/// `with_exact_tracked_srv_mutation`: it must use only unhooked descriptor operations and must not
/// submit work or reserve another shared-view epoch.
///
/// Raw title descriptor writes remain outside XCL's exclusion. All eight words are observed under
/// `WRITE` immediately before the operation, but title code can still race after that point; a
/// future policy must obey the title's descriptor-lifetime rules.
#[allow(dead_code)] // consumed by the later descriptor-rewrite policy
fn with_exact_tracked_srv_mutations<T>(
    candidates: &[(SrvSlot, u64)],
    mutate: impl FnOnce(&[ExactSrvMutation<'_, ID3D12Resource, super::console_heap::ViewSlotLease>]) -> T,
) -> Option<T> {
    with_exact_tracked_srv_mutations_on(
        candidates,
        lease_tracked_srv_resource,
        |slots| super::console_heap::view_slot_words(slots),
        mutate,
    )
}

fn with_exact_tracked_srv_mutations_on<T, Resource, Heap>(
    candidates: &[(SrvSlot, u64)],
    mut lease: impl FnMut(SrvSlot, u64) -> Option<(TrackedSrv, Resource, Heap)>,
    observe_words: impl FnOnce(&[(u64, u32)]) -> Vec<Option<[u32; 8]>>,
    mutate: impl FnOnce(&[ExactSrvMutation<Resource, Heap>]) -> T,
) -> Option<T> {
    if !srv_tracking_enabled() {
        return None;
    }
    let mut seen = HashSet::new();
    let candidates: Vec<_> = candidates.iter().copied().filter(|candidate| seen.insert(*candidate)).collect();
    if candidates.is_empty() {
        return None;
    }
    with_quiescent_shared_view_heap(|| {
        let leased: Vec<_> = candidates
            .into_iter()
            .filter_map(|(slot, generation)| lease(slot, generation).map(|(snapshot, resource, heap)| {
                (slot, generation, snapshot, resource, heap)
            }))
            .collect();
        if leased.is_empty() {
            return None;
        }
        let slots: Vec<_> = leased.iter().map(|(slot, ..)| (slot.heap_generation, slot.slot)).collect();

        // `leased` owns every native object and was declared before `write`: unwind therefore
        // drops the later-declared guard first, even for candidates rejected below.
        let mut valid = Vec::with_capacity(leased.len());
        let write = lock_tracked_srv_write()?;
        let observed = observe_words(&slots);
        let mut validated = Vec::with_capacity(leased.len());
        {
            let mut tracked = TRACKED_SRVS.lock().unwrap();
            let tracked = tracked.as_mut()?;
            for (i, (slot, generation, snapshot, ..)) in leased.iter().enumerate() {
                let Some(current) = tracked.by_slot.get(slot).copied() else {
                    validated.push(None);
                    continue;
                };
                if current.generation != *generation {
                    validated.push(None);
                    continue;
                }
                let words = observed.get(i).copied().flatten();
                if words != Some(current.words) {
                    // `current` was read under this mutex and still names the requested exact
                    // generation, so removal cannot erase a concurrent replacement.
                    tracked.by_slot.remove(slot);
                    validated.push(None);
                    continue;
                }
                debug_assert_eq!(snapshot.generation, current.generation);
                validated.push(Some(current));
            }
        }
        for ((_, _, _, resource, heap), entry) in leased.iter().zip(validated) {
            if let Some(entry) = entry {
                valid.push(ExactSrvMutation { entry, resource, heap });
            }
        }
        if valid.is_empty() {
            drop(write);
            drop(valid);
            drop(leased);
            return None;
        }
        let result = mutate(&valid);
        drop(write);
        drop(valid);
        drop(leased);
        Some(result)
    })
    .flatten()
}

/// An exact, on-demand snapshot for a future residency consumer. It is deliberately not on the
/// submit path: scanning every live SRV there would turn descriptor count into foreground cost.
/// A consumer must still capture descriptor generations with recorded lists and queue fences;
/// title code can raw-write descriptor memory immediately after this point-in-time snapshot.
#[allow(dead_code)]
fn reconciled_tracked_srvs() -> Vec<(SrvSlot, TrackedSrv)> {
    if !srv_tracking_enabled() {
        return Vec::new();
    }
    let candidates: Vec<_> = TRACKED_SRVS
        .lock()
        .unwrap()
        .as_ref()
        .map(|tracked| tracked.by_slot.iter().map(|(&slot, entry)| (slot, entry.generation)).collect())
        .unwrap_or_default();
    let slots: Vec<_> = candidates.iter().map(|(slot, _)| (slot.heap_generation, slot.slot)).collect();
    let words = super::console_heap::view_slot_words(&slots);
    let observed: Vec<_> = candidates
        .into_iter()
        .zip(words)
        .map(|((slot, generation), words)| (slot, generation, words))
        .collect();
    TRACKED_SRVS.lock().unwrap().as_mut().map_or_else(Vec::new, |tracked| tracked.reconcile_observed(&observed))
}

/// A texture backed by one of the aliasable D3D12 heaps.
pub(super) fn is_placed_texture(resource: usize) -> bool {
    PLACED_TEXTURES.lock().unwrap().as_ref().is_some_and(|textures| textures.contains(&resource))
}

#[cfg(test)]
pub(super) fn forget(resource: usize) {
    forget_tracked_srvs(resource);
    forget_resource_backing(resource);
}

/// Remove descriptor records after native final `Release`, while the caller still holds the
/// lifetime gate acquired before that call. Do not acquire the descriptor-write gate here: an
/// unrelated hook may hold it across a driver call whose temporary resource Release waits on the
/// lifetime gate. The tracker mutex makes removal atomic with lease snapshots. A future descriptor
/// transaction must take the write gate and revalidate the exact generation and descriptor words;
/// a same-resource descriptor hook concurrent with final Release is invalid object lifetime use.
/// Once this returns no new resource lease can start, so the caller may drop the lifetime gate
/// before doing unrelated sparse/page/arena cleanup.
pub(super) fn forget_tracked_after_resource_release(
    resource: usize, lifetime: Option<&TrackedSrvLifetimeGuard>,
) {
    debug_assert!(!srv_tracking_enabled() || lifetime.is_some());
    if lifetime.is_some() {
        forget_tracked_srvs_locked(resource);
    }
}

fn forget_resource_backing(resource: usize) {
    let _ = forget_for_recycle(resource, false);
}

/// Maximum idle reserved sampled textures kept per device for reuse (#1268).
/// Reserved resources hold no backing memory of their own (tiles are unmapped when parked).
const RESERVED_POOL_MAX: usize = 512;

fn reserved_pool_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_RESERVED_POOL").ok().as_deref() != Some("0"))
}

/// Hand the title reserved textures whose VA predates the work in flight where possible: the
/// pool also takes render targets, depth and UAV textures, spares are made ahead per description
/// (`reserved_spares`), and a placement that still has to make a new one waits for its page
/// tables (`wait_new_placement`).
///
/// This works around amdgpu, the Linux kernel driver: it runs a process's page-table updates in
/// order on one queue, and every unmap and every sparse rebind (REPLACE frees the old range) waits
/// for all command submissions of the VM first. So while a frame is in flight, a reserved texture
/// made after its submit has no page-table entries at all, not even PRT ones, until that frame is
/// done. A console title may write a descriptor of a texture it has just placed that work it
/// already submitted reads (on the console the memory is there): a GPU page fault (a retail title on
/// Wine + RADV). A texture from the pool has had its entries since before: a rebind still lands
/// late, but the work in flight reads the NULL (PRT) tile meanwhile, not an invalid page.
///
/// Windows drivers do not order page-table updates behind running work like that, and the extra
/// CreateReservedResource calls and waits cost time on the title's thread, so it is on by default
/// only under Wine on an AMD adapter (`live_decide`). `XCL_LIVE_RESERVED=1` / `0` forces it on or
/// off anywhere; `XCL_RESERVED_POOL=0` turns it off with the pool.
fn live_reserved_for(dev: &ID3D12Device) -> bool {
    let forced = std::env::var("XCL_LIVE_RESERVED").ok();
    reserved_pool_enabled() && live_decide(forced.as_deref(), crate::util::under_wine(), || unsafe { pick_vendor(vulkan_vendor(dev), || adapter_vendor(dev)) })
}

/// The GPU's vendor: the Vulkan physical device's when known, else DXGI's. Under Proton, DXVK's
/// DXGI may report an NVIDIA GPU as AMD (for games that check), while the Vulkan device that
/// vkd3d-proton drives (and the kernel driver behind it) is the real one.
fn pick_vendor(vulkan: Option<u32>, dxgi: impl FnOnce() -> Option<u32>) -> Option<u32> {
    vulkan.or_else(dxgi)
}

/// `VkPhysicalDeviceProperties::vendorID` of the physical device vkd3d-proton made `dev` on,
/// through its `ID3D12DXVKInteropDevice` (None: not vkd3d-proton, or no Vulkan loader).
unsafe fn vulkan_vendor(dev: &ID3D12Device) -> Option<u32> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress, LoadLibraryA};
    // ID3D12DXVKInteropDevice (vkd3d-proton's include/vkd3d_device_vkd3d_ext.idl)
    const IID_INTEROP: windows::core::GUID = windows::core::GUID::from_u128(0x39da4e09_bd1c_4198_9fae_86bbe3be41fd);
    let mut interop: *mut c_void = std::ptr::null_mut();
    if dev.query(&IID_INTEROP, &mut interop).is_err() || interop.is_null() {
        return None;
    }
    let interop = windows::core::IUnknown::from_raw(interop);
    let vtbl = *(interop.as_raw() as *const *const usize);
    // IUnknown (3), GetDXGIAdapter, GetInstanceExtensions, GetDeviceExtensions, GetDeviceFeatures,
    // then GetVulkanHandles(VkInstance *, VkPhysicalDevice *, VkDevice *)
    type Handles = unsafe extern "system" fn(*mut c_void, *mut usize, *mut usize, *mut usize) -> windows::core::HRESULT;
    let get_handles: Handles = std::mem::transmute(*vtbl.add(7));
    let (mut instance, mut physical, mut device) = (0usize, 0usize, 0usize);
    get_handles(interop.as_raw(), &mut instance, &mut physical, &mut device).ok().ok()?;
    if physical == 0 {
        return None;
    }
    let mut vulkan = GetModuleHandleA(c"vulkan-1.dll".as_ptr() as *const u8);
    if vulkan.is_null() {
        vulkan = LoadLibraryA(c"vulkan-1.dll".as_ptr() as *const u8);
    }
    if vulkan.is_null() {
        return None;
    }
    let f = GetProcAddress(vulkan, c"vkGetPhysicalDeviceProperties".as_ptr() as *const u8)?;
    type Props = unsafe extern "system" fn(usize, *mut u8);
    let props: Props = std::mem::transmute(f);
    // VkPhysicalDeviceProperties: apiVersion, driverVersion, vendorID, ... (824 bytes; room to spare)
    let mut buf = vec![0u8; 4096];
    props(physical, buf.as_mut_ptr());
    let vendor = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    (vendor != 0).then_some(vendor)
}

/// `live_reserved_for`'s choice: `forced` from `XCL_LIVE_RESERVED`, else Wine on AMD (0x1002).
fn live_decide(forced: Option<&str>, wine: bool, vendor: impl FnOnce() -> Option<u32>) -> bool {
    match forced.map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => wine && vendor() == Some(0x1002),
    }
}

/// PCI vendor id of `dev`'s adapter.
unsafe fn adapter_vendor(dev: &ID3D12Device) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    let factory: IDXGIFactory4 = CreateDXGIFactory1().ok()?;
    let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(dev.GetAdapterLuid()).ok()?;
    Some(adapter.GetDesc().ok()?.VendorId)
}

/// Spare reserved textures kept made ahead per description (`XCL_RESERVED_SPARES`, default 2;
/// only where `live_reserved_for` holds): made next to a placement, they enter the pool once the
/// mapping queue passes a Signal after them, which is once their page-table entries exist.
fn reserved_spares() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_RESERVED_SPARES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2).min(16))
}

/// How many spares to make for a description with `have` pooled or pending ones.
fn spares_to_make(have: usize, want: usize) -> usize {
    want.saturating_sub(have)
}

/// (placements from the pool, new ones, spares made, µs spent making them, longest one call)
static LIVE_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn note_live_stats(pooled: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    let n = LIVE_STATS[if pooled { 0 } else { 1 }].fetch_add(1, Relaxed) + LIVE_STATS[if pooled { 1 } else { 0 }].load(Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        crate::xlog_info!(
            "D3D12.X: reserved textures placed: {} from the pool (VA live before), {} new (VA maybe not live for work in flight); {} spares made ahead, in {} ms on the placing threads (longest call {} µs)",
            LIVE_STATS[0].load(Relaxed),
            LIVE_STATS[1].load(Relaxed),
            LIVE_STATS[2].load(Relaxed),
            LIVE_STATS[3].load(Relaxed) / 1000,
            LIVE_STATS[4].load(Relaxed)
        );
    }
}

/// How long a placement that had to make a new reserved texture waits on the CPU for a Signal of
/// the mapping queue sent after it (`XCL_PLACE_MAP_WAIT_MS`, default 1000; 0: no wait). That
/// Signal completes once the texture's page-table entries exist, which is once the work in flight
/// before it is done, so the title cannot write a descriptor of it that work reads. Each such
/// placement waits on its own, also after one that timed out.
fn place_map_wait_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| std::env::var("XCL_PLACE_MAP_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000))
}

/// (new placements that waited, of them timed out, total µs, longest µs)
static NEW_WAITS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// How a wait for a fence value ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FenceWait {
    /// it had completed already
    Done,
    /// it completed within the time, after this long
    Waited(std::time::Duration),
    /// it had not completed after this long
    TimedOut(std::time::Duration),
}

/// Wait up to `ms` for `fence` to reach `value`, polling it with short sleeps. No event is
/// registered with the fence: vkd3d-proton keeps a registered handle until the value is reached,
/// so an event closed after a timeout could be signalled later under a reused handle.
unsafe fn wait_fence(fence: &ID3D12Fence, value: u64, ms: u64) -> FenceWait {
    if super::real::fence_completed(fence) >= value {
        return FenceWait::Done;
    }
    let t0 = std::time::Instant::now();
    let limit = std::time::Duration::from_millis(ms);
    loop {
        if super::real::fence_completed(fence) >= value {
            return FenceWait::Waited(t0.elapsed());
        }
        let left = limit.saturating_sub(t0.elapsed());
        if left.is_zero() {
            return FenceWait::TimedOut(t0.elapsed());
        }
        std::thread::sleep(left.min(std::time::Duration::from_micros(500)));
    }
}

/// How `wait_new_placement` ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NewWait {
    /// `XCL_PLACE_MAP_WAIT_MS=0`: no wait asked for
    Off,
    /// a Signal was queued and waited for (or timed out)
    Signalled(FenceWait),
    /// no Signal could be queued, twice: nothing tells when the texture's page tables exist
    Failed,
}

/// A placement that had to make a new reserved texture: a Signal of the mapping queue after it
/// (one retry if it cannot be queued), and a wait for it up to `place_map_wait_ms`.
unsafe fn wait_new_placement(dev_key: usize) -> NewWait {
    use std::sync::atomic::Ordering::Relaxed;
    let ms = place_map_wait_ms();
    if ms == 0 {
        return NewWait::Off;
    }
    let (fence, value) = {
        let mut g = PAGES.lock().unwrap();
        let Some(Some(pages)) = g.get_mut(&dev_key) else { return NewWait::Failed };
        let Some(value) = pages.signal_now().or_else(|| pages.signal_now()) else { return NewWait::Failed };
        (pages.fence.clone(), value)
    };
    let end = wait_fence(&fence, value, ms);
    let (took, timed_out) = match end {
        FenceWait::Done => return NewWait::Signalled(end),
        FenceWait::Waited(d) => (d, false),
        FenceWait::TimedOut(d) => (d, true),
    };
    let us = took.as_micros().min(u64::MAX as u128) as u64;
    let n = NEW_WAITS[0].fetch_add(1, Relaxed) + 1;
    if timed_out {
        NEW_WAITS[1].fetch_add(1, Relaxed);
    }
    NEW_WAITS[2].fetch_add(us, Relaxed);
    NEW_WAITS[3].fetch_max(us, Relaxed);
    if n.is_power_of_two() || timed_out {
        crate::xlog_info!(
            "D3D12.X: new reserved textures waited for their page tables: {n} ({} timed out after {ms} ms), {} ms in all, longest {} ms",
            NEW_WAITS[1].load(Relaxed),
            NEW_WAITS[2].load(Relaxed) / 1000,
            NEW_WAITS[3].load(Relaxed) / 1000
        );
    }
    NewWait::Signalled(end)
}

/// Spares `place_on_pages` reserved; dropped before `take`, the reservation is given back.
struct SpareReservation {
    dev_key: usize,
    key: Option<ReservedKey>,
    n: usize,
}

impl SpareReservation {
    /// The reserved count, now `make_spares`' to give back.
    fn take(&mut self) -> usize {
        std::mem::take(&mut self.n)
    }
}

impl Drop for SpareReservation {
    fn drop(&mut self) {
        if let (Some(key), true) = (self.key, self.n != 0) {
            if let Some(Some(pages)) = PAGES.lock().unwrap().get_mut(&self.dev_key) {
                pages.end_spare_reservation(key, self.n);
            }
        }
    }
}

/// Make the `n` spare reserved textures like `tiled` that `place_on_pages` reserved under
/// `PAGES.lock()` (`Pages::spares_in_flight`), and queue them for the pool behind one Signal of
/// the mapping queue (`reserved_spares`). The reservation is given back whatever happens; spares
/// without a Signal (it failed) are released instead.
unsafe fn make_spares(dev: &ID3D12Device, this: *mut c_void, tiled: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, key: ReservedKey, n: usize) {
    if n == 0 {
        return;
    }
    let started = std::time::Instant::now();
    let mut made: Vec<(usize, u32)> = Vec::with_capacity(n);
    for _ in 0..n {
        let mut p: *mut c_void = std::ptr::null_mut();
        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
        // (the PC creator, not the title-facing one: an idle spare is no resource of the title's,
        // so nothing that tracks those - `note_reserved`, `lut3d` - may know it; it is registered
        // when handed out, as a title's released one is: `place_on_pages`, then `device_x`)
        let hr = super::real::pc_create_reserved_resource(this, tiled as *const _ as usize, state as usize, clear as usize, riid, &mut p);
        if hr < 0 || p.is_null() {
            break;
        }
        let Some(res) = ID3D12Resource::from_raw_borrowed(&p) else { break };
        let mut total = 0u32;
        dev.GetResourceTiling(res, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        made.push((p as usize, total));
    }
    let unsignalled = {
        let mut g = PAGES.lock().unwrap();
        match g.get_mut(&(dev.as_raw() as usize)) {
            Some(Some(pages)) => {
                pages.end_spare_reservation(key, n);
                match (made.is_empty(), pages.signal_now()) {
                    (true, _) => Vec::new(),
                    (false, Some(mark)) => {
                        LIVE_STATS[2].fetch_add(made.len() as u64, std::sync::atomic::Ordering::Relaxed);
                        PENDING_RECYCLES.fetch_add(made.len(), std::sync::atomic::Ordering::Release);
                        for &(raw, total) in &made {
                            pages.pending_recycles.push_back(PendingRecycle { key, raw, total, mark });
                        }
                        Vec::new()
                    }
                    (false, None) => made,
                }
            }
            _ => made,
        }
    };
    for (raw, _) in unsignalled {
        drop(windows::core::IUnknown::from_raw(raw as *mut c_void));
    }
    let us = started.elapsed().as_micros() as u64;
    LIVE_STATS[3].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
    LIVE_STATS[4].fetch_max(us, std::sync::atomic::Ordering::Relaxed);
}

/// Exact description and uniform D3D12 resource state of a recyclable reserved sampled texture.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct ReservedKey {
    dimension: i32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mip_levels: u16,
    format: i32,
    sample_count: u32,
    sample_quality: u32,
    flags: i32,
    state: u32,
    /// the optimized clear value's bytes (`D3D12_CLEAR_VALUE`), all zero without one
    clear: [u8; CLEAR_VALUE_BYTES],
}

const CLEAR_VALUE_BYTES: usize = std::mem::size_of::<D3D12_CLEAR_VALUE>();

impl ReservedKey {
    /// `clear`: null or a `D3D12_CLEAR_VALUE`. Only its meaningful bytes count: the format, and
    /// the four colour floats, or for a depth-stencil texture the depth float and the stencil
    /// byte (the rest of the union is not initialised then).
    unsafe fn from_desc_clear(desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void) -> Self {
        let mut key = Self::from_desc(desc, state);
        if !clear.is_null() {
            // (only those bytes are read: the rest may not even be readable memory)
            let used = if desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) { 4 + 4 + 1 } else { CLEAR_VALUE_BYTES };
            std::ptr::copy_nonoverlapping(clear as *const u8, key.clear.as_mut_ptr(), used);
        }
        key
    }

    fn from_desc(desc: &D3D12_RESOURCE_DESC, state: u32) -> Self {
        Self {
            clear: [0; CLEAR_VALUE_BYTES],
            dimension: desc.Dimension.0,
            alignment: desc.Alignment,
            width: desc.Width,
            height: desc.Height,
            depth_or_array: desc.DepthOrArraySize,
            mip_levels: desc.MipLevels,
            format: desc.Format.0,
            sample_count: desc.SampleDesc.Count,
            sample_quality: desc.SampleDesc.Quality,
            flags: desc.Flags.0,
            state,
        }
    }
}

/// Bounded per-device pool of idle reserved sampled textures keyed by `(desc, state)`.
/// FIFO eviction caps the number of idle `ID3D12Resource` wrappers; evicted raw pointers are
/// returned to the caller so COM `Release` runs outside `PAGES.lock()`.
struct ReservedPool {
    by_key: std::collections::HashMap<ReservedKey, Vec<(usize, u32, u64)>>,
    order: std::collections::VecDeque<(ReservedKey, usize, u64)>,
    live_gen: std::collections::HashMap<usize, u64>,
    next_gen: u64,
    cap: usize,
}

impl ReservedPool {
    fn new(cap: usize) -> Self {
        Self {
            by_key: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            live_gen: std::collections::HashMap::new(),
            next_gen: 0,
            cap,
        }
    }

    fn compact_order(&mut self) {
        if self.live_gen.is_empty() {
            self.order.clear();
            return;
        }
        while let Some(&(_, raw, gen)) = self.order.front() {
            if self.live_gen.get(&raw) == Some(&gen) {
                break;
            }
            self.order.pop_front();
        }
        if self.order.len() > self.live_gen.len().saturating_mul(2).max(16) {
            self.order.retain(|&(_, raw, gen)| self.live_gen.get(&raw) == Some(&gen));
        }
    }

    fn count(&self, key: &ReservedKey) -> usize {
        self.by_key.get(key).map_or(0, Vec::len)
    }

    fn take(&mut self, key: &ReservedKey) -> Option<(usize, u32)> {
        let bucket = self.by_key.get_mut(key)?;
        let (raw, total, _gen) = bucket.pop()?;
        if bucket.is_empty() {
            self.by_key.remove(key);
        }
        self.live_gen.remove(&raw);
        self.compact_order();
        Some((raw, total))
    }

    fn push(&mut self, key: ReservedKey, raw: usize, total: u32) -> Option<usize> {
        if self.cap == 0 {
            return Some(raw);
        }
        let mut evicted = None;
        while self.live_gen.len() >= self.cap {
            let Some((old_key, old_raw, old_gen)) = self.order.pop_front() else { break };
            if self.live_gen.get(&old_raw) != Some(&old_gen) {
                continue;
            }
            self.live_gen.remove(&old_raw);
            if let Some(bucket) = self.by_key.get_mut(&old_key) {
                if let Some(pos) = bucket.iter().position(|&(r, _, g)| r == old_raw && g == old_gen) {
                    bucket.swap_remove(pos);
                    if bucket.is_empty() {
                        self.by_key.remove(&old_key);
                    }
                }
            }
            evicted = Some(old_raw);
            break;
        }
        let gen = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.live_gen.insert(raw, gen);
        self.by_key.entry(key).or_default().push((raw, total, gen));
        self.order.push_back((key, raw, gen));
        self.compact_order();
        evicted
    }
}

/// A `PendingRecycle::mark` no Signal reaches yet (`Pages::mark_pending_recycles`).
const UNMARKED: u64 = u64::MAX;

/// Owns a retired reserved texture until the tile-mapping queue passes its last update mark.
struct PendingRecycle {
    key: ReservedKey,
    raw: usize,
    total: u32,
    mark: u64,
}

fn promote_pending(
    pool: &mut ReservedPool,
    pending: &mut std::collections::VecDeque<PendingRecycle>,
    completed: u64,
) -> Vec<usize> {
    let mut evicted = Vec::new();
    while pending.front().is_some_and(|item| item.mark <= completed) {
        let item = pending.pop_front().unwrap();
        if let Some(old) = pool.push(item.key, item.raw, item.total) {
            evicted.push(old);
        }
    }
    evicted
}

/// Metadata for a released reserved sampled texture awaiting GPU completion in `late_release`.
#[derive(Clone, Copy)]
pub(super) struct RecycleInfo {
    dev_key: usize,
    key: ReservedKey,
    total: u32,
    was_mapped: bool,
}

static PARKING: Mutex<Option<std::collections::HashMap<usize, RecycleInfo>>> = Mutex::new(None);
static PENDING_RECYCLES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// Lets the failed-Signal test observe and retry an unmarked recycle before the background drainer.
#[cfg(test)]
static RECYCLE_DRAIN_TEST_LOCK: Mutex<()> = Mutex::new(());

pub(super) fn pending_recycles() -> bool {
    PENDING_RECYCLES.load(std::sync::atomic::Ordering::Acquire) != 0
}

/// Promotes retired textures whose tile-mapping fence mark has completed into `ReservedPool`.
/// COM `Release` of any evicted pool entries runs outside `PAGES.lock()`.
pub(super) unsafe fn drain_recycled() {
    if !pending_recycles() {
        return;
    }
    let mut evicted = Vec::new();
    {
        #[cfg(test)]
        let _drain_guard = RECYCLE_DRAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = PAGES.lock().unwrap();
        for pages in g.values_mut().flatten() {
            pages.mark_pending_recycles();
            let before = pages.pending_recycles.len();
            evicted.extend(promote_pending(
                &mut pages.reserved_pool,
                &mut pages.pending_recycles,
                pages.fence.GetCompletedValue(),
            ));
            PENDING_RECYCLES.fetch_sub(before - pages.pending_recycles.len(), std::sync::atomic::Ordering::Release);
        }
    }
    release_evicted(evicted);
}

/// Release reserved textures evicted from the pool (outside `PAGES.lock()`), with nothing of
/// XCL's left that names them.
unsafe fn release_evicted(evicted: Vec<usize>) {
    for old in evicted {
        super::real::forget_reserved(old);
        let f: unsafe extern "system" fn(*mut c_void) -> u32 = std::mem::transmute(super::real::orig_fn(old as *mut c_void, 2));
        f(old as *mut c_void);
    }
}

pub(super) fn forget_for_recycle(resource: usize, held: bool) -> Option<RecycleInfo> {
    let placed = PLACED_TEXTURES.lock().unwrap().as_mut().is_some_and(|textures| textures.remove(&resource));
    if !placed {
        return None;
    }
    let info = forget_pages(resource, held);
    if let Some(id) = ARENA_OF.lock().unwrap().as_mut().and_then(|m| m.remove(&resource)) {
        ARENAS.lock().unwrap().release(id, std::time::Instant::now());
    }
    super::placements::released(resource);
    info
}

pub(super) fn park_recyclable(resource: usize, mut info: RecycleInfo, final_state: u32) {
    info.key.state = final_state;
    PARKING.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(resource, info);
}

/// Called by `late_release` once every live GPU queue is past the batch containing `resource`.
/// Returns `true` when `resource` was retained for later reuse after its tile-mapping queue mark
/// completes (so `late_release` must not call `Release` on it).
pub(super) unsafe fn recycle_ready(resource: usize) -> bool {
    let Some(info) = PARKING.lock().unwrap().as_mut().and_then(|m| m.remove(&resource)) else {
        return false;
    };
    if !reserved_pool_enabled() {
        return false;
    }
    {
        let mut g = PAGES.lock().unwrap();
        let Some(Some(pages)) = g.get_mut(&info.dev_key) else {
            return false;
        };
        // (`XCL_HEAP_RELEASE_GATE`: any tile it still maps, mapped or not as the target had it)
        if info.was_mapped || pages.ledger.maps(resource) {
            if let Some(res) = ID3D12Resource::from_raw_borrowed(&(resource as *mut c_void)) {
                pages.unmap(res, info.total);
            }
        }
        if let Some(s) = LEDGER_HELD.lock().unwrap().as_mut() {
            s.remove(&resource);
        }
        // (its unmap's Signal failed and so did one now: kept out of the pool until one is queued)
        let mark = pages.mark().unwrap_or(UNMARKED);
        pages.pending_recycles.push_back(PendingRecycle {
            key: info.key,
            raw: resource,
            total: info.total,
            mark,
        });
        PENDING_RECYCLES.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    true
}

/// Whether a console texture with these D3D12_RESOURCE_FLAGS is the GPU's (render target,
/// depth buffer, UAV).
pub fn gpu_owned(flags: u32) -> bool {
    flags & 0x7 != 0
}

/// The pool-heap allocation class of a texture with these PC flags: true for a sampled one, whose
/// pages go in heaps of low residency priority (`XCL_VRAM_PRIORITY=0`: false for all, one class).
fn sampled_class(flags: u32) -> bool {
    residency_priorities() && !gpu_owned(flags)
}

/// A new arena's heap: `size` bytes of video memory for title addresses from `va`.
unsafe fn arena_heap(dev: &ID3D12Device, va: usize, size: usize, align: usize) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        // 64 KiB, or 4 MiB for MSAA targets
        Alignment: align as u64,
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap: Option<ID3D12Heap> = None;
    if let Err(e) = dev.CreateHeap(&desc, &mut heap) {
        crate::xlog_warn!("D3D12.X: video-memory arena for {va:#x}: CreateHeap: {e}");
        return None;
    }
    let made = MADE_BYTES.fetch_add(size, std::sync::atomic::Ordering::Relaxed) + size;
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 16 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: video-memory arena #{n} for title addresses {va:#x}..{:#x} ({made} bytes of arenas made so far)", va + size);
    }
    heap
}

/// What a heap XCL makes holds, for its residency priority: the GPU's own textures, sparse-window
/// and GPU-view tiles (`Hot`), sampled textures' pages (`Sampled`), or – found by the governor's
/// census – only pages of textures no view names or no bind read for long (`Cold`). Over the
/// video-memory budget Windows moves the heaps of lower priority to system memory first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Residency {
    Hot,
    Sampled,
    Cold,
}

impl Residency {
    fn priority(self) -> D3D12_RESIDENCY_PRIORITY {
        self.priority_in(priority_mode())
    }

    /// The priority with `XCL_VRAM_PRIORITY=mode`: 1 (own19's) puts sampled pages LOW, below the
    /// title's own allocations; 2 puts them NORMAL, beside them, and only `Cold` heaps LOW.
    fn priority_in(self, mode: u8) -> D3D12_RESIDENCY_PRIORITY {
        match self {
            Residency::Hot => D3D12_RESIDENCY_PRIORITY_HIGH,
            Residency::Sampled if mode >= 2 => D3D12_RESIDENCY_PRIORITY_NORMAL,
            Residency::Sampled | Residency::Cold => D3D12_RESIDENCY_PRIORITY_LOW,
        }
    }
}

/// `XCL_VRAM_PRIORITY` (2; `=1` own19's; `=0` none): XCL's heaps get a residency priority by what
/// they hold. 2: the GPU's own textures and sparse/GPU-view tiles HIGH, sampled textures' pages
/// NORMAL, and target-page pool heaps that hold only pages of textures no view names or no bind
/// read for long LOW (the governor's census, every 10 s: `set_heap_levels`). 1: sampled pages LOW,
/// as before – while the process was 0.7-1.0 GB over its budget all own19's run, Windows moved the
/// sampled textures' pages to system memory first, ahead of the title's own allocations. 0: the
/// driver's default for all, and sampled pages share pool heaps with the GPU's textures.
pub(super) fn priority_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| priority_mode_of(std::env::var("XCL_VRAM_PRIORITY").ok().as_deref()))
}

/// `priority_mode` of the variable's value: 0, 1 or 2; anything else (or nothing) 2.
fn priority_mode_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        Some("0") => 0,
        Some("1") => 1,
        _ => 2,
    }
}

/// Whether XCL's heaps get a residency priority by what they hold (`XCL_VRAM_PRIORITY=0`: none,
/// they keep the driver's default, and sampled pages share pool heaps with the GPU's textures).
pub(super) fn residency_priorities() -> bool {
    priority_mode() != 0
}

/// Give `heap` the residency priority of `class` (a hint: nothing is evicted, nothing waits).
/// A device without `ID3D12Device1`, or a call it refuses, is logged once and not tried again.
pub(super) unsafe fn set_residency(dev: &ID3D12Device, heap: &ID3D12Heap, class: Residency) {
    static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !residency_priorities() || FAILED.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let set = dev.cast::<ID3D12Device1>().and_then(|d| {
        let obj: ID3D12Pageable = heap.cast()?;
        d.SetResidencyPriority(1, &Some(obj), &class.priority())
    });
    match set {
        Ok(()) => {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                if priority_mode() >= 2 {
                    crate::xlog_info!("D3D12.X: XCL_VRAM_PRIORITY=2 - XCL's video-memory heaps get residency priorities: high for the GPU's own textures and sparse/GPU-view tiles, normal for sampled textures' pages, low for pool heaps holding only textures no view names or no bind read for long (=1: sampled low, as before; =0: none)")
                } else {
                    crate::xlog_info!("D3D12.X: XCL_VRAM_PRIORITY=1 - XCL's video-memory heaps get residency priorities: high for the GPU's own textures and sparse/GPU-view tiles, low for sampled textures' pages (=2: sampled normal; =0: none)")
                }
            });
        }
        Err(e) => {
            if !FAILED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::xlog_warn!("D3D12.X: XCL_VRAM_PRIORITY: SetResidencyPriority: {e} - XCL's heaps keep the default priority");
            }
        }
    }
}

/// bytes of a page – of the title's addresses and of a tile
const PAGE: usize = 0x1_0000;
/// The pool heap sizes `XCL_VRAM_POOL_MB` takes, in MiB (the first is the default: a retail
/// title's 47 sampled-class heaps of 64 MiB held 720 MB free that no texture could give back).
const POOL_MBS: [u32; 5] = [16, 64, 32, 8, 4];

/// The pool heap size `XCL_VRAM_POOL_MB` asks for, in MiB: one of `POOL_MBS`, anything else the
/// default.
fn pool_mb_of(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).filter(|mb| POOL_MBS.contains(mb)).unwrap_or(POOL_MBS[0])
}

/// Pages of a new video-memory pool heap: 16 MiB, or 64, 32, 8 or 4 with `XCL_VRAM_POOL_MB`.
/// Smaller heaps empty sooner, and only an empty heap gives its video memory back
/// (`reclaim_empty_heaps`), at the cost of more `CreateHeap`s and `UpdateTileMappings` calls.
/// Each heap keeps its own page count (`TilePool::heap_pages`), so heaps of other sizes can live
/// side by side.
fn pool_pages() -> u32 {
    static PAGES_OF_POOL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *PAGES_OF_POOL.get_or_init(|| {
        let value = std::env::var("XCL_VRAM_POOL_MB").ok();
        let mb = pool_mb_of(value.as_deref());
        crate::xlog_info!("D3D12.X: XCL_VRAM_POOL_MB={mb} - target-page pool heaps of {mb} MiB (64: as before)");
        (mb << 20) / PAGE as u32
    })
}

/// `XCL_VRAM_POOL_MB_SHORT` (4; `=0` off): while memory is short (`vram_budget::under_pressure`)
/// new target-page pool heaps are of this many MiB (one of `POOL_MBS`, anything else 4), when that
/// is smaller than `XCL_VRAM_POOL_MB`. A heap gives its video memory back only once every page of
/// it is free (`reclaim_empty_heaps`), and in a9734e4e's world 96-296 MB sat free in the 16 MiB
/// heaps while local video memory was 0.6-1.4 GB over the governor's line: a small heap empties
/// sooner. Heaps of other sizes live side by side (`TilePool::heap_pages`). The cost: more
/// `CreateHeap`s (`page_split` times them) and a mapping call per heap a texture spans. None: off.
fn pool_pages_short() -> Option<u32> {
    static PAGES_SHORT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *PAGES_SHORT.get_or_init(|| {
        let mb = pool_mb_short_of(std::env::var("XCL_VRAM_POOL_MB_SHORT").ok().as_deref());
        let pages = mb.map(|mb| (mb << 20) / PAGE as u32).filter(|&p| p < pool_pages());
        match (mb, pages) {
            (Some(mb), Some(_)) => crate::xlog_info!("D3D12.X: XCL_VRAM_POOL_MB_SHORT={mb} - target-page pool heaps made while memory is short are of {mb} MiB (they empty and go back sooner; =0: of XCL_VRAM_POOL_MB)"),
            (mb, _) => crate::xlog_info!("D3D12.X: XCL_VRAM_POOL_MB_SHORT={} - target-page pool heaps made while memory is short are of XCL_VRAM_POOL_MB, as before", mb.unwrap_or(0)),
        }
        pages
    })
}

/// The heap size `XCL_VRAM_POOL_MB_SHORT` asks for, in MiB (None: `0`, off): one of `POOL_MBS`,
/// anything else (or nothing) 4.
fn pool_mb_short_of(value: Option<&str>) -> Option<u32> {
    match value.and_then(|v| v.trim().parse::<u32>().ok()) {
        Some(0) => None,
        Some(mb) if POOL_MBS.contains(&mb) => Some(mb),
        _ => Some(4),
    }
}

/// Pool heaps made (`alloc_pool_heap`) and the nanoseconds their `CreateHeap`s took, since the
/// last `page_split` (which takes them), and the submits counted then.
static HEAPS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HEAPS_MADE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HEAPS_MADE_SUBMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `XCL_VRAM_POOL_PACK` (on; `=0` off): target-page pool heaps are filled fullest first and thin
/// ones left to empty and go back, and while memory is short a class takes the other's free
/// tiles before a new heap is made (`TilePool::pick_heap_packed`). Off: the emptiest heap takes
/// what fits no heap whole, and each class makes its own heaps, as before.
fn pool_pack() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("XCL_VRAM_POOL_PACK").is_ok_and(|v| v.trim() == "0");
        if !on {
            crate::xlog_info!("D3D12.X: XCL_VRAM_POOL_PACK=0 - target-page pools fill their emptiest heap first and each class makes its own heaps, as before");
        }
        on
    })
}

/// Since the last `page_split`: [tiles a class took from the other's heaps (`TilePool::borrow`),
/// pool heaps reclaimed (`Pages::sweep_and_reclaim`), their tiles].
static POOL_PACK_STATS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `XCL_LEVEL_GIVEBACK_IDLE=1`: the pages a lazy level group gives back (`unmap_levels`) wait
/// `IDLE` for the next texture at their address, as before, instead of cooling at once.
fn level_giveback_idle() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LEVEL_GIVEBACK_IDLE").is_ok_and(|v| v.trim() == "1"))
}
/// a page no target uses any more is kept this long for the next target at its address (with
/// what it holds – a title may make a target again over memory it rendered to)
const IDLE: std::time::Duration = std::time::Duration::from_secs(2);
/// a pool tile given back is not reused before this (the GPU may still be at work on what the
/// title released)
const COOL: std::time::Duration = std::time::Duration::from_secs(2);

/// `XCL_VRAM_COOL_FENCE` (on; `=0` off): a pool tile given back is reused only once the page
/// fence is past the value it had when the tile was given back (`TilePool::stamp_cooling`), as
/// well as after `COOL`. A tile's unmapping, or the compaction's copy out of it, runs on the
/// tile-mapping queue; with wall-clock time alone a queue that stalled for more than `COOL` would
/// see its tile handed to another texture before it got there. Off: `COOL` alone, as before.
/// Read once.
fn cool_fence() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_COOL_FENCE").map_or(true, |v| v.trim() != "0"))
}
/// `IDLE` for the pages of a target withdrawn because the title unmapped its memory
/// (`unmap_withdrawn_target`): a title that maps the same physical pages back under it finds
/// what they held for this long – several frames even at under 1 fps
const IDLE_WITHDRAWN: std::time::Duration = std::time::Duration::from_secs(10);
/// `IDLE_WITHDRAWN` while local video memory is over the governor's line (`vram_budget::over_budget`)
const IDLE_WITHDRAWN_PRESSED: std::time::Duration = std::time::Duration::from_secs(2);

/// Whether a page bound only to sampled textures since it left the pool (`Page::kinds`, bits of
/// `page_kind`): what it holds is uploaded again from the title's memory for the next texture at
/// its address, so it need not wait idle for one while video memory is over budget.
fn sampled_only(kinds: u8) -> bool {
    kinds != 0 && kinds & !0b11 == 0
}

/// How pages no texture uses any more go back (`Pages::release_tiles`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum GiveBack {
    /// to cooling at once
    Cool,
    /// after `IDLE`, kept with what they hold for the next texture at their address
    Idle,
    /// after `IDLE_WITHDRAWN` (`unmap_withdrawn_target`)
    IdleWithdrawn,
}

impl From<bool> for GiveBack {
    /// `immediate_cool`
    fn from(immediate_cool: bool) -> Self {
        if immediate_cool { GiveBack::Cool } else { GiveBack::Idle }
    }
}

/// A pool tile: (pool heap, tile in it).
type Tile = (u32, u32);

struct Page {
    tile: Tile,
    /// targets using the page
    users: u32,
    /// when the last of them went
    idle_since: Option<std::time::Instant>,
    /// the `page_kind`s of the textures bound to it since it was taken from a pool, one bit each
    /// (`page_split`)
    kinds: u8,
}

/// A page of `Pages::pages` (its title address) or of `Pages::extra_pages` (its key there).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum PageKey {
    Own(usize),
    Extra(usize, usize),
}

/// The pages of `idle` – those whose last user went, oldest first, each with when – that no
/// resource has used for `IDLE` go back to the pools: out of their map, their tile to `cooling`.
/// An entry whose page was used again since (in use now, or idle again from a later moment, with
/// a later entry) is dropped. Only the queue is looked at: every page of both maps, looked at at
/// every placement, grew with the square of what a title streams.
fn sweep_idle(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<(Tile, std::time::Instant)>,
    now: std::time::Instant,
) {
    sweep_idle_after(idle, pages, extra_pages, cooling, now, IDLE);
}

/// `sweep_idle_after` while local video memory is over the governor's line (`sweep_pressed`): the
/// pages only sampled textures were bound to (`sampled_only`) go at once, the others after `hold`.
/// The whole queue is looked at (once a second at most, on the governor's thread). Returns the
/// pages that went to `cooling`.
fn sweep_idle_pressed(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<(Tile, std::time::Instant)>,
    now: std::time::Instant,
    hold: std::time::Duration,
) -> usize {
    let mut gone = 0;
    idle.retain(|&(key, since)| {
        let page = match key {
            PageKey::Own(a) => pages.get(&a),
            PageKey::Extra(va, i) => extra_pages.get(&(va, i)),
        };
        // (used again since, or idle again from a later moment with a later entry: dropped)
        let Some(p) = page.filter(|p| p.idle_since == Some(since)) else { return false };
        if !sampled_only(p.kinds) && now.saturating_duration_since(since) < hold {
            return true;
        }
        let p = match key {
            PageKey::Own(a) => pages.remove(&a),
            PageKey::Extra(va, i) => extra_pages.remove(&(va, i)),
        };
        if let Some(p) = p {
            cooling.push_back((p.tile, now));
            gone += 1;
        }
        false
    });
    gone
}

/// `sweep_idle` for a queue whose pages wait `hold` (`IDLE`, or `IDLE_WITHDRAWN`).
fn sweep_idle_after(
    idle: &mut std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &mut std::collections::HashMap<usize, Page>,
    extra_pages: &mut std::collections::HashMap<(usize, usize), Page>,
    cooling: &mut std::collections::VecDeque<(Tile, std::time::Instant)>,
    now: std::time::Instant,
    hold: std::time::Duration,
) {
    while idle.front().is_some_and(|&(_, since)| now.duration_since(since) >= hold) {
        let Some((key, since)) = idle.pop_front() else { break };
        let still_idle = |p: &Page| p.idle_since == Some(since);
        let page = match key {
            PageKey::Own(a) if pages.get(&a).is_some_and(still_idle) => pages.remove(&a),
            PageKey::Extra(va, i) if extra_pages.get(&(va, i)).is_some_and(still_idle) => extra_pages.remove(&(va, i)),
            _ => None,
        };
        if let Some(p) = page {
            cooling.push_back((p.tile, now));
        }
    }
}

struct Target {
    va: usize,
    console_bytes: Option<u64>,
    total: u32,
    mapped: bool,
    /// The page fence value covering this texture's most recent mapping change.
    mapping_mark: u64,
    used: Vec<usize>,
    used_extra: Vec<(usize, usize)>,
    /// its levels get their pages one by one (`map_levels`); None: all of it has pages
    levels: Option<Levels>,
    /// virtual, resident, and SRV-sampled texel accounting for sampled placed textures (`None` for GPU-owned targets)
    texels: Option<TexelMeta>,
    recycle: Option<ReservedKey>,
    /// its PC description, for the activity log (`page_split`)
    desc: super::placements::Desc,
    /// with all its pages and sampled: why its levels do not get their pages one by one
    /// (`all_pages_why`, for `page_split`)
    why_all: u8,
    /// placed as GPU-owned: its pages are keyed by the physical page under them (`page_key`)
    gpu_owned: bool,
}

/// The tiles of a texture whose levels get video memory when an upload first has texels for
/// them (`level_pages`): a group for each level with tiles of its own, in order, then one for
/// the packed levels.
#[derive(Clone, Debug, PartialEq)]
struct Levels {
    /// (the group's first subresource, its first tile in the resource, its tiles, mapped)
    groups: Vec<(u32, u32, u32, bool)>,
    /// Physical-page keys owned by each mapped group.
    group_tiles: Vec<(Vec<usize>, Vec<(usize, usize)>)>,
    /// the texture's levels (the last group's go up to here)
    mips: u32,
    /// (bit k: group k, the first 64) groups a GPU write left without pages that the write
    /// before `map_levels_for_write` would have mapped; cleared when the group gets pages
    write_skipped: u64,
}

impl Levels {
    /// From the resource's tiling: `standard` (first tile, tiles) of each level with tiles of
    /// its own, `packed` the same of the packed levels, `total` tiles in all. None: they do not
    /// add up to the resource (it then gets all its pages at once).
    fn new(standard: &[(u32, u32)], packed: Option<(u32, u32)>, total: u32, mips: u32) -> Option<Levels> {
        let mut groups: Vec<(u32, u32, u32, bool)> = standard.iter().enumerate().map(|(i, &(first, n))| (i as u32, first, n, false)).collect();
        if let Some((first, n)) = packed {
            groups.push((standard.len() as u32, first, n, false));
        }
        let mut next = 0u32;
        let mut by_tile = groups.clone();
        by_tile.sort_by_key(|g| g.1);
        for g in &by_tile {
            if g.2 == 0 || g.1 != next {
                return None;
            }
            next = g.1.checked_add(g.2)?;
        }
        let group_tiles = vec![(Vec::new(), Vec::new()); groups.len()];
        (next == total && !groups.is_empty()).then_some(Levels { groups, group_tiles, mips, write_skipped: 0 })
    }

    /// The levels of group `k`.
    fn levels_of(&self, k: usize) -> std::ops::Range<u32> {
        self.groups[k].0..self.groups.get(k + 1).map_or(self.mips, |g| g.0)
    }

    /// The group level `level` is in (the packed levels share the last one).
    fn group_of(&self, level: u32) -> usize {
        self.groups.partition_point(|g| g.0 <= level).saturating_sub(1)
    }

    /// Group `k`'s bit in `write_skipped` (none past the first 64).
    fn skip_bit(k: usize) -> u64 {
        1u64.checked_shl(k as u32).unwrap_or(0)
    }

    /// The tiles of the groups a GPU write left without pages that still have none.
    fn write_skipped_tiles(&self) -> u64 {
        self.groups.iter().enumerate().filter(|&(k, g)| !g.3 && self.write_skipped & Levels::skip_bit(k) != 0).map(|(_, g)| g.2 as u64).sum()
    }
}

fn take_level_tiles(levels: Option<&mut Levels>) -> Vec<(Vec<usize>, Vec<(usize, usize)>)> {
    levels
        .map(|levels| levels.group_tiles.iter_mut().map(std::mem::take).collect())
        .unwrap_or_default()
}

/// `XCL_TEXTURE_LEVEL_PAGES` (on; `=0` off): a sampled 2D texture of one slice on the shared
/// pages gets the pages of a level when an upload first has texels for it. A retail game places
/// its streamed textures at full size and maps memory under their levels as it loads them, the
/// small ones first; with a page for every 64 KiB a texture covers most of the pages are for
/// levels that are not loaded (a retail title: 2,656 MB of pages by level in 100,386 textures).
pub(super) fn level_pages() -> bool {
    #[cfg(test)]
    if LEVEL_PAGES_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // (tests keep it off unless they ask for it: `LEVEL_PAGES_FOR_TEST`, or `=1`)
        let on = std::env::var("XCL_TEXTURE_LEVEL_PAGES").map_or(!cfg!(test), |v| if cfg!(test) { v.trim() == "1" } else { v.trim() != "0" });
        crate::xlog_info!(
            "D3D12.X: XCL_TEXTURE_LEVEL_PAGES={} - {}",
            on as u8,
            if on { "a sampled texture's levels get their video memory pages when an upload first has texels for them" } else { "a sampled texture gets all its video memory pages when placed, as before" }
        );
        on
    })
}

/// `level_pages` for a test (under `VRAM_TEST_LOCK`)
#[cfg(test)]
pub(super) static LEVEL_PAGES_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Of the textures with lazy levels there are now: how many, the tiles they stand for, and the
/// tiles of them that have pages; and the level groups given pages so far.
static LEVEL_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// (textures with lazy levels, the tiles they stand for, the tiles of them with pages, level
/// groups given pages so far)
fn level_stats() -> (u64, u64, u64, u64) {
    let l = |k: usize| LEVEL_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1), l(2), l(3))
}

/// Snapshot of placed sampled-texture residency and SRV mip coverage (`XCL_ACTIVITY`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TexelStats {
    pub sampled_textures: u64,
    pub srv_textures: u64,
    pub total_texels: u64,
    pub resident_texels: u64,
    pub srv_sampled_texels: u64,
}

static TEXEL_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

pub fn texel_stats() -> TexelStats {
    let l = |k: usize| TEXEL_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    TexelStats {
        sampled_textures: l(0),
        srv_textures: l(1),
        total_texels: l(2),
        resident_texels: l(3),
        srv_sampled_texels: l(4),
    }
}

fn mip_texels(width: u64, height: u32, depth: u16, dim: i32, mip: u32) -> u64 {
    let shift = mip.min(63);
    let w = (width >> shift).max(1);
    let slices = (depth as u64).max(1);
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        let h = ((height as u64) >> shift).max(1);
        let d = ((depth as u64) >> shift).max(1);
        w.saturating_mul(h).saturating_mul(d)
    } else if dim == D3D12_RESOURCE_DIMENSION_TEXTURE1D.0 {
        w.saturating_mul(slices)
    } else {
        let h = ((height as u64) >> shift).max(1);
        w.saturating_mul(h).saturating_mul(slices)
    }
}

fn range_texels(width: u64, height: u32, depth: u16, dim: i32, mips: std::ops::Range<u32>) -> u64 {
    mips.fold(0u64, |acc, m| acc.saturating_add(mip_texels(width, height, depth, dim, m)))
}

fn srv_mip_range(res_mips: u32, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> std::ops::Range<u32> {
    let Some(v) = desc else { return 0..res_mips };
    // SAFETY: each branch reads only the union field named by `v.ViewDimension`.
    let (most_detailed, mip_levels, min_lod_clamp) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let s = &v.Anonymous.Texture1D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let s = &v.Anonymous.Texture1DArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let s = &v.Anonymous.Texture2D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS | D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => (0, 1, 0.0),
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let s = &v.Anonymous.Texture2DArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let s = &v.Anonymous.Texture3D;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let s = &v.Anonymous.TextureCube;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let s = &v.Anonymous.TextureCubeArray;
                (s.MostDetailedMip, s.MipLevels, s.ResourceMinLODClamp)
            }
            _ => return 0..0,
        }
    };
    let end = if mip_levels == 0 || mip_levels == u32::MAX {
        res_mips
    } else {
        most_detailed.saturating_add(mip_levels).min(res_mips)
    };
    let clamp_mip = if min_lod_clamp.is_finite() && min_lod_clamp > 0.0 {
        min_lod_clamp.floor() as u32
    } else {
        0
    };
    let start = most_detailed.max(clamp_mip).min(end);
    start..end
}

fn srv_slice_range(res_slices: u32, dim: i32, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> std::ops::Range<u32> {
    if dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
        return 0..1;
    }
    let limit = res_slices.max(1);
    let Some(v) = desc else { return 0..limit };
    // SAFETY: each branch reads only the union field named by `v.ViewDimension`.
    let (first, count) = unsafe {
        match v.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D | D3D12_SRV_DIMENSION_TEXTURE2D | D3D12_SRV_DIMENSION_TEXTURE2DMS => (0, 1),
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let s = &v.Anonymous.Texture1DArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let s = &v.Anonymous.Texture2DArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let s = &v.Anonymous.Texture2DMSArray;
                (s.FirstArraySlice, s.ArraySize)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => (0, 6),
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let s = &v.Anonymous.TextureCubeArray;
                (s.First2DArrayFace, s.NumCubes.saturating_mul(6))
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => (0, 1),
            _ => return 0..0,
        }
    };
    let start = first.min(limit);
    start..first.saturating_add(count).min(limit)
}

/// Add `new` to sorted, disjoint half-open ranges and return how many indices were new.
fn union_range(ranges: &mut Vec<std::ops::Range<u32>>, new: std::ops::Range<u32>) -> u32 {
    if new.is_empty() {
        return 0;
    }
    let before = ranges.iter().map(|r| r.end - r.start).sum::<u32>();
    let first = ranges.partition_point(|range| range.end < new.start);
    let mut end = first;
    let mut merged = new;
    while end < ranges.len() && ranges[end].start <= merged.end {
        merged.start = merged.start.min(ranges[end].start);
        merged.end = merged.end.max(ranges[end].end);
        end += 1;
    }
    if first == end {
        ranges.insert(first, merged);
    } else {
        ranges[first] = merged;
        ranges.drain(first + 1..end);
    }
    let after = ranges.iter().map(|r| r.end - r.start).sum::<u32>();
    after - before
}

struct TexelMeta {
    width: u64,
    height: u32,
    depth: u16,
    mips: u16,
    dim: i32,
    total_texels: u64,
    resident_texels: u64,
    srv_slices: Vec<Vec<std::ops::Range<u32>>>,
    srv_sampled_texels: u64,
}

impl TexelMeta {
    fn from_desc(desc: &D3D12_RESOURCE_DESC, resident: bool) -> Self {
        let mips = desc.MipLevels.max(1);
        let total_texels = range_texels(desc.Width, desc.Height, desc.DepthOrArraySize, desc.Dimension.0, 0..mips as u32);
        TexelMeta {
            width: desc.Width,
            height: desc.Height,
            depth: desc.DepthOrArraySize,
            mips,
            dim: desc.Dimension.0,
            total_texels,
            resident_texels: if resident { total_texels } else { 0 },
            srv_slices: vec![Vec::new(); mips as usize],
            srv_sampled_texels: 0,
        }
    }

    fn record_srv(&mut self, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> (bool, u64) {
        let first_srv = self.srv_sampled_texels == 0;
        let mips = srv_mip_range(self.mips as u32, desc);
        let slices = srv_slice_range(self.depth as u32, self.dim, desc);
        let mut added = 0u64;
        for mip in mips {
            let new_slices = union_range(&mut self.srv_slices[mip as usize], slices.clone()) as u64;
            if new_slices == 0 {
                continue;
            }
            let per_slice = if self.dim == D3D12_RESOURCE_DIMENSION_TEXTURE3D.0 {
                mip_texels(self.width, self.height, self.depth, self.dim, mip)
            } else {
                mip_texels(self.width, self.height, 1, self.dim, mip)
            };
            added = added.saturating_add(per_slice.saturating_mul(new_slices));
        }
        self.srv_sampled_texels = self.srv_sampled_texels.saturating_add(added);
        (first_srv && added != 0, added)
    }
}

fn record_texel_insert(texels: &Option<TexelMeta>) {
    let Some(tm) = texels.as_ref() else { return };
    TEXEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if tm.total_texels > 0 {
        TEXEL_STATS[2].fetch_add(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
    }
    if tm.resident_texels > 0 {
        TEXEL_STATS[3].fetch_add(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Levels {
    /// Its tiles that have pages.
    fn mapped_tiles(&self) -> u64 {
        self.groups.iter().filter(|g| g.3).map(|g| g.2 as u64).sum()
    }
}

/// The tiling of reserved texture `res` of `mips` levels as `Levels`, and its tiles in all.
unsafe fn level_tiling(dev: &ID3D12Device, res: &ID3D12Resource, mips: u32) -> (Option<Levels>, u32) {
    let mut total = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut n = mips;
    let mut tilings = vec![D3D12_SUBRESOURCE_TILING::default(); mips as usize];
    dev.GetResourceTiling(res, Some(&mut total), Some(&mut packed), None, Some(&mut n), 0, tilings.as_mut_ptr());
    let standard: Vec<(u32, u32)> = tilings
        .iter()
        .take((packed.NumStandardMips as usize).min(n as usize))
        .map(|t| (t.StartTileIndexInOverallResource, t.WidthInTiles * t.HeightInTiles as u32 * t.DepthInTiles as u32))
        .collect();
    let tail = (packed.NumPackedMips > 0).then_some((packed.StartTileIndexInOverallResource, packed.NumTilesForPackedMips));
    let whole = standard.len() == packed.NumStandardMips as usize && packed.NumStandardMips as u32 + packed.NumPackedMips as u32 == mips;
    (if whole { Levels::new(&standard, tail, total, mips) } else { None }, total)
}

/// Per-heap free-tile allocator for `Pages`.
///
/// Keeping free tiles partitioned by pool heap (sorted descending so `.pop()` yields ascending
/// contiguous tile indices) prevents streaming churn across 100+ 64 MiB pools from scattering a
/// single texture across dozens of heaps — which otherwise explodes `Pages::map` into dozens of
/// `UpdateTileMappings` calls per texture.
struct TilePool {
    /// Free tile indices for each pool heap (descending when `!dirty_sort[h]`).
    free_by_heap: Vec<Vec<u32>>,
    /// Whether `free_by_heap[h]` must be sorted descending before popping.
    dirty_sort: Vec<bool>,
    /// Fresh-allocation packing class for heap `h`. Shared address pages may give either class
    /// live owners here, so this is never proof that a heap is safe to evict.
    heap_evictable: Vec<bool>,
    /// Total free tiles currently available across all heaps.
    free_total: usize,
    /// Tiles given back, reusable after `COOL`.
    cooling: std::collections::VecDeque<(Tile, std::time::Instant)>,
    /// `XCL_VRAM_COOL_FENCE`: the page fence value runs of `cooling` need completed before their
    /// tiles are free again, oldest first, as (tiles pushed so far when stamped, value): a tile
    /// pushed as the n-th needs the value of the first stamp past n (`stamp_cooling`)
    cool_stamps: std::collections::VecDeque<(u64, u64)>,
    /// tiles taken off the front of `cooling` so far (with its length: every tile pushed so far)
    cool_popped: u64,
    /// (the page fence value now, the value the GPU completed) as `Pages` last told
    /// (`Pages::note_cool_fence`); (0, 0) for a pool no `Pages` owns
    cool_fence: (u64, u64),
    /// Whether heap index h has a heap (false: reclaimed by `reclaim_empty_heaps`, its slot free
    /// for the next `add_heap_at`).
    live: Vec<bool>,
    /// The tiles of heap h (`add_heap_at`): heaps of different sizes can live side by side.
    heap_pages: Vec<u32>,
    /// `XCL_VRAM_POOL_PACK` (`pool_pack`): fresh tiles come from the fullest heaps first and thin
    /// ones are left to empty (`pick_heap_packed`); false: `pick_heap`, as before.
    packed: bool,
    /// with `packed`, while memory is short: a class with no free tile takes the other class's
    /// free tiles before a new heap is made (set by the caller before each `take_batch`)
    borrow: bool,
    /// heap h is being emptied (`XCL_VRAM_POOL_COMPACT`: its pages moved to other heaps): no tile
    /// of it is handed out, and it goes back once empty, spare or not (`reclaim_empty_heaps`)
    draining: Vec<bool>,
    /// heap h has the `Residency::Cold` priority now (`set_heap_levels`); a new heap has its
    /// class's
    low: Vec<bool>,
}

impl TilePool {
    fn new() -> Self {
        TilePool {
            free_by_heap: Vec::new(),
            dirty_sort: Vec::new(),
            heap_evictable: Vec::new(),
            free_total: 0,
            cooling: std::collections::VecDeque::new(),
            cool_stamps: std::collections::VecDeque::new(),
            cool_popped: 0,
            cool_fence: (0, 0),
            live: Vec::new(),
            heap_pages: Vec::new(),
            packed: false,
            borrow: false,
            draining: Vec::new(),
            low: Vec::new(),
        }
    }

    fn add_heap_at(&mut self, slot: u32, pool_pages: u32, evictable: bool) {
        let idx = slot as usize;
        if idx >= self.free_by_heap.len() {
            self.free_by_heap.resize_with(idx + 1, Vec::new);
            self.dirty_sort.resize(idx + 1, false);
            self.live.resize(idx + 1, false);
            self.heap_evictable.resize(idx + 1, false);
            self.heap_pages.resize(idx + 1, 0);
        }
        if idx >= self.draining.len() {
            self.draining.resize(idx + 1, false);
            self.low.resize(idx + 1, false);
        }
        self.draining[idx] = false;
        self.low[idx] = false;
        debug_assert!(self.free_by_heap[idx].is_empty());
        self.free_by_heap[idx] = (0..pool_pages).rev().collect();
        self.dirty_sort[idx] = false;
        self.live[idx] = true;
        self.heap_pages[idx] = pool_pages;
        self.heap_evictable[idx] = evictable;
        self.free_total += pool_pages as usize;
    }

    /// Whether heap `h` is being emptied (`draining`).
    fn is_draining(&self, h: usize) -> bool {
        self.draining.get(h).copied().unwrap_or(false)
    }

    /// The tiles of heap `h` (of the heap last made at that slot, when it was reclaimed).
    fn tiles_of(&self, h: usize) -> usize {
        self.heap_pages.get(h).copied().unwrap_or(0) as usize
    }

    /// The tiles of all live heaps.
    fn live_tiles(&self) -> usize {
        (0..self.free_by_heap.len()).filter(|&h| self.live[h]).map(|h| self.tiles_of(h)).sum()
    }

    /// Reclaim completely empty cooled heaps (`free_by_heap[h].len() == heap_pages[h]`), keeping up
    /// to `keep_spare` empty heaps of each class warm so steady-state streaming never thrashes `CreateHeap`.
    /// Returns the reclaimed heap indices so the caller can drop their `ID3D12Heap`s (their tiles:
    /// `tiles_of`).
    /// No tile of a reclaimed heap is handed out after this (`live`): a page still mapped onto
    /// one would be a page of whatever heap takes its slot next.
    fn reclaim_empty_heaps(&mut self, keep_spare: usize) -> Vec<u32> {
        self.reclaim_empty_heaps_unless(keep_spare, |_| false).0
    }

    /// `reclaim_empty_heaps` less the empty heaps `held` keeps (`XCL_HEAP_RELEASE_GATE`): those
    /// stay as they are (a draining one drains on) and are returned second.
    fn reclaim_empty_heaps_unless(&mut self, keep_spare: usize, held: impl Fn(usize) -> bool) -> (Vec<u32>, Vec<usize>) {
        let mut kept = [0usize; 2];
        let mut reclaimed = Vec::new();
        let mut deferred = Vec::new();
        for h in 0..self.free_by_heap.len() {
            let full = self.tiles_of(h);
            if !self.live[h] || self.free_by_heap[h].len() != full {
                continue;
            }
            let class = self.heap_evictable[h] as usize;
            // (a heap the compaction emptied goes back, spare or not)
            if !self.is_draining(h) && kept[class] < keep_spare {
                kept[class] += 1;
                continue;
            }
            if held(h) {
                deferred.push(h);
                continue;
            }
            if let Some(d) = self.draining.get_mut(h) {
                *d = false;
            }
            self.free_by_heap[h].clear();
            self.free_by_heap[h].shrink_to_fit();
            self.dirty_sort[h] = false;
            self.live[h] = false;
            self.heap_evictable[h] = false;
            self.free_total -= full;
            reclaimed.push(h as u32);
        }
        (reclaimed, deferred)
    }

    /// The tiles of each heap in use: neither free nor cooling (0 for a heap that is not live).
    fn used_by_heap(&self) -> Vec<usize> {
        let mut cooling_in = vec![0usize; self.free_by_heap.len()];
        for &((h, _), _) in &self.cooling {
            if let Some(c) = cooling_in.get_mut(h as usize) {
                *c += 1;
            }
        }
        (0..self.free_by_heap.len())
            .map(|h| if self.live[h] { self.tiles_of(h).saturating_sub(self.free_by_heap[h].len() + cooling_in[h]) } else { 0 })
            .collect()
    }

    /// The heaps `XCL_VRAM_POOL_COMPACT` empties (`compact_pressed`): of the live heaps not being
    /// emptied, those at most half used (`used`: `used_by_heap`) whose pages may all move
    /// (`movable`), fewest used tiles first, while the tiles moved stay within `budget` and the
    /// free tiles of the heaps that stay (both classes, as `borrow` takes them) hold them all: it
    /// never makes a heap.
    fn compaction_victims(&self, used: &[usize], movable: &[bool], budget: usize) -> Vec<u32> {
        let n = self.free_by_heap.len();
        let open = |h: usize| self.live[h] && !self.is_draining(h);
        let mut cands: Vec<(usize, usize)> = (0..n)
            .filter(|&h| open(h) && movable.get(h).copied().unwrap_or(false))
            .filter_map(|h| used.get(h).map(|&u| (u, h)))
            .filter(|&(u, h)| u > 0 && u * 2 <= self.tiles_of(h))
            .collect();
        cands.sort_unstable();
        let mut room: usize = (0..n).filter(|&h| open(h)).map(|h| self.free_by_heap[h].len()).sum();
        let (mut moved, mut out) = (0usize, Vec::new());
        for (u, h) in cands {
            if moved + u > budget {
                continue;
            }
            let left = room.saturating_sub(self.free_by_heap[h].len());
            if left < moved + u {
                continue;
            }
            room = left;
            moved += u;
            out.push(h as u32);
        }
        out
    }

    /// The live heaps by how much of them is used (`occupancy_bucket`).
    fn histogram(&self) -> [usize; 5] {
        let mut out = [0usize; 5];
        for (h, used) in self.used_by_heap().into_iter().enumerate() {
            if self.live[h] {
                out[occupancy_bucket(used, self.tiles_of(h))] += 1;
            }
        }
        out
    }

    /// The live heaps of each allocation class (`[hot, sampled]`), for `page_split`.
    fn class_split(&self) -> [PoolClass; 2] {
        let mut cooling_in = vec![0usize; self.free_by_heap.len()];
        for &((h, _), _) in &self.cooling {
            if let Some(c) = cooling_in.get_mut(h as usize) {
                *c += 1;
            }
        }
        let mut out = [PoolClass::default(); 2];
        for h in 0..self.free_by_heap.len() {
            if !self.live[h] {
                continue;
            }
            let full = self.tiles_of(h);
            let c = &mut out[self.heap_evictable[h] as usize];
            let (free, cooling) = (self.free_by_heap[h].len(), cooling_in[h]);
            let unused = free + cooling;
            c.heaps += 1;
            c.free += free;
            c.cooling += cooling;
            if unused >= full {
                c.empty += 1;
            } else if (full - unused) * 4 < full {
                c.thin += 1;
                c.stranded += unused;
            }
        }
        out
    }

    fn push_cooling(&mut self, tile: Tile, now: std::time::Instant) {
        self.cooling.push_back((tile, now));
    }

    /// `XCL_VRAM_COOL_FENCE`: the tiles pushed to `cooling` since the last stamp need the page
    /// fence value `Pages` told last (`cool_fence`). Stamped when the pool next drains rather than
    /// at each push (the idle sweeps push to the queue directly): the value then is at least the
    /// one at the push, and already signalled.
    fn stamp_cooling(&mut self) {
        let pushed = self.cool_popped + self.cooling.len() as u64;
        let last = self.cool_stamps.back().map_or(self.cool_popped, |s| s.0);
        if pushed > last {
            self.cool_stamps.push_back((pushed, self.cool_fence.0));
        }
    }

    /// Move every cooled tile (`>= COOL`, and with `XCL_VRAM_COOL_FENCE` its stamp's page fence
    /// value completed) into its pool heap's free list so best-fit allocation sees all ready
    /// tiles at once.
    fn drain_cooling(&mut self, now: std::time::Instant) {
        let fenced = cool_fence();
        if fenced {
            self.stamp_cooling();
        }
        while self.cooling.front().is_some_and(|&(_, at)| now.duration_since(at) >= COOL) {
            if fenced {
                // (the first stamp past the front tile is the one it was pushed under)
                while self.cool_stamps.front().is_some_and(|s| s.0 <= self.cool_popped) {
                    self.cool_stamps.pop_front();
                }
                if self.cool_stamps.front().is_some_and(|s| s.1 > self.cool_fence.1) {
                    break;
                }
            }
            let Some(((h, t), _)) = self.cooling.pop_front() else { break };
            self.cool_popped += 1;
            let idx = h as usize;
            if idx < self.free_by_heap.len() && self.live[idx] {
                self.free_by_heap[idx].push(t);
                self.dirty_sort[idx] = true;
                self.free_total += 1;
            }
        }
    }

    fn return_tiles(&mut self, tiles: &[Tile]) {
        for &(h, t) in tiles {
            let idx = h as usize;
            if idx < self.free_by_heap.len() && self.live[idx] {
                self.free_by_heap[idx].push(t);
                self.dirty_sort[idx] = true;
                self.free_total += 1;
            }
        }
    }

    /// Pick a pool heap in the requested allocation class to take up to `rem` tiles from:
    /// 1. `preferred` if it fits all `rem` tiles (keeps partial-overlap placements on 1 heap),
    /// 2. otherwise best-fit heap with `len >= rem` (fits the whole texture in 1 heap without
    ///    splitting fuller pools),
    /// 3. otherwise the heap with the most free tiles (minimizing distinct heaps touched).
    fn pick_heap(&self, rem: usize, preferred: Option<u32>, evictable: bool) -> Option<usize> {
        if self.free_total == 0 {
            return None;
        }
        if let Some(p) = preferred
            .map(|h| h as usize)
            .filter(|&h| h < self.free_by_heap.len() && self.heap_evictable.get(h).copied() == Some(evictable) && !self.is_draining(h))
        {
            if self.free_by_heap[p].len() >= rem {
                return Some(p);
            }
        }
        let mut best_fit: Option<(usize, usize)> = None;
        let mut largest: Option<(usize, usize)> = None;
        for (h, tiles) in self.free_by_heap.iter().enumerate() {
            if self.heap_evictable.get(h).copied() != Some(evictable) || self.is_draining(h) {
                continue;
            }
            let len = tiles.len();
            if len == 0 {
                continue;
            }
            if len >= rem {
                if best_fit.is_none_or(|(_, blen)| len < blen) {
                    best_fit = Some((h, len));
                }
            } else if largest.is_none_or(|(lh, llen)| len > llen || (len == llen && preferred == Some(h as u32) && preferred != Some(lh as u32))) {
                largest = Some((h, len));
            }
        }
        best_fit.or(largest).map(|(h, _)| h)
    }

    /// `pick_heap` that lets thin heaps empty (`XCL_VRAM_POOL_PACK`). A heap's video memory goes
    /// back only when every tile of it is free (`reclaim_empty_heaps`), and `pick_heap` takes a
    /// texture that fits no heap whole from the heap with the most free tiles – the emptiest,
    /// often the spare one – so long-lived pages stayed spread over many half-empty heaps and the
    /// pools only grew with what the title streamed. Here, in order:
    /// 1. `preferred` (the heap of the texture's shared pages) if it fits all `rem`;
    /// 2. of the heaps over a quarter used: the fullest that fits `rem` whole (best fit), else the
    ///    one with the most free tiles if that is at least `min(rem, its tiles / 16)` (a texture is
    ///    spread over few heaps: one `UpdateTileMappings` call each);
    /// 3. the thin heaps (used, under a quarter), fullest first: they get pages only when the
    ///    fuller ones have no room, so they empty and go back;
    /// 4. an empty heap (it stays empty while the others have room: the spare, or one to reclaim);
    /// 5. with `borrow` (memory short), steps 2-4 in the other class: free tiles of a heap of the
    ///    other residency class rather than a new heap (the class is a residency hint only: shared
    ///    pages already give heaps owners of both).
    ///
    /// Returns the heap and whether it is of the other class. Cooling tiles count as used.
    fn pick_heap_packed(&self, rem: usize, preferred: Option<u32>, evictable: bool) -> Option<(usize, bool)> {
        if self.free_total == 0 {
            return None;
        }
        // (not one being emptied, nor – memory short – a thin one: it is to empty and go back)
        let thin = |h: usize| {
            let (full, free) = (self.tiles_of(h), self.free_by_heap[h].len());
            free < full && (full - free) * 4 < full
        };
        if let Some(p) = preferred.map(|h| h as usize).filter(|&h| {
            h < self.free_by_heap.len() && self.live[h] && self.heap_evictable[h] == evictable && self.free_by_heap[h].len() >= rem && !self.is_draining(h) && !(self.borrow && thin(h))
        }) {
            return Some((p, false));
        }
        let classes: &[bool] = if self.borrow { &[false, true] } else { &[false] };
        for &other in classes {
            let class = evictable != other;
            // (heap, free) of: best fit and most free among the fuller heaps (with the heap's
            // tiles), the fullest thin heap, the first empty one
            let (mut fit, mut most, mut thin, mut empty): (Option<(usize, usize)>, Option<(usize, usize, usize)>, Option<(usize, usize)>, Option<usize>) = (None, None, None, None);
            for (h, tiles) in self.free_by_heap.iter().enumerate() {
                let free = tiles.len();
                if free == 0 || !self.live[h] || self.heap_evictable[h] != class || self.is_draining(h) {
                    continue;
                }
                let full = self.tiles_of(h);
                if free >= full {
                    empty = empty.or(Some(h));
                } else if (full - free) * 4 < full {
                    if thin.is_none_or(|(_, f)| free < f) {
                        thin = Some((h, free));
                    }
                } else {
                    if free >= rem && fit.is_none_or(|(_, f)| free < f) {
                        fit = Some((h, free));
                    }
                    if most.is_none_or(|(_, f, _)| free > f) {
                        most = Some((h, free, full));
                    }
                }
            }
            let most = most.filter(|&(_, f, full)| f >= rem.min(full / 16).max(1)).map(|(h, f, _)| (h, f));
            if let Some(h) = fit.or(most).or(thin).map(|(h, _)| h).or(empty) {
                return Some((h, other));
            }
        }
        None
    }

    /// Allocate `count` tiles in one allocation class, preferring a single heap and ascending
    /// contiguous offsets. `make_heap` allocates a new backing pool heap (of `pool_pages` tiles)
    /// when the class has no free tiles. On failure, any tiles already taken are returned untouched.
    fn take_batch(
        &mut self,
        count: usize,
        preferred: Option<u32>,
        evictable: bool,
        now: std::time::Instant,
        pool_pages: u32,
        mut make_heap: impl FnMut() -> Option<u32>,
    ) -> Option<Vec<Tile>> {
        if count == 0 {
            return Some(Vec::new());
        }
        self.drain_cooling(now);
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let rem = count - out.len();
            let picked = if self.packed {
                self.pick_heap_packed(rem, preferred, evictable).map(|(h, other)| {
                    if other {
                        POOL_PACK_STATS[0].fetch_add(rem.min(self.free_by_heap[h].len()) as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    h
                })
            } else {
                self.pick_heap(rem, preferred, evictable)
            };
            let h = match picked {
                Some(h) => h,
                None => {
                    let Some(new_h) = make_heap() else {
                        self.return_tiles(&out);
                        return None;
                    };
                    self.add_heap_at(new_h, pool_pages, evictable);
                    new_h as usize
                }
            };
            if self.dirty_sort[h] {
                self.free_by_heap[h].sort_unstable_by(|a, b| b.cmp(a));
                self.dirty_sort[h] = false;
            }
            let free = &mut self.free_by_heap[h];
            let take = rem.min(free.len());
            for _ in 0..take {
                let t = free.pop().unwrap();
                out.push((h as u32, t));
            }
            self.free_total -= take;
        }
        Some(out)
    }
}

/// One allocation class's live pool heaps (`TilePool::class_split`): how many, how many are empty,
/// their free and cooling tiles, and of those not empty the ones under a quarter used (`thin`)
/// with the tiles free or cooling in them (`stranded`: video memory that goes back only when the
/// heap empties).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PoolClass {
    heaps: usize,
    empty: usize,
    free: usize,
    cooling: usize,
    thin: usize,
    stranded: usize,
}

/// Allocate one default heap of `pages` tiles for `Pages`, for tiles of the allocation class
/// `evictable` (sampled textures' pages: low residency priority; the GPU's own textures: high).
unsafe fn alloc_pool_heap(dev: &ID3D12Device, evictable: bool, pages: u32) -> Option<ID3D12Heap> {
    // (a heap the driver refuses, for a test in a child process of its own)
    if cfg!(test) && std::env::var_os("XCL_TEST_POOL_HEAP_FAIL").is_some() {
        return None;
    }
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: pages as u64 * PAGE as u64,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        // every kind of texture (resource heap tier 2: the only flags for both)
        Flags: D3D12_HEAP_FLAG_NONE,
    };
    let mut heap: Option<ID3D12Heap> = None;
    let started = std::time::Instant::now();
    let made = super::title_textures::own_work(|| dev.CreateHeap(&desc, &mut heap));
    HEAPS_MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    HEAPS_MADE_NS.fetch_add(started.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    if let Err(e) = made {
        crate::xlog_warn!("D3D12.X: no video memory for more pages of title textures ({e})");
        return None;
    }
    if let Some(h) = heap.as_ref() {
        set_residency(dev, h, if evictable { Residency::Sampled } else { Residency::Hot });
    }
    heap
}

/// Backing default heaps (`pool_pages`) for `Pages`, supporting slot reuse when completely empty heaps
/// are reclaimed back to local VRAM. `len()` reports the count of live heaps.
struct PoolHeaps {
    slots: Vec<Option<ID3D12Heap>>,
    free_slots: Vec<u32>,
    live: usize,
}

impl PoolHeaps {
    fn new() -> Self {
        Self { slots: Vec::new(), free_slots: Vec::new(), live: 0 }
    }

    fn len(&self) -> usize {
        self.live
    }

    fn push_heap(&mut self, heap: ID3D12Heap) -> u32 {
        self.live += 1;
        if let Some(idx) = self.free_slots.pop() {
            debug_assert!(self.slots[idx as usize].is_none());
            self.slots[idx as usize] = Some(heap);
            idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Some(heap));
            idx
        }
    }

    fn take_heap(&mut self, idx: u32) -> Option<ID3D12Heap> {
        let h = self.slots.get_mut(idx as usize)?.take()?;
        self.live -= 1;
        self.free_slots.push(idx);
        Some(h)
    }

    /// The live heap at `idx` (None: reclaimed or never made).
    fn get(&self, idx: usize) -> Option<&ID3D12Heap> {
        self.slots.get(idx).and_then(Option::as_ref)
    }
}

impl std::ops::Index<usize> for PoolHeaps {
    type Output = ID3D12Heap;
    fn index(&self, idx: usize) -> &Self::Output {
        self.slots[idx].as_ref().expect("live VRAM pool heap")
    }
}

/// `XCL_VRAM_RECLAIM_POOLS` (off; `=1` on): empty target-page pool heaps go back while memory is
/// short (`vram_budget::under_pressure`) too. Off, they are kept while it is (and go back once it
/// is not), as in own19, whose governor never gave one back ("pool heaps reclaimed 0") and which
/// ran over budget without a device removal; every build that gave them back under pressure lost
/// the device. The memory then stays held while short. Read once.
fn reclaim_pools_pressed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_RECLAIM_POOLS").is_ok_and(|v| v.trim() == "1");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_RECLAIM_POOLS={} - {}",
            on as u8,
            if on {
                "empty target-page pool heaps go back while video memory is short too"
            } else {
                "empty target-page pool heaps are kept while video memory is short and go back once it is not (the default; =1 gives them back then too)"
            }
        );
        on
    })
}

/// Empty pool heaps of each class kept warm (`XCL_VRAM_KEEP_SPARE_POOLS`, 1); none while memory is
/// short (`vram_budget`).
fn keep_spare_pools() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if super::vram_budget::under_pressure() {
        return 0;
    }
    *N.get_or_init(|| {
        std::env::var("XCL_VRAM_KEEP_SPARE_POOLS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// A superseded texture whose NULL mapping is held until work submitted before it has finished.
struct HeldUnmap {
    res: ID3D12Resource,
    total: u32,
    used: Vec<usize>,
    used_extra: Vec<(usize, usize)>,
    level_tiles: Vec<(Vec<usize>, Vec<(usize, usize)>)>,
    /// Completion marks for every relevant title or upload queue.
    marks: Vec<(ID3D12Fence, u64)>,
    /// Its pages cool at once (`unmap_superseded`), or stay for `IDLE` with what they hold
    /// (`unmap_superseded_target`), or for `IDLE_WITHDRAWN` (`unmap_withdrawn_target`).
    give: GiveBack,
}

/// A submitted mip unmap, still holding the resource and its old tile references.
struct PendingLevelUnmap {
    res: ID3D12Resource,
    used: Vec<usize>,
    used_extra: Vec<(usize, usize)>,
    mark: u64,
    give: GiveBack,
}

fn all_marks_complete<F>(marks: &[(F, u64)], mut completed: impl FnMut(&F) -> u64) -> bool {
    marks.iter().all(|(fence, value)| completed(fence) >= *value)
}

/// `XCL_HEAP_RELEASE_GATE` (on; `=0` off, as before): a target-page pool heap goes back only
/// when no reserved resource maps a tile onto it any more and the last unmapping off it has run on
/// the tile-mapping queue (`MapLedger`); until then it is kept (deferred). A heap emptied of pages
/// was given back while a resource the title released, parked for reuse or held for its last
/// release still mapped its old tiles there, with that resource's NULL mapping queued but not run:
/// a heap destroyed under page tables still pointing into it, which the kernel answers with a
/// device removal and no page fault. Read once.
pub(super) fn heap_release_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HEAP_RELEASE_GATE").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_HEAP_RELEASE_GATE={} - {}",
            on as u8,
            if on {
                "a target-page pool heap goes back only once no resource maps a tile onto it and its last unmapping ran (else deferred)"
            } else {
                "a target-page pool heap goes back once all its tiles are free and cooled, as before"
            }
        );
        on
    })
}

/// [pool heaps deferred at the last reclaim look (`XCL_HEAP_RELEASE_GATE`), tiles mapped onto
/// them then, deferrals since the start, tiles mapped onto any pool heap then, heaps a late
/// release held again behind a recycled texture's unmapping (`note_heaps_held_again`)]
static GATE_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `late_release` held `n` pool heaps again: a recycled texture's NULL mapping went out in the
/// same pass, behind the seal they were in.
pub(super) fn note_heaps_held_again(n: u64) {
    GATE_STATS[4].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Resources the title released that still map tiles (`MapLedger`) while `late_release` holds
/// them: `forget_mappings` takes `PAGES` for these alone (a leaf lock).
static LEDGER_HELD: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// `resource` is destroyed next (`late_release`): it maps nothing after that.
pub(super) fn forget_mappings(resource: usize) {
    if !LEDGER_HELD.lock().unwrap().as_mut().is_some_and(|s| s.remove(&resource)) {
        return;
    }
    for pages in PAGES.lock().unwrap().values_mut().flatten() {
        let value = pages.covering();
        pages.ledger.forget(resource, value);
    }
}

/// The governor's 10 s words on `XCL_HEAP_RELEASE_GATE` (None: off).
pub(super) fn release_gate_line() -> Option<String> {
    if !heap_release_gate() {
        return None;
    }
    let l = |k: usize| GATE_STATS[k].load(std::sync::atomic::Ordering::Relaxed);
    Some(format!(
        "heap release deferred: {} heaps, live tiles {} ({} deferrals since the start; {} tiles mapped onto pool heaps; {} heaps held again behind a recycled texture's unmapping)",
        l(0),
        l(1),
        l(2),
        l(3),
        l(4)
    ))
}

/// What each reserved resource maps onto the target-page pool heaps now, as the calls on the
/// tile-mapping queue left it (`Pages::map`, `unmap_range`, `unmap`), and its sum by heap
/// (`XCL_HEAP_RELEASE_GATE`). A resource is keyed by its address until it is destroyed
/// (`forget_mappings`) – released by the title, parked for reuse or not, it keeps mapping its
/// tiles until then – and its tiles by the subresource its mapping call starts at and the tile
/// from there (`tile_coord`: every call for a tile names it so).
#[derive(Default)]
struct MapLedger {
    /// resource → subresource → tile i from there (`SKIP_TILE`: none)
    by_res: HashMap<usize, HashMap<u32, Vec<Tile>>>,
    /// heap → tiles mapped onto it
    live: Vec<u32>,
    /// heap → the page fence value past which its last unmapping has run
    unmapped_at: Vec<u64>,
}

impl MapLedger {
    fn grow(live: &mut Vec<u32>, unmapped_at: &mut Vec<u64>, h: u32) {
        if h as usize >= live.len() {
            live.resize(h as usize + 1, 0);
            unmapped_at.resize(h as usize + 1, 0);
        }
    }

    fn drop_tile(live: &mut Vec<u32>, unmapped_at: &mut Vec<u64>, t: Tile, value: u64) {
        Self::grow(live, unmapped_at, t.0);
        live[t.0 as usize] = live[t.0 as usize].saturating_sub(1);
        unmapped_at[t.0 as usize] = unmapped_at[t.0 as usize].max(value);
    }

    /// `tiles` of `res` from subresource `sub` on were mapped (`SKIP_TILE` and tiles of a heap
    /// not `mapped` left as they were) by calls that run before page fence value `value`.
    fn map(&mut self, res: usize, sub: u32, tiles: &[Tile], mapped: impl Fn(u32) -> bool, value: u64) {
        let MapLedger { by_res, live, unmapped_at } = self;
        if !tiles.iter().any(|&t| t != SKIP_TILE && mapped(t.0)) {
            return;
        }
        let row = by_res.entry(res).or_default().entry(sub).or_default();
        for (i, &t) in tiles.iter().enumerate() {
            if t == SKIP_TILE || !mapped(t.0) {
                continue;
            }
            if row.len() <= i {
                row.resize(i + 1, SKIP_TILE);
            }
            let old = std::mem::replace(&mut row[i], t);
            if old != SKIP_TILE {
                Self::drop_tile(live, unmapped_at, old, value);
            }
            Self::grow(live, unmapped_at, t.0);
            live[t.0 as usize] += 1;
        }
    }

    /// The `n` tiles of `res` from subresource `sub` on were unmapped before `value`.
    fn unmap(&mut self, res: usize, sub: u32, n: u32, value: u64) {
        let MapLedger { by_res, live, unmapped_at } = self;
        let Some(subs) = by_res.get_mut(&res) else { return };
        if let Some(row) = subs.get_mut(&sub) {
            for t in row.iter_mut().take(n as usize) {
                let old = std::mem::replace(t, SKIP_TILE);
                if old != SKIP_TILE {
                    Self::drop_tile(live, unmapped_at, old, value);
                }
            }
            while row.last() == Some(&SKIP_TILE) {
                row.pop();
            }
            if row.is_empty() {
                subs.remove(&sub);
            }
        }
        if subs.is_empty() {
            by_res.remove(&res);
        }
    }

    /// `res` maps nothing any more (all of it unmapped, or destroyed) as of `value`.
    fn forget(&mut self, res: usize, value: u64) {
        let MapLedger { by_res, live, unmapped_at } = self;
        for row in by_res.remove(&res).into_iter().flat_map(|subs| subs.into_values()) {
            for t in row.into_iter().filter(|&t| t != SKIP_TILE) {
                Self::drop_tile(live, unmapped_at, t, value);
            }
        }
    }

    /// Whether `res` maps any tile.
    fn maps(&self, res: usize) -> bool {
        self.by_res.contains_key(&res)
    }

    /// Tiles mapped onto heap `h`.
    fn live_on(&self, h: usize) -> u32 {
        self.live.get(h).copied().unwrap_or(0)
    }

    /// Whether heap `h` must not go back yet: a tile is mapped onto it, or its last unmapping has
    /// not run (`completed`: the page fence value the GPU completed).
    fn blocks(&self, h: usize, completed: u64) -> bool {
        self.live_on(h) > 0 || self.unmapped_at.get(h).is_some_and(|&v| v > completed)
    }
}

/// The title's pages of video memory for tiled textures (see the module's comment).
struct Pages {
    queue: ID3D12CommandQueue,
    /// signalled after each mapping; title queues wait for it before their next work
    fence: ID3D12Fence,
    value: u64,
    /// per-device timestamp of the last periodic reclaim check
    last_reclaim: std::time::Instant,
    /// pool heaps by `Tile` index (a reclaimed one's slot is empty, as `TilePool::live` has it)
    pools: PoolHeaps,
    pool: TilePool,
    /// title page address → its video memory
    pages: std::collections::HashMap<usize, Page>,
    /// extra / sub-64 KiB tiles keyed by `(va, tile_index)` so repeated placements at the same
    /// address share them without aliasing unrelated addresses
    extra_pages: std::collections::HashMap<(usize, usize), Page>,
    /// pages of both maps whose last user went, oldest first, with when (`sweep_idle`)
    idle: std::collections::VecDeque<(PageKey, std::time::Instant)>,
    /// the same for pages a withdrawn target gave back (`GiveBack::IdleWithdrawn`)
    idle_withdrawn: std::collections::VecDeque<(PageKey, std::time::Instant)>,
    /// resource → its mapping metadata and currently held pages / extra keys
    targets: std::collections::HashMap<usize, Target>,
    /// Destination texture → upload queue and number of queued or in-flight jobs holding it.
    upload_pins: HashMap<usize, (usize, usize)>,
    /// queue → the fence value it last waited for
    waited: std::collections::HashMap<usize, u64>,
    /// queue → reusable completion fence and its last signalled value
    unmap_fences: std::collections::HashMap<usize, (ID3D12Fence, u64)>,
    /// Superseded mappings waiting for all pre-existing queue work to finish.
    held_unmaps: Vec<HeldUnmap>,
    /// Submitted mip unmaps waiting for their covering page-queue mark to complete.
    pending_level_unmaps: std::collections::VecDeque<PendingLevelUnmap>,
    /// cached `reservable()` answers for `(DXGI_FORMAT, SampleCount)` on this device
    reservable_cache: std::collections::HashMap<(i32, u32), bool>,
    /// `live_reserved_for` this device
    live: bool,
    /// a mapping was queued whose Signal failed: `value` does not cover it (`mark`)
    unmarked: bool,
    /// spares `place_on_pages` reserved and `make_spares` is making, by description
    spares_in_flight: std::collections::HashMap<ReservedKey, usize>,
    /// idle reserved sampled textures kept for reuse by `(desc, state)` (#1268)
    reserved_pool: ReservedPool,
    /// retired reserved textures held until the tile-mapping queue passes their unmap fence mark
    pending_recycles: std::collections::VecDeque<PendingRecycle>,
    /// reusable scratch buffers for `map()`
    scratch_heaps: Vec<u32>,
    scratch_flags: Vec<D3D12_TILE_RANGE_FLAGS>,
    scratch_offsets: Vec<u32>,
    scratch_counts: Vec<u32>,
    /// `XCL_VRAM_POOL_COMPACT`: two reserved buffers of `compact_tiles` tiles each, mapped onto the
    /// pages to move and their new tiles for one copy (`compact`), NULL again after it
    movers: Option<(ID3D12Resource, ID3D12Resource, u32)>,
    /// the compaction's list on `queue`, and the `fence` value after its last use
    move_list: Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>,
    /// `XCL_HEAP_RELEASE_GATE`: what each reserved resource maps onto the pool heaps
    ledger: MapLedger,
}

// D3D12 objects are free-threaded
unsafe impl Send for Pages {}

/// every device's tile-mapping queue (`Pages::queue`), for `late_release`'s seals. A leaf lock:
/// read without `PAGES` (a last `Release` may come on a thread that holds it).
static MAPPING_QUEUES: Mutex<Vec<ID3D12CommandQueue>> = Mutex::new(Vec::new());

/// The tile-mapping queues (`MAPPING_QUEUES`): `UpdateTileMappings` of the title's placed
/// textures and XCL's pool pages go out on them, ahead of the title's queues.
pub(super) fn mapping_queues() -> Vec<ID3D12CommandQueue> {
    MAPPING_QUEUES.lock().unwrap().clone()
}

/// device raw pointer → its pages (None inside: tiled tier < 2 on this device)
static PAGES: Mutex<std::collections::BTreeMap<usize, Option<Pages>>> = Mutex::new(std::collections::BTreeMap::new());

struct BeforeExecuteQueue<D> {
    serial: Mutex<()>,
    /// A queue's device is immutable. Cache only a successful, non-null lookup; failures retry.
    device: OnceLock<D>,
}

impl<D> Default for BeforeExecuteQueue<D> {
    fn default() -> Self {
        Self { serial: Mutex::new(()), device: OnceLock::new() }
    }
}

impl<D> BeforeExecuteQueue<D> {
    /// Called with `serial` held, so the first successful lookup is also the only successful lookup.
    fn cached_or_try_device(&self, lookup: impl FnOnce() -> Option<D>) -> Option<&D> {
        if let Some(device) = self.device.get() {
            return Some(device);
        }
        let device = lookup()?;
        let _ = self.device.set(device);
        self.device.get()
    }
}

type BeforeExecuteGate = BeforeExecuteQueue<ID3D12Device>;

fn wait_gates() -> &'static Mutex<HashMap<usize, Arc<BeforeExecuteGate>>> {
    static GATES: OnceLock<Mutex<HashMap<usize, Arc<BeforeExecuteGate>>>> = OnceLock::new();
    GATES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Keeps the destination mappings stable until an upload's fence genuinely completes. The
/// upload keeps its destination resource references until after this guard is dropped.
pub(super) struct UploadMappings {
    device: usize,
    resources: Vec<usize>,
}

impl Drop for UploadMappings {
    fn drop(&mut self) {
        if self.resources.is_empty() {
            return;
        }
        let mut state = PAGES.lock().unwrap();
        let Some(Some(pages)) = state.get_mut(&self.device) else { return };
        for resource in &self.resources {
            if let std::collections::hash_map::Entry::Occupied(mut pin) = pages.upload_pins.entry(*resource) {
                if pin.get().1 == 1 {
                    pin.remove();
                } else {
                    pin.get_mut().1 -= 1;
                }
            }
        }
    }
}

/// Pin the exact mapped destinations of this upload, or retry the upload if its existing page
/// wait no longer covers them. Unrelated mapping traffic does not require another queue wait.
pub(super) fn pin_texture_uploads(
    device: usize,
    queue: usize,
    destinations: impl Iterator<Item = (usize, u32)>,
) -> Result<UploadMappings, String> {
    let mut state = PAGES.lock().unwrap();
    let Some(Some(pages)) = state.get_mut(&device) else {
        return Ok(UploadMappings { device, resources: Vec::new() });
    };
    let waited = pages.waited.get(&queue).copied().unwrap_or(0);
    let mut resources = Vec::new();
    for (resource, sub) in destinations {
        let Some(target) = pages.targets.get(&resource) else { continue };
        if !target.mapped || target.levels.as_ref().is_some_and(|levels| {
            sub >= levels.mips || !levels.groups[levels.group_of(sub)].3
        }) {
            return Err(format!("texture upload: destination {resource:#x} subresource {sub} lost its mapping"));
        }
        if target.mapping_mark > waited {
            return Err(format!("texture upload: destination {resource:#x} changed after its mapping wait"));
        }
        if pages.upload_pins.get(&resource).is_some_and(|&(owner, _)| owner != queue) {
            return Err(format!("texture upload: destination {resource:#x} has an upload on another queue"));
        }
        resources.push(resource);
    }
    resources.sort_unstable();
    resources.dedup();
    for &resource in &resources {
        pages.upload_pins.entry(resource).or_insert((queue, 0)).1 += 1;
    }
    Ok(UploadMappings { device, resources })
}

fn remove_wait_gate<D>(gates: &Mutex<HashMap<usize, Arc<BeforeExecuteQueue<D>>>>, queue: usize) -> Option<Arc<BeforeExecuteQueue<D>>> {
    gates.lock().unwrap().remove(&queue)
}

/// CPU time inside the residency work one `XCL_ACTIVITY` look caused. The look owns this
/// thread-local accumulator; internal uploads on the same thread join the same sample without
/// adding shared counters to the submission path.
#[derive(Default)]
pub(super) struct BeforeExecuteTiming {
    pub gate_wait: std::time::Duration,
    pub device: std::time::Duration,
    pub unmap_poll: std::time::Duration,
    pub state: std::time::Duration,
    pub queue_wait: std::time::Duration,
    pub retirement: std::time::Duration,
    pub calls: usize,
    pub device_cache_hits: usize,
    pub device_queries: usize,
    pub mapping_waits: usize,
    pub reclaim_passes: usize,
    pub retirement_passes: usize,
}

thread_local! {
    static BEFORE_EXECUTE_TIMING: std::cell::RefCell<Option<BeforeExecuteTiming>> = const { std::cell::RefCell::new(None) };
}

/// Begin an activity look's residency measurement. Retried sparse preparation reaches this more
/// than once, so an already-active accumulator is preserved until `take_before_execute_timing`.
pub(super) fn begin_before_execute_timing() {
    BEFORE_EXECUTE_TIMING.with(|timing| {
        let mut timing = timing.borrow_mut();
        if timing.is_none() {
            *timing = Some(BeforeExecuteTiming::default());
        }
    });
}

pub(super) fn take_before_execute_timing() -> Option<BeforeExecuteTiming> {
    BEFORE_EXECUTE_TIMING.with(|timing| timing.borrow_mut().take())
}

fn before_execute_timing_active() -> bool {
    BEFORE_EXECUTE_TIMING.with(|timing| timing.borrow().is_some())
}

fn record_before_execute_timing(measured: BeforeExecuteTiming) {
    BEFORE_EXECUTE_TIMING.with(|timing| {
        let mut timing = timing.borrow_mut();
        let Some(total) = timing.as_mut() else { return };
        total.gate_wait += measured.gate_wait;
        total.device += measured.device;
        total.unmap_poll += measured.unmap_poll;
        total.state += measured.state;
        total.queue_wait += measured.queue_wait;
        total.retirement += measured.retirement;
        total.calls = total.calls.saturating_add(measured.calls);
        total.device_cache_hits = total.device_cache_hits.saturating_add(measured.device_cache_hits);
        total.device_queries = total.device_queries.saturating_add(measured.device_queries);
        total.mapping_waits = total.mapping_waits.saturating_add(measured.mapping_waits);
        total.reclaim_passes = total.reclaim_passes.saturating_add(measured.reclaim_passes);
        total.retirement_passes = total.retirement_passes.saturating_add(measured.retirement_passes);
    });
}

/// Publish a mapping wait only after the native queue accepted it. The queue's ordered
/// turn protects publication against another submit, without PAGES across the driver Wait.
unsafe fn send_page_wait(
    queue: &ID3D12CommandQueue, dev_key: usize, fence: &ID3D12Fence, value: u64, what: &'static str,
) -> bool {
    let queue_key = queue.as_raw() as usize;
    super::queue_submit::with(queue_key, || {
        let wanted = {
            let state = PAGES.lock().unwrap();
            state.get(&dev_key).and_then(Option::as_ref).filter(|pages| pages.fence.as_raw() == fence.as_raw())
                .map(|pages| needs_page_wait(&pages.waited, queue_key, value))
        };
        match wanted {
            None => return false,
            Some(false) => return true,
            Some(true) => {}
        }
        #[cfg(test)]
        if FAIL_MAPPING_WAIT.with(|fail| fail.replace(false)) {
            return false;
        }
        if let Err(e) = super::real::native_queue_wait(queue, fence, value) {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                crate::xlog_warn!("D3D12.X: queue {queue_key:#x}'s Wait for the {what} up to {value} failed: {e}");
            }
            return false;
        }
        if let Some(Some(pages)) = PAGES.lock().unwrap().get_mut(&dev_key) {
            if pages.fence.as_raw() == fence.as_raw() {
                pages.waited.insert(queue_key, value);
            }
        }
        super::list_x::note_internal_wait(queue_key, what, fence, value);
        true
    })
}

/// `XCL_MAP_SYNC_CHECK`: how long `Pages::sync_check` waits for the tile-mapping queue
const SYNC_CHECK_MS: u64 = 250;

/// `XCL_MAP_SYNC_CHECK=1` (off by default: a diagnostic, it makes every page mapping synchronous):
/// after each mapping or unmapping of texture pages, the CPU waits for the tile-mapping queue to
/// get through it and asks the device's state (`Pages::sync_check`). A removal with no fault, no
/// hang and no breadcrumbs was found at an upload's submit right after a burst of fresh mappings
/// while memory was short; this tells the mappings from the submit. Read once.
fn map_sync_check() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_MAP_SYNC_CHECK").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: XCL_MAP_SYNC_CHECK=1 - each texture page mapping is waited for on the CPU (up to {SYNC_CHECK_MS} ms) and the device's state asked after it; a removal found there names the mapping");
        }
        on
    })
}

/// `XCL_UPLOAD_PAGE_RECHECK` (off; `=1` on): `wait_new_mappings` before each of XCL's upload
/// lists. Off by default: it made the title's direct queue wait for the device's whole mapping
/// fence (every mapping, unmapping and compaction copy of the tile-mapping queue, slowest exactly
/// when video memory pages) right before the upload, and the one run with it hung that queue
/// there; the window it closes is only the fill and record of one list (`before_execute` ran
/// right before). Read once.
fn upload_page_recheck() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_UPLOAD_PAGE_RECHECK").is_ok_and(|v| v.trim() == "1");
        crate::xlog_info!(
            "D3D12.X: XCL_UPLOAD_PAGE_RECHECK={} - {}",
            on as u8,
            if on {
                "right before an upload list of XCL's runs, its queue also waits for the page mappings made while the list was filled and recorded"
            } else {
                "an upload list waits only for the page mappings made before its batch was put together (the default; =1 also waits for those made while it was recorded)"
            }
        );
        on
    })
}

/// Optional additional wait before an upload. The default final pin checks only the
/// mappings the list touches and defers a conflict without a late device-wide wait.
pub(super) unsafe fn wait_new_mappings(queue: &ID3D12CommandQueue) {
    if !upload_page_recheck() {
        return;
    }
    let queue_key = queue.as_raw() as usize;
    let Some(gate) = wait_gates().lock().unwrap().get(&queue_key).cloned() else { return };
    let Some(dev_key) = gate.device.get().map(|d| d.as_raw() as usize) else { return };
    let wait = {
        let mut state = PAGES.lock().unwrap();
        state.get_mut(&dev_key).and_then(Option::as_mut).and_then(|pages| {
            let value = pages.mark()?;
            needs_page_wait(&pages.waited, queue_key, value).then(|| (pages.fence.clone(), value))
        })
    };
    if let Some((fence, value)) = wait {
        let _ = send_page_wait(queue, dev_key, &fence, value, "texture page mappings made while an upload was recorded");
    }
}

fn needs_page_wait(waited: &HashMap<usize, u64>, queue: usize, value: u64) -> bool {
    value > waited.get(&queue).copied().unwrap_or(0)
}

impl Pages {
    unsafe fn new(dev: &ID3D12Device) -> Option<Pages> {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).ok()?;
        // tier 2: unmapped tiles read as zero, writes to them go nowhere
        if o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
            crate::xlog_info!("D3D12.X: tiled resources tier {}: GPU-owned textures in arenas", o.TiledResourcesTier.0);
            return None;
        }
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
        let _ = queue.SetName(windows::core::w!("xcl vram tile-mapping queue"));
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        // (`late_release` signals it too: a leaf lock, taken under `PAGES` here only)
        MAPPING_QUEUES.lock().unwrap().push(queue.clone());
        crate::xlog_info!("D3D12.X: textures in title memory: tiled resources on 64 KiB pages of video memory, one per page of the title's");
        Some(Pages {
            queue,
            fence,
            value: 0,
            last_reclaim: std::time::Instant::now(),
            pools: PoolHeaps::new(),
            pool: TilePool { packed: pool_pack(), ..TilePool::new() },
            pages: std::collections::HashMap::new(),
            extra_pages: std::collections::HashMap::new(),
            idle: std::collections::VecDeque::new(),
            idle_withdrawn: std::collections::VecDeque::new(),
            targets: std::collections::HashMap::new(),
            upload_pins: HashMap::new(),
            waited: std::collections::HashMap::new(),
            unmap_fences: std::collections::HashMap::new(),
            held_unmaps: Vec::new(),
            pending_level_unmaps: std::collections::VecDeque::new(),
            reservable_cache: std::collections::HashMap::new(),
            live: live_reserved_for(dev),
            unmarked: false,
            spares_in_flight: std::collections::HashMap::new(),
            reserved_pool: ReservedPool::new(RESERVED_POOL_MAX),
            pending_recycles: std::collections::VecDeque::new(),
            scratch_heaps: Vec::new(),
            scratch_flags: Vec::new(),
            scratch_offsets: Vec::new(),
            scratch_counts: Vec::new(),
            movers: None,
            move_list: None,
            ledger: MapLedger::default(),
        })
    }

    /// Pages no resource used for `IDLE` go back to the pools (withdrawn targets' after
    /// `IDLE_WITHDRAWN`, `IDLE_WITHDRAWN_PRESSED` while local video memory is over the governor's
    /// line).
    fn sweep(&mut self, now: std::time::Instant) {
        sweep_idle(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now);
        let hold = if super::vram_budget::over_budget() > 0 { IDLE_WITHDRAWN_PRESSED } else { IDLE_WITHDRAWN };
        sweep_idle_after(&mut self.idle_withdrawn, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now, hold);
    }

    /// `sweep` while local video memory is over the governor's line (`sweep_pressed`; withdrawn
    /// targets' pages kept `withdrawn`); returns the pages that went to cooling.
    fn sweep_pressed(&mut self, now: std::time::Instant, withdrawn: std::time::Duration) -> usize {
        sweep_idle_pressed(&mut self.idle, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now, IDLE)
            + sweep_idle_pressed(&mut self.idle_withdrawn, &mut self.pages, &mut self.extra_pages, &mut self.pool.cooling, now, withdrawn)
    }

    /// Sweep expired idle pages, drain cooled tiles, and reclaim any completely empty 64 MiB
    /// pool heaps (above the warm spare count), returning their `ID3D12Heap`s to be dropped
    /// outside `PAGES.lock()`.
    fn sweep_and_reclaim(&mut self, now: std::time::Instant) -> Vec<ID3D12Heap> {
        self.sweep(now);
        self.note_cool_fence(now);
        self.pool.drain_cooling(now);
        // (`XCL_VRAM_RECLAIM_POOLS`: none while memory is short)
        let reclaimed_ids = if super::vram_budget::under_pressure() && !reclaim_pools_pressed() {
            Vec::new()
        } else if heap_release_gate() {
            // (the page fence read once, only when some heap is held by an unmapping alone)
            let completed = if self.ledger.unmapped_at.iter().any(|&v| v > self.pool.cool_fence.1) { unsafe { super::real::fence_completed(&self.fence) } } else { self.pool.cool_fence.1 };
            let ledger = &self.ledger;
            let (ids, deferred) = self.pool.reclaim_empty_heaps_unless(keep_spare_pools(), |h| ledger.blocks(h, completed));
            let held: u64 = deferred.iter().map(|&h| ledger.live_on(h) as u64).sum();
            GATE_STATS[0].store(deferred.len() as u64, std::sync::atomic::Ordering::Relaxed);
            GATE_STATS[1].store(held, std::sync::atomic::Ordering::Relaxed);
            GATE_STATS[3].store(ledger.live.iter().map(|&n| n as u64).sum(), std::sync::atomic::Ordering::Relaxed);
            if !deferred.is_empty() && GATE_STATS[2].fetch_add(deferred.len() as u64, std::sync::atomic::Ordering::Relaxed) == 0 {
                crate::xlog_info!(
                    "D3D12.X: XCL_HEAP_RELEASE_GATE: first heap release deferred: {} empty pool heap(s) still have {held} tiles mapped onto them or an unmapping not yet run (page fence completed {completed}, logged once; counts in the governor's 10 s line)",
                    deferred.len()
                );
            }
            ids
        } else {
            self.pool.reclaim_empty_heaps(keep_spare_pools())
        };
        let mut dropped = Vec::with_capacity(reclaimed_ids.len());
        let mut tiles = 0usize;
        for idx in reclaimed_ids {
            if let Some(h) = self.pools.take_heap(idx) {
                dropped.push(h);
                tiles += self.pool.tiles_of(idx as usize);
            }
        }
        if !dropped.is_empty() {
            POOL_PACK_STATS[1].fetch_add(dropped.len() as u64, std::sync::atomic::Ordering::Relaxed);
            POOL_PACK_STATS[2].fetch_add(tiles as u64, std::sync::atomic::Ordering::Relaxed);
            RECLAIM_TOTAL[0].fetch_add(dropped.len() as u64, std::sync::atomic::Ordering::Relaxed);
            RECLAIM_TOTAL[1].fetch_add(tiles as u64, std::sync::atomic::Ordering::Relaxed);
            if super::vram_budget::under_pressure() {
                super::vram_budget::note_trimmed((tiles * PAGE) as u64);
                super::vram_budget::note_reclaimed(dropped.len() as u64, (tiles * PAGE) as u64);
            }
            super::vram_budget::note_gave(super::vram_budget::Gave::TargetPools, (tiles * PAGE) as u64);
            let mb = (tiles * PAGE) >> 20;
            crate::xlog_info!(
                "D3D12.X: reclaimed {} empty VRAM pool heap(s) ({mb} MiB returned to GPU; {} pools active)",
                dropped.len(),
                self.pools.len()
            );
        }
        dropped
    }

    /// `XCL_VRAM_COOL_FENCE`: tells the pool, before it drains `cooling`, the page fence value now
    /// (what the tiles given back since are stamped with) and, when a cooling tile is due at
    /// `now`, the value the GPU completed (one fence read then, not at every bind).
    fn note_cool_fence(&mut self, now: std::time::Instant) {
        if !cool_fence() {
            return;
        }
        self.pool.cool_fence.0 = self.covering();
        if self.pool.cooling.front().is_some_and(|&(_, at)| now.saturating_duration_since(at) >= COOL) {
            self.pool.cool_fence.1 = unsafe { super::real::fence_completed(&self.fence) };
        }
    }

    /// Map every tile of `res` (`tiles[i]`: overall tile i) – one call per pool heap.
    /// `tiles` for the tiles of `res` from the first one of subresource `sub` on.
    unsafe fn map(&mut self, res: &ID3D12Resource, sub: u32, tiles: &[Tile]) {
        if tiles.is_empty() {
            return;
        }
        self.scratch_heaps.clear();
        self.scratch_heaps.extend(tiles.iter().map(|t| t.0));
        self.scratch_heaps.sort_unstable();
        self.scratch_heaps.dedup();
        for i in 0..self.scratch_heaps.len() {
            let h = self.scratch_heaps[i];
            // (a tile is only ever of a heap the pool has: `TilePool::reclaim_empty_heaps`; one
            // that is not stays unmapped while it is counted as mapped, so it is said)
            let Some(heap) = self.pools.get(h as usize) else {
                static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
                    crate::xlog_warn!("D3D12.X: tiles of resource {:#x} from subresource {sub} are of pool heap {h}, which the pool no longer has: left unmapped", res.as_raw() as usize);
                }
                continue;
            };
            let ranges = heap_ranges_trimmed(h, tiles);
            if ranges.is_empty() {
                continue;
            }
            self.scratch_flags.clear();
            self.scratch_offsets.clear();
            self.scratch_counts.clear();
            let mut num_tiles = 0u32;
            for &(mapped, off, count) in &ranges {
                self.scratch_flags.push(if mapped { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP });
                self.scratch_offsets.push(off);
                self.scratch_counts.push(count);
                num_tiles += count;
            }
            let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
            let region = D3D12_TILE_REGION_SIZE { NumTiles: num_tiles, UseBox: false.into(), ..Default::default() };
            self.queue.UpdateTileMappings(
                res,
                1,
                Some(&coord),
                Some(&region),
                heap,
                ranges.len() as u32,
                Some(self.scratch_flags.as_ptr()),
                Some(self.scratch_offsets.as_ptr()),
                Some(self.scratch_counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        let value = self.signal_mapping_change();
        if let Some(target) = self.targets.get_mut(&(res.as_raw() as usize)) {
            target.mapping_mark = value;
        }
        if heap_release_gate() {
            let pools = &self.pools;
            self.ledger.map(res.as_raw() as usize, sub, tiles, |h| pools.get(h as usize).is_some(), value);
        }
        self.sync_check(res, sub, tiles.len() as u32, "mapping");
    }

    /// Record a queued change by its next covering mark even if this Signal fails.
    /// Owners stay out of reuse until a later covering Signal is queued and completes.
    unsafe fn signal_mapping_change(&mut self) -> u64 {
        self.unmarked = true;
        let _ = self.signal_now();
        self.covering()
    }

    fn covering(&self) -> u64 {
        self.value.saturating_add(self.unmarked as u64)
    }

    /// `XCL_MAP_SYNC_CHECK=1`: wait (at most `SYNC_CHECK_MS`) for the tile-mapping queue to get
    /// through the value just signalled after the `what` of `n` tiles of `res` from subresource
    /// `sub`, then ask the device's state. Removed by then: the removal came with the mappings
    /// (the page tables the kernel updates for them), not with a submit after them. Under
    /// `PAGES`: other threads' mappings wait meanwhile.
    unsafe fn sync_check(&self, res: &ID3D12Resource, sub: u32, n: u32, what: &str) {
        if !map_sync_check() || self.unmarked {
            return;
        }
        let t0 = std::time::Instant::now();
        let mut done = super::real::fence_completed(&self.fence);
        while done < self.value && t0.elapsed() < std::time::Duration::from_millis(SYNC_CHECK_MS) {
            std::thread::yield_now();
            done = super::real::fence_completed(&self.fence);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let at = || format!("the {what} of {n} tiles of resource {:#x} from subresource {sub} (value {})", res.as_raw() as usize, self.value);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let said = || SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8;
        match super::device_calls::removed_reason() {
            Some(r) => {
                static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::xlog_error!("XCL_MAP_SYNC_CHECK: the device is removed ({r:#x}) by the time the tile-mapping queue got through {} ({ms:.2} ms): the removal came with the tile mappings, not with a submit after them", at());
                }
            }
            None if done < self.value => {
                if said() {
                    crate::xlog_warn!("XCL_MAP_SYNC_CHECK: the tile-mapping queue had not got through {} after {ms:.0} ms (it was at {done})", at());
                }
            }
            None if ms >= 20.0 && said() => crate::xlog_info!("XCL_MAP_SYNC_CHECK: the tile-mapping queue took {ms:.1} ms to get through {}", at()),
            None => {}
        }
    }

    /// Reserve the spares `key` lacks (pooled, pending and in-flight ones count), up to `want`.
    fn reserve_spares(&mut self, key: ReservedKey, want: usize) -> usize {
        let in_flight = self.spares_in_flight.get(&key).copied().unwrap_or(0);
        let have = self.reserved_pool.count(&key) + self.pending_recycles.iter().filter(|p| p.key == key).count() + in_flight;
        let n = spares_to_make(have, want);
        if n != 0 {
            self.spares_in_flight.insert(key, in_flight + n);
        }
        n
    }

    /// Give back `n` reserved spares of `key` (`make_spares` made or failed them).
    fn end_spare_reservation(&mut self, key: ReservedKey, n: usize) {
        if let Some(v) = self.spares_in_flight.get_mut(&key) {
            *v = v.saturating_sub(n);
            if *v == 0 {
                self.spares_in_flight.remove(&key);
            }
        }
    }

    /// A Signal of `fence` with the next value now: its submission waits for every page-table
    /// update the process queued before (amdgpu syncs a submit to the VM's last update), so the
    /// value completes once reserved textures made before have their entries (`make_spares`).
    /// `value` moves only when the Signal was queued: queues wait for `value` (`before_execute`),
    /// and a value no Signal reaches would hold them forever. A mapping whose Signal failed is
    /// covered by the next one that succeeds (the queue runs in order).
    unsafe fn signal_now(&mut self) -> Option<u64> {
        let next = self.value.checked_add(1).filter(|&next| next != UNMARKED)?;
        #[cfg(test)]
        if FAIL_SIGNALS.with(|f| f.get() > 0 && { f.set(f.get() - 1); true }) {
            return None;
        }
        super::real::native_queue_signal(&self.queue, &self.fence, next).ok()?;
        self.value = next;
        self.unmarked = false;
        Some(next)
    }

    /// The value that covers every mapping queued so far: `value`, or a new Signal if a mapping's
    /// own Signal failed (`unmarked`). None: no Signal could be queued for it - nothing may count
    /// on that mapping yet (a queue's work, a texture back to the pool).
    unsafe fn mark(&mut self) -> Option<u64> {
        if self.unmarked {
            self.signal_now()
        } else {
            Some(self.value)
        }
    }

    /// Retired textures queued with `UNMARKED` (their unmap had no Signal) get the mark of one now,
    /// if one can be queued; till then they stay out of the pool.
    unsafe fn mark_pending_recycles(&mut self) {
        if !self.pending_recycles.iter().any(|p| p.mark == UNMARKED) {
            return;
        }
        if let Some(mark) = self.mark() {
            for p in self.pending_recycles.iter_mut().filter(|p| p.mark == UNMARKED) {
                p.mark = mark;
            }
        }
    }

    /// Unmap every tile of `res` (`D3D12_TILE_RANGE_FLAG_NULL`) so its unshared tiles can return
    /// to the pool even while the title keeps the COM object alive.
    unsafe fn unmap(&mut self, res: &ID3D12Resource, total: u32) {
        self.unmap_range(res, 0, total);
        // (all of it: the level groups from other subresources too)
        let value = self.covering();
        self.ledger.forget(res.as_raw() as usize, value);
    }

    /// `unmap` for the `n` tiles of `res` from the first one of subresource `sub` on.
    unsafe fn unmap_range(&mut self, res: &ID3D12Resource, sub: u32, n: u32) {
        let total = n;
        if total == 0 {
            return;
        }
        let coord = D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() };
        let region = D3D12_TILE_REGION_SIZE { NumTiles: total, UseBox: false.into(), ..Default::default() };
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        self.queue.UpdateTileMappings(
            res,
            1,
            Some(&coord),
            Some(&region),
            None,
            1,
            Some(&flag),
            None,
            Some(&total),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
        self.finish_unmap(res, &[(sub, total)], total);
    }

    /// NULL-map only the selected mip groups. The single NULL range covers the sum of these
    /// disjoint resource regions, leaving every unlisted mip untouched.
    unsafe fn unmap_level_ranges(&mut self, res: &ID3D12Resource, ranges: &[(u32, u32)]) -> u64 {
        debug_assert!(!ranges.is_empty());
        if let [(sub, n)] = ranges {
            self.unmap_range(res, *sub, *n);
            return self.covering();
        }
        let mut coords = Vec::with_capacity(ranges.len());
        let mut regions = Vec::with_capacity(ranges.len());
        let mut total = 0;
        for &(sub, n) in ranges {
            coords.push(D3D12_TILED_RESOURCE_COORDINATE { Subresource: sub, ..Default::default() });
            regions.push(D3D12_TILE_REGION_SIZE { NumTiles: n, UseBox: false.into(), ..Default::default() });
            total += n;
        }
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        self.queue.UpdateTileMappings(
            res,
            coords.len() as u32,
            Some(coords.as_ptr()),
            Some(regions.as_ptr()),
            None,
            1,
            Some(&flag),
            None,
            Some(&total),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
        self.finish_unmap(res, ranges, total)
    }

    /// One mapping-queue mark covers every region of a native NULL mapping call.
    unsafe fn finish_unmap(&mut self, res: &ID3D12Resource, ranges: &[(u32, u32)], total: u32) -> u64 {
        let value = self.signal_mapping_change();
        let key = res.as_raw() as usize;
        if let Some(target) = self.targets.get_mut(&key) {
            target.mapping_mark = value;
        }
        for &(sub, n) in ranges {
            self.ledger.unmap(key, sub, n, value);
        }
        self.sync_check(res, ranges[0].0, total, if ranges.len() == 1 { "unmapping" } else { "batched unmapping" });
        value
    }

    /// Mark work submitted so far on every active queue. Retirement marks cover queues which
    /// stopped accepting signals before this snapshot. Failure is closed: the mapping stays live.
    unsafe fn mark_unmap(
        &mut self,
        dev: &ID3D12Device,
        queues: &[ID3D12CommandQueue],
        retiring: &[(ID3D12Fence, u64)],
        blocked: bool,
    ) -> Option<(Vec<(ID3D12Fence, u64)>, Vec<(ID3D12CommandQueue, ID3D12Fence, u64)>)> {
        if blocked {
            return None;
        }
        let mut marks = Vec::with_capacity(retiring.len() + queues.len());
        let mut signals = Vec::with_capacity(queues.len());
        for (fence, value) in retiring {
            let mut fence_dev: Option<ID3D12Device> = None;
            fence.GetDevice(&mut fence_dev).ok()?;
            if fence_dev.as_ref().is_some_and(|owner| owner.as_raw() == dev.as_raw()) {
                marks.push((fence.clone(), *value));
            }
        }
        let mut seen = HashSet::new();
        for queue in queues {
            let key = queue.as_raw() as usize;
            if !seen.insert(key) {
                continue;
            }
            let mut queue_dev: Option<ID3D12Device> = None;
            if queue.GetDevice(&mut queue_dev).is_err() || queue_dev.as_ref().is_none_or(|d| d.as_raw() != dev.as_raw()) {
                continue;
            }
            let entry = match self.unmap_fences.entry(key) {
                std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let fence = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok()?;
                    entry.insert((fence, 0))
                }
            };
            let next = entry.1 + 1;
            entry.1 = next;
            marks.push((entry.0.clone(), next));
            signals.push((queue.clone(), entry.0.clone(), next));
        }
        Some((marks, signals))
    }

    /// Strong fence owners to poll without holding `PAGES`.
    fn held_unmap_fences(&self) -> Vec<ID3D12Fence> {
        let mut fences: Vec<_> = self.held_unmaps.iter().flat_map(|held| held.marks.iter().map(|(fence, _)| fence.clone())).collect();
        if !self.pending_level_unmaps.is_empty() {
            fences.push(self.fence.clone());
        }
        fences
    }

    /// Submit held NULL mappings and retire submitted mip unmaps. Return resource owners for
    /// release after unlock.
    unsafe fn release_held_unmaps(
        &mut self,
        now: std::time::Instant,
        mut completed: impl FnMut(&ID3D12Fence) -> u64,
    ) -> Vec<ID3D12Resource> {
        let mut done = Vec::new();
        if !self.pending_level_unmaps.is_empty() {
            let finished = completed(&self.fence);
            // GetCompletedValue returns UINT64_MAX on device removal, not a completed unmap.
            while finished != UNMARKED && self.pending_level_unmaps.front().is_some_and(|p| p.mark <= finished) {
                let pending = self.pending_level_unmaps.pop_front().unwrap();
                self.release_tiles(pending.used, pending.used_extra, now, pending.give);
                done.push(pending.res);
            }
        }
        for held in std::mem::take(&mut self.held_unmaps) {
            let key = held.res.as_raw() as usize;
            if !self.upload_pins.contains_key(&key) && all_marks_complete(&held.marks, &mut completed) {
                if let Some(levels) = self.targets.get_mut(&key).and_then(|target| target.levels.as_mut()) {
                    LEVEL_STATS[2].fetch_sub(levels.mapped_tiles(), std::sync::atomic::Ordering::Relaxed);
                    levels.groups.iter_mut().for_each(|group| group.3 = false);
                    levels.write_skipped = 0;
                }
                if let Some(tm) = self.targets.get_mut(&key).and_then(|target| target.texels.as_mut()) {
                    if tm.resident_texels > 0 {
                        TEXEL_STATS[3].fetch_sub(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
                        tm.resident_texels = 0;
                    }
                }
                self.unmap(&held.res, held.total);
                self.release_tiles(held.used, held.used_extra, now, held.give);
                for (used, used_extra) in held.level_tiles {
                    self.release_tiles(used, used_extra, now, held.give);
                }
                done.push(held.res);
            } else {
                self.held_unmaps.push(held);
            }
        }
        done
    }

    fn release_tiles(&mut self, used: Vec<usize>, used_extra: Vec<(usize, usize)>, now: std::time::Instant, give: impl Into<GiveBack>) {
        let give = give.into();
        let keys = used.into_iter().map(PageKey::Own).chain(used_extra.into_iter().map(|(va, i)| PageKey::Extra(va, i)));
        for key in keys {
            let page = match key {
                PageKey::Own(a) => self.pages.get_mut(&a),
                PageKey::Extra(va, i) => self.extra_pages.get_mut(&(va, i)),
            };
            let Some(p) = page else { continue };
            p.users = p.users.saturating_sub(1);
            if p.users != 0 {
                continue;
            }
            match give {
                GiveBack::Cool => {
                    let gone = match key {
                        PageKey::Own(a) => self.pages.remove(&a),
                        PageKey::Extra(va, i) => self.extra_pages.remove(&(va, i)),
                    };
                    if let Some(p) = gone {
                        self.pool.push_cooling(p.tile, now);
                    }
                }
                GiveBack::Idle => {
                    p.idle_since = Some(now);
                    self.idle.push_back((key, now));
                }
                GiveBack::IdleWithdrawn => {
                    p.idle_since = Some(now);
                    self.idle_withdrawn.push_back((key, now));
                }
            }
        }
    }

    /// Acquire/share all `total` tiles for `res` at `va` and map them on the `Pages` queue, fresh
    /// ones from pool heaps of the class `evictable` (`sampled_class`). `kind`: the texture's
    /// `page_kind` bit, OR'd into each page's `kinds`. `phys[i]`: the title's physical page at
    /// owned page i, if any (see `page_key`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind(&mut self, dev: &ID3D12Device, res: &ID3D12Resource, va: usize, console_bytes: Option<u64>, total: u32, evictable: bool, kind: u8, phys: &[Option<usize>]) -> Option<(Vec<usize>, Vec<(usize, usize)>)> {
        self.bind_range(dev, res, va, console_bytes, total, 0, 0..total as usize, evictable, kind, phys)
    }

    /// `bind` for the tiles `range` of the resource's `total`, which start at subresource `sub`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn bind_range(
        &mut self, dev: &ID3D12Device, res: &ID3D12Resource, va: usize,
        console_bytes: Option<u64>, total: u32, sub: u32, range: std::ops::Range<usize>, evictable: bool, kind: u8,
        phys: &[Option<usize>],
    ) -> Option<(Vec<usize>, Vec<(usize, usize)>)> {
        let (first, own) = (total > 0).then(|| owned_pages(va, console_bytes, total as usize)).flatten()?;
        let now = std::time::Instant::now();
        self.sweep(now);

        let mut missing = 0usize;
        let mut preferred: Option<u32> = None;
        for i in range.clone() {
            let existing = if i < own {
                self.pages.get(&page_key(first + i * PAGE, phys.get(i).copied().flatten())).map(|p| p.tile.0)
            } else {
                self.extra_pages.get(&(va, i)).map(|p| p.tile.0)
            };
            match existing {
                Some(h) if preferred.is_none() => preferred = Some(h),
                Some(_) => {}
                None => missing += 1,
            }
        }

        if missing > 0 {
            self.note_cool_fence(now);
        }
        let pools = &mut self.pools;
        let pool = &mut self.pool;
        pool.borrow = pool.packed && missing > 0 && super::vram_budget::under_pressure();
        // (`XCL_VRAM_POOL_MB_SHORT`: smaller heaps while memory is short – they empty and go back
        // sooner)
        let new_pages = if missing > 0 && super::vram_budget::under_pressure() { pool_pages_short().unwrap_or_else(pool_pages) } else { pool_pages() };
        let fresh = pool.take_batch(missing, preferred, evictable, now, new_pages, || {
            let heap = alloc_pool_heap(dev, evictable, new_pages)?;
            Some(pools.push_heap(heap))
        })?;
        let mut fresh_iter = fresh.into_iter();

        let mut tiles = Vec::with_capacity(range.len());
        let mut used = Vec::with_capacity(own.min(range.len()));
        let mut used_extra = Vec::new();
        for i in range {
            let tile = if i < own {
                let a = page_key(first + i * PAGE, phys.get(i).copied().flatten());
                let t = match self.pages.get_mut(&a) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.kinds |= kind;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.pages.insert(a, Page { tile: t, users: 1, idle_since: None, kinds: kind });
                        t
                    }
                };
                used.push(a);
                t
            } else {
                let k = (va, i);
                let t = match self.extra_pages.get_mut(&k) {
                    Some(p) => {
                        p.users += 1;
                        p.idle_since = None;
                        p.kinds |= kind;
                        p.tile
                    }
                    None => {
                        let t = fresh_iter.next().unwrap();
                        self.extra_pages.insert(k, Page { tile: t, users: 1, idle_since: None, kinds: kind });
                        t
                    }
                };
                used_extra.push(k);
                t
            };
            tiles.push(tile);
        }
        self.map(res, sub, &tiles);
        Some((used, used_extra))
    }
}

/// `XCL_VRAM_POOL_COMPACT` (off; `=1` on): while local video memory is over the governor's line,
/// the pages of thin target-page pool heaps (at most half used) that only sampled textures kept in
/// step with the title's memory use move to free tiles of fuller heaps, so the thin heaps empty and
/// go back (`compact_pressed`). A heap went back only once every tile of it was free, and in
/// own19's world 716 MB sat free in heaps each kept by a few live pages while the textures on them
/// were withdrawn instead ("pool heaps reclaimed 0"). Off by default again: every build with it
/// lost the device in that world (page moves under pressure, then the heaps going back), while
/// own19, which kept them, ran over budget without a removal. Read once.
fn pool_compact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_POOL_COMPACT").is_ok_and(|v| v.trim() == "1");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_POOL_COMPACT={} - {}",
            on as u8,
            if on {
                "over the governor's line, sampled pages in thin target-page pool heaps move to fuller heaps so the thin heaps go back (XCL_VRAM_COMPACT_MB per pass, every XCL_VRAM_COMPACT_EVERY_S)"
            } else {
                "a target-page pool heap goes back only when its pages go (the default; =1 moves pages to empty thin heaps)"
            }
        );
        on
    })
}

/// `XCL_VRAM_COMPACT_MB` (128; 16 to 512): pages one compaction pass moves at most, in tiles (the
/// size of each of the two mover buffers, which are reserved: no memory of their own).
fn compact_tiles() -> u32 {
    static T: OnceLock<u32> = OnceLock::new();
    *T.get_or_init(|| {
        let mb = std::env::var("XCL_VRAM_COMPACT_MB").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(128).clamp(16, 512);
        (mb << 20) / PAGE as u32
    })
}

/// `XCL_VRAM_COMPACT_EVERY_S` (5): the least time between two compaction passes (doubled after a
/// pass that was given up, up to a minute).
fn compact_every() -> std::time::Duration {
    static S: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_secs(*S.get_or_init(|| std::env::var("XCL_VRAM_COMPACT_EVERY_S").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(5).max(1)))
}

/// `XCL_VRAM_COMPACT_REUPLOAD` (on; `=0` off): the textures whose pages moved go up whole after the
/// move (`title_textures::upload_whole`). The copy moves the tiles' bytes as they are, which keeps
/// what the GPU samples meanwhile; an upload of XCL's still running on the old tiles during the
/// copy would be lost without it.
pub(super) fn compact_reupload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_COMPACT_REUPLOAD").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_VRAM_COMPACT_PLAN_REFS` (on; `=0` off): the compaction asks which textures may move
/// (`title_textures::movable_refs`) before it plans, for the textures on every candidate heap,
/// and plans only heaps all of whose textures may (`veto_heaps`). Off: the plan picks heaps by
/// their pages alone and `Pages::compact` drops those with a texture that may not move, as
/// before: in own21's world every pass so planned lost all its heaps that way ("its pages
/// changed", 5 passes given up, 14 MB moved over 59 governor passes). Read once.
fn compact_plan_refs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_COMPACT_PLAN_REFS").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_VRAM_COMPACT_RESOURCE_BACKOFF` (on; `=0` off): only a pass given up for want of room,
/// mover buffers or its command list (`compact_backs_off`) doubles the wait before the next; one
/// whose heaps were all kept by textures that may not move (`COMPACT_VETOED`) or with no plan
/// waits `XCL_VRAM_COMPACT_EVERY_S`: textures stop being pending or written within seconds, and
/// a doubled wait let only 3-4 passes into a minute over budget. Off: any pass given up doubles
/// it, as before. Read once.
fn compact_resource_backoff() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_COMPACT_RESOURCE_BACKOFF").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_VRAM_MOVER_HALVE` (on; `=0` off): mover buffers that could not be made are tried again at
/// half the size while that still holds the pass's pages, and later passes plan at most the size
/// made (`MOVER_TILES`). Off: the pass is given up, as before. Read once.
fn mover_halve() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_MOVER_HALVE").map_or(true, |v| v.trim() != "0"))
}

/// The most tiles a compaction pass plans to move since mover buffers of more could not be made
/// (`XCL_VRAM_MOVER_HALVE`); `u32::MAX`: no limit but `XCL_VRAM_COMPACT_MB`.
static MOVER_TILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// A compaction pass whose planned heaps were all kept by textures that may not move
/// (`veto_heaps`): not a change of their pages, and not a want of resources.
const COMPACT_VETOED: &str = "vetoed";

/// Whether a pass given up for `why` doubles the wait before the next
/// (`XCL_VRAM_COMPACT_RESOURCE_BACKOFF`): it lacked room, mover buffers or its command list,
/// which the next few seconds are unlikely to give.
fn compact_backs_off(why: &str) -> bool {
    matches!(why, "no room in the other heaps" | "no mover buffers" | "the last move still runs" | "its list did not close" | "over the movers")
}

/// Of the heaps `movable` marks, those holding a page one of whose users `may_move` refuses (a
/// texture with no reference: `title_textures::movable_refs`) are cleared: such a texture keeps
/// every heap of its pages. `heap_of`: a page's heap. Returns how many it cleared.
fn veto_heaps(movable: &mut [bool], users: &HashMap<PageKey, Vec<(usize, u32, u32)>>, heap_of: impl Fn(PageKey) -> Option<usize>, may_move: impl Fn(usize) -> bool) -> usize {
    let mut cleared = 0;
    for (key, u) in users {
        if u.iter().all(|x| may_move(x.0)) {
            continue;
        }
        if let Some(m) = heap_of(*key).and_then(|h| movable.get_mut(h)) {
            if *m {
                *m = false;
                cleared += 1;
            }
        }
    }
    cleared
}

/// The heap index of `Pages::map`'s tiles that are left as they are (a `SKIP` range).
const SKIP_TILE: Tile = (u32::MAX, 0);

/// Whether page `p` may leave its heap at `now` (`XCL_VRAM_POOL_COMPACT`): one with users only if
/// only sampled textures were bound to it (its bytes are the CPU's: no render target, UAV or depth
/// texture, so nothing compressed); an idle one – dropped, not moved – if so too, or idle long
/// enough that the governor's sweep would let it go (`IDLE_WITHDRAWN_PRESSED`).
fn page_may_move(p: &Page, now: std::time::Instant) -> bool {
    if p.users == 0 {
        sampled_only(p.kinds) || p.idle_since.is_some_and(|s| now.saturating_duration_since(s) >= IDLE_WITHDRAWN_PRESSED)
    } else {
        sampled_only(p.kinds)
    }
}

/// The overall tile of target `t` that its page `key` is: an own page by its address, an extra one
/// by its index.
fn tile_index_of(t: &Target, key: PageKey) -> Option<u32> {
    match key {
        PageKey::Own(a) => {
            let (first, own) = owned_pages(t.va, t.console_bytes, t.total as usize)?;
            let i = a.checked_sub(first)? / PAGE;
            (i < own).then_some(i as u32)
        }
        PageKey::Extra(_, i) => u32::try_from(i).ok().filter(|&i| i < t.total),
    }
}

/// Where overall tile `i` of target `t` is mapped as `Pages::map` takes it: (subresource, tile
/// from that subresource's first). A texture with lazy levels by the group the tile is in
/// (`map_levels_as`), else from subresource 0 (`Pages::bind`).
fn tile_coord(t: &Target, i: u32) -> Option<(u32, u32)> {
    match &t.levels {
        Some(l) => l.groups.iter().find(|g| g.1 <= i && i < g.1 + g.2).map(|g| (g.0, i - g.1)),
        None => (i < t.total).then_some((0, i)),
    }
}

/// Every page key target `t` holds: its own and extra pages and its level groups'.
fn target_keys(t: &Target) -> impl Iterator<Item = PageKey> + '_ {
    let own = t.used.iter().map(|&a| PageKey::Own(a)).chain(t.used_extra.iter().map(|&(va, i)| PageKey::Extra(va, i)));
    let groups = t
        .levels
        .iter()
        .flat_map(|l| l.group_tiles.iter())
        .flat_map(|(u, e)| u.iter().map(|&a| PageKey::Own(a)).chain(e.iter().map(|&(va, i)| PageKey::Extra(va, i))));
    own.chain(groups)
}

/// For each page of `targets` in a heap of `of` (`of[h]`), its users: (target, subresource, tile
/// from that subresource's first – `u32::MAX` both when not known). `page` finds a key's page.
fn page_users<'a>(
    targets: &std::collections::HashMap<usize, Target>,
    of: &[bool],
    page: impl Fn(PageKey) -> Option<&'a Page>,
) -> HashMap<PageKey, Vec<(usize, u32, u32)>> {
    let mut out: HashMap<PageKey, Vec<(usize, u32, u32)>> = HashMap::new();
    for (&res, t) in targets {
        for key in target_keys(t) {
            let Some(p) = page(key) else { continue };
            if !of.get(p.tile.0 as usize).copied().unwrap_or(false) {
                continue;
            }
            let (sub, pos) = tile_index_of(t, key).and_then(|i| tile_coord(t, i)).unwrap_or((u32::MAX, u32::MAX));
            out.entry(key).or_default().push((res, sub, pos));
        }
    }
    out
}

/// The tiles of one `Pages::map` call that moves `moves` ((tile from the subresource's first,
/// new tile)) and leaves every other tile as it is (`SKIP_TILE`): up to the last tile moved.
fn remap_tiles(moves: &[(u32, Tile)]) -> Vec<Tile> {
    let len = moves.iter().map(|m| m.0 as usize + 1).max().unwrap_or(0);
    let mut tiles = vec![SKIP_TILE; len];
    for &(pos, t) in moves {
        tiles[pos as usize] = t;
    }
    tiles
}

/// What one device's compaction did (`Pages::compact`).
#[derive(Debug, Default)]
struct Compacted {
    /// pages moved, idle pages dropped
    moved: usize,
    dropped: usize,
    /// heaps emptied and their tiles (they go back once their tiles cooled: `reclaim_empty_heaps`)
    heaps: usize,
    heap_tiles: usize,
    /// the textures whose pages moved
    textures: Vec<usize>,
}

impl Pages {
    fn page(&self, key: PageKey) -> Option<&Page> {
        match key {
            PageKey::Own(a) => self.pages.get(&a),
            PageKey::Extra(va, i) => self.extra_pages.get(&(va, i)),
        }
    }

    fn page_mut(&mut self, key: PageKey) -> Option<&mut Page> {
        match key {
            PageKey::Own(a) => self.pages.get_mut(&a),
            PageKey::Extra(va, i) => self.extra_pages.get_mut(&(va, i)),
        }
    }

    fn remove_page(&mut self, key: PageKey) -> Option<Page> {
        match key {
            PageKey::Own(a) => self.pages.remove(&a),
            PageKey::Extra(va, i) => self.extra_pages.remove(&(va, i)),
        }
    }

    /// Every page with its key.
    fn all_pages(&self) -> impl Iterator<Item = (PageKey, &Page)> + '_ {
        self.pages.iter().map(|(&a, p)| (PageKey::Own(a), p)).chain(self.extra_pages.iter().map(|(&(va, i), p)| (PageKey::Extra(va, i), p)))
    }

    /// For each pool heap, whether all of its pages may leave it at `now` (`page_may_move`), and
    /// those with users all named by the targets (a page a deferred unmap holds is not).
    fn movable_heaps(&self, of: &[bool], now: std::time::Instant) -> (Vec<bool>, HashMap<PageKey, Vec<(usize, u32, u32)>>) {
        let n = self.pool.free_by_heap.len();
        let mut movable = of.to_vec();
        movable.resize(n, false);
        for (_, p) in self.all_pages() {
            let h = p.tile.0 as usize;
            if h < n && movable[h] && !page_may_move(p, now) {
                movable[h] = false;
            }
        }
        let users = page_users(&self.targets, &movable, |k| self.page(k));
        for (key, p) in self.all_pages() {
            let h = p.tile.0 as usize;
            if h >= n || !movable[h] || p.users == 0 {
                continue;
            }
            let named = users.get(&key).map_or(0, Vec::len);
            if named != p.users as usize || users.get(&key).is_some_and(|u| u.iter().any(|x| x.1 == u32::MAX)) {
                movable[h] = false;
            }
        }
        (movable, users)
    }

    /// The compaction's candidates on this device at `now`: the tiles in use of each heap
    /// (`used_by_heap`), which of the live heaps not being emptied and at most half used have
    /// pages that may all move (`movable_heaps`), and the users of those heaps' pages. None: not
    /// one such heap.
    #[allow(clippy::type_complexity)]
    fn compaction_candidates(&self, now: std::time::Instant) -> Option<(Vec<usize>, Vec<bool>, HashMap<PageKey, Vec<(usize, u32, u32)>>)> {
        let used = self.pool.used_by_heap();
        let cand: Vec<bool> = (0..used.len())
            .map(|h| self.pool.live[h] && !self.pool.is_draining(h) && used[h] > 0 && used[h] * 2 <= self.pool.tiles_of(h))
            .collect();
        if !cand.iter().any(|&c| c) {
            return None;
        }
        let (movable, users) = self.movable_heaps(&cand, now);
        movable.iter().any(|&m| m).then_some((used, movable, users))
    }

    /// The textures on the pages of every compaction candidate (`compaction_candidates`), which
    /// `XCL_VRAM_COMPACT_PLAN_REFS` asks about before the plan. None: no candidate, or no plan of
    /// at most `budget` tiles even with every texture free to move (then none would be with fewer
    /// heaps either: nothing to ask about, and no refusal to count).
    fn compaction_textures(&self, budget: usize, now: std::time::Instant) -> Option<Vec<usize>> {
        let (used, movable, users) = self.compaction_candidates(now)?;
        if self.pool.compaction_victims(&used, &movable, budget).is_empty() {
            return None;
        }
        let mut res: Vec<usize> = users.values().flatten().map(|x| x.0).collect();
        res.sort_unstable();
        res.dedup();
        Some(res)
    }

    /// `XCL_VRAM_POOL_COMPACT`'s plan for this device at `now`: the heaps to empty
    /// (`TilePool::compaction_victims`, at most `budget` tiles moved) and the textures on their
    /// pages. A heap with a page of a texture `may_move` refuses is not one (`veto_heaps`). Err: no
    /// plan, with the heaps that refusal took when a plan would have been made without it (0:
    /// nothing to do).
    fn compaction_plan(&self, budget: usize, now: std::time::Instant, may_move: impl Fn(usize) -> bool) -> Result<(Vec<u32>, Vec<usize>), usize> {
        let Some((used, mut movable, users)) = self.compaction_candidates(now) else { return Err(0) };
        let before = movable.clone();
        let vetoed = veto_heaps(&mut movable, &users, |k| self.page(k).map(|p| p.tile.0 as usize), |r| {
            !self.upload_pins.contains_key(&r) && may_move(r)
        });
        let victims = self.pool.compaction_victims(&used, &movable, budget);
        if victims.is_empty() {
            let would = vetoed > 0 && !self.pool.compaction_victims(&used, &before, budget).is_empty();
            return Err(if would { vetoed } else { 0 });
        }
        let mut res: Vec<usize> = users
            .iter()
            .filter(|(k, _)| self.page(**k).is_some_and(|p| victims.contains(&p.tile.0)))
            .flat_map(|(_, u)| u.iter().map(|x| x.0))
            .collect();
        res.sort_unstable();
        res.dedup();
        Ok((victims, res))
    }

    /// The reserved mover buffers of `tiles` tiles each (made once, again larger when needed).
    /// Err: the HRESULT of the `CreateReservedResource` that failed (0: it gave no resource).
    unsafe fn ensure_movers(&mut self, dev: &ID3D12Device, tiles: u32) -> Result<(ID3D12Resource, ID3D12Resource), u32> {
        if let Some((a, b, n)) = &self.movers {
            if *n >= tiles {
                return Ok((a.clone(), b.clone()));
            }
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: tiles as u64 * PAGE as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        };
        let make = || {
            let mut r: Option<ID3D12Resource> = None;
            super::title_textures::own_work(|| dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)).map_err(|e| e.code().0 as u32)?;
            r.ok_or(0u32)
        };
        let (a, b) = (make()?, make()?);
        let _ = a.SetName(windows::core::w!("xcl vram compaction source"));
        let _ = b.SetName(windows::core::w!("xcl vram compaction destination"));
        self.movers = Some((a.clone(), b.clone(), tiles));
        Ok((a, b))
    }

    /// `ensure_movers` of `cap` tiles; when they cannot be made, with `XCL_VRAM_MOVER_HALVE` of half
    /// as many again while that still holds `need` (the pages of the pass), the size made then
    /// kept for later passes (`MOVER_TILES`). The first failure is logged once with its HRESULT
    /// and the device's removal reason (the call's HRESULT was dropped before, and the pass only
    /// said "no mover buffers").
    unsafe fn movers_for(&mut self, dev: &ID3D12Device, cap: u32, need: u32) -> Option<(ID3D12Resource, ID3D12Resource)> {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut tiles = cap;
        loop {
            match self.ensure_movers(dev, tiles) {
                Ok(m) => {
                    if tiles < cap && MOVER_TILES.fetch_min(tiles, std::sync::atomic::Ordering::Relaxed) > tiles {
                        crate::xlog_info!("D3D12.X: XCL_VRAM_POOL_COMPACT: mover buffers of {} MB made; passes move at most that much from now on (XCL_VRAM_MOVER_HALVE)", (tiles as usize * PAGE) >> 20);
                    }
                    return Some(m);
                }
                Err(hr) => {
                    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        let removed = dev.GetDeviceRemovedReason().err().map_or("none".to_string(), |e| format!("{:#010x}", e.code().0 as u32));
                        crate::xlog_info!(
                            "D3D12.X: XCL_VRAM_POOL_COMPACT: mover buffers of {} MB could not be made: CreateReservedResource {hr:#010x}, device removed reason {removed} (logged once)",
                            (tiles as usize * PAGE) >> 20
                        );
                    }
                    if !mover_halve() || tiles / 2 < need.max(1) {
                        return None;
                    }
                    tiles /= 2;
                }
            }
        }
    }

    /// The compaction's list, reset and open (None: its last use has not finished, or it could not
    /// be made).
    unsafe fn open_move_list(&mut self, dev: &ID3D12Device) -> Option<ID3D12GraphicsCommandList> {
        if let Some((alloc, list, value)) = &self.move_list {
            if super::real::fence_completed(&self.fence) < *value {
                return None;
            }
            alloc.Reset().ok()?;
            list.Reset(alloc, None).ok()?;
            return Some(list.clone());
        }
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).ok()?;
        self.move_list = Some((alloc, list.clone(), 0));
        Some(list)
    }

    /// Empty the heaps `victims` (`compaction_plan`): their pages with users move to free tiles of
    /// other heaps (at most `cap` of them), their idle pages go to cooling. Each victim is
    /// looked at again here – one with a page whose users changed, or a user not in `refs` (the
    /// textures `title_textures::movable_refs` gave), stays. On this device's tile-mapping queue,
    /// in order: the two mover buffers mapped onto the old and the new tiles, one copy from the
    /// first to the second, each texture's moved tiles mapped to the new ones (`SKIP` for the
    /// others), the movers mapped to NULL, the fence signalled (title queues wait for it before
    /// their next work: `before_execute`). A texture sampled meanwhile reads the same bytes from
    /// either tile. The old tiles cool (`COOL`) in their heaps, which no tile is taken from any
    /// more (`TilePool::draining`) and which go back once empty, after the queues are past the
    /// work before (`retire_heaps_and_sweep`). No heap is made: with no room, nothing moves.
    unsafe fn compact(&mut self, dev: &ID3D12Device, victims: &[u32], refs: &HashMap<usize, ID3D12Resource>, now: std::time::Instant, cap: u32) -> Result<Compacted, &'static str> {
        let n = self.pool.free_by_heap.len();
        let mut of = vec![false; n];
        for &h in victims {
            let h = h as usize;
            if h < n && self.pool.live[h] && !self.pool.is_draining(h) {
                of[h] = true;
            }
        }
        let (mut ok, users) = self.movable_heaps(&of, now);
        let changed = !(0..n).any(|h| of[h] && ok[h]);
        // (a texture with no reference – one that may not move – keeps every heap of its pages;
        // with `XCL_VRAM_COMPACT_PLAN_REFS` the plan left such heaps out already)
        veto_heaps(&mut ok, &users, |k| self.page(k).map(|p| p.tile.0 as usize), |r| {
            !self.upload_pins.contains_key(&r) && refs.contains_key(&r)
        });
        let victims: Vec<u32> = (0..n).filter(|&h| of[h] && ok[h]).map(|h| h as u32).collect();
        if victims.is_empty() {
            return Err(if changed { "its pages changed" } else { COMPACT_VETOED });
        }
        let (mut moving, mut dropping): (Vec<(PageKey, Tile)>, Vec<PageKey>) = (Vec::new(), Vec::new());
        for (key, p) in self.all_pages() {
            if !victims.contains(&p.tile.0) {
                continue;
            }
            if p.users == 0 {
                dropping.push(key);
            } else {
                moving.push((key, p.tile));
            }
        }
        if moving.len() > cap as usize {
            return Err("over the movers");
        }
        let count = moving.len() as u32;
        let mut copy = None;
        if count > 0 {
            let Some((src, dst)) = self.movers_for(dev, cap, count) else { return Err("no mover buffers") };
            let Some(list) = self.open_move_list(dev) else { return Err("the last move still runs") };
            list.CopyBufferRegion(&dst, 0, &src, 0, count as u64 * PAGE as u64);
            if list.Close().is_err() {
                return Err("its list did not close");
            }
            copy = Some((src, dst, list));
        }
        for &h in &victims {
            if let Some(d) = self.pool.draining.get_mut(h as usize) {
                *d = true;
            }
        }
        let fresh = if count > 0 {
            self.note_cool_fence(now);
            let borrow = std::mem::replace(&mut self.pool.borrow, self.pool.packed);
            let fresh = self.pool.take_batch(count as usize, None, true, now, pool_pages(), || None);
            self.pool.borrow = borrow;
            match fresh {
                Some(f) => f,
                None => {
                    for &h in &victims {
                        if let Some(d) = self.pool.draining.get_mut(h as usize) {
                            *d = false;
                        }
                    }
                    return Err("no room in the other heaps");
                }
            }
        } else {
            Vec::new()
        };
        let mut textures = Vec::new();
        if let Some((src, dst, list)) = copy {
            let old: Vec<Tile> = moving.iter().map(|m| m.1).collect();
            self.map(&src, 0, &old);
            self.map(&dst, 0, &fresh);
            let cl: ID3D12CommandList = list.cast().expect("a command list");
            super::title_textures::own_work(|| self.queue.ExecuteCommandLists(&[Some(cl)]));
            // (each texture's moved tiles, by the subresource its mapping call starts at)
            let mut by_call: std::collections::BTreeMap<(usize, u32), Vec<(u32, Tile)>> = std::collections::BTreeMap::new();
            for (k, &(key, _)) in moving.iter().enumerate() {
                for &(res, sub, pos) in users.get(&key).into_iter().flatten() {
                    by_call.entry((res, sub)).or_default().push((pos, fresh[k]));
                }
            }
            for ((res, sub), moves) in &by_call {
                let Some(r) = refs.get(res) else { continue };
                self.map(r, *sub, &remap_tiles(moves));
                textures.push(*res);
            }
            self.unmap_range(&src, 0, count);
            self.unmap_range(&dst, 0, count);
            let covering = self.covering();
            if let Some(m) = self.move_list.as_mut() {
                m.2 = covering;
            }
            for (k, &(key, old)) in moving.iter().enumerate() {
                if let Some(p) = self.page_mut(key) {
                    p.tile = fresh[k];
                }
                self.pool.push_cooling(old, now);
            }
        }
        for &key in &dropping {
            if let Some(p) = self.remove_page(key) {
                self.pool.push_cooling(p.tile, now);
            }
        }
        textures.dedup();
        Ok(Compacted {
            moved: moving.len(),
            dropped: dropping.len(),
            heaps: victims.len(),
            heap_tiles: victims.iter().map(|&h| self.pool.tiles_of(h as usize)).sum(),
            textures,
        })
    }
}

/// `XCL_VRAM_PRIORITY=2`: target-page pool heaps `(device, heap, low)` from the governor's census
/// (`vram_evict::heap_levels`): a heap whose pages in use are all held by textures no view names or
/// no bind read for long gets the LOW priority, any other its class's again. `SetResidencyPriority`
/// only for a heap whose level changes. Returns (heaps lowered, raised). One `PAGES` lock.
pub(super) fn set_heap_levels(levels: &[(usize, u32, bool)]) -> (usize, usize) {
    if priority_mode() < 2 || levels.is_empty() {
        return (0, 0);
    }
    let mut g = PAGES.lock().unwrap();
    let (mut lowered, mut raised) = (0, 0);
    for &(d, h, low) in levels {
        let Some(Some(pages)) = g.get_mut(&d) else { continue };
        let h = h as usize;
        if !pages.pool.live.get(h).copied().unwrap_or(false) || pages.pool.low.get(h).copied().unwrap_or(false) == low {
            continue;
        }
        let Some(heap) = pages.pools.get(h).cloned() else { continue };
        let raw = d as *mut c_void;
        let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { continue };
        let class = if low { Residency::Cold } else if pages.pool.heap_evictable[h] { Residency::Sampled } else { Residency::Hot };
        unsafe { set_residency(dev, &heap, class) };
        pages.pool.low[h] = low;
        if low {
            lowered += 1;
        } else {
            raised += 1;
        }
    }
    (lowered, raised)
}

/// When the next compaction pass may run, and the wait after the last (doubled after a pass given
/// up, up to a minute: with `XCL_VRAM_COMPACT_RESOURCE_BACKOFF` one given up for want of resources).
static COMPACT_NEXT: Mutex<Option<(std::time::Instant, std::time::Duration)>> = Mutex::new(None);

/// `XCL_VRAM_POOL_COMPACT` while local video memory is over the governor's line (`vram_budget`,
/// on its thread, at most every `XCL_VRAM_COMPACT_EVERY_S`): the thin target-page pool heaps whose
/// pages may all move are emptied into the fuller ones (`Pages::compact`). `PAGES` for the
/// candidates, then `TEXTURES` alone for references to the textures on their pages
/// (`movable_refs`), then `PAGES` again for the plan – with `XCL_VRAM_COMPACT_PLAN_REFS` only of
/// heaps all of whose textures got one, made again under this lock as the pages may have changed
/// meanwhile – and the move; the references are dropped after it, and the textures moved go up
/// whole (`XCL_VRAM_COMPACT_REUPLOAD`). Returns the bytes of the heaps emptied: they go back once
/// their tiles cooled, at the next reclaim (`before_execute`).
pub(super) fn compact_pressed() -> u64 {
    if !pool_compact() {
        return 0;
    }
    let now = std::time::Instant::now();
    if COMPACT_NEXT.lock().unwrap().is_some_and(|(at, _)| now < at) {
        return 0;
    }
    let cap = compact_tiles().min(MOVER_TILES.load(std::sync::atomic::Ordering::Relaxed));
    let plan_refs = compact_plan_refs();
    // (with `XCL_VRAM_COMPACT_PLAN_REFS` the textures of every candidate, the plans come later;
    // without, the plans now and their textures)
    let (any, mut keys, plans): (bool, Vec<usize>, Vec<(usize, Vec<u32>)>) = {
        let g = PAGES.lock().unwrap();
        let (mut any, mut keys, mut plans) = (false, Vec::new(), Vec::new());
        for (&d, p) in g.iter() {
            let Some(p) = p.as_ref() else { continue };
            if plan_refs {
                if let Some(r) = p.compaction_textures(cap as usize, now) {
                    any = true;
                    keys.extend(r);
                }
            } else if let Ok((v, r)) = p.compaction_plan(cap as usize, now, |_| true) {
                any = true;
                keys.extend(r);
                plans.push((d, v));
            }
        }
        (any, keys, plans)
    };
    let every = compact_every();
    if !any {
        COMPACT_TOTAL[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        *COMPACT_NEXT.lock().unwrap() = Some((now + every, every));
        return 0;
    }
    keys.sort_unstable();
    keys.dedup();
    let (got, refused) = super::title_textures::movable_refs(&keys);
    for (k, &n) in refused.iter().enumerate() {
        COMPACT_VETO[1 + k].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
    }
    let refs: HashMap<usize, ID3D12Resource> = keys.iter().zip(got).filter_map(|(&k, r)| r.map(|r| (k, r))).collect();
    let started = std::time::Instant::now();
    let mut results = Vec::new();
    let mut vetoed = 0usize;
    {
        let mut g = PAGES.lock().unwrap();
        if plan_refs {
            for (&d, p) in g.iter_mut() {
                let Some(pages) = p.as_mut() else { continue };
                let raw = d as *mut c_void;
                let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { continue };
                match pages.compaction_plan(cap as usize, now, |r| refs.contains_key(&r)) {
                    Ok((victims, _)) => results.push(unsafe { pages.compact(dev, &victims, &refs, now, cap) }),
                    Err(n) => vetoed += n,
                }
            }
        } else {
            for (d, victims) in &plans {
                let Some(Some(pages)) = g.get_mut(d) else { continue };
                let raw = *d as *mut c_void;
                let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { continue };
                results.push(unsafe { pages.compact(dev, victims, &refs, now, cap) });
            }
        }
    }
    let held = started.elapsed();
    // (outside every lock: one may be the last reference)
    drop(refs);
    let (mut moved, mut dropped, mut heaps, mut heap_tiles, mut textures, mut why) = (0, 0, 0, 0, Vec::new(), None);
    for r in results {
        match r {
            Ok(c) => {
                moved += c.moved;
                dropped += c.dropped;
                heaps += c.heaps;
                heap_tiles += c.heap_tiles;
                textures.extend(c.textures);
            }
            Err(e) => why = Some(e),
        }
    }
    if why.is_none() && vetoed > 0 {
        why = Some(COMPACT_VETOED);
    }
    let gave_up = heaps == 0;
    // (`XCL_VRAM_COMPACT_RESOURCE_BACKOFF`: a pass vetoed, or with no plan once its textures were
    // asked, waits the usual time)
    let backs_off = gave_up && why.is_some_and(|w| !compact_resource_backoff() || compact_backs_off(w));
    {
        let mut next = COMPACT_NEXT.lock().unwrap();
        let wait = if backs_off { next.map_or(every * 2, |(_, w)| (w * 2).min(std::time::Duration::from_secs(60))) } else { every };
        *next = Some((now + wait, wait));
    }
    if gave_up {
        match why {
            Some(COMPACT_VETOED) => drop(COMPACT_VETO[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed)),
            Some(_) => drop(COMPACT_TOTAL[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed)),
            None => drop(COMPACT_TOTAL[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed)),
        }
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if why.is_some() && (n < 16 || n.is_power_of_two()) {
            crate::xlog_info!(
                "D3D12.X: XCL_VRAM_POOL_COMPACT: pass given up ({}{}); textures on the candidate heaps {}, refused {}; the next {}",
                why.unwrap_or("nothing to move"),
                if vetoed > 0 { format!(": {vetoed} heaps kept by textures that may not move") } else { String::new() },
                keys.len(),
                veto_words(&refused),
                if backs_off { "after a doubled wait" } else { "after XCL_VRAM_COMPACT_EVERY_S" }
            );
        }
        return 0;
    }
    textures.sort_unstable();
    textures.dedup();
    COMPACT_TOTAL[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    COMPACT_TOTAL[1].fetch_add((moved * PAGE) as u64, std::sync::atomic::Ordering::Relaxed);
    COMPACT_TOTAL[2].fetch_add(heaps as u64, std::sync::atomic::Ordering::Relaxed);
    if compact_reupload() && !textures.is_empty() {
        super::title_textures::upload_whole(&textures);
    }
    super::vram_budget::request_reclaim();
    crate::xlog_info!(
        "D3D12.X: XCL_VRAM_POOL_COMPACT: moved {} MB of pages of {} textures and dropped {} MB of idle pages out of {heaps} thin pool heaps ({} MB, back once their tiles cooled); {} ms under the page lock{}",
        (moved * PAGE) >> 20,
        textures.len(),
        (dropped * PAGE) >> 20,
        (heap_tiles * PAGE) >> 20,
        held.as_millis(),
        why.map_or(String::new(), |w| format!("; a device's pass given up: {w}"))
    );
    (heap_tiles * PAGE) as u64
}

/// Poll a snapshot without `PAGES`; a held unmap added meanwhile has no observation and stays held.
unsafe fn held_unmap_completions(dev_key: usize) -> Vec<(ID3D12Fence, u64)> {
    let mut fences = {
        let pages = PAGES.lock().unwrap();
        pages.get(&dev_key).and_then(Option::as_ref).map(Pages::held_unmap_fences).unwrap_or_default()
    };
    fences.sort_unstable_by_key(|fence| fence.as_raw() as usize);
    fences.dedup_by_key(|fence| fence.as_raw() as usize);
    fences.into_iter().map(|fence| {
        // (XCL's own fences, without the title's hook)
        let value = super::real::fence_completed(&fence);
        (fence, value)
    }).collect()
}

/// The ranges of one UpdateTileMappings call for pool heap `heap` over a resource whose overall
/// tile i goes to `tiles[i]`: (mapped, tile offset in the heap, count) – runs of consecutive
/// tiles of the heap, and skipped runs for tiles of other heaps.
fn heap_ranges(heap: u32, tiles: &[Tile]) -> Vec<(bool, u32, u32)> {
    let mut out: Vec<(bool, u32, u32)> = Vec::new();
    for &(h, t) in tiles {
        let mine = h == heap;
        match out.last_mut() {
            Some(r) if mine && r.0 && r.1 + r.2 == t => r.2 += 1,
            Some(r) if !mine && !r.0 => r.2 += 1,
            _ => out.push((mine, if mine { t } else { 0 }, 1)),
        }
    }
    out
}

/// Like `heap_ranges`, with any trailing `SKIP` range trimmed so `UpdateTileMappings` only walks
/// up to the last tile belonging to `heap`.
fn heap_ranges_trimmed(heap: u32, tiles: &[Tile]) -> Vec<(bool, u32, u32)> {
    let mut out = heap_ranges(heap, tiles);
    while out.last().is_some_and(|r| !r.0) {
        out.pop();
    }
    out
}

/// 64 KiB page boundaries `P` with `va <= P < va + bytes`, capped at `total` tiles:
/// `(first_page, count)`. Because every `P` lies strictly inside `[va, va + bytes)`, two
/// non-overlapping ranges never share a page here even when `va` is only 4 KiB aligned.
pub(super) fn owned_pages(va: usize, console_bytes: Option<u64>, total: usize) -> Option<(usize, usize)> {
    match console_bytes {
        Some(b) => {
            let bytes = usize::try_from(b).ok()?;
            let first = va.checked_next_multiple_of(PAGE)?;
            let end = va.saturating_add(bytes);
            let n = if first < end { (end - first).div_ceil(PAGE) } else { 0 };
            Some((first, n.min(total)))
        }
        None => (va % PAGE == 0).then_some((va, total)),
    }
}

/// A reserved texture needs TILED in the format's support (`support2`) and, multisampled, a
/// tiled quality level at its sample count.
fn can_reserve(support2: i32, samples: u32, tiled_msaa_levels: u32) -> bool {
    support2 & D3D12_FORMAT_SUPPORT2_TILED.0 != 0 && (samples <= 1 || tiled_msaa_levels > 0)
}

/// Whether the device can make `desc` a reserved texture, asked before CreateReservedResource:
/// refused, it is an error in the debug layer (#940: R32G8X24_TYPELESS depth, 1 and 4 samples).
/// A query that fails says yes, and creation decides.
unsafe fn reservable(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> bool {
    let mut f = D3D12_FEATURE_DATA_FORMAT_SUPPORT { Format: desc.Format, ..Default::default() };
    if dev.CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &mut f as *mut _ as *mut c_void, std::mem::size_of_val(&f) as u32).is_err() {
        return true;
    }
    // a format without TILED is not reservable whatever the sample count's query says
    if !can_reserve(f.Support2.0, 1, 0) {
        return false;
    }
    let samples = desc.SampleDesc.Count;
    let mut m = D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS { Format: desc.Format, SampleCount: samples, Flags: D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_TILED_RESOURCE, NumQualityLevels: 0 };
    if samples > 1 && dev.CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &mut m as *mut _ as *mut c_void, std::mem::size_of_val(&m) as u32).is_err() {
        return true;
    }
    can_reserve(f.Support2.0, samples, m.NumQualityLevels)
}

/// Canonical physical-backing address for `va`: when `va` lies inside an unmapped GPU mirror view
/// of title CPU memory (`kernelx::mirrors::source`), map both views to the same backing address so
/// shared 64 KiB VRAM pages and arenas alias instead of duplicating video memory. If distinct
/// physical or committed pages are mapped directly at `va`, keep `va` unaliased (matching
/// `title_textures::mirror_source`).
pub(super) fn canonical_va(va: usize) -> usize {
    let Some(src) = crate::hle::kernelx::mirrors::source(va) else { return va };
    if crate::hle::kernelx::physical_page_at(va) {
        return va;
    }
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mapped = unsafe { VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) } != 0 && m.State == MEM_COMMIT;
    if mapped { va } else { src }
}

/// Keys of `Pages::pages` for the title's physical pages (title addresses never have bit 63).
const PHYS_KEY: usize = 1 << 63;

/// The key of the page of video memory for title page address `a`: the physical page mapped
/// there (`phys`), else the address. A retail game maps one physical page under render targets
/// at two addresses (aliasing, as on the console): keyed by address, each got video memory of
/// its own (1.85 GB more in its first 40 s) and what the GPU wrote through one never showed in
/// the other.
fn page_key(a: usize, phys: Option<usize>) -> usize {
    phys.map_or(a, |p| PHYS_KEY | p)
}

/// `XCL_VRAM_PHYS_PAGE_KEYS` (on; `=0` off): a GPU-owned texture's own pages are keyed by the
/// physical page mapped at their address (`page_key`, upstream #1182). Off: every page is keyed by
/// its address, as before. Read once.
fn phys_page_keys() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_PHYS_PAGE_KEYS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_PHYS_PAGE_KEYS={} - {}",
            on as u8,
            if on {
                "GPU-owned textures over a physical page mapped away from home share its video memory at every address"
            } else {
                "target pages keyed by title address only, as before"
            }
        );
        on
    })
}

/// The physical pages under a GPU-owned texture's owned pages (`require_aligned`), asked before
/// `PAGES` is taken; empty for others (keyed by address) and without the console size.
fn physical_pages_under(va: usize, console_bytes: Option<u64>, require_aligned: bool) -> Vec<Option<usize>> {
    if !require_aligned || !phys_page_keys() {
        return Vec::new();
    }
    match console_bytes.and_then(|b| owned_pages(va, Some(b), usize::MAX)) {
        Some((first, n)) if n > 0 => crate::hle::kernelx::mapped_physical_page_ids(first, n),
        _ => Vec::new(),
    }
}

/// A texture at `va` as a reserved resource on the title's shared 64 KiB pages
/// (`console_bytes`: its size on the console; tiles past the owned page boundaries are shared by
/// `(va, tile_index)` so repeated placements at the same address do not leak). None: it cannot be.
#[allow(clippy::too_many_arguments)]
unsafe fn place_on_pages(
    dev: &ID3D12Device,
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    require_aligned: bool,
    lazy: bool,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    let va = canonical_va(va);
    if desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        return None;
    }
    if (require_aligned || console_bytes.is_none()) && va % PAGE != 0 {
        return None;
    }
    let phys = physical_pages_under(va, console_bytes, require_aligned);
    // reserved textures have the PC's 64 KiB tiles
    let tiled = D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..*desc };
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let log = |why: &str| {
        if require_aligned && N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
            crate::xlog_info!("D3D12.X: GPU-owned texture at {va:#x} ({}x{}, format {}, {} samples) not reserved ({why}): in an arena", desc.Width, desc.Height, desc.Format.0, desc.SampleDesc.Count);
        }
    };
    let dev_key = dev.as_raw() as usize;
    let live;
    let recycle_key;
    let mut pooled = None;
    let mut spares = 0usize;
    let mut evicted = Vec::new();
    let is_reservable = {
        let mut g = PAGES.lock().unwrap();
        let pages = g.entry(dev_key).or_insert_with(|| Pages::new(dev)).as_mut()?;
        let ok = *pages.reservable_cache.entry((tiled.Format.0, tiled.SampleDesc.Count)).or_insert_with(|| reservable(dev, &tiled));
        live = pages.live;
        // (`live_reserved_for`: render targets, depth and UAV textures, those with a clear value, too)
        recycle_key = if live {
            Some(ReservedKey::from_desc_clear(&tiled, state, clear))
        } else {
            (!require_aligned && clear.is_null() && tiled.Flags.0 == 0 && reserved_pool_enabled()).then(|| ReservedKey::from_desc(&tiled, state))
        };
        if ok {
            if let Some(key) = recycle_key {
                if live && pending_recycles() {
                    pages.mark_pending_recycles();
                    let before = pages.pending_recycles.len();
                    evicted = promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, pages.fence.GetCompletedValue());
                    PENDING_RECYCLES.fetch_sub(before - pages.pending_recycles.len(), std::sync::atomic::Ordering::Release);
                }
                pooled = pages.reserved_pool.take(&key);
                if live {
                    spares = pages.reserve_spares(key, reserved_spares());
                }
            }
        }
        ok
    };
    release_evicted(evicted);
    // (given back on every way out of here but `make_spares`)
    let mut reservation = SpareReservation { dev_key, key: recycle_key, n: spares };
    if !is_reservable {
        log("no tiled support for its format or sample count");
        return None;
    }
    let (hr, cached_total) = if let Some((pooled_raw, cached_total)) = pooled {
        type QiFn = unsafe extern "system" fn(*mut c_void, *const windows_sys::core::GUID, *mut *mut c_void) -> HRESULT;
        type RelFn = unsafe extern "system" fn(*mut c_void) -> u32;
        let qi: QiFn = std::mem::transmute(super::real::orig_fn(pooled_raw as *mut c_void, 0));
        let rel: RelFn = std::mem::transmute(super::real::orig_fn(pooled_raw as *mut c_void, 2));
        let hr = qi(pooled_raw as *mut c_void, riid, ppv);
        rel(pooled_raw as *mut c_void);
        if hr >= 0 && !(*ppv).is_null() {
            super::real::note_reserved(hr, ppv);
            static REUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let h = REUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if h.is_power_of_two() && h >= 16 {
                crate::xlog_info!("D3D12.X: reserved texture pool: {h} reused (skipped CreateReservedResource)");
            }
            (hr, Some(cached_total))
        } else {
            let hr = super::real::dev_create_reserved_resource(this, &tiled as *const _ as usize, state as usize, clear as usize, riid, ppv);
            if hr < 0 || (*ppv).is_null() {
                log(&format!("{hr:#x}"));
                return None;
            }
            (hr, None)
        }
    } else {
        // CreateReservedResource and GetResourceTiling do not touch `PAGES`; keep them outside the
        // lock so concurrent streaming threads, `before_execute`, and `page_bytes` do not serialize.
        let hr = super::real::dev_create_reserved_resource(this, &tiled as *const _ as usize, state as usize, clear as usize, riid, ppv);
        if hr < 0 || (*ppv).is_null() {
            log(&format!("{hr:#x}"));
            return None;
        }
        (hr, None)
    };
    let raw = *ppv;
    let res = ID3D12Resource::from_raw_borrowed(&raw)?;
    let mut total = 0u32;
    let levels = if lazy {
        let (levels, n) = level_tiling(dev, res, desc.MipLevels as u32);
        total = n;
        levels.filter(|_| total > 0 && owned_pages(va, console_bytes, total as usize).is_some())
    } else if let Some(n) = cached_total {
        total = n;
        None
    } else {
        dev.GetResourceTiling(res, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
        None
    };
    let texels = (!require_aligned && super::memory_report::enabled()).then(|| TexelMeta::from_desc(desc, levels.is_none()));
    // (no live one in the pool: wait until its VA has page-table entries, before the pages know
    // it. A texture with lazy levels queues no mapping here, so that Signal is all that tells;
    // when none can be queued the placement fails as a failed creation does: nothing is mapped
    // or noted yet, and the spare reservation goes back with `reservation`.)
    if cached_total.is_none() && live && wait_new_placement(dev_key) == NewWait::Failed {
        crate::xlog_warn!("D3D12.X: texture at {va:#x}: no Signal of the mapping queue after its new reserved texture - not placed on pages");
        drop(windows::core::IUnknown::from_raw(raw));
        *ppv = std::ptr::null_mut();
        return None;
    }
    let bound = {
        let mut g = PAGES.lock().unwrap();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            if levels.is_some() {
                // nothing mapped yet: a level gets its pages with its first texels (`map_levels`)
                LEVEL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                LEVEL_STATS[1].fetch_add(total as u64, std::sync::atomic::Ordering::Relaxed);
                record_texel_insert(&texels);
                pages.targets.insert(raw as usize, Target { va, console_bytes, total, mapped: true, mapping_mark: 0, used: Vec::new(), used_extra: Vec::new(), levels, texels, recycle: recycle_key, desc: super::placements::Desc::of(desc), why_all: 0, gpu_owned: require_aligned });
                true
            } else if let Some((used, used_extra)) = pages.bind(dev, res, va, console_bytes, total, sampled_class(desc.Flags.0 as u32), 1 << page_kind(desc.Flags.0, false), &phys) {
                record_texel_insert(&texels);
                let why_all = all_pages_why(desc, lazy, require_aligned);
                let mapping_mark = pages.covering();
                pages.targets.insert(raw as usize, Target { va, console_bytes, total, mapped: true, mapping_mark, used, used_extra, levels: None, texels, recycle: recycle_key, desc: super::placements::Desc::of(desc), why_all, gpu_owned: require_aligned });
                true
            } else {
                false
            }
        } else {
            false
        }
    };
    if !bound {
        drop(windows::core::IUnknown::from_raw(raw));
        *ppv = std::ptr::null_mut();
        return None;
    }
    PLACED_TEXTURES.lock().unwrap().get_or_insert_with(HashSet::new).insert(raw as usize);
    let (first, own) = owned_pages(va, console_bytes, total as usize).unwrap_or((va, 0));
    let kind = if gpu_owned(desc.Flags.0 as u32) { super::placements::Kind::Target } else { super::placements::Kind::Sampled };
    // (the older targets it supersedes leave the shared pages once the work before is done)
    for r in super::placements::placed(raw as usize, va, (first, first + own * PAGE), super::placements::Backing::Pages(dev_key), kind, desc) {
        super::late_release::hold_unmap(r);
    }
    if let (true, Some(key)) = (live, recycle_key) {
        note_live_stats(cached_total.is_some());
        make_spares(dev, this, &tiled, state, clear, key, reservation.take());
    }
    Some(hr)
}

/// Hold a superseded texture's mapping until work submitted before this call has finished.
/// Polling completion on the CPU avoids a dependency from the mapping queue back to a title queue,
/// which may itself already be waiting for later mapping work.
pub(super) unsafe fn unmap_superseded(res: &ID3D12Resource) {
    drop(unmap_placed(res, true));
}

/// `unmap_superseded` for a target superseded by a newer placement over other pages of it
/// (`placements`): its pages no other texture uses stay for `IDLE` with what they hold, as a
/// released target's do – the title may use it again, and it then gets them back.
///
/// Returns the references of the held unmaps completed now (`unmap_placed`): the caller holds
/// `placements`' registry, and drops them only after it lets it go.
#[must_use = "drop the completed unmaps' references only after the caller's locks are released"]
pub(super) unsafe fn unmap_superseded_target(res: &ID3D12Resource) -> Vec<ID3D12Resource> {
    unmap_placed(res, false)
}

/// `unmap_superseded_target` for a target withdrawn because the title unmapped all its pages
/// (`placements::title_pages_changed`): its pages no other texture uses wait `IDLE_WITHDRAWN`
/// with what they hold, for the title mapping the same physical pages back under it.
///
/// Returns the completed unmaps' references, as `unmap_superseded_target` does.
#[must_use = "drop the completed unmaps' references only after the caller's locks are released"]
pub(super) unsafe fn unmap_withdrawn_target(res: &ID3D12Resource) -> Vec<ID3D12Resource> {
    unmap_placed(res, GiveBack::IdleWithdrawn)
}

/// `unmap_withdrawn_target` for a sampled texture withdrawn because the title unmapped its memory
/// (`placements::withdraw_sampled_now`): its pages no other texture uses go to cooling at once –
/// it goes up whole when it comes back (`title_textures::upload_whole`), so what they hold is not
/// kept for it.
///
/// Returns the completed unmaps' references, as `unmap_superseded_target` does.
#[must_use = "drop the completed unmaps' references only after the caller's locks are released"]
pub(super) unsafe fn unmap_withdrawn_sampled(res: &ID3D12Resource) -> Vec<ID3D12Resource> {
    unmap_placed(res, GiveBack::Cool)
}

/// Holds `res`'s unmap behind the work submitted before, and submits the held unmaps of its
/// device that completed. Returns their resource references, for the caller to drop with no
/// lock held: one may be the title's last reference to a target it already released, and its
/// release (`real::res_release` -> `forget_for_recycle` -> `placements::released`) takes
/// `placements`' registry, which `placements::unmap_if_superseded` holds around this call.
#[must_use = "drop the completed unmaps' references only after the caller's locks are released"]
unsafe fn unmap_placed(res: &ID3D12Resource, give: impl Into<GiveBack>) -> Vec<ID3D12Resource> {
    let give = give.into();
    let mut dev: Option<ID3D12Device> = None;
    if res.GetDevice(&mut dev).is_err() {
        return Vec::new();
    }
    let Some(dev) = dev else { return Vec::new() };
    let dev_key = dev.as_raw() as usize;
    let observed = held_unmap_completions(dev_key);
    let mut completion = super::present::queue_completion_snapshot();
    completion.active.extend(super::title_textures::upload_queues());
    let key = res.as_raw() as usize;
    let (done, signals) = {
        let mut g = PAGES.lock().unwrap();
        let Some(Some(pages)) = g.get_mut(&dev_key) else { return Vec::new() };
        if !pages.targets.get(&key).is_some_and(|target| target.mapped) {
            return Vec::new();
        }
        let Some((marks, signals)) = pages.mark_unmap(&dev, &completion.active, &completion.retiring, completion.blocked) else {
            crate::xlog_warn!("D3D12.X: could not guard a superseded texture unmap; keeping its mapping");
            return Vec::new();
        };
        let Some(target) = pages.targets.get_mut(&key) else { return Vec::new() };
        let held = HeldUnmap {
            res: res.clone(),
            total: target.total,
            used: std::mem::take(&mut target.used),
            used_extra: std::mem::take(&mut target.used_extra),
            level_tiles: take_level_tiles(target.levels.as_mut()),
            marks,
            give,
        };
        target.mapped = false;
        pages.held_unmaps.push(held);
        let done = pages.release_held_unmaps(std::time::Instant::now(), |fence| {
            observed_completion(&observed, fence, |known, current| known.as_raw() == current.as_raw())
        });
        (done, signals)
    };
    for (queue, fence, value) in signals {
        if super::real::native_queue_signal(&queue, &fence, value).is_err() {
            crate::xlog_warn!("D3D12.X: could not signal a superseded texture unmap marker; keeping its mapping");
        }
    }
    done
}

/// The title mapped or unmapped physical pages (`kernelx`): `(lo, hi, unmapped)` in the order it
/// did. GPU-owned targets with all their own pages unmapped leave the shared pages, and come back
/// with a page mapped under them (`placements::title_pages_changed`, `XCL_VRAM_WITHDRAW_UNMAPPED`).
/// Called with no lock of the kernel's held.
pub fn title_pages_changed(events: &[(usize, usize, bool)]) {
    super::placements::title_pages_changed(events);
}

/// Whether `title_pages_changed` wants the title's physical-page calls (not with
/// `XCL_VRAM_WITHDRAW_UNMAPPED=0`: the kernel then makes no list of them).
pub fn title_pages_watched() -> bool {
    super::placements::withdraw_unmapped()
}

/// Re-map a previously unmapped placed texture when the newer placement shadowing it is released.
pub(super) unsafe fn remap_if_unmapped(res: &ID3D12Resource) -> bool {
    let mut dev: Option<ID3D12Device> = None;
    if res.GetDevice(&mut dev).is_err() {
        return false;
    }
    let Some(dev) = dev else { return false };
    let key = res.as_raw() as usize;
    let target = |g: &mut std::sync::MutexGuard<'_, std::collections::BTreeMap<usize, Option<Pages>>>| {
        let Some(Some(pages)) = g.get_mut(&(dev.as_raw() as usize)) else { return None };
        pages.targets.get(&key).map(|t| (t.va, t.console_bytes, t.total, t.mapped, t.gpu_owned, t.desc.flags))
    };
    // (the physical pages are asked without `PAGES` held)
    let Some((va, console_bytes, _, mapped, gpu_owned, _)) = target(&mut PAGES.lock().unwrap()) else { return false };
    if mapped {
        return true;
    }
    let phys = physical_pages_under(va, console_bytes, gpu_owned);
    let mut g = PAGES.lock().unwrap();
    let Some((va, console_bytes, total, mapped, _, flags)) = target(&mut g) else { return false };
    if mapped {
        return true;
    }
    let Some(Some(pages)) = g.get_mut(&(dev.as_raw() as usize)) else { return false };
    // A deferred unmap never changed the resource's tiles. Cancel it and restore their ownership.
    if let Some(index) = pages.held_unmaps.iter().position(|held| held.res.as_raw() as usize == key) {
        let held = pages.held_unmaps.swap_remove(index);
        if let Some(target) = pages.targets.get_mut(&key) {
            target.used = held.used;
            target.used_extra = held.used_extra;
            if let Some(levels) = target.levels.as_mut().filter(|levels| levels.group_tiles.len() == held.level_tiles.len()) {
                levels.group_tiles = held.level_tiles;
            } else {
                for (used, used_extra) in held.level_tiles {
                    target.used.extend(used);
                    target.used_extra.extend(used_extra);
                }
            }
            target.mapped = true;
        }
        drop(g);
        drop(held.res);
        return true;
    }
    // (lazy levels: they get their pages again with their next texels)
    if let Some(t) = pages.targets.get_mut(&key).filter(|t| t.levels.is_some()) {
        t.mapped = true;
        return true;
    }
    let Some((used, used_extra)) = pages.bind(&dev, res, va, console_bytes, total, sampled_class(flags as u32), 1 << page_kind(flags, false), &phys) else {
        return false;
    };
    if let Some(t) = pages.targets.get_mut(&key) {
        t.used = used;
        t.used_extra = used_extra;
        t.mapped = true;
        if let Some(tm) = t.texels.as_mut() {
            if tm.resident_texels == 0 && tm.total_texels > 0 {
                tm.resident_texels = tm.total_texels;
                TEXEL_STATS[3].fetch_add(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    true
}

/// A resource released: its pages are no longer its.
fn forget_pages(resource: usize, held: bool) -> Option<RecycleInfo> {
    let mut g = PAGES.lock().unwrap();
    let now = std::time::Instant::now();
    for (&dev_key, slot) in g.iter_mut() {
        let Some(pages) = slot.as_mut() else { continue };
        let Some(mut t) = pages.targets.remove(&resource) else { continue };
        if let Some(l) = &t.levels {
            LEVEL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            LEVEL_STATS[1].fetch_sub(t.total as u64, std::sync::atomic::Ordering::Relaxed);
            LEVEL_STATS[2].fetch_sub(l.mapped_tiles(), std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(tm) = &t.texels {
            TEXEL_STATS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            if tm.srv_sampled_texels != 0 {
                TEXEL_STATS[1].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                TEXEL_STATS[4].fetch_sub(tm.srv_sampled_texels, std::sync::atomic::Ordering::Relaxed);
            }
            if tm.total_texels > 0 {
                TEXEL_STATS[2].fetch_sub(tm.total_texels, std::sync::atomic::Ordering::Relaxed);
            }
            if tm.resident_texels > 0 {
                TEXEL_STATS[3].fetch_sub(tm.resident_texels, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if t.mapped {
            pages.release_tiles(t.used, t.used_extra, now, false);
            for (used, used_extra) in take_level_tiles(t.levels.as_mut()) {
                pages.release_tiles(used, used_extra, now, false);
            }
        }
        // (`XCL_HEAP_RELEASE_GATE`: it maps its tiles until it is destroyed – now when not held,
        // else when `late_release` lets it go or recycles it)
        if pages.ledger.maps(resource) {
            if held {
                LEDGER_HELD.lock().unwrap().get_or_insert_with(HashSet::new).insert(resource);
            } else {
                let value = pages.covering();
                pages.ledger.forget(resource, value);
            }
        }
        return (held && reserved_pool_enabled())
            .then(|| t.recycle.map(|key| RecycleInfo { dev_key, key, total: t.total, was_mapped: t.mapped }))
            .flatten();
    }
    None
}

/// Reclaimed heaps waiting for `unmap_mark` (if any) and every live queue's fence mark on one device.
struct RetiringBatch<H, F> { heaps: Vec<H>, unmap_mark: Option<(F, u64)>, marks: Vec<(F, u64)> }

/// Per-device multi-queue retirement state (`H` = heap, `F` = fence; pure-CPU types in tests).
struct RetireQueue<H, F> { fences: std::collections::HashMap<usize, (F, u64)>, batches: Vec<RetiringBatch<H, F>> }

impl<H, F: Clone> RetireQueue<H, F> {
    fn new() -> Self { Self { fences: std::collections::HashMap::new(), batches: Vec::new() } }

    /// Seal `heaps` behind `unmap_mark` and one fence signal per queue (signaled BEFORE queueing).
    /// Returns `heaps` immediately when zero marks were signaled and `unmap_mark` is `None`.
    fn retire_with<Q>(&mut self, heaps: Vec<H>, unmap_mark: Option<(F, u64)>, queues: &[(usize, Q)], mut make_fence: impl FnMut() -> Option<F>, mut signal: impl FnMut(&Q, &F, u64) -> bool) -> Vec<H> {
        if heaps.is_empty() { return Vec::new(); }
        let mut marks = Vec::with_capacity(queues.len());
        for (k, q) in queues {
            let (f, v) = match self.fences.entry(*k) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => { let Some(f) = make_fence() else { continue }; e.insert((f, 0)) }
            };
            if signal(q, f, *v + 1) { *v += 1; marks.push((f.clone(), *v)); }
        }
        if marks.is_empty() && unmap_mark.is_none() { return heaps; }
        self.batches.push(RetiringBatch { heaps, unmap_mark, marks });
        Vec::new()
    }

    /// Strong owners of every fence whose completion can change a sweep decision. The caller
    /// polls them after dropping the retirement-state lock, then rechecks the current batches.
    fn completion_fences(&self) -> Vec<F> {
        let mut fences: Vec<_> = self.fences.values().map(|(fence, _)| fence.clone()).collect();
        for batch in &self.batches {
            fences.extend(batch.unmap_mark.as_ref().map(|(fence, _)| fence.clone()));
            fences.extend(batch.marks.iter().map(|(fence, _)| fence.clone()));
        }
        fences
    }

    /// Reap completed batches and prune dead-queue fences once completed; caller drops outside locks.
    fn sweep_with(&mut self, live_queues: &HashSet<usize>, mut completed: impl FnMut(&F) -> u64) -> (Vec<RetiringBatch<H, F>>, Vec<F>) {
        let (mut done, mut kept) = (Vec::new(), Vec::new());
        for b in std::mem::take(&mut self.batches) {
            if b.unmap_mark.as_ref().is_none_or(|(f, v)| completed(f) >= *v) && b.marks.iter().all(|(f, v)| completed(f) >= *v) { done.push(b); } else { kept.push(b); }
        }
        self.batches = kept;
        let stale: Vec<usize> = self.fences.iter().filter(|(k, (f, v))| !live_queues.contains(k) && completed(f) >= *v).map(|(&k, _)| k).collect();
        let pruned = stale.into_iter().filter_map(|k| self.fences.remove(&k).map(|(f, _)| f)).collect();
        (done, pruned)
    }

    /// In-flight batches own their marks; only the address-keyed reusable fence is removed.
    fn forget_queue(&mut self, queue: usize) -> Option<F> {
        self.fences.remove(&queue).map(|(fence, _)| fence)
    }
}

fn observed_completion<F>(observed: &[(F, u64)], fence: &F, mut same: impl FnMut(&F, &F) -> bool) -> u64 {
    observed.iter().find_map(|(known, value)| same(known, fence).then_some(*value)).unwrap_or(0)
}

unsafe impl Send for RetireQueue<ID3D12Heap, ID3D12Fence> {}

type DeviceRetire = std::sync::Arc<Mutex<RetireQueue<ID3D12Heap, ID3D12Fence>>>;

/// Per-device retirement states. The registry is held only while acquiring a strong state lease;
/// fence creation, queue signaling, polling, and COM destruction never hold it.
static RETIRE: Mutex<Option<std::collections::HashMap<usize, DeviceRetire>>> = Mutex::new(None);
static RETIRING_BATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// bytes of the heaps in `RETIRING_BATCHES` (reclaimed pool heaps and arenas waiting for the
/// queues), for `memory_report`
static RETIRING_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The bytes of the reclaimed heaps still waiting for the queues before they go.
pub(super) fn retiring_bytes() -> u64 {
    RETIRING_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The bytes of `heaps`.
unsafe fn heaps_bytes(heaps: &[ID3D12Heap]) -> u64 {
    heaps.iter().map(|h| h.GetDesc().SizeInBytes).sum()
}

fn device_retire_state(dev_key: usize) -> DeviceRetire {
    RETIRE
        .lock()
        .unwrap()
        .get_or_insert_with(std::collections::HashMap::new)
        .entry(dev_key)
        .or_insert_with(|| std::sync::Arc::new(Mutex::new(RetireQueue::new())))
        .clone()
}

/// Remove raw queue-address state before a retired queue's final owner can be released. Fence and
/// cached device objects are extracted from their locks and dropped afterward; batches keep clones.
pub(super) fn forget_queue(id: super::present::QueueId) {
    let queue = id.raw();
    let page_fences = {
        let mut pages = PAGES.lock().unwrap();
        pages.values_mut().flatten().filter_map(|pages| {
            pages.waited.remove(&queue);
            pages.unmap_fences.remove(&queue)
        }).collect::<Vec<_>>()
    };
    let wait_gate = remove_wait_gate(wait_gates(), queue);
    let states: Vec<_> = RETIRE.lock().unwrap().as_ref().into_iter().flat_map(|devices| devices.values().cloned()).collect();
    let gone: Vec<_> = states
        .iter()
        .filter_map(|state| state.lock().unwrap().forget_queue(queue))
        .collect();
    drop((page_fences, gone, wait_gate));
}

/// Collect all known live command queues belonging to `dev_key` (deduplicated by raw ptr).
unsafe fn collect_device_queues(dev_key: usize, extra: Option<&ID3D12CommandQueue>) -> Vec<(usize, ID3D12CommandQueue)> {
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    let mut add = |q: ID3D12CommandQueue| {
        let key = q.as_raw() as usize;
        let mut q_dev: Option<ID3D12Device> = None;
        if seen.insert(key) && q.GetDevice(&mut q_dev).is_ok() && q_dev.is_some_and(|d| d.as_raw() as usize == dev_key) {
            out.push((key, q));
        }
    };
    for q in super::present::active_queues_held() {
        add(q);
    }
    for q in extra.into_iter().cloned().chain(super::title_textures::upload_queues()).chain(super::sparse::queue()) {
        add(q);
    }
    out
}

/// Retire `newly_reclaimed` across all live queues on `dev_key`, sweep completed batches, and prune
/// dead-queue fences; drops every finished `ID3D12Fence` outside all locks. The finished heaps
/// go as a resource the title released does (`late_release::hold_heap`), outside all locks too:
/// a texture the title released may still map pages of one, and is held there until the work
/// queued before its release is done – a heap gone under that work is a page fault of the GPU.
unsafe fn retire_heaps_and_sweep(dev: &ID3D12Device, dev_key: usize, newly_reclaimed: Vec<ID3D12Heap>, unmap_mark: Option<(ID3D12Fence, u64)>, extra_queue: Option<&ID3D12CommandQueue>) {
    let queues = collect_device_queues(dev_key, extra_queue);
    let live_keys: HashSet<usize> = queues.iter().map(|&(k, _)| k).collect();
    let state = if newly_reclaimed.is_empty() {
        let registry = RETIRE.lock().unwrap();
        let Some(state) = registry.as_ref().and_then(|map| map.get(&dev_key)).cloned() else { return };
        state
    } else {
        device_retire_state(dev_key)
    };
    let reclaimed_bytes = heaps_bytes(&newly_reclaimed);
    let (immediate, mut probes) = {
        let mut rq = state.lock().unwrap();
        let before = rq.batches.len();
        let immediate = rq.retire_with(newly_reclaimed, unmap_mark, &queues, || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(), |q, f, v| super::real::native_queue_signal(q, f, v).is_ok());
        RETIRING_BATCHES.fetch_add(rq.batches.len() - before, std::sync::atomic::Ordering::AcqRel);
        (immediate, rq.completion_fences())
    };
    RETIRING_BYTES.fetch_add(reclaimed_bytes.saturating_sub(heaps_bytes(&immediate)), std::sync::atomic::Ordering::Relaxed);
    // Deduplication and every COM call/drop happen without RETIRE held. The strong snapshots keep
    // raw addresses from being reused while results are identified by their exact fence object.
    probes.sort_unstable_by_key(|fence| fence.as_raw() as usize);
    probes.dedup_by_key(|fence| fence.as_raw() as usize);
    let observed: Vec<_> = probes.into_iter().map(|fence| {
        // (XCL's own fences, without the title's hook)
        let completed = super::real::fence_completed(&fence);
        (fence, completed)
    }).collect();
    let (done, pruned) = {
        let mut rq = state.lock().unwrap();
        rq.sweep_with(&live_keys, |fence| {
            observed_completion(&observed, fence, |known, current| known.as_raw() == current.as_raw())
        })
    };
    RETIRING_BATCHES.fetch_sub(done.len(), std::sync::atomic::Ordering::AcqRel);
    let done_bytes: u64 = done.iter().map(|b| heaps_bytes(&b.heaps)).sum();
    let _ = RETIRING_BYTES.fetch_update(std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed, |v| Some(v.saturating_sub(done_bytes)));
    // (the finished heaps go as a resource the title released does: a texture the title released
    // may still map pages of one until the work queued before its release is done)
    for heap in immediate.into_iter().chain(done.into_iter().flat_map(|b| b.heaps)) {
        super::late_release::hold_heap(heap);
    }
    drop((pruned, observed));
}

/// Before GPU work on `queue`: have it wait for every tile mapping made so far on its device,
/// release any previously retired heaps whose GPU fences have completed, and periodically (once
/// per second per device) retire completely empty 64 MiB VRAM pool heaps and idle arenas behind
/// per-queue GPU fence signals across all live queues on the device.
///
/// False if a covering Signal or the consumer queue’s Wait could not be queued.
pub(super) unsafe fn before_execute(queue: &ID3D12CommandQueue) -> bool {
    let measure = before_execute_timing_active();
    let mut measured = BeforeExecuteTiming { calls: measure as usize, ..Default::default() };
    let gate_started = measure.then(std::time::Instant::now);
    let queue_key = queue.as_raw() as usize;
    let wait_gate = wait_gates().lock().unwrap().entry(queue_key).or_default().clone();
    let _queue_serial = wait_gate.serial.lock().unwrap();
    if let Some(started) = gate_started {
        measured.gate_wait = started.elapsed();
    }
    if measure {
        let cached = wait_gate.device.get().is_some();
        measured.device_cache_hits = cached as usize;
        measured.device_queries = (!cached) as usize;
    }
    let device_started = measure.then(std::time::Instant::now);
    let dev = wait_gate.cached_or_try_device(|| {
        let mut dev: Option<ID3D12Device> = None;
        queue.GetDevice(&mut dev).ok()?;
        dev
    });
    let Some(dev) = dev else {
        if let Some(started) = device_started {
            measured.device = started.elapsed();
        }
        if measure {
            record_before_execute_timing(measured);
        }
        return true;
    };
    if let Some(started) = device_started {
        measured.device = started.elapsed();
    }
    // The cached device lives in the gate's Arc. Release the lookup lock before
    // taking the queue's native submission turn to publish the mapping wait.
    drop(_queue_serial);
    let dev_key = dev.as_raw() as usize;
    let now = std::time::Instant::now();
    let poll_started = measure.then(std::time::Instant::now);
    let unmap_completions = held_unmap_completions(dev_key);
    if let Some(started) = poll_started {
        measured.unmap_poll = started.elapsed();
    }
    let mut newly_reclaimed = Vec::new();
    let mut do_reclaim = false;
    let mut unmap_mark: Option<(ID3D12Fence, u64)> = None;
    let mut completed_unmaps = Vec::new();
    let mut wait = None;
    let mut unmarked = false;
    let state_started = measure.then(std::time::Instant::now);
    {
        let mut g = PAGES.lock().unwrap();
        if let Some(Some(pages)) = g.get_mut(&dev_key) {
            completed_unmaps = pages.release_held_unmaps(now, |fence| {
                observed_completion(&unmap_completions, fence, |known, current| known.as_raw() == current.as_raw())
            });
            match pages.mark() {
                Some(value) => {
                    if needs_page_wait(&pages.waited, queue_key, value) {
                        wait = Some((pages.fence.clone(), value));
                    }
                }
                None => unmarked = true,
            }
            if !unmarked && (now.duration_since(pages.last_reclaim) >= std::time::Duration::from_secs(1) || super::vram_budget::take_reclaim_now()) {
                pages.last_reclaim = now;
                do_reclaim = true;
                newly_reclaimed = pages.sweep_and_reclaim(now);
                if !newly_reclaimed.is_empty() {
                    unmap_mark = Some((pages.fence.clone(), pages.covering()));
                }
            }
        }
    }
    if let Some(started) = state_started {
        measured.state = started.elapsed();
        measured.mapping_waits = wait.is_some() as usize;
        measured.reclaim_passes = do_reclaim as usize;
    }
    let queue_wait_started = measure.then(std::time::Instant::now);
    let wait_failed = wait.is_some_and(|(fence, value)| {
        !send_page_wait(queue, dev_key, &fence, value, "texture page mappings")
    });
    if let Some(started) = queue_wait_started {
        measured.queue_wait = started.elapsed();
    }
    let retirement_started = measure.then(std::time::Instant::now);
    if do_reclaim {
        newly_reclaimed.extend(ARENAS.lock().unwrap().sweep_dropped_for(dev_key, now));
    }
    let retire = do_reclaim || !newly_reclaimed.is_empty() || RETIRING_BATCHES.load(std::sync::atomic::Ordering::Acquire) > 0;
    if retire {
        retire_heaps_and_sweep(dev, dev_key, newly_reclaimed, unmap_mark, Some(queue));
    }
    drop(completed_unmaps);
    if let Some(started) = retirement_started {
        measured.retirement = started.elapsed();
        measured.retirement_passes = retire as usize;
    }
    if measure {
        record_before_execute_timing(measured);
    }
    !unmarked && !wait_failed
}

#[cfg(test)]
pub(super) static VRAM_TEST_LOCK: Mutex<()> = Mutex::new(());

/// A tile mapping on `dev`'s page queue, as `map` leaves it (the fence advanced and signalled
/// there): the value a queue must wait for before work that uses the pages. None: no pages on
/// this device (no tiled resources).
#[cfg(test)]
pub(super) unsafe fn note_mapping_for_test(dev: &ID3D12Device) -> Option<u64> {
    let mut g = PAGES.lock().unwrap();
    let pages = g.entry(dev.as_raw() as usize).or_insert_with(|| Pages::new(dev)).as_mut()?;
    pages.signal_now()
}

#[cfg(test)]
thread_local! {
    /// `signal_now` fails this many times on this thread (tests of a failed Signal)
    static FAIL_MAPPING_WAIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static FAIL_SIGNALS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The page mapping value of `dev` now: every mapping and unmapping on the device raises it.
#[cfg(test)]
pub(super) fn mapping_value_for_test(dev: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).map_or(0, |p| p.value)
}

/// The page mapping value `queue` was last made to wait for on `dev` (`before_execute`).
#[cfg(test)]
pub(super) fn waited_for_test(dev: usize, queue: usize) -> u64 {
    let g = PAGES.lock().unwrap();
    g.get(&dev).and_then(|p| p.as_ref()).and_then(|p| p.waited.get(&queue).copied()).unwrap_or(0)
}

/// Tile identities of one mapped resource: title pages, then extra pages.
/// A device-wide byte count also falls when unrelated idle pages are swept.
#[cfg(test)]
fn target_page_keys(target: &Target) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut used = target.used.clone();
    let mut extra = target.used_extra.clone();
    if let Some(levels) = &target.levels {
        for (level_used, level_extra) in &levels.group_tiles {
            used.extend(level_used);
            extra.extend(level_extra);
        }
    }
    (used, extra)
}

#[cfg(test)]
fn target_tiles(pages: &Pages, target: &Target) -> Option<(Vec<Tile>, Vec<Tile>)> {
    let (used, extra) = target_page_keys(target);
    let used = used
        .iter()
        .map(|key| pages.pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    let extra = extra
        .iter()
        .map(|key| pages.extra_pages.get(key).map(|page| page.tile))
        .collect::<Option<Vec<_>>>()?;
    (used.len() + extra.len() == target.total as usize).then_some((used, extra))
}

#[cfg(test)]
pub(super) fn mapped_tiles_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped {
        return None;
    }
    target_tiles(p, target)
}

pub(super) fn page_bytes_for(device: usize) -> (usize, usize) {
    let g = PAGES.lock().unwrap();
    let Some(Some(p)) = g.get(&device) else { return (0, 0) };
    let pages = p.pages.len().saturating_add(p.extra_pages.len()).saturating_mul(PAGE);
    let pools = p.pool.live_tiles().saturating_mul(PAGE);
    (pages, pools)
}

/// The textures on `device`'s target pages (reserved resources, each with the driver's data of
/// its own), for `memory_report`.
pub(super) fn reserved_textures_for(device: usize) -> usize {
    let g = PAGES.lock().unwrap();
    g.get(&device).and_then(Option::as_ref).map_or(0, |p| p.targets.len())
}

/// A texture on the target pages as the governor's census sees it (`census_look`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Seen {
    pub dev: usize,
    pub res: usize,
    /// sampled, its levels with pages of their own one by one (`Levels`): taken off the shared
    /// pages, its groups read zeros until its next upload maps them – never another texture's
    /// bytes (`remap_if_unmapped`)
    pub by_level: bool,
    /// on the shared pages (not superseded or withdrawn)
    pub mapped: bool,
    /// its pages no other texture uses (what taking it off would give back)
    pub unique: u32,
    /// all its pages (a shared page counts for each texture on it, as `page_split` counts)
    pub counted: u32,
    /// (pool heap, its unique pages in it)
    pub heaps: Vec<(u32, u32)>,
}

/// The textures on the target pages, by (device, texture): one `PAGES` lock, keys only.
pub(super) fn census_keys() -> Vec<(usize, usize)> {
    let g = PAGES.lock().unwrap();
    g.iter().filter_map(|(&d, p)| p.as_ref().map(|p| (d, p))).flat_map(|(d, p)| p.targets.keys().map(move |&r| (d, r))).collect()
}

/// `Seen` of each of `keys` still on the target pages: one `PAGES` lock (the caller keeps
/// `keys` short: `before_execute` waits for it at every submit).
pub(super) fn census_look(keys: &[(usize, usize)]) -> Vec<Seen> {
    let g = PAGES.lock().unwrap();
    let mut out = Vec::with_capacity(keys.len());
    for &(dev, res) in keys {
        let Some(Some(p)) = g.get(&dev) else { continue };
        let Some(t) = p.targets.get(&res) else { continue };
        let mut seen = Seen { dev, res, by_level: t.levels.is_some() && page_kind(t.desc.flags, true) == 1, mapped: t.mapped, ..Default::default() };
        let own = t.used.iter().map(|&a| p.pages.get(&a));
        let extra = t.used_extra.iter().map(|k| p.extra_pages.get(k));
        let groups = t.levels.iter().flat_map(|l| l.group_tiles.iter()).flat_map(|(u, e)| u.iter().map(|a| p.pages.get(a)).chain(e.iter().map(|k| p.extra_pages.get(k))));
        for page in own.chain(extra).chain(groups).flatten() {
            seen.counted += 1;
            if page.users == 1 {
                seen.unique += 1;
                match seen.heaps.iter_mut().find(|h| h.0 == page.tile.0) {
                    Some(h) => h.1 += 1,
                    None => seen.heaps.push((page.tile.0, 1)),
                }
            }
        }
        out.push(seen);
    }
    out
}

/// (device, pool heap, its tiles, those in use: neither free nor cooling) of every live pool heap.
pub(super) fn pool_heap_use() -> Vec<(usize, u32, u32, u32)> {
    let g = PAGES.lock().unwrap();
    let mut out = Vec::new();
    for (&d, p) in g.iter() {
        let Some(p) = p.as_ref() else { continue };
        let mut cooling = vec![0u32; p.pool.free_by_heap.len()];
        for &((h, _), _) in &p.pool.cooling {
            if let Some(c) = cooling.get_mut(h as usize) {
                *c += 1;
            }
        }
        for h in 0..p.pool.free_by_heap.len() {
            if !p.pool.live[h] {
                continue;
            }
            let full = p.pool.tiles_of(h) as u32;
            let unused = p.pool.free_by_heap[h].len() as u32 + cooling[h];
            out.push((d, h as u32, full, full.saturating_sub(unused)));
        }
    }
    out
}

/// Idle pages (no texture uses them; kept for the next one at their address) of `idle`, entries
/// used again since left out (`sweep_idle`'s test).
fn idle_pages_in(
    idle: &std::collections::VecDeque<(PageKey, std::time::Instant)>,
    pages: &std::collections::HashMap<usize, Page>,
    extra_pages: &std::collections::HashMap<(usize, usize), Page>,
) -> usize {
    idle.iter()
        .filter(|&&(key, since)| {
            let page = match key {
                PageKey::Own(a) => pages.get(&a),
                PageKey::Extra(va, i) => extra_pages.get(&(va, i)),
            };
            page.is_some_and(|p| p.idle_since == Some(since))
        })
        .count()
}

/// What keeps the target pages' pool heaps, for the governor's 10 s line (`vram_budget`): both
/// classes' heaps (`PoolClass`), and the idle pages kept for the next texture at their address
/// (in "target pages": they go to cooling after `IDLE`, a withdrawn target's after
/// `IDLE_WITHDRAWN`). One `PAGES` lock, the cooling and idle queues walked once.
pub(super) fn pool_hold_text() -> String {
    let short = pool_pages_short();
    let g = PAGES.lock().unwrap();
    let mut c = PoolClass::default();
    let (mut idle, mut idle_withdrawn, mut small) = (0usize, 0usize, 0usize);
    for p in g.values().flatten() {
        for n in p.pool.class_split() {
            c = PoolClass { heaps: c.heaps + n.heaps, empty: c.empty + n.empty, free: c.free + n.free, cooling: c.cooling + n.cooling, thin: c.thin + n.thin, stranded: c.stranded + n.stranded };
        }
        idle += idle_pages_in(&p.idle, &p.pages, &p.extra_pages);
        idle_withdrawn += idle_pages_in(&p.idle_withdrawn, &p.pages, &p.extra_pages);
        if let Some(short) = short {
            small += (0..p.pool.free_by_heap.len()).filter(|&h| p.pool.live[h] && p.pool.heap_pages[h] == short).count();
        }
    }
    let (mut hist, mut holders) = ([0usize; 5], [0usize; 4]);
    for p in g.values().flatten() {
        let h = p.pool.histogram();
        let k = thin_holders(&p.pool, p.pages.values().chain(p.extra_pages.values()));
        (0..5).for_each(|i| hist[i] += h[i]);
        (0..4).for_each(|i| holders[i] += k[i]);
    }
    drop(g);
    let mut out = pool_hold_words(&c, idle, idle_withdrawn, short.map(|pages| (small, pages as usize * PAGE >> 20)));
    out += &hold_histogram_words(&hist, &holders);
    out
}

/// Live pool heaps by how much of them is used (neither free nor cooling): `[empty, up to 1/16,
/// up to 1/4, up to 1/2, more]` (`TilePool::histogram`).
fn occupancy_bucket(used: usize, full: usize) -> usize {
    if used == 0 {
        0
    } else if used * 16 <= full {
        1
    } else if used * 4 <= full {
        2
    } else if used * 2 <= full {
        3
    } else {
        4
    }
}

/// What keeps the thin pool heaps (used, at most a quarter: `occupancy_bucket` 1 or 2) from going
/// back, in tiles: `[pages with users bound only to sampled textures (they can move: XCL_VRAM_POOL_COMPACT),
/// pages with users of other kinds (render targets, UAVs, depth: they stay), idle pages kept for
/// their address, cooling tiles]`. `pages`: every page of `pool`'s device.
fn thin_holders<'a>(pool: &TilePool, pages: impl Iterator<Item = &'a Page>) -> [usize; 4] {
    let used = pool.used_by_heap();
    let thin = |h: usize| used.get(h).is_some_and(|&u| matches!(occupancy_bucket(u, pool.tiles_of(h)), 1 | 2));
    let mut out = [0usize; 4];
    for p in pages {
        if !thin(p.tile.0 as usize) {
            continue;
        }
        let k = if p.users == 0 { 2 } else if sampled_only(p.kinds) { 0 } else { 1 };
        out[k] += 1;
    }
    for &((h, _), _) in &pool.cooling {
        if thin(h as usize) {
            out[3] += 1;
        }
    }
    out
}

/// `pool_hold_text`'s words on the heaps by use and what keeps the thin ones.
fn hold_histogram_words(hist: &[usize; 5], holders: &[usize; 4]) -> String {
    let mb = |n: usize| n * PAGE >> 20;
    format!(
        "; heaps by use: empty {}, up to 1/16 {}, up to 1/4 {}, up to 1/2 {}, more {}; heaps up to 1/4 used held by MB: sampled pages {} (movable), target/UAV/depth pages {}, idle pages {}, cooling {}",
        hist[0], hist[1], hist[2], hist[3], hist[4], mb(holders[0]), mb(holders[1]), mb(holders[2]), mb(holders[3])
    )
}

/// Since the start, whether memory is short or not: [target-page pool heaps given back, their
/// tiles] (`Pages::sweep_and_reclaim`), for the governor's residency line.
static RECLAIM_TOTAL: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the start (`XCL_VRAM_POOL_COMPACT`, `compact_pressed`): [passes that moved pages, bytes
/// of pages moved, pool heaps emptied by them, passes aborted, passes with no plan].
static COMPACT_TOTAL: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// `COMPACT_TOTAL` now.
pub(super) fn compact_totals() -> [u64; 5] {
    std::array::from_fn(|k| COMPACT_TOTAL[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// The length of `COMPACT_VETO`: the vetoed passes, then one count for each of
/// `title_textures::MOVE_VETOES`.
pub(super) const COMPACT_VETO_LEN: usize = 1 + super::title_textures::MOVE_VETOES.len();

/// Since the start (`compact_pressed`): [passes whose heaps were all kept by textures that may
/// not move (`COMPACT_VETOED`; not in `COMPACT_TOTAL`'s aborted), then the textures refused a
/// reference on the candidate heaps by reason (`title_textures::MOVE_VETOES`), summed over the
/// passes].
static COMPACT_VETO: [std::sync::atomic::AtomicU64; COMPACT_VETO_LEN] = [const { std::sync::atomic::AtomicU64::new(0) }; COMPACT_VETO_LEN];

/// `COMPACT_VETO` now.
pub(super) fn compact_veto_totals() -> [u64; COMPACT_VETO_LEN] {
    std::array::from_fn(|k| COMPACT_VETO[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// The textures refused by reason (`title_textures::MOVE_VETOES`, counts in that order) in
/// words, the reasons with none left out: "none" for none at all.
pub(super) fn veto_words(refused: &[u64]) -> String {
    let words: Vec<String> = super::title_textures::MOVE_VETOES.iter().zip(refused).filter(|&(_, &n)| n > 0).map(|(w, n)| format!("{w} {n}")).collect();
    if words.is_empty() { "none".to_string() } else { words.join(", ") }
}

/// (target-page pool heaps given back, their bytes) since the start.
pub(super) fn reclaim_totals() -> (u64, u64) {
    let l = |k: usize| RECLAIM_TOTAL[k].load(std::sync::atomic::Ordering::Relaxed);
    (l(0), l(1) * PAGE as u64)
}

/// `pool_hold_text`'s words; `small`: the live heaps of `XCL_VRAM_POOL_MB_SHORT` and its MiB.
fn pool_hold_words(c: &PoolClass, idle: usize, idle_withdrawn: usize, small: Option<(usize, usize)>) -> String {
    let mb = |n: usize| n * PAGE >> 20;
    let small = small.map_or("off".to_string(), |(n, size)| format!("{n} of {size} MiB"));
    format!(
        "target pools held MB: {} heaps ({} empty; made while short: {small}), free {}, cooling {}, {} of it in {} heaps under a quarter used; idle pages kept for their address {} (of withdrawn targets {})",
        c.heaps, c.empty, mb(c.free), mb(c.cooling), mb(c.stranded), c.thin, mb(idle), mb(idle_withdrawn)
    )
}

/// The bytes of `tiles` target pages.
pub(super) fn page_bytes_of(tiles: u64) -> u64 {
    tiles * PAGE as u64
}

#[cfg(test)]
fn held_unmaps_for(device: usize) -> usize {
    let g = PAGES.lock().unwrap();
    g.get(&device).and_then(Option::as_ref).map_or(0, |pages| pages.held_unmaps.len())
}

/// Pool/tile identities used by one mapped resource: title pages, then extra pages.
/// Unlike device-wide byte counts, these cannot shrink when unrelated idle targets expire.
#[cfg(test)]
pub(super) fn tile_mappings_for(device: usize, resource: usize) -> Option<(Vec<(u32, u32)>, Vec<(u32, u32)>)> {
    let g = PAGES.lock().unwrap();
    let p = g.get(&device)?.as_ref()?;
    let target = p.targets.get(&resource)?;
    if !target.mapped { return None; }
    target_tiles(p, target)
}

/// Pool tiles of `device` that are neither free, cooling, nor any page's (taken and lost).
#[cfg(test)]
pub(super) fn tiles_unaccounted_for(device: usize) -> usize {
    let g = PAGES.lock().unwrap();
    let Some(Some(p)) = g.get(&device) else { return 0 };
    p.pool.live_tiles().saturating_sub(p.pool.free_total + p.pool.cooling.len() + p.pages.len() + p.extra_pages.len())
}

/// (bytes of pages in use by tiled textures, bytes of pool heaps) – `XCL_ACTIVITY`
/// Who holds the target pages, for the activity log: the textures on them by kind, the pages
/// they stand for (shared pages count once for each texture on them) and the pages no texture
/// uses any more that wait to go back to the pools (`sweep_idle`).
pub fn page_owners() -> String {
    let g = PAGES.lock().unwrap();
    // (with every page, with pages by level): textures, pages held
    let mut kinds = [(0usize, 0usize); 2];
    let (mut pages, mut idle) = (0usize, 0usize);
    for p in g.values().flatten() {
        pages += p.pages.len() + p.extra_pages.len();
        idle += p.idle.len() + p.idle_withdrawn.len();
        for t in p.targets.values() {
            let k = if t.levels.is_none() { 0 } else { 1 };
            kinds[k].0 += 1;
            kinds[k].1 += t.used.len() + t.used_extra.len();
        }
    }
    let mb = |n: usize| n * PAGE >> 20;
    format!(
        "target pages by owner: {} textures with all their pages hold {} MB, {} sampled textures with pages by level hold {} MB (a shared page counts for each); {} MB of pages in all, {} MB of them idle",
        kinds[0].0, mb(kinds[0].1), kinds[1].0, mb(kinds[1].1), mb(pages), mb(idle)
    )
}

/// Pages in `used`, `used_extra` and level groups' `levels` (a shared page counts for each owner).
fn held_pages(used: &[usize], used_extra: &[(usize, usize)], levels: &[(Vec<usize>, Vec<(usize, usize)>)]) -> usize {
    used.len() + used_extra.len() + levels.iter().map(|(u, e)| u.len() + e.len()).sum::<usize>()
}

/// The kinds `page_split` counts a texture on the target pages as, by its PC flags and whether
/// its levels get their pages one by one.
const PAGE_KINDS: [&str; 4] = ["sampled with all pages", "sampled with pages by level", "render target/UAV", "depth"];

fn page_kind(flags: i32, by_level: bool) -> usize {
    if flags & 0x2 != 0 { 3 } else if gpu_owned(flags as u32) { 2 } else if by_level { 1 } else { 0 }
}

/// Why a sampled texture on the target pages has all its pages rather than its levels' one by one
/// (`all_pages_why`).
const ALL_PAGES_WHY: [&str; 7] = ["XCL_TEXTURE_LEVEL_PAGES off", "array or cube", "3D", "multisampled", "flags", "its level tiling", "placed as GPU-owned"];

/// The `ALL_PAGES_WHY` of a texture `place_on_pages` gives all its pages: `lazy` whether its
/// levels were to get them one by one (then its tiling did not let them), `gpu` whether it came
/// through `place`. Its shape goes first, so the reasons still show with level pages off.
fn all_pages_why(desc: &D3D12_RESOURCE_DESC, lazy: bool, gpu: bool) -> u8 {
    if gpu {
        6
    } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        2
    } else if desc.DepthOrArraySize > 1 {
        1
    } else if desc.SampleDesc.Count > 1 {
        3
    } else if desc.Flags != D3D12_RESOURCE_FLAG_NONE {
        4
    } else if lazy {
        5
    } else {
        0
    }
}

/// The pages in use of `own` (`Pages::pages`) and `extra` (`Pages::extra_pages`), each counted
/// once, for `page_split`: by `page_kind` (a page bound to textures of two kinds since it left the
/// pool counts for both), those of a render target or depth buffer that a sampled texture was
/// bound to as well, and the extra pages in use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KindSplit {
    by_kind: [usize; 4],
    both: usize,
    extra: usize,
}

impl KindSplit {
    fn add<'a>(&mut self, own: impl Iterator<Item = &'a Page>, extra: impl Iterator<Item = &'a Page>) {
        let mut one = |p: &Page| {
            for (k, n) in self.by_kind.iter_mut().enumerate() {
                *n += (p.kinds >> k & 1) as usize;
            }
            self.both += (p.kinds & 0b0011 != 0 && p.kinds & 0b1100 != 0) as usize;
        };
        for p in own.filter(|p| p.users > 0) {
            one(p);
        }
        let mut n = 0usize;
        for p in extra.filter(|p| p.users > 0) {
            one(p);
            n += 1;
        }
        self.extra += n;
    }
}

/// The `n` largest of `items` by their first value, largest first.
fn largest<T>(mut items: Vec<(usize, T)>, n: usize) -> Vec<(usize, T)> {
    items.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    items.truncate(n);
    items
}

/// What the target pages are (`XCL_ACTIVITY`, on the activity thread): the textures on them by
/// kind and the pages they hold (a shared page counts for each texture on it, the level groups'
/// pages included), those of superseded textures waiting for the GPU, and idle ones; with
/// `top` != 0 also a line of the `top` textures holding the most, with their descriptions.
pub fn page_split(top: usize) -> Vec<String> {
    let g = PAGES.lock().unwrap();
    let mut kinds = [(0usize, 0usize); 4];
    let (mut pages, mut idle, mut held) = (0usize, 0usize, 0usize);
    let mut write_skipped = 0u64;
    let mut sizes = Vec::new();
    // (each page once, the pools by class, and the sampled ones with all pages by why: one walk
    // of the pages, the pools and the textures with only `PAGES` held, no key copied)
    let mut once = KindSplit::default();
    let mut pools = [PoolClass::default(); 2];
    let mut why = [(0usize, 0usize); ALL_PAGES_WHY.len()];
    // (render targets and depth buffers by size: `size_census`)
    let mut census = Vec::new();
    for p in g.values().flatten() {
        pages += p.pages.len() + p.extra_pages.len();
        idle += p.idle.len() + p.idle_withdrawn.len();
        held += p.held_unmaps.iter().map(|h| held_pages(&h.used, &h.used_extra, &h.level_tiles)).sum::<usize>();
        held += p.pending_level_unmaps.iter().map(|h| held_pages(&h.used, &h.used_extra, &[])).sum::<usize>();
        once.add(p.pages.values(), p.extra_pages.values());
        for (c, n) in pools.iter_mut().zip(p.pool.class_split()) {
            *c = PoolClass {
                heaps: c.heaps + n.heaps,
                empty: c.empty + n.empty,
                free: c.free + n.free,
                cooling: c.cooling + n.cooling,
                thin: c.thin + n.thin,
                stranded: c.stranded + n.stranded,
            };
        }
        for t in p.targets.values() {
            write_skipped += t.levels.as_ref().filter(|_| t.mapped).map_or(0, |l| l.write_skipped_tiles());
            let n = held_pages(&t.used, &t.used_extra, t.levels.as_ref().map_or(&[][..], |l| &l.group_tiles));
            let k = page_kind(t.desc.flags, t.levels.is_some());
            kinds[k].0 += 1;
            kinds[k].1 += n;
            if k == 0 {
                let w = &mut why[(t.why_all as usize).min(ALL_PAGES_WHY.len() - 1)];
                w.0 += 1;
                w.1 += n;
            }
            if top != 0 && n != 0 {
                sizes.push((n, (k, t.desc, t.va)));
            }
            if k >= 2 {
                census.push((t.desc.width, t.desc.height, t.desc.format, n));
            }
        }
    }
    drop(g);
    // (no target pages: nothing to say, as `page_owners` is not logged then)
    if pages == 0 && held == 0 && kinds.iter().all(|k| k.0 == 0) {
        return Vec::new();
    }
    let mb = |n: usize| n * PAGE >> 20;
    let by_kind: Vec<String> = kinds.iter().zip(PAGE_KINDS).map(|(&(textures, n), name)| format!("{name} {textures} textures {} MB", mb(n))).collect();
    let mut out = vec![format!(
        "target pages split: {} (a shared page counts for each texture on it); {} MB held for superseded textures' unmaps; {} MB of pages in all, {} MB of them idle; {} MB not mapped by write capture (level groups a GPU write left without pages, XCL_GPU_WRITE_LEVELS)",
        by_kind.join(", "), mb(held), mb(pages), mb(idle), mb(write_skipped as usize)
    )];
    let once_kind: Vec<String> = once.by_kind.iter().zip(PAGE_KINDS).map(|(&n, name)| format!("{name} {}", mb(n))).collect();
    let why: Vec<String> = why.iter().zip(ALL_PAGES_WHY).filter(|(w, _)| w.0 != 0).map(|(&(textures, n), name)| format!("{name} {textures} textures {} MB", mb(n))).collect();
    out.push(format!(
        "target pages in use, each counted once (MB): {} (a page bound to two kinds since it left the pool counts for both); render target or depth and sampled both {}; extra tiles past the console size {}; sampled with all pages by why not by level: {}",
        once_kind.join(", "), mb(once.both), mb(once.extra), if why.is_empty() { "none".to_string() } else { why.join(", ") }
    ));
    let class = |c: &PoolClass| format!(
        "{} heaps ({} empty), free {}, cooling {}, {} free or cooling in {} heaps under a quarter used",
        c.heaps, c.empty, mb(c.free), mb(c.cooling), mb(c.stranded), c.thin
    );
    // (the heaps made since the last line, and the submits since then)
    let made = HEAPS_MADE.swap(0, std::sync::atomic::Ordering::Relaxed);
    let made_ms = HEAPS_MADE_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
    let executes = super::present::activity().1;
    let submits = executes.saturating_sub(HEAPS_MADE_SUBMITS.swap(executes, std::sync::atomic::Ordering::Relaxed));
    out.push(format!(
        "target page pools (MB): GPU's own textures' class {}; sampled class {}; heaps of {} MiB, {made} made since the last line in {made_ms:.1} ms ({:.3} ms per submit over {submits} submits)",
        class(&pools[0]), class(&pools[1]), (pool_pages() as usize * PAGE) >> 20, made_ms / submits.max(1) as f64
    ));
    let packed = [0, 1, 2].map(|k| POOL_PACK_STATS[k].swap(0, std::sync::atomic::Ordering::Relaxed));
    out.push(format!(
        "target page pool packing (XCL_VRAM_POOL_PACK): {}; since the last line {} heaps ({} MB) given back, {} MB of pages taken from the other class's heaps while memory was short",
        if pool_pack() { "on, fullest heaps first, thin heaps left to empty" } else { "off" },
        packed[1], (packed[2] as usize * PAGE) >> 20, (packed[0] as usize * PAGE) >> 20
    ));
    // (`PAGES` is not held here: the registry is taken alone)
    out.push(super::placements::withdrawn_line());
    if !sizes.is_empty() {
        let list: Vec<String> = largest(sizes, top).into_iter()
            .map(|(n, (k, desc, va))| format!("{} MB {desc} ({}) at {va:#x}", mb(n), PAGE_KINDS[k])).collect();
        out.push(format!("target pages largest owners: {}", list.join("; ")));
    }
    // (with the largest owners, or when it changed)
    if let Some(line) = super::size_census::size_census_line(&census, PAGE, 6) {
        static LAST: Mutex<String> = Mutex::new(String::new());
        let mut last = LAST.lock().unwrap();
        if top != 0 || *last != line {
            out.push(line.clone());
            *last = line;
        }
    }
    out
}

/// Local video memory is over the governor's line (`vram_budget`): the idle pages only sampled
/// textures were bound to go to the pools' cooling now, and withdrawn targets' after
/// `IDLE_WITHDRAWN_PRESSED` (`Pages::sweep_pressed`); the next submit gives back the heaps they
/// empty (`take_reclaim_now`). Returns their bytes. One `PAGES` lock, nothing else taken under it.
pub(super) fn sweep_pressed() -> u64 {
    sweep_pressed_holding(IDLE_WITHDRAWN.min(IDLE_WITHDRAWN_PRESSED))
}

/// `sweep_pressed` while local video memory is under the governor's line but over its early line
/// (`XCL_VRAM_HEADROOM_MB`): the idle pages only sampled textures were bound to go to cooling now,
/// withdrawn targets' keep what they hold for `IDLE_WITHDRAWN` as when not pressed (a title that
/// maps the same physical pages back finds them). Returns their bytes.
pub(super) fn sweep_early() -> u64 {
    sweep_pressed_holding(IDLE_WITHDRAWN)
}

/// `sweep_pressed` with withdrawn targets' pages kept `withdrawn`. One `PAGES` lock, nothing else
/// taken under it.
fn sweep_pressed_holding(withdrawn: std::time::Duration) -> u64 {
    let now = std::time::Instant::now();
    let mut g = PAGES.lock().unwrap();
    let pages: usize = g.values_mut().flatten().map(|p| p.sweep_pressed(now, withdrawn)).sum();
    (pages * PAGE) as u64
}

/// (bytes of pages in use by tiled textures, of pool heaps, of free tiles in them, of cooling
/// tiles) – the governor's log line (`vram_budget`)
pub(super) fn page_pool_bytes() -> (usize, usize, usize, usize) {
    let g = PAGES.lock().unwrap();
    g.values().flatten().fold((0, 0, 0, 0), |(used, pools, free, cooling), p| {
        (
            used + (p.pages.len() + p.extra_pages.len()) * PAGE,
            pools + p.pool.live_tiles() * PAGE,
            free + p.pool.free_total * PAGE,
            cooling + p.pool.cooling.len() * PAGE,
        )
    })
}

pub fn page_bytes() -> (usize, usize) {
    let g = PAGES.lock().unwrap();
    g.values().flatten().fold((0, 0), |(used, pools), p| {
        (used + (p.pages.len() + p.extra_pages.len()) * PAGE, pools + p.pool.live_tiles() * PAGE)
    })
}

/// Heaps of every kind of resource in one (resource heap tier 2) – else no arenas.
fn tier2(dev: &ID3D12Device) -> bool {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    unsafe { dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_ok() && o.ResourceHeapTier.0 >= 2 }
}

/// A sampled texture of the title at `va` (`desc`: the PC description, `console_bytes` its size on
/// the console) backed by shared 64 KiB video-memory pages; None when reserved placement is not
/// available (the caller falls back to a committed resource). `resident`: `console_bytes` is the
/// extent of its resident mips (`CreateShaderResourceViewAtX`), and its levels get pages with
/// their texels - the bytes past them are packed neighbours', whose title pages it must not take.
#[allow(clippy::too_many_arguments)]
pub unsafe fn place_pages(
    this: *mut c_void,
    va: usize,
    desc: &D3D12_RESOURCE_DESC,
    state: u32,
    clear: *const c_void,
    console_bytes: Option<u64>,
    resident: bool,
    riid: *const windows_sys::core::GUID,
    ppv: *mut *mut c_void,
) -> Option<HRESULT> {
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    if !tier2(dev) || std::env::var_os("XCL_VRAM_ARENAS").is_some() {
        return None;
    }
    // (read here first, before kernelx asks with its locks held: `placements::sampled_withdraw_on`)
    super::placements::withdraw_sampled();
    if console_has_packed_3d_mips(desc) {
        return None;
    }
    // (one slice: the tiles of an array's packed levels are not asked about here)
    let lazy = (level_pages() || resident) && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.DepthOrArraySize == 1 && desc.SampleDesc.Count == 1 && desc.Flags == D3D12_RESOURCE_FLAG_NONE;
    // (as `place`: without a size every PC tile went on the title's pages from `va` on)
    let console_bytes = console_bytes.or_else(|| {
        let least = least_texture_bytes(desc);
        note_unknown_size(desc, least);
        least
    });
    place_on_pages(dev, this, va, desc, state, clear, console_bytes, false, lazy, riid, ppv)
}

/// The levels `levels` of `res` (None: all of them) get their pages if they have none yet: a
/// texture placed with lazy levels (any other: nothing to do). Returns the levels that got pages
/// by this call - the queue the texture is used on next has to wait for that (`before_execute`),
/// and what the pages held before is another texture's.
pub(super) unsafe fn map_levels(res: &ID3D12Resource, levels: Option<&[u32]>) -> Vec<u32> {
    map_levels_as(res, levels, false)
}

/// `XCL_GPU_WRITE_LEVELS=all`: a GPU write into one level of a texture with lazy levels gives
/// all its levels pages, as before `map_levels_for_write`.
fn gpu_write_maps_all_levels() -> bool {
    #[cfg(test)]
    if GPU_WRITE_LEVELS_ALL_FOR_TEST.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_GPU_WRITE_LEVELS").is_ok_and(|v| v.trim() == "all");
        if on {
            crate::xlog_info!("D3D12.X: XCL_GPU_WRITE_LEVELS=all - a GPU write into one level of a texture with level pages gives all its levels pages");
        }
        on
    })
}

/// `gpu_write_maps_all_levels` for a test (under `VRAM_TEST_LOCK`)
#[cfg(test)]
pub(super) static GPU_WRITE_LEVELS_ALL_FOR_TEST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `map_levels` before a GPU write (a copy or resolve, recorded now) into subresource `sub` of
/// `res`: only the group of the level it writes gets pages. Lazy textures have no flags, so the
/// PC GPU writes them only by copies and resolves, each into the subresource it names or into
/// all of them (`D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`), and the other groups keep what they
/// have: pages with their texels, or none, reading zeros as the title's memory there does. All
/// groups for all subresources, for a plane above the first (`sub` past the levels) and with
/// `XCL_GPU_WRITE_LEVELS=all`. The groups this leaves without pages are counted on the `target
/// pages split` line.
pub(super) unsafe fn map_levels_for_write(res: &ID3D12Resource, sub: u32) -> Vec<u32> {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || gpu_write_maps_all_levels() {
        return map_levels(res, None);
    }
    map_levels_as(res, Some(&[sub]), true)
}

/// `map_levels`; `write`: for a GPU write into `levels` (`map_levels_for_write`).
unsafe fn map_levels_as(res: &ID3D12Resource, levels: Option<&[u32]>, write: bool) -> Vec<u32> {
    let key = res.as_raw() as usize;
    let mut g = PAGES.lock().unwrap();
    for (&dev_key, pages) in g.iter_mut() {
        let Some(pages) = pages.as_mut() else { continue };
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        let Some(lv) = t.levels.as_mut().filter(|_| t.mapped) else { return Vec::new() };
        // (a write into a plane above the first: all of it, as `map_levels_for_write` says)
        let levels = levels.filter(|l| !write || l.iter().all(|&x| x < lv.mips));
        let mut wanted: Vec<usize> = match levels {
            Some(l) => l.iter().map(|&x| lv.group_of(x)).collect(),
            None => (0..lv.groups.len()).collect(),
        };
        wanted.sort_unstable();
        wanted.dedup();
        if write && levels.is_some() {
            // (the groups the write would have mapped before: all those without pages)
            for k in (0..lv.groups.len()).filter(|k| !lv.groups[*k].3 && !wanted.contains(k)) {
                lv.write_skipped |= Levels::skip_bit(k);
            }
        }
        let todo: Vec<(usize, u32, u32, u32, std::ops::Range<u32>)> =
            wanted.into_iter().filter(|&k| !lv.groups[k].3).map(|k| (k, lv.groups[k].0, lv.groups[k].1, lv.groups[k].2, lv.levels_of(k))).collect();
        if todo.is_empty() {
            return Vec::new();
        }
        let (va, console_bytes, total, kind) = (t.va, t.console_bytes, t.total, 1 << page_kind(t.desc.flags, true));
        let d = dev_key as *mut c_void;
        let Some(dev) = ID3D12Device::from_raw_borrowed(&d) else { return Vec::new() };
        let mut fresh = Vec::new();
        for (k, sub, first, n, levels) in todo {
            let Some((used, used_extra)) = pages.bind_range(dev, res, va, console_bytes, total, sub, first as usize..(first + n) as usize, residency_priorities(), kind, &[]) else {
                super::zero_paths::note(super::zero_paths::Zero::LevelsUnmapped, 1);
                continue;
            };
            let Some(t) = pages.targets.get_mut(&key) else { return fresh };
            if let Some(l) = t.levels.as_mut() {
                l.groups[k].3 = true;
                l.write_skipped &= !Levels::skip_bit(k);
                l.group_tiles[k].0.extend(used);
                l.group_tiles[k].1.extend(used_extra);
            }
            if let Some(tm) = t.texels.as_mut() {
                let added = range_texels(tm.width, tm.height, tm.depth, tm.dim, levels.clone());
                let delta = tm.total_texels.saturating_sub(tm.resident_texels).min(added);
                if delta > 0 {
                    tm.resident_texels += delta;
                    TEXEL_STATS[3].fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
                }
            }
            LEVEL_STATS[2].fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            let groups = LEVEL_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if groups >= 1024 && groups.is_power_of_two() {
                let (textures, stand, mapped, _) = level_stats();
                crate::xlog_info!("D3D12.X: level pages: {textures} textures standing for {} MB have pages for {} MB ({groups} levels given pages so far)", stand >> 4, mapped >> 4);
            }
            fresh.extend(levels);
        }
        return fresh;
    }
    Vec::new()
}

/// The levels `zero` of `res` hold no texels now: the title took the memory from under them, as
/// a streaming title does with the levels of a texture it no longer shows at that size. A
/// texture placed with lazy levels gives back the pages of each group of levels that has pages
/// and whose levels are all in `zero`, as it had none before their first texels (`map_levels`
/// gives them pages again with their next ones): tiles without memory read as zeros, as those
/// levels would with it (tiled resources tier 2). Its pages go back to the pools when no other
/// texture uses them and the covering mapping mark completes: cooling at once, after `IDLE`
/// with `XCL_LEVEL_GIVEBACK_IDLE=1`. Returns the tiles whose NULL mappings were queued.
pub(super) unsafe fn unmap_levels(res: &ID3D12Resource, zero: &[u32]) -> u64 {
    let key = res.as_raw() as usize;
    let mut g = PAGES.lock().unwrap();
    for pages in g.values_mut().flatten() {
        // Let a later examination recompute which levels are still zero. A queued upload can
        // read its destination mapping long after the call that staged it returns.
        if pages.upload_pins.contains_key(&key) {
            return 0;
        }
        let Some(t) = pages.targets.get_mut(&key) else { continue };
        let Some(lv) = t.levels.as_mut().filter(|_| t.mapped) else { return 0 };
        let mut ranges = Vec::new();
        let (mut gone, mut gone_extra) = (Vec::new(), Vec::new());
        let mut levels = Vec::new();
        for k in 0..lv.groups.len() {
            if !lv.groups[k].3 || !lv.levels_of(k).all(|l| zero.contains(&l)) {
                continue;
            }
            let (sub, _, n, _) = lv.groups[k];
            lv.groups[k].3 = false;
            ranges.push((sub, n));
            levels.push(lv.levels_of(k));
            // (the pages the group owns)
            let (used, used_extra) = std::mem::take(&mut lv.group_tiles[k]);
            gone.extend(used);
            gone_extra.extend(used_extra);
        }
        if ranges.is_empty() {
            return 0;
        }
        // (the texels `map_levels` counted as resident for these levels: not any more)
        if let Some(tm) = t.texels.as_mut() {
            let lost = levels.into_iter().map(|l| range_texels(tm.width, tm.height, tm.depth, tm.dim, l)).fold(0u64, u64::saturating_add).min(tm.resident_texels);
            if lost > 0 {
                tm.resident_texels -= lost;
                TEXEL_STATS[3].fetch_sub(lost, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let freed: u64 = ranges.iter().map(|&(_, n)| n as u64).sum();
        let mark = pages.unmap_level_ranges(res, &ranges);
        pages.pending_level_unmaps.push_back(PendingLevelUnmap {
            res: res.clone(),
            used: gone,
            used_extra: gone_extra,
            mark,
            give: (!level_giveback_idle()).into(),
        });
        LEVEL_STATS[2].fetch_sub(freed, std::sync::atomic::Ordering::Relaxed);
        let n = LEVELS_GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 64 {
            let (textures, stand, mapped, _) = level_stats();
            crate::xlog_info!("D3D12.X: level pages: {n} times a texture's levels lost their texels and gave their pages back; {textures} textures standing for {} MB have pages for {} MB", stand >> 4, mapped >> 4);
        }
        return freed;
    }
    0
}

/// The times `unmap_levels` gave pages back.
static LEVELS_GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The tiles of texture `resource` (lazy levels) that have pages: for a test.
#[cfg(test)]
pub(super) fn mapped_level_tiles(resource: usize) -> Option<u64> {
    PAGES.lock().unwrap().values().flatten().find_map(|p| p.targets.get(&resource).and_then(|t| t.levels.as_ref()).map(|l| l.mapped_tiles()))
}

/// The tiles of texture `resource` (lazy levels) a GPU write left without pages: for a test.
#[cfg(test)]
pub(super) fn write_skipped_level_tiles(resource: usize) -> Option<u64> {
    PAGES.lock().unwrap().values().flatten().find_map(|p| p.targets.get(&resource).and_then(|t| t.levels.as_ref()).map(|l| l.write_skipped_tiles()))
}

/// Record which mip levels of placed sampled texture `resource` an SRV can sample.
pub(super) fn note_srv(resource: usize, desc: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) {
    if !super::memory_report::enabled() || resource == 0 || !is_placed_texture(resource) {
        return;
    }
    let mut g = PAGES.lock().unwrap();
    for pages in g.values_mut().flatten() {
        let Some(t) = pages.targets.get_mut(&resource) else { continue };
        let Some(tm) = t.texels.as_mut() else { return };
        let (first_srv, added) = tm.record_srv(desc);
        if first_srv {
            TEXEL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if added > 0 {
            TEXEL_STATS[4].fetch_add(added, std::sync::atomic::Ordering::Relaxed);
        }
        return;
    }
}

/// Whether `resource` is a texture whose levels get their pages one by one (`map_levels`).
pub(super) fn has_lazy_levels(resource: usize) -> bool {
    PAGES.lock().unwrap().values().flatten().any(|p| p.targets.get(&resource).is_some_and(|t| t.levels.is_some()))
}

/// Whether any texture with lazy levels is placed now (one atomic load: `level_pages` is off,
/// or none was placed with them, on most runs).
pub(super) fn any_lazy_levels() -> bool {
    LEVEL_STATS[0].load(std::sync::atomic::Ordering::Relaxed) > 0
}

/// Whether `resource` is a texture with lazy levels of which some have pages (`unmap_levels` may
/// give them back).
pub(super) fn has_mapped_levels(resource: usize) -> bool {
    PAGES.lock().unwrap().values().flatten().any(|p| p.targets.get(&resource).filter(|t| t.mapped).and_then(|t| t.levels.as_ref()).is_some_and(|l| l.groups.iter().any(|g| g.3)))
}

/// The console size `resource` was placed on the title's pages with (None: not on them): the
/// pages it owns are those under these bytes.
pub(super) fn placed_console_bytes(resource: usize) -> Option<u64> {
    PAGES.lock().unwrap().values().flatten().find_map(|p| p.targets.get(&resource)).and_then(|t| t.console_bytes)
}

/// Whether `resource` is a texture with lazy levels of which some have no pages yet.
pub(super) fn has_unmapped_levels(resource: usize) -> bool {
    PAGES.lock().unwrap().values().flatten().any(|p| p.targets.get(&resource).and_then(|t| t.levels.as_ref()).is_some_and(|l| l.groups.iter().any(|g| !g.3)))
}

/// Each of textures `resources`' level groups now, for the upload ring
/// (`texture_upload::removal_text`), under one hold of `PAGES`: "sub:first tile+tiles",
/// "xN levels" for a group of more than one (the packed levels), then the pool heap of its first
/// page ("h3"; "h3 gone": a heap the pool no longer has) or "-" for no pages. Empty: not a
/// texture with lazy levels.
pub(super) fn level_groups_texts(resources: &[usize]) -> Vec<String> {
    let g = PAGES.lock().unwrap();
    resources.iter().map(|&resource| level_groups_text_in(&g, resource)).collect()
}

fn level_groups_text_in(g: &std::collections::BTreeMap<usize, Option<Pages>>, resource: usize) -> String {
    let Some((p, t)) = g.values().flatten().find_map(|p| p.targets.get(&resource).map(|t| (p, t))) else { return String::new() };
    let Some(l) = t.levels.as_ref() else { return String::new() };
    let groups: Vec<String> = l.groups.iter().enumerate().map(|(k, gr)| {
        let n = l.levels_of(k).len();
        let packed = if n > 1 { format!(" x{n} levels") } else { String::new() };
        let heap = if !gr.3 {
            " -".to_string()
        } else {
            let first = l.group_tiles.get(k).and_then(|(own, extra)| own.first().and_then(|a| p.pages.get(a)).or_else(|| extra.first().and_then(|e| p.extra_pages.get(e))));
            match first {
                Some(pg) => format!(" h{}{}", pg.tile.0, if p.pools.get(pg.tile.0 as usize).is_some() { "" } else { " gone" }),
                None => " mapped".to_string(),
            }
        };
        format!("{}:{}+{}{packed}{heap}", gr.0, gr.1, gr.2)
    }).collect();
    format!("{}groups [{}]", if t.mapped { "" } else { "not mapped, " }, groups.join(", "))
}

/// The levels of texture `resource` (lazy levels, its tiles mapped) that have no pages yet: their
/// tiles have no memory. Empty for any other texture, or one whose tiles are not mapped now.
pub(super) fn unmapped_levels(resource: usize) -> Vec<u32> {
    PAGES.lock().unwrap().values().flatten()
        .find_map(|p| p.targets.get(&resource).filter(|t| t.mapped).and_then(|t| t.levels.as_ref()))
        .map(|l| (0..l.groups.len()).filter(|&k| !l.groups[k].3).flat_map(|k| l.levels_of(k)).collect())
        .unwrap_or_default()
}

/// XG and the PC driver pack volume mip tails differently. Keep these textures on the
/// detile/upload path rather than mapping title pages directly onto the driver's packed tail.
fn console_has_packed_3d_mips(desc: &D3D12_RESOURCE_DESC) -> bool {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D || desc.MipLevels <= 1 {
        return false;
    }
    let mut console_desc = [0u8; 0x38];
    unsafe {
        std::ptr::copy_nonoverlapping(
            desc as *const _ as *const u8,
            console_desc.as_mut_ptr(),
            console_desc.len(),
        )
    };
    crate::hle::xg::Texture::new(&console_desc)
        .ok()
        .and_then(|t| t.texels().map(|s| s.depth > 0 && s.first_tail < s.chain.levels.len()))
        .unwrap_or(false)
}

/// The least a texture of `desc` takes on the console – the texels of its first level, one
/// after the other (a block-compressed format's by its blocks, a multisampled one's once) – for
/// a texture whose size there is not known: the pages it has to itself at its address. The PC's
/// tiles past those pages are its own (`owned_pages`), not the pages of what the title placed
/// behind it. None: a buffer, or a 1D texture.
fn least_texture_bytes(desc: &D3D12_RESOURCE_DESC) -> Option<u64> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        return None;
    }
    let (w, h, d) = (desc.Width, desc.Height as u64, desc.DepthOrArraySize as u64);
    let bytes = match desc.Format.0 {
        // BC1 and BC4: 8 bytes a 4x4 block; BC2, BC3, BC5, BC6H and BC7: 16
        f @ (70..=84 | 94..=99) => w.div_ceil(4) * h.div_ceil(4) * if matches!(f, 70..=72 | 79..=81) { 8 } else { 16 } * d,
        _ => w * h * d * super::targets::texel_bytes(desc.Format) as u64,
    };
    Some(bytes).filter(|&b| b != 0)
}

/// A texture placed without a known console size, once for each kind: what `least_texture_bytes`
/// stands in for.
fn note_unknown_size(desc: &D3D12_RESOURCE_DESC, least: Option<u64>) {
    static SEEN: Mutex<Option<HashSet<(i32, i32, i32, u32)>>> = Mutex::new(None);
    let kind = (desc.Dimension.0, desc.Format.0, desc.Flags.0, desc.SampleDesc.Count);
    if SEEN.lock().unwrap().get_or_insert_with(HashSet::new).insert(kind) {
        crate::xlog_info!(
            "D3D12.X: a texture's size on the console is not known (dimension {}, {}x{}x{}, {} mips, format {}, flags {:#x}, {} samples): it keeps {} of the title's pages to itself",
            desc.Dimension.0,
            desc.Width,
            desc.Height,
            desc.DepthOrArraySize,
            desc.MipLevels,
            desc.Format.0,
            desc.Flags.0,
            desc.SampleDesc.Count,
            least.map_or("none".to_string(), |b| format!("{} KiB", b >> 10))
        );
    }
}

/// A GPU-owned texture of the title at `va` (`desc`: the PC description, `console_bytes` its
/// size on the console): on the title's pages there, else in the arena for that address (None:
/// neither – the caller makes a resource of its own).
#[allow(clippy::too_many_arguments)]
pub unsafe fn place(this: *mut c_void, va: usize, desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, console_bytes: Option<u64>, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    let va = canonical_va(va);
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    if !tier2(dev) {
        return None;
    }
    // (a 3D render target's size on the console is not modelled: without one, every PC tile of
    // it went on the title's pages from `va` on – more of them than the console's texture takes,
    // so the last ones were the first pages of the title's next texture)
    let console_bytes = console_bytes.or_else(|| {
        let least = least_texture_bytes(desc);
        note_unknown_size(desc, least);
        least
    });
    if std::env::var_os("XCL_VRAM_ARENAS").is_none() {
        if let Some(hr) = place_on_pages(dev, this, va, desc, state, clear, console_bytes, true, false, riid, ppv) {
            return Some(hr);
        }
    }
    let info = dev.GetResourceAllocationInfo(0, &[*desc]);
    if info.SizeInBytes == u64::MAX || info.SizeInBytes == 0 || va as u64 % info.Alignment.max(1) != 0 {
        return None;
    }
    let align = (info.Alignment as usize).max(PAGE);
    let now = std::time::Instant::now();
    let dev_key = dev.as_raw() as usize;
    let (taken, expired) = ARENAS.lock().unwrap().take_for(dev_key, va, info.SizeInBytes as usize, align, now, |size, align| arena_heap(dev, va, size, align));
    if !expired.is_empty() {
        retire_heaps_and_sweep(dev, dev_key, expired, None, None);
    }
    let (heap, offset, id) = taken?;
    let hr = super::real::dev_create_placed_resource(this, heap.as_raw() as usize, offset, desc as *const _ as usize, state as usize, clear as usize, riid, ppv);
    if hr < 0 || (*ppv).is_null() {
        ARENAS.lock().unwrap().release(id, now);
        return None;
    }
    PLACED_TEXTURES.lock().unwrap().get_or_insert_with(HashSet::new).insert(*ppv as usize);
    ARENA_OF.lock().unwrap().get_or_insert_with(std::collections::HashMap::new).insert(*ppv as usize, id);
    // (an arena has no tiles to unmap: nothing is superseded)
    drop(super::placements::placed(*ppv as usize, va, (va, va + info.SizeInBytes as usize), super::placements::Backing::Arena(id), super::placements::Kind::Target, desc));
    Some(hr)
}

#[cfg(test)]
mod tests {
    #[test]
    fn cover_counts_addresses_once_and_twice() {
        assert_eq!(cover(&mut []), (0, 0));
        assert_eq!(cover(&mut [(0x1000, 0x100), (0x2000, 0x100)]), (0x200, 0x200), "apart");
        assert_eq!(cover(&mut [(0x1000, 0x200), (0x1100, 0x200)]), (0x300, 0x400), "overlapping");
        assert_eq!(cover(&mut [(0x1100, 0x80), (0x1000, 0x400)]), (0x400, 0x480), "inside, out of order");
        assert_eq!(cover(&mut [(0x1000, 0x100), (0x1000, 0x100)]), (0x100, 0x200), "the same twice");
    }

    use super::*;
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::mpsc::{self, RecvTimeoutError};

    #[test]
    fn before_execute_queue_caches_only_a_successful_device_lookup() {
        let state = BeforeExecuteQueue::<u32>::default();
        let calls = std::cell::Cell::new(0);
        for _ in 0..2 {
            let _serial = state.serial.lock().unwrap();
            assert_eq!(state.cached_or_try_device(|| {
                calls.set(calls.get() + 1);
                Some(17)
            }).copied(), Some(17));
        }
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn before_execute_queue_retries_failed_and_null_device_lookups() {
        let state = BeforeExecuteQueue::<u32>::default();
        let calls = std::cell::Cell::new(0);
        let lookup = || {
            calls.set(calls.get() + 1);
            (calls.get() == 3).then_some(23)
        };
        for expected in [None, None, Some(23), Some(23)] {
            let _serial = state.serial.lock().unwrap();
            assert_eq!(state.cached_or_try_device(lookup).copied(), expected);
        }
        assert_eq!(calls.get(), 3);
    }

    #[test]
    fn removing_before_execute_queue_makes_reused_address_fresh() {
        let gates = Mutex::new(HashMap::<usize, Arc<BeforeExecuteQueue<u32>>>::new());
        let old = Arc::new(BeforeExecuteQueue::default());
        {
            let _serial = old.serial.lock().unwrap();
            assert_eq!(old.cached_or_try_device(|| Some(29)).copied(), Some(29));
        }
        gates.lock().unwrap().insert(5, old);
        drop(remove_wait_gate(&gates, 5));

        let fresh = gates.lock().unwrap().entry(5).or_default().clone();
        assert!(fresh.device.get().is_none());
        let _serial = fresh.serial.lock().unwrap();
        assert_eq!(fresh.cached_or_try_device(|| Some(31)).copied(), Some(31));
    }

    struct RegistryLockCheckingOwner {
        id: usize,
        gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>>,
        dropped_outside_lock: Arc<std::sync::atomic::AtomicBool>,
    }

    impl Drop for RegistryLockCheckingOwner {
        fn drop(&mut self) {
            self.dropped_outside_lock.store(self.gates.try_lock().is_ok(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn removed_before_execute_owner_drops_outside_registry_lock() {
        let gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>> = Arc::new(Mutex::new(HashMap::new()));
        let dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let state = Arc::new(BeforeExecuteQueue::default());
        {
            let _serial = state.serial.lock().unwrap();
            state.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
                id: 37,
                gates: gates.clone(),
                dropped_outside_lock: dropped_outside_lock.clone(),
            }));
        }
        gates.lock().unwrap().insert(7, state);
        drop(remove_wait_gate(&gates, 7));
        assert!(dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn retained_before_execute_queue_survives_concurrent_key_reuse() {
        let gates: Arc<Mutex<HashMap<usize, Arc<BeforeExecuteQueue<RegistryLockCheckingOwner>>>>> = Arc::new(Mutex::new(HashMap::new()));
        let old_dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let old = Arc::new(BeforeExecuteQueue::default());
        {
            let _serial = old.serial.lock().unwrap();
            old.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
                id: 41,
                gates: gates.clone(),
                dropped_outside_lock: old_dropped_outside_lock.clone(),
            }));
        }
        gates.lock().unwrap().insert(9, old.clone());

        let (retained_tx, retained_rx) = std::sync::mpsc::channel();
        let (reused_tx, reused_rx) = std::sync::mpsc::channel();
        let retained = std::thread::spawn(move || {
            let _serial = old.serial.lock().unwrap();
            let owner = old.cached_or_try_device(|| None).unwrap();
            retained_tx.send(owner.id).unwrap();
            reused_rx.recv().unwrap();
            assert_eq!(owner.id, 41);
        });

        assert_eq!(retained_rx.recv().unwrap(), 41);
        drop(remove_wait_gate(&gates, 9));
        assert!(!old_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));

        let fresh_dropped_outside_lock = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fresh = Arc::new(BeforeExecuteQueue::default());
        {
            let _serial = fresh.serial.lock().unwrap();
            let owner = fresh.cached_or_try_device(|| Some(RegistryLockCheckingOwner {
                id: 43,
                gates: gates.clone(),
                dropped_outside_lock: fresh_dropped_outside_lock.clone(),
            })).unwrap();
            assert_eq!(owner.id, 43);
        }
        gates.lock().unwrap().insert(9, fresh.clone());
        reused_tx.send(()).unwrap();
        retained.join().unwrap();
        assert!(old_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));

        drop(remove_wait_gate(&gates, 9));
        drop(fresh);
        assert!(fresh_dropped_outside_lock.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[derive(Clone)]
    struct FakeReceipt {
        fence: Arc<std::sync::atomic::AtomicU64>,
        value: u64,
    }

    fn fake_complete(receipt: &FakeReceipt) -> bool {
        receipt.fence.load(std::sync::atomic::Ordering::Relaxed) >= receipt.value
    }

    #[test]
    fn before_execute_timing_is_one_thread_local_activity_sample() {
        drop(take_before_execute_timing());
        assert!(!before_execute_timing_active());
        begin_before_execute_timing();
        begin_before_execute_timing();
        record_before_execute_timing(BeforeExecuteTiming {
            gate_wait: std::time::Duration::from_micros(3),
            calls: 1,
            device_cache_hits: 1,
            mapping_waits: 1,
            ..Default::default()
        });
        record_before_execute_timing(BeforeExecuteTiming {
            state: std::time::Duration::from_micros(7),
            calls: 1,
            device_queries: 1,
            reclaim_passes: 1,
            ..Default::default()
        });
        let timing = take_before_execute_timing().unwrap();
        assert_eq!(timing.gate_wait, std::time::Duration::from_micros(3));
        assert_eq!(timing.state, std::time::Duration::from_micros(7));
        assert_eq!((timing.calls, timing.device_cache_hits, timing.device_queries), (2, 1, 1));
        assert_eq!((timing.mapping_waits, timing.reclaim_passes), (1, 1));
        assert!(!before_execute_timing_active());
    }

    #[test]
    fn shared_view_epochs_cancel_retire_and_remain_monotonic() {
        let mut epochs = SharedViewEpochs::new();
        let cancelled = epochs.reserve();
        let retiring = epochs.reserve();
        assert!(cancelled.0 < retiring.0);
        epochs.cancel(cancelled);

        let fence = Arc::new(std::sync::atomic::AtomicU64::new(0));
        epochs.attach(retiring, FakeReceipt { fence: Arc::clone(&fence), value: 3 });
        assert!(!epochs.quiescent(fake_complete));
        fence.store(3, std::sync::atomic::Ordering::Relaxed);
        assert!(epochs.quiescent(fake_complete));
        assert!(epochs.reserve().0 > retiring.0, "retirement never reuses an epoch identity");
    }

    #[test]
    fn reused_queue_address_cannot_retire_an_old_epoch() {
        let mut epochs = SharedViewEpochs::new();
        let old_epoch = epochs.reserve();
        let old_generation_fence = Arc::new(std::sync::atomic::AtomicU64::new(0));
        epochs.attach(old_epoch, FakeReceipt { fence: Arc::clone(&old_generation_fence), value: 7 });

        // A new queue generation at the same numeric address owns another fence. Its progress
        // cannot satisfy the strong fence owner retained by the old epoch's receipt.
        let replacement_generation_fence = Arc::new(std::sync::atomic::AtomicU64::new(99));
        assert_eq!(replacement_generation_fence.load(std::sync::atomic::Ordering::Relaxed), 99);
        assert!(!epochs.quiescent(fake_complete));
        old_generation_fence.store(7, std::sync::atomic::Ordering::Relaxed);
        assert!(epochs.quiescent(fake_complete));
    }

    #[test]
    fn untracked_shared_view_epoch_never_becomes_quiescent() {
        let mut epochs = SharedViewEpochs::<FakeReceipt>::new();
        let epoch = epochs.reserve();
        epochs.poison(epoch);
        assert!(!epochs.quiescent(fake_complete));
    }

    #[test]
    fn disabled_tracking_cannot_authorize_descriptor_mutation() {
        let epochs = Mutex::new(SharedViewEpochs::<FakeReceipt>::new());
        let mut ran = false;
        assert!(with_quiescent_epochs(false, &epochs, fake_complete, || ran = true).is_none());
        assert!(!ran);
    }

    #[test]
    fn quiescent_mutation_excludes_new_reservations() {
        let epochs = Arc::new(Mutex::new(SharedViewEpochs::<FakeReceipt>::new()));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let mutation_epochs = Arc::clone(&epochs);
        let mutation = std::thread::spawn(move || {
            with_quiescent_epochs(true, &mutation_epochs, fake_complete, || {
                entered_tx.send(()).unwrap();
                release_rx.recv().unwrap();
            })
        });
        entered_rx.recv().unwrap();

        let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
        let (reserved_tx, reserved_rx) = std::sync::mpsc::channel();
        let reserve_epochs = Arc::clone(&epochs);
        let reserve = std::thread::spawn(move || {
            attempted_tx.send(()).unwrap();
            let epoch = reserve_epochs.lock().unwrap().reserve();
            reserved_tx.send(epoch).unwrap();
        });
        attempted_rx.recv().unwrap();
        assert!(reserved_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err());
        release_tx.send(()).unwrap();
        assert!(mutation.join().unwrap().is_some());
        assert_eq!(reserved_rx.recv().unwrap(), SharedViewEpoch(1));
        reserve.join().unwrap();
    }

    fn tracked_entry(resource: usize, pc_srv: u64) -> TrackedSrv {
        let mut words = [0u32; 8];
        words[0] = pc_srv as u32;
        words[1] = resource as u32;
        words[3] = 9 << 28;
        TrackedSrv {
            generation: 0, device: 7, resource, pc_srv, shared_srv: pc_srv + 1,
            index: pc_srv as u32, desc: Some(D3D12_SHADER_RESOURCE_VIEW_DESC::default()), words,
        }
    }

    fn srv_slot(heap_generation: u64, slot: u32) -> SrvSlot {
        SrvSlot { heap_generation, slot }
    }

    struct MutationOwner(Arc<std::sync::atomic::AtomicUsize>);

    impl Drop for MutationOwner {
        fn drop(&mut self) {
            assert!(TRACKED_SRV_WRITES.try_lock().is_ok(), "strong owner dropped under WRITE");
            assert!(TRACKED_SRVS.try_lock().is_ok(), "strong owner dropped under tracker lock");
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    struct UnwindMutationOwner {
        drops: Arc<std::sync::atomic::AtomicUsize>,
        unlocked: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Drop for UnwindMutationOwner {
        fn drop(&mut self) {
            use std::sync::TryLockError;
            let available = |mutex: &'static Mutex<()>| match mutex.try_lock() {
                Ok(guard) => { drop(guard); true }
                Err(TryLockError::Poisoned(error)) => { drop(error.into_inner()); true }
                Err(TryLockError::WouldBlock) => false,
            };
            let write = available(&TRACKED_SRV_WRITES) as usize;
            let tracker = match TRACKED_SRVS.try_lock() {
                Ok(guard) => { drop(guard); true }
                Err(TryLockError::Poisoned(error)) => { drop(error.into_inner()); true }
                Err(TryLockError::WouldBlock) => false,
            } as usize;
            self.unlocked.fetch_or(write | tracker << 1, std::sync::atomic::Ordering::Relaxed);
            self.drops.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn begin_mutation_test(entry: TrackedSrv, slot: SrvSlot) -> (u64, [u32; 8]) {
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
        let mut tracked = TrackedSrvs::default();
        tracked.write(slot, Some(entry));
        let current = tracked.by_slot[&slot];
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);
        (current.generation, current.words)
    }

    fn end_mutation_test() {
        TRACKED_SRVS.lock().unwrap().take();
        *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn exact_srv_mutation_revalidates_then_drops_owners_outside_inner_locks() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = srv_slot(60, 2);
        let (generation, words) = begin_mutation_test(tracked_entry(0x6010, 0xA0), slot);
        let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let result = with_exact_tracked_srv_mutation_on(
            slot,
            generation,
            |_, _| Some((snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))),
            |_| Some(words),
            |entry, _, _| {
                assert_eq!(entry.resource, 0x6010);
                assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "epoch was not held outermost");
                assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "WRITE was not held for mutation");
                assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed mutation");
                17
            },
        );
        assert_eq!(result, Some(17));
        assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
        end_mutation_test();
    }

    #[test]
    fn exact_srv_mutation_rejects_a_changed_generation_without_removing_it() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = srv_slot(61, 1);
        let (generation, words) = begin_mutation_test(tracked_entry(0x6110, 0xA4), slot);
        let old = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let result = with_exact_tracked_srv_mutation_on(
            slot,
            generation,
            |_, _| {
                // Model a hooked overwrite after the owners were acquired but before WRITE.
                TRACKED_SRVS.lock().unwrap().as_mut().unwrap().write(slot, Some(tracked_entry(0x6120, 0xA4)));
                Some((old, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops))))
            },
            |_| Some(words),
            |_, _, _| panic!("stale mutation ran"),
        );
        assert_eq!(result, None);
        let newer = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        assert_ne!(newer.generation, generation);
        assert_eq!(newer.resource, 0x6120);
        assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
        end_mutation_test();
    }

    #[test]
    fn exact_srv_mutation_forgets_raw_mismatch_or_missing_heap_backing() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for missing in [false, true] {
            let slot = srv_slot(62 + missing as u64, 0);
            let (generation, words) = begin_mutation_test(tracked_entry(0x6210, 0xA8), slot);
            let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
            let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut changed = words;
            changed[5] ^= 1;
            let result = with_exact_tracked_srv_mutation_on(
                slot,
                generation,
                |_, _| Some((snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))),
                |_| (!missing).then_some(changed),
                |_, _, _| panic!("invalid raw descriptor mutation ran"),
            );
            assert_eq!(result, None);
            assert!(!TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
            assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
            end_mutation_test();
        }
    }

    #[test]
    fn exact_srv_mutation_fails_closed_when_resource_or_heap_lease_is_gone() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = srv_slot(64, 0);
        let (generation, _) = begin_mutation_test(tracked_entry(0x6410, 0xAC), slot);
        let result = with_exact_tracked_srv_mutation_on(
            slot,
            generation,
            |_, _| None::<(TrackedSrv, (), ())>,
            |_| panic!("observed words without strong owners"),
            |_, _, _| panic!("mutation ran without strong owners"),
        );
        assert_eq!(result, None);
        assert!(TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
        end_mutation_test();
    }

    #[test]
    fn exact_srv_batch_deduplicates_and_revalidates_mixed_candidates_once() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        *SHARED_VIEW_EPOCHS.lock().unwrap() = SharedViewEpochs::new();
        let (a, b, c, d, e) = (
            srv_slot(70, 0), srv_slot(70, 1), srv_slot(70, 2), srv_slot(70, 3), srv_slot(70, 4),
        );
        let mut tracked = TrackedSrvs::default();
        for (slot, resource, pc) in [(a, 0xA010, 0xB0), (b, 0xB010, 0xB4), (c, 0xC010, 0xB8), (d, 0xD010, 0xBC), (e, 0xE010, 0xC0)] {
            tracked.write(slot, Some(tracked_entry(resource, pc)));
        }
        let old_b = tracked.by_slot[&b];
        let snapshots = tracked.by_slot.clone();
        tracked.write(b, Some(tracked_entry(0xB020, 0xB4)));
        let newer_b = tracked.by_slot[&b];
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);

        let candidates = [
            (a, snapshots[&a].generation),
            (a, snapshots[&a].generation),
            (b, old_b.generation),
            (c, snapshots[&c].generation),
            (d, snapshots[&d].generation),
            (e, snapshots[&e].generation),
        ];
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut lease_calls = Vec::new();
        let mut observations = 0;
        let result = with_exact_tracked_srv_mutations_on(
            &candidates,
            |slot, generation| {
                assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "lease escaped the batch epoch");
                assert!(TRACKED_SRV_WRITES.try_lock().is_ok(), "WRITE was taken while leasing owners");
                lease_calls.push((slot, generation));
                (slot != d).then(|| {
                    let snapshot = snapshots[&slot];
                    (snapshot, MutationOwner(Arc::clone(&drops)), MutationOwner(Arc::clone(&drops)))
                })
            },
            |slots| {
                observations += 1;
                assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "raw words were observed outside WRITE");
                assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed raw observation");
                assert_eq!(slots, &[(70, 0), (70, 1), (70, 2), (70, 4)]);
                let mut changed_c = snapshots[&c].words;
                changed_c[6] ^= 1;
                vec![Some(snapshots[&a].words), Some(old_b.words), Some(changed_c), Some(snapshots[&e].words)]
            },
            |valid| {
                assert!(SHARED_VIEW_EPOCHS.try_lock().is_err(), "batch mutation escaped its epoch");
                assert!(TRACKED_SRV_WRITES.try_lock().is_err(), "batch mutation escaped WRITE");
                assert!(TRACKED_SRVS.try_lock().is_ok(), "tracker lock crossed batch mutation");
                assert_eq!(valid.iter().map(|entry| entry.entry.resource).collect::<Vec<_>>(), vec![0xA010, 0xE010]);
                // Touch both strong-owner references: the batch exposes only validated owners.
                assert!(valid.iter().all(|entry| Arc::ptr_eq(&entry.resource.0, &entry.heap.0)));
                29
            },
        );
        assert_eq!(result, Some(29));
        assert_eq!(lease_calls, vec![
            (a, snapshots[&a].generation), (b, old_b.generation), (c, snapshots[&c].generation),
            (d, snapshots[&d].generation), (e, snapshots[&e].generation),
        ]);
        assert_eq!(observations, 1, "batch observed raw words more than once");
        assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 8, "strong owners did not drop after the batch");
        {
            let tracked = TRACKED_SRVS.lock().unwrap();
            let tracked = tracked.as_ref().unwrap();
            assert_eq!(tracked.by_slot[&b].generation, newer_b.generation, "stale generation removed its replacement");
            assert!(!tracked.by_slot.contains_key(&c), "raw mismatch remained tracked");
            assert!(tracked.by_slot.contains_key(&d), "missing lease removed a still-current candidate");
        }
        end_mutation_test();
    }

    #[test]
    fn exact_srv_batch_empty_or_tracking_disabled_does_no_work() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
        if !srv_tracking_enabled() {
            let candidate = [(srv_slot(80, 0), 1)];
            assert_eq!(with_exact_tracked_srv_mutations_on(
                &candidate,
                |_, _| panic!("tracking-disabled batch leased an owner"),
                |_| panic!("tracking-disabled batch observed words"),
                |_: &[ExactSrvMutation<'_, (), ()>]| panic!("tracking-disabled batch mutated"),
            ), None);
        }
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(with_exact_tracked_srv_mutations_on(
            &[],
            |_, _| panic!("empty batch leased an owner"),
            |_| panic!("empty batch observed words"),
            |_: &[ExactSrvMutation<'_, (), ()>]| panic!("empty batch mutated"),
        ), None);
        let slot = srv_slot(81, 0);
        let (generation, _) = begin_mutation_test(tracked_entry(0x8110, 0xD0), slot);
        let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        assert_eq!(with_exact_tracked_srv_mutations_on(
            &[(slot, generation)],
            |_, _| Some((snapshot, (), ())),
            |_| vec![None],
            |_: &[ExactSrvMutation<'_, (), ()>]| panic!("all-stale batch mutated"),
        ), None);
        assert!(!TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot.contains_key(&slot));
        end_mutation_test();
    }

    #[test]
    fn exact_srv_batch_unwind_drops_guards_before_strong_owners() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let slot = srv_slot(82, 0);
        let (generation, words) = begin_mutation_test(tracked_entry(0x8210, 0xD4), slot);
        let snapshot = TRACKED_SRVS.lock().unwrap().as_ref().unwrap().by_slot[&slot];
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let unlocked = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_exact_tracked_srv_mutations_on(
                &[(slot, generation)],
                |_, _| Some((
                    snapshot,
                    UnwindMutationOwner { drops: Arc::clone(&drops), unlocked: Arc::clone(&unlocked) },
                    UnwindMutationOwner { drops: Arc::clone(&drops), unlocked: Arc::clone(&unlocked) },
                )),
                |_| vec![Some(words)],
                |_| -> () { panic!("test batch unwind") },
            )
        }));
        assert!(outcome.is_err());
        assert_eq!(drops.load(std::sync::atomic::Ordering::Relaxed), 2);
        assert_eq!(unlocked.load(std::sync::atomic::Ordering::Relaxed), 3,
            "strong owners unwound before WRITE or tracker lock");
        TRACKED_SRV_WRITES.clear_poison();
        SHARED_VIEW_EPOCHS.clear_poison();
        end_mutation_test();
    }

    #[test]
    fn tracked_srv_copy_requires_exact_source_words() {
        let mut tracked = TrackedSrvs::default();
        let (source, copied, raw_changed) = (srv_slot(1, 0), srv_slot(2, 0), srv_slot(2, 1));
        tracked.write(source, Some(tracked_entry(10, 100)));
        let source_words = tracked.by_slot[&source].words;
        let mut copied_words = source_words;
        copied_words[0] = 21;
        tracked.copy_range(8, &[(source, 201, 202, 21, copied, true, source_words, copied_words)]);
        assert_eq!(tracked.by_slot[&copied].resource, 10);

        let mut changed_words = source_words;
        changed_words[1] ^= 1;
        tracked.copy_range(8, &[(source, 301, 302, 31, raw_changed, true, changed_words, copied_words)]);
        assert!(!tracked.by_slot.contains_key(&raw_changed));
        tracked.write(raw_changed, Some(tracked_entry(30, 300)));
        tracked.copy_range(8, &[(source, 301, 302, 31, raw_changed, false, source_words, copied_words)]);
        assert!(!tracked.by_slot.contains_key(&raw_changed), "an untrackable source clears the destination");
    }

    #[test]
    fn tracked_srv_reconciliation_invalidates_same_index_word_change() {
        let mut tracked = TrackedSrvs::default();
        let slot = srv_slot(1, 0);
        tracked.write(slot, Some(tracked_entry(10, 100)));
        let generation = tracked.by_slot[&slot].generation;
        let mut changed = tracked.by_slot[&slot].words;
        changed[1] ^= 1;
        assert_eq!(changed[0], tracked.by_slot[&slot].words[0], "the PC descriptor index is unchanged");
        assert!(tracked.reconcile_observed(&[(slot, generation, Some(changed))]).is_empty());
        assert!(tracked.by_slot.is_empty(), "all eight console words identify the logical descriptor");
    }

    #[test]
    fn tracked_srv_reconciliation_rejects_cross_heap_local_index_collision() {
        let mut tracked = TrackedSrvs::default();
        let (source, destination) = (srv_slot(1, 3), srv_slot(2, 3));
        tracked.write(source, Some(tracked_entry(10, 6)));
        tracked.write(destination, Some(tracked_entry(20, 6)));
        let generation = tracked.by_slot[&destination].generation;
        let copied_words = tracked.by_slot[&source].words;
        assert_eq!(copied_words[0], tracked.by_slot[&destination].words[0], "fallback heaps repeat local index 2*k");
        assert!(tracked.reconcile_observed(&[(destination, generation, Some(copied_words))]).is_empty());
        assert!(!tracked.by_slot.contains_key(&destination));
        assert!(tracked.by_slot.contains_key(&source));
    }

    #[test]
    fn tracked_srv_reconciliation_does_not_remove_a_newer_generation() {
        let mut tracked = TrackedSrvs::default();
        let slot = srv_slot(1, 4);
        tracked.write(slot, Some(tracked_entry(10, 8)));
        let observed_generation = tracked.by_slot[&slot].generation;
        tracked.write(slot, Some(tracked_entry(20, 8)));
        let stale_words = tracked_entry(10, 8).words;
        assert!(tracked.reconcile_observed(&[(slot, observed_generation, Some(stale_words))]).is_empty());
        assert_eq!(tracked.by_slot[&slot].resource, 20);
    }

    #[test]
    fn tracked_srv_global_cleanup_hooks_are_gated_and_exact() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        PLACED_TEXTURES.lock().unwrap().get_or_insert_with(HashSet::new).extend([10, 20]);
        let (heap_40, heap_41) = (srv_slot(40, 0), srv_slot(41, 0));
        let mut tracked = TrackedSrvs::default();
        tracked.write(heap_40, Some(tracked_entry(10, 100)));
        tracked.write(heap_41, Some(tracked_entry(20, 200)));
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);
        forget_srv_heap(40);
        forget(20);
        assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
        PLACED_TEXTURES.lock().unwrap().as_mut().unwrap().remove(&10);
        TRACKED_SRVS.lock().unwrap().take();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn tracked_srv_lease_excludes_final_release_and_locked_cleanup() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        let slot = srv_slot(52, 3);
        let mut tracked = TrackedSrvs::default();
        tracked.write(slot, Some(tracked_entry(0x5210, 0x80)));
        let generation = tracked.by_slot[&slot].generation;
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);

        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (continue_tx, continue_rx) = std::sync::mpsc::channel();
        let lease = std::thread::spawn(move || {
            lease_tracked_srv_resource_with(slot, generation, |resource| {
                entered_tx.send(()).unwrap();
                continue_rx.recv().unwrap();
                Some(resource)
            })
            .map(|(entry, owner)| (entry.resource, owner))
        });
        entered_rx.recv().unwrap();

        let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
        let (released_tx, released_rx) = std::sync::mpsc::channel();
        let release = std::thread::spawn(move || {
            attempted_tx.send(()).unwrap();
            let _lifetime = lock_tracked_srv_lifetime();
            released_tx.send(()).unwrap();
        });
        attempted_rx.recv().unwrap();
        assert!(released_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
            "final Release crossed a resource lease in progress");
        continue_tx.send(()).unwrap();
        assert_eq!(lease.join().unwrap(), Some((0x5210, 0x5210)));
        released_rx.recv().unwrap();
        release.join().unwrap();

        let lifetime = lock_tracked_srv_lifetime();
        forget_tracked_after_resource_release(0x5210, lifetime.as_ref());
        assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
        drop(lifetime);
        TRACKED_SRVS.lock().unwrap().take();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn descriptor_write_allows_nonfinal_release_before_concurrent_lease() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        let slot = srv_slot(53, 2);
        let mut tracked = TrackedSrvs::default();
        tracked.write(slot, Some(tracked_entry(0x5310, 0x84)));
        let generation = tracked.by_slot[&slot].generation;
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);

        let (release_entered_tx, release_entered_rx) = std::sync::mpsc::channel();
        let (finish_release_tx, finish_release_rx) = std::sync::mpsc::channel();
        let (drop_write_tx, drop_write_rx) = std::sync::mpsc::channel();
        let hook = std::thread::spawn(move || {
            let _write = lock_tracked_srv_write();
            // Model a driver temporary Release reentering while a descriptor hook holds WRITE.
            // A non-final Release takes only LIFETIME, then returns to the hook.
            let lifetime = lock_tracked_srv_lifetime();
            release_entered_tx.send(()).unwrap();
            finish_release_rx.recv().unwrap();
            drop(lifetime);
            drop_write_rx.recv().unwrap();
        });
        release_entered_rx.recv().unwrap();

        let (attempted_tx, attempted_rx) = std::sync::mpsc::channel();
        let (leased_tx, leased_rx) = std::sync::mpsc::channel();
        let lease = std::thread::spawn(move || {
            attempted_tx.send(()).unwrap();
            let leased = lease_tracked_srv_resource_with(slot, generation, Some)
                .map(|(entry, owner)| (entry.resource, owner));
            leased_tx.send(leased).unwrap();
        });
        attempted_rx.recv().unwrap();
        assert!(leased_rx.recv_timeout(std::time::Duration::from_millis(50)).is_err(),
            "a lease crossed the resource Release lifetime gate");
        finish_release_tx.send(()).unwrap();
        assert_eq!(leased_rx.recv().unwrap(), Some((0x5310, 0x5310)),
            "lease acquisition waited for the descriptor-write gate and deadlocked the hook");
        lease.join().unwrap();
        drop_write_tx.send(()).unwrap();
        hook.join().unwrap();

        let lifetime = lock_tracked_srv_lifetime();
        forget_tracked_after_resource_release(0x5310, lifetime.as_ref());
        drop(lifetime);
        TRACKED_SRVS.lock().unwrap().take();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn descriptor_heap_final_cleanup_does_not_invert_reentrant_write_order() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        let slot = srv_slot(55, 0);
        let mut tracked = TrackedSrvs::default();
        tracked.write(slot, Some(tracked_entry(0x5510, 0x90)));
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);

        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (clean_tx, clean_rx) = std::sync::mpsc::channel();
        let (cleaned_tx, cleaned_rx) = std::sync::mpsc::channel();
        let final_release = std::thread::spawn(move || {
            let lifetime = super::super::console_heap::lock_lifetime();
            held_tx.send(()).unwrap();
            clean_rx.recv().unwrap();
            forget_srv_heap_after_release(55, lifetime.as_ref());
            cleaned_tx.send(()).unwrap();
            drop(lifetime);
        });
        held_rx.recv().unwrap();
        let (write_tx, write_rx) = std::sync::mpsc::channel();
        let (drop_tx, drop_rx) = std::sync::mpsc::channel();
        let hook = std::thread::spawn(move || {
            let _write = lock_tracked_srv_write();
            write_tx.send(()).unwrap();
            let lifetime = super::super::console_heap::lock_lifetime();
            drop(lifetime);
            drop_rx.recv().unwrap();
        });
        write_rx.recv().unwrap();
        clean_tx.send(()).unwrap();
        cleaned_rx.recv_timeout(std::time::Duration::from_secs(1)).expect("final cleanup must not wait for WRITE");
        final_release.join().unwrap();
        drop_tx.send(()).unwrap();
        hook.join().unwrap();
        assert!(TRACKED_SRVS.lock().unwrap().as_ref().is_some_and(|tracked| tracked.by_slot.is_empty()));
        TRACKED_SRVS.lock().unwrap().take();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn final_release_cleanup_does_not_wait_for_unrelated_descriptor_write() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        SRV_TRACKING_FOR_TEST.store(true, std::sync::atomic::Ordering::Relaxed);
        let (slot_a, slot_b) = (srv_slot(54, 0), srv_slot(54, 1));
        let mut tracked = TrackedSrvs::default();
        tracked.write(slot_a, Some(tracked_entry(0x5410, 0x88)));
        tracked.write(slot_b, Some(tracked_entry(0x5420, 0x8c)));
        *TRACKED_SRVS.lock().unwrap() = Some(tracked);

        let (lifetime_held_tx, lifetime_held_rx) = std::sync::mpsc::channel();
        let (clean_tx, clean_rx) = std::sync::mpsc::channel();
        let (cleaned_tx, cleaned_rx) = std::sync::mpsc::channel();
        let final_release = std::thread::spawn(move || {
            let lifetime = lock_tracked_srv_lifetime();
            lifetime_held_tx.send(()).unwrap();
            clean_rx.recv().unwrap();
            forget_tracked_after_resource_release(0x5410, lifetime.as_ref());
            cleaned_tx.send(()).unwrap();
            drop(lifetime);
        });
        lifetime_held_rx.recv().unwrap();

        let (write_held_tx, write_held_rx) = std::sync::mpsc::channel();
        let (release_attempted_tx, release_attempted_rx) = std::sync::mpsc::channel();
        let (release_returned_tx, release_returned_rx) = std::sync::mpsc::channel();
        let (drop_write_tx, drop_write_rx) = std::sync::mpsc::channel();
        let unrelated_hook = std::thread::spawn(move || {
            let _write = lock_tracked_srv_write();
            write_held_tx.send(()).unwrap();
            // Model resource B's driver call making a temporary Release while WRITE is held.
            release_attempted_tx.send(()).unwrap();
            let lifetime = lock_tracked_srv_lifetime();
            release_returned_tx.send(()).unwrap();
            drop(lifetime);
            drop_write_rx.recv().unwrap();
        });
        write_held_rx.recv().unwrap();
        release_attempted_rx.recv().unwrap();

        clean_tx.send(()).unwrap();
        cleaned_rx.recv_timeout(std::time::Duration::from_secs(1)).expect(
            "resource A final cleanup waited for WRITE while resource B Release waited for LIFETIME",
        );
        final_release.join().unwrap();
        release_returned_rx.recv().unwrap();
        drop_write_tx.send(()).unwrap();
        unrelated_hook.join().unwrap();

        {
            let tracked = TRACKED_SRVS.lock().unwrap();
            let tracked = tracked.as_ref().unwrap();
            assert!(!tracked.by_slot.contains_key(&slot_a));
            assert_eq!(tracked.by_slot[&slot_b].resource, 0x5420);
        }
        TRACKED_SRVS.lock().unwrap().take();
        SRV_TRACKING_FOR_TEST.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn title_queue_mapping_wait_reservation_is_monotonic_and_per_queue() {
        let waited = HashMap::from([(1, 4), (2, 3)]);
        assert!(!needs_page_wait(&waited, 3, 0));
        assert!(needs_page_wait(&waited, 3, 4));
        assert!(!needs_page_wait(&waited, 1, 4));
        assert!(!needs_page_wait(&waited, 1, 3));
        assert!(needs_page_wait(&waited, 2, 4));
        assert!(needs_page_wait(&waited, 1, 5));
    }

    use std::time::{Duration, Instant};

    const MIB: usize = 1 << 20;

    /// The levels of a texture with lazy levels: a group of tiles for each level with tiles of its
    /// own and one for the packed levels; a level past the last standard one is in the packed
    /// group; a tiling that does not add up to the resource's tiles gives none.
    #[test]
    fn the_tiles_of_a_texture_are_grouped_by_its_levels() {
        // 2048x2048 BC7, 12 levels: 64, 16, 4, 1 tiles and 1 for the 8 packed levels
        let l = Levels::new(&[(0, 64), (64, 16), (80, 4), (84, 1)], Some((85, 1)), 86, 12).unwrap();
        assert_eq!(l.groups, vec![(0, 0, 64, false), (1, 64, 16, false), (2, 80, 4, false), (3, 84, 1, false), (4, 85, 1, false)]);
        assert_eq!((0..12).map(|i| l.group_of(i)).collect::<Vec<_>>(), [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4]);
        assert_eq!((l.levels_of(0), l.levels_of(3), l.levels_of(4)), (0..1, 3..4, 4..12));
        // all of it packed: one group
        let small = Levels::new(&[], Some((0, 1)), 1, 5).unwrap();
        assert_eq!((small.group_of(0), small.group_of(4), small.levels_of(0)), (0, 0, 0..5));
        // no packed levels: the last level's group ends at the texture's levels
        let plain = Levels::new(&[(0, 4), (4, 1)], None, 5, 2).unwrap();
        assert_eq!((plain.group_of(1), plain.levels_of(1)), (1, 1..2));
        // a gap, an overlap, a tile count that is not the resource's, nothing at all
        assert_eq!(Levels::new(&[(0, 4), (5, 1)], None, 6, 2), None);
        assert_eq!(Levels::new(&[(0, 4), (3, 2)], None, 5, 2), None);
        assert_eq!(Levels::new(&[(0, 4), (4, 1)], None, 6, 2), None);
        assert_eq!(Levels::new(&[(0, 4), (4, 0)], None, 4, 2), None);
        assert_eq!(Levels::new(&[], None, 0, 1), None);
    }

    #[test]
    fn level_tile_owners_round_trip_through_a_deferred_unmap() {
        let mut levels = Levels::new(&[(0, 2), (2, 1)], None, 3, 2).unwrap();
        levels.group_tiles[0] = (vec![0x1000, 0x2000], vec![(0x3000, 0)]);
        levels.group_tiles[1] = (vec![0x4000], Vec::new());
        let expected = levels.group_tiles.clone();

        let held = take_level_tiles(Some(&mut levels));
        assert_eq!(held, expected);
        assert!(levels.group_tiles.iter().all(|(used, extra)| used.is_empty() && extra.is_empty()));

        levels.group_tiles = held;
        assert_eq!(levels.group_tiles, expected, "cancelling a deferred unmap restores every group owner");
    }

    #[test]
    fn resource_release_takes_every_level_group_owner() {
        let mut levels = Levels::new(&[(0, 1), (1, 1)], Some((2, 1)), 3, 4).unwrap();
        levels.group_tiles[0].0.push(0x1000);
        levels.group_tiles[1].1.push((0x2000, 1));
        levels.group_tiles[2].0.push(0x3000);

        let released = take_level_tiles(Some(&mut levels));
        let used: Vec<_> = released.iter().flat_map(|owners| owners.0.iter().copied()).collect();
        let extra: Vec<_> = released.iter().flat_map(|owners| owners.1.iter().copied()).collect();
        assert_eq!(used, [0x1000, 0x3000]);
        assert_eq!(extra, [(0x2000, 1)]);
        assert!(levels.group_tiles.iter().all(|(used, extra)| used.is_empty() && extra.is_empty()));
    }

    #[test]
    fn page_split_kinds_and_largest_owners() {
        assert_eq!(page_kind(0, false), 0);
        assert_eq!(page_kind(0, true), 1);
        assert_eq!(page_kind(0x1, false), 2, "render target");
        assert_eq!(page_kind(0x4, true), 2, "UAV");
        assert_eq!(page_kind(0x2 | 0x8, false), 3, "depth, even with SRVs denied");
        assert_eq!(largest(vec![(3, 'a'), (9, 'b'), (1, 'c'), (5, 'd')], 2), vec![(9, 'b'), (5, 'd')]);
        assert_eq!(largest(vec![(3, 'a')], 5), vec![(3, 'a')]);
        let levels = vec![(vec![1, 2], vec![(3, 0)]), (Vec::new(), vec![(4, 1)])];
        assert_eq!(held_pages(&[5], &[], &levels), 5, "the level groups' pages count too");

        // two textures on the same four pages, the second a render target over the first, which
        // has two extra tiles of its own; one page no texture uses any more
        let page = |users, kinds| Page { tile: (0, 0), users, idle_since: None, kinds };
        let (sampled, target) = (1u8 << page_kind(0, false), 1u8 << page_kind(0x1, false));
        let mut own: HashMap<usize, Page> = (0..4).map(|i| (i * PAGE, page(2, sampled | target))).collect();
        own.insert(9 * PAGE, page(0, sampled));
        let extra: HashMap<(usize, usize), Page> = (4..6).map(|i| ((0, i), page(1, sampled))).collect();
        let first: Vec<usize> = (0..4).map(|i| i * PAGE).collect();
        let first_extra: Vec<(usize, usize)> = (4..6).map(|i| (0, i)).collect();
        let per_texture = held_pages(&first, &first_extra, &[]) + held_pages(&first, &[], &[]);
        let mut once = KindSplit::default();
        once.add(own.values(), extra.values());
        assert_eq!(per_texture, 10);
        assert_eq!(once.by_kind[0], 6, "the sampled texture's pages once: its four shared and two extra");
        assert_eq!(once.by_kind[2], 4, "the target's pages once");
        let shared_per_texture = 2 * held_pages(&first, &[], &[]);
        assert_eq!(once.both, shared_per_texture / 2, "each shared page once, not once for each texture on it");
        assert_eq!(once.extra, 2, "the extra tiles count");
        assert_eq!(once.by_kind[1] + once.by_kind[3], 0);

        // why a sampled texture has all its pages: its shape first, then level pages
        let d = |dim: D3D12_RESOURCE_DIMENSION, depth: u16, samples: u32, flags: D3D12_RESOURCE_FLAGS| D3D12_RESOURCE_DESC {
            Dimension: dim,
            DepthOrArraySize: depth,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            Flags: flags,
            ..Default::default()
        };
        let plain = d(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 1, D3D12_RESOURCE_FLAG_NONE);
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&plain, false, false) as usize], "XCL_TEXTURE_LEVEL_PAGES off");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&plain, true, false) as usize], "its level tiling");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&plain, false, true) as usize], "placed as GPU-owned");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&d(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 6, 1, D3D12_RESOURCE_FLAG_NONE), false, false) as usize], "array or cube");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&d(D3D12_RESOURCE_DIMENSION_TEXTURE3D, 8, 1, D3D12_RESOURCE_FLAG_NONE), false, false) as usize], "3D");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&d(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 4, D3D12_RESOURCE_FLAG_NONE), false, false) as usize], "multisampled");
        assert_eq!(ALL_PAGES_WHY[all_pages_why(&d(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1, 1, D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE), false, false) as usize], "flags");
    }

    /// The governor's words for what keeps the pool heaps (`pool_hold_text`): MB of pages.
    #[test]
    fn the_pool_hold_words_say_free_cooling_stranded_and_idle_in_mb() {
        let c = PoolClass { heaps: 40, empty: 1, free: 160, cooling: 32, thin: 3, stranded: 48 };
        assert_eq!(
            pool_hold_words(&c, 64, 16, Some((12, 4))),
            "target pools held MB: 40 heaps (1 empty; made while short: 12 of 4 MiB), free 10, cooling 2, 3 of it in 3 heaps under a quarter used; idle pages kept for their address 4 (of withdrawn targets 1)"
        );
        assert!(pool_hold_words(&c, 0, 0, None).contains("(1 empty; made while short: off)"));
    }

    /// `XCL_VRAM_POOL_MB_SHORT`: 0 is off, a size of `POOL_MBS` is taken, anything else is 4.
    #[test]
    fn the_short_pool_size_is_one_of_the_pool_sizes_or_4() {
        assert_eq!(pool_mb_short_of(None), Some(4));
        assert_eq!(pool_mb_short_of(Some("0")), None);
        assert_eq!(pool_mb_short_of(Some(" 8 ")), Some(8));
        assert_eq!(pool_mb_short_of(Some("5")), Some(4));
        assert_eq!(pool_mb_short_of(Some("x")), Some(4));
    }

    /// The pool line's classes: free and cooling tiles by heap, empty heaps apart, and the
    /// memory stranded in heaps under a quarter used.
    #[test]
    fn tile_pool_class_split_counts_free_cooling_and_thin_heaps() {
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        pool.add_heap_at(0, 8, false);
        pool.add_heap_at(1, 8, true);
        pool.add_heap_at(2, 8, true);
        // heap 0 (hot): 7 of 8 tiles taken; heap 1 (sampled): 1 taken, then given back to
        // cooling; heap 2 (sampled): 2 taken, 1 of them given back to cooling
        let hot = pool.take_batch(7, Some(0), false, t0, 8, || None).unwrap();
        let one = pool.take_batch(1, Some(1), true, t0, 8, || None).unwrap();
        let two = pool.take_batch(2, Some(2), true, t0, 8, || None).unwrap();
        assert_eq!((one[0].0, two[0].0, two[1].0), (1, 2, 2));
        pool.push_cooling(one[0], t0);
        pool.push_cooling(two[0], t0);
        assert_eq!(hot.len(), 7);
        let [h, s] = pool.class_split();
        assert_eq!(h, PoolClass { heaps: 1, empty: 0, free: 1, cooling: 0, thin: 0, stranded: 0 });
        assert_eq!(s.heaps, 2);
        assert_eq!(s.empty, 1, "a heap whose only tile is cooling is empty");
        assert_eq!((s.free, s.cooling), (7 + 6, 2));
        assert_eq!((s.thin, s.stranded), (1, 7), "1 of 8 tiles used: under a quarter");
    }

    #[test]
    fn test_mapping_observation_includes_level_group_owners() {
        let mut levels = Levels::new(&[(0, 1)], Some((1, 1)), 2, 2).unwrap();
        levels.group_tiles[0].0.push(0x1000);
        levels.group_tiles[1].1.push((0x2000, 1));
        let target = Target {
            va: 0x1000,
            console_bytes: None,
            total: 2,
            mapped: true,
            mapping_mark: 0,
            used: Vec::new(),
            used_extra: Vec::new(),
            levels: Some(levels),
            texels: None,
            recycle: None,
            desc: Default::default(),
            why_all: 0,
            gpu_owned: false,
        };

        assert_eq!(target_page_keys(&target), (vec![0x1000], vec![(0x2000, 1)]));
    }

    #[test]
    fn residency_classes_put_hot_heaps_above_the_default_and_sampled_below() {
        // (the values are unsigned: the windows crate holds them in an i32)
        let p = |r: D3D12_RESIDENCY_PRIORITY| r.0 as u32;
        let normal = p(D3D12_RESIDENCY_PRIORITY_NORMAL);
        for mode in [1, 2] {
            assert!(p(Residency::Hot.priority_in(mode)) > normal);
            assert!(p(Residency::Cold.priority_in(mode)) < normal);
            // (no class asks for MAXIMUM: the GPU_UPLOAD segment's XCL_UMA_UPLOAD_PRIORITY stays first)
            assert!(p(Residency::Hot.priority_in(mode)) < p(D3D12_RESIDENCY_PRIORITY_MAXIMUM));
        }
        assert!(p(Residency::Sampled.priority_in(1)) < normal, "XCL_VRAM_PRIORITY=1: sampled pages low, as own19");
        assert_eq!(p(Residency::Sampled.priority_in(2)), normal, "XCL_VRAM_PRIORITY=2: sampled pages beside the title's own");
        assert_eq!([None, Some("0"), Some(" 1"), Some("2"), Some("7")].map(priority_mode_of), [2, 0, 1, 2, 2]);
        // a texture the GPU renders to or writes is never in the sampled class
        assert!(!sampled_class(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32));
        assert!(!sampled_class(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 as u32));
        assert!(!sampled_class(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 as u32));
        assert_eq!(sampled_class(0), residency_priorities());
    }

    #[test]
    fn shared_page_identity_is_the_title_address_not_allocation_class() {
        let mut pages = HashMap::new();
        for _evictable in [false, true] {
            pages
                .entry(0x1000)
                .and_modify(|page: &mut Page| page.users += 1)
                .or_insert(Page { tile: (0, 1), users: 1, idle_since: None, kinds: 1 });
        }

        // Both policies share one page. `heap_evictable` is only a packing hint for fresh tiles;
        // future eviction must inspect live page owners rather than trusting the heap class.
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[&0x1000].users, 2);
        assert_eq!(pages[&0x1000].tile, (0, 1));
    }

    #[test]
    fn packed_console_3d_mip_tails_use_the_detile_upload_path() {
        fn desc(
            dimension: u32,
            width: u64,
            height: u32,
            depth: u16,
            mips: u16,
            format: u32,
            layout: u32,
        ) -> D3D12_RESOURCE_DESC {
            let mut bytes = [0u8; 0x38];
            bytes[0..4].copy_from_slice(&dimension.to_le_bytes());
            bytes[0x10..0x18].copy_from_slice(&width.to_le_bytes());
            bytes[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
            bytes[0x1C..0x1E].copy_from_slice(&depth.to_le_bytes());
            bytes[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
            bytes[0x20..0x24].copy_from_slice(&format.to_le_bytes());
            bytes[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            bytes[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
            unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const D3D12_RESOURCE_DESC) }
        }

        let packed_3d = desc(4, 64, 64, 64, 4, 28, 0x105);
        assert!(console_has_packed_3d_mips(&packed_3d));
        let single_mip_3d = desc(4, 64, 64, 64, 1, 28, 0x105);
        assert!(!console_has_packed_3d_mips(&single_mip_3d));
        let packed_2d = desc(3, 64, 64, 1, 7, 28, 0x105);
        assert!(!console_has_packed_3d_mips(&packed_2d));
    }

    /// One call per heap: its tiles in runs, the other heaps' skipped.
    #[test]
    fn tile_ranges_per_heap() {
        let tiles = [(0, 5), (0, 6), (1, 0), (1, 1), (0, 9), (0, 10), (0, 11)];
        assert_eq!(heap_ranges(0, &tiles), [(true, 5, 2), (false, 0, 2), (true, 9, 3)]);
        assert_eq!(heap_ranges(1, &tiles), [(false, 0, 2), (true, 0, 2), (false, 0, 3)]);
        assert_eq!(heap_ranges_trimmed(1, &tiles), [(false, 0, 2), (true, 0, 2)]);
        // shared pages out of order: runs break where the tiles do
        assert_eq!(heap_ranges(0, &[(0, 3), (0, 1), (0, 2)]), [(true, 3, 1), (true, 1, 2)]);
    }

    /// Streaming churn across 100+ 64 MiB pool heaps: cooling tiles returned in interleaved
    /// cross-heap order are regrouped per heap and sorted into contiguous ascending runs, so new
    /// textures stay inside 1 pool heap (1 UpdateTileMappings call, 1 contiguous range) instead of
    /// scattering across dozens of heaps.
    #[test]
    fn tile_pool_keeps_churned_allocations_in_single_heap_and_contiguous() {
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        let heaps_made = std::cell::Cell::new(0u32);
        let mut make = || {
            let h = heaps_made.get();
            heaps_made.set(h + 1);
            Some(h)
        };

        // Fill 100 pools (64 tiles each for a fast unit test, same multi-heap topology as 1024).
        const P: u32 = 64;
        let mut live: Vec<Vec<Tile>> = Vec::new();
        for _ in 0..100 {
            live.push(pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap());
        }
        assert_eq!(heaps_made.get(), 100);
        assert_eq!(pool.free_total, 0);

        // Free 32 tiles from every pool in interleaved round-robin order (worst-case churn across
        // all 100 pools in `cooling`).
        for tile_idx in 0..32usize {
            for h in 0..100usize {
                pool.push_cooling(live[h][tile_idx], t0);
            }
        }
        assert_eq!(pool.cooling.len(), 3200);

        // After COOL, allocating 100 textures of 32 tiles each must:
        // - allocate ZERO new heaps,
        // - place EVERY texture into exactly 1 single pool heap (1 UpdateTileMappings call),
        // - yield 1 single contiguous tile range (0..32) per texture!
        let t1 = t0 + COOL + Duration::from_millis(1);
        for _ in 0..100 {
            let alloc = pool.take_batch(32, None, false, t1, P, &mut make).unwrap();
            assert_eq!(alloc.len(), 32);
            let h0 = alloc[0].0;
            assert!(alloc.iter().all(|&(h, _)| h == h0), "texture scattered across multiple heaps");
            let ranges = heap_ranges_trimmed(h0, &alloc);
            assert_eq!(ranges, [(true, 0, 32)], "expected 1 contiguous ascending range");
        }
        assert_eq!(heaps_made.get(), 100, "must reuse cooled tiles without making new heaps");
        assert_eq!(pool.free_total, 0);

        // Partial overlap preference: if heap 7 has free tiles and preferred=Some(7), use heap 7.
        for t in 10..18u32 {
            pool.push_cooling((7, t), t1);
            pool.push_cooling((3, t), t1);
        }
        let t2 = t1 + COOL + Duration::from_millis(1);
        let pref = pool.take_batch(8, Some(7), false, t2, P, &mut make).unwrap();
        assert!(pref.iter().all(|&(h, _)| h == 7), "preferred heap should be chosen");
        assert_eq!(heap_ranges_trimmed(7, &pref), [(true, 10, 8)]);

        // Rollback on OOM: requesting more tiles than available when make_heap fails returns every
        // popped tile cleanly so free_total is preserved.
        assert_eq!(pool.free_total, 8);
        let fail = pool.take_batch(16, None, false, t2, P, || None);
        assert!(fail.is_none());
        assert_eq!(pool.free_total, 8, "OOM rollback must return all popped tiles");
    }

    /// A pool heap is reclaimed once every tile of it is free and cooled – not while one is in
    /// use or cooling – and no tile of it is handed out after that until a new heap takes its
    /// slot: not as `preferred`, not for a tile of it that comes back to the pool.
    #[test]
    fn tile_pool_never_hands_out_tiles_of_reclaimed_heaps() {
        let t0 = Instant::now();
        const P: u32 = 4;
        let mut pool = TilePool::new();
        let free_slots = std::cell::RefCell::new(Vec::new());
        let made = std::cell::RefCell::new(Vec::new());
        let mut make = || {
            let h = free_slots.borrow_mut().pop().unwrap_or(made.borrow().iter().max().map_or(0, |m| m + 1));
            made.borrow_mut().push(h);
            Some(h)
        };
        let a = pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap();
        let b = pool.take_batch(P as usize, None, false, t0, P, &mut make).unwrap();
        let c = pool.take_batch(2, None, false, t0, P, &mut make).unwrap();
        assert_eq!(*made.borrow(), [0, 1, 2]);
        assert!(a.iter().all(|t| t.0 == 0) && b.iter().all(|t| t.0 == 1) && c.iter().all(|t| t.0 == 2));
        assert!(pool.reclaim_empty_heaps(0).is_empty(), "heap 2 has 2 tiles in use");

        // heap 0 given back whole, heap 1 but one tile
        for &t in &a {
            pool.push_cooling(t, t0);
        }
        for &t in &b[1..] {
            pool.push_cooling(t, t0);
        }
        pool.drain_cooling(t0 + COOL / 2);
        assert!(pool.reclaim_empty_heaps(0).is_empty(), "heap 0's tiles are still cooling");
        pool.drain_cooling(t0 + COOL);
        assert_eq!(pool.reclaim_empty_heaps(0), [0], "heap 1 has a tile in use");
        assert_eq!(pool.free_total, 3 + 2, "heap 1's 3 and heap 2's 2 free tiles, heap 0's gone");
        assert!(pool.reclaim_empty_heaps(0).is_empty(), "reclaimed once");
        free_slots.borrow_mut().push(0);

        // a tile of heap 0 that came back (none should) is not handed out
        pool.push_cooling((0, 1), t0);
        pool.drain_cooling(t0 + COOL);
        pool.return_tiles(&[(0, 2)]);
        assert_eq!(pool.free_total, 5);

        // heap 0 is never picked, also as the heap the texture's other pages are on
        let t1 = t0 + COOL;
        let d = pool.take_batch(5, Some(0), false, t1, P, &mut make).unwrap();
        assert!(d.iter().all(|t| t.0 == 1 || t.0 == 2), "{d:?}");
        assert_eq!(made.borrow().len(), 3, "no heap made while the pool had tiles");
        // the next heap takes the slot given back, with all its tiles free
        let e = pool.take_batch(2, None, false, t1, P, &mut make).unwrap();
        assert_eq!(*made.borrow(), [0, 1, 2, 0]);
        assert_eq!(e, [(0, 0), (0, 1)]);
        assert_eq!(pool.free_total, P as usize - 2);
    }

    #[test]
    fn tile_pool_keeps_evictable_and_pinned_tiles_in_separate_heaps() {
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        let next_slot = std::cell::Cell::new(0u32);
        let mut alloc_slot = || {
            let slot = next_slot.get();
            next_slot.set(slot + 1);
            Some(slot)
        };

        const P: u32 = 64;
        let evictable = pool.take_batch(32, None, true, t0, P, &mut alloc_slot).unwrap();
        let pinned = pool.take_batch(32, None, false, t0, P, &mut alloc_slot).unwrap();
        let evictable_again = pool.take_batch(32, None, true, t0, P, &mut alloc_slot).unwrap();

        assert!(evictable.iter().chain(&evictable_again).all(|&(h, _)| h == evictable[0].0));
        assert!(pinned.iter().all(|&(h, _)| h == pinned[0].0));
        assert_ne!(evictable[0].0, pinned[0].0, "allocation classes must not share a pool heap");
    }

    /// A pool heap of class `evictable` at slot `h` with its first `used` tiles taken.
    fn heap_with(pool: &mut TilePool, h: u32, used: u32, p: u32, evictable: bool) {
        pool.add_heap_at(h, p, evictable);
        let tiles = &mut pool.free_by_heap[h as usize];
        tiles.truncate((p - used) as usize);
        pool.free_total -= used as usize;
    }

    /// The governor's 10 s words on the heaps by use and what keeps the thin ones (`pool_hold_text`).
    #[test]
    fn the_heaps_by_use_and_what_keeps_the_thin_ones() {
        const P: u32 = 64;
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        heap_with(&mut pool, 0, 0, P, false); // empty
        heap_with(&mut pool, 1, 4, P, false); // 1/16
        heap_with(&mut pool, 2, 10, P, true); // under 1/4
        heap_with(&mut pool, 3, 30, P, false); // under 1/2
        heap_with(&mut pool, 4, 60, P, false); // more
        pool.add_heap_at(5, P, false);
        pool.reclaim_empty_heaps(0).iter().for_each(|_| {});
        assert_eq!(pool.histogram(), [0, 1, 1, 1, 1], "reclaimed heaps are not counted");
        // each bound is inclusive ("up to"), as the words say: 4 is 1/16, 16 is 1/4, 32 is 1/2 of 64
        assert_eq!([0, 4, 5, 16, 17, 32, 33, 64].map(|u| occupancy_bucket(u, 64)), [0, 1, 2, 2, 3, 3, 4, 4]);
        // heap 1: two sampled pages, one target page, one idle; heap 2: a cooling tile among its 10
        pool.push_cooling((2, 0), t0);
        let page = |h: u32, t: u32, users: u32, kinds: u8| Page { tile: (h, t), users, idle_since: None, kinds };
        let pages = [page(1, 0, 1, 1), page(1, 1, 2, 2), page(1, 2, 1, 1 << 2), page(1, 3, 0, 1), page(3, 0, 1, 1 << 3), page(2, 1, 1, 1)];
        assert_eq!(thin_holders(&pool, pages.iter()), [3, 1, 1, 1], "sampled, other kinds, idle, cooling; heap 3 is not thin");
        let words = hold_histogram_words(&[1, 2, 3, 4, 5], &[16, 32, 48, 64]);
        assert!(words.contains("heaps by use: empty 1, up to 1/16 2, up to 1/4 3, up to 1/2 4, more 5"), "{words}");
        assert!(words.contains("sampled pages 1 (movable), target/UAV/depth pages 2, idle pages 3, cooling 4"), "{words}");
    }

    /// `XCL_VRAM_POOL_COMPACT`: the heaps to empty are those at most half used whose pages may all
    /// move, fewest used first, within the budget and only while the heaps that stay have room.
    #[test]
    fn compaction_empties_thin_movable_heaps_fewest_first_within_budget_and_room() {
        const P: u32 = 64;
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut pool, 0, 60, P, false); // 4 free
        heap_with(&mut pool, 1, 10, P, true); // thin
        heap_with(&mut pool, 2, 2, P, true); // thinnest
        heap_with(&mut pool, 3, 32, P, false); // half used
        heap_with(&mut pool, 4, 40, P, false); // over half: stays
        heap_with(&mut pool, 5, 0, P, false); // empty: nothing to move
        let used = pool.used_by_heap();
        assert_eq!(used, [60, 10, 2, 32, 40, 0]);
        let all = [true; 6];
        // room: the free tiles of the heaps that stay (4 + 24 + 64, and of the other victims')
        assert_eq!(pool.compaction_victims(&used, &all, 1000), [2, 1, 3], "fewest used first");
        assert_eq!(pool.compaction_victims(&used, &all, 12), [2, 1], "within the budget");
        assert_eq!(pool.compaction_victims(&used, &all, 11), [2], "a heap that does not fit the budget whole is skipped");
        let mut movable = all;
        movable[2] = false;
        assert_eq!(pool.compaction_victims(&used, &movable, 1000), [1, 3], "never a heap with a page that may not move");
        // no room elsewhere: heap 5 gone, heap 4 full
        let mut tight = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut tight, 0, 64, P, false);
        heap_with(&mut tight, 1, 10, P, false);
        heap_with(&mut tight, 2, 60, P, false); // 4 free
        let used = tight.used_by_heap();
        assert_eq!(tight.compaction_victims(&used, &[true; 3], 1000), Vec::<u32>::new(), "10 pages do not fit in 4 free tiles");
        heap_with(&mut tight, 3, 58, P, false); // 6 more free
        let used = tight.used_by_heap();
        assert_eq!(tight.compaction_victims(&used, &[true; 4], 1000), [1]);
        // a heap being emptied is neither picked again nor counted as room
        tight.draining[1] = true;
        assert_eq!(tight.compaction_victims(&used, &[true; 4], 1000), Vec::<u32>::new());
    }

    /// `XCL_VRAM_COMPACT_PLAN_REFS`: a texture that may not move keeps every heap one of its pages
    /// is on, and only those; a heap left out already is not counted again.
    #[test]
    fn a_texture_that_may_not_move_keeps_every_heap_of_its_pages() {
        let mut users: HashMap<PageKey, Vec<(usize, u32, u32)>> = HashMap::new();
        users.insert(PageKey::Own(0x10_0000), vec![(0xA, 0, 0)]);
        users.insert(PageKey::Own(0x11_0000), vec![(0xA, 0, 1), (0xB, 0, 0)]);
        users.insert(PageKey::Extra(0x20_0000, 3), vec![(0xC, 0, 3)]);
        users.insert(PageKey::Own(0x30_0000), vec![(0xB, 0, 1)]);
        let heap = |k: PageKey| match k {
            PageKey::Own(0x10_0000) => Some(0),
            PageKey::Own(0x11_0000) => Some(1),
            PageKey::Extra(..) => Some(2),
            PageKey::Own(0x30_0000) => Some(3),
            _ => None,
        };
        let mut movable = [true, true, true, false];
        assert_eq!(veto_heaps(&mut movable, &users, heap, |r| r != 0xB), 1, "heap 1 (a page B shares); heap 3 was out already");
        assert_eq!(movable, [true, false, true, false]);
        let mut movable = [true; 4];
        assert_eq!(veto_heaps(&mut movable, &users, heap, |_| true), 0);
        assert_eq!(veto_heaps(&mut movable, &users, heap, |r| r == 0xC), 3, "A keeps heaps 0 and 1, B heaps 1 and 3");
        assert_eq!(movable, [false, false, true, false]);
    }

    /// `XCL_VRAM_COMPACT_RESOURCE_BACKOFF`: only a pass short of room, mover buffers or its list
    /// waits longer; the refusals are told by reason, those with none left out.
    #[test]
    fn only_a_pass_short_of_resources_backs_off() {
        for w in ["no room in the other heaps", "no mover buffers", "the last move still runs", "its list did not close", "over the movers"] {
            assert!(compact_backs_off(w), "{w}");
        }
        assert!(!compact_backs_off(COMPACT_VETOED));
        assert!(!compact_backs_off("its pages changed"));
        assert_eq!(veto_words(&[0; 7]), "none");
        assert_eq!(veto_words(&[1, 0, 0, 0, 2, 3, 0]), "not listed (released or shadowed) 1, target 2, pending 3");
    }

    /// `XCL_VRAM_COOL_FENCE`: a tile given back is free again only once `COOL` passed and the page
    /// fence completed the value it was stamped with (at the first drain after it was pushed).
    #[test]
    fn cooling_tiles_wait_for_the_page_fence_as_well_as_cool() {
        if !cool_fence() {
            return;
        }
        const P: u32 = 8;
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        heap_with(&mut pool, 0, 4, P, false);
        pool.cool_fence = (5, 4);
        pool.push_cooling((0, 0), t0);
        pool.drain_cooling(t0);
        pool.cool_fence = (6, 4);
        pool.push_cooling((0, 1), t0);
        pool.drain_cooling(t0 + COOL);
        assert_eq!(pool.free_by_heap[0].len(), 4, "cooled, but the fence is at 4 of 5");
        pool.cool_fence.1 = 5;
        pool.drain_cooling(t0 + COOL);
        assert_eq!(pool.free_by_heap[0].len(), 5, "the first tile's 5 completed; the second was stamped 6");
        pool.cool_fence.1 = 6;
        pool.drain_cooling(t0 + COOL / 2);
        assert_eq!(pool.free_by_heap[0].len(), 5, "the fence alone is not enough");
        pool.drain_cooling(t0 + COOL);
        assert_eq!(pool.free_by_heap[0].len(), 6);
        assert!(pool.cooling.is_empty());
        assert_eq!(pool.free_total, 6);
    }

    /// No tile of a heap being emptied is handed out, a thin preferred heap is passed over while
    /// memory is short, and an emptied heap goes back even when it would be the warm spare.
    #[test]
    fn draining_heaps_hand_out_nothing_and_go_back_spare_or_not() {
        const P: u32 = 64;
        let t0 = Instant::now();
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut pool, 0, 48, P, false); // 16 free
        heap_with(&mut pool, 1, 8, P, false); // thin
        pool.draining[0] = true;
        assert_eq!(pool.pick_heap_packed(4, None, false), Some((1, false)), "not the draining heap");
        assert_eq!(pool.pick_heap_packed(4, Some(0), false), Some((1, false)), "not even as the preferred one");
        assert_eq!(pool.pick_heap(4, Some(0), false), Some(1));
        let a = pool.take_batch(20, None, false, t0, P, || None).unwrap();
        assert!(a.iter().all(|&(h, _)| h == 1), "{a:?}");
        pool.draining[0] = false;
        let mut pool2 = TilePool { packed: true, borrow: true, ..TilePool::new() };
        heap_with(&mut pool2, 0, 40, P, false);
        heap_with(&mut pool2, 1, 8, P, false); // thin
        assert_eq!(pool2.pick_heap_packed(4, Some(1), false), Some((0, false)), "a thin preferred heap is passed over while short");
        pool2.borrow = false;
        assert_eq!(pool2.pick_heap_packed(4, Some(1), false), Some((1, false)), "not short: the preferred heap, as before");

        let mut pool = TilePool::new();
        pool.add_heap_at(0, P, true);
        pool.add_heap_at(1, P, true);
        pool.draining[0] = true;
        assert_eq!(pool.reclaim_empty_heaps(1), [0], "the draining heap goes; the other stays as the spare");
        assert!(!pool.draining[0]);
        pool.add_heap_at(0, P, true);
        assert!(!pool.draining[0], "a new heap at the slot is not draining");
    }

    /// `XCL_HEAP_RELEASE_GATE`: a heap is held while a resource maps a tile onto it – a remap
    /// moves the count to the new heap, an unmapping by group or of all of it takes it off – and
    /// then until the page fence passes its last unmapping.
    #[test]
    fn the_map_ledger_holds_a_heap_while_a_tile_is_mapped_and_its_unmapping_has_not_run() {
        let all = |_: u32| true;
        let mut l = MapLedger::default();
        l.map(10, 0, &[(0, 0), (0, 1), (1, 0)], all, 1);
        l.map(10, 3, &[(1, 1), (1, 2)], all, 2);
        assert_eq!((l.live_on(0), l.live_on(1)), (2, 3));
        assert!(l.blocks(0, 99) && l.blocks(1, 99));
        // (compaction: tile 1 of subresource 0 moves to heap 2, the others stay: `SKIP_TILE`)
        l.map(10, 0, &[SKIP_TILE, (2, 5)], all, 3);
        assert_eq!((l.live_on(0), l.live_on(2)), (1, 1));
        // (a level group of its own unmapped: only its tiles)
        l.unmap(10, 3, 2, 4);
        assert_eq!(l.live_on(1), 1, "the tile from subresource 0 is still there");
        l.map(11, 0, &[(0, 7)], all, 5);
        // (all of resource 10 goes: destroyed)
        l.forget(10, 6);
        assert!(!l.maps(10) && l.maps(11));
        assert_eq!((l.live_on(0), l.live_on(1), l.live_on(2)), (1, 0, 0));
        assert!(l.blocks(1, 5), "its last unmapping (6) has not run");
        assert!(!l.blocks(1, 6) && !l.blocks(2, 6));
        assert!(l.blocks(0, 99), "resource 11 maps a tile there");
        l.unmap(11, 0, 1, 7);
        assert!(!l.maps(11) && !l.blocks(0, 7));
        // (a tile of a heap the pool no longer has is not mapped: not counted)
        l.map(12, 0, &[(3, 0)], |h| h != 3, 8);
        assert_eq!(l.live_on(3), 0);
        assert!(!l.maps(12));
    }

    /// An empty heap the gate holds is not reclaimed: it is said as deferred, and goes at a later
    /// look once the gate lets it.
    #[test]
    fn a_held_empty_heap_is_deferred_and_goes_later() {
        const P: u32 = 64;
        let mut pool = TilePool::new();
        pool.add_heap_at(0, P, true);
        pool.add_heap_at(1, P, true);
        pool.add_heap_at(2, P, true);
        let (gone, deferred) = pool.reclaim_empty_heaps_unless(1, |h| h == 1);
        assert_eq!((gone, deferred), (vec![2], vec![1]), "heap 0 is the spare, heap 1 is held");
        let (gone, deferred) = pool.reclaim_empty_heaps_unless(1, |_| false);
        assert_eq!((gone, deferred), (vec![1], vec![]));
    }

    /// The users of the pages of the heaps looked at: each texture by the subresource its mapping
    /// call starts at and the tile from there – own and extra pages from subresource 0, level groups
    /// from their first subresource.
    #[test]
    fn page_users_name_each_texture_by_its_mapping_call() {
        let mut levels = Levels::new(&[(0, 2)], Some((2, 1)), 3, 3).unwrap();
        levels.group_tiles[0].0.extend([0x10_0000, 0x11_0000]);
        levels.group_tiles[1].1.push((0x10_0000, 2));
        let lazy = Target {
            va: 0x10_0000,
            console_bytes: Some(2 * PAGE as u64),
            total: 3,
            mapped: true,
            mapping_mark: 0,
            used: Vec::new(),
            used_extra: Vec::new(),
            levels: Some(levels),
            texels: None,
            recycle: None,
            desc: Default::default(),
            why_all: 0,
            gpu_owned: false,
        };
        let whole = Target { va: 0x20_0000, console_bytes: None, total: 2, used: vec![0x20_0000, 0x21_0000], levels: None, ..lazy_clone(&lazy) };
        let targets: std::collections::HashMap<usize, Target> = [(0xA, lazy), (0xB, whole)].into_iter().collect();
        let mut pages: HashMap<usize, Page> = HashMap::new();
        let mut extra: HashMap<(usize, usize), Page> = HashMap::new();
        let page = |h: u32, t: u32| Page { tile: (h, t), users: 1, idle_since: None, kinds: 1 };
        pages.insert(0x10_0000, page(0, 0));
        pages.insert(0x11_0000, page(1, 0));
        pages.insert(0x20_0000, page(0, 1));
        pages.insert(0x21_0000, page(1, 1));
        extra.insert((0x10_0000, 2), page(0, 2));
        let find = |k: PageKey| match k {
            PageKey::Own(a) => pages.get(&a),
            PageKey::Extra(va, i) => extra.get(&(va, i)),
        };
        let users = page_users(&targets, &[true, false], find);
        assert_eq!(users.len(), 3, "the pages of heap 0 only: {users:?}");
        assert_eq!(users[&PageKey::Own(0x10_0000)], [(0xA, 0, 0)]);
        assert_eq!(users[&PageKey::Extra(0x10_0000, 2)], [(0xA, 1, 0)], "the packed group from its first subresource (after the 1 standard level)");
        assert_eq!(users[&PageKey::Own(0x20_0000)], [(0xB, 0, 0)]);
        let users = page_users(&targets, &[false, true], find);
        assert_eq!(users[&PageKey::Own(0x11_0000)], [(0xA, 0, 1)]);
        assert_eq!(users[&PageKey::Own(0x21_0000)], [(0xB, 0, 1)]);
    }

    fn lazy_clone(t: &Target) -> Target {
        Target {
            va: t.va,
            console_bytes: t.console_bytes,
            total: t.total,
            mapped: t.mapped,
            mapping_mark: t.mapping_mark,
            used: t.used.clone(),
            used_extra: t.used_extra.clone(),
            levels: t.levels.clone(),
            texels: None,
            recycle: None,
            desc: t.desc,
            why_all: t.why_all,
            gpu_owned: t.gpu_owned,
        }
    }

    /// A move's mapping call leaves every tile but those moved as it is (`SKIP`), and goes no
    /// further than the last one moved.
    #[test]
    fn a_moves_mapping_skips_the_tiles_that_stay() {
        let tiles = remap_tiles(&[(1, (3, 7)), (2, (3, 8)), (5, (4, 0))]);
        assert_eq!(tiles, [SKIP_TILE, (3, 7), (3, 8), SKIP_TILE, SKIP_TILE, (4, 0)]);
        assert_eq!(heap_ranges_trimmed(3, &tiles), [(false, 0, 1), (true, 7, 2)]);
        assert_eq!(heap_ranges_trimmed(4, &tiles), [(false, 0, 5), (true, 0, 1)]);
        assert!(remap_tiles(&[]).is_empty());
        let t0 = Instant::now();
        let p = |users, kinds, idle: Option<Instant>| Page { tile: (0, 0), users, idle_since: idle, kinds };
        assert!(page_may_move(&p(2, 0b11, None), t0), "sampled pages move");
        assert!(!page_may_move(&p(1, 0b101, None), t0), "a page a render target was bound to stays");
        assert!(page_may_move(&p(0, 0b100, Some(t0 - IDLE_WITHDRAWN_PRESSED)), t0), "an idle one goes once the sweep would let it");
        assert!(!page_may_move(&p(0, 0b100, Some(t0)), t0));
    }

    /// `XCL_VRAM_POOL_PACK`: fresh tiles come from the fullest heaps over a quarter used, then
    /// from thin heaps, then from an empty one, and no heap is made while any has room – so a
    /// thin heap gets no pages while the fuller ones have room, and can empty and go back.
    #[test]
    fn packed_pool_fills_the_fullest_heaps_and_leaves_thin_ones_to_empty() {
        const P: u32 = 64;
        let t0 = Instant::now();
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut pool, 0, 48, P, false); // 16 free
        heap_with(&mut pool, 1, 8, P, false); // thin: 56 free
        heap_with(&mut pool, 2, 0, P, false); // empty
        heap_with(&mut pool, 3, 40, P, false); // 24 free
        assert_eq!(pool.pick_heap_packed(10, None, false), Some((0, false)), "the fullest heap that fits");
        assert_eq!(pool.pick_heap_packed(20, None, false), Some((3, false)));
        assert_eq!(pool.pick_heap_packed(30, None, false), Some((3, false)), "the fuller heaps before a thin one that fits");
        assert_eq!(pool.pick_heap(30, None, false), Some(1), "the old pick takes the thin heap");
        assert_eq!(pool.pick_heap_packed(30, Some(2), false), Some((2, false)), "the heap of the shared pages first");

        let mut made = 0;
        let a = pool.take_batch(40, None, false, t0, P, || { made += 1; None }).unwrap();
        assert!(a.iter().all(|&(h, _)| h == 0 || h == 3), "{a:?}");
        let b = pool.take_batch(10, None, false, t0, P, || { made += 1; None }).unwrap();
        assert!(b.iter().all(|&(h, _)| h == 1), "the thin heap once the fuller ones are full: {b:?}");
        let c = pool.take_batch(60, None, false, t0, P, || { made += 1; None }).unwrap();
        assert_eq!(c.iter().filter(|&&(h, _)| h == 1).count(), 46);
        assert_eq!(c.iter().filter(|&&(h, _)| h == 2).count(), 14, "the empty heap last");
        assert_eq!(made, 0, "no heap is made while one has room");
        assert_eq!(pool.free_total, 50);
    }

    /// A large texture is not spread over fragments under `pool_pages / 16` of the fuller heaps:
    /// it goes to a thin heap instead (few `UpdateTileMappings` calls).
    #[test]
    fn packed_pool_does_not_spread_a_texture_over_small_fragments() {
        const P: u32 = 64;
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut pool, 0, 62, P, false); // 2 free
        heap_with(&mut pool, 1, 10, P, false); // thin: 54 free
        assert_eq!(pool.pick_heap_packed(30, None, false), Some((1, false)));
        assert_eq!(pool.pick_heap_packed(2, None, false), Some((0, false)), "a small one still fills the fragment");
    }

    /// While memory is short (`borrow`) a class with no free tile takes the other class's before
    /// a new heap is made; otherwise each class makes its own heaps, as before.
    #[test]
    fn packed_pool_borrows_the_other_class_only_while_memory_is_short() {
        const P: u32 = 64;
        let t0 = Instant::now();
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        heap_with(&mut pool, 0, P, P, false); // full
        heap_with(&mut pool, 1, 44, P, true); // 20 free
        assert_eq!(pool.pick_heap_packed(8, None, false), None);
        let mut made = Vec::new();
        let a = pool.take_batch(8, None, false, t0, P, || { made.push(2); Some(2) }).unwrap();
        assert_eq!(made, [2], "not short: a heap of its own class");
        assert!(a.iter().all(|&(h, _)| h == 2));
        assert!(!pool.heap_evictable[2]);

        let mut pool = TilePool { packed: true, borrow: true, ..TilePool::new() };
        heap_with(&mut pool, 0, P, P, false);
        heap_with(&mut pool, 1, 44, P, true);
        assert_eq!(pool.pick_heap_packed(8, None, false), Some((1, true)));
        let mut made = 0;
        let b = pool.take_batch(8, None, false, t0, P, || { made += 1; None }).unwrap();
        assert_eq!(made, 0, "short: the other class's free tiles before a new heap");
        assert!(b.iter().all(|&(h, _)| h == 1));
        // (its own class first when it has room)
        heap_with(&mut pool, 2, 40, P, false);
        assert_eq!(pool.pick_heap_packed(8, None, false), Some((2, false)));
    }

    #[test]
    fn tile_pool_keeps_one_warm_spare_for_each_allocation_class() {
        const P: u32 = 64;
        let mut pool = TilePool::new();
        pool.add_heap_at(0, P, false);
        pool.add_heap_at(1, P, false);
        pool.add_heap_at(2, P, true);
        pool.add_heap_at(3, P, true);

        assert_eq!(pool.reclaim_empty_heaps(1), [1, 3]);
        assert_eq!(pool.free_total, 2 * P as usize);
        assert_eq!(pool.pick_heap(P as usize, None, false), Some(0));
        assert_eq!(pool.pick_heap(P as usize, None, true), Some(2));
    }

    /// Empty cooled pool heaps (above the warm spare count) are reclaimed cleanly back to VRAM and
    /// their slot indices can be reused without growing the heap table.
    #[test]
    fn tile_pool_reclaims_empty_heaps_keeping_warm_spare_and_reuses_slots() {
        // (at every `XCL_VRAM_POOL_MB` size, and at a small one)
        for p in [64u32, 256, 512, 1024] {
            reclaims_keeping_warm_spare_and_reuses_slots(p);
        }
    }

    fn reclaims_keeping_warm_spare_and_reuses_slots(p: u32) {
        let t0 = Instant::now();
        let mut pool = TilePool::new();
        let free_slots: std::cell::RefCell<Vec<u32>> = std::cell::RefCell::new(Vec::new());
        let next_slot = std::cell::Cell::new(0u32);
        let mut alloc_slot = || {
            free_slots.borrow_mut().pop().or_else(|| {
                let h = next_slot.get();
                next_slot.set(h + 1);
                Some(h)
            })
        };

        let full = p as usize;
        let h0 = pool.take_batch(full, None, false, t0, p, &mut alloc_slot).unwrap();
        let h1 = pool.take_batch(full, None, false, t0, p, &mut alloc_slot).unwrap();
        let h2 = pool.take_batch(full, None, false, t0, p, &mut alloc_slot).unwrap();
        let h3 = pool.take_batch(full, None, false, t0, p, &mut alloc_slot).unwrap();
        assert_eq!(next_slot.get(), 4);
        assert_eq!(pool.free_total, 0);

        // Keep 1 tile live in heap 0; free all tiles in heaps 1, 2, 3.
        for &tile in &h0[1..] {
            pool.push_cooling(tile, t0);
        }
        for batch in [&h1, &h2, &h3] {
            for &tile in batch {
                pool.push_cooling(tile, t0);
            }
        }
        let t1 = t0 + COOL + Duration::from_millis(1);
        pool.drain_cooling(t1);
        assert_eq!(pool.free_total, full - 1 + full * 3);

        // Reclaim empty heaps keeping 1 warm spare: heaps 2 and 3 reclaim, heap 1 stays warm,
        // heap 0 still has 1 live tile so it is untouched.
        let reclaimed = pool.reclaim_empty_heaps(1);
        assert_eq!(reclaimed, vec![2, 3]);
        assert_eq!(pool.free_total, full - 1 + full);
        free_slots.borrow_mut().extend(reclaimed);

        // First heap-sized allocation reuses warm spare heap 1 (no new heap allocated).
        let reuse_spare = pool.take_batch(full, None, false, t1, p, &mut alloc_slot).unwrap();
        assert!(reuse_spare.iter().all(|&(h, _)| h == 1));
        assert_eq!(free_slots.borrow().len(), 2);

        // Next heap-sized allocation consumes heap 0's free tiles plus 1 tile from reclaimed slot 3
        // without advancing `next_slot`.
        let reuse_slot = pool.take_batch(full, None, false, t1, p, &mut alloc_slot).unwrap();
        assert_eq!(reuse_slot.iter().filter(|&&(h, _)| h == 0).count(), full - 1);
        assert_eq!(reuse_slot.iter().filter(|&&(h, _)| h == 3).count(), 1);
        assert_eq!(next_slot.get(), 4);
        assert_eq!(free_slots.borrow().len(), 1);
    }

    /// (the default changed from 64 to 16 MiB, and 8 and 4 are taken now)
    #[test]
    fn pool_size_is_16_64_32_8_or_4_mib() {
        assert_eq!(pool_mb_of(None), 16, "the default");
        assert_eq!(pool_mb_of(Some("16")), 16);
        assert_eq!(pool_mb_of(Some(" 32 ")), 32);
        assert_eq!(pool_mb_of(Some("64")), 64);
        assert_eq!(pool_mb_of(Some("8")), 8);
        assert_eq!(pool_mb_of(Some("4")), 4);
        for other in ["2", "128", "0", "-16", "16MB", ""] {
            assert_eq!(pool_mb_of(Some(other)), 16, "{other:?} is not a size it takes");
        }
        assert_eq!((pool_mb_of(Some("64")) << 20) as usize / PAGE, 1024, "64 MiB heaps of 1024 pages");
        assert_eq!((pool_mb_of(None) << 20) as usize / PAGE, 256);
    }

    /// Heaps of different sizes side by side: each is empty, thin and full at its own count.
    #[test]
    fn tile_pool_heaps_of_different_sizes_count_their_own_tiles() {
        let t0 = Instant::now();
        let mut pool = TilePool { packed: true, ..TilePool::new() };
        // a 16-tile heap with 3 used (thin), a 64-tile one with 40 used, an empty 4-tile one
        heap_with(&mut pool, 0, 3, 16, false);
        heap_with(&mut pool, 1, 40, 64, false);
        pool.add_heap_at(2, 4, false);
        assert_eq!(pool.live_tiles(), 84);
        let [h, _] = pool.class_split();
        assert_eq!((h.heaps, h.empty, h.thin, h.stranded), (3, 1, 1, 13));
        assert_eq!(pool.pick_heap_packed(10, None, false), Some((1, false)), "the fuller heap that fits");
        // (no heap fits 30 whole; the 64-tile heap's 24 free are more than 64 / 16, so not a fragment)
        assert_eq!(pool.pick_heap_packed(30, None, false), Some((1, false)));
        // a 4-tile heap is empty at 4 free, not at the 16 or 64 of the others
        assert_eq!(pool.reclaim_empty_heaps(0), [2]);
        assert_eq!(pool.tiles_of(2), 4, "a reclaimed heap's tiles stay known for the caller");
        assert_eq!(pool.live_tiles(), 80);
        let taken = pool.take_batch(3, None, false, t0, 8, || None).unwrap();
        assert!(taken.iter().all(|&(h, _)| h == 1));
    }

    /// Uploads pin mapped levels. Disjoint mip groups share a mapping mark and keep their tiles
    /// until the page queue has passed that mark.
    #[test]
    fn mip_unmaps_share_a_mark_and_hold_tiles_until_it_completes() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let Some(pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 10,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let res = r.unwrap();
            let (levels, total) = level_tiling(&dev, &res, 10);
            let Some(levels) = levels else {
                return crate::gpu::recomp::runner::skip_test("this adapter's level tiling does not add up");
            };
            if levels.groups.len() < 3 {
                return crate::gpu::recomp::runner::skip_test("expected three or more mip groups");
            }
            let last = levels.groups.len() - 1;
            let tail = levels.levels_of(last);
            let kept = levels.groups[1].2 as u64;
            let (dev_key, key, va) = (dev.as_raw() as usize, res.as_raw() as usize, 0x7_4000_0000usize);
            let target = Target {
                va,
                console_bytes: Some(total as u64 * PAGE as u64),
                total,
                mapped: true,
                mapping_mark: 0,
                used: Vec::new(),
                used_extra: Vec::new(),
                levels: Some(levels),
                texels: None,
                recycle: None,
                desc: super::super::placements::Desc::of(&desc),
                why_all: 0,
                gpu_owned: false,
            };
            let counts = || {
                let g = PAGES.lock().unwrap();
                let p = g.get(&dev_key).unwrap().as_ref().unwrap();
                (p.pages.len(), p.pool.cooling.len(), p.idle.len())
            };
            {
                let mut g = PAGES.lock().unwrap();
                let mut pages = pages;
                pages.targets.insert(key, target);
                g.insert(dev_key, Some(pages));
            }
            assert_eq!(map_levels(&res, Some(&[0])), vec![0], "mip 0 gets its pages");
            let n = mapped_level_tiles(key).unwrap();
            assert!(n > 0);
            let before = counts();
            assert_eq!(before.0 as u64, n, "the group's pages are the texture's own");
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let other: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let pin = |queue: &ID3D12CommandQueue, mip| {
                pin_texture_uploads(dev_key, queue.as_raw() as usize, [(key, mip), (key, mip)].into_iter())
            };
            assert!(pin(&queue, 0).is_err(), "the initial mapping has not been waited for");
            before_execute(&queue);
            before_execute(&other);
            assert!(pin(&queue, 1).is_err(), "an unmapped destination mip cannot be copied");
            let first = pin(&queue, 0).unwrap();
            let second = pin(&queue, 0).unwrap();
            assert!(pin(&other, 0).is_err(), "the other queue must wait for these uploads to finish");
            assert_eq!(unmap_levels(&res, &[0]), 0, "partial unmap must keep a pinned destination");
            unmap_superseded(&res);
            let completed_unmaps = {
                let mut state = PAGES.lock().unwrap();
                state.get_mut(&dev_key).unwrap().as_mut().unwrap().release_held_unmaps(
                    std::time::Instant::now(), |_| u64::MAX - 1,
                )
            };
            assert!(completed_unmaps.is_empty(), "a completed whole-unmap mark cannot retire a mapping still pinned");
            assert!(pin(&queue, 0).is_err(), "a withdrawn destination cannot start another upload");
            assert!(remap_if_unmapped(&res), "cancel the held whole unmap for a newly live texture");
            assert_eq!(counts(), before);
            drop(first);
            assert!(pin(&other, 0).is_err(), "the second same-queue upload still owns the destination");
            assert_eq!(unmap_levels(&res, &[0]), 0);
            drop(second);
            drop(pin(&other, 0).unwrap());
            assert_eq!(map_levels(&res, Some(&[1])), vec![1], "keep the middle mip");
            assert_eq!(map_levels(&res, Some(&[tail.start])), tail.clone().collect::<Vec<_>>());
            let (before, previous_mark) = (counts(), mapping_value_for_test(dev_key));
            let drop_levels: Vec<_> = std::iter::once(0).chain(tail.clone()).collect();
            let released = mapped_level_tiles(key).unwrap() - kept;
            assert!(released > n, "the final group has its own tiles");
            assert_eq!(unmap_levels(&res, &drop_levels), released);
            let mark = previous_mark + 1;
            assert_eq!(mapping_value_for_test(dev_key), mark, "one Signal covers both regions");
            assert_eq!(mapped_level_tiles(key), Some(kept), "the middle region stays mapped");
            assert_eq!(counts(), before, "queued NULL mappings still hold their old pages");

            let (mapping_queue, fence) = {
                let mut g = PAGES.lock().unwrap();
                let pages = g.get_mut(&dev_key).unwrap().as_mut().unwrap();
                assert_eq!(pages.targets[&key].mapping_mark, mark);
                for completed in [mark - 1, UNMARKED] {
                    assert!(pages.release_held_unmaps(Instant::now(), |_| completed).is_empty());
                    assert_eq!(pages.pending_level_unmaps.len(), 1);
                }
                if heap_release_gate() {
                    let book = &pages.ledger.by_res[&key];
                    assert!(!book.contains_key(&0) && !book.contains_key(&tail.start));
                    assert!(book.contains_key(&1), "the held middle mip stays in the ledger");
                }
                (pages.queue.clone(), pages.fence.clone())
            };
            crate::gpu::texture::wait(&dev, &mapping_queue).unwrap();
            let complete = |_: &ID3D12Fence| super::super::real::fence_completed(&fence);
            let finished = {
                let mut g = PAGES.lock().unwrap();
                g.get_mut(&dev_key).unwrap().as_mut().unwrap().release_held_unmaps(Instant::now(), complete)
            };
            assert_eq!(finished.len(), 1);
            drop(finished);
            let after = counts();
            assert_eq!(after.0 as u64, kept, "only the middle mip's pages remain");
            assert_eq!(after.1 as u64, before.1 as u64 + released, "retired tiles cool");
            assert_eq!(after.2, before.2, "none waits idle");

            FAIL_SIGNALS.with(|f| f.set(2));
            assert_eq!(unmap_levels(&res, &[1]), kept);
            assert_eq!(mapping_value_for_test(dev_key), mark, "a failed Signal is not published");
            assert!(!before_execute(&queue), "a consumer cannot proceed without a covering mark");
            assert_eq!(counts(), after, "the failed unmap Signal keeps the remaining pages");
            assert!(before_execute(&queue), "a later Signal can cover the queued unmap");
            assert_eq!(mapping_value_for_test(dev_key), mark + 1);
            crate::gpu::texture::wait(&dev, &mapping_queue).unwrap();
            assert!(before_execute(&queue), "retire the remaining pages after their unmap");
            assert_eq!(counts().0, 0);
            let pages = PAGES.lock().unwrap().remove(&dev_key).flatten().unwrap();
            drop(pages);
            drop(res);
        }
    }

    #[test]
    fn arenas_sweep_dropped_returns_expired_heaps() {
        let t0 = Instant::now();
        let mut arenas: Arenas<u32> = Arenas::new();
        let (_, _, id1) = arenas.take_for(1, 0x10_0000, 0x1_0000, PAGE, t0, |_, _| Some(101)).0.unwrap();
        let (_, _, id2) = arenas.take_for(1, 0x20_0000, 0x1_0000, PAGE, t0, |_, _| Some(202)).0.unwrap();
        arenas.release(id1, t0);
        arenas.release(id2, t0 + Duration::from_secs(1));
        assert!(arenas.sweep_dropped_for(1, t0 + Duration::from_millis(1900)).is_empty());
        assert_eq!(arenas.sweep_dropped_for(1, t0 + IDLE + Duration::from_millis(10)), vec![101]);
        assert_eq!(arenas.bytes(), 0x1_0000);
        assert_eq!(arenas.sweep_dropped_for(1, t0 + Duration::from_secs(1) + IDLE + Duration::from_millis(10)), vec![202]);
        assert_eq!(arenas.bytes(), 0);
    }

    #[test]
    fn arenas_sweep_dropped_preserves_newest_fitting_order() {
        let t0 = Instant::now();
        let mut arenas: Arenas<u32> = Arenas::new();
        let id1 = arenas.take_for(1, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(101)).0.unwrap().2;
        let id2 = arenas.take_for(1, 0x20_0000, PAGE, PAGE, t0, |_, _| Some(202)).0.unwrap().2;
        let id3 = arenas.take_for(1, 0x20_0000, 2 * PAGE, PAGE, t0, |_, _| Some(303)).0.unwrap().2;
        arenas.release(id1, t0);
        let t1 = t0 + IDLE + Duration::from_millis(10);
        assert_eq!(arenas.sweep_dropped_for(1, t1), vec![101]);
        let (heap, off, picked_id) = arenas.take_for(1, 0x20_0000, PAGE, PAGE, t1, |_, _| panic!("must reuse existing arena")).0.unwrap();
        assert_eq!((heap, off, picked_id), (303, 0, id3), "sweep must preserve insertion order so rposition selects the newest fitting arena");
        assert_ne!(picked_id, id2);
    }

    #[test]
    fn arenas_isolate_devices_and_take_for_returns_expired_heaps() {
        use std::sync::{atomic::{AtomicUsize, Ordering}, Arc};
        struct DropFlag(Arc<AtomicUsize>);
        impl Drop for DropFlag { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }
        let (t0, d1, d2) = (Instant::now(), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let mut arenas: Arenas<Arc<DropFlag>> = Arenas::new();
        let (h1, _, id1) = arenas.take_for(0x1000, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(Arc::new(DropFlag(d1.clone())))).0.unwrap();
        let (h2, _, id2) = arenas.take_for(0x2000, 0x10_0000, PAGE, PAGE, t0, |_, _| Some(Arc::new(DropFlag(d2.clone())))).0.unwrap();
        assert_ne!(id1, id2, "distinct devices at the same VA must never alias arenas");
        drop((h1, h2));
        arenas.release(id1, t0);
        arenas.release(id2, t0);
        let t1 = t0 + IDLE + Duration::from_millis(10);
        let exp1 = arenas.sweep_dropped_for(0x1000, t1);
        assert_eq!((exp1.len(), arenas.bytes(), d1.load(Ordering::SeqCst), d2.load(Ordering::SeqCst)), (1, PAGE, 0, 0));
        let (_, exp2) = arenas.take_for(0x2000, 0x20_0000, PAGE, PAGE, t1, |_, _| Some(Arc::new(DropFlag(Arc::new(AtomicUsize::new(0))))));
        assert_eq!((exp2.len(), d2.load(Ordering::SeqCst)), (1, 0), "take_for must not drop expired heaps inside ARENAS");
        drop((exp1, exp2));
        assert_eq!((d1.load(Ordering::SeqCst), d2.load(Ordering::SeqCst)), (1, 1));
    }

    #[test]
    fn retire_queue_waits_for_all_queues_and_prunes_dead_queue_fences() {
        use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
        let (mut rq, unmap_f) = (RetireQueue::<u32, Arc<AtomicU64>>::new(), Arc::new(AtomicU64::new(0)));
        let mut qf: std::collections::HashMap<usize, Arc<AtomicU64>> = std::collections::HashMap::new();
        let mk = || Some(Arc::new(AtomicU64::new(0)));
        assert!(rq.retire_with(vec![101], Some((unmap_f.clone(), 1)), &[(1, 1usize), (2, 2), (3, 3)], mk, |q, f, _| { qf.entry(*q).or_insert_with(|| f.clone()); true }).is_empty());
        assert!(rq.retire_with(vec![202], None, &[(1, 1usize), (2, 2), (4, 4)], mk, |q, f, _| { qf.entry(*q).or_insert_with(|| f.clone()); true }).is_empty());
        qf[&2].store(2, Ordering::SeqCst);
        qf[&3].store(1, Ordering::SeqCst);
        unmap_f.store(1, Ordering::SeqCst);
        let live: HashSet<usize> = [1, 2].into_iter().collect();
        let (done, pruned) = rq.sweep_with(&live, |f| f.load(Ordering::SeqCst));
        assert!(done.is_empty() && pruned.len() == 1 && Arc::ptr_eq(&pruned[0], &qf[&3]) && rq.fences.contains_key(&4));
        drop(pruned);
        qf[&1].store(1, Ordering::SeqCst);
        let (done, pruned) = rq.sweep_with(&live, |f| f.load(Ordering::SeqCst));
        assert_eq!((done.len(), done[0].heaps.as_slice(), pruned.len()), (1, &[101][..], 0));
        assert!(Arc::strong_count(&qf[&3]) > 1, "completed batch fences must drop outside lock");
        drop(done);
        qf[&1].store(2, Ordering::SeqCst);
        qf[&4].store(1, Ordering::SeqCst);
        let (done, pruned) = rq.sweep_with(&live, |f| f.load(Ordering::SeqCst));
        assert_eq!((done[0].heaps.as_slice(), pruned.len(), rq.batches.is_empty()), (&[202][..], 1, true));
        assert!(Arc::ptr_eq(&pruned[0], &qf[&4]));
        assert_eq!(rq.retire_with(vec![303], None, &[] as &[(usize, usize)], mk, |_, _, _| true), vec![303]);
    }

    #[test]
    fn deferred_unmap_requires_every_queue_mark() {
        use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
        let first = Arc::new(AtomicU64::new(0));
        let second = Arc::new(AtomicU64::new(0));
        let marks = [(first.clone(), 2), (second.clone(), 1)];
        assert!(!all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)));
        first.store(2, Ordering::SeqCst);
        assert!(!all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)), "one completed queue must not release the mapping");
        second.store(1, Ordering::SeqCst);
        assert!(all_marks_complete(&marks, |fence| fence.load(Ordering::SeqCst)));
    }

    #[test]
    fn retirement_completion_poll_is_unlocked_and_new_marks_fail_closed() {
        use std::sync::{atomic::{AtomicU64, Ordering}, Arc};
        let first = Arc::new(AtomicU64::new(1));
        let late = Arc::new(AtomicU64::new(0));
        let state = Mutex::new(RetireQueue::<u32, Arc<AtomicU64>>::new());
        {
            let mut rq = state.lock().unwrap();
            rq.fences.insert(1, (first.clone(), 1));
            rq.batches.push(RetiringBatch { heaps: vec![101], unmap_mark: None, marks: vec![(first.clone(), 1)] });
        }

        let probes = state.lock().unwrap().completion_fences();
        let mut inserted = false;
        let observed: Vec<_> = probes.into_iter().map(|fence| {
            assert!(state.try_lock().is_ok(), "completion polling held retirement state");
            if !inserted {
                inserted = true;
                state.lock().unwrap().batches.extend([
                    RetiringBatch { heaps: vec![202], unmap_mark: None, marks: vec![(first.clone(), 2)] },
                    RetiringBatch { heaps: vec![303], unmap_mark: None, marks: vec![(late.clone(), 1)] },
                ]);
            }
            let completed = fence.load(Ordering::SeqCst);
            (fence, completed)
        }).collect();

        let (done, pruned) = state.lock().unwrap().sweep_with(&HashSet::from([1]), |fence| {
            observed_completion(&observed, fence, Arc::ptr_eq)
        });
        assert_eq!(done.iter().flat_map(|batch| &batch.heaps).copied().collect::<Vec<_>>(), [101]);
        assert!(pruned.is_empty());
        let rq = state.lock().unwrap();
        assert_eq!(rq.batches.len(), 2);
        assert_eq!(rq.batches[0].heaps, [202], "a higher requirement added during the poll must be tested against the observed value");
        assert_eq!(rq.batches[1].heaps, [303], "a new fence added during the poll had no observation and must remain retired");
    }

    #[test]
    fn device_retirement_state_is_leased_outside_the_registry() {
        let _guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (first_key, second_key) = (0x7ffe_7600usize, 0x7ffe_7700usize);
        {
            let mut registry = RETIRE.lock().unwrap();
            let map = registry.get_or_insert_with(std::collections::HashMap::new);
            map.remove(&first_key);
            map.remove(&second_key);
        }

        let first = device_retire_state(first_key);
        let second = device_retire_state(second_key);
        let first_guard = first.lock().unwrap();
        assert!(RETIRE.try_lock().is_ok(), "one device's driver turn must not hold the retirement registry");
        assert!(second.try_lock().is_ok(), "one device must not serialize another device's retirement work");

        let removed = RETIRE.lock().unwrap().as_mut().unwrap().remove(&first_key).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &removed));
        let replacement = device_retire_state(first_key);
        assert!(!std::sync::Arc::ptr_eq(&first, &replacement), "a removed device key gets a fresh state while old work retains its lease");

        drop(first_guard);
        drop(removed);
        let mut registry = RETIRE.lock().unwrap();
        registry.as_mut().unwrap().remove(&first_key);
        registry.as_mut().unwrap().remove(&second_key);
    }

    #[test]
    fn forgetting_queue_cache_preserves_inflight_batch_marks() {
        use std::sync::{atomic::AtomicU64, Arc};
        let mut rq = RetireQueue::<u32, Arc<AtomicU64>>::new();
        assert!(rq
            .retire_with(vec![101], None, &[(7, 7usize)], || Some(Arc::new(AtomicU64::new(0))), |_, _, _| true)
            .is_empty());
        let cached = rq.fences[&7].0.clone();
        let gone = rq.forget_queue(7).expect("cached queue fence");
        assert!(Arc::ptr_eq(&gone, &cached) && !rq.fences.contains_key(&7));
        assert_eq!(rq.batches.len(), 1);
        assert!(Arc::strong_count(&cached) >= 3, "the in-flight batch lost its own fence clone");
    }

    #[test]
    fn gpu_retire_queue_holds_heap_until_blocked_queue_passes_mark() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use std::sync::{atomic::{AtomicBool, Ordering}, Arc};
        struct GuardedHeap(#[allow(dead_code)] ID3D12Heap, Arc<AtomicBool>);
        impl Drop for GuardedHeap { fn drop(&mut self) { self.1.store(true, Ordering::SeqCst); } }
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let q1: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let q2: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let probe: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let desc = D3D12_HEAP_DESC { SizeInBytes: PAGE as u64, Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, Alignment: PAGE as u64, Flags: D3D12_HEAP_FLAG_NONE };
            let mut heap: Option<ID3D12Heap> = None;
            dev.CreateHeap(&desc, &mut heap).unwrap();
            let dropped = Arc::new(AtomicBool::new(false));
            q1.Wait(&gate, 1).unwrap();
            let (k1, k2) = (q1.as_raw() as usize, q2.as_raw() as usize);
            let mut rq: RetireQueue<GuardedHeap, ID3D12Fence> = RetireQueue::new();
            assert!(rq.retire_with(vec![GuardedHeap(heap.unwrap(), dropped.clone())], None, &[(k1, q1.clone()), (k2, q2.clone())], || dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).ok(), |q, f, v| q.Signal(f, v).is_ok()).is_empty());
            q2.Signal(&probe, 1).unwrap();
            probe.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let (done, pruned) = rq.sweep_with(&[k1, k2].into_iter().collect(), |f| f.GetCompletedValue());
            assert!(done.is_empty() && pruned.is_empty() && !dropped.load(Ordering::SeqCst), "heap dropped while Q1 was still blocked");
            gate.Signal(1).unwrap();
            q1.Signal(&probe, 2).unwrap();
            probe.SetEventOnCompletion(2, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let (done, pruned) = rq.sweep_with(&[k1].into_iter().collect(), |f| f.GetCompletedValue());
            assert_eq!((done.len(), pruned.len(), dropped.load(Ordering::SeqCst)), (1, 1, false));
            drop((done, pruned));
            assert!(dropped.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn superseded_texture_waits_for_every_title_queue() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::core::Interface;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let first: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let second: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let polling: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            super::super::present::note_execute(first.as_raw(), &[]);
            super::super::present::note_execute(second.as_raw(), &[]);
            let gate_first: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let gate_second: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            first.Wait(&gate_first, 1).unwrap();
            second.Wait(&gate_second, 1).unwrap();

            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 512,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let mut raw = std::ptr::null_mut();
            let hr = place_pages(dev.as_raw(), 0x7_1000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, false, riid, &mut raw);
            if hr.is_none_or(|hr| hr < 0) || raw.is_null() {
                return crate::gpu::recomp::runner::skip_test("reserved texture unavailable");
            }
            let resource = ID3D12Resource::from_raw(raw);
            let dev_key = dev.as_raw() as usize;
            let bytes = page_bytes_for(dev_key).0;
            assert!(bytes >= 16 * PAGE);

            unmap_superseded(&resource);
            before_execute(&polling);
            assert_eq!(held_unmaps_for(dev_key), 1);
            assert_eq!(page_bytes_for(dev_key).0, bytes, "blocked queues must keep the physical tiles live");

            gate_first.Signal(1).unwrap();
            let first_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            first.Signal(&first_done, 1).unwrap();
            first_done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            before_execute(&polling);
            assert_eq!(held_unmaps_for(dev_key), 1, "the second queue still owns prior work");

            gate_second.Signal(1).unwrap();
            let second_done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            second.Signal(&second_done, 1).unwrap();
            second_done.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            before_execute(&polling);
            assert_eq!(held_unmaps_for(dev_key), 0);
            assert!(page_bytes_for(dev_key).0 < bytes, "tiles return only after every queue completes");

            let mut remap_raw = std::ptr::null_mut();
            let remap_hr = place_pages(dev.as_raw(), 0x7_2000_0000, &desc, D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), None, false, riid, &mut remap_raw);
            assert!(remap_hr.is_some_and(|hr| hr >= 0) && !remap_raw.is_null());
            let remapped = ID3D12Resource::from_raw(remap_raw);
            let remap_bytes = page_bytes_for(dev_key).0;
            first.Wait(&gate_first, 2).unwrap();
            second.Wait(&gate_second, 2).unwrap();
            unmap_superseded(&remapped);
            assert_eq!(held_unmaps_for(dev_key), 1);
            assert!(remap_if_unmapped(&remapped));
            assert_eq!(held_unmaps_for(dev_key), 0, "remapping cancels the deferred unmap");
            assert_eq!(page_bytes_for(dev_key).0, remap_bytes, "cancellation preserves the original tiles");
            gate_first.Signal(2).unwrap();
            gate_second.Signal(2).unwrap();
            drop(remapped);
            drop(resource);
        }
    }

    #[test]
    fn canonical_va_aliases_unmapped_gpu_view_but_preserves_committed_override() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGES_64K: u32 = 0x2040_0000;
        const GRAPHICS_NOACCESS: u32 = 0x800;
        unsafe {
            let cpu = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            let gpu_unmapped = VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert!(cpu != 0 && gpu_unmapped != 0);
            crate::hle::kernelx::mirrors::reserved(cpu, PAGE, PAGES_64K, 0x04);
            crate::hle::kernelx::mirrors::reserved(gpu_unmapped, PAGE, PAGES_64K, GRAPHICS_NOACCESS | 0x01);

            // Unmapped GPU view aliases to its CPU view, and reverse lookup finds the GPU view.
            assert_eq!(canonical_va(gpu_unmapped), cpu);
            assert!(crate::hle::kernelx::mirrors::gpu_views_of(cpu).contains(&gpu_unmapped));

            // Once distinct committed memory is mapped directly at the GPU view, canonical_va must
            // NOT alias it back to the CPU view.
            assert!(!VirtualAlloc(gpu_unmapped as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            assert_eq!(canonical_va(gpu_unmapped), gpu_unmapped);

            crate::hle::kernelx::mirrors::released(gpu_unmapped);
            crate::hle::kernelx::mirrors::released(cpu);
            VirtualFree(gpu_unmapped as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A withdrawn target's pages (`GiveBack::IdleWithdrawn`) wait `IDLE_WITHDRAWN` in their own
    /// queue while those of the other queue go after `IDLE`; one used again meanwhile and idle
    /// again in the other queue goes by that queue's entry, not by the stale one.
    #[test]
    fn withdrawn_pages_wait_longer_in_their_own_queue() {
        use std::collections::{HashMap, VecDeque};
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let (mut idle, mut long): (VecDeque<(PageKey, Instant)>, VecDeque<(PageKey, Instant)>) = (VecDeque::new(), VecDeque::new());
        let mut pages: HashMap<usize, Page> = (1..=3usize).map(|i| (i * PAGE, Page { tile: (0, i as u32), users: 0, idle_since: Some(t0), kinds: 1 })).collect();
        let mut extra: HashMap<(usize, usize), Page> = HashMap::new();
        let mut cooling: VecDeque<(Tile, Instant)> = VecDeque::new();
        idle.push_back((PageKey::Own(PAGE), t0));
        long.push_back((PageKey::Own(2 * PAGE), t0));
        long.push_back((PageKey::Own(3 * PAGE), t0));
        // (page 3 used again at 1 s and idle again, in the other queue, at 2 s)
        pages.get_mut(&(3 * PAGE)).unwrap().idle_since = Some(at(2000));
        idle.push_back((PageKey::Own(3 * PAGE), at(2000)));
        let sweep = |idle: &mut VecDeque<_>, long: &mut VecDeque<_>, pages: &mut HashMap<_, _>, extra: &mut HashMap<_, _>, cooling: &mut VecDeque<_>, now| {
            sweep_idle(idle, pages, extra, cooling, now);
            sweep_idle_after(long, pages, extra, cooling, now, IDLE_WITHDRAWN);
        };
        sweep(&mut idle, &mut long, &mut pages, &mut extra, &mut cooling, t0 + IDLE);
        assert!(!pages.contains_key(&PAGE) && pages.contains_key(&(2 * PAGE)) && pages.contains_key(&(3 * PAGE)));
        sweep(&mut idle, &mut long, &mut pages, &mut extra, &mut cooling, t0 + IDLE_WITHDRAWN);
        assert!(!pages.contains_key(&(2 * PAGE)), "after IDLE_WITHDRAWN");
        assert!(!pages.contains_key(&(3 * PAGE)), "by its newer entry in the other queue");
        assert_eq!(cooling.len(), 3);
        assert!(idle.is_empty() && long.is_empty());
    }

    /// Idle pages go back after `IDLE`, and a sweep looks at the queue of idle pages alone: one
    /// used again stays, one idle again later goes when that is `IDLE` ago, and the sweeps of
    /// 20 000 placements beside 200 000 pages in use take no time to speak of (a look at every
    /// page at each of them: 4 000 000 000 looks).
    /// Over the governor's line a page only sampled textures had goes at once, one a target had
    /// waits its hold, and an entry whose page was used again since is dropped.
    #[test]
    fn pressed_sweep_lets_sampled_only_pages_go_at_once() {
        use std::collections::{HashMap, VecDeque};
        let t0 = Instant::now();
        let page = |tile: u32, kinds: u8| Page { tile: (0, tile), users: 0, idle_since: Some(t0), kinds };
        let mut pages: HashMap<usize, Page> = HashMap::new();
        pages.insert(0x10000, page(1, 0b01));
        pages.insert(0x20000, page(2, 0b10));
        pages.insert(0x30000, page(3, 0b0101));
        let mut used = page(4, 0b01);
        used.users = 1;
        used.idle_since = None;
        pages.insert(0x40000, used);
        let mut extra: HashMap<(usize, usize), Page> = HashMap::new();
        extra.insert((0x50000, 0), page(5, 0b10));
        let mut idle: VecDeque<(PageKey, Instant)> = [0x10000, 0x20000, 0x30000, 0x40000].into_iter().map(|a| (PageKey::Own(a), t0)).collect();
        idle.push_back((PageKey::Extra(0x50000, 0), t0));
        let mut cooling = VecDeque::new();
        let now = t0 + Duration::from_millis(500);
        assert_eq!(sweep_idle_pressed(&mut idle, &mut pages, &mut extra, &mut cooling, now, IDLE), 3);
        assert_eq!(cooling.iter().map(|c| c.0 .1).collect::<Vec<_>>(), [1, 2, 5], "the sampled-only pages, by level too");
        assert!(pages.contains_key(&0x30000), "a render target was bound to it: it waits");
        assert_eq!(idle.len(), 1, "the page in use again is no longer in the queue");
        assert_eq!(sweep_idle_pressed(&mut idle, &mut pages, &mut extra, &mut cooling, t0 + IDLE, IDLE), 1);
        assert!(idle.is_empty() && !pages.contains_key(&0x30000) && pages.contains_key(&0x40000));
        assert!(sampled_only(0b11) && !sampled_only(0) && !sampled_only(0b1000));
    }

    #[test]
    fn idle_pages_are_swept_from_their_queue() {
        use std::collections::{HashMap, VecDeque};
        let t0 = Instant::now();
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut idle: VecDeque<(PageKey, Instant)> = VecDeque::new();
        let mut pages: HashMap<usize, Page> = (0..200_000usize).map(|i| (i * PAGE, Page { tile: (0, i as u32), users: 1, idle_since: None, kinds: 1 })).collect();
        let mut extra: HashMap<(usize, usize), Page> = HashMap::from([((7 * PAGE, 3), Page { tile: (1, 0), users: 1, idle_since: None, kinds: 1 })]);
        let mut cooling: VecDeque<(Tile, Instant)> = VecDeque::new();
        // what `release_tiles` and `bind` do to a page
        fn release(p: &mut Page, idle: &mut VecDeque<(PageKey, Instant)>, key: PageKey, when: Instant) {
            (p.users, p.idle_since) = (0, Some(when));
            idle.push_back((key, when));
        }
        fn use_again(p: &mut Page) {
            (p.users, p.idle_since) = (1, None);
        }
        // pages 1, 2, 3 idle at 0 ms and an extra page at 100 ms; page 2 is used again at
        // 500 ms; page 3 too, and is idle again at 1500 ms
        for a in [PAGE, 2 * PAGE, 3 * PAGE] {
            release(pages.get_mut(&a).unwrap(), &mut idle, PageKey::Own(a), at(0));
        }
        release(extra.get_mut(&(7 * PAGE, 3)).unwrap(), &mut idle, PageKey::Extra(7 * PAGE, 3), at(100));
        use_again(pages.get_mut(&(2 * PAGE)).unwrap());
        use_again(pages.get_mut(&(3 * PAGE)).unwrap());
        release(pages.get_mut(&(3 * PAGE)).unwrap(), &mut idle, PageKey::Own(3 * PAGE), at(1500));

        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(1900));
        assert!(cooling.is_empty() && pages.len() == 200_000 && idle.len() == 5, "nothing is idle for IDLE yet");
        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(2050));
        assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1)], "page 1 alone: 2 is in use, 3 idle since 1500 ms");
        assert!(!pages.contains_key(&PAGE) && pages.contains_key(&(2 * PAGE)) && pages.contains_key(&(3 * PAGE)) && extra.len() == 1);
        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(2150));
        assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1), (1, 0)], "the extra page, idle since 100 ms");
        assert!(extra.is_empty() && pages.len() == 199_999);
        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(3499));
        assert!(pages.contains_key(&(3 * PAGE)));
        sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(3500));
        assert_eq!(cooling.iter().map(|c| c.0).collect::<Vec<_>>(), [(0, 1), (1, 0), (0, 3)]);
        assert!(idle.is_empty() && pages.len() == 199_998 && pages[&(2 * PAGE)].users == 1);

        // every placement sweeps: with nothing idle that is nothing, whatever is in use
        let t = Instant::now();
        for k in 0..20_000u64 {
            sweep_idle(&mut idle, &mut pages, &mut extra, &mut cooling, at(4000 + k));
        }
        assert!(t.elapsed() < Duration::from_secs(2), "{:?} for 20 000 sweeps", t.elapsed());
        assert_eq!(pages.len(), 199_998);
    }

    /// Any 64 KiB page boundary inside `[va, va + bytes)` belongs to that range alone, so
    /// non-overlapping ranges never share an owned page even when only 4 KiB aligned.
    #[test]
    fn owned_pages_never_alias_disjoint_ranges() {
        assert_eq!(owned_pages(0x1_0000, Some(0x1_0000), 4), Some((0x1_0000, 1)));
        assert_eq!(owned_pages(0x1_0000, Some(0x1_4000), 4), Some((0x1_0000, 2)));
        assert_eq!(owned_pages(0x1_4000, Some(0x4000), 4), Some((0x2_0000, 0)));
        assert_eq!(owned_pages(0x1_4000, Some(0x1_0000), 4), Some((0x2_0000, 1)));
        assert_eq!(owned_pages(0x1_4000, Some(0x4_0000), 4), Some((0x2_0000, 4)));
        assert_eq!(owned_pages(0x1_4000, None, 4), None);
        // Exhaustively check 4 KiB-aligned disjoint pairs over 256 KiB.
        const K4: usize = 0x1000;
        for a in (0..16).map(|i| 0x10_0000 + i * K4) {
            for sa in [K4, 4 * K4, 16 * K4, 20 * K4] {
                let (fa, na) = owned_pages(a, Some(sa as u64), 8).unwrap();
                let pa: Vec<usize> = (0..na).map(|i| fa + i * PAGE).collect();
                for b in (0..16).map(|i| 0x10_0000 + i * K4) {
                    for sb in [K4, 4 * K4, 16 * K4, 20 * K4] {
                        if a + sa <= b || b + sb <= a {
                            let (fb, nb) = owned_pages(b, Some(sb as u64), 8).unwrap();
                            for j in 0..nb {
                                assert!(!pa.contains(&(fb + j * PAGE)), "disjoint [{a:#x}..{:#x}) and [{b:#x}..{:#x}) shared page", a + sa, b + sb);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Title textures placed one behind the other, 512 KiB apart: 3D render targets of 33 texels
    /// a side with 8-byte texels, whose size on the console XCL does not model. Each has the pages
    /// of its own texels and no page of the next one, however many tiles the PC's texture has
    /// (18 here: with all of them on the title's pages, the tenth to the eighteenth were the
    /// next texture's first pages, and two such textures wrote over each other).
    #[test]
    fn a_3d_texture_of_unknown_console_size_keeps_off_the_next_textures_pages() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Width: 33,
            Height: 33,
            DepthOrArraySize: 33,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16G16B16A16_FLOAT,
            ..Default::default()
        };
        let bytes = least_texture_bytes(&desc);
        assert_eq!(bytes, Some(33 * 33 * 33 * 8));
        let (a, b, pc_tiles) = (0x12_31f1_0000usize, 0x12_31f9_0000usize, 18);
        let (first_a, n_a) = owned_pages(a, bytes, pc_tiles).unwrap();
        let (first_b, _) = owned_pages(b, bytes, pc_tiles).unwrap();
        assert_eq!((first_a, n_a), (a, 5));
        assert!(first_a + n_a * PAGE <= first_b, "the first texture's pages end before the second's");
        // as it was: every tile on the title's pages
        let (_, all) = owned_pages(a, None, pc_tiles).unwrap();
        assert!(a + all * PAGE > b);
        // a 2D target of unknown size the same way; a block-compressed texture by its blocks
        let d2 = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 2560, Height: 1440, DepthOrArraySize: 1, ..desc };
        assert_eq!(least_texture_bytes(&d2), Some(2560 * 1440 * 8));
        let bc1 = D3D12_RESOURCE_DESC { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM, Width: 1024, Height: 1024, ..d2 };
        assert_eq!(least_texture_bytes(&bc1), Some(256 * 256 * 8));
        assert_eq!(least_texture_bytes(&D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, ..desc }), None);
    }

    /// Reserved only with TILED support, and for MSAA a tiled sample count (#940: the driver
    /// refused R32G8X24_TYPELESS reserved, at 1 and 4 samples, and the debug layer said so).
    #[test]
    fn reserved_needs_tiled_format_and_tiled_msaa() {
        let tiled = D3D12_FORMAT_SUPPORT2_TILED.0;
        assert!(can_reserve(tiled, 1, 0));
        assert!(!can_reserve(0, 1, 0), "format without TILED");
        assert!(can_reserve(tiled, 4, 1));
        assert!(!can_reserve(tiled, 4, 0), "no tiled quality level at 4 samples");
        assert!(!can_reserve(0, 4, 1));
    }

    /// The device's answer agrees with CreateReservedResource: what `reservable` turns away the
    /// driver refuses, what it lets through the driver makes (WARP or a hardware adapter).
    #[test]
    fn reservable_agrees_with_the_driver() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::*;
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                let factory: windows::Win32::Graphics::Dxgi::IDXGIFactory4 = windows::Win32::Graphics::Dxgi::CreateDXGIFactory1().expect("DXGI factory");
                let Ok(warp) = factory.EnumWarpAdapter::<windows::Win32::Graphics::Dxgi::IDXGIAdapter>() else { return };
                let _ = D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev);
            }
            let Some(dev) = dev else { return };
            let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut o as *mut _ as *mut c_void, std::mem::size_of_val(&o) as u32).is_err() || o.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
                return;
            }
            for (format, samples) in [(DXGI_FORMAT_R32G8X24_TYPELESS, 1), (DXGI_FORMAT_R32G8X24_TYPELESS, 4), (DXGI_FORMAT_R32_TYPELESS, 1), (DXGI_FORMAT_R8G8B8A8_UNORM, 1)] {
                let flags = if format == DXGI_FORMAT_R8G8B8A8_UNORM { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 128, Height: 128, DepthOrArraySize: 1, MipLevels: 1, Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, Flags: flags, ..Default::default()
                };
                let mut r: Option<ID3D12Resource> = None;
                let made = dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_ok() && r.is_some();
                assert_eq!(reservable(&dev, &desc), made, "format {} x{samples}: reservable vs CreateReservedResource", format.0);
            }
        }
    }

    /// A placement's arena id, with heaps numbered as they are made.
    fn take(a: &mut Arenas<u32>, va: usize, bytes: usize, align: usize, now: Instant) -> u64 {
        let n = a.list.len() as u32;
        a.take_for(1, va, bytes, align, now, |_, _| Some(n)).0.unwrap().2
    }

    #[test]
    fn an_arena_is_shared_at_its_addresses_and_otherwise_its_placements_size() {
        let (t, a0) = (Instant::now(), 0x1_0000_0000);
        let mut a = Arenas::new();
        let first = take(&mut a, a0, 70 * MIB, PAGE, t);
        assert_eq!(a.bytes(), 70 * MIB, "the placement's size, not 256 MiB");
        // the same address, and a smaller placement inside: the same memory
        assert_eq!(take(&mut a, a0, 70 * MIB, PAGE, t), first);
        assert_eq!(take(&mut a, a0 + 4 * MIB, 8 * MIB, PAGE, t), first);
        // one straddling its end gets an arena of its own size; so does an MSAA target that needs 4 MiB
        let straddle = take(&mut a, a0 + 64 * MIB, 70 * MIB, PAGE, t);
        let msaa = take(&mut a, a0 + 8 * MIB, 8 * MIB, 4 * MIB, t);
        assert!(straddle != first && msaa != first && msaa != straddle);
        assert_eq!(a.bytes(), (70 + 70 + 8) * MIB);
        // the newest arena holding an address is the one placements there share
        assert_eq!(take(&mut a, a0 + 64 * MIB, 4 * MIB, PAGE, t), straddle);
    }

    #[test]
    fn an_arena_no_resource_uses_goes_after_two_seconds() {
        let (t, a0) = (Instant::now(), 0x1_0000_0000);
        let mut a = Arenas::new();
        let id = take(&mut a, a0, 70 * MIB, PAGE, t);
        a.release(id, t);
        // placed again within 2 s: the same memory (with what it holds)
        assert_eq!(take(&mut a, a0, 70 * MIB, PAGE, t + Duration::from_secs(1)), id);
        a.release(id, t + Duration::from_secs(1));
        take(&mut a, a0 + 512 * MIB, MIB, PAGE, t + Duration::from_secs(3) + Duration::from_millis(1));
        assert_eq!(a.bytes(), MIB, "the idle arena went");
    }

    /// The retail game's pattern (HANDOFF): targets packed back to back over 3.5 GB of its
    /// addresses and placed again and again, each round at the last round's addresses or a third
    /// of a target further on, so placements straddle earlier ones. Main's 256 MiB arenas merged
    /// straddled arenas into growing unions while the old ones lived on (15 GB in 2 s).
    #[test]
    fn streamed_targets_stay_bounded() {
        const S: usize = 64 * MIB; // a 3840x2160 D32S8, rounded
        const K: usize = 8; // targets a round
        const SPAN: usize = 3584 * MIB;
        let (t0, a0) = (Instant::now(), 0x1_0000_0000usize);
        let mut a = Arenas::new();
        let mut live: std::collections::VecDeque<Vec<u64>> = std::collections::VecDeque::new();
        let mut bytes = Vec::new();
        for r in 0..400usize {
            let now = t0 + Duration::from_millis(500 * r as u64);
            let start = ((r / 2) * S / 3) % (SPAN - K * S) & !(PAGE - 1);
            live.push_back((0..K).map(|k| take(&mut a, a0 + start + k * S, S, PAGE, now)).collect());
            // a target lives three rounds (1.5 s)
            if live.len() > 3 {
                for id in live.pop_front().unwrap() {
                    a.release(id, now);
                }
            }
            bytes.push(a.bytes());
        }
        // live: 3 rounds of targets; idle and kept (< 2 s): 4 more
        let most = *bytes.iter().max().unwrap();
        assert!(most <= 7 * K * S, "{most} bytes of arenas");
        let early = *bytes[20..120].iter().max().unwrap();
        let late = *bytes[300..].iter().max().unwrap();
        assert!(late <= early, "arenas grow over time: {early} then {late} bytes");
    }

    /// On the GPU: D32S8 targets 256 MiB apart take their own size of video memory, not an arena
    /// of 256 MiB each; depth and stencil survive a clear, CopyResource and a read of both planes;
    /// arenas no target uses go. Needs a hardware adapter (skips on WARP).
    #[test]
    fn d32s8_targets_take_their_own_size_of_video_memory() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::core::Interface;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else { return };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev.filter(|d| tier2(d)) else { return };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let memory: IDXGIAdapter3 = adapter.cast().unwrap();
            let local = || {
                let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let _ = memory.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
                i.CurrentUsage
            };
            let sample = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
            let tex = |w: u64, h: u32| D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: w, Height: h, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32G8X24_TYPELESS, SampleDesc: sample, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, ..Default::default() };
            let ds = D3D12_DEPTH_STENCIL_VALUE { Depth: 1.0, Stencil: 0 };
            let clear = D3D12_CLEAR_VALUE { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, Anonymous: D3D12_CLEAR_VALUE_0 { DepthStencil: ds } };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let place_at = |va: usize, d: &D3D12_RESOURCE_DESC| {
                let mut p = std::ptr::null_mut();
                let hr = place(dev.as_raw(), va, d, D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32, &clear as *const _ as *const c_void, None, riid, &mut p);
                assert!(hr.is_some_and(|hr| hr >= 0) && !p.is_null(), "D32S8 target at {va:#x}");
                ID3D12Resource::from_raw(p)
            };

            // 14 4K targets over 3.5 GB of addresses
            let big = tex(3840, 2160);
            let size = dev.GetResourceAllocationInfo(0, &[big]).SizeInBytes as usize;
            let (used0, arenas0) = (local(), arena_bytes().0);
            let targets: Vec<ID3D12Resource> = (0..14).map(|k| place_at(0x40_0000_0000 + k * 256 * MIB, &big)).collect();
            let (used, arenas) = (local().saturating_sub(used0) as usize, arena_bytes().0 - arenas0);
            println!("14 D32S8 3840x2160 targets ({size} bytes each): {arenas} bytes of arenas, {used} bytes more local video memory");
            assert!(arenas <= 14 * size.next_multiple_of(PAGE), "{arenas} bytes of arenas");
            assert!(used < 14 * 256 * MIB, "{used} bytes of video memory");
            drop(targets);

            // clear one, copy it to another, read both planes back
            let small = tex(64, 64);
            let (a, b) = (place_at(0x48_0000_0000, &small), place_at(0x48_1000_0000, &small));
            let dsv_heap: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() }).unwrap();
            let dsv = dsv_heap.GetCPUDescriptorHandleForHeapStart();
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
            dev.CreateDepthStencilView(&a, Some(&view), dsv);
            let mut layouts = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
            let mut total = 0u64;
            dev.GetCopyableFootprints(&small, 0, 2, 0, Some(layouts.as_mut_ptr()), None, None, Some(&mut total));
            let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: sample, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
            let mut readback: Option<ID3D12Resource> = None;
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback).unwrap();
            let readback = readback.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
            let barrier = |r: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES| {
                let t = D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, StateBefore: from, StateAfter: to };
                D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(t) }, ..Default::default() }
            };
            list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.25, 0x5A, None);
            list.ResourceBarrier(&[barrier(&a, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE), barrier(&b, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_DEST)]);
            list.CopyResource(&b, &a);
            list.ResourceBarrier(&[barrier(&b, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            for (plane, layout) in layouts.iter().enumerate() {
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *layout } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&b), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: plane as u32 } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            // no event: returns when the fence has the value
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let mut p = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut p)).unwrap();
            let bytes = std::slice::from_raw_parts(p as *const u8, total as usize);
            let row = |plane: usize, y: usize| layouts[plane].Offset as usize + y * layouts[plane].Footprint.RowPitch as usize;
            for y in [0, 31, 63] {
                let depth = f32::from_le_bytes(bytes[row(0, y)..row(0, y) + 4].try_into().unwrap());
                assert_eq!((depth, bytes[row(1, y)]), (0.25, 0x5A), "row {y}: depth, stencil");
            }
            readback.Unmap(0, None);
            drop((a, b));

            // 2 s later the arenas no target uses are let go: one new target's is all that is left
            std::thread::sleep(IDLE + Duration::from_millis(100));
            let last = place_at(0x50_0000_0000, &small);
            let small_size = dev.GetResourceAllocationInfo(0, &[small]).SizeInBytes as usize;
            assert_eq!(arena_bytes().0 - arenas0, small_size.next_multiple_of(PAGE));
            drop(last);
        }
    }

    /// Reproduces the multi-pool streaming churn pattern on the active D3D12 driver (comparing
    /// scattered cross-heap `UpdateTileMappings` against single-heap contiguous
    /// `UpdateTileMappings`, both with `FLAG_NONE` and per-texture `Signal`):
    /// `cargo test -p xcl --lib -- --ignored --exact hle::d3d12x::vram::tests::churn_update_tile_mappings_timing --nocapture`
    #[test]
    #[ignore]
    fn churn_update_tile_mappings_timing() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::*;
        unsafe {
            let mut dev: Option<ID3D12Device> = None;
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_11_0, &mut dev).expect("D3D12 device");
            let dev = dev.unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            const HEAPS: usize = 64;
            const TILES_PER_TEX: usize = 32; // 2 MiB tiled texture
            const TEX_COUNT: usize = 256;
            let heap_desc = D3D12_HEAP_DESC {
                SizeInBytes: 64 * PAGE as u64,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_NONE,
            };
            let mut heaps = Vec::with_capacity(HEAPS);
            for _ in 0..HEAPS {
                let mut h: Option<ID3D12Heap> = None;
                dev.CreateHeap(&heap_desc, &mut h).unwrap();
                heaps.push(h.unwrap());
            }
            let tex_desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1024,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let make_textures = || -> Vec<ID3D12Resource> {
                (0..TEX_COUNT)
                    .map(|_| {
                        let mut r: Option<ID3D12Resource> = None;
                        dev.CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                        r.unwrap()
                    })
                    .collect()
            };

            // BEFORE pattern: flat-FIFO cooling scatters each 32-tile texture across 32 heaps,
            // calling UpdateTileMappings(FLAG_NONE) per heap + Signal per texture.
            let old_res = make_textures();
            let mut fval = 0u64;
            let t0 = Instant::now();
            let mut old_calls = 0usize;
            for (k, r) in old_res.iter().enumerate() {
                let tiles: Vec<Tile> = (0..TILES_PER_TEX).map(|i| (((k + i) % HEAPS) as u32, (i % 64) as u32)).collect();
                let mut hs: Vec<u32> = tiles.iter().map(|t| t.0).collect();
                hs.sort_unstable();
                hs.dedup();
                for h in hs {
                    let ranges = heap_ranges(h, &tiles);
                    let flags: Vec<D3D12_TILE_RANGE_FLAGS> = ranges.iter().map(|x| if x.0 { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP }).collect();
                    let offsets: Vec<u32> = ranges.iter().map(|x| x.1).collect();
                    let counts: Vec<u32> = ranges.iter().map(|x| x.2).collect();
                    let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                    let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles.len() as u32, UseBox: false.into(), ..Default::default() };
                    queue.UpdateTileMappings(r, 1, Some(&coord), Some(&region), &heaps[h as usize], ranges.len() as u32, Some(flags.as_ptr()), Some(offsets.as_ptr()), Some(counts.as_ptr()), D3D12_TILE_MAPPING_FLAG_NONE);
                    old_calls += 1;
                }
                fval += 1;
                queue.Signal(&fence, fval).unwrap();
            }
            let old_submit = t0.elapsed();
            fence.SetEventOnCompletion(fval, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let old_total = t0.elapsed();

            // AFTER pattern: per-heap contiguous TilePool -> 1 heap, 1 contiguous range,
            // D3D12_TILE_MAPPING_FLAG_NONE, per-texture Signal.
            let new_res = make_textures();
            let t1 = Instant::now();
            let mut new_calls = 0usize;
            for (k, r) in new_res.iter().enumerate() {
                let h = k % HEAPS;
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let region = D3D12_TILE_REGION_SIZE { NumTiles: TILES_PER_TEX as u32, UseBox: false.into(), ..Default::default() };
                let flag = D3D12_TILE_RANGE_FLAG_NONE;
                let off = 0u32;
                let cnt = TILES_PER_TEX as u32;
                queue.UpdateTileMappings(r, 1, Some(&coord), Some(&region), &heaps[h], 1, Some(&flag), Some(&off), Some(&cnt), D3D12_TILE_MAPPING_FLAG_NONE);
                new_calls += 1;
                fval += 1;
                queue.Signal(&fence, fval).unwrap();
            }
            let new_submit = t1.elapsed();
            fence.SetEventOnCompletion(fval, windows::Win32::Foundation::HANDLE::default()).unwrap();
            let new_total = t1.elapsed();

            println!(
                "BEFORE ({TEX_COUNT} x 2MiB textures, {old_calls} UpdateTileMappings + {TEX_COUNT} Signals): submit={old_submit:?} gpu_done={old_total:?}"
            );
            println!(
                "AFTER  ({TEX_COUNT} x 2MiB textures, {new_calls} UpdateTileMappings + {TEX_COUNT} Signals): submit={new_submit:?} gpu_done={new_total:?}"
            );
            assert!(new_calls < old_calls);
        }
    }

    #[test]
    fn mip_texels_and_range_for_2d_array_3d_and_1d() {
        assert_eq!(mip_texels(64, 32, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 0), 64 * 32);
        assert_eq!(mip_texels(64, 32, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 1), 32 * 16);
        assert_eq!(mip_texels(64, 32, 6, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 2), 16 * 8 * 6);
        assert_eq!(mip_texels(64, 32, 8, D3D12_RESOURCE_DIMENSION_TEXTURE3D.0, 2), 16 * 8 * 2);
        assert_eq!(mip_texels(64, 1, 4, D3D12_RESOURCE_DIMENSION_TEXTURE1D.0, 3), 8 * 4);
        assert_eq!(range_texels(4, 4, 1, D3D12_RESOURCE_DIMENSION_TEXTURE2D.0, 0..3), 16 + 4 + 1);
    }

    #[test]
    fn srv_mip_range_respects_most_detailed_mip_levels_and_min_lod_clamp() {
        assert_eq!(srv_mip_range(5, None), 0..5);
        let srv_2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 1,
                    MipLevels: 3,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 2.75,
                },
            },
            ..Default::default()
        };
        assert_eq!(srv_mip_range(6, Some(&srv_2d)), 2..4);

        let srv_all = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 2,
                    MipLevels: u32::MAX,
                    FirstArraySlice: 0,
                    ArraySize: 2,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..Default::default()
        };
        assert_eq!(srv_mip_range(5, Some(&srv_all)), 2..5);
    }

    #[test]
    fn texel_meta_unions_overlapping_srv_ranges_without_double_counting() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 8,
            Height: 8,
            DepthOrArraySize: 1,
            MipLevels: 4,
            ..Default::default()
        };
        let mut tm = TexelMeta::from_desc(&desc, false);
        assert_eq!(tm.total_texels, 64 + 16 + 4 + 1);
        assert_eq!(tm.resident_texels, 0);

        let srv_low = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 1, MipLevels: 2, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
            },
            ..Default::default()
        };
        assert_eq!(tm.record_srv(Some(&srv_low)), (true, 16 + 4));

        let srv_all = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 4, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
            },
            ..Default::default()
        };
        assert_eq!(tm.record_srv(Some(&srv_all)), (false, 64 + 1));
        assert_eq!(tm.record_srv(Some(&srv_all)), (false, 0));
        assert_eq!(tm.srv_sampled_texels, tm.total_texels);
    }

    #[test]
    fn texel_meta_unions_array_slices_without_counting_the_whole_mip() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 6,
            MipLevels: 1,
            ..Default::default()
        };
        let mut tm = TexelMeta::from_desc(&desc, false);
        let view = |first| D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    FirstArraySlice: first,
                    ArraySize: 1,
                    PlaneSlice: 0,
                    ResourceMinLODClamp: 0.0,
                },
            },
            ..Default::default()
        };
        assert_eq!(tm.record_srv(Some(&view(0))), (true, 4096));
        assert_eq!(tm.record_srv(Some(&view(0))), (false, 0));
        assert_eq!(tm.record_srv(Some(&view(1))), (false, 4096));
        assert_eq!(tm.srv_sampled_texels, 8192);
        assert_eq!(tm.total_texels, 6 * 4096);

        let ms = D3D12_SHADER_RESOURCE_VIEW_DESC {
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2DMSArray: D3D12_TEX2DMS_ARRAY_SRV { FirstArraySlice: 4, ArraySize: 1 },
            },
            ..Default::default()
        };
        assert_eq!(tm.record_srv(Some(&ms)), (false, 4096));
        assert_eq!(tm.srv_sampled_texels, 3 * 4096);
    }

    #[test]
    fn reserved_pool_reuses_matching_key_isolates_state_and_evicts_fifo() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 9,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let k_common = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
        let k_srv = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
        let mut desc2 = desc;
        desc2.Width = 512;
        let k_512 = ReservedKey::from_desc(&desc2, D3D12_RESOURCE_STATE_COMMON.0 as u32);

        let mut pool = ReservedPool::new(2);
        assert_eq!(pool.push(k_common, 0x1000, 1), None);
        assert_eq!(pool.push(k_srv, 0x2000, 1), None);
        // State mismatch does not cross-hit.
        assert_eq!(pool.take(&k_512), None);
        // Third push evicts oldest (0x1000) FIFO.
        assert_eq!(pool.push(k_512, 0x3000, 4), Some(0x1000));
        assert_eq!(pool.take(&k_common), None);
        assert_eq!(pool.take(&k_srv), Some((0x2000, 1)));
        assert_eq!(pool.take(&k_512), Some((0x3000, 4)));
        assert_eq!(pool.live_gen.len(), 0);
        assert_eq!(pool.order.len(), 0);

        // Zero-cap pool immediately returns pushed objects for release.
        let mut disabled = ReservedPool::new(0);
        assert_eq!(disabled.push(k_common, 0x4000, 1), Some(0x4000));
    }

    #[test]
    fn recycled_texture_stays_owned_until_its_mapping_mark_completes() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let key = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
        let mut pool = ReservedPool::new(1);
        let mut pending = std::collections::VecDeque::from([PendingRecycle { key, raw: 0x1000, total: 1, mark: 2 }]);
        assert!(promote_pending(&mut pool, &mut pending, 1).is_empty());
        assert_eq!(pool.take(&key), None, "the pending resource cannot be reused before its mark");
        assert_eq!(pool.push(key, 0x2000, 1), None);
        assert_eq!(pool.push(key, 0x3000, 1), Some(0x2000));
        assert_eq!(pending.len(), 1, "pool pressure cannot evict the pending resource");
        assert_eq!(promote_pending(&mut pool, &mut pending, 2), vec![0x3000]);
        assert!(pending.is_empty());
        assert_eq!(pool.take(&key), Some((0x1000, 1)));
    }

    #[test]
    fn reserved_pool_repark_tombstones_stale_order_and_preserves_fifo() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 9,
            Format: DXGI_FORMAT_BC1_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let k_a = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
        let k_b = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
        let mut desc_c = desc;
        desc_c.Width = 512;
        let k_c = ReservedKey::from_desc(&desc_c, D3D12_RESOURCE_STATE_COMMON.0 as u32);

        // Repeated take -> repark below cap must not accumulate unbounded stale order entries,
        // even when an older entry stays parked at the front of the queue.
        let mut pool = ReservedPool::new(4);
        assert_eq!(pool.push(k_a, 0x1000, 1), None);
        assert_eq!(pool.push(k_b, 0x2000, 1), None);
        for _ in 0..100 {
            assert_eq!(pool.take(&k_b), Some((0x2000, 1)));
            assert_eq!(pool.push(k_b, 0x2000, 1), None);
        }
        assert_eq!(pool.live_gen.len(), 2);
        assert!(pool.order.len() <= 16, "stale order entries accumulated: {}", pool.order.len());

        // At cap, a reparked pointer must be ordered by its current parking time, not its original one.
        let mut cap2 = ReservedPool::new(2);
        assert_eq!(cap2.push(k_a, 0x1000, 1), None); // gen 0
        assert_eq!(cap2.push(k_b, 0x2000, 1), None); // gen 1
        assert_eq!(cap2.take(&k_a), Some((0x1000, 1))); // tombstones gen 0
        assert_eq!(cap2.push(k_a, 0x1000, 1), None); // gen 2 (newer than 0x2000)
        // Third entry at cap=2 must evict 0x2000 (gen 1), NOT reparked 0x1000 (gen 2).
        assert_eq!(cap2.push(k_c, 0x3000, 4), Some(0x2000));
        assert_eq!(cap2.take(&k_b), None);
        assert_eq!(cap2.take(&k_a), Some((0x1000, 1)));
        assert_eq!(cap2.take(&k_c), Some((0x3000, 4)));
        assert_eq!(cap2.live_gen.len(), 0);
        assert_eq!(cap2.order.len(), 0);

        // Non-front stale entry at cap: push A, B, C; take+repark B so stale B(1) remains
        // behind A(0); pushing D evicts A(0), then pushing E must skip stale B(1) and evict C(2).
        let mut cap3 = ReservedPool::new(3);
        assert_eq!(cap3.push(k_a, 0x1000, 1), None);
        assert_eq!(cap3.push(k_b, 0x2000, 1), None);
        assert_eq!(cap3.push(k_c, 0x3000, 4), None);
        assert_eq!(cap3.take(&k_b), Some((0x2000, 1)));
        assert_eq!(cap3.push(k_b, 0x2000, 1), None);
        assert_eq!(cap3.push(k_a, 0x4000, 1), Some(0x1000));
        assert_eq!(cap3.push(k_a, 0x5000, 1), Some(0x3000));
        assert_eq!(cap3.take(&k_b), Some((0x2000, 1)));
    }

    #[test]
    fn reserved_key_tells_clear_values_apart_and_spares_top_up() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 128,
            Height: 128,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let state = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
        let black = D3D12_CLEAR_VALUE { Format: desc.Format, Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0, 0.0, 0.0, 1.0] } };
        let white = D3D12_CLEAR_VALUE { Format: desc.Format, Anonymous: D3D12_CLEAR_VALUE_0 { Color: [1.0; 4] } };
        let (none, k_black, k_white, k_black2) = unsafe {
            (
                ReservedKey::from_desc_clear(&desc, state, std::ptr::null()),
                ReservedKey::from_desc_clear(&desc, state, &black as *const _ as *const c_void),
                ReservedKey::from_desc_clear(&desc, state, &white as *const _ as *const c_void),
                ReservedKey::from_desc_clear(&desc, state, &black as *const _ as *const c_void),
            )
        };
        assert_eq!(none, ReservedKey::from_desc(&desc, state));
        assert_ne!(none, k_black);
        assert_ne!(k_black, k_white);
        assert_eq!(k_black, k_black2);

        let mut pool = ReservedPool::new(8);
        assert_eq!(pool.count(&k_black), 0);
        assert_eq!(pool.push(k_black, 0x1000, 1), None);
        assert_eq!(pool.push(k_black, 0x2000, 1), None);
        assert_eq!(pool.count(&k_black), 2);
        assert_eq!(pool.count(&k_white), 0);
        assert!(pool.take(&k_white).is_none());
        assert!(pool.take(&k_black).is_some());
        assert_eq!(pool.count(&k_black), 1);

        assert_eq!(spares_to_make(0, 2), 2);
        assert_eq!(spares_to_make(1, 2), 1);
        assert_eq!(spares_to_make(5, 2), 0);
        assert_eq!(spares_to_make(0, 0), 0);
    }

    #[test]
    fn live_reserved_is_on_by_default_only_under_wine_on_amd() {
        assert!(live_decide(None, true, || Some(0x1002)));
        assert!(!live_decide(None, true, || Some(0x10de)), "NVIDIA under Wine");
        assert!(!live_decide(None, false, || Some(0x1002)), "AMD on Windows");
        assert!(!live_decide(None, true, || None), "no adapter");
        assert!(!live_decide(Some(""), false, || Some(0x10de)));
        assert!(live_decide(Some("1"), false, || Some(0x10de)), "forced on");
        assert!(live_decide(Some(" 1 "), false, || None), "forced on");
        assert!(!live_decide(Some("0"), true, || Some(0x1002)), "forced off");
        // (forced either way: the adapter is not even asked)
        assert!(live_decide(Some("1"), false, || panic!("asked")));
        // DXVK's DXGI says AMD, the Vulkan device is NVIDIA's: off
        assert!(!live_decide(None, true, || pick_vendor(Some(0x10de), || Some(0x1002))));
        assert!(live_decide(None, true, || pick_vendor(Some(0x1002), || Some(0x10de))));
        // no Vulkan device known: DXGI's vendor
        assert!(live_decide(None, true, || pick_vendor(None, || Some(0x1002))));
    }

    /// Under vkd3d-proton the vendor comes from the Vulkan physical device.
    #[test]
    fn the_vendor_comes_from_vkd3d_protons_vulkan_device() {
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            match vulkan_vendor(&dev) {
                Some(v) => assert!(v != 0 && Some(v) == pick_vendor(Some(v), || None)),
                None => assert!(!crate::util::under_wine(), "vkd3d-proton under Wine has a Vulkan device"),
            }
        }
    }

    #[test]
    fn a_depth_clear_key_ignores_the_union_tail() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let state = D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32;
        // format DXGI_FORMAT_D32_FLOAT (40), depth 1.0, stencil 7, then garbage
        let clear = |stencil: u8, tail: u8| {
            let mut b = [tail; CLEAR_VALUE_BYTES];
            b[..4].copy_from_slice(&40u32.to_le_bytes());
            b[4..8].copy_from_slice(&1.0f32.to_le_bytes());
            b[8] = stencil;
            b
        };
        let key = |b: &[u8; CLEAR_VALUE_BYTES]| unsafe { ReservedKey::from_desc_clear(&desc, state, b.as_ptr() as *const c_void) };
        assert_eq!(key(&clear(7, 0x00)), key(&clear(7, 0xCD)), "the uninitialised tail must not split keys");
        assert_ne!(key(&clear(7, 0x00)), key(&clear(8, 0x00)), "the stencil value counts");
        let mut deeper = clear(7, 0);
        deeper[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        assert_ne!(key(&clear(7, 0)), key(&deeper), "the depth value counts");
        // a colour clear uses all four floats
        let mut colour_desc = desc;
        colour_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        let mut c1 = clear(7, 0);
        let mut c2 = c1;
        c2[19] = 0x3F;
        c1[19] = 0x00;
        unsafe {
            assert_ne!(
                ReservedKey::from_desc_clear(&colour_desc, state, c1.as_ptr() as *const c_void),
                ReservedKey::from_desc_clear(&colour_desc, state, c2.as_ptr() as *const c_void),
                "a colour clear's alpha counts"
            );
        }
    }

    /// The mapping queue's fence of `dev_key`.
    fn queue_fence(dev_key: usize) -> ID3D12Fence {
        match PAGES.lock().unwrap().get(&dev_key) {
            Some(Some(p)) => p.fence.clone(),
            _ => panic!("no pages"),
        }
    }

    /// Owns a fence for a thread that signals it later.
    struct SendFence(ID3D12Fence);
    unsafe impl Send for SendFence {}

    fn signal_later(fence: &ID3D12Fence, value: u64, after_ms: u64) -> std::thread::JoinHandle<()> {
        let f = SendFence(fence.clone());
        std::thread::spawn(move || {
            let f = f;
            std::thread::sleep(std::time::Duration::from_millis(after_ms));
            unsafe { f.0.Signal(value).unwrap() };
        })
    }

    #[test]
    fn wait_fence_returns_at_the_signal_or_times_out() {
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            assert_eq!(wait_fence(&fence, 0, 1000), FenceWait::Done);
            let t = signal_later(&fence, 1, 40);
            match wait_fence(&fence, 1, 5000) {
                FenceWait::Waited(d) => assert!(d >= std::time::Duration::from_millis(30) && d < std::time::Duration::from_millis(4000), "{d:?}"),
                other => panic!("{other:?}"),
            }
            t.join().unwrap();
            match wait_fence(&fence, 2, 30) {
                FenceWait::TimedOut(d) => assert!(d >= std::time::Duration::from_millis(25), "{d:?}"),
                other => panic!("{other:?}"),
            }
            // the timed-out wait left nothing registered: a new event is not signalled when the
            // fence reaches that value afterwards
            use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.Signal(2).unwrap();
            let got = WaitForSingleObject(event, 50);
            let _ = windows::Win32::Foundation::CloseHandle(event);
            assert_eq!(got, windows::Win32::Foundation::WAIT_TIMEOUT, "an old wait signalled a new event");
        }
    }

    /// A clear value is read only as far as it means something: a depth-stencil one that ends
    /// right before an unreadable page.
    #[test]
    fn a_depth_clear_key_reads_only_its_prefix() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 0x2000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            assert!(!base.is_null());
            let mut old = 0;
            assert!(VirtualProtect(base.add(0x1000) as *const c_void, 0x1000, PAGE_NOACCESS, &mut old) != 0);
            let at = base.add(0x1000 - 9);
            at.copy_from_nonoverlapping([40u8, 0, 0, 0].as_ptr(), 4);
            at.add(4).copy_from_nonoverlapping(1.0f32.to_le_bytes().as_ptr(), 4);
            *at.add(8) = 7;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ..Default::default()
            };
            let key = ReservedKey::from_desc_clear(&desc, 0, at as *const c_void);
            assert_eq!(&key.clear[..9], std::slice::from_raw_parts(at, 9));
            assert!(key.clear[9..].iter().all(|&b| b == 0));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// With 3D textures tracked for dumps (`XCL_DUMP_TARGETS`): spares are made by the PC creator,
    /// so an idle one is neither a title's reserved resource nor a dumped 3D texture, and one
    /// released from the pool leaves nothing the dump enumerates; a spare handed to the title by
    /// a placement is tracked.
    #[test]
    fn spares_stay_out_of_dump_tracking_until_handed_out() {
        use std::sync::atomic::Ordering::Relaxed;
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let Some(uma) = crate::gpu::uma::get() else {
                return crate::gpu::recomp::runner::skip_test("no UMA");
            };
            let dev_key = dev.as_raw() as usize;
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            pages.live = true;
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            super::super::lut3d::FORCE_ON.store(true, Relaxed);
            let console = super::super::title_textures::tests::console_desc(4, 32, 32, 32, 1, 28, 0x105);
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let Some(base) = uma.alloc(4 << 20, 0x1_0000).map(|p| p as usize) else {
                super::super::lut3d::FORCE_ON.store(false, Relaxed);
                PAGES.lock().unwrap().remove(&dev_key);
                return crate::gpu::recomp::runner::skip_test("no UMA block");
            };
            let place = |va: usize| -> Option<ID3D12Resource> {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, console.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                (hr >= 0 && !p.is_null()).then(|| ID3D12Resource::from_raw(p))
            };
            let with = |f: &mut dyn FnMut(&mut Pages)| {
                if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                    f(p)
                }
            };
            let pending = || {
                let mut v = Vec::new();
                with(&mut |p| v = p.pending_recycles.iter().map(|r| (r.key, r.raw)).collect());
                v
            };

            // 1. a new 3D texture: tracked; the spares made for its description are not
            let Some(first) = place(base) else {
                super::super::lut3d::FORCE_ON.store(false, Relaxed);
                PAGES.lock().unwrap().remove(&dev_key);
                return crate::gpu::recomp::runner::skip_test("no reserved 3D texture on pages here");
            };
            assert!(first.GetDesc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D);
            assert!(super::super::lut3d::tracked(first.as_raw() as usize), "the title's 3D texture is tracked");
            let spares = pending();
            assert!(!spares.is_empty(), "spares were made for it");
            for &(_, raw) in &spares {
                assert!(!super::super::lut3d::tracked(raw), "an idle spare is not dumped");
                assert!(!super::super::real::is_noted_reserved(raw), "nor kept as a title's reserved resource");
            }

            // 2. its spares reach the pool; one is released as an eviction releases it: the dump's
            //    enumeration does not know it
            with(&mut |p| {
                let last = p.signal_now().unwrap();
                assert!(matches!(wait_fence(&p.fence, last, 5000), FenceWait::Done | FenceWait::Waited(_)));
            });
            drain_recycled();
            let key = spares[0].0;
            let mut evicted = None;
            with(&mut |p| evicted = p.reserved_pool.take(&key));
            let (evicted, _) = evicted.expect("a spare in the pool");
            release_evicted(vec![evicted]);
            assert!(!super::super::lut3d::tracked(evicted));
            assert!(super::super::lut3d::to_dump().iter().all(|(_, r, _, _)| r.as_raw() as usize != evicted), "a released spare is not enumerated");

            // 3. the next placement of that description takes a spare from the pool: tracked now
            let left: Vec<usize> = spares.iter().map(|s| s.1).filter(|&r| r != evicted).collect();
            let second = place(base + (1 << 20)).expect("placed");
            let raw2 = second.as_raw() as usize;
            assert!(left.contains(&raw2), "the placement took a spare");
            assert!(super::super::lut3d::tracked(raw2), "a spare handed to the title is tracked");
            assert!(super::super::real::is_noted_reserved(raw2), "and kept as its reserved resource");

            super::super::lut3d::FORCE_ON.store(false, Relaxed);
            drop((first, second));
            let rest: Vec<usize> = {
                let mut v = Vec::new();
                with(&mut |p| {
                    let last = p.signal_now().unwrap();
                    let _ = wait_fence(&p.fence, last, 5000);
                    v = p.pending_recycles.drain(..).map(|r| r.raw).collect();
                    while let Some((raw, _)) = p.reserved_pool.take(&key) {
                        v.push(raw);
                    }
                });
                v
            };
            release_evicted(rest);
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// A cold texture with lazy levels queues no mapping, so the Signal after its new reserved
    /// texture is all that says its page tables exist: when it cannot be queued a retry is, and
    /// waited for; when that fails too the placement fails with nothing left behind.
    #[test]
    fn a_lazy_placement_without_a_readiness_signal_is_not_handed_out() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            pages.live = true;
            let queue = pages.queue.clone();
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            let with = |f: &mut dyn FnMut(&mut Pages)| {
                if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                    f(p)
                }
            };
            let desc = |w: u64| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: 512,
                DepthOrArraySize: 1,
                MipLevels: 10,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let place = |va: usize, d: &D3D12_RESOURCE_DESC| -> (Option<HRESULT>, *mut c_void) {
                let mut p = std::ptr::null_mut();
                let hr = place_on_pages(&dev, dev.as_raw(), va, d, 0, std::ptr::null(), Some(4 << 20), false, true, riid, &mut p);
                (hr, p)
            };
            let snapshot = || {
                let mut t = (0, 0, 0, 0);
                with(&mut |p| t = (p.value, p.targets.len(), p.pending_recycles.len(), p.spares_in_flight.len()));
                t
            };

            // 1. the first Signal fails, the retry is queued behind a held mapping queue: the
            //    placement returns only once that retry has completed
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            open_at_the_latest(&gate);
            let (v0, ..) = snapshot();
            FAIL_SIGNALS.with(|f| f.set(1));
            let opener = signal_later(&gate, 1, 80);
            let t0 = std::time::Instant::now();
            let (hr, p) = place(0x7000_0000, &desc(512));
            let took = t0.elapsed();
            FAIL_SIGNALS.with(|f| f.set(0));
            opener.join().unwrap();
            assert!(hr.is_some_and(|h| h >= 0) && !p.is_null(), "placed after the retry");
            assert!(took >= std::time::Duration::from_millis(60), "it waited for the retried Signal: {took:?}");
            let mut retried = 0;
            with(&mut |pg| retried = pg.value);
            assert!(retried > v0, "a later Signal was queued");
            assert!(matches!(wait_fence(&queue_fence(dev_key), v0 + 1, 0), FenceWait::Done), "and completed before the title got the texture");
            assert!(has_lazy_levels(p as usize), "a lazy-level texture");
            let first = ID3D12Resource::from_raw(p);

            // 2. no Signal at all: no resource, nothing kept of it (the spares of 1. in the pool
            //    first, so nothing moves meanwhile)
            with(&mut |pg| {
                let v = pg.value;
                let _ = wait_fence(&pg.fence, v, 5000);
            });
            drain_recycled();
            let before = snapshot();
            let placed_before = PLACED_TEXTURES.lock().unwrap().as_ref().map_or(0, |t| t.len());
            FAIL_SIGNALS.with(|f| f.set(2));
            let (hr, p) = place(0x7100_0000, &desc(256));
            FAIL_SIGNALS.with(|f| f.set(0));
            assert!(hr.is_none() && p.is_null(), "no texture without a readiness Signal");
            assert_eq!(snapshot(), before, "no value, target, spare or reservation left behind");
            assert_eq!(PLACED_TEXTURES.lock().unwrap().as_ref().map_or(0, |t| t.len()), placed_before);

            drop(first);
            let spares: Vec<usize> = {
                let mut v = Vec::new();
                with(&mut |pg| {
                    let last = pg.signal_now().unwrap();
                    let _ = wait_fence(&pg.fence, last, 5000);
                    v = pg.pending_recycles.drain(..).map(|r| r.raw).collect();
                    v.extend(pg.reserved_pool.by_key.drain().flat_map(|(_, b)| b.into_iter().map(|e| e.0)));
                    pg.reserved_pool.live_gen.clear();
                    pg.reserved_pool.order.clear();
                });
                v
            };
            release_evicted(spares);
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// Placements of one description at once reserve their spares under the lock: together they
    /// make no more than `reserved_spares`. The mapping queue is held, so no spare reaches the pool
    /// (and gets topped up again) meanwhile.
    #[test]
    fn concurrent_placements_make_at_most_the_spares_of_one() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use std::sync::atomic::Ordering::Relaxed;
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            pages.live = true;
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            pages.queue.Wait(&gate, 1).unwrap();
            open_at_the_latest(&gate);
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            const THREADS: usize = 4;
            let made0 = LIVE_STATS[2].load(Relaxed);
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
            struct SendDev(ID3D12Device);
            unsafe impl Send for SendDev {}
            let workers: Vec<_> = (0..THREADS)
                .map(|i| {
                    let (d, b) = (SendDev(dev.clone()), barrier.clone());
                    std::thread::spawn(move || {
                        let d = d;
                        let desc = D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: 256,
                            Height: 256,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            ..Default::default()
                        };
                        let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
                        let mut p = std::ptr::null_mut();
                        b.wait();
                        let hr = place_on_pages(&d.0, d.0.as_raw(), 0x5000_0000 + i * 0x10_0000, &desc, 0, std::ptr::null(), Some(256 * 256 * 4), false, false, riid, &mut p);
                        assert!(hr.is_some_and(|h| h >= 0) && !p.is_null());
                        p as usize
                    })
                })
                .collect();
            // (every placement waits for its page tables behind the gate; open it once all reserved)
            std::thread::sleep(std::time::Duration::from_millis(300));
            gate.Signal(1).unwrap();
            let placed: Vec<usize> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            let made = LIVE_STATS[2].load(Relaxed) - made0;
            assert!(made <= reserved_spares() as u64, "{made} spares made for {THREADS} placements at once");
            for raw in placed {
                drop(ID3D12Resource::from_raw(raw as *mut c_void));
            }
            let spares: Vec<usize> = match PAGES.lock().unwrap().get_mut(&dev_key) {
                Some(Some(p)) => {
                    assert!(p.spares_in_flight.is_empty(), "all reservations given back");
                    let last = p.signal_now().unwrap();
                    let _ = wait_fence(&p.fence, last, 5000);
                    p.pending_recycles.drain(..).map(|r| r.raw).collect()
                }
                _ => Vec::new(),
            };
            for raw in spares {
                drop(ID3D12Resource::from_raw(raw as *mut c_void));
            }
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// `place_on_pages` with the device's `live` flag set: a new texture waits for its page tables
    /// and tops its description up with spares; the next one comes from the pool without a wait;
    /// with the flag off, no spares and no wait.
    #[test]
    fn live_placements_wait_when_new_and_take_spares_without_waiting() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use std::sync::atomic::Ordering::Relaxed;
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            pages.live = true;
            let queue = pages.queue.clone();
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            let desc = |w: u64| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: w,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let state = D3D12_RESOURCE_STATE_COMMON.0 as u32;
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let place = |va: usize, d: &D3D12_RESOURCE_DESC| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = place_on_pages(&dev, dev.as_raw(), va, d, state, std::ptr::null(), Some(d.Width * 256 * 4), false, false, riid, &mut p);
                assert!(hr.is_some_and(|h| h >= 0) && !p.is_null(), "placed at {va:#x}");
                ID3D12Resource::from_raw(p)
            };
            let key = |d: &D3D12_RESOURCE_DESC| ReservedKey::from_desc(&D3D12_RESOURCE_DESC { Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE, ..*d }, state);
            let pending = |k: &ReservedKey| match PAGES.lock().unwrap().get(&dev_key) {
                Some(Some(p)) => p.pending_recycles.iter().filter(|r| r.key == *k).count() + p.reserved_pool.count(k),
                _ => 0,
            };
            let waits = || NEW_WAITS[0].load(Relaxed);

            // 1. new: held behind a gate on the mapping queue, it waits until the gate opens
            let d256 = desc(256);
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            open_at_the_latest(&gate);
            let opener = signal_later(&gate, 1, 60);
            let (w0, t0) = (waits(), std::time::Instant::now());
            let first = place(0x4000_0000, &d256);
            let took = t0.elapsed();
            opener.join().unwrap();
            assert_eq!(waits(), w0 + 1, "a new reserved texture waits for its page tables");
            assert!(took >= std::time::Duration::from_millis(40), "it waited for the gate: {took:?}");
            assert_eq!(pending(&key(&d256)), 2, "two spares made ahead");

            // 2. the next one of that description: a spare from the pool, no wait
            let (fence, value) = match PAGES.lock().unwrap().get(&dev_key) {
                Some(Some(p)) => (p.fence.clone(), p.value),
                _ => unreachable!(),
            };
            assert!(matches!(wait_fence(&fence, value, 5000), FenceWait::Done | FenceWait::Waited(_)));
            let w1 = waits();
            let second = place(0x4010_0000, &d256);
            assert_eq!(waits(), w1, "a spare from the pool does not wait");
            assert_eq!(pending(&key(&d256)), 2, "and its description is topped up again");

            // 3. gated off: no spares, no wait
            if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                p.live = false;
            }
            let d512 = desc(512);
            let w2 = waits();
            let third = place(0x4020_0000, &d512);
            assert_eq!(waits(), w2, "no wait when off");
            assert_eq!(pending(&key(&d512)), 0, "no spares when off");

            drop((first, second, third));
            let _ = queue;
            let spares: Vec<usize> = match PAGES.lock().unwrap().get_mut(&dev_key) {
                Some(Some(p)) => {
                    let last = p.signal_now().unwrap();
                    let _ = wait_fence(&p.fence, last, 5000);
                    let mut v: Vec<usize> = p.pending_recycles.drain(..).map(|r| r.raw).collect();
                    for k in [key(&d256), key(&d512)] {
                        while let Some((raw, _)) = p.reserved_pool.take(&k) {
                            v.push(raw);
                        }
                    }
                    v
                }
                _ => Vec::new(),
            };
            for raw in spares {
                assert!(!super::super::real::is_noted_reserved(raw), "a spare is not kept as a title's reserved resource");
                drop(ID3D12Resource::from_raw(raw as *mut c_void));
            }
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// A spare made while the mapping queue is held enters the pool only once a Signal sent
    /// after it completes - before that its VA may have no page table entries.
    #[test]
    fn a_spare_reaches_the_pool_only_after_its_signal() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let state = D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32;
            let key = ReservedKey::from_desc(&desc, state);
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            pages.queue.Wait(&gate, 1).unwrap();
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_RENDER_TARGET, None, &mut r).unwrap();
            let raw = r.unwrap().into_raw() as usize;
            let mark = pages.signal_now().unwrap();
            pages.pending_recycles.push_back(PendingRecycle { key, raw, total: 1, mark });
            assert!(promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, pages.fence.GetCompletedValue()).is_empty());
            assert_eq!(pages.reserved_pool.count(&key), 0, "a spare behind the held queue is not live yet");
            gate.Signal(1).unwrap();
            let _ = pages.fence.SetEventOnCompletion(mark, windows::Win32::Foundation::HANDLE::default());
            assert!(promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, pages.fence.GetCompletedValue()).is_empty());
            assert_eq!(pages.reserved_pool.take(&key), Some((raw, 1)));
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
        }
    }

    #[test]
    fn reserved_resource_recycle_unmaps_reuses_and_remaps_on_gpu() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            let Some(mut pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 9,
                Format: DXGI_FORMAT_BC1_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let res = r.unwrap();
            let raw = res.into_raw() as usize;
            let raw_ptr = raw as *mut c_void;
            let borrowed = ID3D12Resource::from_raw_borrowed(&raw_ptr).unwrap();
            let mut total = 0u32;
            dev.GetResourceTiling(borrowed, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
            assert!(total >= 1);

            let key = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_COMMON.0 as u32);
            let (used1, extra1) = pages.bind(&dev, borrowed, 0x2000_0000, Some(total as u64 * PAGE as u64), total, false, 1, &[]).expect("initial bind");
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            pages.queue.Wait(&gate, 1).unwrap();
            pages.unmap(borrowed, total);
            pages.release_tiles(used1, extra1, std::time::Instant::now(), false);
            let mark = pages.value;
            pages.pending_recycles.push_back(PendingRecycle { key, raw, total, mark });
            let before_completion = pages.fence.GetCompletedValue();
            let early = promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, before_completion);
            let early_hit = pages.reserved_pool.take(&key);
            gate.Signal(1).unwrap();
            let _ = pages.fence.SetEventOnCompletion(mark, windows::Win32::Foundation::HANDLE::default());
            assert!(before_completion < mark, "the mapping queue was held behind the gate");
            assert!(early.is_empty() && early_hit.is_none(), "a pending unmap must not publish the texture");
            assert_eq!(pages.pending_recycles.len(), 1);
            assert!(promote_pending(&mut pages.reserved_pool, &mut pages.pending_recycles, pages.fence.GetCompletedValue()).is_empty());
            assert!(pages.pending_recycles.is_empty());

            // Mismatched state does not reuse it.
            let wrong_state = ReservedKey::from_desc(&desc, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 as u32);
            assert_eq!(pages.reserved_pool.take(&wrong_state), None);

            // Matching desc + state pops the exact same resource and rebinds cleanly to a new VA.
            let (reused_raw, reused_total) = pages.reserved_pool.take(&key).expect("recycle hit");
            assert_eq!(reused_raw, raw);
            assert_eq!(reused_total, total);
            let reused_ptr = reused_raw as *mut c_void;
            let reused = ID3D12Resource::from_raw_borrowed(&reused_ptr).unwrap();
            let (used2, extra2) = pages.bind(&dev, reused, 0x2010_0000, Some(total as u64 * PAGE as u64), reused_total, false, 1, &[]).expect("rebind after recycle");
            pages.unmap(reused, reused_total);
            pages.release_tiles(used2, extra2, std::time::Instant::now(), false);
            // Wait for unmap on the tile-mapping queue before dropping the resource and heaps.
            let _ = pages.fence.SetEventOnCompletion(pages.value, windows::Win32::Foundation::HANDLE::default());
            drop(ID3D12Resource::from_raw(reused_raw as *mut c_void));
        }
    }

    #[test]
    fn reserved_resource_with_private_data_is_excluded_from_recycle() {
        use crate::hle::d3d12x::{late_release, real, title_textures};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC1_UNORM, DXGI_SAMPLE_DESC};
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            real::adopt(dev.as_raw(), real::Kind::Device);
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Alignment: 0,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 9,
                Format: DXGI_FORMAT_BC1_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: D3D12_RESOURCE_FLAG_NONE,
            };
            let desc_bytes: [u8; 0x38] = std::mem::transmute(desc);
            let backing = vec![0u8; 256 * 1024];
            let va = ((backing.as_ptr() as usize) + PAGE - 1) & !(PAGE - 1);
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;

            let place = |slot_va: usize| -> Option<*mut c_void> {
                let mut ppv: *mut c_void = std::ptr::null_mut();
                let hr = place_on_pages(
                    &dev,
                    dev.as_raw(),
                    slot_va,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON.0 as u32,
                    std::ptr::null(),
                    Some(64 * 1024),
                    false,
                    false,
                    riid,
                    &mut ppv,
                )?;
                assert!(hr >= 0 && !ppv.is_null());
                let _ = title_textures::register(dev.as_raw(), ppv, slot_va, &desc_bytes, D3D12_RESOURCE_STATE_COMMON);
                Some(ppv)
            };

            let Some(raw_a) = place(va) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            let custom_guid = windows::core::GUID::from_u128(0x11223344_5566_7788_99aa_bbccddeeff01);
            let iface_guid = windows::core::GUID::from_u128(0x11223344_5566_7788_99aa_bbccddeeff02);
            let payload: u32 = 0xDEAD_BEEF;
            {
                let a = ID3D12Resource::from_raw_borrowed(&raw_a).unwrap();
                a.SetPrivateData(&custom_guid, 4, Some(&payload as *const u32 as *const c_void)).unwrap();
                let mut got = 0u32;
                let mut sz = 4u32;
                a.GetPrivateData(&custom_guid, &mut sz, Some(&mut got as *mut u32 as *mut c_void)).unwrap();
                assert_eq!(got, payload);
            }
            // Release A through its adopted vtable; private data excludes it from the recycle pool.
            drop(ID3D12Resource::from_raw(raw_a));
            late_release::drain_known(true);

            // Matching texture B must behave like a fresh resource (no stale private data).
            let raw_b = place(va).expect("place B");
            {
                let b = ID3D12Resource::from_raw_borrowed(&raw_b).unwrap();
                let mut got = 0u32;
                let mut sz = 4u32;
                assert!(
                    b.GetPrivateData(&custom_guid, &mut sz, Some(&mut got as *mut u32 as *mut c_void)).is_err(),
                    "private data leaked from released texture A into fresh texture B"
                );
                // Also verify SetPrivateDataInterface excludes B from reuse.
                let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                b.SetPrivateDataInterface(&iface_guid, &fence).unwrap();
                drop(fence);
            }
            drop(ID3D12Resource::from_raw(raw_b));
            late_release::drain_known(true);

            // Matching texture C must have no leaked interface data; untagged C then recycles into D.
            let raw_c = place(va).expect("place C");
            {
                let c = ID3D12Resource::from_raw_borrowed(&raw_c).unwrap();
                let mut ptr: *mut c_void = std::ptr::null_mut();
                let mut sz = std::mem::size_of::<*mut c_void>() as u32;
                assert!(
                    c.GetPrivateData(&iface_guid, &mut sz, Some(&mut ptr as *mut *mut c_void as *mut c_void)).is_err(),
                    "SetPrivateDataInterface leaked from released texture B into fresh texture C"
                );
            }
            drop(ID3D12Resource::from_raw(raw_c));
            late_release::drain_known(true);

            // C may still be held by the mapping queue after its title-side Release.
            let start = std::time::Instant::now();
            let pending_mark = loop {
                late_release::drain_known(true);
                let g = PAGES.lock().unwrap();
                let pages = g.get(&(dev.as_raw() as usize)).and_then(Option::as_ref).unwrap();
                if pages.reserved_pool.live_gen.contains_key(&(raw_c as usize)) {
                    break None;
                }
                if let Some(item) = pages.pending_recycles.iter().find(|p| p.raw == raw_c as usize) {
                    break Some((pages.fence.clone(), item.mark));
                }
                assert!(start.elapsed() < std::time::Duration::from_secs(5), "C did not reach the recycle queue");
                drop(g);
                std::thread::yield_now();
            };
            if let Some((fence, mark)) = pending_mark {
                let _ = fence.SetEventOnCompletion(mark, windows::Win32::Foundation::HANDLE::default());
                drain_recycled();
            }

            let raw_d = place(va).expect("place D");
            assert_eq!(raw_d, raw_c, "untagged texture C should still recycle into D");
            drop(ID3D12Resource::from_raw(raw_d));
            late_release::drain_known(true);
        }
    }

    /// A Signal that fails leaves `value` where a Signal reached it, so queues waiting for it
    /// (`before_execute`) are not held forever.
    #[test]
    fn a_failed_signal_leaves_the_value_a_signal_reached() {
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                let reached_value = p.signal_now().expect("a Signal");
                FAIL_SIGNALS.with(|f| f.set(1));
                assert_eq!(p.signal_now(), None);
                assert_eq!(p.value, reached_value, "a failed Signal does not move the value queues wait for");
                assert!(reached(&p.fence, p.value, 5000), "the value is reached");
                FAIL_SIGNALS.with(|f| f.set(0));
            }
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// A one-shot mapping queue gate with an unwind release and a watchdog.
    struct Gate {
        fence: ID3D12Fence,
        section: &'static str,
        state: Arc<AtomicU8>,
        cancel: Option<mpsc::Sender<()>>,
    }

    impl Gate {
        const ARMED: u8 = 0;
        const OPENED: u8 = 1;
        const RESCUED: u8 = 2;

        unsafe fn new(dev: &ID3D12Device, queue: &ID3D12CommandQueue, section: &'static str) -> Self {
            // Use the PC slot on the adopted device to keep this fence outside the title hooks.
            type CreateFence = unsafe extern "system" fn(
                *mut c_void, u64, D3D12_FENCE_FLAGS, *const windows::core::GUID, *mut *mut c_void,
            ) -> windows::core::HRESULT;
            let slot = std::mem::offset_of!(ID3D12Device_Vtbl, CreateFence) / std::mem::size_of::<usize>();
            let create: CreateFence = std::mem::transmute(super::super::real::orig_fn(dev.as_raw(), slot));
            let mut raw = std::ptr::null_mut();
            create(dev.as_raw(), 0, D3D12_FENCE_FLAG_NONE, &ID3D12Fence::IID, &mut raw)
                .ok().expect("create the mapping queue gate");
            assert!(!raw.is_null(), "CreateFence returned no mapping queue gate");
            let fence = ID3D12Fence::from_raw(raw);
            let state = Arc::new(AtomicU8::new(Self::ARMED));
            let (cancel, stop) = mpsc::channel();
            let (worker_fence, worker_state) = (fence.clone(), state.clone());
            // Detach so teardown cannot join a worker stuck in the native Signal call.
            drop(std::thread::spawn(move || {
                if stop.recv_timeout(std::time::Duration::from_secs(10)) == Err(RecvTimeoutError::Timeout)
                    && worker_state.compare_exchange(Self::ARMED, Self::RESCUED, Ordering::AcqRel, Ordering::Acquire).is_ok()
                {
                    if let Err(err) = worker_fence.Signal(1) {
                        eprintln!("{section}: mapping queue gate watchdog Signal failed: {err}");
                    }
                }
            }));
            let gate = Self { fence, section, state, cancel: Some(cancel) };
            gate.checked(super::super::real::native_queue_wait(queue, &gate.fence, 1))
                .expect("queue the mapping gate wait");
            gate
        }

        fn open(&mut self) {
            self.checked(unsafe { self.fence.Signal(1) }).expect("open the mapping queue gate");
            // Commit the open before cancelling the worker, even if its timer has expired.
            let _ = self.state.compare_exchange(Self::ARMED, Self::OPENED, Ordering::AcqRel, Ordering::Acquire);
            drop(self.cancel.take());
            self.checked(());
        }

        fn checked<T>(&self, result: T) -> T {
            assert_ne!(self.state.load(Ordering::Acquire), Self::RESCUED, "{}: the mapping queue gate watchdog fired", self.section);
            result
        }
    }

    impl Drop for Gate {
        fn drop(&mut self) {
            if self.cancel.is_some() && unsafe { self.fence.GetCompletedValue() } == 0 {
                let _ = unsafe { self.fence.Signal(1) };
            }
        }
    }

    /// A watchdog for a test fence that holds a queue: it opens it after 10 s at the latest, so a
    /// test that holds a shared device's mapping queue can fail but never hang the test process.
    fn open_at_the_latest(fence: &ID3D12Fence) {
        struct F(ID3D12Fence);
        unsafe impl Send for F {}
        let f = F(fence.clone());
        std::thread::spawn(move || {
            let f = f;
            std::thread::sleep(std::time::Duration::from_secs(10));
            unsafe {
                if f.0.GetCompletedValue() < 1 {
                    let _ = f.0.Signal(1);
                }
            }
        });
    }

    /// `fence` reaches `value` within `ms` (polled).
    fn reached(fence: &ID3D12Fence, value: u64, ms: u64) -> bool {
        let end = std::time::Instant::now() + std::time::Duration::from_millis(ms);
        loop {
            if unsafe { fence.GetCompletedValue() } >= value {
                return true;
            }
            if std::time::Instant::now() >= end {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    /// A bind and a NULL unmap whose Signals fail are covered by a later Signal before anything
    /// counts on them: `before_execute` queues one and has the title's queue wait for it (or says
    /// the work must not go when it cannot), and a retired texture stays out of the pool until one
    /// completes. The mapping queue is held behind a test fence meanwhile.
    #[test]
    fn mappings_whose_signal_failed_get_a_later_mark_before_use() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            let (mq, mfence) = (pages.queue.clone(), pages.fence.clone());
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            let with = |f: &mut dyn FnMut(&mut Pages)| {
                if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                    f(p)
                }
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 256,
                Height: 256,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
            let res = r.unwrap();
            let mut total = 0u32;
            dev.GetResourceTiling(&res, Some(&mut total), None, None, None, 0, std::ptr::null_mut());
            let title: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let title_fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let done = |f: &ID3D12Fence, v: u64| reached(f, v, 5000);

            // mark N, completed
            let mut n = 0;
            with(&mut |p| n = p.signal_now().unwrap());
            assert!(done(&mfence, n));
            assert!(before_execute(&title));

            // a bind whose Signal fails, behind a held mapping queue
            let mut gate = Gate::new(&dev, &mq, "bind");
            FAIL_SIGNALS.with(|f| f.set(1));
            let mut bound = None;
            with(&mut |p| bound = p.bind(&dev, &res, 0x6000_0000, Some(total as u64 * PAGE as u64), total, false, 1, &[]));
            let (used, extra) = gate.checked(bound).expect("bound");
            with(&mut |p| assert!(p.unmarked && p.value == n, "the bind has no mark of its own"));

            // The replacement Signal succeeds, but a failed consumer Wait must not be cached.
            FAIL_MAPPING_WAIT.with(|fail| fail.set(true));
            assert!(!gate.checked(before_execute(&title)), "a failed Wait must refuse submission");
            with(&mut |p| {
                assert!(!p.unmarked && p.value == n + 1);
                assert_eq!(p.waited.get(&(title.as_raw() as usize)), Some(&n));
            });

            // The next submission retries the Wait for N+1.
            assert!(gate.checked(before_execute(&title)), "the Wait can be queued on retry");
            gate.checked(super::super::real::native_queue_signal(&title, &title_fence, 1)).unwrap();
            assert!(!gate.checked(reached(&title_fence, 1, 100)), "the title's work waits for N+1");
            gate.open();
            assert!(done(&title_fence, 1), "and goes once N+1 is done");

            // no Signal at all: the work must not go
            with(&mut |p| p.unmarked = true);
            FAIL_SIGNALS.with(|f| f.set(1));
            assert!(!before_execute(&title), "no mark: the submit must wait for one");
            FAIL_SIGNALS.with(|f| f.set(0));

            // a held unmap that becomes releasable inside before_execute, its NULL mapping's Signal
            // failing: before_execute queues a later mark after it and the work waits for that
            let held = |va: usize| -> ID3D12Resource {
                let mut r: Option<ID3D12Resource> = None;
                dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).unwrap();
                let r = r.unwrap();
                let done_fence: ID3D12Fence = dev.CreateFence(1, D3D12_FENCE_FLAG_NONE).unwrap();
                with(&mut |p| {
                    let (used, used_extra) = p.bind(&dev, &r, va, Some(total as u64 * PAGE as u64), total, false, 1, &[]).expect("bound");
                    let mark = p.signal_now().expect("a Signal");
                    assert!(reached(&p.fence, mark, 5000));
                    p.held_unmaps.push(HeldUnmap { res: r.clone(), total, used, used_extra, level_tiles: Vec::new(), marks: vec![(done_fence.clone(), 1)], give: GiveBack::Idle });
                });
                r
            };
            let held_a = held(0x6100_0000);
            let mut before = 0;
            with(&mut |p| before = p.value);
            let mut gate3 = Gate::new(&dev, &mq, "held unmap");
            FAIL_SIGNALS.with(|f| f.set(1));
            let can_execute = before_execute(&title);
            FAIL_SIGNALS.with(|f| f.set(0));
            assert!(gate3.checked(can_execute), "a later Signal could be queued");
            with(&mut |p| {
                assert!(p.held_unmaps.is_empty(), "the held unmap was released");
                assert!(!p.unmarked && p.value == before + 1, "and a later Signal covers its NULL mapping");
            });
            gate3.checked(super::super::real::native_queue_signal(&title, &title_fence, 2)).unwrap();
            assert!(!gate3.checked(reached(&title_fence, 2, 100)), "the title's work waits for it");
            gate3.open();
            assert!(done(&title_fence, 2));
            // the same with no Signal at all: the work must not go
            let held_b = held(0x6200_0000);
            FAIL_SIGNALS.with(|f| f.set(2));
            assert!(!before_execute(&title), "no mark for the released unmap: the submit waits for one");
            FAIL_SIGNALS.with(|f| f.set(0));
            with(&mut |p| assert!(p.held_unmaps.is_empty() && p.unmarked));
            assert!(before_execute(&title), "a Signal again: the work goes");
            drop((held_a, held_b));

            // a retired texture's NULL unmap whose Signal fails, and the retry too
            let raw = res.clone().into_raw() as usize;
            with(&mut |p| {
                p.release_tiles(used.clone(), extra.clone(), std::time::Instant::now(), false);
            });
            let mut gate2 = Gate::new(&dev, &mq, "recycle");
            let key = ReservedKey::from_desc(&desc, 0);
            {
                let _drain_guard = RECYCLE_DRAIN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                park_recyclable(raw, RecycleInfo { dev_key, key, total, was_mapped: true }, 0);
                FAIL_SIGNALS.with(|f| f.set(2));
                let queued = recycle_ready(raw);
                FAIL_SIGNALS.with(|f| f.set(0));
                assert!(gate2.checked(queued));
                with(&mut |p| assert!(p.pending_recycles.iter().any(|r| r.raw == raw && r.mark == UNMARKED), "no mark yet"));
                // Retry on this thread while the background drainer is still excluded.
                with(&mut |p| p.mark_pending_recycles());
            }
            drain_recycled();
            gate2.checked(());
            let mut later = 0;
            with(&mut |p| {
                assert_eq!(p.reserved_pool.count(&key), 0, "not in the pool before a mark completes");
                later = p.pending_recycles.iter().find(|r| r.raw == raw).expect("still pending").mark;
                assert!(later != UNMARKED && later > n + 1, "a later Signal was queued for it");
            });
            gate2.open();
            assert!(done(&mfence, later));
            drain_recycled();
            let mut back = None;
            with(&mut |p| {
                assert_eq!(p.reserved_pool.count(&key), 1, "in the pool once its mark completed");
                back = p.reserved_pool.take(&key);
            });
            assert_eq!(back.map(|b| b.0), Some(raw));
            drop(ID3D12Resource::from_raw(raw as *mut c_void));
            drop(res);
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }

    /// Spares whose Signal fails are released instead of queued for the pool, no value is published
    /// for them, and their reservation is given back.
    #[test]
    fn spares_without_their_signal_are_released() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let _vram_guard = VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let Ok(dev) = crate::gpu::agility::create_device(None, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0) else {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            };
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let dev_key = dev.as_raw() as usize;
            let Some(pages) = Pages::new(&dev) else {
                return crate::gpu::recomp::runner::skip_test("tiled tier < 2");
            };
            PAGES.lock().unwrap().insert(dev_key, Some(pages));
            let with = |f: &mut dyn FnMut(&mut Pages)| {
                if let Some(Some(p)) = PAGES.lock().unwrap().get_mut(&dev_key) {
                    f(p)
                }
            };
            let mut reached_value = 0;
            with(&mut |p| reached_value = p.signal_now().expect("a Signal"));
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 128,
                Height: 128,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let key = ReservedKey::from_desc(&desc, 0);
            let mut n = 0;
            with(&mut |p| n = p.reserve_spares(key, 2));
            assert_eq!(n, 2);
            FAIL_SIGNALS.with(|f| f.set(1));
            make_spares(&dev, dev.as_raw(), &desc, 0, std::ptr::null(), key, n);
            with(&mut |p| {
                assert_eq!(p.value, reached_value, "no value published for the spares");
                assert!(p.pending_recycles.iter().all(|r| r.key != key), "no spares queued without their Signal");
                assert!(!p.spares_in_flight.contains_key(&key), "the reservation is given back");
                assert_eq!(p.reserve_spares(key, 2), 2, "so the next placement reserves them again");
                p.end_spare_reservation(key, 2);
            });
            FAIL_SIGNALS.with(|f| f.set(0));
            PAGES.lock().unwrap().remove(&dev_key);
        }
    }
}

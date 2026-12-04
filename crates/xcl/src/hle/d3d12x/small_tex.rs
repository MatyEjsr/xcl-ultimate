//! Small sampled textures of the title that get no shared pages (`vram::place_pages` refuses them:
//! a 1D texture cannot be a reserved resource) on 4 KiB placements in heaps of XCL's own
//! (`XCL_SMALL_TEXTURES=0`: off), instead of a committed resource each: a committed resource takes
//! at least 64 KiB of video memory, and a title's thousands of tiny lookup textures (a few hundred
//! bytes each) took ~300 MiB that way.
//!
//! A sampled texture smaller than a page on the console with no page of the title's of its own
//! (`vram::owned_pages`: not 64 KiB aligned, not reaching the next page) comes here before the
//! shared pages too (`place_first`; `XCL_SMALL_TEXTURES_FIRST=0`: only after them): every PC tile
//! of it was a private 64 KiB tile past its console size there, 842 MB of such tiles in a retail
//! title's world. On the shared pages such a texture shared those tiles (keyed by its address,
//! `vram::Pages::extra_pages`) with every placement at the same address and with nothing else (a
//! GPU-owned texture goes on them only at a 64 KiB-aligned address). So the same holds here: the
//! first one at an address opens a slot there (`Slots`), and every later sampled texture at that
//! address that fits it is placed over the same units (an alias, as on the console); not one where
//! a placement on the shared pages already is at its address (it joins that one's tiles there).
//!
//! Only what the PC itself allows: no render target, depth or UAV flags, one sample, and
//! `GetResourceAllocationInfo` giving `D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT` (4 KiB) for the
//! description asking for it (its most detailed level fits in 64 KiB). Anything else, and a
//! texture the heaps here cannot take, is made committed as before.
//!
//! A texture's units are free again once its last reference goes (`gone`, where `late_release`
//! lets it go: the queues are past the work submitted before; with `XCL_LATE_RELEASE=0` nothing
//! is placed here). A heap with no unit taken goes back while memory is short (`release_empty`,
//! `XCL_SMALL_TEXTURES_RECLAIM=0`: they stay, as before), the way a released resource does
//! (`late_release::hold_heap`); its index stays free for the next heap made.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use crate::util::HRESULT;

/// a placement unit: the small-resource alignment
const UNIT: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
/// one heap of XCL's own
const HEAP_BYTES: u64 = 4 << 20;
const UNITS: usize = (HEAP_BYTES / UNIT) as usize;

/// Whether small sampled textures go on 4 KiB placements (`XCL_SMALL_TEXTURES`, on; `=0` off).
pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_SMALL_TEXTURES").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_SMALL_TEXTURES={} - {}",
            on as u8,
            if on { "small sampled textures go on 4 KiB placements in heaps of XCL's own, not committed (64 KiB or more each)" } else { "small sampled textures are committed, as before" }
        );
        on
    })
}

/// Whether heaps with no unit taken go back while memory is short (`XCL_SMALL_TEXTURES_RECLAIM`,
/// on; `=0` they stay, as before).
fn reclaim_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_SMALL_TEXTURES_RECLAIM").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_SMALL_TEXTURES_RECLAIM={} - {}",
            on as u8,
            if on { "small-texture heaps with no texture on them go back while memory is short" } else { "small-texture heaps stay once made, as before" }
        );
        on
    })
}

/// Whether a sampled texture smaller than a page on the console tries a 4 KiB placement before
/// the shared pages (`XCL_SMALL_TEXTURES_FIRST`, on; `=0` only after them, as before).
fn first_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_SMALL_TEXTURES_FIRST").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_SMALL_TEXTURES_FIRST={} - {}",
            on as u8,
            if on { "a sampled texture under 64 KiB on the console tries a 4 KiB placement before the shared pages" } else { "a sampled texture tries the shared pages first, as before" }
        );
        on
    })
}

/// Whether a sampled texture at (canonical) title address `va` of `console_bytes` on the console
/// (None: not known), with these PC `flags` and `samples`, is one to open a slot of 4 KiB units
/// before the shared pages: under a page, no page of the title's of its own there
/// (`vram::owned_pages`: each of its PC tiles would be a 64 KiB tile keyed by its address, shared
/// only by placements at that address), nothing the GPU writes through, one sample.
fn sub_page(va: usize, console_bytes: Option<u64>, flags: u32, samples: u32) -> bool {
    console_bytes.is_some_and(|b| b > 0 && b < D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
        && flags == 0
        && samples == 1
        && super::vram::owned_pages(va, console_bytes, usize::MAX).is_some_and(|(_, own)| own == 0)
}

/// `place` for a sampled texture at title address `va` before the shared pages are tried
/// (`first_enabled`): over the units of the slot at its address when one is there and it fits
/// them, else in a new slot there when it is one for it (`sub_page`) and no placement on the
/// shared pages is at its address (`placements::on_pages_at`); None: not here (the shared pages,
/// then `place`, then committed).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn place_first(this: *mut c_void, va: usize, desc: &D3D12_RESOURCE_DESC, console_bytes: Option<u64>, state: u32, clear: *const c_void, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    if desc.Flags.0 != 0 || desc.SampleDesc.Count != 1 || !enabled() || !first_enabled() {
        return None;
    }
    let small = console_bytes.is_some_and(|b| b > 0 && b < D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64);
    let any_slot = || POOL.lock().unwrap().as_ref().is_some_and(|p| !p.slots.at.is_empty());
    if !small && !any_slot() {
        return None;
    }
    let va = super::vram::canonical_va(va);
    let slot = POOL.lock().unwrap().as_ref().is_some_and(|p| p.slots.at.contains_key(&va));
    // (the registry alone, no lock of this module's held)
    let open = !slot && sub_page(va, console_bytes, desc.Flags.0 as u32, desc.SampleDesc.Count) && !super::placements::on_pages_at(va);
    if !slot && !open {
        return None;
    }
    let (hr, joined) = on_units(this, desc, Some((va, open)), state, clear, riid, ppv)?;
    static N: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    let n = N[joined as usize].fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 64 {
        if joined {
            crate::xlog_info!("D3D12.X: {n} sampled textures placed over the 4 KiB units of a texture before them at their address so far (aliases, as on the shared pages)");
        } else {
            crate::xlog_info!("D3D12.X: {n} sampled textures under 64 KiB on the console placed on 4 KiB before the shared pages so far");
        }
    }
    Some(hr)
}

/// The slots of units made before the shared pages (`place_first`), by canonical title address:
/// every sampled texture placed at that address since shares them, as placements at one address
/// shared their tiles past their own pages on the shared pages. A slot's units are free again
/// once the last texture on it is gone.
#[derive(Default)]
struct Slots {
    /// address -> (heap, first unit, units, textures on it or being made on it)
    at: HashMap<usize, (usize, usize, usize, usize)>,
    /// texture -> the address of its slot
    of: HashMap<usize, usize>,
}

impl Slots {
    /// A texture of `n` units is made on the slot at `va` if it fits it: (heap, first unit).
    fn join(&mut self, va: usize, n: usize) -> Option<(usize, usize)> {
        let s = self.at.get_mut(&va).filter(|s| n <= s.2)?;
        s.3 += 1;
        Some((s.0, s.1))
    }

    /// A new slot at `va` (none there): `n` units from `first` of heap `heap`, one texture being
    /// made on it.
    fn open(&mut self, va: usize, heap: usize, first: usize, n: usize) {
        debug_assert!(!self.at.contains_key(&va));
        self.at.insert(va, (heap, first, n, 1));
    }

    /// One texture on the slot at `va` (or being made on it) is not any more: Some(heap, first
    /// unit, units) when it was the last, the units to give back.
    fn leave(&mut self, va: usize) -> Option<(usize, usize, usize)> {
        let s = self.at.get_mut(&va)?;
        s.3 -= 1;
        if s.3 > 0 {
            return None;
        }
        self.at.remove(&va).map(|(h, f, n, _)| (h, f, n))
    }

    /// Texture `res` was made on the slot at `va`.
    fn made(&mut self, res: usize, va: usize) {
        self.of.insert(res, va);
    }

    /// Texture `res` is gone: None when it was on no slot, else `leave` for its slot.
    fn gone(&mut self, res: usize) -> Option<Option<(usize, usize, usize)>> {
        let va = self.of.remove(&res)?;
        Some(self.leave(va))
    }
}

/// The units of one heap: first fit of a run of `n`.
struct Units(Vec<bool>);

impl Units {
    fn new() -> Self {
        Units(vec![false; UNITS])
    }

    fn take(&mut self, n: usize) -> Option<usize> {
        let mut run = 0;
        for i in 0..self.0.len() {
            run = if self.0[i] { 0 } else { run + 1 };
            if run == n {
                let first = i + 1 - n;
                self.0[first..=i].iter_mut().for_each(|u| *u = true);
                return Some(first);
            }
        }
        None
    }

    fn give(&mut self, first: usize, n: usize) {
        self.0[first..first + n].iter_mut().for_each(|u| *u = false);
    }

    /// Whether no unit is taken.
    fn is_empty(&self) -> bool {
        !self.0.iter().any(|&u| u)
    }
}

/// The heaps of `heaps` with no unit taken (`release_empty`): a live texture or a slot always
/// holds units of its heap, and a texture being made took its units before the lock was let go.
fn empty_heaps<H>(heaps: &[Option<(H, Units)>]) -> Vec<usize> {
    heaps.iter().enumerate().filter(|(_, h)| h.as_ref().is_some_and(|(_, u)| u.is_empty())).map(|(k, _)| k).collect()
}

/// The index a new heap takes in `heaps`: the first one given back, else a new one at the end
/// (the indexes of the others never change: `live` and the slots keep them).
fn free_index<H>(heaps: &[Option<(H, Units)>]) -> usize {
    heaps.iter().position(Option::is_none).unwrap_or(heaps.len())
}

struct Pool {
    /// the device the heaps are of
    dev: usize,
    /// (None: given back, `release_empty`; its index is free for the next heap)
    heaps: Vec<Option<(ID3D12Heap, Units)>>,
    /// live texture → (heap, first unit, units): those of `place`, not on a slot
    live: HashMap<usize, (usize, usize, usize)>,
    /// those of `place_first`
    slots: Slots,
    units_live: usize,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// bytes of the heaps made and not given back (`memory_report`, with no lock)
static HEAP_BYTES_LIVE: AtomicU64 = AtomicU64::new(0);

/// The bytes of the small-texture heaps alive (`memory_report`; no lock).
pub(super) fn heap_bytes() -> u64 {
    HEAP_BYTES_LIVE.load(Ordering::Relaxed)
}

/// While memory is short (`vram_budget`): the heaps with no unit taken go back, as a resource the
/// title released does (`late_release::hold_heap`, outside the lock: an upload into a texture
/// that was on one may still be in flight). Logged when any went. Returns their bytes.
pub(super) fn release_empty() -> u64 {
    if !enabled() || !reclaim_enabled() {
        return 0;
    }
    let (gone, live, textures) = {
        let mut g = POOL.lock().unwrap();
        let Some(pool) = g.as_mut() else { return 0 };
        let gone: Vec<ID3D12Heap> = empty_heaps(&pool.heaps).into_iter().filter_map(|k| pool.heaps[k].take().map(|(h, _)| h)).collect();
        (gone, pool.heaps.iter().filter(|h| h.is_some()).count(), pool.live.len() + pool.slots.of.len())
    };
    if gone.is_empty() {
        return 0;
    }
    let n = gone.len();
    let bytes = n as u64 * HEAP_BYTES;
    HEAP_BYTES_LIVE.fetch_sub(bytes, Ordering::Relaxed);
    for heap in gone {
        super::late_release::hold_heap(heap);
    }
    crate::xlog_info!(
        "small textures: {n} empty heaps given back ({live} heaps live, {} MB, {textures} textures; XCL_SMALL_TEXTURES_RECLAIM=1)",
        (live as u64 * HEAP_BYTES) >> 20
    );
    bytes
}

/// The units `desc` takes on a 4 KiB placement, or None when the PC does not place it so.
pub(super) unsafe fn units_for(dev: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<usize> {
    let shut = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER || desc.Dimension == D3D12_RESOURCE_DIMENSION_UNKNOWN || (desc.Flags & shut).0 != 0 || desc.SampleDesc.Count != 1 {
        return None;
    }
    let mut small = *desc;
    small.Alignment = UNIT;
    let info = dev.GetResourceAllocationInfo(0, &[small]);
    (info.Alignment == UNIT && info.SizeInBytes != u64::MAX && info.SizeInBytes > 0 && info.SizeInBytes <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
        .then(|| info.SizeInBytes.div_ceil(UNIT) as usize)
}

/// A sampled texture `desc` on a 4 KiB placement in a heap of XCL's own (device `this`), made as
/// `CreatePlacedResource` (adopted as any resource); None when it is not placed so (the caller makes
/// it committed).
pub(super) unsafe fn place(this: *mut c_void, desc: &D3D12_RESOURCE_DESC, state: u32, clear: *const c_void, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<HRESULT> {
    on_units(this, desc, None, state, clear, riid, ppv).map(|(hr, _)| hr)
}

/// Units of `n` in a heap of `pool` (device `dev`), a heap made when none has them: (the heap,
/// its index, first unit).
unsafe fn take_units(pool: &mut Pool, dev: &ID3D12Device, n: usize) -> Option<(usize, usize, usize)> {
    if let Some(f) = pool.heaps.iter_mut().enumerate().find_map(|(k, h)| h.as_mut().and_then(|(h, u)| u.take(n).map(|first| (h.as_raw() as usize, k, first)))) {
        return Some(f);
    }
    let hd = D3D12_HEAP_DESC {
        SizeInBytes: HEAP_BYTES,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES,
    };
    let mut heap: Option<ID3D12Heap> = None;
    if dev.CreateHeap(&hd, &mut heap).is_err() {
        return None;
    }
    let heap = heap?;
    let mut units = Units::new();
    let first = units.take(n)?;
    let raw = heap.as_raw() as usize;
    let at = free_index(&pool.heaps);
    if at == pool.heaps.len() {
        pool.heaps.push(None);
    }
    pool.heaps[at] = Some((heap, units));
    HEAP_BYTES_LIVE.fetch_add(HEAP_BYTES, Ordering::Relaxed);
    let k = pool.heaps.iter().filter(|h| h.is_some()).count();
    if k <= 4 || k.is_power_of_two() {
        // (XCL asks no residency priority for these heaps or for a committed texture,
        // with or without XCL_VRAM_HOT_PRIORITY)
        crate::xlog_info!("D3D12.X: small textures: heap {k} of 4 MiB made, residency priority: default, no override (as for a committed texture)");
    }
    Some((raw, at, first))
}

/// `place`, with `at`: Some((canonical title address, whether a slot may be opened there)) for
/// `place_first` (on the slot there if it fits it, else a new slot when allowed). Returns the
/// result and whether it joined a slot made before.
unsafe fn on_units(this: *mut c_void, desc: &D3D12_RESOURCE_DESC, at: Option<(usize, bool)>, state: u32, clear: *const c_void, riid: *const windows_sys::core::GUID, ppv: *mut *mut c_void) -> Option<(HRESULT, bool)> {
    // (with `XCL_LATE_RELEASE=0` a texture's units would be free at the title's release, while an
    // upload of XCL's into it can still be in flight: committed then)
    if !enabled() {
        return None;
    }
    if !super::late_release::enabled() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::xlog_warn!("D3D12.X: XCL_SMALL_TEXTURES does nothing with XCL_LATE_RELEASE=0: small textures stay committed"));
        return None;
    }
    let dev = ID3D12Device::from_raw_borrowed(&this)?;
    let n = units_for(dev, desc)?;
    let mut small = *desc;
    small.Alignment = UNIT;
    // the units first (the heap stays while the pool does); the resource is made outside the lock
    let (heap_raw, heap_index, first, joined) = {
        let mut g = POOL.lock().unwrap();
        let pool = g.get_or_insert_with(|| Pool { dev: this as usize, heaps: Vec::new(), live: HashMap::new(), slots: Slots::default(), units_live: 0 });
        if pool.dev != this as usize {
            return None;
        }
        match at {
            Some((va, open)) => {
                // (a slot holds units of its heap: it is not given back under it)
                if let Some((k, first)) = pool.slots.join(va, n) {
                    (pool.heaps[k].as_ref().map_or(0, |h| h.0.as_raw() as usize), k, first, true)
                } else if open && !pool.slots.at.contains_key(&va) {
                    let (raw, k, first) = take_units(pool, dev, n)?;
                    pool.slots.open(va, k, first, n);
                    pool.units_live += n;
                    (raw, k, first, false)
                } else {
                    // (larger than the slot at its address: on the shared pages, not sharing it)
                    static N: AtomicU64 = AtomicU64::new(0);
                    if pool.slots.at.contains_key(&va) && N.fetch_add(1, Ordering::Relaxed) < 4 {
                        crate::xlog_info!("D3D12.X: a sampled texture at {va:#x} does not fit the 4 KiB units of the one before it there ({n} units): it does not share them");
                    }
                    return None;
                }
            }
            None => {
                let (raw, k, first) = take_units(pool, dev, n)?;
                (raw, k, first, false)
            }
        }
    };
    let hr = super::real::dev_create_placed_resource(this, heap_raw, first * UNIT as usize, &small as *const _ as usize, state as usize, clear as usize, riid, ppv);
    let mut g = POOL.lock().unwrap();
    let pool = g.as_mut().unwrap();
    if hr < 0 || (*ppv).is_null() {
        match at {
            Some((va, _)) => {
                if let Some((k, f, n)) = pool.slots.leave(va) {
                    give(pool, k, f, n);
                    pool.units_live -= n;
                }
            }
            None => give(pool, heap_index, first, n),
        }
        static FAILED: AtomicU64 = AtomicU64::new(0);
        if FAILED.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("D3D12.X: a small texture's 4 KiB placement failed ({hr:#x}); it is made committed");
        }
        return None;
    }
    match at {
        Some((va, _)) => pool.slots.made(*ppv as usize, va),
        None => {
            pool.live.insert(*ppv as usize, (heap_index, first, n));
            pool.units_live += n;
        }
    }
    static PLACED: AtomicU64 = AtomicU64::new(0);
    let k = PLACED.fetch_add(1, Ordering::Relaxed) + 1;
    if k.is_power_of_two() && k >= 64 {
        crate::xlog_info!(
            "D3D12.X: {k} small textures on 4 KiB placements so far; {} live ({} on {} slots at title addresses) in {} KiB of {} heaps of 4 MiB (committed: at least {} KiB)",
            pool.live.len() + pool.slots.of.len(),
            pool.slots.of.len(),
            pool.slots.at.len(),
            pool.units_live * UNIT as usize >> 10,
            pool.heaps.iter().filter(|h| h.is_some()).count(),
            (pool.live.len() + pool.slots.of.len()) * 64
        );
    }
    Some((hr, joined))
}

/// Units `[first, first + n)` of heap `k` are free again.
fn give(pool: &mut Pool, k: usize, first: usize, n: usize) {
    if let Some((_, u)) = pool.heaps.get_mut(k).and_then(Option::as_mut) {
        u.give(first, n);
    }
}

/// Whether texture `res` is on 4 KiB units here.
#[cfg(test)]
pub(super) fn holds(res: usize) -> bool {
    POOL.lock().unwrap().as_ref().is_some_and(|p| p.live.contains_key(&res) || p.slots.of.contains_key(&res))
}

/// The texture `res` is destroyed next: its units are free.
pub(super) fn gone(res: usize) {
    if !enabled() {
        return;
    }
    let mut g = POOL.lock().unwrap();
    if let Some(pool) = g.as_mut() {
        if let Some(last) = pool.slots.gone(res) {
            if let Some((k, first, n)) = last {
                give(pool, k, first, n);
                pool.units_live -= n;
            }
        } else if let Some((k, first, n)) = pool.live.remove(&res) {
            give(pool, k, first, n);
            pool.units_live -= n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_SAMPLE_DESC};

    /// Units go first fit and come back: a freed run is taken again, a run longer than any gap is not.
    #[test]
    fn units_are_taken_first_fit_and_given_back() {
        let mut u = Units::new();
        assert_eq!(u.take(1), Some(0));
        assert_eq!(u.take(4), Some(1));
        assert_eq!(u.take(1), Some(5));
        u.give(1, 4);
        assert_eq!(u.take(2), Some(1));
        assert_eq!(u.take(3), Some(6), "the 2-unit gap left at 3 is too small");
        assert_eq!(u.take(2), Some(3));
        let mut full = Units::new();
        assert_eq!(full.take(UNITS), Some(0));
        assert_eq!(full.take(1), None);
        full.give(UNITS - 2, 2);
        assert_eq!(full.take(3), None);
        assert_eq!(full.take(2), Some(UNITS - 2));
    }

    /// A heap with no unit taken is found, given back without moving the others' indexes, and
    /// its index is the next heap's.
    #[test]
    fn empty_heaps_go_back_and_their_index_is_reused() {
        let taken = |n: usize| {
            let mut u = Units::new();
            if n > 0 {
                u.take(n);
            }
            u
        };
        let mut heaps: Vec<Option<(u32, Units)>> = vec![Some((10, taken(3))), Some((11, taken(0))), Some((12, taken(1)))];
        assert_eq!(empty_heaps(&heaps), [1]);
        assert_eq!(free_index(&heaps), 3, "none given back: a new one at the end");
        heaps[1].take();
        assert_eq!(empty_heaps(&heaps), Vec::<usize>::new(), "one given back is not found again");
        assert_eq!(heaps[2].as_ref().map(|h| h.0), Some(12), "the others keep their index");
        assert_eq!(free_index(&heaps), 1, "the freed index is taken first");
        heaps[2].as_mut().unwrap().1.give(0, 1);
        assert_eq!(empty_heaps(&heaps), [2], "its last unit given back");
    }

    fn tex(dim: D3D12_RESOURCE_DIMENSION, w: u64, h: u32, format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: dim,
            Alignment: 0,
            Width: w,
            Height: h,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: flags,
        }
    }

    /// Only a single-sample texture with no flags under a page on the console, with no page of
    /// the title's of its own at its address, opens a slot before the shared pages.
    #[test]
    fn only_sub_page_sampled_textures_go_before_the_shared_pages() {
        let k64 = 64 << 10;
        let x = 0x40_0000usize;
        assert!(sub_page(x + 0x1000, Some(256), 0, 1));
        assert!(sub_page(x + 0x1000, Some(k64 - 0x1000), 0, 1), "up to the next page");
        assert!(!sub_page(x + 0x1000, Some(k64 - 0x1000 + 1), 0, 1), "over the next page: one of its own, shared");
        assert!(!sub_page(x, Some(256), 0, 1), "64 KiB aligned: its page is the title's, shared with what lies over it");
        assert!(!sub_page(x + 0x1000, Some(k64), 0, 1), "a page or more: the shared pages");
        assert!(!sub_page(x + 0x1000, Some(0), 0, 1));
        assert!(!sub_page(x + 0x1000, None, 0, 1), "size not known");
        assert!(!sub_page(x + 0x1000, Some(4096), D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 as u32, 1));
        assert!(!sub_page(x + 0x1000, Some(4096), 0, 4), "multisampled");
    }

    /// Textures at one address share its slot when they fit it; its units are given back with the
    /// last one gone, whichever came first; one that is not made leaves it as one gone.
    #[test]
    fn textures_at_one_address_share_its_slot_until_the_last_is_gone() {
        let mut s = Slots::default();
        let va = 0x40_1000usize;
        assert_eq!(s.join(va, 2), None, "no slot yet");
        s.open(va, 3, 10, 4);
        s.made(100, va);
        assert_eq!(s.join(va, 5), None, "larger than the slot");
        assert_eq!(s.join(va, 4), Some((3, 10)));
        s.made(101, va);
        assert_eq!(s.join(va, 1), Some((3, 10)));
        assert_eq!(s.leave(va), None, "not made: the others stay");
        assert_eq!(s.join(va + 0x1000, 1), None, "another address");
        assert_eq!(s.gone(100), Some(None), "the first gone: the alias keeps the units");
        assert_eq!(s.gone(100), None, "once");
        assert_eq!(s.gone(7), None, "never on a slot");
        assert_eq!(s.gone(101), Some(Some((3, 10, 4))), "the last gone: its units go back");
        assert!(s.at.is_empty() && s.of.is_empty());
        // (a slot opened for a texture that is not made goes at once)
        s.open(va, 0, 0, 1);
        assert_eq!(s.leave(va), Some((0, 0, 1)));
        assert_eq!(s.join(va, 1), None);
    }

    /// The PC's rules decide: a tiny 1D or 2D sampled texture is placed on 4 KiB, a render target
    /// or a texture over 64 KiB is not, and a buffer is never.
    #[test]
    fn only_textures_the_pc_places_on_4_kib_are_taken() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        let mut dev: Option<ID3D12Device> = None;
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut dev) }.is_err() {
            return crate::gpu::recomp::runner::skip_test("no D3D12 device");
        }
        let dev = dev.unwrap();
        unsafe {
            // 256 texels of RGBA8: 1 KiB of texels, on a 4 KiB placement of the driver's size (8 KiB
            // on an RTX 5070 Ti with driver 610.74)
            let n = units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE1D, 256, 1, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE));
            assert!(n.is_some_and(|n| (1..=16).contains(&n)), "{n:?}");
            // 64x64 RGBA8: 16 KiB
            let n = units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE));
            assert!(n.is_some_and(|n| (4..=16).contains(&n)), "{n:?}");
            assert_eq!(units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)), None);
            assert_eq!(units_for(&dev, &tex(D3D12_RESOURCE_DIMENSION_TEXTURE2D, 512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE)), None);
            let mut buf = tex(D3D12_RESOURCE_DIMENSION_BUFFER, 4096, 1, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE);
            buf.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            assert_eq!(units_for(&dev, &buf), None);
        }
    }
}

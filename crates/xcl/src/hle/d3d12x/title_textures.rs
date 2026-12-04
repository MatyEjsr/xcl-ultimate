//! Textures a title places in its own memory (CreatePlacedResourceX): on the console the GPU
//! samples that memory, laid out as the console's layout library says (`hle::xg`, checked
//! against the console's own). Here a PC texture holds a detiled copy: uploaded when the
//! texture is created and again before the title's next ExecuteCommandLists once the CPU wrote
//! any of its pages (unified memory and the title's graphics reservations are write-watched,
//! `gpu::uma`, `kernelx::VirtualAlloc`) – textures streamed in after creation (mips loaded
//! later, physical pages mapped in, DirectStorage) included.
//!
//! The first upload is not done when the texture is made (a title makes thousands while it
//! streams – Fortnite's render thread then spent its time in CreatePlacedResourceX and its
//! render command fences ran late): it is pending until the title's next ExecuteCommandLists,
//! where all pending and rewritten textures go in batches on one list each.
//!
//! The copy waits for the GPU on an XCL queue of the device. Memory that is not readable
//! (reserved, not mapped yet) reads as zero. GPU writes into the title's memory (copies to the
//! address) are not seen; the title's own GPU work on the texture goes to the PC texture.
//!
//! A copy starts and ends in the state the title's submitted work left the texture in: its
//! transitions of these textures are captured in each physical command-list segment's immutable
//! submission effects and applied in submission order – per subresource once one is named.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::*;

use super::texture_upload;
use crate::gpu::texture::{self, Subresource};
use crate::hle::xg;

/// GetWriteWatch with atomic reset of the reported writes.
const WRITE_WATCH_FLAG_RESET: u32 = 1;
// (timed by `vm_stats` under `XCL_LOOK_STATS=2`)
use crate::hle::vm_stats::os::{GetWriteWatch, ResetWriteWatch};

/// A texture whose upload is due, or whose memory was written: a reference while that is seen to.
struct Due {
    res: ID3D12Resource,
    device: usize,
    /// where its bytes are read
    src: usize,
    tex: Arc<xg::Texture>,
    extent: usize,
    states: Vec<D3D12_RESOURCE_STATES>,
    known: texture_upload::Known,
    /// all of it goes up, whatever was written
    whole: bool,
    /// what of it goes up again (`texture_upload::sent`)
    again: texture_upload::Change,
    /// the pages a mapping changed under it, to be compared (`texture_upload::recheck`)
    recheck: Vec<usize>,
    /// (`Entry::target`)
    target: bool,
    /// where its pages are read (`Entry::paged`)
    pages: Option<Arc<texture_upload::PageMap>>,
    selection: UploadSelection,
}

/// Ownership as of the selector's decision to upload this registration.
#[derive(Clone, Copy)]
pub(super) struct UploadSelection {
    generation: u64,
    revision: u64,
}

impl UploadSelection {
    fn matches(self, entry: &Entry) -> bool {
        entry.cpu_backed && entry.generation == self.generation && entry.upload_revision == self.revision
    }
}

/// One incarnation of a title command queue. The raw address alone can be reused after release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WriterQueueId {
    pub(super) raw: usize,
    pub(super) generation: u64,
}

/// A GPU write captured while a physical command-list segment is recorded. Its registration
/// generation prevents a late/replayed segment from marking a new object at a reused address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GpuWrite {
    pub(super) res: usize,
    pub(super) generation: u64,
    pub(super) subresource: u32,
    /// (`Table::open_captures`) its number among the captures, 0: not counted
    pub(super) capture: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GpuWriter {
    epoch: u64,
    queue: WriterQueueId,
}

struct Entry {
    device: usize,
    /// PC allocation size of a committed resource (zero for placed resources and test entries)
    committed_bytes: u64,
    /// the title's address of the texture
    va: usize,
    /// where its bytes are read and its CPU writes watched: `va`, or – for a texture in a GPU
    /// view of the title's CPU memory with nothing mapped there – the same offset in the CPU
    /// view (`kernelx::mirrors`)
    src: usize,
    /// `va` lies in a GPU view: `src` is checked again when that view's mappings change
    in_gpu_view: bool,
    /// the title mapped pages of a GPU view under it (the queue's page mappings): `src` is `va`,
    /// and each upload reads its pages where they are kept (`texture_upload::PageMap`)
    paged: bool,
    tex: Arc<xg::Texture>,
    /// resident byte extent `[0, cap)` when a view by address only exposes a mip tail/prefix
    cap: Option<usize>,
    /// the state the title's submitted work leaves the texture in (uploads leave it there):
    /// the creation state, then what its transitions give – one state for every subresource,
    /// or one per subresource (D3D12 order) while they differ
    states: Vec<D3D12_RESOURCE_STATES>,
    /// not uploaded yet (made since the last submit)
    pending: bool,
    /// the title's GPU work wrote it (CopyTextureRegion into it): its CPU view is stale from
    /// then on and no longer uploaded
    gpu_written: bool,
    /// Changes when the title submits a GPU write, copies it back, or changes the CPU source.
    upload_revision: u64,
    /// the calls of the queue's page mappings made when a list that writes it was last submitted
    /// (`kernelx::mirrors::calls`): a mapping changed under it by a later call is newer than the
    /// GPU's write
    written_call: u64,
    /// Last submitted GPU writer: one for the whole resource while uniform, otherwise one per
    /// subresource in D3D12 order. Empty until a tracked write is submitted.
    gpu_writers: Vec<Option<GpuWriter>>,
    /// CPU memory is the source of this texture and must be watched/uploaded. False for a
    /// GPU-owned UAV/render target retained only for future coherency readback.
    cpu_backed: bool,
    /// backed by shared `vram::Pages` tiles (overlapping placements share video memory)
    placed: bool,
    /// tiles were unmapped after a different-range placement superseded this texture
    unmapped: bool,
    /// monotonic registration generation (newest wins when uncovering shadowed textures)
    generation: u64,
    /// what its pages held at its last upload
    known: texture_upload::Known,
    /// the GPU can write it other than by copies (a render target, a UAV): XCL does not see all of
    /// that, so when the CPU's bytes of it change it goes up as a whole
    target: bool,
}

/// textures waiting for their first upload
static PENDING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// raw COM pointers of the title's objects; uploads hold a reference while they run
unsafe impl Send for Entry {}

impl Entry {
    fn upload_selection(&self) -> UploadSelection {
        UploadSelection { generation: self.generation, revision: self.upload_revision }
    }

    fn note_gpu_writer(&mut self, n: usize, subresource: u32, writer: GpuWriter) {
        apply_gpu_writer(&mut self.gpu_writers, n, subresource, writer);
        self.upload_revision += 1;
    }

    /// the bytes of memory from `va` the entry owns (`cap`, else the whole texture)
    fn extent(&self) -> usize {
        let size = self.tex.size() as usize;
        self.cap.map_or(size, |c| c.min(size))
    }
}

struct Table {
    /// Active PC textures (newest at each range) → its place in the title's memory
    by_res: BTreeMap<usize, Entry>,
    /// Active `(va, PC texture)` → end address (`va + size`); entries with different `(va, end)` are disjoint
    by_va: BTreeMap<(usize, usize), usize>,
    /// Older overlapped textures kept dormant until sampled again or uncovered by a release
    shadowed: BTreeMap<usize, Entry>,
    /// Shadowed `(va, PC texture)` → end address (may overlap)
    shadowed_by_va: BTreeMap<(usize, usize), usize>,
    /// Largest byte span currently in `shadowed` (bounds range queries)
    max_shadowed_size: usize,
    /// Shadowed candidates uncovered by the release of a shadowed placement.
    released_shadows: BTreeSet<usize>,
    next_generation: u64,
    /// the active textures by the 1 MiB pieces of their source (`Entry::src`) they cover: which of
    /// them lie under a written page. A title has tens of thousands of textures; a submit asks
    /// about the few its dirty pages touch
    src_pieces: BTreeMap<usize, Vec<usize>>,
    /// textures whose first upload is still to come (`Entry::pending`; may name ones that went)
    pending_res: std::collections::BTreeSet<usize>,
    /// shadowed textures `uncover` shadowed again: a draw recorded before may still sample them,
    /// so their source stays linked and refreshes upload them until `Displaced::until`
    displaced: BTreeMap<usize, Displaced>,
    /// 16 MiB blocks of the textures' sources -> how many active ones cover it: the part of the
    /// watched ranges that textures make with `XCL_WATCH_TEXTURE_PIECES=0` (cheap to rebuild
    /// from, unlike all textures)
    coarse: BTreeMap<usize, u32>,
    /// 1 MiB pieces of the CPU-backed textures' sources -> how many active ones cover it: the
    /// part of the watched ranges that textures make (`watch_texture_pieces`)
    fine: BTreeMap<usize, u32>,
    /// (`XCL_TEXTURE_FREE_FORGETS_GPU` not 0, `vram::level_pages`) texture -> the GPU writes into it captured in lists
    /// (`GpuWrite::capture`) and not submitted yet: such a list may still write it after the title
    /// frees its memory, so `take_freed` leaves it alone. `u64::MAX`: more than
    /// `OPEN_CAPTURES_MOST`, never cleared until the texture goes.
    open_captures: BTreeMap<usize, Vec<u64>>,
}

/// the open captures `Table::open_captures` keeps apart for a texture
const OPEN_CAPTURES_MOST: usize = 32;
/// numbers the captured GPU writes (`GpuWrite::capture`)
static NEXT_CAPTURE: AtomicU64 = AtomicU64::new(0);

/// A texture of `Table::displaced`.
struct Displaced {
    /// the frame (`present::counters`) from which it is no longer uploaded as shadowed
    until: u64,
    /// its first upload is still to come (it stays `Entry::pending`, uncounted in `PENDING`)
    whole: bool,
}

/// how many frames a draw that sampled a texture `uncover` shadowed again may wait for its submit
const DISPLACED_FRAMES: u64 = 2;

/// the size of `Table::coarse`'s blocks
const SRC_COARSE_SHIFT: usize = 24;

/// goes up whenever a block of `Table::coarse` becomes used or unused (`XCL_WATCH_TEXTURE_PIECES=0`),
/// or a piece of `Table::fine` becomes used (otherwise)
static COARSE_GEN: AtomicU64 = AtomicU64::new(0);

/// `XCL_WATCH_TEXTURE_PIECES=0`: the textures' part of the watched ranges is the 16 MiB blocks
/// of every texture's source, as before. Otherwise it is the 1 MiB pieces of the CPU-backed
/// textures' sources (`Table::fine`): only those are uploaded from what the CPU writes
/// (`texture_needs_upload`); a GPU-owned render target or UAV (`register_gpu_owned`) never is.
/// Of the title's GPU heaps outside the sparse windows (the coherent window, which the GPU reads
/// where it is, and the plain memory `kernelx::coherent_fallback` gives those it has no room for,
/// which the GPU never reads) nothing else is a reason to watch a page: the sparse tiles and the
/// CPU tiles GPU views show are their own part (`sparse::mapped_ranges`), so are the places of
/// pages the queue's page mappings show (`mirrors::shown_watch`). A retail title's world watched
/// ~14 GB in 147 ranges a look, 13.6 ms of write watch a submit, and a look's cost goes with the
/// bytes its calls cover (~1.2 µs per MiB): the title's constant and vertex rings in its heaps were
/// covered, and reset, at every look for nothing. A piece that becomes used makes the ranges again
/// at the next submit (its blocks start hot); one that becomes unused stays watched until they are
/// made again for any reason (watching more than needed is how it was).
fn watch_texture_pieces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_WATCH_TEXTURE_PIECES").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: {}",
            if on {
                "the watched ranges take the textures' memory by the 1 MiB pieces of the CPU-backed ones (XCL_WATCH_TEXTURE_PIECES=0: by 16 MiB blocks of every texture, GPU-owned render targets and UAVs too)"
            } else {
                "XCL_WATCH_TEXTURE_PIECES=0: the watched ranges take the textures' memory by 16 MiB blocks of every texture, as before"
            }
        );
        on
    })
}

/// the piece (1 MiB) of an address, for `Table::src_pieces`
const SRC_PIECE_SHIFT: usize = 20;

/// Whether `src` lies in a CPU-inaccessible GPU-view window of unified memory: never watched
/// (`Uma::watch_regions`), so a texture read there (`Entry::paged`) adds no block to
/// `Table::coarse`. Self-backed graphics reservations placed in trailing view windows
/// (`kernelx::in_graphics_reservation`) are write-watched and remain tracked.
fn in_view_window(src: usize) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.is_view(src)) && !crate::hle::kernelx::in_graphics_reservation(src)
}

impl Table {
    const fn new() -> Self {
        Table {
            by_res: BTreeMap::new(),
            by_va: BTreeMap::new(),
            shadowed: BTreeMap::new(),
            shadowed_by_va: BTreeMap::new(),
            max_shadowed_size: 0,
            released_shadows: BTreeSet::new(),
            next_generation: 0,
            src_pieces: BTreeMap::new(),
            pending_res: std::collections::BTreeSet::new(),
            displaced: BTreeMap::new(),
            coarse: BTreeMap::new(),
            fine: BTreeMap::new(),
            open_captures: BTreeMap::new(),
        }
    }

    /// A GPU write into `res` was captured in a list: its number (`open_captures`).
    fn open_capture(&mut self, res: usize) -> u64 {
        let capture = NEXT_CAPTURE.fetch_add(1, Ordering::Relaxed) + 1;
        let open = self.open_captures.entry(res).or_default();
        if open.len() < OPEN_CAPTURES_MOST {
            open.push(capture);
        } else if !open.contains(&u64::MAX) {
            open.push(u64::MAX);
        }
        capture
    }

    /// Capture `capture` of a GPU write into `res` was submitted.
    fn close_capture(&mut self, res: usize, capture: u64) {
        if let Some(open) = self.open_captures.get_mut(&res) {
            open.retain(|&c| c != capture);
            if open.is_empty() {
                self.open_captures.remove(&res);
            }
        }
    }

    /// `res` (`cpu_backed`: `Entry::cpu_backed`, which never changes for an entry) has its source
    /// at `[src, src + size)`; `watched` (not `Entry::gpu_written`): its blocks (and pieces) go into
    /// the watched ranges too (`watch_src`).
    fn link_src(&mut self, res: usize, src: usize, size: usize, cpu_backed: bool, watched: bool) {
        for p in (src >> SRC_PIECE_SHIFT)..=((src + size.max(1) - 1) >> SRC_PIECE_SHIFT) {
            self.src_pieces.entry(p).or_default().push(res);
        }
        if watched {
            self.watch_src(src, size, cpu_backed);
        }
    }

    /// The blocks of a linked texture's source into `coarse`, and its pieces into `fine` when it
    /// is CPU-backed (write-watched). A texture the GPU wrote is never uploaded from its source
    /// (`texture_needs_upload`): it counts only while not `gpu_written`, and goes in and out where
    /// that changes (`rewatch`).
    fn watch_src(&mut self, src: usize, size: usize, cpu_backed: bool) {
        if in_view_window(src) {
            return;
        }
        let pieces = watch_texture_pieces();
        for b in (src >> SRC_COARSE_SHIFT)..=((src + size.max(1) - 1) >> SRC_COARSE_SHIFT) {
            let c = self.coarse.entry(b).or_insert(0);
            *c += 1;
            if *c == 1 && !pieces {
                COARSE_GEN.fetch_add(1, Ordering::Release);
            }
        }
        if cpu_backed {
            for p in (src >> SRC_PIECE_SHIFT)..=((src + size.max(1) - 1) >> SRC_PIECE_SHIFT) {
                let c = self.fine.entry(p).or_insert(0);
                *c += 1;
                if *c == 1 && pieces {
                    COARSE_GEN.fetch_add(1, Ordering::Release);
                }
            }
        }
    }

    /// `link_src` undone (`cpu_backed` and `watched` as they were given).
    fn unlink_src(&mut self, res: usize, src: usize, size: usize, cpu_backed: bool, watched: bool) {
        for p in (src >> SRC_PIECE_SHIFT)..=((src + size.max(1) - 1) >> SRC_PIECE_SHIFT) {
            if let Some(v) = self.src_pieces.get_mut(&p) {
                v.retain(|&r| r != res);
                if v.is_empty() {
                    self.src_pieces.remove(&p);
                }
            }
        }
        if watched {
            self.unwatch_src(src, size, cpu_backed);
        }
    }

    /// After `res`'s `gpu_written` may have changed (`was_watched`: it was not GPU-written
    /// before): a linked texture's source (an active one, or a shadowed one kept `displaced`)
    /// goes into or out of `coarse` and `fine` with it. Every place `gpu_written` changes on a
    /// linked entry calls this, so a texture whose CPU copy is current again is watched again.
    fn rewatch(&mut self, res: usize, was_watched: bool) {
        let e = match self.by_res.get(&res) {
            Some(e) => e,
            None if self.displaced.contains_key(&res) => match self.shadowed.get(&res) {
                Some(e) => e,
                None => return,
            },
            None => return,
        };
        let (src, size, cpu_backed, watched) = (e.src, e.extent(), e.cpu_backed, !e.gpu_written);
        match (was_watched, watched) {
            (false, true) => self.watch_src(src, size, cpu_backed),
            (true, false) => self.unwatch_src(src, size, cpu_backed),
            _ => {}
        }
    }

    /// `watch_src` undone.
    fn unwatch_src(&mut self, src: usize, size: usize, cpu_backed: bool) {
        if in_view_window(src) {
            return;
        }
        let pieces = watch_texture_pieces();
        for b in (src >> SRC_COARSE_SHIFT)..=((src + size.max(1) - 1) >> SRC_COARSE_SHIFT) {
            let gone = match self.coarse.get_mut(&b) {
                Some(c) if *c > 1 => {
                    *c -= 1;
                    false
                }
                Some(_) => true,
                None => false,
            };
            if gone {
                self.coarse.remove(&b);
                if !pieces {
                    COARSE_GEN.fetch_add(1, Ordering::Release);
                }
            }
        }
        if cpu_backed {
            // (a piece no longer used makes no new ranges: it stays watched until they are made
            // again for another reason, `watch_texture_pieces`)
            for p in (src >> SRC_PIECE_SHIFT)..=((src + size.max(1) - 1) >> SRC_PIECE_SHIFT) {
                match self.fine.get_mut(&p) {
                    Some(c) if *c > 1 => *c -= 1,
                    Some(_) => drop(self.fine.remove(&p)),
                    None => {}
                }
            }
        }
    }

    /// The sources of the CPU-backed textures in a GPU view (read through the pages the queue's
    /// page mappings show there, `Entry::paged`, or nothing mapped yet), as sorted (start, end)
    /// with those that overlap or touch joined: what of the places of shown pages a texture takes
    /// the CPU writes of (`watched_split_line`).
    fn read_by_pages(&self) -> Vec<(usize, usize)> {
        let mut v: Vec<(usize, usize)> = self.by_res.values().filter(|e| e.cpu_backed && in_view_window(e.src)).map(|e| (e.src, e.src.saturating_add(e.extent()))).collect();
        v.sort_unstable();
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(v.len());
        for (a, b) in v {
            match out.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// The textures' part of the watched ranges as sorted, disjoint (start, end): by the 1 MiB
    /// pieces of the CPU-backed textures (`pieces`) or by the 16 MiB blocks of all textures.
    fn texture_watch(&self, pieces: bool) -> Vec<(usize, usize)> {
        let (keys, shift) = if pieces { (&self.fine, SRC_PIECE_SHIFT) } else { (&self.coarse, SRC_COARSE_SHIFT) };
        join_blocks(keys.keys().copied(), shift)
    }

    /// A texture leaving the shadowed table no longer needs a release recheck or displacement watch.
    fn undisplace(&mut self, res: usize, e: &Entry) {
        self.released_shadows.remove(&res);
        if self.displaced.remove(&res).is_some() {
            self.unlink_src(res, e.src, e.extent(), e.cpu_backed, !e.gpu_written);
        }
    }

    /// The displaced textures kept until `frame` or before stay shadowed only.
    fn expire_displaced(&mut self, frame: u64) {
        let gone: Vec<usize> = self.displaced.iter().filter(|(_, d)| d.until <= frame).map(|(&r, _)| r).collect();
        for r in gone {
            self.displaced.remove(&r);
            if let Some((src, size, cpu_backed, watched)) = self.shadowed.get(&r).map(|e| (e.src, e.extent(), e.cpu_backed, !e.gpu_written)) {
                self.unlink_src(r, src, size, cpu_backed, watched);
            }
        }
    }

    /// The textures (active and displaced) whose source the dirty pages `dirty` (sorted) may touch.
    fn touched_by(&self, dirty: &[usize]) -> std::collections::BTreeSet<usize> {
        let mut out = std::collections::BTreeSet::new();
        let mut last = usize::MAX;
        for &p in dirty {
            let piece = p >> SRC_PIECE_SHIFT;
            if piece != last {
                last = piece;
                if let Some(v) = self.src_pieces.get(&piece) {
                    out.extend(v.iter().copied());
                }
            }
        }
        out
    }

    fn has_active_overlap(&self, va: usize, end: usize) -> bool {
        if let Some((_, &oend)) = self.by_va.range(..(va, 0)).next_back() {
            if oend > va {
                return true;
            }
        }
        end > va && self.by_va.range((va, 0)..(end, 0)).next().is_some()
    }

    fn active_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        let mut out = Vec::new();
        for (&(ova, ores), &oend) in self.by_va.range(..(va, 0)).rev() {
            if oend <= va {
                break;
            }
            out.push((ova, ores, oend));
        }
        if end > va {
            for (&(ova, ores), &oend) in self.by_va.range((va, 0)..(end, 0)) {
                out.push((ova, ores, oend));
            }
        }
        out
    }

    fn shadowed_overlaps(&self, va: usize, end: usize) -> Vec<(usize, usize, usize)> {
        if self.shadowed.is_empty() || end <= va {
            return Vec::new();
        }
        let lo = va.saturating_sub(self.max_shadowed_size);
        self.shadowed_by_va
            .range((lo, 0)..(end, 0))
            .filter(|&(_, &send)| send > va)
            .map(|(&(sva, sres), &send)| (sva, sres, send))
            .collect()
    }

    /// Permanently retire active and shadowed entries overlapping `[va, end)` (used when a
    /// GPU-owned render target / depth / UAV overwrites the address range). Returns
    /// `(pending_delta, retired_res, placed_res_to_unmap)`.
    fn retire_range(&mut self, va: usize, end: usize) -> (isize, Vec<usize>, Vec<usize>) {
        let (mut pending_delta, mut retired, mut to_unmap) = (0isize, Vec::new(), Vec::new());
        for (ova, ores, _) in self.active_overlaps(va, end) {
            self.by_va.remove(&(ova, ores));
            if let Some(old) = self.by_res.remove(&ores) {
                self.unlink_src(ores, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
                if old.pending {
                    pending_delta -= 1;
                }
                if old.placed && !old.unmapped {
                    to_unmap.push(ores);
                }
                retired.push(ores);
            }
        }
        for (sva, sres, _) in self.shadowed_overlaps(va, end) {
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(old) = self.shadowed.remove(&sres) {
                self.undisplace(sres, &old);
                if old.placed && !old.unmapped {
                    to_unmap.push(sres);
                }
                retired.push(sres);
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        (pending_delta, retired, to_unmap)
    }

    /// Insert `res`, shadowing older active entries whose memory `[va, va + size)` it overlaps so
    /// dead placements never re-upload over shared `vram::Pages` tiles (two committed resources
    /// with the exact same range may coexist as format aliases). Placed entries superseded by a
    /// *different* range are returned in `to_unmap` so their unshared tiles return to the pool;
    /// exact same-range entries stay mapped because they already share every tile.
    fn insert(&mut self, res: usize, mut entry: Entry) -> (isize, Vec<usize>) {
        let va = entry.va;
        let end = va.saturating_add(entry.extent());
        let mut pending_delta = 0isize;
        let mut to_unmap = Vec::new();
        if let Some(old) = self.by_res.remove(&res) {
            self.unlink_src(res, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
            self.by_va.remove(&(old.va, res));
            if old.pending {
                pending_delta -= 1;
            }
        }
        if let Some(old) = self.shadowed.remove(&res) {
            self.shadowed_by_va.remove(&(old.va, res));
            self.undisplace(res, &old);
        }
        for (ova, ores, oend) in self.active_overlaps(va, end) {
            if !entry.placed && ova == va && oend == end && self.by_res.get(&ores).is_some_and(|e| !e.placed) {
                continue;
            }
            self.by_va.remove(&(ova, ores));
            if let Some(mut old) = self.by_res.remove(&ores) {
                self.unlink_src(ores, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
                if old.pending {
                    pending_delta -= 1;
                }
                if old.placed && !old.unmapped && (ova != va || oend != end) {
                    old.unmapped = true;
                    to_unmap.push(ores);
                }
                if old.placed && entry.placed {
                    texture_upload::inherit(&entry.known, &old.known);
                }
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.shadowed.insert(ores, old);
            }
        }
        // Also release tiles of any already-shadowed exact-range sibling now overwritten by a
        // different range (e.g. A and B shared an unaligned range, then C overwrites both).
        for (sva, sres, send) in self.shadowed_overlaps(va, end) {
            if sva != va || send != end {
                if let Some(old) = self.shadowed.get_mut(&sres) {
                    if old.placed && !old.unmapped {
                        old.unmapped = true;
                        to_unmap.push(sres);
                    }
                }
            }
        }
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        entry.generation = self.next_generation;
        if entry.pending {
            pending_delta += 1;
            self.pending_res.insert(res);
        }
        self.by_va.insert((va, res), end);
        let (src, size) = (entry.src, entry.extent());
        self.link_src(res, src, size, entry.cpu_backed, !entry.gpu_written);
        self.by_res.insert(res, entry);
        (pending_delta, to_unmap)
    }

    /// Reactivate a sampled texture and return its pending-count change and whether it needs
    /// remapping. Keep displaced textures mapped for work that may still be using them, and
    /// uploaded until frame `until`.
    fn uncover(&mut self, res: usize, until: u64) -> Option<(isize, bool)> {
        let mut e = self.shadowed.remove(&res)?;
        self.shadowed_by_va.remove(&(e.va, res));
        self.undisplace(res, &e);
        let size = e.extent();
        let (va, end) = (e.va, e.va.saturating_add(size));
        let mut pending_delta = 0;
        for (ova, ores, oend) in self.active_overlaps(va, end) {
            // Committed textures at the exact same range can coexist as format aliases.
            if !e.placed && ova == va && oend == end && self.by_res.get(&ores).is_some_and(|o| !o.placed) {
                continue;
            }
            self.by_va.remove(&(ova, ores));
            if let Some(old) = self.by_res.remove(&ores) {
                if old.pending {
                    self.pending_res.remove(&ores);
                    pending_delta -= 1;
                }
                if old.cpu_backed && (old.pending || !old.gpu_written) {
                    // (its source stays linked: what the title writes there goes up too)
                    self.displaced.insert(ores, Displaced { until, whole: old.pending });
                } else {
                    self.unlink_src(ores, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
                }
                self.max_shadowed_size = self.max_shadowed_size.max(oend.saturating_sub(ova));
                self.shadowed_by_va.insert((ova, ores), oend);
                self.shadowed.insert(ores, old);
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        let remap = std::mem::take(&mut e.unmapped);
        texture_upload::forget(&e.known);
        // (a GPU-owned one, not CPU-backed, is never uploaded: `texture_needs_upload`)
        if e.cpu_backed && !e.gpu_written {
            e.pending = true;
        }
        if e.pending {
            self.pending_res.insert(res);
            pending_delta += 1;
        }
        // (`Entry::generation` is kept: it names the registration, and the GPU writes, downloads
        // and retries captured for it must still find it)
        self.by_va.insert((va, res), end);
        self.link_src(res, e.src, size, e.cpu_backed, !e.gpu_written);
        self.by_res.insert(res, e);
        Some((pending_delta, remap))
    }

    /// Remove `res` on COM release, reactivating any shadowed older textures it uncovered (newest
    /// first). Returns `(was_present, pending_delta, unmapped_res_to_remap, uniform_state)`.
    fn remove(&mut self, res: usize) -> (bool, isize, Vec<usize>, Option<D3D12_RESOURCE_STATES>) {
        self.open_captures.remove(&res);
        if let Some(old) = self.shadowed.remove(&res) {
            self.shadowed_by_va.remove(&(old.va, res));
            self.undisplace(res, &old);
            let end = old.va.saturating_add(old.extent());
            for (va, candidate, end) in self.shadowed_overlaps(old.va, end) {
                if !self.has_active_overlap(va, end) {
                    self.released_shadows.insert(candidate);
                }
            }
            if self.shadowed.is_empty() {
                self.max_shadowed_size = 0;
            }
            let st = (old.states.len() == 1).then(|| old.states[0]);
            return (true, 0, Vec::new(), st);
        }
        let Some(old) = self.by_res.remove(&res) else { return (false, 0, Vec::new(), None) };
        self.unlink_src(res, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
        let st = (old.states.len() == 1).then(|| old.states[0]);
        self.by_va.remove(&(old.va, res));
        let pending_delta = if old.pending { -1 } else { 0 };
        let va = old.va;
        let end = va.saturating_add(old.extent());
        let mut to_remap = Vec::new();
        let pending_delta = pending_delta + self.uncover_range(va, end, &mut to_remap);
        (true, pending_delta, to_remap, st)
    }

    fn uncover_range(&mut self, va: usize, end: usize, to_remap: &mut Vec<usize>) -> isize {
        if end <= va || self.shadowed.is_empty() {
            return 0;
        }
        let mut cands: Vec<(u64, usize, usize, usize)> = self
            .shadowed_overlaps(va, end)
            .into_iter()
            .filter_map(|(sva, sres, send)| self.shadowed.get(&sres).map(|e| (e.generation, sres, sva, send)))
            .collect();
        cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut pending_delta = 0isize;
        for (_, sres, sva, send) in cands {
            if self.has_active_overlap(sva, send) {
                continue;
            }
            self.shadowed_by_va.remove(&(sva, sres));
            if let Some(mut e) = self.shadowed.remove(&sres) {
                self.undisplace(sres, &e);
                // (the one that lay over it may have been uploaded over the same video memory)
                texture_upload::forget(&e.known);
                if e.unmapped {
                    e.unmapped = false;
                    to_remap.push(sres);
                    if !e.gpu_written {
                        e.pending = true;
                    }
                }
                if e.pending {
                    pending_delta += 1;
                }
                self.by_va.insert((sva, sres), send);
                let (src, size) = (e.src, e.extent());
                self.link_src(sres, src, size, e.cpu_backed, !e.gpu_written);
                if e.pending {
                    self.pending_res.insert(sres);
                }
                self.by_res.insert(sres, e);
            }
        }
        if self.shadowed.is_empty() {
            self.max_shadowed_size = 0;
        }
        pending_delta
    }

    /// A cached SRV may widen an active entry, or restore a capped displaced entry. Keep the
    /// widest extent even when updates from two descriptor creation threads arrive out of order.
    fn srv_at_candidate(&self, res: usize, requested: Option<u64>) -> Option<(&Entry, Option<usize>, bool)> {
        let (e, shadowed) = match self.by_res.get(&res) {
            Some(e) => (e, false),
            None => (self.shadowed.get(&res)?, true),
        };
        let wanted = requested.and_then(|b| usize::try_from(b).ok())
            .filter(|&b| b > 0 && b < e.tex.size() as usize);
        let cap = e.cap.zip(wanted).map(|(current, candidate)| current.max(candidate));
        let remap = shadowed && e.unmapped;
        (e.cpu_backed && (e.cap != cap || (remap && cap.is_some()))).then_some((e, cap, remap))
    }

    fn sync_srv_at(&mut self, res: usize, requested: Option<u64>, remapped_generation: Option<u64>) -> Option<(isize, Vec<usize>, (usize, usize))> {
        let (current, cap, remap) = self.srv_at_candidate(res, requested)?;
        if remap && remapped_generation != Some(current.generation) {
            return None;
        }

        let (mut e, pending_delta) = if let Some(old) = self.by_res.remove(&res) {
            self.unlink_src(res, old.src, old.extent(), old.cpu_backed, !old.gpu_written);
            self.by_va.remove(&(old.va, res));
            self.pending_res.remove(&res);
            let delta = if old.pending { -1 } else { 0 };
            (old, delta)
        } else {
            let old = self.shadowed.remove(&res)?;
            self.shadowed_by_va.remove(&(old.va, res));
            self.undisplace(res, &old);
            if self.shadowed.is_empty() {
                self.max_shadowed_size = 0;
            }
            (old, 0)
        };

        let generation = e.generation;
        e.cap = cap;
        e.unmapped = false;
        if e.in_gpu_view {
            let (src, paged) = source_of(e.va, e.extent());
            if paged && !e.paged {
                note_paged(e.va);
            }
            (e.src, e.paged) = (src, paged);
        }
        texture_upload::forget(&e.known);
        if !e.gpu_written {
            e.pending = true;
        }
        let hot = (e.src, e.extent());
        let (insert_delta, to_unmap) = self.insert(res, e);
        // This remains the same placement. Recorded writes and retries still identify it.
        self.by_res.get_mut(&res).unwrap().generation = generation;
        Some((pending_delta + insert_delta, to_unmap, hot))
    }

    /// Only CPU-backed sampled textures still shadowed without an active cover are eligible
    /// for an upload after their tiles return.
    fn released_shadow(&self, res: usize) -> Option<&Entry> {
        self.shadowed.get(&res).filter(|e| {
            e.cpu_backed
                && !e.gpu_written
                && !e.target
                && !self.has_active_overlap(e.va, e.va.saturating_add(e.extent()))
        })
    }

    fn take_released_shadows(&mut self) -> Vec<(u64, usize)> {
        let mut candidates: Vec<_> = std::mem::take(&mut self.released_shadows)
            .into_iter()
            .filter_map(|res| self.released_shadow(res).map(|e| (e.generation, res)))
            .collect();
        // Newest first, as on active release.
        candidates.sort_unstable_by(|a, b| b.cmp(a));
        candidates
    }

    fn retry_released_shadow(&mut self, res: usize, generation: u64) -> bool {
        self.released_shadow(res).is_some_and(|e| e.generation == generation && e.unmapped)
            && self.released_shadows.insert(res)
    }

    fn get_mut(&mut self, res: usize) -> Option<&mut Entry> {
        let Self { by_res, shadowed, .. } = self;
        by_res.get_mut(&res).or_else(|| shadowed.get_mut(&res))
    }

    fn committed_bytes_for(&self, device: usize) -> (usize, u64) {
        self.by_res.values().chain(self.shadowed.values()).filter(|e| e.device == device && !e.placed)
            .fold((0usize, 0u64), |(n, bytes), e| (n.saturating_add(1), bytes.saturating_add(e.committed_bytes)))
    }

    fn overlapping(&self, va: usize, len: usize) -> Vec<(usize, usize)> {
        self.active_overlaps(va, va.saturating_add(len)).into_iter().take(4).map(|(ova, ores, _)| (ores, ova)).collect()
    }
}

fn adjust_pending(delta: isize) {
    if delta > 0 {
        PENDING.fetch_add(delta as usize, Ordering::Relaxed);
    } else if delta < 0 {
        PENDING.fetch_sub((-delta) as usize, Ordering::Relaxed);
    }
}

unsafe fn clone_resources(ptrs: &[usize]) -> Vec<ID3D12Resource> {
    ptrs.iter()
        .filter_map(|&raw| {
            let p = raw as *mut c_void;
            ID3D12Resource::from_raw_borrowed(&p).map(|r| r.clone())
        })
        .collect()
}

/// PC texture → its place in the title's memory
static TEXTURES: Mutex<Table> = Mutex::new(Table::new());
// The dirty-page scan consumes write-watch state for every submission thread.
// Keep the scan, pending-list update and GPU uploads together.
static REFRESH: Mutex<()> = Mutex::new(());
static TEXTURES_GEN: AtomicU64 = AtomicU64::new(0);
static TEXTURES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// cached `watch_ranges` keyed by `watch_key`, with the write-watched allocations they were made in
/// (sorted (base, size), `watch_allocations`)
static WATCH_CACHE: Mutex<Option<((u64, u64, u64, u64), Arc<Vec<(usize, usize)>>, Arc<Vec<(usize, usize)>>)>> = Mutex::new(None);

static CPU_TEXTURES_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// `Table::shadowed` is not empty (`update_lengths`): a draw's tables may name one (`uncover_drawn`)
static HAS_SHADOWED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HAS_RELEASED_SHADOWS: AtomicBool = AtomicBool::new(false);
/// a texture of `Table::displaced` waits for its first upload (`Displaced::whole`)
static HAS_DISPLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// the queue uploads go to, per device
static QUEUES: Mutex<BTreeMap<usize, ID3D12CommandQueue>> = Mutex::new(BTreeMap::new());
static UPLOADS: AtomicU64 = AtomicU64::new(0);

/// Number of textures kept in title memory and uploads done so far.
pub fn counts() -> (usize, u64) {
    (TEXTURES_LEN.load(Ordering::Relaxed), UPLOADS.load(Ordering::Relaxed))
}

/// Sampled textures tracked for CPU coherency on `device` that use committed resources: count and
/// their PC allocation bytes. This deliberately excludes untracked render/depth/UAV fallbacks.
/// Shadowed resources remain live and are included once until the title releases them.
pub(super) fn committed_bytes_for(device: usize) -> (usize, u64) {
    TEXTURES.lock().unwrap().committed_bytes_for(device)
}

/// Counts up whenever textures are added or forgotten (no lock): `sparse`'s trim thread looks at
/// `cpu_sampled_ranges` again then.
pub(super) fn textures_gen() -> u64 {
    TEXTURES_GEN.load(Ordering::Acquire)
}

/// The title ranges [va, va + size) of the CPU-backed sampled textures active now (`XCL_ACTIVITY`,
/// `sparse`'s trim thread).
pub(super) fn cpu_sampled_ranges() -> Vec<(usize, usize)> {
    let t = TEXTURES.lock().unwrap();
    t.by_res.values().filter(|e| e.cpu_backed && !e.target).map(|e| (e.va, e.va.saturating_add(e.extent()))).collect()
}

unsafe fn committed_allocation_bytes(device: *mut c_void, resource: *mut c_void, placed: bool) -> u64 {
    if placed || !super::memory_report::enabled() { return 0 }
    let Some(dev) = ID3D12Device::from_raw_borrowed(&device) else { return 0 };
    let Some(res) = ID3D12Resource::from_raw_borrowed(&resource) else { return 0 };
    let bytes = dev.GetResourceAllocationInfo(0, &[res.GetDesc()]).SizeInBytes;
    if bytes == u64::MAX { 0 } else { bytes }
}

fn update_lengths(t: &Table) {
    TEXTURES_LEN.store(t.by_res.len(), Ordering::Relaxed);
    CPU_TEXTURES_LEN.store(t.by_res.values().filter(|e| e.cpu_backed).count(), Ordering::Relaxed);
    HAS_SHADOWED.store(!t.shadowed.is_empty(), Ordering::Relaxed);
}

/// Whether a non-depth render target / UAV texture is small enough to be a CPU-filled glyph or UI
/// atlas (`<= 1M` pixels, up to `2048` on either axis, e.g. a retail title's `2048x128` R8 glyph cache).
fn is_small_cpu_filled_target(w: u64, h: u32, samples: u32, flags: u32) -> bool {
    let pixels = w.saturating_mul(h as u64);
    w <= 2048 && h <= 2048 && (64 * 64..=1024 * 1024).contains(&pixels) && samples <= 1 && flags & 0x2 == 0
}

std::thread_local! {
    static RESIDENT_CAP: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

pub(super) fn with_resident_cap<R>(cap: Option<u64>, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<u64>);
    impl Drop for Reset {
        fn drop(&mut self) {
            RESIDENT_CAP.with(|c| c.set(self.0));
        }
    }
    let prev = RESIDENT_CAP.with(|c| c.replace(cap));
    let _reset = Reset(prev);
    f()
}

/// The cap `with_resident_cap` set for the texture made on this thread now, if any.
pub(super) fn resident_cap() -> Option<u64> {
    RESIDENT_CAP.with(|c| c.get())
}

/// Update the coverage of a cached SRV. Any displaced mapping must be restored before the
/// upload becomes selectable. Serialize the change and any superseded unmaps with uploads.
pub(super) unsafe fn sync_srv_at(res: usize, resident_cap: Option<u64>) {
    if TEXTURES.lock().unwrap().srv_at_candidate(res, resident_cap).is_none() {
        return;
    }
    let refresh = REFRESH.lock().unwrap();
    let pending_remap = {
        let t = TEXTURES.lock().unwrap();
        let Some((entry, _, remap)) = t.srv_at_candidate(res, resident_cap) else { return };
        remap.then_some(entry.generation)
    };
    if pending_remap.is_some() {
        let raw = res as *mut c_void;
        let Some(r) = ID3D12Resource::from_raw_borrowed(&raw) else { return };
        if !super::vram::remap_if_unmapped(r) {
            return;
        }
    }
    let (to_unmap, hot) = {
        let mut t = TEXTURES.lock().unwrap();
        let Some((delta, unmap_ptrs, hot)) = t.sync_srv_at(res, resident_cap, pending_remap) else {
            return;
        };
        adjust_pending(delta);
        update_lengths(&t);
        (clone_resources(&unmap_ptrs), hot)
    };
    for r in &to_unmap {
        super::vram::unmap_superseded(r);
    }
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    mark_hot(hot.0, hot.1);
    drop(refresh);
}

/// A texture active again: its pages back, and with lazy levels all of them when the GPU wrote it
/// (it is not uploaded again).
unsafe fn remap_reactivated(r: &ID3D12Resource) {
    super::vram::remap_if_unmapped(r);
    if super::vram::any_lazy_levels() && TEXTURES.lock().unwrap().by_res.get(&(r.as_raw() as usize)).is_some_and(|e| e.gpu_written) {
        super::vram::map_levels(r, None);
    }
}

/// A texture the title placed at `va` (its console desc `desc`): kept in step with the memory.
pub(super) unsafe fn register(device: *mut c_void, res: *mut c_void, va: usize, desc: &[u8; 0x38], state: D3D12_RESOURCE_STATES) -> Result<(), String> {
    let tex = xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?;
    // the console's 32-bit 116 / 117 floats are half floats on the PC (`pc_resource_desc`): the
    // title's bytes are not the resource's texels
    if matches!(u32::from_le_bytes(desc[0x20..0x24].try_into().unwrap()), 116 | 117) {
        return Err("a console float format the PC holds as R16G16B16A16_FLOAT".into());
    }
    // Render targets and depth buffers are the GPU's (their metadata planes, empty planes) –
    // except a small single-sample colour target with texels: a retail title makes its glyph
    // caches that way (256x256 R8 with ALLOW_RENDER_TARGET, two planes) and fills them from the
    // CPU. Left to the GPU they stayed as they were made and its menus' body text lost most of
    // its letters. Such a target is uploaded like any texture when the CPU wrote its pages; one
    // the title only renders to is not CPU-written and so not uploaded over.
    // `XCL_SYNC_SMALL_TARGETS=0` turns this off.
    let small_target = {
        let (w, h) = (u64::from_le_bytes(desc[0x10..0x18].try_into().unwrap()), u32::from_le_bytes(desc[0x18..0x1c].try_into().unwrap()));
        let (samples, flags) = (u32::from_le_bytes(desc[0x24..0x28].try_into().unwrap()), u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()));
        static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let off = *OFF.get_or_init(|| std::env::var("XCL_SYNC_SMALL_TARGETS").is_ok_and(|v| v.trim() == "0"));
        !off && is_small_cpu_filled_target(w, h, samples, flags)
    };
    if tex.texels().is_none() || (tex.planes.len() != 1 && !small_target) {
        return Err("a render target / depth buffer".into());
    }
    if tex.planes.len() != 1 {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a small render target at {va:#x} ({} planes) is kept in step with the title's memory – a glyph cache the CPU fills ({n} so far)", tex.planes.len());
        }
    }
    if ID3D12Resource::from_raw_borrowed(&res).is_none() {
        return Err("no resource".into());
    }
    let cap = RESIDENT_CAP.with(|c| c.get()).and_then(|b| usize::try_from(b).ok()).filter(|&b| b > 0 && b < tex.size() as usize);
    let extent = cap.unwrap_or(tex.size() as usize);
    let (src, paged) = source_of(va, extent);
    if src != va {
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 2 || n.is_power_of_two() {
            crate::xlog_info!("D3D12.X: a texture at {va:#x} lies in a GPU view of the title's CPU memory: kept in step with {src:#x} ({n} so far)");
        }
    }
    if paged {
        note_paged(va);
    }
    let in_gpu_view = crate::hle::kernelx::mirrors::source(va).is_some();
    let placed = super::vram::is_placed_texture(res as usize);
    let e = Entry {
        device: device as usize,
        committed_bytes: committed_allocation_bytes(device, res, placed),
        va,
        src,
        in_gpu_view,
        paged,
        tex: Arc::new(tex),
        cap,
        states: vec![state],
        pending: true,
        gpu_written: false,
        upload_revision: 0,
        written_call: 0,
        gpu_writers: Vec::new(),
        cpu_backed: true,
        placed,
        unmapped: false,
        generation: 0,
        known: Default::default(),
        target: u32::from_le_bytes(desc[0x30..0x34].try_into().unwrap()) & 0x7 != 0,
    };
    let (hot_src, hot_bytes) = (e.src, e.extent());
    let to_unmap = {
        let mut t = TEXTURES.lock().unwrap();
        let (delta, unmap_ptrs) = t.insert(res as usize, e);
        // A new registration cannot inherit a schedule from a retired resource at the same address.
        STREAM_RECHECK.lock().unwrap().remove(&(res as usize));
        adjust_pending(delta);
        super::submit_cost::count(super::submit_cost::WHY_NEW, delta.max(0) as u64);
        update_lengths(&t);
        clone_resources(&unmap_ptrs)
    };
    unmap_superseded_all(&to_unmap);
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    // the data the title is about to write there is for the next submit
    mark_hot(hot_src, hot_bytes);
    Ok(())
}

/// Validate and retain the console layout of a GPU-owned UAV/render target. Depth/stencil,
/// MSAA, format-promoted resources, and multiple texel planes are deliberately unsupported:
/// their PC bytes cannot be tiled back into the console layout without conversion/metadata.
fn gpu_owned_layout(desc: &[u8; 0x38], pc: &D3D12_RESOURCE_DESC) -> Result<xg::Texture, String> {
    let u = |o: usize| u32::from_le_bytes(desc[o..o + 4].try_into().unwrap());
    let flags = u(0x30);
    if flags & 2 != 0 || flags & 5 == 0 {
        return Err("not a supported colour render target / UAV".into());
    }
    if (pc.Flags.0 as u32) & 5 == 0 {
        return Err("not GPU-writable on the PC".into());
    }
    if u(0x24) != 1 || pc.SampleDesc.Count != 1 {
        return Err("a multisampled texture".into());
    }
    if u(0x20) != pc.Format.0 as u32 {
        return Err("a console format promoted on the PC".into());
    }
    if u(0) != pc.Dimension.0 as u32 || u64::from_le_bytes(desc[0x10..0x18].try_into().unwrap()) != pc.Width || u(0x18) != pc.Height {
        return Err("a PC resource shape different from its console layout".into());
    }
    let tex = xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?;
    let surfaces = tex.planes.iter().filter(|p| matches!(&p.kind, xg::PlaneKind::Surface(_))).count();
    let s = tex.texels().filter(|_| surfaces == 1).ok_or("not exactly one supported texel plane")?;
    let layers = if s.depth > 0 { s.depth } else { s.array };
    if s.chain.levels.is_empty()
        || pc.MipLevels as usize != s.chain.levels.len()
        || pc.DepthOrArraySize as u32 != layers
        || tex.size() == 0
        || usize::try_from(tex.size()).is_err()
    {
        return Err("console and PC subresources differ".into());
    }
    Ok(tex)
}

/// Register metadata for a successfully created GPU-owned placement. No COM reference is kept;
/// the resource's final Release removes this generation before its raw address can be reused.
pub(super) unsafe fn register_gpu_owned(
    device: *mut c_void,
    res: *mut c_void,
    va: usize,
    desc: &[u8; 0x38],
    state: D3D12_RESOURCE_STATES,
) -> Result<(), String> {
    let resource = ID3D12Resource::from_raw_borrowed(&res).ok_or("no resource")?;
    let tex = gpu_owned_layout(desc, &resource.GetDesc())?;
    let size = usize::try_from(tex.size()).map_err(|_| "texture size does not fit the title address space")?;
    va.checked_add(size).ok_or("texture address range overflows")?;
    let src = mirror_source(va);
    let e = Entry {
        device: device as usize,
        committed_bytes: 0,
        va,
        src,
        in_gpu_view: crate::hle::kernelx::mirrors::source(va).is_some(),
        tex: Arc::new(tex),
        cap: None,
        states: vec![state],
        pending: false,
        gpu_written: true,
        gpu_writers: Vec::new(),
        cpu_backed: false,
        placed: true,
        unmapped: false,
        generation: 0,
        paged: false,
        upload_revision: 0,
        written_call: 0,
        known: Default::default(),
        target: false,
    };
    let to_unmap = {
        let mut t = TEXTURES.lock().unwrap();
        let (delta, unmap_ptrs) = t.insert(res as usize, e);
        adjust_pending(delta);
        update_lengths(&t);
        clone_resources(&unmap_ptrs)
    };
    unmap_superseded_all(&to_unmap);
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    Ok(())
}

/// Unmap superseded placed textures after any in-flight `refresh` / `upload_batch` has finished
/// on `upload_queue` (lock order: `REFRESH` after dropping `TEXTURES`).
unsafe fn unmap_superseded_all(to_unmap: &[ID3D12Resource]) {
    if to_unmap.is_empty() {
        return;
    }
    let _refresh = REFRESH.lock().unwrap();
    for r in to_unmap {
        super::vram::unmap_superseded(r);
    }
}

/// Where a texture at `va` is read from: the CPU view behind a GPU view (`kernelx::mirrors`)
/// when nothing is mapped at `va` itself, else `va`. A physical page mapped at `va` counts
/// before its first use too, while it is still reserved memory (`kernelx::physical_page_at`).
fn mirror_source(va: usize) -> usize {
    let Some(src) = crate::hle::kernelx::mirrors::source(va) else { return va };
    if crate::hle::kernelx::physical_page_at(va) {
        return va;
    }
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    #[cfg(test)]
    tests::QUERIES.with(|n| n.set(n.get() + 1));
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let mapped = unsafe { VirtualQuery(va as *const c_void, &mut m, std::mem::size_of_val(&m)) } != 0 && m.State == MEM_COMMIT;
    if mapped { va } else { src }
}

/// Where a texture at `va` of `size` bytes is read, and whether through a table of its pages: a
/// texture over pages of a GPU view the queue's page mappings named is read at `va`, each page
/// where it is kept (no lock of AWAY, no VirtualQuery); any other as `mirror_source` says.
fn source_of(va: usize, size: usize) -> (usize, bool) {
    if crate::hle::kernelx::mirrors::touched(va, size) {
        return (va, true);
    }
    (mirror_source(va), false)
}

/// A texture at `va` is read through the pages the title mapped under it.
fn note_paged(va: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 2 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: a texture at {va:#x} lies in a GPU view whose pages the title mapped (CopyPageMappingsBatchX): read where each page is kept ({n} so far)");
    }
}

/// The pages of the uploads read through a table: [kept elsewhere, kept at the CPU view's same
/// offset, at that offset never mapped, unmapped] (`kernelx::mirrors::resolve`).
static PAGE_COUNTS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// What `PAGE_COUNTS` counted so far.
pub fn page_counts() -> [u64; 4] {
    PAGE_COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// The table an upload of the texture at `va` of `size` bytes reads its pages through (None: the
/// title mapped none of them); `count`: its pages go into `PAGE_COUNTS`.
fn page_map(va: usize, size: usize, count: bool) -> Option<Arc<texture_upload::PageMap>> {
    let mut at = Vec::new();
    let counts = crate::hle::kernelx::mirrors::resolve(va, size, &mut at)?;
    if count {
        for (c, n) in PAGE_COUNTS.iter().zip(counts) {
            c.fetch_add(n as u64, Ordering::Relaxed);
        }
    }
    Some(Arc::new(texture_upload::PageMap::new(va, at)))
}

/// the changed GPU-view pages of the queue's page mappings a submit takes at most (one upload
/// batch of them); the rest at the next
const CHANGED_MAX: usize = BATCH_BYTES / crate::hle::kernelx::mirrors::PAGE;

/// textures read again for a mapping changed under them
static REREAD: AtomicU64 = AtomicU64::new(0);

/// The textures read again so far because a mapping changed under them.
pub fn rereads() -> u64 {
    REREAD.load(Ordering::Relaxed)
}

/// Physical pages were mapped or unmapped in a GPU view since the last look: textures there
/// whose source changed (a page now mapped under one, or gone from it) read from the new one,
/// uploaded again at this submit. The pages the queue's page mappings changed go up again in
/// the textures read through them (`mapping_changed`).
fn recheck_gpu_view_sources() {
    use crate::hle::kernelx::mirrors;
    static SEEN: AtomicU64 = AtomicU64::new(0);
    // (the cursor of the changed pages of the queue's page mappings: one reader, under REFRESH)
    static PAGES_SEEN: AtomicU64 = AtomicU64::new(0);
    let gen = crate::hle::kernelx::gpu_view_map_gen();
    let seen = SEEN.swap(gen, Ordering::AcqRel);
    let (cursor, pages) = mirrors::changes_since(PAGES_SEEN.load(Ordering::Acquire), 0, usize::MAX, CHANGED_MAX);
    PAGES_SEEN.store(cursor, Ordering::Release);
    if seen == gen && pages.is_empty() {
        return;
    }
    let mut changed = false;
    // (the shadowed textures too: one comes back when the texture over it goes)
    let mut g = TEXTURES.lock().unwrap();
    let t = &mut *g;
    // the textures over a changed page: the newest call among their changed pages, and those
    // pages' bytes of them
    let mut remapped: BTreeMap<usize, (u64, Vec<(usize, usize)>)> = BTreeMap::new();
    for &(p, call) in &pages {
        let end = p + mirrors::PAGE;
        for (va, r, to) in t.active_overlaps(p, end).into_iter().chain(t.shadowed_overlaps(p, end)) {
            let e = remapped.entry(r).or_insert((0, Vec::new()));
            e.0 = e.0.max(call);
            e.1.push((p.max(va) - va, end.min(to) - va));
        }
    }
    // the textures whose source may have changed: those overlapping the ranges whose mappings
    // changed since the last look (all of them when the log of changes has lost some)
    let names: Option<std::collections::BTreeSet<usize>> = if seen == gen {
        Some(std::collections::BTreeSet::new())
    } else {
        crate::hle::kernelx::gpu_view_map_changes(seen).map(|ranges| {
            let mut s = std::collections::BTreeSet::new();
            for (lo, hi) in ranges {
                s.extend(t.active_overlaps(lo, hi).into_iter().map(|(_, r, _)| r));
                s.extend(t.shadowed_overlaps(lo, hi).into_iter().map(|(_, r, _)| r));
            }
            s
        })
    }
    .map(|mut s| {
        s.extend(remapped.keys().copied());
        s
    });
    // (res, old source, new source, size, pending, cpu_backed, watched before, watched now): a
    // source that moved, or a GPU write that gave way (`mapping_changed`), of a linked texture
    // (an active one, or a shadowed one kept `displaced`)
    let mut moved: Vec<(usize, usize, usize, usize, bool, bool, bool, bool)> = Vec::new();
    let mut again: Vec<usize> = Vec::new();
    let Table { by_res, shadowed, displaced, .. } = t;
    let mut look = |res: usize, e: &mut Entry, active: bool| {
        let (old, size, was_watched) = (e.src, e.extent(), !e.gpu_written);
        let (moved_src, pending) = (recheck_source(e), e.pending);
        if moved_src {
            changed = true;
        }
        if let Some((call, parts)) = remapped.remove(&res) {
            if mapping_changed(e, call, parts, active) {
                again.push(res);
            }
        }
        if (active || displaced.contains_key(&res)) && (moved_src || was_watched != !e.gpu_written) {
            moved.push((res, old, e.src, size, active && moved_src && pending, e.cpu_backed, was_watched, !e.gpu_written));
        }
    };
    match &names {
        Some(s) => {
            for &r in s {
                if let Some(e) = by_res.get_mut(&r) {
                    look(r, e, true);
                } else if let Some(e) = shadowed.get_mut(&r) {
                    look(r, e, false);
                }
            }
        }
        None => {
            let t = std::time::Instant::now();
            for (&r, e) in by_res.iter_mut() {
                look(r, e, true);
            }
            for (&r, e) in shadowed.iter_mut() {
                look(r, e, false);
            }
            note_full_recheck(by_res.len() + shadowed.len(), t.elapsed());
        }
    }
    // (only a CPU-backed texture's source moves, `recheck_source`; a GPU write that gave way,
    // `mapping_changed`, brings its source back into the watched ranges)
    for (res, old, new, size, pending, cpu_backed, was_watched, watched) in moved {
        t.unlink_src(res, old, size, cpu_backed, was_watched);
        t.link_src(res, new, size, cpu_backed, watched);
        if pending {
            t.pending_res.insert(res);
        }
    }
    drop(g);
    if !again.is_empty() {
        AGAIN.lock().unwrap().extend(again);
    }
    if changed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// rechecks of every texture because the log of GPU-view mapping changes no longer had all of
/// them (`kernelx::gpu_view_map_changes` None): [times, textures, µs]
static FULL_RECHECKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A look rechecked all `textures` in `took`: the log of GPU-view mapping changes fell behind
/// (`XCL_MAP_LOG_BIG`). Logged the first time and at each power of two.
fn note_full_recheck(textures: usize, took: std::time::Duration) {
    let n = FULL_RECHECKS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let all = FULL_RECHECKS[1].fetch_add(textures as u64, Ordering::Relaxed) + textures as u64;
    let us = FULL_RECHECKS[2].fetch_add(took.as_micros() as u64, Ordering::Relaxed) + took.as_micros() as u64;
    if n.is_power_of_two() {
        crate::xlog_info!(
            "D3D12.X: the log of GPU-view mapping changes ({} kept, XCL_MAP_LOG_BIG) fell behind a look {n} times so far: every texture's source rechecked, this time {textures} in {:.1} ms ({all} in {:.1} ms in all)",
            crate::hle::kernelx::gpu_view_map_log_len(),
            took.as_secs_f64() * 1e3,
            us as f64 / 1e3
        );
    }
}

/// The queue's page mappings changed `parts` (from, to) of `e` by call `call`. A texture read
/// through its pages compares them with what they held at its next upload (`remap_compare`; no
/// write watch fires for a clean pool page newly mapped, whose bytes the PC texture may never have
/// had), or sends them again with no comparison: true, and it goes into AGAIN. A shadowed one goes
/// up whole once it is uncovered, as on a change of its source. The GPU's write of a list submitted
/// at or after that call stays; an older one gives way.
fn mapping_changed(e: &mut Entry, call: u64, parts: Vec<(usize, usize)>, active: bool) -> bool {
    if !e.paged || e.pending || (e.gpu_written && e.written_call >= call) {
        return false;
    }
    let was_gpu_written = std::mem::take(&mut e.gpu_written);
    e.upload_revision += 1;
    REREAD.fetch_add(1, Ordering::Relaxed);
    if !active {
        e.pending = true;
        PENDING.fetch_add(1, Ordering::Relaxed);
        super::submit_cost::count(super::submit_cost::WHY_MAPPING, 1);
        return false;
    }
    // (a render target or UAV the GPU may have written: no comparison with what the CPU's bytes
    // were; nor one the GPU wrote, whose pages' hashes are not what it holds)
    if remap_compare() && !e.target && !was_gpu_written {
        texture_upload::recheck(&e.known, parts);
    } else {
        texture_upload::stale(&e.known, parts);
    }
    true
}

/// `XCL_TEXTURE_REMAP_COMPARE=0`: the pages a mapping changed under a texture go up again with no
/// comparison. On (the default), they are compared with what they held when they last went up,
/// as written pages are, and only those that differ go up. A title's streaming can map pages with
/// the bytes a texture already has (the same page again after an unmap, a page moved within its
/// pool); in a retail title's open world about 4400 textures a 1024 submits were read again for a
/// mapping changed under them, next to 7903 uploads of 2 GB in all. VIctory-Neo does the same: a
/// remapped slot is digested again and uploaded only when its bytes differ.
fn remap_compare() -> bool {
    #[cfg(test)]
    if let Some(v) = tests::REMAP_COMPARE.with(|s| s.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TEXTURE_REMAP_COMPARE").map_or(true, |v| v.trim() != "0"))
}

/// `e`'s source again (a texture in a GPU view): when it changed, `e` reads the new one and is
/// uploaded at the next submit. Whether it changed.
fn recheck_source(e: &mut Entry) -> bool {
    if !e.cpu_backed || !e.in_gpu_view {
        return false;
    }
    let (src, paged) = source_of(e.va, e.extent());
    if src == e.src && paged == e.paged {
        return false;
    }
    if paged && !e.paged {
        note_paged(e.va);
    }
    (e.src, e.paged) = (src, paged);
    e.upload_revision += 1;
    if !e.pending {
        e.pending = true;
        PENDING.fetch_add(1, Ordering::Relaxed);
        super::submit_cost::count(super::submit_cost::WHY_SOURCE, 1);
    }
    true
}

/// Prepare a recorded GPU write and capture the current registration generation. Lazy level
/// mappings must exist before submission; provenance itself is published only after submission.
pub(super) fn capture_gpu_write(res: usize, subresource: u32) -> Option<GpuWrite> {
    if super::vram::level_pages() || super::vram::any_lazy_levels() {
        // (a texture whose levels get their pages one by one: those the GPU writes, before it -
        // `map_levels_for_write`)
        let p = res as *mut c_void;
        unsafe {
            if let Some(r) = ID3D12Resource::from_raw_borrowed(&p) {
                super::vram::map_levels_for_write(r, subresource);
            }
        }
    }
    let mut t = TEXTURES.lock().unwrap();
    let generation = t.by_res.get(&res).or_else(|| t.shadowed.get(&res))?.generation;
    // (only textures with level pages are counted or forgotten: `take_freed`)
    let capture = if (super::vram::level_pages() || super::vram::any_lazy_levels()) && free_forgets() != FreeForgets::Off { t.open_capture(res) } else { 0 };
    Some(GpuWrite { res, generation, subresource, capture })
}

/// Publish writes from command-list segments that the native submission gate accepted. On the
/// console their memory now belongs to the GPU result, so its stale CPU view is not uploaded.
#[cfg(test)]
pub(super) fn publish_gpu_writes(queue: WriterQueueId, writes: &[GpuWrite]) {
    publish_submission_effects(Some(queue), writes, &[]);
}

/// Atomically publish a submitted chunk's GPU writers and ordered state transitions.
pub(super) fn publish_submission_effects(queue: Option<WriterQueueId>, writes: &[GpuWrite], transitions: &[Transition]) {
    if writes.is_empty() && transitions.is_empty() {
        return;
    }
    let mut newly_written = Vec::new();
    {
        let mut t = TEXTURES.lock().unwrap();
        // (the stamp is for the queue's page mappings: with them off, a publish takes no call count)
        let call = crate::hle::kernelx::mirrors::page_mappings().then(crate::hle::kernelx::mirrors::calls);
        if let Some(queue) = queue {
            for &write in writes {
                if write.capture != 0 {
                    t.close_capture(write.res, write.capture);
                }
                let Some(e) = t.get_mut(write.res).filter(|e| e.generation == write.generation) else { continue };
                let n = subresource_count(&e.tex);
                if write.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES && !(n <= 1 && write.subresource == 0) && write.subresource as usize >= n {
                    continue;
                }
                let epoch = NEXT_GPU_EPOCH.fetch_add(1, Ordering::Relaxed) + 1;
                e.note_gpu_writer(n, write.subresource, GpuWriter { epoch, queue });
                // (what its pages held at its last upload is no longer what the PC texture holds,
                // also once the GPU's bytes are copied back: a page mapped again with the old
                // bytes must not look the same, `mapping_changed`)
                texture_upload::unknown(&e.known);
                if let Some(call) = call {
                    // (`Entry::written_call`: a mapping changed by a later call is newer than this write)
                    e.written_call = call;
                }
                if !e.gpu_written {
                    e.gpu_written = true;
                    GPU_WRITTEN.fetch_add(1, Ordering::Relaxed);
                    newly_written.push(write.res);
                    // (never uploaded from its source now: out of the watched blocks)
                    t.rewatch(write.res, true);
                }
            }
        }
        for &transition in transitions {
            let Some(e) = t.get_mut(transition.res).filter(|e| e.generation == transition.generation) else { continue };
            let n = subresource_count(&e.tex);
            if transition.subresource != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES
                && !(n <= 1 && transition.subresource == 0)
                && transition.subresource as usize >= n
            {
                continue;
            }
            apply_transition(&mut e.states, n, transition.subresource, transition.after);
        }
    }
    if !newly_written.is_empty() {
        let mut recheck = STREAM_RECHECK.lock().unwrap();
        for res in newly_written {
            recheck.remove(&res);
        }
    }
}

static GPU_WRITTEN: AtomicU64 = AtomicU64::new(0);
static NEXT_GPU_EPOCH: AtomicU64 = AtomicU64::new(0);

/// The textures kept in step whose memory `[va, va + len)` overlaps (PC texture, its address).
pub fn overlapping(va: usize, len: usize) -> Vec<(usize, usize)> {
    TEXTURES.lock().unwrap().overlapping(va, len)
}

/// A GPU-owned placement (render target / depth / UAV) now occupies `[va, va + len)`: retire
/// superseded sampled textures there so CPU dirty scans do not upload over the shared tiles and
/// any unshared extra tiles return to the pool.
pub(super) unsafe fn retire_overlapping(va: usize, len: usize) {
    if !any() || len == 0 {
        return;
    }
    let src = mirror_source(va);
    let gpu_aliases: Vec<usize> = crate::hle::kernelx::mirrors::gpu_views_of(va)
        .into_iter()
        .filter(|&g| g != va && mirror_source(g) == va)
        .collect();
    let (retired, to_unmap) = {
        let mut t = TEXTURES.lock().unwrap();
        let (mut delta, mut retired, mut unmap_ptrs) = t.retire_range(va, va.saturating_add(len));
        if src != va {
            let (d2, r2, u2) = t.retire_range(src, src.saturating_add(len));
            delta += d2;
            retired.extend(r2);
            unmap_ptrs.extend(u2);
        }
        for g in gpu_aliases {
            let (d3, r3, u3) = t.retire_range(g, g.saturating_add(len));
            delta += d3;
            retired.extend(r3);
            unmap_ptrs.extend(u3);
        }
        adjust_pending(delta);
        update_lengths(&t);
        if !retired.is_empty() {
            let mut recheck = STREAM_RECHECK.lock().unwrap();
            for res in &retired {
                recheck.remove(res);
            }
        }
        (retired, clone_resources(&unmap_ptrs))
    };
    unmap_superseded_all(&to_unmap);
    if !retired.is_empty() {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// The PC texture was released for good. Returns its last tracked uniform D3D12 resource state
/// when all subresources shared a single state (used by `vram` to recycle reserved textures safely).
pub fn forget(res: usize) -> Option<D3D12_RESOURCE_STATES> {
    let (removed, to_remap, state) = {
        let mut t = TEXTURES.lock().unwrap();
        let (removed, delta, remap_ptrs, state) = t.remove(res);
        STREAM_RECHECK.lock().unwrap().remove(&res);
        if !t.released_shadows.is_empty() {
            HAS_RELEASED_SHADOWS.store(true, Ordering::Release);
        }
        adjust_pending(delta);
        update_lengths(&t);
        (removed, unsafe { clone_resources(&remap_ptrs) }, state)
    };
    for r in &to_remap {
        unsafe { remap_reactivated(r) };
    }
    if removed {
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
    state
}

/// Restore released shadows that a shared descriptor still names. Runs with REFRESH held
/// before the submit can select any uploads. The table keeps a parked texture shadowed until
/// its remap succeeds, so a failed remap cannot consume its whole upload into missing tiles.
unsafe fn revive_released_shadows() {
    if !HAS_RELEASED_SHADOWS.load(Ordering::Acquire) {
        return;
    }
    let candidates = {
        let mut t = TEXTURES.lock().unwrap();
        HAS_RELEASED_SHADOWS.store(false, Ordering::Release);
        t.take_released_shadows()
    };
    let mut restored = false;
    for (generation, res) in candidates {
        let named = || super::console_heap::view_state(res).is_some_and(|(count, _)| count != 0);
        if !named() {
            continue;
        }
        let (texture, unmapped) = {
            let t = TEXTURES.lock().unwrap();
            let Some(e) = t.released_shadow(res).filter(|e| e.generation == generation) else { continue };
            let raw = res as *mut c_void;
            let Some(texture) = ID3D12Resource::from_raw_borrowed(&raw).cloned() else { continue };
            (texture, e.unmapped)
        };
        if unmapped && !super::vram::remap_if_unmapped(&texture) {
            // Defer to another refresh. Retaining the registration identity prevents sending
            // an upload for a different texture created at the same COM address.
            if named() && TEXTURES.lock().unwrap().retry_released_shadow(res, generation) {
                HAS_RELEASED_SHADOWS.store(true, Ordering::Release);
            }
            continue;
        }
        let mut t = TEXTURES.lock().unwrap();
        let Some(e) = t.shadowed.get_mut(&res).filter(|e| e.generation == generation) else { continue };
        e.unmapped = false;
        if t.released_shadow(res).is_none() {
            continue;
        }
        if let Some((delta, _)) = t.uncover(res, 0) {
            adjust_pending(delta);
            restored = true;
        }
    }
    if restored {
        update_lengths(&TEXTURES.lock().unwrap());
        TEXTURES_GEN.fetch_add(1, Ordering::Release);
    }
}

/// Whether a draw's descriptor tables might name a shadowed texture (`XCL_UNCOVER_SAMPLED=0`:
/// never looked for, as before #2956).
pub(super) fn has_shadowed() -> bool {
    HAS_SHADOWED.load(Ordering::Relaxed) && uncover_sampled()
}

/// `XCL_UNCOVER_SAMPLED` (on; `=0`: off): a shadowed texture a draw's descriptor tables name is
/// made active again (`uncover_drawn`). Off, the draws' tables are not read for it.
fn uncover_sampled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_UNCOVER_SAMPLED").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!("D3D12.X: shadowed textures a draw samples are made active again: {} (XCL_UNCOVER_SAMPLED={})", if on { "on" } else { "off" }, on as u8);
        on
    })
}

/// Restore sampled shadowed textures while recording so the next submit can upload them.
pub(super) fn uncover_drawn(res: &[usize]) {
    if res.is_empty() {
        return;
    }
    let until = {
        let (p, b) = super::present::counters();
        p.max(b) + DISPLACED_FRAMES
    };
    let (restored, remap) = {
        let mut t = TEXTURES.lock().unwrap();
        let (mut restored, mut remap, mut delta) = (0, Vec::new(), 0);
        for &r in res {
            if let Some((d, unmapped)) = t.uncover(r, until) {
                restored += 1;
                delta += d;
                if unmapped {
                    remap.push(r);
                }
            }
        }
        if restored == 0 {
            return;
        }
        adjust_pending(delta);
        update_lengths(&t);
        if t.displaced.values().any(|d| d.whole) {
            HAS_DISPLACED.store(true, Ordering::Release);
        }
        (restored, unsafe { clone_resources(&remap) })
    };
    for r in &remap {
        unsafe {
            super::vram::remap_if_unmapped(r);
            // Lazy levels of a GPU-written texture cannot wait for a CPU upload to map them.
            if super::vram::any_lazy_levels() && TEXTURES.lock().unwrap().by_res.get(&(r.as_raw() as usize)).is_some_and(|e| e.gpu_written) {
                super::vram::map_levels(r, None);
            }
        }
    }
    TEXTURES_GEN.fetch_add(1, Ordering::Release);
    static N: AtomicU64 = AtomicU64::new(0);
    let before = N.fetch_add(restored, Ordering::Relaxed);
    let n = before + restored;
    if before == 0 || before.ilog2() != n.ilog2() {
        crate::xlog_info!("D3D12.X: {n} shadowed textures sampled by draws so far were made active again ({} needed remapping in this batch)", remap.len());
    }
}

/// The title-memory address of a texture kept in step with it.
pub fn address(res: usize) -> Option<usize> {
    let t = TEXTURES.lock().unwrap();
    t.by_res.get(&res).or_else(|| t.shadowed.get(&res)).map(|e| e.va)
}

/// A recorded transition of a tracked texture. The registration generation keeps a captured
/// command-list effect from applying to a new resource at a reused COM address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Transition {
    pub(super) res: usize,
    pub(super) generation: u64,
    pub(super) subresource: u32,
    pub(super) after: D3D12_RESOURCE_STATES,
}

/// Whether any texture is kept in step (callers skip collecting transitions otherwise).
pub fn any() -> bool {
    TEXTURES_LEN.load(Ordering::Relaxed) != 0
}

/// Capture the transitions of textures currently kept in step while a physical segment records.
pub(super) fn capture_transitions(transitions: &[(usize, u32, D3D12_RESOURCE_STATES)]) -> Vec<Transition> {
    if !any() || transitions.is_empty() {
        return Vec::new();
    }
    let t = TEXTURES.lock().unwrap();
    transitions
        .iter()
        .filter_map(|&(res, subresource, after)| {
            let e = t.by_res.get(&res).or_else(|| t.shadowed.get(&res))?;
            Some(Transition { res, generation: e.generation, subresource, after })
        })
        .collect()
}

/// Subresources of a texture kept in step (as `subresources` makes them).
fn subresource_count(tex: &xg::Texture) -> usize {
    tex.texels().map_or(1, |s| s.array as usize * s.chain.levels.len())
}

/// Apply one writer to all subresources or one known subresource. The representation mirrors
/// `states`: one value while uniform, one per subresource while they differ.
fn apply_gpu_writer(writers: &mut Vec<Option<GpuWriter>>, n: usize, sub: u32, writer: GpuWriter) {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (n <= 1 && sub == 0) {
        *writers = vec![Some(writer)];
        return;
    }
    let k = sub as usize;
    if writers.is_empty() {
        *writers = vec![None; n];
    } else if writers.len() != n {
        *writers = vec![writers[0]; n];
    }
    writers[k] = Some(writer);
    if writers.iter().all(|&w| w == Some(writer)) {
        writers.truncate(1);
    }
}

/// `states` (one for all `n` subresources, or one each) after a transition of subresource `sub`
/// (or all of them) to `after`; a subresource the texture does not have is ignored.
pub(super) fn apply_transition(states: &mut Vec<D3D12_RESOURCE_STATES>, n: usize, sub: u32, after: D3D12_RESOURCE_STATES) {
    if sub == D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES || (n <= 1 && sub == 0) {
        *states = vec![after];
        return;
    }
    let k = sub as usize;
    if k >= n {
        return;
    }
    if states.len() != n {
        *states = vec![states[0]; n];
    }
    states[k] = after;
    if states.iter().all(|&s| s == after) {
        states.truncate(1);
    }
}

thread_local! {
    /// XCL's own submits on this thread (texture uploads): they read no title memory on the GPU,
    /// so they do not look for CPU writes first – that look is the title's submits' job
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Reusable `GetWriteWatch` output buffer (avoids 128 KiB alloc+zero+free per submit).
    static WATCH_BUF: std::cell::RefCell<Vec<*mut c_void>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable dirty page list for `refresh_once`.
    static DIRTY_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Reusable list of the GPU-view pages the dirty pages are written to (`views_of_written`).
    static TWINS_BUF: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// What the watched ranges are made of, as generations.
fn watch_key() -> (u64, u64, u64, u64) {
    (super::sparse::mapped_gen(), COARSE_GEN.load(Ordering::Acquire), crate::hle::kernelx::graphics_reservations_gen(), crate::hle::kernelx::mirrors::shown_gen())
}

/// The ranges the last look used, and whether they are still all there is.
fn last_watch_ranges() -> Option<(Arc<Vec<(usize, usize)>>, bool)> {
    let g = WATCH_CACHE.lock().unwrap();
    g.as_ref().map(|(k, ranges, _)| (Arc::clone(ranges), *k == watch_key()))
}

/// The write-watched allocations (sorted (base, size)) `ranges` were made in, while they are the
/// last ranges made and still all there is.
fn watch_allocations(ranges: &Arc<Vec<(usize, usize)>>) -> Option<Arc<Vec<(usize, usize)>>> {
    let g = WATCH_CACHE.lock().unwrap();
    g.as_ref().filter(|(k, r, _)| Arc::ptr_eq(r, ranges) && *k == watch_key()).map(|(_, _, a)| Arc::clone(a))
}

#[cfg_attr(not(test), allow(dead_code))]
fn watched_texture_span(src: usize, bytes: u64) -> Option<(usize, usize)> {
    let bytes = usize::try_from(bytes).ok()?;
    if bytes == 0 {
        return None;
    }
    let end = src.checked_add(bytes)?.checked_add(0xFFF)? & !0xFFF;
    Some((src & !0xFFF, end))
}

#[inline(always)]
fn texture_needs_upload(
    cpu_backed: bool,
    pending: bool,
    gpu_written: bool,
    dirty_overlap: impl FnOnce() -> bool,
) -> bool {
    if !cpu_backed {
        return false;
    }
    if pending {
        return true;
    }
    if gpu_written {
        return false;
    }
    dirty_overlap()
}

/// What the watch ranges last made cost, for the write-watch trace (`note_watch_measurement`):
/// the bytes of what is wanted itself (`plan_watch_ranges` with no call budget; 0 when the ranges
/// were made without `measure`) and the bytes watched beyond it (gaps, whole blocks).
static WATCH_PLAN: Mutex<(usize, usize)> = Mutex::new((0, 0));

fn cached_watch_ranges(u: &crate::gpu::uma::Uma, measure: bool) -> Arc<Vec<(usize, usize)>> {
    let key = watch_key();
    {
        let g = WATCH_CACHE.lock().unwrap();
        if let Some((k, ref ranges, _)) = *g {
            if k == key {
                return Arc::clone(ranges);
            }
        }
    }
    // Recompute the watched ranges (textures kept in step + mapped sparse tiles clipped to
    // write-watched regions) only when the set of textures, tiles, or reservations changed.
    let mut regions = u.watch_regions();
    regions.extend(crate::hle::kernelx::graphics_reservations());
    // (by 1 MiB pieces or 16 MiB blocks, not by texture: a title has tens of thousands, and their
    // sources change every submit while it loads; `watch_texture_pieces`)
    let pieces = watch_texture_pieces();
    let report = watch_parts_due();
    let (mut wanted, other_rule, read_by_pages) = {
        let t = TEXTURES.lock().unwrap();
        (t.texture_watch(pieces), report.then(|| t.texture_watch(!pieces)), report.then(|| t.read_by_pages()))
    };
    let textures_bytes = span_bytes(&wanted);
    let (mut others, split) = super::sparse::mapped_ranges_with(report);
    // (where the pages the queue's page mappings show are kept, the pool: by those places, or by
    // the 16 MiB blocks that hold one, `mirrors::exact_places`)
    note_shown_rule();
    let shown = capped_shown_watch(&others);
    let split_line = split.map(|split| watched_split_line(&regions, split, &shown, &read_by_pages.unwrap_or_default()));
    others.extend(shown);
    // (`watch_parts_due`: the ranges without the textures, and with the other rule's textures)
    let parts = other_rule.map(|mut other_rule| {
        let other_rule_bytes = span_bytes(&other_rule);
        let alone = watch_ranges(&regions, others.clone());
        other_rule.extend_from_slice(&others);
        let by_other_rule = watch_ranges(&regions, other_rule);
        (other_rule_bytes, alone, by_other_rule)
    });
    wanted.append(&mut others);
    let exact = measure.then(|| plan_watch_ranges(&regions, wanted.clone(), usize::MAX));
    let computed = watch_ranges(&regions, wanted);
    if let Some((other_rule_bytes, alone, by_other_rule)) = parts {
        let sum = |r: &[(usize, usize)]| r.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n));
        let rule = |pieces: bool| if pieces { "1 MiB pieces of the CPU-backed textures" } else { "16 MiB blocks of every texture" };
        crate::xlog_info!(
            "D3D12.X: watched ranges made {} times so far: {} MB in {} ranges now, the textures by {} ({} MB of them before the clip to the watched memory); by {} (XCL_WATCH_TEXTURE_PIECES={}) {} MB in {} ranges ({} MB of them); the sparse tiles and shown pages alone {} MB in {} ranges",
            WATCH_PARTS.0.load(Ordering::Relaxed),
            sum(&computed) >> 20,
            computed.len(),
            rule(pieces),
            textures_bytes >> 20,
            rule(!pieces),
            if pieces { "0" } else { "1" },
            sum(&by_other_rule) >> 20,
            by_other_rule.len(),
            other_rule_bytes >> 20,
            sum(&alone) >> 20,
            alone.len()
        );
    }
    if let Some(line) = split_line {
        crate::xlog_info!("{line}");
    }
    let wanted_bytes = exact.as_ref().map_or(0, |exact| exact.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n)));
    let scanned_bytes = computed.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n));
    regions.sort_unstable();
    let mut g = WATCH_CACHE.lock().unwrap();
    *WATCH_PLAN.lock().unwrap() = (wanted_bytes, scanned_bytes.saturating_sub(wanted_bytes));
    // (ranges that came out the same stay the same object: `hot_runs` keeps its blocks by it)
    let computed = match g.take() {
        Some((_, old, _)) if *old == computed => old,
        _ => Arc::new(computed),
    };
    *g = Some((key, Arc::clone(&computed), Arc::new(regions)));
    computed
}

/// Logs once which rule the watched ranges take the places of shown pages by
/// (`mirrors::exact_places`, `XCL_WATCH_SHOWN_PLACES`).
fn note_shown_rule() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        crate::xlog_info!(
            "D3D12.X: {}",
            match (crate::hle::kernelx::mirrors::exact_places(), crate::hle::kernelx::mirrors::cpu_views_whole()) {
                (true, false) => "the watched ranges take the places of the pages the queue's page mappings show by those places, 64 KiB each, and the CPU views outside the sparse windows where they lie in the 16 MiB blocks that hold one, as own14 did (XCL_WATCH_CPU_VIEWS=whole: those views whole, as own15; XCL_WATCH_SHOWN_PLACES=0: by the 16 MiB blocks that hold one)",
                (true, true) => "XCL_WATCH_CPU_VIEWS=whole: the watched ranges take the places of the pages the queue's page mappings show by those places, 64 KiB each, and the CPU views outside the sparse windows whole, as own15 (default: those views in the 16 MiB blocks of places only)",
                (false, _) => "XCL_WATCH_SHOWN_PLACES=0: the watched ranges take the places of the pages the queue's page mappings show by the 16 MiB blocks that hold one, as before",
            }
        );
    });
}

/// `XCL_WATCH_SHOWN_CAP=0`: no cap on the shown part of the watched ranges (`capped_shown_watch`).
/// Logged once.
fn shown_cap_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_WATCH_SHOWN_CAP").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_WATCH_SHOWN_CAP={} - {}",
            u8::from(on),
            if on {
                "when the sparse tiles and the shown part of the watched ranges together would cover more than with own14's 16 MiB blocks of places, the ranges take those blocks (logged the first time; 0: no cap)"
            } else {
                "no cap on the shown part of the watched ranges"
            }
        );
        on
    })
}

/// [times `capped_shown_watch` took the 16 MiB blocks, MB of the sparse and shown parts together
/// the last time it looked, MB of the sparse part and own14's blocks together then]
static SHOWN_CAP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The bytes the sorted, disjoint spans `a` and `b` cover together.
fn union_bytes(a: &[(usize, usize)], b: &[(usize, usize)]) -> usize {
    let both = span_bytes(&crate::hle::kernelx::mirrors::intersect_sorted(a, b));
    span_bytes(a).saturating_add(span_bytes(b)).saturating_sub(both)
}

/// The shown part of the watched ranges (`mirrors::shown_watch`), or own14's 16 MiB blocks of
/// places (`mirrors::shown_blocks`) when it and the sparse part `sparse` (`sparse::mapped_ranges`)
/// together would cover more bytes than the sparse part and those blocks together
/// (`XCL_WATCH_SHOWN_CAP`): own15 watched 16,677 MB from the first making for the 294 MB of own14
/// (Prime's e995543 run), ~1.2 µs of write watch per MiB a look. Bytes before the 8 MiB gaps are
/// joined and the clip to the watched memory, both of which keep a smaller set of spans inside a
/// bigger one's. With `XCL_WATCH_SHOWN_PLACES=0` the shown part is those blocks already.
fn capped_shown_watch(sparse: &[(usize, usize)]) -> Vec<(usize, usize)> {
    use crate::hle::kernelx::mirrors;
    let shown = mirrors::shown_watch();
    if !mirrors::exact_places() || !shown_cap_on() {
        return shown;
    }
    let blocks = mirrors::shown_blocks();
    let sparse = if sparse.windows(2).all(|w| w[0] <= w[1]) {
        mirrors::merge_sorted(sparse.iter().copied())
    } else {
        let mut v = sparse.to_vec();
        v.sort_unstable();
        mirrors::merge_sorted(v)
    };
    let shown_merged = mirrors::merge_sorted(shown.iter().copied());
    let with_shown = union_bytes(&sparse, &shown_merged);
    let with_blocks = union_bytes(&sparse, &blocks);
    SHOWN_CAP[1].store((with_shown >> 20) as u64, Ordering::Relaxed);
    SHOWN_CAP[2].store((with_blocks >> 20) as u64, Ordering::Relaxed);
    if with_shown <= with_blocks {
        return shown;
    }
    if SHOWN_CAP[0].fetch_add(1, Ordering::Relaxed) == 0 {
        crate::xlog_info!(
            "D3D12.X: XCL_WATCH_SHOWN_CAP: the sparse tiles and the shown part of the watched ranges would cover {} MB ({} MB of places, {} MB of CPU views outside the sparse windows), more than with own14's 16 MiB blocks of places ({} MB, {} MB of blocks): the ranges take those blocks whenever that happens (logged the first time; the count is in the line on the watched ranges' parts)",
            with_shown >> 20,
            span_bytes(&mirrors::shown_places()) >> 20,
            span_bytes(&mirrors::cpu_views_watched()) >> 20,
            with_blocks >> 20,
            span_bytes(&blocks) >> 20
        );
    }
    blocks
}

/// The line on the sparse and shown parts of the watched ranges (`watch_parts_due`): each part in
/// MB exact (clipped to the watched memory) and as it is watched alone (gaps up to `WATCH_GAP`
/// joined), with the places of shown pages by the other rule too (`mirrors::exact_places`).
/// `read_by_pages`: the sources of the CPU-backed textures in a GPU view (`Table::read_by_pages`),
/// the only ones that take the CPU writes at the places (`mirrors::views_of_written`).
fn watched_split_line(regions: &[(usize, usize)], split: super::sparse::WatchedSplit, shown: &[(usize, usize)], read_by_pages: &[(usize, usize)]) -> String {
    use crate::hle::kernelx::mirrors;
    let exact = mirrors::exact_places();
    let other = if exact { mirrors::shown_blocks() } else { mirrors::shown_places() };
    let mb = |part: &[(usize, usize)]| {
        let sum = |r: &[(usize, usize)]| r.iter().fold(0usize, |bytes, &(_, n)| bytes.saturating_add(n)) >> 20;
        format!("{}/{}", sum(&plan_watch_ranges(regions, part.to_vec(), usize::MAX)), sum(&watch_ranges(regions, part.to_vec())))
    };
    let rule = |exact: bool| if exact { "64 KiB places" } else { "16 MiB blocks" };
    let mut all = split.own.clone();
    all.extend_from_slice(&split.sources);
    all.extend_from_slice(shown);
    format!(
        "D3D12.X: watched ranges' sparse and shown parts (MB exact/as watched alone, gaps up to {} MiB joined): the windows' own tiles {} ({} MB of them listed with no video memory, {} MB with video memory and every CPU page a hole), the CPU tiles GPU views show {}, the places of shown pages by {} {} (with the CPU views outside the sparse windows, {} MB whole, {} MB of them in the 16 MiB blocks of places, XCL_WATCH_CPU_VIEWS={}; by {}, XCL_WATCH_SHOWN_PLACES={}: {}; the places of the pages under the CPU-backed textures read through them ({} MB in {} spans) alone: {}); together {}; sparse and shown parts {} MB against {} MB with own14's 16 MiB blocks of places (before the gaps are joined and the clip), the cap (XCL_WATCH_SHOWN_CAP={}) took those blocks {} times so far",
        WATCH_GAP >> 20,
        mb(&split.own),
        split.lazy >> 20,
        split.all_holes >> 20,
        mb(&split.sources),
        rule(exact),
        mb(shown),
        span_bytes(&mirrors::cpu_views_outside_sparse()) >> 20,
        span_bytes(&mirrors::cpu_views_in_blocks()) >> 20,
        if mirrors::cpu_views_whole() { "whole" } else { "blocks" },
        rule(!exact),
        if exact { "0" } else { "1" },
        mb(&other),
        span_bytes(read_by_pages) >> 20,
        read_by_pages.len(),
        mb(&mirrors::places_in(read_by_pages)),
        mb(&all),
        SHOWN_CAP[1].load(Ordering::Relaxed),
        SHOWN_CAP[2].load(Ordering::Relaxed),
        u8::from(shown_cap_on()),
        SHOWN_CAP[0].load(Ordering::Relaxed)
    )
}

/// The ranges made (`cached_watch_ranges`) so far, and when the line on what they are made of was
/// last logged (`now_us`).
static WATCH_PARTS: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));

/// How many times the watched ranges were made so far (`cached_watch_ranges`; `XCL_ACTIVITY`).
fn watch_ranges_made() -> u64 {
    WATCH_PARTS.0.load(Ordering::Relaxed)
}

/// Whether the ranges made now log what they are made of (`cached_watch_ranges`): the 1st, 2nd,
/// 4th, ... time, and at most every 30 s between.
fn watch_parts_due() -> bool {
    let n = WATCH_PARTS.0.fetch_add(1, Ordering::Relaxed) + 1;
    let now = now_us();
    let last = WATCH_PARTS.1.load(Ordering::Relaxed);
    let due = n.is_power_of_two() || now.saturating_sub(last) >= 30_000_000;
    due && WATCH_PARTS.1.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok()
}

/// The bytes of sorted, disjoint (start, end) spans.
fn span_bytes(spans: &[(usize, usize)]) -> usize {
    spans.iter().fold(0usize, |bytes, &(a, b)| bytes.saturating_add(b.saturating_sub(a)))
}

/// Blocks of `1 << shift` bytes (their numbers, ascending) as sorted, disjoint (start, end) spans,
/// neighbours joined.
fn join_blocks(blocks: impl IntoIterator<Item = usize>, shift: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for b in blocks {
        let (start, end) = (b << shift, (b + 1) << shift);
        match out.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => out.push((start, end)),
        }
    }
    out
}

/// Run `f` as XCL's own GPU work: ExecuteCommandLists inside it does not refresh.
pub(super) fn own_work<R>(f: impl FnOnce() -> R) -> R {
    let was = BUSY.with(|b| b.replace(true));
    let r = f();
    BUSY.with(|b| b.set(was));
    r
}

/// Whether the current thread is inside XCL's own internal GPU setup/upload/readback work.
pub(super) fn is_own_work() -> bool {
    BUSY.with(|b| b.get())
}

/// Before the title's GPU work: textures whose memory the CPU wrote since the last look are
/// uploaded again.
pub(super) unsafe fn refresh(queue: *mut c_void) -> super::sparse::PreparationOutcome {
    // the uploads' own ExecuteCommandLists come back here
    if BUSY.with(|b| b.get()) {
        return super::sparse::PreparationOutcome::Ready;
    }
    let measure = super::memory_report::enabled();
    let wait_t0 = measure.then(std::time::Instant::now);
    let _refresh = REFRESH.lock().unwrap();
    let active_t0 = measure.then(std::time::Instant::now);
    let mut look = measure.then(super::sparse::LookSample::default);
    let outcome = own_work(|| refresh_once(queue, true, look.as_mut()));
    if let (Some(wait_t0), Some(active_t0), Some(look)) = (wait_t0, active_t0, look) {
        super::sparse::note_look_sample(look, active_t0.elapsed(), active_t0.duration_since(wait_t0));
    }
    outcome
}

/// microseconds since the first call, never 0
fn now_us() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// `(began_us, frame)` of the last look for CPU writes (`began_us == 0`: none yet; `frame` is
/// `present::activity().0` when the look began so every new frame takes at least one fresh look).
static LAST_LOOK: Mutex<(u64, u64)> = Mutex::new((0, u64::MAX));
/// title list -> when the title closed it (`now_us`)
static CLOSED: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);

fn last_look() -> (u64, u64) {
    *LAST_LOOK.lock().unwrap()
}

fn advance_look(state: &mut (u64, u64), began: u64, frame: u64) {
    if state.0 == 0 || frame > state.1 {
        state.0 = began;
        state.1 = frame;
    } else if frame == state.1 {
        state.0 = state.0.max(began);
    }
}

/// Record that a write-watch look began at `began` (`now_us`) during `frame`.
/// Monotonic in `(frame, began)` so an older `XCL_LOOK_AHEAD` round never rewinds a newer frame.
fn note_look_began(began: u64, frame: u64) {
    let mut g = LAST_LOOK.lock().unwrap();
    advance_look(&mut g, began, frame);
}

/// The title closed `list` (its own pointer): what the list's GPU work reads was written by now.
pub(super) fn note_list_closed(list: usize) {
    CLOSED.lock().unwrap().get_or_insert_with(Default::default).insert(list, now_us());
    if look_gen() == LookGen::Close {
        kick_round();
    }
}

/// The title submitted `lists`: their close times are forgotten, so a list executed again without
/// a new Close (a reused list whose memory the title rewrites between executions) is not taken for
/// one whose writes came before its Close.
fn note_lists_submitted(lists: &[*mut c_void]) {
    let mut g = CLOSED.lock().unwrap();
    if let Some(m) = g.as_mut() {
        for &l in lists {
            m.remove(&(l as usize));
        }
    }
}

/// `XCL_LOOK_GEN`: which completed look a submit may use instead of a look of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LookGen {
    /// `0`: every submit looks (unless `XCL_LOOK_SKIP=1`), as before
    Off,
    /// the default: a look that began after this submit's ExecuteCommandLists was called (another
    /// queue's submit, or a round of the look thread, while this one waited for `REFRESH`) took
    /// every page written before the call, which is today's rule exactly
    Entry,
    /// `close` (opt-in, a weaker rule): also a look that began, in the current frame, after the
    /// submit's lists were all closed (`XCL_LOOK_SKIP`), with a thread that starts a round when a
    /// list closes and a submit that waits for a round in flight that began after its lists closed
    Close,
}

fn parse_look_gen(v: Option<&str>) -> LookGen {
    match v.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0") => LookGen::Off,
        Some("close") => LookGen::Close,
        _ => LookGen::Entry,
    }
}

fn look_gen() -> LookGen {
    static GEN: std::sync::OnceLock<LookGen> = std::sync::OnceLock::new();
    *GEN.get_or_init(|| parse_look_gen(std::env::var("XCL_LOOK_GEN").ok().as_deref()))
}

/// Whether a completed look that began at `began` took every page written before a submit that
/// called ExecuteCommandLists at `entered` (all `now_us`): it began strictly later (equal times do
/// not order the two), and the walk has made no block hot since it began (the look did not take
/// such a block; a look of the submit's own would).
fn look_since_entry_in(entered: u64, began: u64, walk_found: u64) -> bool {
    began != 0 && began > entered && walk_found < began
}

/// `(began_us, frame)` of the look thread's round in flight (only one that will stand for a look:
/// its ranges were all there was when it began)
static ROUND: Mutex<Option<(u64, u64)>> = Mutex::new(None);
static ROUND_DONE: std::sync::Condvar = std::sync::Condvar::new();
/// a list closed since the look thread's last round began (`XCL_LOOK_GEN=close`)
static KICK: Mutex<bool> = Mutex::new(false);
static KICKED: std::sync::Condvar = std::sync::Condvar::new();

fn kick_round() {
    *KICK.lock().unwrap_or_else(|e| e.into_inner()) = true;
    KICKED.notify_one();
}

/// Wait up to `timeout` for `kick_round`: whether it came (and it is taken).
fn wait_kick(timeout: std::time::Duration) -> bool {
    let g = KICK.lock().unwrap_or_else(|e| e.into_inner());
    let (mut g, _) = KICKED.wait_timeout_while(g, timeout, |k| !*k).unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *g, false)
}

/// Ends the round published by `round_began` when dropped (after `note_look_began`, so a submit that
/// waited finds the round's look).
struct RoundInFlight;

impl Drop for RoundInFlight {
    fn drop(&mut self) {
        *ROUND.lock().unwrap_or_else(|e| e.into_inner()) = None;
        ROUND_DONE.notify_all();
    }
}

fn round_began(began: u64, frame: u64) -> RoundInFlight {
    *ROUND.lock().unwrap_or_else(|e| e.into_inner()) = Some((began, frame));
    RoundInFlight
}

fn round_in_flight() -> Option<(u64, u64)> {
    *ROUND.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the round in flight `round`, once done, would let a submit go without a look under
/// `XCL_LOOK_GEN=close`: it began in `current_frame`, after the youngest of its lists closed
/// (`youngest`; None: one was not seen closing), and the walk made no block hot since it began.
fn round_covers_in(youngest: Option<u64>, round: Option<(u64, u64)>, current_frame: u64, walk_found: u64) -> bool {
    match (youngest, round) {
        (Some(closed), Some((began, frame))) => closed < began && frame == current_frame && walk_found < began,
        _ => false,
    }
}

/// Wait up to `timeout` until the round that began at `began` is done.
fn wait_round_end(began: u64, timeout: std::time::Duration) {
    let g = ROUND.lock().unwrap_or_else(|e| e.into_inner());
    let _ = ROUND_DONE.wait_timeout_while(g, timeout, |r| r.is_some_and(|(b, _)| b == began));
}

/// Clear any recorded close time for `list` (reset, reopened via `KickoffX`, or released) so a
/// reopened or pointer-reused list never retains a stale `t < LOOK_BEGAN` timestamp.
pub(super) fn forget_list_closed(list: usize) {
    let mut g = CLOSED.lock().unwrap();
    if let Some(m) = g.as_mut() {
        if !m.is_empty() {
            m.remove(&list);
        }
    }
}

#[cfg(test)]
pub(super) fn is_list_closed_for_test(list: usize) -> bool {
    CLOSED.lock().unwrap().as_ref().is_some_and(|m| m.contains_key(&list))
}

/// `XCL_LOOK_SKIP=1`: a submit in the same frame as the last look whose lists were all closed
/// before that look began goes without a look of its own (that look took what the lists read).
/// Every new frame still guarantees at least one fresh look. Off unless set (or `XCL_LOOK_GEN=close`):
/// a title may write what a closed list reads until it submits the list.
fn look_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LOOK_SKIP").is_ok_and(|v| v.trim() == "1")) || look_gen() == LookGen::Close
}

/// when the walk last made a block hot (`now_us`): no look before that took the block
static WALK_FOUND: AtomicU64 = AtomicU64::new(0);

fn closed_before_last_look_in(lists: &[*mut c_void], began: u64, look_frame: u64, current_frame: u64, walk_found: u64) -> bool {
    if began == 0 || lists.is_empty() {
        return false;
    }
    // Every new frame guarantees at least one fresh write-watch look.
    if look_frame != current_frame {
        return false;
    }
    // (a block the walk found written since: the look that began then did not take it)
    if walk_found >= began {
        return false;
    }
    let g = CLOSED.lock().unwrap();
    let Some(m) = g.as_ref() else { return false };
    lists.iter().all(|&l| m.get(&(l as usize)).is_some_and(|&t| t < began))
}

fn closed_before_last_look(lists: &[*mut c_void]) -> bool {
    let (began, look_frame) = last_look();
    let current_frame = super::present::activity().0;
    let walk_found = WALK_FOUND.load(Ordering::Acquire);
    closed_before_last_look_in(lists, began, look_frame, current_frame, walk_found)
}

#[inline]
fn should_look(all_closed_before_last_look: bool, skip_enabled: bool, presenting: bool) -> bool {
    !(all_closed_before_last_look && skip_enabled) && !presenting
}

/// When the youngest of `lists` was closed (None: one was not seen closing).
fn youngest_closed(lists: &[*mut c_void]) -> Option<u64> {
    let g = CLOSED.lock().unwrap();
    let m = g.as_ref()?;
    lists.iter().map(|&l| m.get(&(l as usize)).copied()).try_fold(0, |a, t| Some(t?.max(a)))
}

thread_local! {
    /// diagnostic: how long ago the youngest list of this thread's submit was closed (µs)
    static CLOSED_AGO: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// `refresh` before the title's ExecuteCommandLists of `lists` (its own pointers).
pub(super) unsafe fn refresh_for(queue: *mut c_void, lists: &[*mut c_void]) -> super::sparse::PreparationOutcome {
    if BUSY.with(|b| b.get()) {
        return super::sparse::PreparationOutcome::Ready;
    }
    let measure = super::memory_report::enabled();
    if super::look_stats::deep() {
        crate::hle::vm_stats::mark_submitter();
    }
    // (every write the title made before this ExecuteCommandLists was made before now)
    let entered = now_us();
    let t0 = std::time::Instant::now();
    let _refresh = REFRESH.lock().unwrap();
    let locked = std::time::Instant::now();
    super::submit_cost::lock_wait(locked.duration_since(t0));
    // with the lock: the look before this one is done, and its uploads are submitted
    let mut old = closed_before_last_look(lists);
    let gen = look_gen();
    // (`XCL_LOOK_GEN=close`: a round of the look thread that began after the lists closed is in
    // flight – wait for it rather than look again; whether it stands is asked again after)
    let mut waited = false;
    // (read before `note_lists_submitted` forgets the close times: also `XCL_LOOK_STATS`'s split)
    let youngest = (gen == LookGen::Close || super::look_stats::on()).then(|| youngest_closed(lists)).flatten();
    if !old && gen == LookGen::Close {
        let round = round_in_flight();
        if round_covers_in(youngest, round, super::present::activity().0, WALK_FOUND.load(Ordering::Acquire)) {
            wait_round_end(round.map_or(0, |r| r.0), std::time::Duration::from_millis(250));
            old = closed_before_last_look(lists);
            waited = true;
        }
    }
    // (a look that began after the call, done while this submit waited for the lock: today's rule)
    let shared = !(old && look_skip()) && gen != LookGen::Off && look_since_entry_in(entered, last_look().0, WALK_FOUND.load(Ordering::Acquire));
    note_lists_submitted(lists);
    static N: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    let n = N[0].fetch_add(1, Ordering::Relaxed) + 1;
    let k = N[1].fetch_add(old as u64, Ordering::Relaxed) + old as u64;
    let s = N[2].fetch_add(shared as u64, Ordering::Relaxed) + shared as u64;
    let w = N[3].fetch_add(waited as u64, Ordering::Relaxed) + waited as u64;
    if n % 1024 == 0 {
        crate::xlog_info!(
            "D3D12.X: {k} of {n} ExecuteCommandLists so far had all their lists closed before the last look for CPU writes began ({}); {s} used a look that began after they were called (XCL_LOOK_GEN={gen:?}), {w} waited for the look thread's round",
            if look_skip() { "their looks were left out" } else { "XCL_LOOK_SKIP=1 leaves their looks out" }
        );
    }
    let t1 = std::time::Instant::now();
    // (XCL's copy of the frame to its window reads no memory of the title)
    let look = !shared && should_look(old, look_skip(), super::present::presenting());
    if look && super::look_stats::on() {
        CLOSED_AGO.with(|c| c.set(youngest.map(|t| now_us().saturating_sub(t))));
    }
    let mut sample = measure.then(super::sparse::LookSample::default);
    // (`XCL_ACTIVITY`: what the submit did with the lock before its refresh: the close times, a
    // round of the look thread waited for)
    if let Some(sample) = sample.as_mut() {
        sample.add_time(super::sparse::LP_ENTRY_US, locked.elapsed());
    }
    let outcome = own_work(|| refresh_once(queue, look, sample.as_mut()));
    super::submit_cost::refresh(t1.elapsed());
    if let Some(sample) = sample {
        super::sparse::note_look_sample(sample, locked.elapsed(), locked.duration_since(t0));
    }
    outcome
}

/// what a look's write-watch calls took, for the write-watch trace (`note_watch_measurement`)
#[derive(Default)]
struct WatchMeasurement {
    calls: u64,
    elapsed_ns: u64,
    /// the addresses the calls asked for (`watch_call_len`)
    asked: u64,
}

/// How many addresses the first write-watch call over a range asks for (`XCL_WATCH_SMALL_CALLS`,
/// 512 – one 4 KiB page of them – unless given; 0: every call asks for as many as its buffer holds,
/// 16384 in a look and 8192 in the walk, as before). Fewer for a range of fewer pages; only a call
/// that filled what it asked for goes on, with the whole buffer (never more than the pages left).
/// Measured: with the system paging (a retail title: 56 of 73 GB committed on 32 GB of RAM) a call
/// that found no page took 230-350 µs while it loaded (88 µs in its world) however little it covered,
/// ~100 times a quiet machine's ~3 µs, and such calls were 91-94 % of a look's time while it loaded;
/// a look's cost went with its calls, not with the bytes
/// they covered. Hypothesis, not measured: Windows gathers the addresses while it holds the
/// process's working-set lock, where the caller's buffer cannot be touched, so it takes memory of
/// its own (or locks the caller's pages) sized to the count asked for – 128 KiB at 16384 – and that
/// costs most when memory is short. The ignored `benchmark_write_watch_call_sizes` checks it.
fn first_watch_call_len() -> usize {
    static LEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LEN.get_or_init(|| std::env::var("XCL_WATCH_SMALL_CALLS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512))
}

/// How many addresses a write-watch call over `[at, end)` asks for, with a buffer of `buf_len`
/// (`first`: the first call over its range; `first_len`: `first_watch_call_len`, 0 for the whole
/// buffer every call).
fn watch_call_len(buf_len: usize, at: usize, end: usize, first: bool, first_len: usize) -> usize {
    if first_len == 0 {
        return buf_len;
    }
    let pages = end.saturating_sub(at & !0xFFF).div_ceil(0x1000).max(1);
    let len = if first { buf_len.min(first_len) } else { buf_len };
    len.min(pages)
}

/// The pages of `[base, base + size)` written since the last look, added to `dirty` and reset
/// (`page`: their size). A full `buf` goes on after the last page it reported: starting again at
/// `base` walked the pages already reset each time (4 GiB with every page written: 105 ms a
/// look, 47 ms going on).
unsafe fn take_written(
    base: usize,
    size: usize,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) -> bool {
    let Some(end) = base.checked_add(size) else { return false };
    let mut at = base;
    // (`XCL_LOOK_STATS=2`: each call timed, for the look split)
    let split = super::look_stats::deep();
    // (`XCL_WATCH_TRAP=1`: the calls that find nothing measure `watch_trap::cut_least`)
    let fit = super::watch_trap::fits_cut();
    let first_len = first_watch_call_len();
    while at < end {
        let asked = watch_call_len(buf.len(), at, end, at == base, first_len);
        let mut n = asked;
        let t = (split || fit || measurement.is_some()).then(std::time::Instant::now);
        let failed = GetWriteWatch(WRITE_WATCH_FLAG_RESET, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, page) != 0;
        if let Some(t) = t {
            let took = t.elapsed();
            if fit && !failed && n == 0 {
                super::watch_trap::note_clean_call(took, end - at);
            }
            if split {
                super::look_stats::watch_call(took, end - at, if failed { 0 } else { n });
            }
            if let Some(m) = measurement.as_mut() {
                m.calls += 1;
                m.elapsed_ns = m.elapsed_ns.saturating_add(took.as_nanos().min(u64::MAX as u128) as u64);
                m.asked += asked as u64;
            }
        }
        if failed {
            return false;
        }
        dirty.extend(buf[..n].iter().map(|&p| p as usize));
        if n == 0 || n < asked {
            break;
        }
        let Some(next) = (buf[n - 1] as usize).checked_add(*page as usize) else { return false };
        at = next;
    }
    true
}

fn note_watch_measurement(ranges: &[(usize, usize)], measurement: &WatchMeasurement) {
    static TOTALS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    let (wanted_bytes, excess_bytes) = *WATCH_PLAN.lock().unwrap();
    let values = [
        1,
        wanted_bytes as u64,
        excess_bytes as u64,
        ranges.len() as u64,
        measurement.calls,
        measurement.elapsed_ns,
        measurement.asked,
    ];
    let mut totals = [0u64; 7];
    for (i, value) in values.into_iter().enumerate() {
        totals[i] = TOTALS[i].fetch_add(value, Ordering::Relaxed).saturating_add(value);
    }
    if totals[0].is_power_of_two() {
        crate::xlog_info!(
            "write-watch trace: {} looks, {} MB wanted + {} MB gaps, {} planned / {} actual calls asking for {} addresses each on average, {} us in GetWriteWatch",
            totals[0], totals[1] >> 20, totals[2] >> 20, totals[3], totals[4], totals[6] / totals[4].max(1), totals[5] / 1000
        );
    }
}

/// `XCL_WATCH_HOT=0`: every look before a submit walks all the watched memory, as before.
/// Otherwise a look takes the blocks (`hot_block`) written in the last few seconds only, and a thread of
/// its own walks the rest in small steps and makes a block hot when it finds a written page there
/// (within ~10 ms; its pages stay reported until a look takes them). A look over 8 GiB of
/// committed memory took 4.3-4.9 ms however few pages were written, on one thread or split over
/// sixteen (measured, Windows 11 26300); 64 looks of 2 MiB took 0.2 ms. A retail title's world
/// made ~66 submits a frame on one thread, each behind a 7 ms look over ~11 GiB.
fn hot_looks() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_HOT").map_or(true, |v| v.trim() != "0"))
}

/// the size of a hot block (`XCL_WATCH_HOT_KB`, 2048 unless given; a power of two from 64 to
/// 2048): a look covers each hot block whole, and a write-watch call costs about 1.2 µs per MiB of
/// written-to memory it covers (measured, Windows 11 26300: 64 MiB 77 µs, 512 MiB 610 µs; 64 MiB
/// nothing was written to 42 µs), so smaller blocks cover fewer bytes a look for more of them
fn hot_block() -> usize {
    static KB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *KB.get_or_init(|| {
        std::env::var("XCL_WATCH_HOT_KB").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v.is_power_of_two() && (64..=2048).contains(&v)).unwrap_or(2048)
    }) << 10
}
/// the gap up to which hot blocks go into one write-watch call (`XCL_WATCH_GAP_MB`, 64 unless
/// given): a call waits for the process's memory lock, which is busy while the title loads, and
/// costs more than walking some megabytes of pages
fn hot_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("XCL_WATCH_GAP_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64) << 20)
}
/// the most of a look's run that may lie between two watch ranges (`XCL_WATCH_XGAP_MB`, 8 unless
/// given; 64, the gap: as before): such pages are outside every range and nobody uses their write
/// watch (`merge_across_ranges`), but a look resets each written one (~0.5 µs) and walks the rest
/// (~1.2 µs per MiB). A run across ranges is cut at a longer stretch between them (`split_across`);
/// what it covers inside the ranges stays covered. `watch_ranges` joins ranges up to `WATCH_GAP`
/// (8 MiB) apart, so with 8 no stretch between two ranges is bridged.
fn hot_xgap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("XCL_WATCH_XGAP_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8) << 20)
}
/// a block nothing was written to for this long is left to the walk again (`XCL_WATCH_HOT_MS`,
/// 1500 unless given), unless fewer than `hot_presents` presents went by since (`HotClock::hot`)
fn hot_for() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("XCL_WATCH_HOT_MS").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v >= 20).unwrap_or(1500)))
}

/// `XCL_WATCH_HOT_PRESENTS` (4 unless given; 0: by the wall clock only, as before): a block also
/// stays hot while fewer than this many presents went by since a page of it was found written, for
/// up to `HOT_PRESENTS_CAP`. A retail title's world ran at 0.82-0.91 fps (frames of 1.1-1.2 s):
/// a block written once a frame cooled out of the looks after any frame over 1.5 s, and a ring
/// written one frame in two or three (rewritten every 2.2-3.3 s) cooled between its writes every
/// time; the 64 MiB gap between hot blocks covered such blocks by chance only.
fn hot_presents() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_WATCH_HOT_PRESENTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4))
}

/// the longest a block stays hot by the present count alone (a title that stops presenting while
/// it loads would keep every block it wrote hot otherwise)
const HOT_PRESENTS_CAP: std::time::Duration = std::time::Duration::from_secs(10);

/// When a look, the walk or a commit last found a block written: the time and the presents by then
/// (`present::activity`).
#[derive(Clone, Copy, Debug, PartialEq)]
struct HotStamp {
    at: std::time::Instant,
    presents: u64,
}

/// Whether a block found written `age` and `presents_ago` presents ago is still hot: younger than
/// `keep`, or fewer than `presents` presents old and younger than `HOT_PRESENTS_CAP` (`presents` 0:
/// by `keep` only).
fn still_hot(age: std::time::Duration, presents_ago: u64, keep: std::time::Duration, presents: u64) -> bool {
    age < keep || (presents_ago < presents && age < HOT_PRESENTS_CAP)
}

/// "Now" for the tests whether a block cooled: the hot runs, the walk's, `all_hot`'s and
/// `mark_hot`'s all use this rule. (The present count is an atomic: no lock is taken.)
#[derive(Clone, Copy)]
struct HotClock {
    now: std::time::Instant,
    presents: u64,
    keep: std::time::Duration,
    frames: u64,
}

impl HotClock {
    fn at(now: std::time::Instant) -> Self {
        Self { now, presents: super::present::activity().0, keep: hot_for(), frames: hot_presents() }
    }
    fn now() -> Self {
        Self::at(std::time::Instant::now())
    }
    /// the stamp of a block found written now
    fn stamp(&self) -> HotStamp {
        HotStamp { at: self.now, presents: self.presents }
    }
    fn hot(&self, s: &HotStamp) -> bool {
        still_hot(self.now.saturating_duration_since(s.at), self.presents.saturating_sub(s.presents), self.keep, self.frames)
    }
    /// Whether the walk, finding a written page in a block stamped `s`, stamps it again and counts
    /// it made hot (`WALK_FOUND`, which makes the next submit look): once it is older than `keep`,
    /// as before, whether or not the present count keeps it hot. Stamped again only once it cooled
    /// (`!hot`), a block the present count alone keeps hot would keep its old stamp, and a few quick
    /// presents could cool it before a look took the page the walk found, sooner than before.
    fn walk_restamps(&self, s: &HotStamp) -> bool {
        self.now.saturating_duration_since(s.at) >= self.keep
    }
    /// When a block stamped `s` that is no longer hot cooled, for the look diagnostic
    /// (`XCL_LOOK_STATS=2`): `keep` after its stamp by the wall clock alone; with the present count
    /// the moment its last counted present went by is not kept, so now, but no earlier than `keep`
    /// and no later than `HOT_PRESENTS_CAP` after the stamp (a look drops a cooled block, so now is
    /// at most one look late).
    fn cooled_at(&self, s: &HotStamp) -> std::time::Instant {
        if self.frames == 0 {
            return s.at + self.keep;
        }
        self.now.min(s.at + HOT_PRESENTS_CAP).max(s.at + self.keep)
    }
    /// hot by the present count only (`XCL_LOOK_STATS=2`)
    fn hot_by_presents_only(&self, s: &HotStamp) -> bool {
        self.now.saturating_duration_since(s.at) >= self.keep && self.hot(s)
    }
}

#[derive(Default)]
struct HotBlocks {
    /// block -> when a look or the walk last found a written page in it
    hot: BTreeMap<usize, HotStamp>,
    /// the ranges `known` was made for
    ranges: Option<Arc<Vec<(usize, usize)>>>,
    /// the blocks of those ranges (a block new to the ranges starts hot)
    known: std::collections::HashSet<usize>,
}

/// Lock order: `HOT` is a leaf: nothing is locked while it is held (the present count `HotClock`
/// reads is an atomic, `hot_runs` asks `WATCH_CACHE` before it and lets it go), so it may be taken
/// under any lock. It is: under `ONE_LOOK` (`take_hot`'s `hot_runs` and `keep_hot`), under sparse
/// `STATE` and the locks before it (`mark_hot` where a sparse state is set up), under none
/// (`all_hot` from `upload_all`, the look-ahead's `hot_runs` and `keep_hot`, the walk once
/// `WALK_RANGES` is let go). The look diagnostic's lock (`look_miss`, `XCL_LOOK_STATS=2`) is a leaf
/// too, taken only after `HOT` is let go.
static HOT: Mutex<Option<HotBlocks>> = Mutex::new(None);
/// the ranges of the last look, for the walk
static WALK_RANGES: Mutex<Option<Arc<Vec<(usize, usize)>>>> = Mutex::new(None);
/// a look is at its write-watch calls: the walk stays out of the way (the kernel does one such
/// call at a time; with the walk going all the time, a look of 45 calls waited behind it for
/// ~1.3 ms in all); how many are, as a look and `written_pages` on another thread may overlap
static LOOKING: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Whether a look is at its write-watch calls now (`LOOKING`): the memory census waits a little.
pub(super) fn looking() -> bool {
    LOOKING.load(std::sync::atomic::Ordering::Relaxed) != 0
}

/// the walk is parked until a look's write-watch calls end (`wait_for_looks`), and the lock and
/// condition variable it waits on
static WALK_PARKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LOOK_DONE_LOCK: Mutex<()> = Mutex::new(());
static LOOK_DONE: std::sync::Condvar = std::sync::Condvar::new();

/// A look begins its write-watch calls (`end_looking` when they are done).
fn begin_looking() {
    LOOKING.fetch_add(1, Ordering::SeqCst);
}

/// A look is done with its write-watch calls, and a walk parked for the last of them goes on. (A
/// flag put back to what it was before the look stayed set when a look on another thread ended
/// inside this one, and the walk waited until the next look ended.)
fn end_looking() {
    // (SeqCst with `wait_for_looks`: either the walk sees the look ended, or this sees it parked
    // and takes the lock, which it gets only once the walk is waiting)
    if LOOKING.fetch_sub(1, Ordering::SeqCst) == 1 && WALK_PARKED.load(Ordering::SeqCst) {
        let _g = LOOK_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        LOOK_DONE.notify_all();
    }
}

/// The walk waits while a look is at its write-watch calls, parked until the look ends
/// (`end_looking`; it spun on `yield_now` before, a core taken from the title's threads and the
/// shader compilers for as long as the look took).
fn wait_for_looks() {
    if LOOKING.load(Ordering::SeqCst) == 0 {
        return;
    }
    let mut g = LOOK_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    WALK_PARKED.store(true, Ordering::SeqCst);
    while LOOKING.load(Ordering::SeqCst) != 0 {
        // (the time out only bounds a wake-up missed against all of the above)
        g = LOOK_DONE.wait_timeout(g, std::time::Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
    }
    WALK_PARKED.store(false, Ordering::SeqCst);
}

/// `XCL_WATCH_WALK_SKIP_HOT=0`: the walk as before: it covers the hot blocks too (the looks take
/// those anyway) and waits for a look, spinning, only before each 32 MiB step. Otherwise it leaves
/// out the hot blocks of a step (`cold_parts`) and waits, parked, before each of its calls: a look
/// waits for the kernel's one write-watch call at a time, and a walk call that went on into a look
/// held it up for as long as the call took.
fn walk_skip_hot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_WALK_SKIP_HOT").map_or(true, |v| v.trim() != "0"))
}

/// a run of hot blocks inside a step at least this long is left out of the walk's calls (two calls
/// around it); a shorter one is walked through (a call costs about as much as walking 6 MiB of
/// committed pages on a quiet machine, more while the system pages). Hot blocks at either end of a
/// part are always left out: that costs no call.
const WALK_HOT_SPLIT: usize = 8 << 20;

/// The parts of `[lo, hi)` the walk calls over: all of it but the runs of the blocks `hot`
/// (ascending, each `block` long and aligned to it) at its ends, and the ones inside it at least
/// `split` long.
fn cold_parts(lo: usize, hi: usize, hot: impl IntoIterator<Item = usize>, block: usize, split: usize) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let mut from = lo;
    let mut hot = hot.into_iter().peekable();
    while let Some(b) = hot.next() {
        let mut end = b + block;
        while hot.next_if_eq(&end).is_some() {
            end += block;
        }
        let (s, e) = (b.max(lo), end.min(hi));
        if s < e && (s <= from || e >= hi || e - s >= split) {
            if s > from {
                parts.push((from, s));
            }
            from = from.max(e);
        }
    }
    if from < hi {
        parts.push((from, hi));
    }
    parts
}

/// looks, runs they took, bytes they covered, blocks the walk made hot, blocks the looks kept hot
/// by the present count only (`XCL_LOOK_STATS=2`)
static HOT_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `XCL_WATCH_MERGE_ALLOC=0`: a look's runs stop at each watch range, as before. Otherwise hot
/// blocks up to `hot_gap` apart go into one run across the ranges of one write-watched allocation
/// (`watch_ranges` cuts an allocation into ranges `WATCH_GAP` apart, and a write-watch call may
/// cover any part of one allocation, never two). Measured: a look's cost went with its calls, not
/// with the bytes they covered (a retail title's world: 122 calls that found nothing, 88 µs each,
/// of an 18.9 ms look); hot blocks in different ranges of one allocation were a call each. The
/// pages of a gap bridged so are taken like the others: reset, and in the look's dirty pages, which
/// each user filters to what it keeps (sparse tiles, textures, GPU views); nothing else reads their
/// write watch (the walk and `written_pages` keep to the ranges), and memory watched only later is
/// filled whole when it is (a texture registered pending, a sparse block committed zeroed, a GPU
/// view's tile filled from its CPU view). Each such page written costs a page reset, though.
fn merge_across_ranges() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_MERGE_ALLOC").map_or(true, |v| v.trim() != "0")) && !MERGE_FAILED.load(Ordering::Relaxed)
}

/// a run across ranges failed (`retake_by_range`): runs stay inside one range from then on
static MERGE_FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// What `hot_runs` tells the look diagnostic (`look_miss`, `XCL_LOOK_STATS=2`): the blocks it
/// dropped, each with when it cooled, and the hot blocks it made the runs of (ascending).
#[derive(Default)]
struct HotSink {
    cooled: Vec<(usize, std::time::Instant)>,
    hot: Vec<usize>,
}

/// The hot blocks of `ranges` as runs, each inside one range – or, with `allocations` (the sorted
/// write-watched allocations the ranges lie in, `watch_allocations`), inside one allocation – and
/// how many blocks are hot. `sink`: what the diagnostic is told (filled under `HOT`, handed over
/// after it is let go).
fn hot_runs(ranges: &Arc<Vec<(usize, usize)>>, clock: HotClock, sink: Option<&mut HotSink>) -> (Vec<(usize, usize)>, usize) {
    let allocations = if merge_across_ranges() { watch_allocations(ranges) } else { None };
    let mut g = HOT.lock().unwrap();
    let h = g.get_or_insert_with(HotBlocks::default);
    // a block new to the ranges starts hot: memory just mapped is often written and used at once
    if !h.ranges.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
        // (`XCL_LOOK_STATS=2`: how often the ranges change, and what making the set again takes)
        let t = super::look_stats::deep().then(std::time::Instant::now);
        let mut known = std::collections::HashSet::with_capacity(h.known.len());
        for &(base, size) in ranges.iter() {
            let mut b = base & !(hot_block() - 1);
            while b < base + size {
                if !h.known.contains(&b) {
                    h.hot.insert(b, clock.stamp());
                }
                known.insert(b);
                b += hot_block();
            }
        }
        h.known = known;
        h.ranges = Some(Arc::clone(ranges));
        if let Some(t) = t {
            super::look_stats::known_blocks_made(t.elapsed());
        }
    }
    // (`XCL_LOOK_STATS=2`: how many blocks only the present count keeps, and what the look
    // diagnostic is told)
    let deep = super::look_stats::deep();
    let mut by_presents = 0u64;
    match sink {
        Some(s) => {
            h.hot.retain(|&b, st| {
                let hot = clock.hot(st);
                if !hot {
                    s.cooled.push((b, clock.cooled_at(st)));
                } else if deep && clock.hot_by_presents_only(st) {
                    by_presents += 1;
                }
                hot
            });
            s.hot.extend(h.hot.keys().copied());
        }
        None => h.hot.retain(|_, st| {
            let hot = clock.hot(st);
            if deep && hot && clock.hot_by_presents_only(st) {
                by_presents += 1;
            }
            hot
        }),
    }
    if deep {
        HOT_STATS[4].fetch_add(by_presents, Ordering::Relaxed);
    }
    let runs = runs_of_hot(h.hot.keys().copied(), ranges, allocations.as_deref().map(Vec::as_slice), hot_gap());
    let hot_now = h.hot.len();
    drop(g);
    // (a run inside one range, or any with the gap between ranges as wide as the gap: as it was)
    if allocations.is_none() || hot_xgap() >= hot_gap() {
        return (runs, hot_now);
    }
    let split = split_across(&runs, ranges, hot_xgap());
    if super::look_stats::deep() {
        let between = |runs: &[(usize, usize)]| runs.iter().map(|r| r.1).sum::<usize>();
        XGAP_STATS[0].fetch_add((between(&runs) - between(&split)) as u64, Ordering::Relaxed);
        XGAP_STATS[1].fetch_add((split.len() - runs.len()) as u64, Ordering::Relaxed);
    }
    (split, hot_now)
}

/// bytes between the watch ranges the looks left out (`hot_xgap`), runs they made for it
/// (`XCL_LOOK_STATS=2`)
static XGAP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `runs` (sorted, disjoint, each inside one allocation) cut where more than `xgap` of one lies
/// between two of `ranges` (sorted, disjoint): each piece runs from where the run meets the first
/// of its ranges to where it leaves the last one, so every byte of the ranges a run covered is
/// still covered, and only bytes outside every range are left out.
fn split_across(runs: &[(usize, usize)], ranges: &[(usize, usize)], xgap: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(runs.len());
    for &(at, len) in runs {
        let end = at + len;
        let first = ranges.partition_point(|&(base, size)| base + size <= at);
        let mut piece: Option<(usize, usize)> = None;
        for &(base, size) in ranges[first..].iter().take_while(|&&(base, _)| base < end) {
            let (lo, hi) = (base.max(at), (base + size).min(end));
            piece = match piece {
                Some((s, e)) if lo - e <= xgap => Some((s, hi)),
                Some((s, e)) => {
                    out.push((s, e - s));
                    Some((lo, hi))
                }
                None => Some((lo, hi)),
            };
        }
        // (a run meets a range always; one that met none is kept as it was)
        let (s, e) = piece.unwrap_or((at, end));
        out.push((s, e - s));
    }
    out
}

/// The hot blocks `hot` (ascending) clipped to `ranges` (sorted, disjoint), as runs: blocks up to
/// `gap` apart go into one run while they lie in one range, or in one of `allocations` (sorted,
/// disjoint; a range lies inside one of them).
fn runs_of_hot(hot: impl IntoIterator<Item = usize>, ranges: &[(usize, usize)], allocations: Option<&[(usize, usize)]>, gap: usize) -> Vec<(usize, usize)> {
    runs_of_hot_with(hot, ranges, allocations, gap, hot_block())
}

/// `runs_of_hot` with blocks of `block` (the look diagnostic's counterfactual, `look_miss`).
fn runs_of_hot_with(hot: impl IntoIterator<Item = usize>, ranges: &[(usize, usize)], allocations: Option<&[(usize, usize)]>, gap: usize, block: usize) -> Vec<(usize, usize)> {
    let allocation_of = |at: usize| {
        let a = allocations?;
        let i = a.partition_point(|&(base, size)| base + size <= at);
        a.get(i).filter(|&&(base, _)| base <= at).map(|_| i)
    };
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut last_allocation = None;
    for b in hot {
        let mut j = ranges.partition_point(|&(base, size)| base + size <= b);
        while let Some(&(base, size)) = ranges.get(j) {
            if base >= b + block {
                break;
            }
            let (lo, hi) = (b.max(base), (b + block).min(base + size));
            if lo < hi {
                let allocation = allocation_of(base);
                match runs.last_mut() {
                    // one call for hot blocks up to HOT_GAP apart in the same range (or allocation):
                    // a call costs about as much as walking 6 MiB of committed pages
                    Some(last) if (last.0 >= base || allocation.is_some() && allocation == last_allocation) && lo - (last.0 + last.1) <= gap => last.1 = hi - last.0,
                    _ => {
                        runs.push((lo, hi - lo));
                        last_allocation = allocation;
                    }
                }
            }
            j += 1;
        }
    }
    runs
}

/// A run's write-watch call failed: when the run spans more than one range (an allocation
/// boundary inside it that the allocations did not show – not expected), its parts in each range
/// are taken one by one, and when one of those calls works runs stay inside one range from then on
/// (all of them failing too: the memory went away, which is no reason to stop merging). What the
/// failed call took before is in `dirty` already and reset, so nothing is taken twice.
unsafe fn retake_by_range(
    ranges: &[(usize, usize)],
    (base, size): (usize, usize),
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) {
    let end = base + size;
    let first = ranges.partition_point(|&(b, s)| b + s <= base);
    let parts: Vec<(usize, usize)> = ranges[first..].iter().take_while(|&&(b, _)| b < end).map(|&(b, s)| (b.max(base), (b + s).min(end))).collect();
    if parts.len() < 2 {
        return;
    }
    let ranges_n = parts.len();
    let mut took = false;
    for (lo, hi) in parts {
        took |= take_written(lo, hi - lo, buf, dirty, page, measurement.as_deref_mut());
    }
    if took && !MERGE_FAILED.swap(true, Ordering::Relaxed) {
        crate::xlog_warn!("D3D12.X: a write-watch call over {ranges_n} ranges at {base:#x} ({} MB) failed while a call over one of them worked; looks keep to one range from now on", size >> 20);
    }
}

/// The blocks of `pages`, which a look found written, are hot from `now` on.
fn keep_hot(pages: &[usize], now: HotStamp) {
    if pages.is_empty() {
        return;
    }
    if let Some(h) = HOT.lock().unwrap().as_mut() {
        let mut last = usize::MAX;
        for &p in pages {
            let b = p & !(hot_block() - 1);
            if b != last {
                h.hot.insert(b, now);
                last = b;
            }
        }
    }
}

/// The spans the watch trap gave back since the last call (a write fault, a check before XCL
/// writes, a guard, ...) are hot from `now` on: a write after a give-back faults no more, and only
/// the looks of the hot blocks take it. Taken and made hot under `HOT`, so a look or a round that
/// reads the hot blocks after another one took the list finds them there.
fn keep_thawed_hot(now: HotStamp) {
    super::watch_trap::retire_reads();
    let mut g = HOT.lock().unwrap();
    let spans = super::watch_trap::take_thawed();
    if spans.is_empty() {
        return;
    }
    let h = g.get_or_insert_with(HotBlocks::default);
    for (s, e) in spans {
        // (all of each span: with `XCL_WATCH_HOT_KB` under 2048 it holds more than one hot block)
        let mut b = s & !(hot_block() - 1);
        while b < e {
            h.hot.insert(b, now);
            b += hot_block();
        }
    }
}

/// The blocks of `[a, a + n)`, made read-only by the watch trap, leave the hot map: a write there
/// faults and makes them hot again (`keep_thawed_hot`). Not when the span was given back since
/// (asked under `HOT`: a give-back lists the span before its protection is back, and the list is
/// taken under `HOT`), which would leave a writable block out of the looks.
fn forget_hot(a: usize, n: usize) {
    if let Some(h) = HOT.lock().unwrap().as_mut() {
        if !super::watch_trap::still_cold(a) {
            return;
        }
        let lo = a & !(hot_block() - 1);
        let gone: Vec<usize> = h.hot.range(lo..a + n).map(|(&b, _)| b).collect();
        for b in gone {
            h.hot.remove(&b);
        }
    }
}

/// The watch trap gives back its read-only spans outside new watched ranges (`watch_trap::prune`),
/// once per set of ranges.
fn note_trap_ranges(ranges: &Arc<Vec<(usize, usize)>>) {
    static LAST: Mutex<Option<Arc<Vec<(usize, usize)>>>> = Mutex::new(None);
    let mut g = LAST.lock().unwrap();
    if !g.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
        super::watch_trap::prune(ranges);
        *g = Some(Arc::clone(ranges));
    }
}

/// `XCL_LOOK_AHEAD=ms` (off unless given): a thread takes the written pages of the hot blocks every
/// so many milliseconds while the title submits. They are dirty by XCL's account from then on
/// (`AHEAD`): the next submit takes them with what its own look finds, and one whose lists were
/// closed before such a round began needs no look (`XCL_LOOK_SKIP`). A look's time goes up with the
/// pages it takes – each is a page-table entry changed and flushed on every core, ~0.5 µs with the
/// title's threads running – and a retail title's world had ~8,000 a look: 5 ms on the thread that
/// submits.
fn look_ahead() -> Option<std::time::Duration> {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| std::env::var("XCL_LOOK_AHEAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    (ms > 0 && hot_looks()).then(|| std::time::Duration::from_millis(ms))
}

/// pages found ahead of the next submit
static AHEAD: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// one look, or a piece of the thread's, at a time: what the one before was told is in `AHEAD` or in
/// its submit's hands when the next one asks
static ONE_LOOK: Mutex<()> = Mutex::new(());
/// when the last submit came (`now_us`; the thread rests while there are none)
static LAST_SUBMIT: AtomicU64 = AtomicU64::new(0);

/// The written pages of `[at, at + len)` taken into `ahead`: how many.
unsafe fn take_piece(at: usize, len: usize, buf: &mut [*mut c_void], ahead: &Mutex<Vec<usize>>) -> usize {
    let (mut found, mut page) = (Vec::new(), 0x1000u32);
    {
        let _one = ONE_LOOK.lock().unwrap_or_else(|e| e.into_inner());
        begin_looking();
        take_written(at, len, buf, &mut found, &mut page, None);
        end_looking();
        ahead.lock().unwrap().extend_from_slice(&found);
    }
    keep_hot(&found, HotClock::now().stamp());
    found.len()
}

/// The written pages of all hot blocks, in pieces (a submit's look waits for one at most).
unsafe fn take_round(buf: &mut [*mut c_void]) -> usize {
    const PIECE: usize = 64 << 20;
    // (frame before `began`: guarantees `began` is never earlier than `frame`'s start,
    // and both precede asking for ranges so memory new after that is not in the round)
    let frame = super::present::activity().0;
    let began = now_us();
    let Some((ranges, all)) = last_watch_ranges() else { return 0 };
    // (a submit may wait for the round only when it will stand for a look; dropped after
    // `note_look_began`)
    let _in_flight = all.then(|| round_began(began, frame));
    let mut n = 0;
    let mut sink = super::look_stats::deep().then(HotSink::default);
    let trap = super::watch_trap::on();
    if trap {
        // (spans the trap gave back up to now: hot before the round reads the hot blocks, as for a
        // submit's look, which this round may stand for)
        keep_thawed_hot(HotClock::now().stamp());
    }
    let mut runs = hot_runs(&ranges, HotClock::now(), sink.as_mut()).0;
    if trap {
        runs = super::watch_trap::cut(&runs, super::watch_trap::cut_least()).0;
    }
    for (base, size) in runs {
        for at in (base..base + size).step_by(PIECE) {
            n += take_piece(at, PIECE.min(base + size - at), buf, &AHEAD);
        }
    }
    if let Some(s) = sink {
        super::look_miss::cooled(&s.cooled);
    }
    // (memory new since the last look: that one's ranges are made again by the next submit's, and
    // it does not stand for this round)
    if all {
        note_look_began(began, frame);
    }
    n
}

fn start_look_ahead() {
    let pause = look_ahead();
    // (`XCL_LOOK_GEN=close`: a round starts when a list closes, right after the one in flight)
    let kicked = look_gen() == LookGen::Close && hot_looks();
    if pause.is_none() && !kicked {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        match pause {
            Some(pause) => crate::xlog_info!("D3D12.X: XCL_LOOK_AHEAD: a thread takes the written pages every {} ms between the submits", pause.as_millis()),
            None => crate::xlog_info!("D3D12.X: XCL_LOOK_GEN=close: a thread takes the written pages when a list closes; a submit whose lists closed before a round began uses that round"),
        }
        let _ = std::thread::Builder::new().name("xcl-look-ahead".into()).spawn(move || {
            let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); 16384];
            let (mut rounds, mut pages, mut us, mut longest) = (0u64, 0u64, 0u64, 0u64);
            loop {
                let woken = if kicked {
                    wait_kick(pause.unwrap_or(std::time::Duration::from_secs(1)))
                } else {
                    std::thread::sleep(pause.unwrap_or_default());
                    false
                };
                if !woken && (pause.is_none() || now_us().saturating_sub(LAST_SUBMIT.load(Ordering::Relaxed)) > 200_000) {
                    continue;
                }
                let t = std::time::Instant::now();
                let n = unsafe { take_round(&mut buf) };
                let took = t.elapsed().as_micros() as u64;
                (rounds, pages, us, longest) = (rounds + 1, pages + n as u64, us + took, longest.max(took));
                if rounds % 4096 == 0 {
                    crate::xlog_info!(
                        "D3D12.X: {rounds} rounds ahead of the submits so far; the last 4096: {} pages and {:.2} ms each on average, the longest {:.1} ms",
                        pages / 4096,
                        us as f64 / 4096e3,
                        longest as f64 / 1e3
                    );
                    (pages, us, longest) = (0, 0, 0);
                }
            }
        });
    });
}

/// the clean blocks of the last look still to be made read-only (`XCL_WATCH_FREEZE_BEHIND`)
static FREEZE_BEHIND: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// submits waiting for `ONE_LOOK` to look: `freeze_behind`'s thread does not take it then
static LOOK_WANTS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static FREEZE_WAKE: std::sync::Condvar = std::sync::Condvar::new();

/// The thread of `freeze_behind`, started with the first use (false: it could not be, and the
/// looks make their clean blocks read-only themselves, as before). Not with a thread taking the
/// written pages ahead of the submits (`XCL_LOOK_AHEAD`, `XCL_LOOK_GEN=close`): its rounds leave
/// the read-only stretches out of their runs outside `ONE_LOOK`, which keeps only the looks out of
/// a span between its protection and its check.
fn freeze_behind_started() -> bool {
    if look_ahead().is_some() || look_gen() == LookGen::Close {
        return false;
    }
    static STARTED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STARTED.get_or_init(|| std::thread::Builder::new().name("xcl-watch-freeze".into()).spawn(|| unsafe { freeze_behind_thread() }).is_ok())
}

/// Hands the clean blocks a look found (`watch_trap::look_freeze_candidates`) to the thread. Those
/// of an earlier look it has not come to yet are dropped: every look counts its blocks again, and a
/// block still clean is one of the next look's candidates.
///
/// Why this is the same as the look making them read-only: the look's own write-watch call over
/// each of them took every page written before it, so every page the title wrote before this
/// submit's ExecuteCommandLists. The thread makes a span read-only, then asks the write watch
/// without a reset (as the walk does, `watch_trap::Walk::freeze`): a page written after the look
/// took it gives the span back, listed (`take_thawed`) and left reported for the next look; none
/// written, every later write faults into the trap's handler, which gives it back and lists it
/// before the write is made. Until the thread comes to a span it stays writable and hot, in every
/// look's runs, as a candidate the look's budget left for the next look always was.
fn freeze_behind(spans: Vec<(usize, usize)>) {
    if spans.is_empty() {
        return;
    }
    *FREEZE_BEHIND.lock().unwrap_or_else(|e| e.into_inner()) = spans;
    FREEZE_WAKE.notify_one();
}

unsafe fn freeze_behind_thread() {
    loop {
        let spans = {
            let mut g = FREEZE_BEHIND.lock().unwrap_or_else(|e| e.into_inner());
            while g.is_empty() {
                g = FREEZE_WAKE.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut *g)
        };
        let made = super::watch_trap::freeze_behind(
            spans,
            |a, n| {
                let mut one = [std::ptr::null_mut::<c_void>(); 1];
                let (mut k, mut page) = (1usize, 0u32);
                GetWriteWatch(0, a as *const c_void, n, one.as_mut_ptr(), &mut k, &mut page) == 0 && k == 0
            },
            // (each span under `ONE_LOOK`, from its protection to its check: a look that left it
            // out of its runs as read-only in between would miss what was written there before
            // the protection, which the check finds and lists only for the look after. Taken
            // when no submit waits for it and no look is at its write-watch calls, which the
            // kernel does one at a time with these: a submit waits for one span at most)
            || {
                let t = std::time::Instant::now();
                while (LOOK_WANTS.load(Ordering::SeqCst) != 0 || LOOKING.load(Ordering::SeqCst) != 0) && t.elapsed() < std::time::Duration::from_millis(250) {
                    std::thread::sleep(std::time::Duration::from_micros(500));
                }
                ONE_LOOK.lock().unwrap_or_else(|e| e.into_inner())
            },
        );
        for (a, n) in made {
            forget_hot(a, n);
        }
    }
}

/// The written pages of the hot blocks inside `ranges` (see `hot_looks`).
unsafe fn take_hot(
    ranges: &Arc<Vec<(usize, usize)>>,
    buf: &mut [*mut c_void],
    dirty: &mut Vec<usize>,
    page: &mut u32,
    mut measurement: Option<&mut WatchMeasurement>,
) {
    start_walk(ranges);
    let clock = HotClock::now();
    let trap = super::watch_trap::on();
    if trap {
        // (spans the watch trap gave back since the last look: looked at from now)
        keep_thawed_hot(clock.stamp());
        note_trap_ranges(ranges);
    }
    let mut sink = super::look_stats::deep().then(HotSink::default);
    let (runs, hot_now) = hot_runs(ranges, clock, sink.as_mut());
    // (`XCL_WATCH_TRAP=1`: the read-only stretches left out: nothing was written there since the
    // look that took them last)
    let (runs, mut left_out) = if trap { super::watch_trap::cut(&runs, super::watch_trap::cut_least()) } else { (runs, Vec::new()) };
    let first = dirty.len();
    let mut taken = Vec::with_capacity(if all_hot_taken() { runs.len() + left_out.len() } else { 0 });
    begin_looking();
    for &(base, size) in &runs {
        if take_written(base, size, buf, dirty, page, measurement.as_deref_mut()) {
            if all_hot_taken() {
                taken.push((base, size));
            }
        } else {
            // (its parts taken one by one, if they can be, are not in `taken`: `all_hot` asks the
            // write watch for a texture there)
            retake_by_range(ranges, (base, size), buf, dirty, page, measurement.as_deref_mut());
        }
    }
    let mut frozen = Vec::new();
    if trap {
        // blocks this look and the ones before found clean made read-only, each taken once more
        // after its protection (what was written up to it is in `dirty`); only those that leave
        // the runs. (What DirectStorage wrote and the look thread found, in `dirty` before
        // `first`, counts as written too: a block streamed into is not clean.)
        let written = super::watch_trap::blocks_of(&dirty[..]);
        if super::watch_trap::freeze_behind_on() && freeze_behind_started() {
            // (`XCL_WATCH_FREEZE_BEHIND`: counted now, made read-only after the look by a thread
            // of its own: `freeze_behind`)
            freeze_behind(super::watch_trap::look_freeze_candidates(ranges, &runs, &written, true));
        } else {
            frozen = super::watch_trap::freeze_after_look(ranges, &runs, &written, true, |a, n| take_written(a, n, &mut *buf, &mut *dirty, &mut *page, None));
        }
    }
    end_looking();
    if trap {
        super::watch_trap::note_look(runs.iter().map(|r| r.1).sum(), left_out.iter().map(|l| l.1).sum());
    }
    if all_hot_taken() {
        // (read-only stretches left out count as taken: nothing was written there since; those
        // made read-only now lie in the runs taken)
        if !left_out.is_empty() {
            taken.append(&mut left_out);
            taken.sort_unstable();
        }
        LOOK_RUNS.with(|r| *r.borrow_mut() = Some(taken));
    }
    keep_hot(&dirty[first..], clock.stamp());
    for &(a, n) in &frozen {
        forget_hot(a, n);
    }
    let n = HOT_STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
    let r = HOT_STATS[1].fetch_add(runs.len() as u64, Ordering::Relaxed) + runs.len() as u64;
    let covered: usize = runs.iter().map(|r| r.1).sum();
    // (`XCL_LOOK_STATS=2`; `HOT` let go)
    if let Some(s) = sink {
        super::look_miss::look_took(&dirty[first..], &s.cooled, s.hot, covered, hot_block(), hot_for());
    }
    let bytes = HOT_STATS[2].fetch_add(covered as u64, Ordering::Relaxed) + covered as u64;
    if n.is_power_of_two() && n >= 256 {
        let watched: usize = ranges.iter().map(|r| r.1).sum();
        crate::xlog_info!(
            "D3D12.X: looks for CPU writes: {n} so far, {} runs and {} MB a look on average ({} MB watched in {} ranges; runs {}); {hot_now} blocks of {} KB hot now (gap {} MB), {} made hot by the walk",
            r / n,
            (bytes / n) >> 20,
            watched >> 20,
            ranges.len(),
            if merge_across_ranges() { "go across the ranges of one allocation, XCL_WATCH_MERGE_ALLOC=0: not" } else { "keep to one range" },
            hot_block() >> 10,
            hot_gap() >> 20,
            HOT_STATS[3].load(Ordering::Relaxed)
        );
        if super::look_stats::deep() && hot_xgap() < hot_gap() {
            crate::xlog_info!(
                "D3D12.X: looks for CPU writes: {} MB a look on average left out between the watch ranges, in {} more runs a look ({} of them so far; XCL_WATCH_XGAP_MB={}, 64: bridged as before)",
                (XGAP_STATS[0].load(Ordering::Relaxed) / n) >> 20,
                XGAP_STATS[1].load(Ordering::Relaxed) as f64 / n as f64,
                XGAP_STATS[1].load(Ordering::Relaxed),
                hot_xgap() >> 20
            );
        }
        if super::look_stats::deep() {
            crate::xlog_info!(
                "D3D12.X: looks for CPU writes: {} blocks a look on average hot only by the present count (fewer than {} presents old, XCL_WATCH_HOT_PRESENTS); all_hot: {} textures asked by their look's runs, {} of them not covered although the hot map held all their blocks (XCL_ALL_HOT_TAKEN)",
                HOT_STATS[4].load(Ordering::Relaxed) / n,
                hot_presents(),
                ALL_HOT_STATS[0].load(Ordering::Relaxed),
                ALL_HOT_STATS[1].load(Ordering::Relaxed)
            );
        }
    }
}

fn start_walk(ranges: &Arc<Vec<(usize, usize)>>) {
    {
        let mut g = WALK_RANGES.lock().unwrap();
        if !g.as_ref().is_some_and(|r| Arc::ptr_eq(r, ranges)) {
            *g = Some(Arc::clone(ranges));
        }
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("xcl-watch-walk".into()).spawn(|| unsafe { walk() });
        crate::xlog_info!(
            "D3D12.X: a look for CPU writes takes the blocks written in the last {} ms or fewer than {} presents ago (up to {} s); a thread walks the rest (XCL_WATCH_HOT=0: every look walks everything)",
            hot_for().as_millis(),
            hot_presents(),
            HOT_PRESENTS_CAP.as_secs()
        );
    });
}

/// The walk: all watched memory in steps of 32 MiB, without taking the written pages (they stay
/// reported until a look takes them); a block with a written page is hot from then on. The blocks
/// hot already are left out (`walk_skip_hot`).
unsafe fn walk() {
    const STEP: usize = 32 << 20;
    let mut buf: Vec<*mut c_void> = vec![std::ptr::null_mut(); 8192];
    let mut found: Vec<usize> = Vec::new();
    // (`XCL_LOOK_STATS=2`: what a step found, for `look_miss`)
    let mut finds = super::look_stats::deep().then(super::look_miss::WalkFinds::default);
    // (`XCL_WATCH_TRAP=1`: the read-only spans are left out, and blocks clean for that many passes
    // made read-only; per range: the parts walked, the blocks found written, an audit's pages)
    let mut trap = super::watch_trap::on().then(super::watch_trap::Walk::default);
    let (mut walked, mut range_found, mut audit_pages) = (Vec::new(), Vec::new(), Vec::new());
    loop {
        let ranges = WALK_RANGES.lock().unwrap().clone();
        let Some(ranges) = ranges else {
            std::thread::sleep(std::time::Duration::from_millis(5));
            continue;
        };
        // (`XCL_LOOK_STATS=2`: how long a pass takes – how long a write to a block no look takes
        // may wait to be found)
        let pass = super::look_stats::deep().then(std::time::Instant::now);
        let skip = walk_skip_hot();
        let mut skipped = 0usize;
        let audit = trap.as_mut().is_some_and(|t| t.pass());
        for &(base, size) in ranges.iter() {
            let end = base + size;
            let mut at = base;
            walked.clear();
            range_found.clear();
            audit_pages.clear();
            while at < end {
                let stop = (at + STEP).min(end);
                let parts = if skip {
                    wait_for_looks();
                    // (a block hot now is taken by every look until it cools; one that cools while
                    // the step's calls run is left to the next pass, as a write to it after the
                    // walk went by always was)
                    let clock = HotClock::now();
                    let g = HOT.lock().unwrap();
                    let hot = g.as_ref().map(|h| h.hot.range(at & !(hot_block() - 1)..stop).filter(move |&(_, s)| clock.hot(s)).map(|(&b, _)| b));
                    let parts = cold_parts(at, stop, hot.into_iter().flatten(), hot_block(), WALK_HOT_SPLIT);
                    drop(g);
                    skipped += (stop - at) - parts.iter().map(|&(lo, hi)| hi - lo).sum::<usize>();
                    parts
                } else {
                    while LOOKING.load(Ordering::Acquire) != 0 {
                        std::thread::yield_now();
                    }
                    vec![(at, stop)]
                };
                let parts = match &trap {
                    Some(t) => t.parts(parts),
                    None => parts,
                };
                for (lo, hi) in parts {
                    let mut from = lo;
                    let mut failed = false;
                    while from < hi {
                        if skip {
                            wait_for_looks();
                        }
                        let asked = watch_call_len(buf.len(), from, hi, from == lo, first_watch_call_len());
                        let (mut n, mut page) = (asked, 0u32);
                        if GetWriteWatch(0, from as *const c_void, hi - from, buf.as_mut_ptr(), &mut n, &mut page) != 0 {
                            failed = true;
                            break;
                        }
                        if n == 0 {
                            break;
                        }
                        if audit && audit_pages.len() < 1 << 16 {
                            audit_pages.extend(buf[..n].iter().map(|&p| p as usize));
                        }
                        let mut last = usize::MAX;
                        for &p in &buf[..n] {
                            let b = p as usize & !(hot_block() - 1);
                            if b != last {
                                found.push(b);
                                last = b;
                            }
                        }
                        if let Some(f) = finds.as_mut() {
                            f.add_pages(buf[..n].iter().map(|&p| p as usize), hot_block());
                        }
                        if n < asked {
                            break;
                        }
                        // go on after the block of the last page reported
                        from = (buf[n - 1] as usize & !(hot_block() - 1)) + hot_block();
                    }
                    if trap.is_some() && !failed {
                        walked.push((lo, hi));
                    }
                }
                if let Some(t) = trap.as_mut().filter(|_| stop == end) {
                    // the range is done: its clean blocks made read-only, each asked once more after
                    // the protection; one written meanwhile is given back and made hot below
                    range_found.extend_from_slice(&found);
                    t.audit(&audit_pages);
                    let spans = t.range_done(&ranges, (base, size), &walked, &range_found);
                    if !spans.is_empty() {
                        let (made, undone) = t.freeze(spans, |a, n| {
                            let mut one = [std::ptr::null_mut::<c_void>(); 1];
                            let (mut k, mut page) = (1usize, 0u32);
                            GetWriteWatch(0, a as *const c_void, n, one.as_mut_ptr(), &mut k, &mut page) == 0 && k == 0
                        });
                        for (a, n) in made {
                            forget_hot(a, n);
                        }
                        found.extend(undone);
                    }
                } else if trap.is_some() {
                    range_found.extend_from_slice(&found);
                }
                if !found.is_empty() {
                    let clock = HotClock::now();
                    let mut g = HOT.lock().unwrap();
                    let h = g.get_or_insert_with(HotBlocks::default);
                    for b in found.drain(..) {
                        // (a block that cooled is left out of the looks from then on although the
                        // next look drops it only then: one the walk finds written is hot again,
                        // not left to the pass after the next; `XCL_WATCH_WALK_SKIP_HOT=0`: left)
                        // (`seen`, for the look diagnostic: Some when the block had left the looks,
                        // with when it cooled if it was still in the map; one the present count
                        // still keeps hot is stamped again but was never left out of the looks)
                        let (made, seen) = match h.hot.entry(b) {
                            std::collections::btree_map::Entry::Vacant(v) => {
                                v.insert(clock.stamp());
                                (true, Some(None))
                            }
                            std::collections::btree_map::Entry::Occupied(mut o) if skip && clock.walk_restamps(o.get()) => {
                                let seen = (!clock.hot(o.get())).then(|| Some(clock.cooled_at(o.get())));
                                o.insert(clock.stamp());
                                (true, seen)
                            }
                            std::collections::btree_map::Entry::Occupied(_) => (false, None),
                        };
                        if made {
                            HOT_STATS[3].fetch_add(1, Ordering::Relaxed);
                            WALK_FOUND.fetch_max(now_us(), Ordering::Release);
                        }
                        if let (Some(f), Some(cooled)) = (finds.as_mut(), seen) {
                            f.made.push((b, cooled));
                        }
                    }
                }
                // (`HOT` let go)
                if let Some(f) = finds.as_mut() {
                    super::look_miss::walk_found((base, end), f, hot_block());
                    f.clear();
                }
                at = stop;
            }
        }
        if let Some(pass) = pass {
            super::look_stats::walk_pass(pass.elapsed(), skipped);
        }
        // a pass takes the process's memory lock some hundred times (a call each); the pause keeps
        // the thread from holding up the title's own calls (`XCL_WATCH_WALK_REST_MS`, 15 unless given)
        static REST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        std::thread::sleep(std::time::Duration::from_millis(*REST.get_or_init(|| std::env::var("XCL_WATCH_WALK_REST_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(15))));
    }
}

/// Ranges of the title's memory XCL wrote itself (DirectStorage data) since the last look: a
/// title's loads write gigabytes that way, and the write watch would find the pages one look after
/// the other (each block of them stayed hot for `hot_for`, and every look walked it).
static KNOWN: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// `XCL_DS_KNOWN_WRITES=0`: what DirectStorage writes is found by the write watch, as before.
fn known_writes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_DS_KNOWN_WRITES").map_or(true, |v| v.trim() != "0"))
}

/// XCL wrote `[at, at + len)` of the title's memory itself (DirectStorage data). Called once the
/// bytes are there and before the title can learn of it. The write watch is cleared for the pages
/// inside the range (written whole by this, and by nobody else while the request ran); the pages
/// at its ends stay in it, for a neighbour's writes.
pub fn note_known_write(at: usize, len: usize) {
    if len == 0 || !known_writes() || crate::gpu::uma::get().is_none() {
        return;
    }
    let (lo, hi) = ((at + 0xFFF) & !0xFFF, (at + len) & !0xFFF);
    if hi > lo {
        // (not write-watched memory: nothing to clear)
        unsafe { ResetWriteWatch(lo as *const c_void, hi - lo) };
    }
    KNOWN.lock().unwrap().push((at, len));
}

/// Ranges `[lo, hi)` of the title's memory it unmapped since the last submit (`note_unmapped`).
static UNMAPPED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// `UNMAPPED` has a range (a submit asks this, not the lock)
static UNMAPPED_ANY: AtomicBool = AtomicBool::new(false);
/// `UNMAPPED`'s ranges were joined in pairs (`add_unmapped`): they cover memory the title did not
/// unmap, so no sampled texture is withdrawn over them (`withdraw_sampled_over`). Set and taken
/// under `UNMAPPED`'s lock.
static UNMAPPED_LOSSY: AtomicBool = AtomicBool::new(false);
/// the ranges `UNMAPPED` keeps apart; at this many, neighbours are joined in pairs
const UNMAPPED_MOST: usize = 1024;

/// `XCL_TEXTURE_UNMAP_RELOOK=0`: a texture with lazy levels (`XCL_TEXTURE_LEVEL_PAGES=1`) gives
/// back the pages of its levels only when an upload of it finds them zero, as before: an upload
/// that a write to its memory or its first use brings, never the title unmapping the memory. Its
/// pages stay until it is released. Otherwise memory the title unmaps outside the GPU views
/// (kernelx: pages unmapped or moved away, homes decommitted, VirtualFree) makes each texture
/// with lazy levels with pages over it go up whole at the next submit, whose look at its levels
/// (`map_levels_with_texels`) gives back the pages of those that are zeros now. A retail title's
/// world kept 2.5 GB of video memory as pages by level (10.3 GB used against a budget of ~7 GB).
fn unmap_relook() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TEXTURE_UNMAP_RELOOK").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_TEXTURE_UNMAP_PARTS` (on; `=0` off): a texture `unmap_relook` sends up again sends only the
/// bytes of it the title unmapped (`unmapped_parts`, with no comparison: `texture_upload::stale`),
/// not all of it. The upload's look at its levels then covers the levels those bytes lie in
/// (`level_texels` of the parts), which are the only ones that can have become zeros: what the
/// title did not unmap holds what it held, or a write there goes up by the write watch and the
/// known writes as ever. A level group now all zeros gives its pages back as before; bytes of a
/// level that keeps its pages go up as they are now (zeros, as the console's GPU reads unmapped
/// memory there). A streaming world unmaps under thousands of textures a second, and each went
/// up whole (a 4K texture: 21 MB copied, and its levels checked) for a few 64 KiB pages gone.
/// `=0`: the whole texture, as before.
fn unmap_parts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TEXTURE_UNMAP_PARTS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_TEXTURE_UNMAP_PARTS={} - {}",
            on as u8,
            if on {
                "a texture with level pages the title unmapped memory under sends only the bytes it unmapped, and its look at its levels covers those (=0: all of it, as before)"
            } else {
                "a texture with level pages the title unmapped memory under goes up whole, as before"
            }
        );
        on
    })
}

/// The bytes (from, to) of a texture of `size` bytes at `src` that lie in `joined` (`[lo, hi)`
/// addresses, sorted and disjoint: `join_ranges`), sorted: a binary search, not a pass over all of
/// them (up to `UNMAPPED_MOST`) for each of thousands of textures.
fn unmapped_parts(src: usize, size: usize, joined: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let end = src.saturating_add(size);
    joined[joined.partition_point(|r| r.1 <= src)..]
        .iter()
        .take_while(|r| r.0 < end)
        .map(|&(lo, hi)| (lo.max(src), hi.min(end)))
        .filter(|&(lo, hi)| lo < hi)
        .map(|(lo, hi)| (lo - src, hi - src))
        .collect()
}

/// The title unmapped `[at, at + len)` (kernelx's account: its pages went, or the memory was
/// decommitted or released). Takes no lock but its own, so kernelx calls it with its locks held;
/// one atomic load unless a texture with lazy levels is placed or sampled textures are withdrawn
/// (`placements::sampled_withdraw_on`). GPU views are left out.
pub fn note_unmapped(at: usize, len: usize) {
    forget_trimmed(at, at.saturating_add(len));
    let relook = super::vram::any_lazy_levels() && unmap_relook();
    if len == 0 || !(relook || super::placements::sampled_withdraw_on()) || crate::gpu::uma::get().is_some_and(|u| u.is_view(at)) {
        return;
    }
    let mut g = UNMAPPED.lock().unwrap();
    if add_unmapped(&mut g, at, at.saturating_add(len)) {
        UNMAPPED_LOSSY.store(true, Ordering::Relaxed);
    }
    UNMAPPED_ANY.store(true, Ordering::Release);
}

/// `[lo, hi)` into `ranges`: joined with the last one when they touch (pages are unmapped in
/// rising runs); when there are `UNMAPPED_MOST`, sorted and joined with a neighbour in pairs
/// (one range over all of them would send up every texture with level pages between the lowest
/// and the highest). Returns whether they were joined in pairs: the ranges then cover memory
/// between two of them that was not unmapped.
fn add_unmapped(ranges: &mut Vec<(usize, usize)>, lo: usize, hi: usize) -> bool {
    if let Some(last) = ranges.last_mut().filter(|r| lo <= r.1 && hi >= r.0) {
        *last = (last.0.min(lo), last.1.max(hi));
    } else if ranges.len() >= UNMAPPED_MOST {
        ranges.push((lo, hi));
        ranges.sort_unstable();
        *ranges = ranges.chunks(2).map(|c| (c[0].0, c.iter().map(|r| r.1).max().unwrap_or(c[0].1))).collect();
        return true;
    } else {
        ranges.push((lo, hi));
    }
    false
}

/// `XCL_TEXTURE_FREE_FORGETS_GPU`: what the title freeing all of a GPU-written texture's memory
/// does (`take_freed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FreeForgets {
    /// `0`: nothing, and nothing is tracked for it
    Off,
    /// `count` (the default): the textures that would forget their GPU writes are counted
    Count,
    /// `1`: they forget them and go up whole (zeros), giving back their levels' pages
    On,
}

fn free_forgets() -> FreeForgets {
    static MODE: std::sync::OnceLock<FreeForgets> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XCL_TEXTURE_FREE_FORGETS_GPU").as_deref().map(str::trim) {
        Ok("0") => FreeForgets::Off,
        Ok("1") => {
            crate::xlog_info!("D3D12.X: XCL_TEXTURE_FREE_FORGETS_GPU=1 - a GPU-written texture with level pages whose memory the title freed forgets the GPU's writes");
            FreeForgets::On
        }
        _ => FreeForgets::Count,
    })
}

/// Ranges `[lo, hi)` the title freed with VirtualFree since the last submit (`note_freed`), each
/// with the newest GPU write epoch (`NEXT_GPU_EPOCH`) at the free. Never joined: one range over
/// two of them would cover the memory between them.
static FREED: Mutex<Vec<(usize, usize, u64)>> = Mutex::new(Vec::new());
/// `FREED` has a range (a submit asks this, not the lock)
static FREED_ANY: AtomicBool = AtomicBool::new(false);
/// the ranges `FREED` keeps; more are dropped (their textures keep their GPU writes)
const FREED_MOST: usize = 1024;

/// The title freed `[at, at + len)` with VirtualFree (decommitted or released; not unified memory,
/// which stays committed, and not XCL's own moves of pages). On the console that ends what the GPU
/// wrote there too. Takes no lock but its own, so kernelx calls it with its locks held; one atomic
/// load unless a texture with lazy levels is placed. GPU views are left out.
pub fn note_freed(at: usize, len: usize) {
    forget_trimmed(at, at.saturating_add(len));
    if len == 0 || !super::vram::any_lazy_levels() || free_forgets() == FreeForgets::Off || crate::gpu::uma::get().is_some_and(|u| u.is_view(at)) {
        return;
    }
    let epoch = NEXT_GPU_EPOCH.load(Ordering::Acquire);
    let mut g = FREED.lock().unwrap();
    if g.len() < FREED_MOST {
        g.push((at, at.saturating_add(len), epoch));
        FREED_ANY.store(true, Ordering::Release);
    }
}

/// Freed ranges `(lo, hi, epoch)` sorted, those that overlap or touch made one (no memory between
/// them), with the earliest epoch of the ones joined.
fn merge_freed(mut ranges: Vec<(usize, usize, u64)>) -> Vec<(usize, usize, u64)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize, u64)> = Vec::with_capacity(ranges.len());
    for (lo, hi, epoch) in ranges {
        match out.last_mut() {
            Some(last) if lo <= last.1 => *last = (last.0, last.1.max(hi), last.2.min(epoch)),
            _ => out.push((lo, hi, epoch)),
        }
    }
    out
}

/// The epoch of the free of `[lo, hi)` when one range of `merged` (`merge_freed`) holds all of it.
fn freed_covering(merged: &[(usize, usize, u64)], lo: usize, hi: usize) -> Option<u64> {
    let r = merged.get(merged.partition_point(|r| r.1 <= lo))?;
    (r.0 <= lo && hi <= r.1).then_some(r.2)
}

/// The newest GPU write submitted into `e` (`GpuWriter::epoch`), 0: none.
fn newest_gpu_epoch(e: &Entry) -> u64 {
    e.gpu_writers.iter().flatten().map(|w| w.epoch).max().unwrap_or(0)
}

/// A texture `take_freed` found: (texture, generation, source, bytes, newest GPU write epoch).
type Freed = (usize, u64, usize, usize, u64);

/// What `take_freed` found: textures (and bytes) that forget or would forget their GPU writes, those
/// left alone for a GPU write captured and not submitted or after the free, those whose memory came
/// back; the textures made pending.
#[derive(Default, Debug)]
struct FreedOutcome {
    found: u64,
    bytes: u64,
    raced: u64,
    back: u64,
    added: Vec<usize>,
}

/// The CPU-backed GPU-written textures on the shared pages, not pending, whose whole source lies in
/// one range of `merged` (`merge_freed`); without a capture not submitted yet and with no GPU write
/// after the free (else counted in `raced`).
fn freed_candidates(t: &Table, merged: &[(usize, usize, u64)], raced: &mut u64) -> Vec<Freed> {
    let mut seen = std::collections::BTreeSet::new();
    let mut found = Vec::new();
    for &(lo, hi, _) in merged {
        for v in t.src_pieces.range(lo >> SRC_PIECE_SHIFT..=(hi - 1) >> SRC_PIECE_SHIFT).map(|(_, v)| v) {
            for &res in v {
                let Some(e) = t.by_res.get(&res) else { continue };
                if !(e.cpu_backed && e.placed && e.gpu_written && !e.pending) || !seen.insert(res) {
                    continue;
                }
                let size = e.extent();
                let Some(freed) = freed_covering(merged, e.src, e.src.saturating_add(size)) else { continue };
                let newest = newest_gpu_epoch(e);
                if t.open_captures.contains_key(&res) || newest > freed {
                    *raced += 1;
                    continue;
                }
                found.push((res, e.generation, e.src, size, newest));
            }
        }
    }
    found
}

/// `take_freed` on `table` for the freed ranges `ranges`: `has_levels`, whether a texture has level
/// pages (vram), and `gone`, whether nothing backs a title address now (kernelx), are asked with
/// no lock held. With `FreeForgets::On` each texture found that is still as it was found forgets
/// its GPU writes and is made pending.
fn take_freed_with(table: &Mutex<Table>, ranges: Vec<(usize, usize, u64)>, mode: FreeForgets, has_levels: impl Fn(usize) -> bool, gone: impl Fn(usize) -> bool) -> FreedOutcome {
    let mut out = FreedOutcome::default();
    let merged = merge_freed(ranges);
    let found = freed_candidates(&table.lock().unwrap(), &merged, &mut out.raced);
    let mut kept = Vec::new();
    for f in found {
        let (res, _, src, size, _) = f;
        if !has_levels(res) {
            continue;
        }
        // (memory committed or a physical page mapped there again before this submit: the title's)
        if !gone(src) || !gone(src + size.max(1) - 1) {
            out.back += 1;
            continue;
        }
        out.found += 1;
        out.bytes += size as u64;
        kept.push(f);
    }
    if mode != FreeForgets::On || kept.is_empty() {
        return out;
    }
    let mut t = table.lock().unwrap();
    for (res, generation, _, _, newest) in kept {
        // (as found: no capture or GPU write since, nor another texture at that address)
        if t.open_captures.contains_key(&res) {
            continue;
        }
        let Some(e) = t.by_res.get_mut(&res) else { continue };
        if e.generation != generation || !e.cpu_backed || !e.gpu_written || e.pending || newest_gpu_epoch(e) != newest {
            continue;
        }
        e.gpu_written = false;
        e.upload_revision += 1;
        e.pending = true;
        // (its CPU copy goes up whole now: its source is watched again, `rewatch`)
        t.rewatch(res, false);
        out.added.push(res);
    }
    for &res in &out.added {
        t.pending_res.insert(res);
    }
    out
}

/// (`XCL_TEXTURE_FREE_FORGETS_GPU`) The GPU-written textures with level pages whose whole memory
/// the title freed since the last submit (`note_freed`) and that is still gone: the title's own
/// VirtualFree ends the GPU's result on the console too. With `1` they forget the GPU's writes
/// and go up whole at this submit, reading zeros, so their levels give back their pages
/// (`map_levels_by`); with `count` they are only counted. One left alone: a GPU write into it was
/// captured in a list and not submitted yet, or was submitted after the free (that list may write
/// it after its pages went). `TEXTURES` is not held while vram or kernelx are asked.
fn take_freed() {
    if !FREED_ANY.load(Ordering::Acquire) {
        return;
    }
    let ranges = {
        let mut g = FREED.lock().unwrap();
        FREED_ANY.store(false, Ordering::Relaxed);
        std::mem::take(&mut *g)
    };
    let mode = free_forgets();
    let out = take_freed_with(&TEXTURES, ranges, mode, super::vram::has_mapped_levels, crate::hle::kernelx::title_page_gone);
    PENDING.fetch_add(out.added.len(), Ordering::Relaxed);
    super::submit_cost::count(super::submit_cost::WHY_UNMAPPED, out.added.len() as u64);
    static TOTALS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    let add = |k: usize, n: u64| TOTALS[k].fetch_add(n, Ordering::Relaxed) + n;
    let before = TOTALS[0].load(Ordering::Relaxed);
    let (found, bytes, forgot, raced, back) = (add(0, out.found), add(1, out.bytes), add(2, out.added.len() as u64), add(3, out.raced), add(4, out.back));
    // (the first time, and each time the count passes a power of two)
    if out.found > 0 && (before == 0 || before.ilog2() != found.ilog2()) {
        crate::xlog_info!(
            "D3D12.X: over title-freed memory: GPU-written by-level {} MB in {found} textures so far, {forgot} of them forgot the GPU's writes (XCL_TEXTURE_FREE_FORGETS_GPU={}); left alone: {raced} with a GPU write captured and not submitted or after the free, {back} whose memory came back",
            bytes >> 20,
            match mode { FreeForgets::On => "1", _ => "count" }
        );
    }
}

/// Sampled textures whose own pages the title unmapped all with its physical-page calls
/// (`placements::title_pages_changed`), with their placement's sequence number, to withdraw at
/// the next submit (`take_unmapped`).
static WITHDRAW_CANDIDATES: Mutex<Vec<(usize, u64)>> = Mutex::new(Vec::new());
/// `WITHDRAW_CANDIDATES` has one (a submit asks this, not the lock)
static WITHDRAW_CANDIDATES_ANY: AtomicBool = AtomicBool::new(false);

/// `maybe` (texture, placement sequence number) are to be withdrawn at the next submit, if they
/// still may (`placements::withdraw_sampled_now`). Takes no lock but its own.
pub(super) fn note_withdraw_candidates(maybe: Vec<(usize, u64)>) {
    WITHDRAW_CANDIDATES.lock().unwrap().extend(maybe);
    WITHDRAW_CANDIDATES_ANY.store(true, Ordering::Release);
}

/// `[lo, hi)` ranges sorted, those that overlap or touch made one.
fn join_ranges(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// (`XCL_VRAM_WITHDRAW_SAMPLED`) The sampled textures on the shared pages whose own pages lie all
/// in memory the title unmapped since the last submit (`ranges`, never joined in pairs:
/// `add_unmapped`), and none of whose own pages anything backs now (kernelx: not mapped again or
/// committed before this submit), leave the shared
/// pages (`placements::withdraw_sampled_now`: those kept in step with the title's memory alone).
/// Returns those withdrawn. No lock of this module's is held.
fn withdraw_sampled_over(ranges: &[(usize, usize)]) -> Vec<usize> {
    if !super::placements::sampled_withdraw_on() || ranges.is_empty() {
        return Vec::new();
    }
    let joined = join_ranges(ranges.to_vec());
    // (nothing backing any of their own pages, nor their first bytes' page: asked in
    // `withdraw_sampled_now`)
    let maybe: Vec<(usize, u64)> = super::placements::sampled_within(&joined).into_iter().map(|(res, seq, _, _)| (res, seq)).collect();
    if maybe.is_empty() {
        return Vec::new();
    }
    super::placements::withdraw_sampled_now(maybe, false)
}

/// Of the textures `res` (placed on the shared pages), whether each is one a withdrawal may take
/// off them (`placements::withdraw_sampled_now`): kept in step with the title's memory alone –
/// CPU-backed, not GPU-written, no GPU write captured and not submitted yet, not a target, not
/// shadowed by a newer one over its memory. Takes `TEXTURES` alone.
pub(super) fn withdrawable(res: &[usize]) -> Vec<bool> {
    let t = TEXTURES.lock().unwrap();
    res.iter()
        .map(|r| t.by_res.get(r).is_some_and(|e| e.placed && e.cpu_backed && !e.gpu_written && !e.unmapped && !e.target) && !t.open_captures.contains_key(r))
        .collect()
}

/// `withdrawable`, and with no upload waiting (not `pending`): what the governor may take off the
/// shared pages while their title memory stays mapped (`vram_evict`), whose upload would land on
/// pages it gives back. Takes `TEXTURES` alone.
pub(super) fn withdrawable_idle(res: &[usize]) -> Vec<bool> {
    let t = TEXTURES.lock().unwrap();
    res.iter()
        .map(|r| t.by_res.get(r).is_some_and(|e| e.placed && e.cpu_backed && !e.gpu_written && !e.unmapped && !e.target && !e.pending) && !t.open_captures.contains_key(r))
        .collect()
}

/// `XCL_VRAM_COMPACT_PENDING` (on; `=0` off): the pool compaction may move a texture whose
/// upload is queued (`Entry::pending`). Safe because every upload of XCL's goes through
/// `submit_on`, which runs `vram::before_execute` on its queue after the selection took the
/// texture off `pending_res` and before the copy is executed: the queue waits for the page fence,
/// so an upload taken after the move writes the new pages. One taken before the move (no longer
/// pending then) is the in-flight case `XCL_VRAM_COMPACT_REUPLOAD` covers for every texture
/// moved. The compaction's own moves leave their textures pending (`upload_whole`), and with
/// this off they kept the next passes from moving anything until their upload landed. Only with
/// `XCL_VRAM_COMPACT_REUPLOAD` on, as it is that which covers an upload taken just before the
/// move. Off: a pending texture keeps its heaps, as before. Read once.
fn compact_pending_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VRAM_COMPACT_PENDING").map_or(true, |v| v.trim() != "0"))
}

/// Why a texture may not move with the pool compaction, by the index `move_veto` gives (the
/// order it tests them in).
pub(super) const MOVE_VETOES: [&str; 7] = ["not listed (released or shadowed)", "not placed or not CPU-backed", "GPU-written", "unmapped", "target", "pending", "open capture"];

/// The first reason in `MOVE_VETOES` that texture `e` (None: not in `by_res`) may not move with
/// the pool compaction; None: it may. `captured`: a GPU write of it is captured and not submitted
/// yet. `pending_ok`: `XCL_VRAM_COMPACT_PENDING`.
fn move_veto(e: Option<&Entry>, captured: bool, pending_ok: bool) -> Option<usize> {
    let Some(e) = e else { return Some(0) };
    if !e.placed || !e.cpu_backed {
        Some(1)
    } else if e.gpu_written {
        Some(2)
    } else if e.unmapped {
        Some(3)
    } else if e.target {
        Some(4)
    } else if e.pending && !pending_ok {
        Some(5)
    } else if captured {
        Some(6)
    } else {
        None
    }
}

/// Of the textures `res` (placed on the shared pages), a reference of XCL's own to each one the
/// pool compaction may move to other pages (`vram::compact_pressed`, `XCL_VRAM_POOL_COMPACT`):
/// kept in step with the title's memory alone, so what its pages hold is the CPU's bytes, which
/// go up again after the move (`move_veto`: `withdrawable_idle`, but a pending one with
/// `XCL_VRAM_COMPACT_PENDING`). None: not one. Also how many were not, by reason (`MOVE_VETOES`).
/// Takes `TEXTURES` alone; the caller drops the references outside every lock (one may be the
/// last).
pub(super) fn movable_refs(res: &[usize]) -> (Vec<Option<ID3D12Resource>>, [u64; MOVE_VETOES.len()]) {
    let pending_ok = compact_pending_on() && super::vram::compact_reupload();
    let mut why = [0u64; MOVE_VETOES.len()];
    let t = TEXTURES.lock().unwrap();
    let refs = res
        .iter()
        .map(|&r| {
            // (still there under this lock: the title's release takes it out first)
            if let Some(k) = move_veto(t.by_res.get(&r), t.open_captures.contains_key(&r), pending_ok) {
                why[k] += 1;
                return None;
            }
            let p = r as *mut c_void;
            unsafe { ID3D12Resource::from_raw_borrowed(&p).cloned() }
        })
        .collect();
    (refs, why)
}

/// `XCL_RESTORE_FIRST` (on; `=0` off): a withdrawn texture back on the shared pages (a view, a use,
/// the title's page mapping or its upload brought it back: `upload_restored`) goes in the first
/// upload batches of the next submit, ahead of the other textures and so of any soft in-flight
/// wait (`soft_wait_ms`); the hard cap still applies. Read once.
fn restore_first_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_RESTORE_FIRST").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "title textures: XCL_RESTORE_FIRST={} - {}",
            on as u8,
            if on { "withdrawn textures that come back go up first at the next submit, before any soft wait" } else { "withdrawn textures that come back go up in address order with the others, as before" }
        );
        on
    })
}

/// The textures `upload_restored` named that have not gone up since (a leaf lock), and how many.
static RESTORE_FIRST: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
static RESTORE_FIRST_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// textures put first so far (`upload_all`)
static RESTORED_FIRST: AtomicU64 = AtomicU64::new(0);
/// more named and not gone up than this: the names so far are let go (they were never selected)
const RESTORE_FIRST_MAX: usize = 16_384;

/// Textures put first by `XCL_RESTORE_FIRST` so far.
pub(super) fn restored_first() -> u64 {
    RESTORED_FIRST.load(Ordering::Relaxed)
}

/// Of `res` (an upload call's textures, in order), those `upload_restored` named, taken off its set.
fn take_restore_first(res: &[usize]) -> Vec<bool> {
    let mut g = RESTORE_FIRST.lock().unwrap();
    let out: Vec<bool> = res.iter().map(|r| g.remove(r)).collect();
    RESTORE_FIRST_N.store(g.len(), Ordering::Relaxed);
    out
}

/// `items` with those `first` marks moved to the front, each part in its order (a stable
/// partition). Returns how many went first.
fn first_where<T>(items: &mut Vec<T>, first: &[bool]) -> usize {
    let n = first.iter().take(items.len()).filter(|&&f| f).count();
    if n == 0 || n == items.len() {
        return n;
    }
    let mut tagged: Vec<(bool, T)> = items.drain(..).zip(first.iter().copied().chain(std::iter::repeat(false))).map(|(t, f)| (f, t)).collect();
    tagged.sort_by_key(|(f, _)| !*f);
    items.extend(tagged.into_iter().map(|(_, t)| t));
    n
}

/// `upload_whole` for withdrawn textures back on the shared pages (`placements`): with
/// `XCL_RESTORE_FIRST`, they go first at the next submit.
pub(super) fn upload_restored(res: &[usize]) {
    if restore_first_on() && !res.is_empty() {
        let mut g = RESTORE_FIRST.lock().unwrap();
        if g.len() + res.len() > RESTORE_FIRST_MAX {
            g.clear();
        }
        g.extend(res.iter().copied());
        RESTORE_FIRST_N.store(g.len(), Ordering::Relaxed);
    }
    upload_whole(res);
}

/// The textures `res` went back on the shared pages after a withdrawal (`placements`): they go up
/// whole at the next submit (what their pages hold now is not known). Takes `TEXTURES` alone.
pub(super) fn upload_whole(res: &[usize]) {
    let added = {
        let mut t = TEXTURES.lock().unwrap();
        let mut added = Vec::new();
        for &r in res {
            let Some(e) = t.by_res.get_mut(&r) else { continue };
            if e.cpu_backed && !e.gpu_written && !e.pending {
                e.pending = true;
                added.push(r);
            }
        }
        for &r in &added {
            t.pending_res.insert(r);
        }
        added.len()
    };
    PENDING.fetch_add(added, Ordering::Relaxed);
    super::submit_cost::count(super::submit_cost::WHY_UNMAPPED, added as u64);
}

/// The textures with lazy levels and pages whose source lies in memory the title unmapped since
/// the last submit (`note_unmapped`) go up whole at this one (`Entry::pending`, as a texture of a
/// failed batch does: `requeue_generations`); before that, sampled textures with nothing under
/// them now leave the shared pages (`withdraw_sampled_over`), and are not sent up. vram's lock is
/// not taken under `TEXTURES`.
fn take_unmapped() {
    take_freed();
    if WITHDRAW_CANDIDATES_ANY.load(Ordering::Acquire) {
        let maybe = {
            let mut g = WITHDRAW_CANDIDATES.lock().unwrap();
            WITHDRAW_CANDIDATES_ANY.store(false, Ordering::Relaxed);
            std::mem::take(&mut *g)
        };
        // (each still with its own pages all unmapped: `placements::Registry::withdraw_sampled`)
        super::placements::withdraw_sampled_now(maybe, true);
    }
    if !UNMAPPED_ANY.load(Ordering::Acquire) {
        return;
    }
    let (ranges, lossy) = {
        let mut g = UNMAPPED.lock().unwrap();
        UNMAPPED_ANY.store(false, Ordering::Relaxed);
        (std::mem::take(&mut *g), UNMAPPED_LOSSY.swap(false, Ordering::Relaxed))
    };
    // (ranges joined in pairs cover memory still mapped between them: a texture there would be
    // withdrawn while the title samples it, and draw black; uploads over them only cost time)
    let withdrawn = if lossy { Vec::new() } else { withdraw_sampled_over(&ranges) };
    if !(super::vram::any_lazy_levels() && unmap_relook()) {
        return;
    }
    // (each with its generation, and with what `unmap_parts` needs: its memory and pages' state)
    let found: Vec<(usize, u64, usize, usize, texture_upload::Known)> = {
        let t = TEXTURES.lock().unwrap();
        let mut found = BTreeMap::new();
        for &(lo, hi) in &ranges {
            for v in t.src_pieces.range(lo >> SRC_PIECE_SHIFT..=(hi - 1) >> SRC_PIECE_SHIFT).map(|(_, v)| v) {
                for &res in v {
                    let Some(e) = t.by_res.get(&res) else { continue };
                    if e.cpu_backed && !e.gpu_written && !e.pending && e.src < hi && lo < e.src + e.extent() {
                        found.entry(res).or_insert_with(|| (e.generation, e.src, e.extent(), Arc::clone(&e.known)));
                    }
                }
            }
        }
        found.into_iter().map(|(res, (generation, src, size, known))| (res, generation, src, size, known)).collect()
    };
    // (one withdrawn now still has its pages until its unmap: not sent up for them)
    let lazy: Vec<(usize, u64, usize, usize, texture_upload::Known)> =
        found.into_iter().filter(|&(res, ..)| !withdrawn.contains(&res) && super::vram::has_mapped_levels(res)).collect();
    if lazy.is_empty() {
        return;
    }
    let added = if unmap_parts() {
        // (the selection takes them from `AGAIN` with what `stale` left them, behind no upload:
        // `take_again` says now. Lock order as the selection's: `AGAIN` alone here.)
        let joined = join_ranges(ranges.clone());
        let mut parts_bytes = 0usize;
        let mut sent = Vec::with_capacity(lazy.len());
        for (res, _, src, size, known) in &lazy {
            let parts = unmapped_parts(*src, *size, &joined);
            if parts.is_empty() {
                continue;
            }
            parts_bytes += parts.iter().map(|p| p.1 - p.0).sum::<usize>();
            texture_upload::stale(known, parts);
            sent.push(*res);
        }
        AGAIN.lock().unwrap().extend(sent.iter().copied());
        UNMAP_PARTS_BYTES.fetch_add(parts_bytes as u64, Ordering::Relaxed);
        UNMAP_WHOLE_BYTES.fetch_add(lazy.iter().map(|l| l.3 as u64).sum::<u64>(), Ordering::Relaxed);
        sent.len()
    } else {
        let keys: Vec<(usize, u64)> = lazy.iter().map(|l| (l.0, l.1)).collect();
        let added = requeue_generations(&mut TEXTURES.lock().unwrap(), &keys).len();
        PENDING.fetch_add(added, Ordering::Relaxed);
        added
    };
    super::submit_cost::count(super::submit_cost::WHY_UNMAPPED, added as u64);
    static RELOOKS: AtomicU64 = AtomicU64::new(0);
    let before = RELOOKS.fetch_add(added as u64, Ordering::Relaxed);
    let total = before + added as u64;
    // (the first time, and each time the count passes a power of two)
    if added > 0 && (before == 0 || before.ilog2() != total.ilog2()) {
        crate::xlog_info!(
            "D3D12.X: level pages: {total} uploads so far of textures the title unmapped memory under (XCL_TEXTURE_UNMAP_RELOOK=0: none); with XCL_TEXTURE_UNMAP_PARTS their unmapped bytes {} MB of the {} MB they cover",
            UNMAP_PARTS_BYTES.load(Ordering::Relaxed) >> 20,
            UNMAP_WHOLE_BYTES.load(Ordering::Relaxed) >> 20
        );
    }
}

/// `XCL_TEXTURE_UNMAP_PARTS`: the bytes the textures `take_unmapped` sent up again have unmapped
/// (what goes up now), and the bytes they cover (what went up whole before), since the start.
static UNMAP_PARTS_BYTES: AtomicU64 = AtomicU64::new(0);
static UNMAP_WHOLE_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) fn known_in(at: usize, len: usize) -> Vec<(usize, usize)> {
    KNOWN.lock().unwrap().iter().copied().filter(|r| r.0 >= at && r.0 < at + len).collect()
}

#[cfg(test)]
pub(super) fn forget_known_in(at: usize, len: usize) {
    KNOWN.lock().unwrap().retain(|r| r.0 < at || r.0 >= at + len);
}

/// The pages of the known writes, added to `dirty`.
fn take_known(dirty: &mut Vec<usize>) {
    let ranges = std::mem::take(&mut *KNOWN.lock().unwrap());
    for (at, len) in ranges {
        let mut p = at & !0xFFF;
        while p < at + len {
            dirty.push(p);
            p += 0x1000;
        }
    }
}

/// Memory the title just committed or placed something in: the looks take its blocks for a
/// while, as they do a block new to the ranges (a write made right after the commit is there
/// for the next submit).
pub(super) fn mark_hot(at: usize, len: usize) {
    if len == 0 || !hot_looks() {
        return;
    }
    let now = HotClock::now().stamp();
    let mut g = HOT.lock().unwrap_or_else(|e| e.into_inner());
    // (nothing looked yet: blocks new to the ranges start hot)
    let Some(h) = g.as_mut() else { return };
    let mut b = at & !(hot_block() - 1);
    while b < at + len {
        h.hot.insert(b, now);
        b += hot_block();
    }
}

/// Diagnostic: where the written pages of the looks are, in 64 MiB pieces. The 12 with the most
/// pages are logged every 4096 looks, each with its UMA window and that window's kind.
fn note_dirty_regions(u: &crate::gpu::uma::Uma) {
    static COUNTS: Mutex<Option<std::collections::HashMap<usize, u64>>> = Mutex::new(None);
    static LOOKS: AtomicU64 = AtomicU64::new(0);
    const PIECE: usize = 64 << 20;
    DIRTY_BUF.with(|d| {
        let d = d.borrow();
        if d.is_empty() {
            return;
        }
        let mut g = COUNTS.lock().unwrap();
        let m = g.get_or_insert_with(Default::default);
        let (mut last, mut n) = (usize::MAX, 0u64);
        for &p in d.iter() {
            let b = p & !(PIECE - 1);
            if b != last {
                if n != 0 {
                    *m.entry(last).or_insert(0) += n;
                }
                last = b;
                n = 0;
            }
            n += 1;
        }
        if n != 0 {
            *m.entry(last).or_insert(0) += n;
        }
    });
    let looks = LOOKS.fetch_add(1, Ordering::Relaxed) + 1;
    if looks % 2048 == 0 {
        let mut g = COUNTS.lock().unwrap();
        if let Some(m) = g.as_mut() {
            let total: u64 = m.values().sum();
            let mut v: Vec<(usize, u64)> = m.iter().map(|(&a, &c)| (a, c)).collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = v
                .iter()
                .take(12)
                .map(|&(a, c)| {
                    let w = u.window_of(a);
                    let kind = match w {
                        Some(k) if u.is_committed_window(k) => "committed",
                        Some(k) if u.is_view_window(k) => "GPU view",
                        Some(_) => "sparse",
                        None => "outside",
                    };
                    format!("{a:#x} ({kind}{}): {} %", w.map_or(String::new(), |k| format!(" window {k}")), c * 100 / total.max(1))
                })
                .collect();
            crate::xlog_info!("D3D12.X: written pages of the last 2048 looks by 64 MiB piece ({total} pages in {} pieces): {}", v.len(), top.join(", "));
            m.clear();
        }
    }
}

/// What the side part of a refresh did (`SideWork`).
struct SideDone {
    /// its sparse update's outcome
    sparse: super::sparse::PreparationOutcome,
    /// new textures sent whole, their bytes, and the time it took
    textures: usize,
    bytes: u64,
    took: std::time::Duration,
    /// its steps' times (`XCL_TEXTURE_SPLIT`)
    steps: super::upload_split::Side,
}

impl Default for SideDone {
    fn default() -> Self {
        SideDone { sparse: super::sparse::PreparationOutcome::Ready, textures: 0, bytes: 0, took: std::time::Duration::ZERO, steps: Default::default() }
    }
}

/// The part of a submit's refresh that needs no page the look finds (`XCL_LOOK_OVERLAP`), run
/// while the submitting thread looks (`look_overlap::alongside`), with `REFRESH` held by it:
/// - the sparse windows' own update (tiles committed, parked or asked for since; what
///   `list_x::mapped_after_wait` does in a submit), as the submit's own does with no written page;
/// - the texture page mappings (`vram::before_execute`, again after the look for what is new);
/// - the streamed textures' recheck and the textures over memory the title unmapped, which go
///   up whole, and the textures new since the last submit (`Entry::pending`), sent whole.
///
/// Why this is the same as after the look: each of these reads the title's memory after the
/// submit's ExecuteCommandLists was called, so it has every write made before that; the look then
/// takes the pages written since the last look, and the submit's own sparse update and texture
/// selection compare them with what was sent (sparse chunk hashes, texture page hashes: a page
/// read here that the title wrote before the look took it shows unchanged or goes up once more,
/// one it wrote after the read shows changed and goes up again: never older bytes). The GPU's order of what goes up: these uploads go on the
/// title's queue (or XCL's own, which it waits for) before the ones of the written pages, as an
/// upload of a texture made in the last submit always went before one of its written pages.
///
/// `XCL_LOOK_OVERLAP_LATE` (on unless `0`): the submit joins it after its own sparse update and
/// page mappings instead of right after the look. Both of those take their queue's turn
/// (`sparse::before_execute`'s and `vram::before_execute`'s `WAIT_GATES`), as two submits of one
/// queue do, so they run before or after the side part's own, never inside them; the side part's
/// uploads and the submit's go on the queue before the title's lists either way, as everything
/// before the join is done before the submit's ExecuteCommandLists. What reads the side part's
/// marks (the new textures it took off `pending_res`, the stream recheck's, the unmapped textures)
/// comes after the join, so the texture selection sees what it saw before; the submit waits for
/// the side part only while holding no lock the side part takes.
///
/// Lock order: it never takes `REFRESH` or `ONE_LOOK` (its D3D12 calls are XCL's own work:
/// `own_work`), the only locks the look holds for long, and the look takes none of the sparse
/// windows', vram's or the texture uploads' locks, so neither waits for the other but briefly
/// (`HOT`, a leaf, on both sides). It runs only while no other refresh can (`REFRESH`).
struct SideWork<'a> {
    queue: usize,
    ranges: &'a Arc<Vec<(usize, usize)>>,
    out: Mutex<Option<SideDone>>,
}

// SAFETY: `queue` is a COM pointer the submit holds for its whole refresh (D3D12 queues are
// free-threaded), read only while `look_overlap::alongside` waits; the rest is `Sync`.
unsafe impl Sync for SideWork<'_> {}

impl SideWork<'_> {
    /// The side part was joined (`how`): its work noted and its sparse outcome preserved.
    /// A retry is handled by the foreground pass, also when that pass preceded a late join.
    fn joined(&self, how: super::look_overlap::Overlap, sample: Option<&mut super::sparse::LookSample>) -> super::sparse::PreparationOutcome {
        let done = self.out.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        super::look_overlap::note(how, done.took, done.textures, done.bytes);
        super::upload_split::side(done.took, how.waited, &done.steps);
        if let Some(sample) = sample {
            sample.add_time(super::sparse::LP_SIDE_WAIT_US, how.waited);
            sample.add_time(super::sparse::LP_SIDE_US, done.took);
        }
        done.sparse
    }

    fn run(&self) {
        let t = std::time::Instant::now();
        let mut done = super::upload_split::side_thread(|| own_work(|| unsafe { self.update() }));
        done.took = t.elapsed();
        *self.out.lock().unwrap_or_else(|e| e.into_inner()) = Some(done);
    }

    unsafe fn update(&self) -> SideDone {
        let raw = self.queue as *mut c_void;
        let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&raw) else { return SideDone::default() };
        let mut steps = super::upload_split::Side::default();
        // (once: the foreground update retries; after a late join it may need another pass)
        let t = std::time::Instant::now();
        let sparse = super::sparse::before_execute(q, &[], 0x1000, None);
        steps.sparse = t.elapsed();
        if sparse != super::sparse::PreparationOutcome::Ready {
            return SideDone { sparse, steps, ..SideDone::default() };
        }
        let t = std::time::Instant::now();
        let mappings_ready = super::vram::before_execute(q);
        steps.vram = t.elapsed();
        if !mappings_ready {
            return SideDone { sparse: super::sparse::PreparationOutcome::MappingUnmarked, steps, ..SideDone::default() };
        }
        let frame = {
            let (p, b) = super::present::counters();
            p.max(b)
        };
        let t = std::time::Instant::now();
        recheck_streamed_unwatched(self.ranges, frame);
        steps.stream = t.elapsed();
        let t = std::time::Instant::now();
        take_unmapped();
        steps.unmapped = t.elapsed();
        let t = std::time::Instant::now();
        let todo = take_new_textures();
        if todo.is_empty() {
            steps.textures = t.elapsed();
            return SideDone { steps, ..SideDone::default() };
        }
        seed_stream_recheck(&todo, self.ranges, frame, &PAGED_PROBE_BUDGET);
        let (textures, bytes) = (todo.len(), todo.iter().map(|d| d.extent as u64).sum());
        let sparse = upload_all(todo, &[], 0x1000, Some(q));
        steps.textures = t.elapsed();
        steps.new_textures = textures;
        steps.bytes = bytes;
        SideDone { sparse, textures, bytes, steps, ..SideDone::default() }
    }
}

/// The foreground pass and a side pass joined after it use the same three-attempt bound.
/// Ready and untracked work must not be replayed.
fn retry_sparse_refresh(
    mut outcome: super::sparse::PreparationOutcome,
    mut update: impl FnMut() -> super::sparse::PreparationOutcome,
    mut retry: impl FnMut(),
) -> super::sparse::PreparationOutcome {
    for _ in 0..3 {
        if outcome != super::sparse::PreparationOutcome::RetryRequired {
            break;
        }
        outcome = update();
        if outcome == super::sparse::PreparationOutcome::RetryRequired {
            retry();
        }
    }
    outcome
}

unsafe fn retry_sparse_before_execute(
    outcome: super::sparse::PreparationOutcome,
    queue: &ID3D12CommandQueue,
    dirty: &[usize],
    page: usize,
    mut sample: Option<&mut super::sparse::LookSample>,
) -> super::sparse::PreparationOutcome {
    retry_sparse_refresh(outcome, || super::sparse::before_execute(queue, dirty, page, sample.as_deref_mut()), || {
        super::submit_cost::count(super::submit_cost::SPARSE_RETRIES, 1);
        super::real::stop_if_device_removed();
        std::thread::yield_now();
    })
}

/// The textures of `t` new since the last submit (`Entry::pending`, CPU-backed), taken off
/// `pending_res` and no longer pending, to go up whole, as the submit's selection takes them
/// (`refresh_parts`; the caller takes them off `PENDING`). One `again` says has something to send
/// again (`AGAIN`) stays in `pending_res` for that selection, which joins the two; one not pending
/// any more goes up there if a page of it was written, and a GPU-owned one never (both leave the
/// set, as there).
fn take_new_in(t: &mut Table, again: impl Fn(usize) -> bool) -> Vec<usize> {
    let names = std::mem::take(&mut t.pending_res);
    let mut taken = Vec::new();
    for res in names {
        if again(res) {
            t.pending_res.insert(res);
            continue;
        }
        let Some(e) = t.by_res.get_mut(&res) else { continue };
        if !e.pending || !texture_needs_upload(e.cpu_backed, e.pending, e.gpu_written, || false) {
            continue;
        }
        e.pending = false;
        taken.push(res);
    }
    taken
}

/// `take_new_in` of the textures, as uploads.
fn take_new_textures() -> Vec<Due> {
    let mut t = TEXTURES.lock().unwrap();
    // (lock order as the selection's: `TEXTURES`, then `AGAIN`)
    let waiting = {
        let a = AGAIN.lock().unwrap();
        t.pending_res.iter().copied().filter(|r| a.contains(r)).collect::<BTreeSet<usize>>()
    };
    let taken = take_new_in(&mut t, |r| waiting.contains(&r));
    PENDING.fetch_sub(taken.len(), Ordering::Relaxed);
    let mut todo = Vec::with_capacity(taken.len());
    for res in taken {
        let Some(e) = t.by_res.get(&res) else { continue };
        let p = res as *mut c_void;
        let pages = if e.paged { page_map(e.va, e.extent(), true) } else { None };
        if let Some(r) = unsafe { ID3D12Resource::from_raw_borrowed(&p) } {
            todo.push(Due {
                res: r.clone(),
                device: e.device,
                src: e.src,
                tex: Arc::clone(&e.tex),
                extent: e.extent(),
                states: e.states.clone(),
                known: Arc::clone(&e.known),
                whole: true,
                again: texture_upload::Change::None,
                recheck: Vec::new(),
                target: e.target,
                pages,
                selection: e.upload_selection(),
            });
        }
    }
    todo
}

/// `refresh_parts`, then the title's queue waits for XCL's own uploads it has not waited for.
/// `look`: take the pages written since the last look (not with `XCL_LOOK_SKIP`'s skipped ones);
/// `sample`: the look's counters (`memory_report`).
unsafe fn refresh_once(queue: *mut c_void, look: bool, mut sample: Option<&mut super::sparse::LookSample>) -> super::sparse::PreparationOutcome {
    use super::sparse::PreparationOutcome;
    let mut outcome = refresh_parts(queue, look, sample.as_deref_mut());
    let t_own = look_part_start(&sample);
    if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        let t = super::submit_cost::start();
        if !wait_for_own_uploads(q, None) && matches!(outcome, PreparationOutcome::Ready | PreparationOutcome::RetryRequired) {
            outcome = PreparationOutcome::MappingUnmarked;
        }
        super::submit_cost::part(super::submit_cost::OWN_WAIT, t);
    }
    reclaim_finished_uploads();
    look_part(sample, super::sparse::LP_OWN_WAIT_US, t_own);
    super::upload_split::line();
    outcome
}

/// `XCL_ACTIVITY`: the start of a part of a look that `sample` is measuring (None: no clock read).
#[inline]
fn look_part_start(sample: &Option<&mut super::sparse::LookSample>) -> Option<std::time::Instant> {
    sample.is_some().then(std::time::Instant::now)
}

/// `XCL_ACTIVITY`: the part `field` of the look that began at `t0` (`look_part_start`) is done.
#[inline]
fn look_part(sample: Option<&mut super::sparse::LookSample>, field: usize, t0: Option<std::time::Instant>) {
    if let (Some(sample), Some(t0)) = (sample, t0) {
        sample.add_time(field, t0.elapsed());
    }
}

unsafe fn refresh_parts(queue: *mut c_void, look: bool, mut sample: Option<&mut super::sparse::LookSample>) -> super::sparse::PreparationOutcome {
    let Some(u) = crate::gpu::uma::get() else { return super::sparse::PreparationOutcome::Ready };
    revive_released_shadows();
    let sparse = u.has_sparse();
    if !sparse && CPU_TEXTURES_LEN.load(Ordering::Relaxed) == 0 {
        return super::sparse::PreparationOutcome::Ready;
    }
    let t_recheck = std::time::Instant::now();
    recheck_gpu_view_sources();
    super::file_reads::take_finished();
    super::submit_cost::recheck(t_recheck.elapsed());
    if let Some(sample) = sample.as_deref_mut() {
        sample.add_time(super::sparse::LP_PREPARE_US, t_recheck.elapsed());
    }
    let mut page = 0x1000u32;
    let t_ranges = std::time::Instant::now();
    let made_before = sample.is_some().then(watch_ranges_made);
    LAST_SUBMIT.store(now_us(), Ordering::Relaxed);
    // (frame before `began`, and both before ranges: memory new after that is not in this look)
    let frame = super::present::activity().0;
    let began = now_us();
    let ranges = cached_watch_ranges(u, sample.is_some());
    // (also of a submit without a look: memory that is new is walked from now on)
    if hot_looks() {
        start_walk(&ranges);
    }
    super::submit_cost::ranges(t_ranges.elapsed());
    if let (Some(sample), Some(before)) = (sample.as_deref_mut(), made_before) {
        sample.add_time(super::sparse::LP_RANGES_US, t_ranges.elapsed());
        sample.add(super::sparse::LP_RANGES_MADE, watch_ranges_made().wrapping_sub(before));
    }
    let watch_t0 = std::time::Instant::now();
    // (`XCL_LOOK_STATS=2`: the look's time on the CPU against its wall time, on the submitting thread)
    let cpu_t0 = super::look_stats::deep().then(crate::hle::vm_stats::clocks);
    let mut ahead = 0usize;
    let mut measurement = sample.is_some().then(WatchMeasurement::default);
    // (`XCL_LOOK_OVERLAP`: what needs no written page runs on a thread of its own during the look)
    let side_queue = (look && super::look_overlap::on() && ID3D12CommandQueue::from_raw_borrowed(&queue).is_some()).then_some(queue as usize);
    let mut take_dirty = || DIRTY_BUF.with(|dcell| {
        let mut dirty = dcell.borrow_mut();
        dirty.clear();
        // (`take_hot` leaves what this submit's look takes here)
        LOOK_RUNS.with(|r| *r.borrow_mut() = None);
        // (with a look of its own: what the thread's piece in progress finds is there first)
        let _one = look.then(|| {
            // (`LOOK_WANTS`: `freeze_behind`'s thread lets the look have it first)
            LOOK_WANTS.fetch_add(1, Ordering::SeqCst);
            let one = ONE_LOOK.lock().unwrap_or_else(|e| e.into_inner());
            LOOK_WANTS.fetch_sub(1, Ordering::SeqCst);
            one
        });
        // (a submit without a look of its own takes these too: they are dirty by XCL's account)
        take_known(&mut dirty);
        {
            let mut found = AHEAD.lock().unwrap();
            ahead = found.len();
            dirty.append(&mut found);
        }
        if !look {
            dirty.sort_unstable();
            dirty.dedup();
            return (dirty.len(), std::time::Instant::now(), None);
        }
        if super::look_stats::deep() {
            // (the walk made a block hot since the look before began: written up to a walk pass
            // ago, and only this look takes it)
            let before = last_look().0;
            super::look_stats::walk_stale(before != 0 && WALK_FOUND.load(Ordering::Acquire) >= before);
            super::sparse::note_look();
        }
        note_look_began(began, frame);
        WATCH_BUF.with(|wcell| {
            let mut buf = wcell.borrow_mut();
            if buf.len() < 16384 {
                buf.resize(16384, std::ptr::null_mut());
            }
            if hot_looks() {
                start_look_ahead();
                take_hot(&ranges, &mut buf, &mut dirty, &mut page, measurement.as_mut());
            } else if super::watch_trap::on() {
                // (`XCL_WATCH_HOT=0`: every look covers what is not read-only)
                let mut p = page;
                note_trap_ranges(&ranges);
                begin_looking();
                super::watch_trap::look(&ranges, &mut dirty, |a, n, d| take_written(a, n, &mut buf, d, &mut p, measurement.as_mut()));
                end_looking();
                page = p;
            } else {
                for &(base, size) in ranges.iter() {
                    take_written(base, size, &mut buf, &mut dirty, &mut page, measurement.as_mut());
                }
            }
        });
        dirty.sort_unstable();
        dirty.dedup();
        // (when the look ended: its time, without the wait for a side part after it)
        (dirty.len(), std::time::Instant::now(), cpu_t0.map(|_| crate::hle::vm_stats::clocks()))
    });
    let side = side_queue.map(|q| SideWork { queue: q, ranges: &ranges, out: Mutex::new(None) });
    let side_run = || {
        if let Some(s) = side.as_ref() {
            s.run();
        }
    };
    // (`XCL_LOOK_OVERLAP_LATE`: the side part joined after the submit's own sparse update and page
    // mappings, below; dropped on an early return, which waits for it)
    let mut late_side = None;
    let (dirty_len, look_end, cpu_end) = match side.as_ref() {
        Some(_) if super::look_overlap::late() => {
            let (pending, looked) = super::look_overlap::begin(&side_run, take_dirty);
            late_side = Some(pending);
            looked
        }
        Some(s) => {
            let (looked, how) = super::look_overlap::alongside(&side_run, take_dirty);
            let outcome = s.joined(how, sample.as_deref_mut());
            if matches!(outcome, super::sparse::PreparationOutcome::ExecutedUntracked | super::sparse::PreparationOutcome::MappingUnmarked) {
                return outcome;
            }
            looked
        }
        None => take_dirty(),
    };
    let look_took = look_end.saturating_duration_since(watch_t0);
    let t_diag = super::submit_cost::start();
    let t_look_diag = look_part_start(&sample);
    if look {
        super::sparse::note_watch(look_took, dirty_len);
        note_dirty_regions(u);
        if let (Some(c), Some(e)) = (cpu_t0, cpu_end) {
            super::look_stats::look_cpu(look_took, c, e);
        }
        DIRTY_BUF.with(|d| super::look_stats::look(&d.borrow(), ahead, look_took, CLOSED_AGO.with(|c| c.take())));
        if let Some(measurement) = &measurement {
            note_watch_measurement(&ranges, measurement);
        }
        // (`XCL_LOOK_STATS=2`: the misses and the counterfactual, after the look's time was taken)
        if hot_looks() && super::look_stats::deep() {
            super::look_miss::after_look(hot_block(), hot_for(), |hot, block, gap| {
                let allocations = if merge_across_ranges() { watch_allocations(&ranges) } else { None };
                runs_of_hot_with(hot.iter().copied(), &ranges, allocations.as_deref().map(Vec::as_slice), gap, block).iter().map(|r| r.1 as u64).sum()
            });
        }
    }
    if let Some(sample) = sample.as_deref_mut() {
        super::sparse::note_watch_sample(
            sample,
            look_took,
            dirty_len,
            ranges.iter().fold(0usize, |bytes, range| bytes.saturating_add(range.1)),
            ranges.len(),
        );
    }
    if super::present::trace_frame() {
        // every 600th look: what the CPU's view of a few textures holds now (does the title's
        // data reach the address at all, and is the texture still kept in step?)
        static LOOKS: AtomicU64 = AtomicU64::new(0);
        if LOOKS.fetch_add(1, Ordering::Relaxed) % 600 == 599 {
            let t = TEXTURES.lock().unwrap();
            // 16 samples of 4 KiB over the whole texture (GFX10 keeps the small levels first,
            // level 0 last)
            let content = |e: &Entry| -> usize {
                let size = e.extent();
                // (a texture read through its pages: where they are kept)
                let pages = if e.paged { page_map(e.va, size, false) } else { None };
                let mut sample = [0u8; 4096];
                (0..16usize)
                    .map(|k| e.src + (size.saturating_sub(4096)) * k / 15)
                    .map(|a| match &pages {
                        Some(m) => {
                            m.copy(a, &mut sample);
                            sample.iter().filter(|&&b| b != 0).count()
                        }
                        None => with_title_bytes(a, 4096, |s| s.iter().filter(|&&b| b != 0).count()),
                    })
                    .sum()
            };
            let (mut with, mut without) = (0, 0);
            let mut shown = 0;
            for e in t.by_res.values().filter(|e| e.cpu_backed) {
                let c = content(e);
                if c > 0 { with += 1 } else { without += 1 }
                if c > 0 && shown < 4 {
                    shown += 1;
                    crate::xlog_info!("frame trace: title texture at {:#x} ({} bytes) has data in memory ({c} of 65536 sampled bytes); GPU-written {}", e.va, e.tex.size(), e.gpu_written);
                }
            }
            crate::xlog_info!("frame trace: title textures: {with} with data in memory, {without} all zero; {dirty_len} dirty pages this look");
        }
    }
    super::submit_cost::part(super::submit_cost::DIAG, t_diag);
    look_part(sample.as_deref_mut(), super::sparse::LP_DIAG_US, t_look_diag);
    // the title's own memory: what the CPU wrote goes to its video memory first
    if let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) {
        // (`XCL_LOOK_STATS=2`: the sparse update as a whole, and the lock, scan and upload inside
        // it, which the average line has: the rest is its gates and retries)
        let t_sparse = super::submit_cost::start();
        let t_look_sparse = look_part_start(&sample);
        let phases = t_sparse.map(|_| super::sparse::timing_totals());
        let outcome = DIRTY_BUF.with(|dcell| {
            let dirty = dcell.borrow();
            super::bvh_want::written(&dirty, page as usize);
            retry_sparse_before_execute(super::sparse::PreparationOutcome::RetryRequired, q, &dirty, page as usize, sample.as_deref_mut())
        });
        if let (Some(t_sparse), Some(before)) = (t_sparse, phases) {
            let took = t_sparse.elapsed().as_micros() as u64;
            let after = super::sparse::timing_totals();
            let inside: u64 = (1..4).map(|i| after[i].saturating_sub(before[i])).sum();
            super::submit_cost::count(super::submit_cost::SPARSE, took);
            super::submit_cost::count(super::submit_cost::SPARSE_GATES, took.saturating_sub(inside));
        }
        look_part(sample.as_deref_mut(), super::sparse::LP_SPARSE_US, t_look_sparse);
        if outcome != super::sparse::PreparationOutcome::Ready {
            return outcome;
        }
        let t = super::submit_cost::start();
        let t_look_vram = look_part_start(&sample);
        let mappings_ready = super::vram::before_execute(q);
        super::submit_cost::part(super::submit_cost::VRAM, t);
        look_part(sample.as_deref_mut(), super::sparse::LP_VRAM_US, t_look_vram);
        if let Some(sample) = sample.as_deref_mut() {
            super::sparse::note_vram_now(sample);
        }
        if !mappings_ready {
            return super::sparse::PreparationOutcome::MappingUnmarked;
        }
    }
    // (`XCL_LOOK_OVERLAP_LATE`: the side part is done before anything below reads what it did –
    // the new textures it took off `pending_res`, their `known` pages, the stream recheck's and the
    // unmapped textures' marks – as it was before the submit's own sparse update)
    if let Some(pending) = late_side.take() {
        let how = pending.join();
        if let Some(side) = side.as_ref() {
            let outcome = side.joined(how, sample.as_deref_mut());
            if outcome != super::sparse::PreparationOutcome::Ready {
                let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return outcome };
                let outcome = DIRTY_BUF.with(|dcell| {
                    retry_sparse_before_execute(outcome, q, &dcell.borrow(), page as usize, sample.as_deref_mut())
                });
                if outcome != super::sparse::PreparationOutcome::Ready {
                    return outcome;
                }
                // The retry may have queued new mappings after the foreground pass's wait.
                if !super::vram::before_execute(q) {
                    return super::sparse::PreparationOutcome::MappingUnmarked;
                }
            }
        }
    }
    // a write where a page the queue's page mappings show is kept is a write to the GPU-view pages
    // that show it: the textures read through their pages find it by their own range (sparse had
    // the real addresses above)
    let t_twins = super::submit_cost::start();
    let t_look_twins = look_part_start(&sample);
    let dirty_len = if crate::hle::kernelx::mirrors::any_mapped() {
        DIRTY_BUF.with(|dcell| {
            let mut dirty = dcell.borrow_mut();
            TWINS_BUF.with(|tcell| {
                let mut twins = tcell.borrow_mut();
                twins.clear();
                crate::hle::kernelx::mirrors::views_of_written(&dirty, &mut twins);
                dirty.extend_from_slice(&twins);
            });
            dirty.sort_unstable();
            dirty.dedup();
            dirty.len()
        })
    } else {
        dirty_len
    };
    super::submit_cost::part(super::submit_cost::TWINS, t_twins);
    look_part(sample.as_deref_mut(), super::sparse::LP_TWINS_US, t_look_twins);
    let recheck_frame = {
        let (p, b) = super::present::counters();
        p.max(b)
    };
    let t = super::submit_cost::start();
    let t_look = look_part_start(&sample);
    recheck_streamed_unwatched(&ranges, recheck_frame);
    super::submit_cost::part(super::submit_cost::STREAM, t);
    look_part(sample.as_deref_mut(), super::sparse::LP_STREAM_US, t_look);
    let t = super::submit_cost::start();
    let t_look = look_part_start(&sample);
    take_unmapped();
    super::submit_cost::part(super::submit_cost::UNMAPPED, t);
    look_part(sample.as_deref_mut(), super::sparse::LP_UNMAPPED_US, t_look);
    if dirty_len == 0 && PENDING.load(Ordering::Relaxed) == 0 && !HAS_DISPLACED.load(Ordering::Acquire)
        && AGAIN.lock().unwrap().is_empty() && !retry_ready(std::time::Instant::now())
    {
        return super::sparse::PreparationOutcome::Ready;
    }
    let t_select = super::submit_cost::start();
    let t_look_select = look_part_start(&sample);
    let target = upload_target(ID3D12CommandQueue::from_raw_borrowed(&queue));
    // textures made since the last submit and those with a written page; a reference each
    // while they are uploaded
    let measure_selection = sample.is_some();
    let (todo, selection_measurement): (Vec<Due>, _) = DIRTY_BUF.with(|dcell| {
        let dirty = dcell.borrow();
        let wait_started = measure_selection.then(std::time::Instant::now);
        let mut t = TEXTURES.lock().unwrap();
        let locked_at = wait_started.map(|_| std::time::Instant::now());
        let (mut visited, mut dirty_tests, mut matches, mut retained) = (0usize, 0usize, 0usize, 0usize);
        retry_failed(&mut t, std::time::Instant::now());
        t.expire_displaced(recheck_frame);
        let mut names = t.touched_by(&dirty);
        names.extend(std::mem::take(&mut t.pending_res));
        names.extend(t.displaced.iter().filter(|(_, d)| d.whole).map(|(&r, _)| r));
        HAS_DISPLACED.store(false, Ordering::Release);
        let waiting = std::mem::take(&mut *AGAIN.lock().unwrap());
        names.extend(waiting.iter().copied());
        let mut later = std::collections::BTreeSet::new();
        let mut todo: Vec<(bool, Due)> = Vec::new();
        let Table { by_res, shadowed, displaced, .. } = &mut *t;
        for res in names {
            // (a displaced one, `uncover`: shadowed again but maybe sampled by a draw recorded
            // before, goes up too while it is still mapped)
            let active = by_res.contains_key(&res);
            let (e, whole) = if let Some(e) = by_res.get_mut(&res) {
                let whole = e.pending;
                (e, whole)
            } else if let Some(d) = displaced.get_mut(&res) {
                let Some(e) = shadowed.get_mut(&res).filter(|e| !e.unmapped) else { continue };
                (e, std::mem::take(&mut d.whole))
            } else {
                continue;
            };
            if measure_selection {
                visited += 1;
            }
            let mut again = texture_upload::Change::None;
            let mut recheck = Vec::new();
            if waiting.contains(&res) && e.cpu_backed && !e.gpu_written {
                let (queue, waited) = target.on(e.device);
                match texture_upload::take_again(&e.known, queue, waited) {
                    texture_upload::Again::Now(c) => again = c,
                    texture_upload::Again::NotYet => drop(later.insert(res)),
                    texture_upload::Again::Nothing => {}
                }
                recheck = texture_upload::take_recheck(&e.known, e.src);
            }
            if measure_selection && e.cpu_backed && !whole && !e.gpu_written {
                dirty_tests += 1;
            }
            // (a GPU-owned texture is never uploaded: `texture_needs_upload`)
            let wanted = texture_needs_upload(
                e.cpu_backed,
                whole || again != texture_upload::Change::None || !recheck.is_empty(),
                e.gpu_written,
                || {
                    let i = dirty.partition_point(|&p| p + page as usize <= e.src);
                    dirty.get(i).is_some_and(|&p| p < e.src + e.extent())
                },
            );
            if !wanted {
                continue;
            }
            if measure_selection {
                matches += 1;
            }
            // (a displaced one stays pending: it goes up whole again if it is uncovered)
            if e.pending && active {
                e.pending = false;
                PENDING.fetch_sub(1, Ordering::Relaxed);
            }
            let p = res as *mut c_void;
            // (its pages resolved once, for all reads of this upload)
            let extent = e.extent();
            let pages = if e.paged { page_map(e.va, extent, true) } else { None };
            if let Some(r) = ID3D12Resource::from_raw_borrowed(&p) {
                todo.push((active, Due {
                    res: r.clone(),
                    device: e.device,
                    src: e.src,
                    tex: Arc::clone(&e.tex),
                    extent,
                    states: e.states.clone(),
                    known: Arc::clone(&e.known),
                    whole,
                    again,
                    recheck,
                    target: e.target,
                    pages,
                    selection: e.upload_selection(),
                }));
                if measure_selection {
                    retained += 1;
                }
            }
        }
        AGAIN.lock().unwrap().extend(later);
        drop(t);
        // (displaced ones first: an active one over the same video memory goes up after them)
        todo.sort_by_key(|&(active, _)| active);
        let todo: Vec<Due> = todo.into_iter().map(|(_, d)| d).collect();
        let finished_at = locked_at.map(|_| std::time::Instant::now());
        let measurement = wait_started.zip(locked_at).zip(finished_at).map(|((started, locked), finished)| {
            (locked.duration_since(started), finished.duration_since(locked), visited, dirty_tests, matches, retained)
        });
        (todo, measurement)
    });
    if let (Some(sample), Some((wait, hold, visited, dirty_tests, matches, retained))) = (sample.as_deref_mut(), selection_measurement) {
        super::sparse::note_texture_selection(sample, wait, hold, visited, dirty_tests, matches, retained);
    }
    super::submit_cost::part(super::submit_cost::SELECT, t_select);
    look_part(sample.as_deref_mut(), super::sparse::LP_SELECT_US, t_look_select);
    let t = super::submit_cost::start();
    let t_look = look_part_start(&sample);
    seed_stream_recheck(&todo, &ranges, recheck_frame, &PAGED_PROBE_BUDGET);
    super::submit_cost::part(super::submit_cost::SEED, t);
    look_part(sample.as_deref_mut(), super::sparse::LP_SEED_US, t_look);
    let t_tex = std::time::Instant::now();
    let uploads = todo.len();
    let outcome = DIRTY_BUF.with(|dcell| upload_all(todo, &dcell.borrow(), page as usize, ID3D12CommandQueue::from_raw_borrowed(&queue)));
    super::submit_cost::textures(t_tex.elapsed());
    if let Some(sample) = sample.as_deref_mut() {
        sample.add_time(super::sparse::LP_TEXTURES_US, t_tex.elapsed());
        sample.add(super::sparse::LP_TEXTURES, uploads as u64);
    }
    outcome
}

#[cfg(feature = "texture-selection-bench")]
#[derive(Clone, Copy)]
pub enum TextureSelectionScenario {
    Empty,
    SparsePending,
    AllPending,
    AllGpuWritten,
    OneDirty,
    SparseDirty,
    DenseDirty,
    MixedAliases,
}

#[cfg(feature = "texture-selection-bench")]
struct TextureSelectionBenchEntry {
    src: usize,
    size: usize,
    cpu_backed: bool,
    pending: bool,
    gpu_written: bool,
}

/// CPU-only model of the exact selection predicate and table lock. It deliberately excludes COM
/// retention and uploads: the benchmark separates scan/convoy cost from those Windows operations.
#[cfg(feature = "texture-selection-bench")]
pub struct TextureSelectionBench {
    entries: Mutex<BTreeMap<usize, TextureSelectionBenchEntry>>,
    dirty: Vec<usize>,
    pending: std::sync::atomic::AtomicUsize,
}

#[cfg(feature = "texture-selection-bench")]
impl TextureSelectionBench {
    const PAGE: usize = 0x1000;

    pub fn new(count: usize, scenario: TextureSelectionScenario) -> Self {
        let base = 0x1000_0000usize;
        let mut entries = BTreeMap::new();
        let mut pending = 0;
        for i in 0..count {
            let aliased = matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 16 == 1;
            let alias_group = i - aliased as usize;
            let src = base + alias_group * 2 * Self::PAGE;
            let cpu_backed = !matches!(scenario, TextureSelectionScenario::MixedAliases) || i % 8 != 4;
            let is_pending = matches!(scenario, TextureSelectionScenario::AllPending)
                || matches!(scenario, TextureSelectionScenario::SparsePending) && i % 64 == 0
                || matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 127 == 0;
            let gpu_written = matches!(scenario, TextureSelectionScenario::AllGpuWritten)
                || matches!(scenario, TextureSelectionScenario::MixedAliases) && i % 11 == 0;
            pending += is_pending as usize;
            entries.insert(i + 1, TextureSelectionBenchEntry {
                src,
                size: Self::PAGE + (alias_group % 3) * Self::PAGE,
                cpu_backed,
                pending: is_pending,
                gpu_written,
            });
        }
        let pages = match scenario {
            TextureSelectionScenario::Empty | TextureSelectionScenario::SparsePending | TextureSelectionScenario::AllPending => 0,
            TextureSelectionScenario::OneDirty => 1,
            TextureSelectionScenario::AllGpuWritten | TextureSelectionScenario::SparseDirty | TextureSelectionScenario::MixedAliases => 64,
            TextureSelectionScenario::DenseDirty => 4096,
        };
        let stride = if matches!(scenario, TextureSelectionScenario::DenseDirty) { 1 } else { 31 };
        let mut dirty: Vec<_> = (0..pages).map(|i| base + i * stride * Self::PAGE).collect();
        dirty.sort_unstable();
        Self { entries: Mutex::new(entries), dirty, pending: std::sync::atomic::AtomicUsize::new(pending) }
    }

    #[inline(never)]
    pub fn scan(&self) -> (usize, usize) {
        if self.dirty.is_empty() && self.pending.load(Ordering::Relaxed) == 0 {
            return (0, 0);
        }
        let entries = self.entries.lock().unwrap();
        let mut matches = 0usize;
        let mut checksum = 0usize;
        for (&resource, entry) in entries.iter() {
            if texture_needs_upload(
                entry.cpu_backed,
                entry.pending,
                entry.gpu_written,
                || {
                    let i = self.dirty.partition_point(|&p| p + Self::PAGE <= entry.src);
                    self.dirty.get(i).is_some_and(|&p| p < entry.src + entry.size)
                },
            ) {
                matches += 1;
                checksum ^= resource;
            }
        }
        (matches, checksum)
    }
}

static UNCHANGED: AtomicU64 = AtomicU64::new(0);

/// `XCL_TEXTURE_PARTS=0`: a texture that changed goes up as a whole.
fn upload_parts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TEXTURE_PARTS").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_TEXTURE_SKIP_UNCHANGED=0` uploads what was written without comparing it.
fn unchanged_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TEXTURE_SKIP_UNCHANGED").map_or(true, |v| v.trim() != "0"))
}

/// Frame milestones (relative to last upload or detected content change) at which unwatched
/// textures (e.g. physical-page / `MEM_MAPPED` views that `GetWriteWatch` cannot track) are
/// re-fingerprinted to catch late streaming writes that land after an initial zeroed upload.
const STREAM_RECHECK_MILESTONES: [u64; 5] = [4, 12, 40, 120, 400];
/// Per-slice sample size (start, mid, end -> at most 48 KiB hashed per due texture).
const STREAM_SAMPLE_SLICE: usize = 16 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StreamRecheck {
    base_frame: u64,
    stage: u8,
    /// No known baseline means the first milestone queues a whole upload.
    last_fp: Option<u64>,
}

static STREAM_RECHECK: Mutex<BTreeMap<usize, StreamRecheck>> = Mutex::new(BTreeMap::new());
static LAST_RECHECK_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static STREAM_RECHECK_HITS: AtomicU64 = AtomicU64::new(0);

/// `XCL_TEXTURE_STREAM_RECHECK=0` disables spaced-milestone fingerprinting for unwatched textures.
fn stream_recheck_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_TEXTURE_STREAM_RECHECK").map_or(true, |v| v.trim() != "0"))
}

/// Whether every 4 KiB page of `[src, src + len)` is covered by the sorted, disjoint
/// write-watched spans `watched` (`(base, size)` pairs from `cached_watch_ranges`).
fn range_is_fully_watched(src: usize, len: usize, watched: &[(usize, usize)]) -> bool {
    if len == 0 {
        return true;
    }
    let mut lo = src & !0xFFF;
    let hi = src.saturating_add(len).saturating_add(0xFFF) & !0xFFF;
    if lo >= hi {
        return true;
    }
    let mut i = watched.partition_point(|&(b, s)| b.saturating_add(s) <= lo);
    while lo < hi {
        let Some(&(b, s)) = watched.get(i) else {
            return false;
        };
        if b > lo || s == 0 {
            return false;
        }
        lo = b.saturating_add(s);
        i += 1;
    }
    true
}

/// Bounded (<= 48 KiB) start/mid/end fingerprint of a texture's backing memory, read via
/// `read_committed_in` so uncommitted or concurrently decommitted pages read as zero without faulting.
unsafe fn sample_fingerprint(src: usize, size: usize) -> u64 {
    fingerprint_in(src, size, &[])
}

/// `XCL_TEXTURE_STREAM_LEVELS` (on; `=0` off, and off in tests unless `=1`): the fingerprint of an
/// unwatched 2D texture of one slice also samples the start of each of its levels
/// (`fingerprint_spans`), and one with levels still without pages (`XCL_TEXTURE_LEVEL_PAGES`) stays
/// rechecked after its last milestone (at a spacing that doubles up to 1600 frames:
/// `stream_recheck_target`) instead of being let go after it. The start, middle
/// and end alone lie in the mip tail and level 0 (GFX10 keeps the small levels first and level 0,
/// three quarters of the bytes, last): a level 1-3 the title streams into memory the write watch
/// does not cover changed none of them, and a level streamed after the last milestone (400 frames,
/// over a minute at a world's 5 fps) was never seen, so the level kept no pages and sampled zeros.
fn stream_levels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TEXTURE_STREAM_LEVELS").map_or(!cfg!(test), |v| if cfg!(test) { v.trim() == "1" } else { v.trim() != "0" });
        crate::xlog_info!(
            "D3D12.X: XCL_TEXTURE_STREAM_LEVELS={} - {}",
            on as u8,
            if on {
                "the streamed-texture recheck of unwatched textures samples each level's start, and keeps rechecking a texture with levels still without pages"
            } else {
                "the streamed-texture recheck samples a texture's start, middle and end, and lets it go after its last milestone, as before"
            }
        );
        on
    })
}

/// the most spans `fingerprint_spans` samples (the start, middle and end, and level starts)
const STREAM_SAMPLE_MOST: usize = 11;

/// `stream_levels`: a texture with levels still without pages is rechecked after its last
/// milestone at twice that milestone's spacing, then four times it, and so on up to this many
/// doublings (400 frames: 800, then 1600 from there on). A world keeps tens of thousands of
/// textures with levels it never streams (far away), each kept here as long as it lives: at 1600
/// frames, 20 000 of them are a dozen fingerprints a frame (~2 MB read), not fifty.
const STREAM_OPEN_DOUBLINGS: usize = 2;

/// The frames after `base_frame` at which a recheck entry at `stage` is due: its milestone, and
/// past the last (`stream_levels`' open textures) the last one's spacing doubled per stage past
/// it, `STREAM_OPEN_DOUBLINGS` times at most.
fn stream_recheck_target(stage: u8) -> Option<u64> {
    let n = STREAM_RECHECK_MILESTONES.len();
    match STREAM_RECHECK_MILESTONES.get(stage as usize) {
        Some(&t) => Some(t),
        None => Some(STREAM_RECHECK_MILESTONES[n - 1] << (stage as usize + 1 - n).min(STREAM_OPEN_DOUBLINGS)),
    }
}

/// The spans (offset, length) of a texture of `size` bytes a fingerprint reads: all of it when it
/// is small, else a `STREAM_SAMPLE_SLICE` at its start, middle and end, then one at the start of
/// each of `levels` (from, to; `texture_upload::level_ranges`) that none of those holds already,
/// up to `STREAM_SAMPLE_MOST` in all.
fn fingerprint_spans(size: usize, levels: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if size <= 3 * STREAM_SAMPLE_SLICE {
        return vec![(0, size)];
    }
    let mut spans = vec![(0, STREAM_SAMPLE_SLICE), ((size - STREAM_SAMPLE_SLICE) / 2, STREAM_SAMPLE_SLICE), (size - STREAM_SAMPLE_SLICE, STREAM_SAMPLE_SLICE)];
    for &(from, to) in levels {
        if spans.len() >= STREAM_SAMPLE_MOST {
            break;
        }
        let to = to.min(size);
        if from >= to || spans.iter().any(|&(at, len)| from >= at && from < at + len) {
            continue;
        }
        spans.push((from, STREAM_SAMPLE_SLICE.min(to - from)));
    }
    spans
}

/// The fingerprint of the `fingerprint_spans` of a texture of `size` bytes at `src` with `levels`
/// (none: `sample_fingerprint`'s start, middle and end, the same value as ever).
unsafe fn fingerprint_in(src: usize, size: usize, levels: &[(usize, usize)]) -> u64 {
    if size == 0 {
        return 0;
    }
    use texture_upload::content_hash;
    let map = CommitMap::new(src, size);
    let read = |at: usize, len: usize| {
        let mut out = vec![0u8; len];
        read_committed_in(at, &mut out, map.as_ref());
        out
    };
    let spans = fingerprint_spans(size, levels);
    if let [(0, n)] = spans[..] {
        if n == size {
            return content_hash(&read(src, size));
        }
    }
    let mut mix = Vec::with_capacity(8 * (spans.len() + 1));
    for (at, len) in spans {
        mix.extend_from_slice(&content_hash(&read(src + at, len)).to_le_bytes());
    }
    mix.extend_from_slice(&(size as u64).to_le_bytes());
    content_hash(&mix)
}

/// Starts of the levels that help identify a late mip upload between broader probes.
fn stream_level_ranges(tex: &xg::Texture) -> Vec<(usize, usize)> {
    if !stream_levels() {
        return Vec::new();
    }
    let count = tex.texels().filter(|s| s.depth == 0 && s.array == 1).map_or(0, |s| s.chain.levels.len() as u32);
    texture_upload::level_ranges(tex, &(0..count).collect::<Vec<u32>>())
}

const PAGED_PROBE: usize = 128;
const PAGED_SAMPLE_PAGES: usize = 256;
/// Whole-upload seeds and milestone rechecks share at most 3 MiB of probes each frame.
const PAGED_CHECKS_PER_FRAME: usize = 32;

#[derive(Default)]
struct PagedProbeBudget {
    frame: u64,
    used: usize,
}

impl PagedProbeBudget {
    fn take(&mut self, frame: u64) -> bool {
        if frame < self.frame {
            return false;
        }
        if frame > self.frame {
            *self = Self { frame, used: 0 };
        }
        if self.used == PAGED_CHECKS_PER_FRAME {
            return false;
        }
        self.used += 1;
        true
    }
}

static PAGED_PROBE_BUDGET: Mutex<PagedProbeBudget> = Mutex::new(PagedProbeBudget { frame: 0, used: 0 });

/// Read the resident extent at its physical backing pages, visiting small probes across up
/// to 256 intersecting title pages and at mip starts within the same byte allowance.
unsafe fn paged_fingerprint(src: usize, size: usize, levels: &[(usize, usize)], map: &texture_upload::PageMap) -> u64 {
    use texture_upload::content_hash;
    if size == 0 {
        return 0;
    }
    if size <= 3 * STREAM_SAMPLE_SLICE {
        return texture_upload::read(Some(map), None, src, size, content_hash);
    }
    let mut probe = [0u8; PAGED_PROBE];
    let mut hash = |at, len| {
        let bytes = &mut probe[..len];
        map.copy(at, bytes);
        content_hash(bytes).to_le_bytes()
    };

    const PAGE: usize = crate::hle::kernelx::mirrors::PAGE;
    let end = src.saturating_add(size);
    let first = src & !(PAGE - 1);
    let pages = (end - first).div_ceil(PAGE);
    let level_spans = fingerprint_spans(size, levels);
    let extra = &level_spans[3..];
    let page_count = pages.min(PAGED_SAMPLE_PAGES - extra.len().div_ceil(3));
    let mut mix = Vec::with_capacity((3 * page_count + extra.len() + 1) * 8);
    for k in 0..page_count {
        let page = first + PAGE * (k * (pages - 1) / page_count.saturating_sub(1).max(1));
        let lo = src.max(page);
        let hi = end.min(page.saturating_add(PAGE));
        let len = PAGED_PROBE.min(hi - lo);
        for at in [lo, lo + (hi - lo - len) / 2, hi - len] {
            mix.extend_from_slice(&hash(at, len));
        }
    }
    for &(offset, len) in extra {
        mix.extend_from_slice(&hash(src + offset, PAGED_PROBE.min(len)));
    }
    mix.extend_from_slice(&(size as u64).to_le_bytes());
    content_hash(&mix)
}

/// The seed and its later rechecks fingerprint the same resident bytes through the same view.
unsafe fn stream_fingerprint(src: usize, size: usize, tex: &xg::Texture, map: Option<&texture_upload::PageMap>) -> u64 {
    let levels = stream_level_ranges(tex);
    match map {
        Some(map) => paged_fingerprint(src, size, &levels, map),
        None if levels.is_empty() => sample_fingerprint(src, size),
        None => fingerprint_in(src, size, &levels),
    }
}

/// Record whole-upload baselines. Keep any earlier one when a partial upload or the paged
/// budget leaves no fresh sample. Without a baseline, the first milestone replays it once.
unsafe fn seed_stream_recheck(todo: &[Due], watched: &[(usize, usize)], frame: u64, paged_budget: &Mutex<PagedProbeBudget>) {
    if !stream_recheck_enabled() || todo.is_empty() {
        return;
    }
    let mut seeded = Vec::new();
    let mut paged_allowed = true;
    for d in todo {
        let paged = d.pages.is_some();
        if d.extent == 0 || (!paged && range_is_fully_watched(d.src, d.extent, watched)) || (paged && !d.whole) {
            continue;
        }
        if paged {
            paged_allowed = paged_allowed && paged_budget.lock().unwrap().take(frame);
        }
        let fp = (d.whole && (!paged || paged_allowed))
            .then(|| stream_fingerprint(d.src, d.extent, &d.tex, d.pages.as_deref()));
        seeded.push((d, StreamRecheck { base_frame: frame, stage: 0, last_fp: fp }));
    }
    if seeded.is_empty() {
        return;
    }
    let t = TEXTURES.lock().unwrap();
    let mut g = STREAM_RECHECK.lock().unwrap();
    for (d, state) in seeded {
        let res = d.res.as_raw() as usize;
        let current = t.by_res.get(&res).or_else(|| t.shadowed.get(&res));
        if !current.is_some_and(|e| {
            !e.gpu_written && !e.unmapped && d.selection.matches(e)
                && e.src == d.src && e.extent() == d.extent && e.paged == d.pages.is_some()
        }) {
            continue;
        }
        if state.last_fp.is_some() {
            g.insert(res, state);
        } else {
            g.entry(res).or_insert(state);
        }
    }
}

/// At most once per presented frame, re-fingerprint due unwatched textures at spaced milestones.
unsafe fn recheck_streamed_unwatched(watched: &[(usize, usize)], frame: u64) {
    if !stream_recheck_enabled() {
        return;
    }
    if LAST_RECHECK_FRAME.swap(frame, Ordering::AcqRel) == frame {
        return;
    }
    recheck_streamed_unwatched_at(watched, frame, &PAGED_PROBE_BUDGET);
}

struct StreamProbe {
    res: usize,
    generation: u64,
    src: usize,
    size: usize,
    tex: Arc<xg::Texture>,
    paged_va: Option<usize>,
    expected: StreamRecheck,
}

/// Re-fingerprint due unwatched textures. Entries still waiting for a paged probe retain their
/// current milestone, and a content change restarts the schedule.
unsafe fn recheck_streamed_unwatched_at(watched: &[(usize, usize)], frame: u64, paged_budget: &Mutex<PagedProbeBudget>) {
    let due: Vec<_> = STREAM_RECHECK.lock().unwrap().iter()
        .filter_map(|(&res, &st)| {
            let target = stream_recheck_target(st.stage)?;
            (frame.saturating_sub(st.base_frame) >= target).then_some((res, st))
        })
        .collect();
    if due.is_empty() {
        return;
    }

    let mut check = Vec::new();
    {
        let t = TEXTURES.lock().unwrap();
        let mut g = STREAM_RECHECK.lock().unwrap();
        let mut paged_allowed = true;
        for (res, expected) in due {
            if g.get(&res) != Some(&expected) {
                continue;
            }
            let Some(e) = t.by_res.get(&res) else {
                if !t.shadowed.contains_key(&res) {
                    g.remove(&res);
                }
                continue;
            };
            let size = e.extent();
            if e.gpu_written {
                g.remove(&res);
                continue;
            }
            if e.pending {
                continue;
            }
            if !e.paged && range_is_fully_watched(e.src, size, watched) {
                g.remove(&res);
                continue;
            }
            if e.paged {
                paged_allowed = paged_allowed && paged_budget.lock().unwrap().take(frame);
                if !paged_allowed {
                    continue;
                }
            }
            check.push(StreamProbe {
                res, generation: e.generation, src: e.src, size, tex: Arc::clone(&e.tex),
                paged_va: e.paged.then_some(e.va), expected,
            });
        }
    }
    if check.is_empty() {
        return;
    }

    let last = STREAM_RECHECK_MILESTONES.len() - 1;
    let results: Vec<_> = check.into_iter().map(|probe| {
        let fp = match probe.paged_va {
            Some(va) => page_map(va, probe.size, false).map(|m| stream_fingerprint(va, probe.size, &probe.tex, Some(&m))),
            None => Some(stream_fingerprint(probe.src, probe.size, &probe.tex, None)),
        };
        let open = fp.is_some() && probe.expected.last_fp == fp && probe.expected.stage as usize >= last
            && stream_levels() && super::vram::has_unmapped_levels(probe.res);
        (probe, fp, open)
    }).collect();

    let mut queued = 0u64;
    {
        let mut t = TEXTURES.lock().unwrap();
        let mut g = STREAM_RECHECK.lock().unwrap();
        for (probe, fp, open) in results {
            let Some(e) = t.by_res.get_mut(&probe.res) else { continue };
            if e.generation != probe.generation || e.gpu_written || e.pending
                || e.src != probe.src || e.extent() != probe.size || e.paged.then_some(e.va) != probe.paged_va
            {
                continue;
            }
            let Some(st) = g.get_mut(&probe.res).filter(|st| **st == probe.expected) else { continue };
            let Some(cur_fp) = fp else {
                // Mapping the resource again restarts its whole-upload schedule.
                g.remove(&probe.res);
                continue;
            };
            if st.last_fp != Some(cur_fp) {
                *st = StreamRecheck { base_frame: frame, stage: 0, last_fp: Some(cur_fp) };
                e.pending = true;
                t.pending_res.insert(probe.res);
                PENDING.fetch_add(1, Ordering::Relaxed);
                queued += 1;
            } else {
                st.stage = st.stage.saturating_add(1);
                if st.stage as usize >= STREAM_RECHECK_MILESTONES.len() {
                    if open {
                        st.stage = st.stage.min((STREAM_RECHECK_MILESTONES.len() + STREAM_OPEN_DOUBLINGS - 1) as u8);
                        st.base_frame = frame;
                    } else {
                        g.remove(&probe.res);
                    }
                }
            }
        }
    }
    super::submit_cost::count(super::submit_cost::WHY_STREAM, queued);
    if queued > 0 {
        let total = STREAM_RECHECK_HITS.fetch_add(queued, Ordering::Relaxed) + queued;
        if total == queued || (total.is_power_of_two() && total >= 16) {
            crate::xlog_info!("D3D12.X: title textures: streamed unwatched re-uploads triggered: {total}");
        }
    }
}

/// bytes and textures of one batch at most: a batch's upload buffer is kept at its size, and each GPU
/// copy list stays short enough for the 2 s a driver gives one, when thousands of small textures
/// stream at once
const BATCH_BYTES: usize = 32 << 20;
const BATCH_ITEMS: usize = 256;

/// Whether another upload `(next_dev, next_bytes)` still fits in the current batch of
/// `picked_count` textures totalling `picked_bytes` on `batch_dev`. An empty batch always takes
/// its first upload (even if larger than `BATCH_BYTES`) so progress is guaranteed.
fn batch_fits(picked_count: usize, picked_bytes: usize, batch_dev: usize, next_dev: usize, next_bytes: usize) -> bool {
    picked_count == 0
        || (picked_count < BATCH_ITEMS
            && next_dev == batch_dev
            && picked_bytes.saturating_add(next_bytes) <= BATCH_BYTES)
}

struct QueueUploads {
    fence: ID3D12Fence,
    value: u64,
    in_flight: std::collections::VecDeque<(u64, texture_upload::Job)>,
    bytes: u64,
}

unsafe impl Send for QueueUploads {}

/// bytes of upload buffers in flight on all queues (the sum of `QueueUploads::bytes`), for the
/// memory trace without the queues' locks
static IN_FLIGHT: AtomicU64 = AtomicU64::new(0);

impl Drop for QueueUploads {
    fn drop(&mut self) {
        IN_FLIGHT.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// The bytes of the upload buffers the GPU has not read yet, on all queues (`mem_trace`).
pub(super) fn upload_in_flight_bytes() -> u64 {
    IN_FLIGHT.load(Ordering::Relaxed)
}

type QueueUploadState = Arc<Mutex<Option<QueueUploads>>>;

/// Queue-local serialization for upload retirement. The registry is held only long enough to
/// acquire a strong state lease; driver calls and waits on one title queue do not block another.
static ON_QUEUE: Mutex<BTreeMap<usize, QueueUploadState>> = Mutex::new(BTreeMap::new());

fn queue_upload_state(key: usize) -> QueueUploadState {
    Arc::clone(
        ON_QUEUE
            .lock()
            .unwrap()
            .entry(key)
            .or_insert_with(|| Arc::new(Mutex::new(None))),
    )
}

/// Drop completed uploads cached for a retired title queue after releasing the cache lock, and
/// what it waited for of XCL's own uploads (a queue made later at the same address has waited for
/// none of them).
pub(super) fn forget_queue(id: super::present::QueueId) {
    let raw = id.raw();
    let gone = ON_QUEUE.lock().unwrap().remove(&raw);
    drop(gone);
    let waited = OWN_WAITED.lock().unwrap().remove(&raw);
    drop(waited);
    let known: Vec<texture_upload::Known> = {
        let t = TEXTURES.lock().unwrap();
        t.by_res.values().chain(t.shadowed.values()).map(|e| Arc::clone(&e.known)).collect()
    };
    for k in &known {
        texture_upload::forget_queue(k, raw);
    }
}

/// upload buffers the GPU has not read yet, before a submit waits for it: a moment past the first,
/// in earnest past the second (a title's queue can stand at a wait that another submit ends).
/// `XCL_UPLOAD_INFLIGHT_MB` (256) is the first, the second four times it (512 MB and 2 GB before);
/// both are halved while memory is short (`vram_budget`).
fn in_flight_caps() -> (u64, u64) {
    static CAPS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    let (soft, hard) = *CAPS.get_or_init(|| {
        let soft = texture_upload::env_mb("XCL_UPLOAD_INFLIGHT_MB", 256);
        (soft, soft.saturating_mul(4))
    });
    if super::vram_budget::under_pressure() { (soft / 2, hard / 2) } else { (soft, hard) }
}

/// How long a batch waits for the GPU while more than the soft cap of upload buffers is in flight
/// (`in_flight_caps`): `XCL_UPLOAD_SOFT_WAIT=batch`: up to 20 ms after every batch, as before;
/// `once` (the default): up to 20 ms once in a call of the uploads (`upload_all`; reset there), and
/// the batches after a wait that slept go on without one; `0`: never (the hard cap still waits).
/// A retail title's world had the GPU 1-3 s behind its submits, so past the soft cap each batch
/// of a submit of 1,600 textures could sleep its 20 ms without the GPU giving anything back. What
/// is in flight stays bounded by the hard cap, which waits in earnest as before.
fn soft_wait_ms() -> u64 {
    #[derive(Clone, Copy, PartialEq)]
    enum Mode {
        Batch,
        Once,
        Never,
    }
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    let mode = *MODE.get_or_init(|| {
        let mode = match std::env::var("XCL_UPLOAD_SOFT_WAIT").as_deref().map(str::trim) {
            Ok("batch") => Mode::Batch,
            Ok("0") | Ok("off") | Ok("never") => Mode::Never,
            _ => Mode::Once,
        };
        crate::xlog_info!(
            "title textures: {}",
            match mode {
                Mode::Batch => "XCL_UPLOAD_SOFT_WAIT=batch: every texture upload batch past the soft in-flight cap waits up to 20 ms for the GPU, as before",
                Mode::Once => "a call of the texture uploads waits up to 20 ms for the GPU past the soft in-flight cap once, not after every batch; the hard cap waits as before (XCL_UPLOAD_SOFT_WAIT=batch: every batch, 0: never)",
                Mode::Never => "XCL_UPLOAD_SOFT_WAIT=0: texture upload batches never wait for the GPU past the soft in-flight cap; the hard cap waits as before",
            }
        );
        mode
    });
    match mode {
        Mode::Batch => 20,
        Mode::Once if !SOFT_WAITED.with(|w| w.get()) => 20,
        _ => 0,
    }
}

thread_local! {
    /// a batch of this thread's call of the uploads waited past the soft cap (`soft_wait_ms`)
    static SOFT_WAITED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Give back completed uploads from every queue at most every 100 ms. A quiet queue must
/// relinquish destination mapping pins even when free-buffer aging is disabled.
/// Returns storage released by retirement and idle-buffer aging.
pub(super) fn reclaim_finished_uploads() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let (now, last) = (now_us(), LAST.load(Ordering::Relaxed));
    if now.saturating_sub(last) < 100_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return 0;
    }
    let before = texture_upload::staging_bytes().0;
    let states: Vec<QueueUploadState> = ON_QUEUE.lock().unwrap().values().cloned().collect();
    let mut retired = Vec::new();
    for state in &states {
        // (a queue whose state is held is uploading: its holder gives back what is done)
        let Ok(mut slot) = state.try_lock() else { continue };
        if let Some(q) = slot.as_mut() {
            // (no cap: only those whose fence passed, without waiting)
            retired.extend(unsafe { reclaim(q, u64::MAX, 0) });
        }
    }
    retired.into_iter().for_each(texture_upload::give_back);
    texture_upload::age_out();
    let spares = if texture_upload::lifetimes_on() { read_buffers::age_out() } else { 0 };
    before.saturating_sub(texture_upload::staging_bytes().0) + spares
}

unsafe fn title_queue_for(dev: &ID3D12Device, title: Option<&ID3D12CommandQueue>) -> Option<ID3D12CommandQueue> {
    let q = title?;
    if !super::present::queue_accepts_internal_work(q.as_raw() as usize) {
        return None;
    }
    if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
        return None;
    }
    let mut qd: Option<ID3D12Device> = None;
    q.GetDevice(&mut qd).ok()?;
    (qd?.as_raw() == dev.as_raw()).then(|| q.clone())
}

/// The uploads of `q` the GPU is done with, oldest first, and, while more than `cap` bytes are in
/// flight, the older ones as it gets done with them, for up to `wait_ms`. The caller gives them
/// back (`texture_upload::give_back`) once it no longer holds the queue's state.
unsafe fn reclaim(q: &mut QueueUploads, cap: u64, wait_ms: u64) -> Vec<texture_upload::Job> {
    let mut retired = Vec::new();
    let start = std::time::Instant::now();
    // (a wait for the GPU from its first sleep on, in the stall totals)
    let mut stall = None;
    while let Some(&(v, _)) = q.in_flight.front() {
        let done = super::real::fence_completed(&q.fence);
        if done == u64::MAX {
            // Device removal wakes all monitored fences. It did not complete these uploads.
            break;
        }
        if !texture_upload::upload_completed(done, v) {
            if q.bytes <= cap || start.elapsed().as_millis() as u64 >= wait_ms {
                break;
            }
            stall.get_or_insert_with(|| crate::stall::span(crate::stall::StallKind::GpuWait));
            super::submit_cost::count(super::submit_cost::RECLAIM_SLEEPS, 1);
            super::upload_split::slept();
            // (no event: a wait that gives up would leave its registration behind)
            std::thread::sleep(std::time::Duration::from_micros(500));
            continue;
        }
        let Some((_, job)) = q.in_flight.pop_front() else { break };
        q.bytes -= job.bytes;
        IN_FLIGHT.fetch_sub(job.bytes, Ordering::Relaxed);
        retired.push(job);
    }
    retired
}

/// The queue a submit's uploads go to, by device, and the one it waits for first.
struct Target {
    /// the title's queue, when they go to it
    title: Option<(usize, usize)>,
}

impl Target {
    /// (the queue, the one it has waited for) of uploads for `device`; 0: none.
    fn on(&self, device: usize) -> (usize, usize) {
        let own = QUEUES.lock().unwrap().get(&device).map_or(0, |q| q.as_raw() as usize);
        match self.title {
            Some((q, d)) if d == device => (q, own),
            _ => (own, 0),
        }
    }
}

unsafe fn upload_target(title: Option<&ID3D12CommandQueue>) -> Target {
    let of = |q: &ID3D12CommandQueue| {
        if q.GetDesc().Type != D3D12_COMMAND_LIST_TYPE_DIRECT {
            return None;
        }
        let mut dev: Option<ID3D12Device> = None;
        q.GetDevice(&mut dev).ok()?;
        Some((q.as_raw() as usize, dev?.as_raw() as usize))
    };
    Target { title: title.and_then(of) }
}

/// textures with something to send again (`texture_upload::sent`)
static AGAIN: Mutex<std::collections::BTreeSet<usize>> = Mutex::new(std::collections::BTreeSet::new());

#[derive(Debug)]
enum UploadError {
    MappingUnmarked,
    Other(String),
}

impl From<String> for UploadError {
    fn from(error: String) -> Self {
        Self::Other(error)
    }
}

fn upload_states_in<'t>(table: &'t Table, res: usize, known: &texture_upload::Known, selection: UploadSelection) -> Option<&'t [D3D12_RESOURCE_STATES]> {
    let entry = table.by_res.get(&res).or_else(|| table.shadowed.get(&res))?;
    (selection.matches(entry) && Arc::ptr_eq(&entry.known, known)).then_some(entry.states.as_slice())
}

/// Read the states published by earlier native work in this queue's current submission turn.
/// A replaced entry or one with an intervening write or copy-back drops out of the batch.
pub(super) fn update_upload_states(items: &mut [texture_upload::Item], staged: impl Iterator<Item = usize>) -> Vec<usize> {
    let table = TEXTURES.lock().unwrap();
    let mut stale = Vec::new();
    for index in staged {
        let item = &mut items[index];
        let Some(selection) = item.selection else { continue };
        let states = item.known.as_ref().and_then(|known| upload_states_in(&table, item.res.as_raw() as usize, known, selection));
        if let Some(states) = states {
            item.states.clear();
            item.states.extend_from_slice(states);
        } else {
            stale.push(index);
        }
    }
    stale
}

/// Upload `items` on `queue`, a DIRECT one: the ones that could not be, the bytes of the others and
/// where they went (None: there were none).
unsafe fn submit_on(dev: &ID3D12Device, queue: &ID3D12CommandQueue, items: &mut [texture_upload::Item], own_queue: bool) -> Result<(Vec<(usize, String)>, u64, Option<texture_upload::Sent>), UploadError> {
    // The textures' tile mappings made since the queue last waited for them (a texture made on
    // another thread after `refresh_once`'s wait, or its levels mapped just now by
    // `map_levels_with_texels`): a copy into a tile still unmapped is a copy-engine page fault
    // on NVIDIA (`DmaPageFaultWrite`).
    let t = super::submit_cost::start();
    let t_split = std::time::Instant::now();
    let mappings_ready = super::vram::before_execute(queue);
    super::upload_split::since(super::upload_split::MAPPINGS_NS, t_split);
    super::submit_cost::part(super::submit_cost::SUBMIT_VRAM, t);
    if !mappings_ready {
        return Err(UploadError::MappingUnmarked);
    }
    let key = queue.as_raw() as usize;
    let state = queue_upload_state(key);
    let t_split = std::time::Instant::now();
    let mut slot = state.lock().unwrap();
    super::upload_split::since(super::upload_split::STATE_LOCK_NS, t_split);
    if slot.is_none() {
        // (before anything runs that it would have to follow)
        let fence = dev.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
        *slot = Some(QueueUploads { fence, value: 0, in_flight: std::collections::VecDeque::new(), bytes: 0 });
    }
    let Some(q) = slot.as_mut() else { return Err("no fence for the queue".to_string().into()) };
    let value = q.value.checked_add(1).filter(|&value| value != u64::MAX).ok_or(UploadError::MappingUnmarked)?;
    // (a piece that panicked on the way into the upload buffer: the batch fails before anything
    // is executed and is tried again, `RETRY`, rather than going up with what the buffer held)
    let submitted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| texture_upload::submit_tracked(dev, queue, items)));
    let (failed, f, bytes) = submitted.map_err(|_| "texture upload: filling the upload buffer panicked".to_string())??;
    let Some(f) = f else { return Ok((failed, 0, None)) };
    // (through the PC queue slot: a title's queue may have the console's layout)
    let t_split = std::time::Instant::now();
    let signalled = super::real::native_queue_signal(queue, &q.fence, value);
    super::upload_split::since(super::upload_split::SIGNAL_NS, t_split);
    if let Err(e) = signalled {
        drop(slot);
        // the GPU may still run the list and read the buffer: they stay when it does not get there
        let result = texture::wait(dev, queue);
        let tracked = result.is_ok();
        let _ = texture::drop_after_wait(f, result);
        return Err(if tracked { e.to_string().into() } else { UploadError::MappingUnmarked });
    }
    q.value = value;
    q.bytes += f.bytes;
    IN_FLIGHT.fetch_add(f.bytes, Ordering::Relaxed);
    let sent = texture_upload::Sent { queue: key, fence: q.fence.clone(), value: q.value };
    q.in_flight.push_back((sent.value, f));
    if own_queue {
        // Publish in the producer queue's critical section. The next producer cannot publish
        // a newer value while this one is still pending bookkeeping.
        let prior = OWN_UPLOADS.lock().unwrap().insert(dev.as_raw() as usize, (sent.fence.clone(), sent.value));
        drop(prior);
    }
    super::submit_cost::most(super::submit_cost::IN_FLIGHT_MOST, q.bytes);
    let t = super::submit_cost::start();
    super::upload_split::in_flight(q.bytes);
    let (soft, hard) = in_flight_caps();
    let _ = super::upload_split::take_slept();
    let t_split = std::time::Instant::now();
    let soft_ms = soft_wait_ms();
    let mut retired = reclaim(q, soft, soft_ms);
    if super::upload_split::take_slept() {
        super::upload_split::since(super::upload_split::SOFT_NS, t_split);
        super::upload_split::count(super::upload_split::SOFT_WAITS, 1);
        SOFT_WAITED.with(|w| w.set(true));
    } else if soft_ms == 0 && q.bytes > soft {
        super::upload_split::count(super::upload_split::SOFT_SKIPPED, 1);
    }
    let t_split = std::time::Instant::now();
    retired.extend(reclaim(q, hard, 10_000));
    if super::upload_split::take_slept() {
        super::upload_split::since(super::upload_split::HARD_NS, t_split);
        super::upload_split::count(super::upload_split::HARD_WAITS, 1);
    }
    super::submit_cost::part(super::submit_cost::RECLAIM, t);
    drop(slot);
    let t_split = std::time::Instant::now();
    retired.into_iter().for_each(texture_upload::give_back);
    super::upload_split::since(super::upload_split::GIVE_BACK_NS, t_split);
    Ok((failed, bytes, Some(sent)))
}

type UploadMark = (ID3D12Fence, u64);

/// Each device's private upload fence and latest submitted mark.
static OWN_UPLOADS: Mutex<BTreeMap<usize, UploadMark>> = Mutex::new(BTreeMap::new());
/// Title queue → private fence and value it has actually ordered against.
static OWN_WAITED: Mutex<BTreeMap<usize, UploadMark>> = Mutex::new(BTreeMap::new());

fn own_upload_wait_ready(done: u64, value: u64, enqueue: impl FnOnce() -> bool) -> bool {
    done != u64::MAX && (texture_upload::upload_completed(done, value) || enqueue())
}

unsafe fn wait_for_own_uploads(queue: &ID3D12CommandQueue, device: Option<usize>) -> bool {
    if OWN_UPLOADS.lock().unwrap().is_empty() {
        return true;
    }
    let device = match device {
        Some(device) => device,
        None => {
            let mut device: Option<ID3D12Device> = None;
            if queue.GetDevice(&mut device).is_err() {
                return false;
            }
            let Some(device) = device else { return false };
            device.as_raw() as usize
        }
    };
    let key = queue.as_raw() as usize;
    super::queue_submit::with(key, || {
        let Some((fence, value)) = OWN_UPLOADS.lock().unwrap().get(&device).cloned() else { return true };
        if OWN_WAITED.lock().unwrap().get(&key).is_some_and(|(prior, mark)| prior.as_raw() == fence.as_raw() && *mark >= value) {
            return true;
        }
        let done = super::real::fence_completed(&fence);
        let ready = own_upload_wait_ready(done, value, || {
            if super::real::native_queue_wait(queue, &fence, value).is_err() {
                return false;
            }
            super::list_x::note_internal_wait(key, "texture uploads", &fence, value);
            true
        });
        if ready {
            let prior = OWN_WAITED.lock().unwrap().insert(key, (fence, value));
            drop(prior);
        } else {
            crate::xlog_warn!("texture upload: could not order title queue {key:#x} behind private upload fence {:#x} at {value:#x} (completed {done:#x})", fence.as_raw() as usize);
        }
        ready
    })
}

// ---------------------------------------------------------------------------------------
// uploaded bytes out of the working set
// ---------------------------------------------------------------------------------------

/// `XCL_TRIM_UPLOADED=1` (off by default since own14): otherwise the title's memory under a
/// texture stays in the process's working set after its upload. With it, once the GPU has read an upload (its fence passed) and
/// `TRIM_AFTER` went by, the texture's bytes are taken out of the working set once (`VirtualUnlock`
/// of memory that is not locked: its pages go to the standby list, the page file once RAM is
/// needed) until the next CPU write sends them up again. A retail world held 5 GB of RAM in pages
/// whose copy was on the card, and the own10 run ended at 30.9 of 31.9 GB of RAM in use. Not for a
/// texture the GPU writes (a render target or UAV, or one its work wrote), nor one read through its
/// pages or in a GPU view or the coherent window, nor memory the title wrote lately (`HOT`). A later
/// read (a re-upload, the title's own) takes a soft fault, or a hard one once RAM was needed; what
/// the texture holds is not changed.
fn trim_uploaded_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TRIM_UPLOADED").is_ok_and(|v| v.trim() == "1");
        crate::xlog_info!(
            "title textures: XCL_TRIM_UPLOADED={} – {}",
            u8::from(on),
            if on { "uploaded texture memory the CPU leaves alone is taken out of the working set once the GPU has read it" } else { "uploaded texture memory stays in the working set (=1: taken out once the GPU has read it)" }
        );
        on
    })
}

/// `XCL_TRIM_UPLOADED_PAGES=0`: a texture read through its pages (in a GPU view, `Entry::paged`)
/// leaves the memory its pages are kept at in the working set, as before. Otherwise those pages
/// are taken out too once the GPU has read them, as long as the texture is one the CPU fills (not
/// a render target, nothing the GPU wrote): the world's textures live in GPU views of physical
/// pages, and none of them ever left the working set (own11: 10-12 GB of it).
fn trim_pages_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = trim_uploaded_on() && std::env::var("XCL_TRIM_UPLOADED_PAGES").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "title textures: XCL_TRIM_UPLOADED_PAGES={} – {}",
            u8::from(on),
            if on { "the pages of textures read through them leave the working set once the GPU has read them, as other uploaded memory (0: off)" } else { "the pages of textures read through them stay in the working set" }
        );
        on
    })
}

/// The page spans of a texture read through its pages (`res`): `[p, p + 64 KiB)` for each page
/// kept at `p` (`PageMap::kept_pages`), each with `res` for the check at their trim
/// (`page_trim_left`).
fn page_trims(pages: &texture_upload::PageMap, res: usize) -> Vec<(usize, usize, usize)> {
    const PAGE: usize = crate::hle::kernelx::mirrors::PAGE;
    let mut at: Vec<usize> = pages.kept_pages().collect();
    at.sort_unstable();
    at.dedup();
    at.into_iter().map(|p| (p, p.saturating_add(PAGE), res)).collect()
}

/// Why a texture's pages stay in the working set at their trim (`TRIM_LEFT`'s index), None when
/// they may leave it: it is a render target, the GPU wrote it, or its bytes are not the CPU's.
fn page_trim_left(cpu_backed: bool, target: bool, gpu_written: bool) -> Option<usize> {
    if target {
        Some(LEFT_TARGET)
    } else if gpu_written {
        Some(LEFT_GPU_WRITTEN)
    } else if !cpu_backed {
        Some(LEFT_NOT_CPU)
    } else {
        None
    }
}

/// Uploads whose ranges are taken out of the working set once `fence` reaches `value`.
struct TrimWait {
    fence: ID3D12Fence,
    value: u64,
    /// page-aligned `[lo, hi)`
    ranges: Vec<(usize, usize)>,
    /// the pages of textures read through them: `[lo, hi)` and the texture (`page_trims`)
    pages: Vec<(usize, usize, usize)>,
    at: std::time::Instant,
}

// (a fence is free-threaded)
unsafe impl Send for TrimWait {}

/// Lock order: `TRIM_WAITING` and `TRIMMED` are leaves (taken one at a time, nothing under them), so
/// a submit and kernelx (`note_freed`, `note_unmapped`, with its locks held) may take them.
static TRIM_WAITING: Mutex<std::collections::VecDeque<TrimWait>> = Mutex::new(std::collections::VecDeque::new());
/// the uploads `TRIM_WAITING` keeps; the oldest are dropped past it (their bytes stay)
const TRIM_WAITING_MOST: usize = 4096;
/// ranges `[lo, hi)` (disjoint, page-aligned) taken out of the working set and not written since
static TRIMMED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
/// `TRIMMED` has a range (kernelx's calls ask this, not the lock)
static TRIMMED_ANY: AtomicBool = AtomicBool::new(false);
/// the ranges `TRIMMED` keeps; past it all are forgotten (taken out again at their next upload)
const TRIMMED_MOST: usize = 1 << 16;
/// [bytes taken out of the working set, ranges taken out, ranges left (GPU-written, a view, the
/// coherent window)]
static TRIM_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// the ranges left in the working set by reason (`TRIM_LEFT_NAMES`)
static TRIM_LEFT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
pub(super) const TRIM_LEFT_NAMES: [&str; 7] = ["view", "coherent", "target", "GPU-written", "paged", "not CPU-backed", "hot"];
const LEFT_VIEW: usize = 0;
const LEFT_COHERENT: usize = 1;
const LEFT_TARGET: usize = 2;
const LEFT_GPU_WRITTEN: usize = 3;
const LEFT_PAGED: usize = 4;
const LEFT_NOT_CPU: usize = 5;
const LEFT_HOT: usize = 6;

/// The ranges left in the working set so far by reason (`TRIM_LEFT_NAMES`, `mem_trace`).
pub(super) fn trim_left() -> [u64; 7] {
    std::array::from_fn(|k| TRIM_LEFT[k].load(Ordering::Relaxed))
}
/// the pieces `trim_loop` holds back to try again (a block still hot, past a tick's budget)
static TRIM_HELD: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// the pieces `trim_loop` holds back at most; the oldest are dropped past it (their bytes stay)
const TRIM_HELD_MOST: usize = 4096;
/// smaller ranges are left alone (a call for a page or two)
const TRIM_LEAST: usize = 0x1_0000;
/// the longest piece of one `VirtualUnlock` (the process's memory lock is held while it runs, and
/// the looks' write-watch calls wait for it)
const TRIM_PIECE: usize = 4 << 20;
/// how long after it was sent an upload's memory is left in the working set: a title streams a
/// texture's levels one after another
const TRIM_AFTER: std::time::Duration = std::time::Duration::from_secs(2);
const TRIM_TICK: std::time::Duration = std::time::Duration::from_millis(250);
/// the most bytes taken out in one tick
const TRIM_TICK_MOST: usize = 256 << 20;

/// What was taken out of the working set so far (`mem_trace`): (bytes, ranges, ranges left alone,
/// uploads waiting, with the pieces held back to try again).
pub(super) fn trimmed_stats() -> (u64, u64, u64, usize) {
    let waiting = TRIM_WAITING.try_lock().map_or(0, |q| q.len()) + TRIM_HELD.load(Ordering::Relaxed);
    (TRIM_STATS[0].load(Ordering::Relaxed), TRIM_STATS[1].load(Ordering::Relaxed), TRIM_STATS[2].load(Ordering::Relaxed), waiting)
}

/// The page-aligned inside of `[from, to)`, None when less than `TRIM_LEAST` is left.
fn trim_span(from: usize, to: usize) -> Option<(usize, usize)> {
    let (lo, hi) = (from.checked_next_multiple_of(0x1000)?, to & !0xFFF);
    (hi > lo && hi - lo >= TRIM_LEAST).then_some((lo, hi))
}

/// Whether `[lo, hi)` lies all in the ranges of `map` (disjoint).
#[cfg(test)]
fn trimmed_covers(map: &BTreeMap<usize, usize>, lo: usize, hi: usize) -> bool {
    map.range(..=lo).next_back().is_some_and(|(_, &end)| end >= hi)
}

/// The ranges of `map` (disjoint) that overlap `[lo, hi)`, in order.
fn trimmed_overlaps(map: &BTreeMap<usize, usize>, lo: usize, hi: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = map.range(..hi).rev().take_while(|(_, &z)| z > lo).map(|(&a, &z)| (a, z)).collect();
    out.reverse();
    out
}

/// The pieces of `[lo, hi)` outside `holes` (sorted by their start; they may overlap) into `out`,
/// in order.
fn cut_out(lo: usize, hi: usize, holes: impl IntoIterator<Item = (usize, usize)>, out: &mut Vec<(usize, usize)>) {
    let mut at = lo;
    for (a, z) in holes {
        if z <= at {
            continue;
        }
        if a >= hi {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = z;
        if at >= hi {
            return;
        }
    }
    if at < hi {
        out.push((at, hi));
    }
}

/// `[lo, hi)` into `map`, joined with the ranges it overlaps or touches.
fn trimmed_insert(map: &mut BTreeMap<usize, usize>, mut lo: usize, mut hi: usize) {
    if let Some((&a, &z)) = map.range(..=lo).next_back() {
        if z >= lo {
            lo = a;
            hi = hi.max(z);
        }
    }
    let inside: Vec<(usize, usize)> = map.range(lo..=hi).map(|(&a, &z)| (a, z)).collect();
    for (a, z) in inside {
        map.remove(&a);
        hi = hi.max(z);
    }
    map.insert(lo, hi);
}

/// `[lo, hi)` out of `map`: the ranges it overlaps are cut back to what lies outside it.
fn trimmed_remove(map: &mut BTreeMap<usize, usize>, lo: usize, hi: usize) {
    let first = map.range(..lo).next_back().filter(|(_, &z)| z > lo).map(|(&a, _)| a);
    let hit: Vec<(usize, usize)> = first.into_iter().chain(map.range(lo..hi).map(|(&a, _)| a)).map(|a| (a, map[&a])).collect();
    for (a, z) in hit {
        map.remove(&a);
        if a < lo {
            map.insert(a, lo);
        }
        if z > hi {
            map.insert(hi, z);
        }
    }
}

/// The CPU wrote `[from, to)` or the title freed or unmapped it: taken out of the working set again
/// at its next upload. One atomic load while nothing was taken out.
fn forget_trimmed(from: usize, to: usize) {
    if !TRIMMED_ANY.load(Ordering::Acquire) || to <= from {
        return;
    }
    let mut g = TRIMMED.lock().unwrap();
    trimmed_remove(&mut g, from & !0xFFF, to.next_multiple_of(0x1000));
    TRIMMED_ANY.store(!g.is_empty(), Ordering::Release);
}

/// The title memory `ranges` (from, to) went up to the GPU in work that signals `value` on
/// `fence`: each is taken out of the working set once the fence passed (`trim_uploaded_on`). An
/// upload reads its pages, a whole one all of them, which brings them back into the working set:
/// what was taken out there before is taken out again. Takes only `TRIMMED` and `TRIM_WAITING`,
/// one at a time, so any thread may call it (an upload path of the sparse windows too).
pub(super) fn trim_once_uploaded(fence: &ID3D12Fence, value: u64, ranges: impl IntoIterator<Item = (usize, usize)>) {
    trim_once_uploaded_with(fence, value, ranges, Vec::new());
}

/// `trim_once_uploaded`, with the pages of textures read through them (`page_trims`), which are
/// checked against their texture again at their trim (`XCL_TRIM_UPLOADED_PAGES`).
fn trim_once_uploaded_with(fence: &ID3D12Fence, value: u64, ranges: impl IntoIterator<Item = (usize, usize)>, mut pages: Vec<(usize, usize, usize)>) {
    if !trim_uploaded_on() {
        return;
    }
    let mut spans = Vec::new();
    for (from, to) in ranges {
        let Some((lo, hi)) = trim_span(from, to) else { continue };
        forget_trimmed(lo, hi);
        spans.push((lo, hi));
    }
    pages.retain(|&(lo, hi, _)| trim_span(lo, hi).is_some());
    for &(lo, hi, _) in &pages {
        forget_trimmed(lo, hi);
    }
    if spans.is_empty() && pages.is_empty() {
        return;
    }
    let dropped = {
        let mut q = TRIM_WAITING.lock().unwrap();
        let dropped = if q.len() >= TRIM_WAITING_MOST { q.pop_front() } else { None };
        q.push_back(TrimWait { fence: fence.clone(), value, ranges: spans, pages, at: std::time::Instant::now() });
        dropped
    };
    // (its fence released with no lock held)
    drop(dropped);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("xcl-trim-uploaded".into()).spawn(trim_loop) {
            crate::xlog_warn!("title textures: could not start the thread that trims uploaded memory: {e}");
        }
    });
}

fn trim_loop() {
    // pieces held back to try again, from when: a block still hot (after `TRIM_AFTER`), past a
    // tick's budget (the next tick); the oldest first
    let mut held: std::collections::VecDeque<(usize, usize, std::time::Instant)> = std::collections::VecDeque::new();
    loop {
        std::thread::sleep(TRIM_TICK);
        let now = std::time::Instant::now();
        // (the fences are asked with no lock held: a submit may queue more meanwhile)
        let waits = std::mem::take(&mut *TRIM_WAITING.lock().unwrap());
        let (mut due, mut later) = (Vec::new(), std::collections::VecDeque::new());
        let mut due_pages: Vec<(usize, usize, usize)> = Vec::new();
        for w in waits {
            if now.duration_since(w.at) >= TRIM_AFTER && unsafe { super::real::fence_completed(&w.fence) } >= w.value {
                due.extend(w.ranges);
                due_pages.extend(w.pages);
            } else {
                later.push_back(w);
            }
        }
        // (the pages of a texture that became a target or that the GPU wrote since stay)
        if !due_pages.is_empty() {
            let t = TEXTURES.lock().unwrap();
            for (lo, hi, res) in due_pages {
                let Some(e) = t.by_res.get(&res) else { continue };
                match page_trim_left(e.cpu_backed, e.target, e.gpu_written) {
                    Some(why) => {
                        TRIM_LEFT[why].fetch_add(1, Ordering::Relaxed);
                        TRIM_STATS[2].fetch_add(1, Ordering::Relaxed);
                    }
                    None => due.push((lo, hi)),
                }
            }
        }
        if !later.is_empty() {
            let mut q = TRIM_WAITING.lock().unwrap();
            // (the ones still waiting before those queued meanwhile; the oldest go past the most)
            later.append(&mut q);
            let past = later.len().saturating_sub(TRIM_WAITING_MOST);
            let dropped: Vec<TrimWait> = later.drain(..past).collect();
            *q = later;
            drop(q);
            // (their fences released with no lock held)
            drop(dropped);
        }
        // (pieces held back whose time came, with the uploads due)
        held.retain(|&(lo, hi, from)| {
            let keep = from > now;
            if !keep {
                due.push((lo, hi));
            }
            keep
        });
        if due.is_empty() {
            continue;
        }
        let (wanted, hot) = trim_wanted(due);
        // (a block still hot: tried again once it may have cooled)
        held.extend(hot.into_iter().map(|(lo, hi)| (lo, hi, now + TRIM_AFTER)));
        let mut budget = TRIM_TICK_MOST;
        for (lo, hi) in wanted {
            let cut = hi.min(lo.saturating_add(budget));
            // (past the tick's budget: the next tick)
            if cut < hi {
                held.push_back((cut, hi, now));
            }
            if cut <= lo {
                continue;
            }
            let hi = cut;
            budget -= hi - lo;
            let bytes = unsafe { trim_range(lo, hi) };
            TRIM_STATS[0].fetch_add(bytes as u64, Ordering::Relaxed);
            TRIM_STATS[1].fetch_add(1, Ordering::Relaxed);
            let mut g = TRIMMED.lock().unwrap();
            if g.len() >= TRIMMED_MOST {
                g.clear();
            }
            trimmed_insert(&mut g, lo, hi);
            TRIMMED_ANY.store(true, Ordering::Release);
        }
        // (the oldest held back go past the most: their bytes stay)
        let past = held.len().saturating_sub(TRIM_HELD_MOST);
        held.drain(..past);
        TRIM_HELD.store(held.len(), Ordering::Relaxed);
    }
}

/// The pieces of the upload spans `spans` to take out of the working set, sorted and joined, and
/// those held back for a block the title wrote lately (`HOT`), to try again. A span in a GPU view
/// or the coherent window is left; of the rest, what was taken out since its last write, the
/// textures the GPU writes or that are read through their pages, and the hot blocks are cut out,
/// not the whole range with them: one hot block or one render target among a tick's uploads leaves
/// only itself. One short lock of each of `TRIMMED`, `TEXTURES` and `HOT`, one after another.
fn trim_wanted(mut spans: Vec<(usize, usize)>) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let before = spans.len();
    let uma = crate::gpu::uma::get();
    spans.retain(|&(lo, hi)| match uma {
        Some(u) if u.is_view(lo) || u.is_view(hi - 1) => {
            TRIM_LEFT[LEFT_VIEW].fetch_add(1, Ordering::Relaxed);
            false
        }
        Some(u) if u.is_committed(lo) || u.is_committed(hi - 1) => {
            TRIM_LEFT[LEFT_COHERENT].fetch_add(1, Ordering::Relaxed);
            false
        }
        _ => true,
    });
    let mut left = (before - spans.len()) as u64;
    let mut ranges = join_ranges(spans);
    let cut = |ranges: Vec<(usize, usize)>, holes: &mut dyn FnMut(usize, usize) -> Vec<(usize, usize)>| {
        let mut out = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            cut_out(lo, hi, holes(lo, hi), &mut out);
        }
        out
    };
    {
        let g = TRIMMED.lock().unwrap();
        ranges = cut(ranges, &mut |lo, hi| trimmed_overlaps(&g, lo, hi));
    }
    {
        let t = TEXTURES.lock().unwrap();
        ranges = cut(ranges, &mut |lo, hi| {
            let mut holes: Vec<(usize, usize)> = t
                .active_overlaps(lo, hi)
                .into_iter()
                .filter(|&(_, res, _)| {
                    let why = t.by_res.get(&res).and_then(|e| page_trim_left(e.cpu_backed, e.target, e.gpu_written).or(e.paged.then_some(LEFT_PAGED)));
                    if let Some(why) = why {
                        TRIM_LEFT[why].fetch_add(1, Ordering::Relaxed);
                    }
                    why.is_some()
                })
                .map(|(va, _, end)| (va, end))
                .collect();
            left += holes.len() as u64;
            holes.sort_unstable();
            holes
        });
    }
    let mut hot: Vec<(usize, usize)> = Vec::new();
    {
        let clock = HotClock::now();
        let g = HOT.lock().unwrap();
        if let Some(h) = g.as_ref() {
            let block = hot_block();
            ranges = cut(ranges, &mut |lo, hi| {
                let holes: Vec<(usize, usize)> = h.hot.range(lo & !(block - 1)..hi).filter(|(_, s)| clock.hot(s)).map(|(&b, _)| (b, b + block)).collect();
                for &(a, z) in &holes {
                    let (a, z) = (a.max(lo), z.min(hi));
                    match hot.last_mut() {
                        Some(l) if l.1 == a => l.1 = z,
                        _ => hot.push((a, z)),
                    }
                }
                holes
            });
        }
    }
    if !hot.is_empty() {
        TRIM_LEFT[LEFT_HOT].fetch_add(hot.len() as u64, Ordering::Relaxed);
    }
    if left > 0 {
        TRIM_STATS[2].fetch_add(left, Ordering::Relaxed);
    }
    let big = |&(lo, hi): &(usize, usize)| hi - lo >= TRIM_LEAST;
    (ranges.into_iter().filter(big).collect(), hot.into_iter().filter(big).collect())
}

/// Take the committed pages of `[lo, hi)` out of the working set, a `TRIM_PIECE` at a time, out of
/// the way of the looks' write-watch calls: the bytes asked for.
unsafe fn trim_range(lo: usize, hi: usize) -> usize {
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let (mut p, mut bytes) = (lo, 0usize);
    while p < hi {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.RegionSize == 0 {
            break;
        }
        let end = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(hi);
        if end <= p {
            break;
        }
        // (committed and accessible, no guard page)
        if m.State == MEM_COMMIT && m.Protect & 0xEE != 0 && m.Protect & 0x100 == 0 {
            let mut at = p;
            while at < end {
                // (a look at its write-watch calls goes first; a millisecond at a time, a few at most)
                for _ in 0..8 {
                    if LOOKING.load(Ordering::Relaxed) == 0 {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                let n = (end - at).min(TRIM_PIECE);
                // (memory that is not locked: its pages leave the working set and the call
                // says ERROR_NOT_LOCKED, which is what is wanted)
                let _ = windows_sys::Win32::System::Memory::VirtualUnlock(at as *const c_void, n);
                bytes += n;
                at += n;
            }
        }
        p = end;
    }
    bytes
}

/// The pages `[src, src + size)` lies on that were written since the look that took them last; they
/// stay reported. None for memory that is not watched.
unsafe fn written_pages(src: usize, size: usize) -> Vec<usize> {
    const PAGE: usize = 0x1000;
    let (mut at, end) = (src / PAGE * PAGE, (src + size).next_multiple_of(PAGE));
    let mut out = Vec::new();
    let mut buf = [std::ptr::null_mut::<c_void>(); 512];
    // (the walk stays out of the way, as in a look)
    begin_looking();
    while at < end {
        let (mut n, mut page) = (buf.len(), PAGE as u32);
        if GetWriteWatch(0, at as *const c_void, end - at, buf.as_mut_ptr(), &mut n, &mut page) != 0 {
            break;
        }
        out.extend(buf[..n].iter().map(|&p| p as usize));
        if n < buf.len() {
            break;
        }
        at = buf[n - 1] as usize + PAGE;
    }
    end_looking();
    out
}

/// `XCL_ALL_HOT_TAKEN=0`: `all_hot` asks the hot map, as before. Otherwise it asks what this
/// submit's look took (`LOOK_RUNS`): a block the walk, a commit or a look-ahead round made hot
/// after the look made its runs is in the map, though the look did not take its pages, and the
/// texture went up part as it was and part as it is without the write watch asked for the rest.
fn all_hot_taken() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_ALL_HOT_TAKEN").map_or(true, |v| v.trim() != "0"))
}

thread_local! {
    /// the runs this thread's look took whole for the submit it is preparing (`take_hot`), none
    /// before it looks or when it does not (`XCL_LOOK_SKIP`)
    static LOOK_RUNS: std::cell::RefCell<Option<Vec<(usize, usize)>>> = const { std::cell::RefCell::new(None) };
}

/// textures `all_hot` asked the look's runs for, and those not covered that the hot map called all
/// hot (`XCL_LOOK_STATS=2`)
static ALL_HOT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether `runs` (sorted, disjoint) cover all of `[at, at + len)`.
fn runs_cover(runs: &[(usize, usize)], at: usize, len: usize) -> bool {
    let end = at.saturating_add(len);
    let mut at = at;
    let mut i = runs.partition_point(|&(base, size)| base + size <= at);
    while at < end {
        match runs.get(i) {
            Some(&(base, size)) if base <= at => at = base + size,
            _ => return false,
        }
        i += 1;
    }
    true
}

/// Whether the looks take every block `[src, src + size)` lies in: whether this submit's look took
/// all of it (`all_hot_taken`), or, without a look of its own, whether its blocks are still hot.
fn all_hot(src: usize, size: usize) -> bool {
    if !hot_looks() {
        return true;
    }
    let blocks = || (src & !(hot_block() - 1)..src + size).step_by(hot_block());
    if all_hot_taken() {
        if let Some(covered) = LOOK_RUNS.with(|r| r.borrow().as_deref().map(|runs| runs_cover(runs, src, size))) {
            if super::look_stats::deep() {
                ALL_HOT_STATS[0].fetch_add(1, Ordering::Relaxed);
                let by_map = HOT.lock().unwrap().as_ref().is_some_and(|h| blocks().all(|b| h.hot.contains_key(&b)));
                if !covered && by_map {
                    ALL_HOT_STATS[1].fetch_add(1, Ordering::Relaxed);
                }
            }
            return covered;
        }
        let clock = HotClock::now();
        let g = HOT.lock().unwrap();
        let Some(h) = g.as_ref() else { return false };
        return blocks().all(|b| h.hot.get(&b).is_some_and(|s| clock.hot(s)));
    }
    let g = HOT.lock().unwrap();
    let Some(h) = g.as_ref() else { return false };
    blocks().all(|b| h.hot.contains_key(&b))
}

/// Requeue textures whose backing was unmapped if their generation is still current and they
/// still accept CPU writes. Returns the textures made pending.
fn requeue_generations(table: &mut Table, keys: &[(usize, u64)]) -> Vec<usize> {
    requeue_uploads(table, keys.iter().copied(), |entry, generation| {
        entry.generation == generation && entry.cpu_backed && !entry.gpu_written
    })
}

fn requeue_uploads<T>(table: &mut Table, keys: impl IntoIterator<Item = (usize, T)>, eligible: impl Fn(&Entry, T) -> bool) -> Vec<usize> {
    let mut added = Vec::new();
    for (resource, selection) in keys {
        let Some(entry) = table.by_res.get_mut(&resource) else { continue };
        if !entry.pending && eligible(entry, selection) {
            entry.pending = true;
            added.push(resource);
        }
    }
    for &resource in &added {
        table.pending_res.insert(resource);
    }
    added
}

/// What changed of the textures `todo` (written pages: `dirty`, sorted) goes up, in batches of up to
/// `BATCH_BYTES` and `BATCH_ITEMS` (one list each).
unsafe fn upload_all(mut todo: Vec<Due>, dirty: &[usize], page: usize, title: Option<&ID3D12CommandQueue>) -> super::sparse::PreparationOutcome {
    use super::sparse::PreparationOutcome;
    let mut outcome = PreparationOutcome::Ready;
    let mut prepared_lazy_levels = false;
    static N: AtomicU64 = AtomicU64::new(0);
    // (`XCL_TEXTURE_SPLIT`: what this call did, by part)
    let _split = super::upload_split::Call::begin(todo.len());
    SOFT_WAITED.with(|w| w.set(false));
    // A withdrawn sampled texture (`placements`) the title wrote goes back on the shared pages and
    // up whole; one with still nothing under its first and last page stays off them and is not
    // sent (its copies would go to tiles with no memory).
    let withdrawn = if super::placements::any_withdrawn_sampled() {
        super::placements::withdrawn_sampled_of(&todo.iter().map(|d| d.res.as_raw() as usize).collect::<Vec<_>>())
    } else {
        Vec::new()
    };
    let mut restored_now: Vec<usize> = Vec::new();
    if withdrawn.iter().any(|&w| w) {
        let gone = crate::hle::kernelx::title_page_gone;
        let mut keep = withdrawn.iter();
        todo.retain_mut(|d| {
            if !keep.next().copied().unwrap_or(false) {
                return true;
            }
            let size = d.extent;
            if size > 0 && gone(d.src) && gone(d.src + size - 1) {
                return false;
            }
            if super::placements::restore_sampled(d.res.as_raw() as usize) {
                d.whole = true;
                restored_now.push(d.res.as_raw() as usize);
            }
            true
        });
    }
    // (`XCL_RESTORE_FIRST`: withdrawn textures back on the shared pages go in the first batches,
    // before any soft wait of this call)
    if restore_first_on() && (RESTORE_FIRST_N.load(Ordering::Relaxed) > 0 || !restored_now.is_empty()) {
        let res: Vec<usize> = todo.iter().map(|d| d.res.as_raw() as usize).collect();
        let mut first = take_restore_first(&res);
        for (f, r) in first.iter_mut().zip(&res) {
            *f |= restored_now.contains(r);
        }
        let n = first_where(&mut todo, &first);
        RESTORED_FIRST.fetch_add(n as u64, Ordering::Relaxed);
    }
    let warn = |e: &str| {
        if N.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::xlog_warn!("title texture: upload failed: {e}");
        }
    };
    // The written pages that hold what they held at their texture's last upload are nothing to do:
    // the write watch is per page and a title writes next to its textures (and rewrites what it
    // wrote).
    let t = std::time::Instant::now();
    let mut changes: std::collections::VecDeque<texture_upload::Change> = {
        let pages: Vec<std::borrow::Cow<[usize]>> = todo
            .iter()
            .filter(|d| !d.whole)
            .map(|d| {
                let size = d.extent;
                let (from, to) = (dirty.partition_point(|&p| p + page <= d.src), dirty.partition_point(|&p| p < d.src + size));
                let mine = &dirty[from..to.max(from)];
                // (a look takes the blocks written lately: the others' pages of this texture too, or
                // it would go up in part as it was and in part as it is; not for one read through
                // its pages, whose own address is not watched)
                let peek = !(mine.is_empty() || d.pages.is_some() || all_hot(d.src, size));
                // (`XCL_LOOK_STATS=2`: what these peeks cost the submit)
                let t = (peek && super::look_stats::deep()).then(std::time::Instant::now);
                let also = if peek { written_pages(d.src, size) } else { Vec::new() };
                if let Some(t) = t {
                    super::look_miss::peek(t.elapsed(), size, also.len());
                }
                if d.recheck.is_empty() && also.iter().all(|p| mine.binary_search(p).is_ok()) {
                    return mine.into();
                }
                // (and the pages a mapping changed under it)
                let mut all = [mine, &also, &d.recheck].concat();
                all.sort_unstable();
                all.dedup();
                all.into()
            })
            .collect();
        let written: Vec<texture_upload::Written> = todo
            .iter()
            .filter(|d| !d.whole)
            .zip(&pages)
            .map(|(d, pages)| texture_upload::Written { src: d.src, size: d.extent, dirty: pages, known: &d.known, pages: d.pages.as_deref() })
            .collect();
        let (changes, compared) = texture_upload::changed(&written, unchanged_skip());
        let same = changes.iter().filter(|c| **c == texture_upload::Change::None).count() as u64;
        let before = UNCHANGED.fetch_add(same, Ordering::Relaxed);
        if same > 0 && (before == 0 || (before >= 512 && before.ilog2() != (before + same).ilog2())) {
            crate::xlog_info!("title textures: {} uploads left out so far – the texture's memory held what it held at its last upload", before + same);
        }
        super::submit_cost::textures_compared(written.len(), same as usize, compared, t.elapsed());
        super::upload_split::since(super::upload_split::COMPARE_NS, t);
        super::upload_split::count(super::upload_split::COMPARED, written.len() as u64);
        super::upload_split::count(super::upload_split::UNCHANGED, same);
        changes.into()
    };
    let ready: Vec<(Due, Option<Vec<(usize, usize)>>, usize)> = todo.into_iter().filter_map(|d| {
        let change = if d.whole { texture_upload::Change::All } else { changes.pop_front()? };
        let changed = match texture_upload::join(change, d.again.clone()) {
            texture_upload::Change::None => return None,
            texture_upload::Change::All => None,
            texture_upload::Change::Parts(_) if d.target || !upload_parts() => None,
            texture_upload::Change::Parts(p) => Some(p),
        };
        let size = d.extent;
        // (whole blocks go up, and whole volumes)
        const BLOCK: usize = 0x1_0000;
        let volume = d.tex.texels().is_some_and(|s| s.depth > 0);
        let parts = changed.as_ref().filter(|_| !volume);
        let bytes = parts.map_or(size, |p| p.iter().map(|r| (r.1.div_ceil(BLOCK) - r.0 / BLOCK) * BLOCK).sum::<usize>().min(size));
        Some((d, changed, bytes))
    }).collect();
    // (`XCL_UPLOAD_LEVELS_PARALLEL`: the level checks of all of them at once, on the workers)
    let early = levels_ahead(&ready);
    let mut todo = ready.into_iter().zip(early).peekable();
    while todo.peek().is_some() {
        let (mut items, mut known): (Vec<texture_upload::Item>, Vec<texture_upload::Known>) = (Vec::new(), Vec::new());
        // (per item: its memory, whether it may leave the working set; the pages of those read
        // through them, `XCL_TRIM_UPLOADED_PAGES`, with the item's index)
        let mut trims: Vec<(usize, usize, bool)> = Vec::new();
        let mut page_trim: Vec<(usize, Vec<(usize, usize, usize)>)> = Vec::new();
        let (mut bytes, mut device) = (0usize, 0usize);
        while let Some(((d, mut changed, n), early)) = todo.next_if(|((d, _, n), _)| batch_fits(items.len(), bytes, device, d.device, *n)) {
            device = d.device;
            bytes += n;
            let (mut unmapped, mut skip) = (false, Vec::new());
            // (a level with texels in `skip`: `XCL_SKIP_PAGELESS_TEXELS`)
            let mut pageless = false;
            if super::vram::any_lazy_levels() && super::vram::has_lazy_levels(d.res.as_raw() as usize) {
                let t = super::submit_cost::start();
                // (the queue waits for these mappings before the copies: `vram::before_execute`
                // below; what a level's fresh pages held is another texture's, so all of it goes up)
                prepared_lazy_levels = true;
                // (2D textures of one slice: the raw bytes of the levels the upload touches,
                // `level_texels`; any other, or `XCL_LEVEL_TEXELS=whole`: every level checked in
                // place, `level_texels_in`)
                let levels = match early {
                    Some(levels) => levels,
                    None => {
                        let t_split = std::time::Instant::now();
                        let levels = levels_with_texels(&d, changed.as_deref());
                        super::upload_split::since(super::upload_split::LEVEL_NS, t_split);
                        super::upload_split::count(super::upload_split::LEVELS, 1);
                        levels
                    }
                };
                let t_split = std::time::Instant::now();
                let mapped = map_levels_by(&d.res, &levels);
                super::upload_split::since(super::upload_split::LEVEL_PAGES_NS, t_split);
                if !mapped.is_empty() {
                    if changed.is_some() {
                        super::submit_cost::count(super::submit_cost::WHY_FRESH, 1);
                    }
                    changed = None;
                }
                unmapped = super::vram::has_unmapped_levels(d.res.as_raw() as usize);
                // (lazy levels are of 2D textures of one slice: `plan_item` leaves out no others')
                if unmapped && level_skip_unmapped() && d.tex.texels().is_some_and(|s| s.depth == 0 && s.array == 1) {
                    skip = super::vram::unmapped_levels(d.res.as_raw() as usize);
                    // (a level with texels that got no pages – no memory for them: left out too,
                    // `XCL_SKIP_PAGELESS_TEXELS`; either way all of it at the next write, as
                    // below; `=0`: its copies into tiles with no pages sent now too)
                    if skip.iter().any(|l| levels.contains(&(*l, true))) {
                        if skip_pageless_texels() {
                            note_pageless_texels(&d.res, &skip);
                            pageless = true;
                        } else {
                            skip.clear();
                        }
                    }
                }
                super::submit_cost::part(super::submit_cost::LEVELS, t);
                super::submit_cost::count(super::submit_cost::LEVELS_BYTES, d.extent as u64);
            }
            // (`XCL_LOOK_STATS=2`: whole or in parts, as it goes up)
            super::submit_cost::count(super::submit_cost::UPLOADS, 1);
            match changed {
                None => {
                    super::submit_cost::count(super::submit_cost::WHOLE, 1);
                    super::submit_cost::count(super::submit_cost::WHOLE_BYTES, d.extent as u64);
                }
                Some(_) => super::submit_cost::count(super::submit_cost::PARTS_BYTES, n as u64),
            }
            if pageless {
                // A level with texels got no pages and is left out: nothing of the texture's
                // memory is taken for what the PC texture holds, as with `=0` below, so its next
                // write anywhere sends all of it and the level gets its pages then (a write only
                // into the texture's other levels would otherwise never send that one).
                texture_upload::unknown(&d.known);
                super::submit_cost::count(super::submit_cost::WHY_FORGOTTEN, 1);
            } else if !skip.is_empty() {
                // Its levels without pages are left out of the upload (`Item::unmapped`): their
                // copies would be dropped. What their pages hold is not taken for what the PC
                // texture holds, now and once the upload has read the rest (`unknown_parts`, and
                // the upload's own put-back of the hashes): the next write there goes up, and its
                // level gets its pages then.
                if changed.is_none() {
                    texture_upload::all_sent(&d.known, d.src, d.extent);
                }
                texture_upload::unknown_parts(&d.known, d.src, d.extent, &texture_upload::level_ranges(&d.tex, &skip));
            } else if unmapped {
                // A level left without pages (zeros when looked at above) may get its texels
                // before the copy reads them: the copy to its tiles is dropped, and what it read
                // must not be kept as what the PC texture holds – the next write then looks the
                // same and the level never goes up. The next write sends all of it, and the level
                // gets its pages then.
                texture_upload::unknown(&d.known);
                super::submit_cost::count(super::submit_cost::WHY_FORGOTTEN, 1);
            } else if changed.is_none() {
                // (before its bytes are read: what is written from here on is compared)
                texture_upload::all_sent(&d.known, d.src, d.extent);
            }
            if super::present::trace_frame() && d.extent == d.tex.size() as usize {
                note_content(d.src, &d.res, &subresources_in(d.src, &d.tex, d.pages.as_deref()));
            }
            trims.push((d.src, d.src.saturating_add(d.extent), !d.target && d.pages.is_none()));
            if let Some(pages) = d.pages.as_deref().filter(|_| !d.target && trim_pages_on()) {
                page_trim.push((items.len(), page_trims(pages, d.res.as_raw() as usize)));
            }
            items.push(texture_upload::Item { res: d.res, src: d.src, tex: d.tex, extent: d.extent, states: d.states, changed, known: Some(Arc::clone(&d.known)), selection: Some(d.selection), pages: d.pages, unmapped: skip });
            known.push(d.known);
        }
        let p = device as *mut c_void;
        let Some(dev) = ID3D12Device::from_raw_borrowed(&p) else { continue };
        let t_submit = std::time::Instant::now();
        // (`submit_on` waits for the tile mappings made before it: the level pages mapped above too)
        let done = own_work(|| match title_queue_for(dev, title) {
            Some(q) => {
                // what went up on XCL's own queue first: these may be newer bytes of the same texture
                let t_split = std::time::Instant::now();
                let ordered = wait_for_own_uploads(&q, Some(device));
                super::upload_split::since(super::upload_split::OWN_WAIT_NS, t_split);
                if !ordered {
                    return Err(UploadError::MappingUnmarked);
                }
                submit_on(dev, &q, &mut items, false)
            }
            // not from a compute or copy queue: on XCL's own, which the title's queues wait for
            None => {
                let queue = upload_queue(dev, device)?;
                submit_on(dev, &queue, &mut items, true)
            }
        });
        // (what did not go up is not what the PC texture holds: as a whole at its next write)
        match done {
            Ok((failed, bytes, to)) => {
                for (k, e) in &failed {
                    warn(e);
                    texture_upload::forget(&known[*k]);
                }
                if let Some(to) = to {
                    let waited = QUEUES.lock().unwrap().get(&device).map_or(0, |q| q.as_raw() as usize);
                    for (k, it) in items.iter().enumerate().filter(|(k, _)| !failed.iter().any(|f| f.0 == *k)) {
                        // (XCL's own queue waits for none of the title's)
                        if texture_upload::sent(&known[k], it.changed.as_deref(), &to, if to.queue == waited { 0 } else { waited }) {
                            AGAIN.lock().unwrap().insert(it.res.as_raw() as usize);
                        }
                    }
                    // (its memory leaves the working set once the GPU has read it, `trim_uploaded_on`)
                    let sent = trims.iter().enumerate().filter(|(k, t)| t.2 && !failed.iter().any(|f| f.0 == *k));
                    let pages = page_trim.iter().filter(|(k, _)| !failed.iter().any(|f| f.0 == *k)).flat_map(|(_, p)| p.iter().copied()).collect();
                    trim_once_uploaded_with(&to.fence, to.value, sent.map(|(_, t)| (t.0, t.1)), pages);
                }
                UPLOADS.fetch_add((items.len() - failed.len()) as u64, Ordering::Relaxed);
                super::upload_split::count(super::upload_split::UPLOADED, (items.len() - failed.len()) as u64);
                super::upload_split::count(super::upload_split::BATCHES, 1);
                super::submit_cost::textures_uploaded(items.len() - failed.len(), bytes as usize, t_submit.elapsed());
            }
            Err(e) => {
                match e {
                    UploadError::MappingUnmarked => outcome = PreparationOutcome::MappingUnmarked,
                    UploadError::Other(e) => warn(&e),
                }
                known.iter().for_each(texture_upload::forget);
                // (no memory for a buffer, most likely: again in a moment)
                let at = std::time::Instant::now() + RETRY_AFTER;
                RETRY.lock().unwrap().extend(items.iter().filter_map(|it| {
                    it.selection.map(|selection| (at, it.res.as_raw() as usize, selection))
                }));
            }
        }
    }
    // Preparing lazy levels can map or unmap tiles after the title queue's first Wait.
    if prepared_lazy_levels && outcome == PreparationOutcome::Ready && title.is_some_and(|q| !super::vram::before_execute(q)) {
        return PreparationOutcome::MappingUnmarked;
    }
    outcome
}

/// The levels of `d` (a texture with lazy levels) the upload touches (`changed`: its parts, None:
/// all of it), each with whether it has texels: 2D textures of one slice from the raw bytes of
/// those levels (`level_texels`); any other, or `XCL_LEVEL_TEXELS=whole`: every level checked in
/// place (`level_texels_in`). It only reads the title's memory.
unsafe fn levels_with_texels(d: &Due, changed: Option<&[(usize, usize)]>) -> Vec<(u32, bool)> {
    match level_texels_raw().then(|| level_texels(d.src, &d.tex, d.extent, d.pages.as_deref(), changed)).flatten() {
        Some(levels) => levels,
        None => level_texels_in(d.src, &d.tex, d.extent, d.pages.as_deref()),
    }
}

/// `XCL_UPLOAD_LEVELS_PARALLEL=0`: the level checks of an upload's textures with lazy levels are
/// made one by one on the uploading thread as each goes into its batch, as before. Otherwise all of
/// them at once on the workers (`worker_pool`) before the batches: each reads the levels' bytes
/// until the first that is not zero, the whole level when it holds none (a streamed texture's large
/// levels before they arrive) – on a machine that pages, one hard fault after another on one thread.
fn levels_parallel() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_UPLOAD_LEVELS_PARALLEL").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "title textures: {}",
            if on {
                "the level checks of a submit's texture uploads are made on the copy workers, all at once before the batches (XCL_UPLOAD_LEVELS_PARALLEL=0: one by one on the uploading thread)"
            } else {
                "XCL_UPLOAD_LEVELS_PARALLEL=0: the level checks of the texture uploads are made one by one on the uploading thread"
            }
        );
        on
    })
}

/// `levels_with_texels` of each of `ready` with lazy levels now, made on the workers
/// (`levels_parallel`); None for the others, and for all with fewer than two (the batches then make
/// them as before). Read a moment before the batches instead of as each goes in: what a level holds
/// can change between the check and the copy's read either way, and the batches handle that the
/// same (a level found without texels keeps no pages; what its copy read is not taken for what the
/// PC texture holds, `unknown_parts` / `unknown`, so its next write sends it).
unsafe fn levels_ahead(ready: &[(Due, Option<Vec<(usize, usize)>>, usize)]) -> Vec<Option<Vec<(u32, bool)>>> {
    let mut out: Vec<Option<Vec<(u32, bool)>>> = (0..ready.len()).map(|_| None).collect();
    if ready.len() < 2 || !super::vram::any_lazy_levels() || !levels_parallel() {
        return out;
    }
    let lazy: Vec<usize> = (0..ready.len()).filter(|&k| super::vram::has_lazy_levels(ready[k].0.res.as_raw() as usize)).collect();
    if lazy.len() < 2 {
        return out;
    }
    let t = std::time::Instant::now();
    struct Ready<'a>(&'a [(Due, Option<Vec<(usize, usize)>>, usize)]);
    // SAFETY: the workers only read the title's memory through the textures' layouts and page
    // tables (`levels_with_texels`), as the upload's fill does; the COM pointers are not used
    unsafe impl Sync for Ready<'_> {}
    let shared = Ready(ready);
    let found: Vec<Mutex<Option<Vec<(u32, bool)>>>> = lazy.iter().map(|_| Mutex::new(None)).collect();
    super::worker_pool::run(lazy.len(), &|k| {
        let shared = &shared;
        let (d, changed, _) = &shared.0[lazy[k]];
        let levels = unsafe { levels_with_texels(d, changed.as_deref()) };
        *found[k].lock().unwrap_or_else(|e| e.into_inner()) = Some(levels);
    });
    for (k, f) in lazy.iter().zip(found) {
        out[*k] = f.into_inner().unwrap_or_else(|e| e.into_inner());
    }
    super::upload_split::since(super::upload_split::LEVEL_NS, t);
    super::upload_split::count(super::upload_split::LEVELS, lazy.len() as u64);
    super::upload_split::count(super::upload_split::LEVELS_SHARED, lazy.len() as u64);
    out
}

/// `XCL_LEVEL_SKIP_UNMAPPED=0`: an upload of a texture with levels still without pages copies
/// those levels too (the copies are dropped), and nothing of what its memory holds is kept, so its
/// next write sends all of it, as before.
fn level_skip_unmapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LEVEL_SKIP_UNMAPPED").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_SKIP_PAGELESS_TEXELS` (on; `=0` off): a level with texels that got no pages (none to be
/// had: memory short) is left out of its upload like a level without texels, and nothing of the
/// texture's memory is kept (`texture_upload::unknown`, as before), so its next write anywhere
/// sends all of it and the level gets its pages then. It used to send the
/// whole texture, copies into the tiles with no pages too: tier 2 drops them, but a copy into a
/// tile whose mapping has not run yet is a write page fault on NVIDIA, and these were the copies
/// made exactly when memory was short. Read once.
fn skip_pageless_texels() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_SKIP_PAGELESS_TEXELS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_SKIP_PAGELESS_TEXELS={} - {}",
            on as u8,
            if on {
                "a texture level with texels that got no pages is left out of its upload and sent at its next write"
            } else {
                "a texture with a level with texels that got no pages is uploaded whole, copies into tiles with no pages too, as before"
            }
        );
        on
    })
}

/// A level of `res` with texels got no pages and is left out (`skip_pageless_texels`): counted,
/// a line for the first few and at powers of two.
fn note_pageless_texels(res: &ID3D12Resource, skip: &[u32]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 4 || n.is_power_of_two() {
        crate::xlog_info!("title textures: levels {skip:?} of texture {:#x} got no pages (memory short) and are left out of its upload ({n} such uploads so far)", res.as_raw() as usize);
    }
}

/// textures of batches that could not be uploaded, with their selected ownership, and when
/// they are tried again
static RETRY: Mutex<Vec<(std::time::Instant, usize, UploadSelection)>> = Mutex::new(Vec::new());
const RETRY_AFTER: std::time::Duration = std::time::Duration::from_millis(100);

fn retry_ready(now: std::time::Instant) -> bool {
    RETRY.lock().unwrap().iter().any(|&(at, _, _)| at <= now)
}

/// The selection takes these failed uploads as whole textures under the same table lock, so a
/// stale retry cannot turn into a fresh pending upload if a writer overtakes it.
fn retry_failed(table: &mut Table, now: std::time::Instant) {
    let mut g = RETRY.lock().unwrap();
    if g.is_empty() {
        return;
    }
    let mut due = Vec::new();
    g.retain(|&(at, res, selection)| {
        if at > now {
            return true;
        }
        due.push((res, selection));
        false
    });
    drop(g);
    let added = requeue_uploads(table, due, |entry, selection| selection.matches(entry));
    PENDING.fetch_add(added.len(), Ordering::Relaxed);
    super::submit_cost::count(super::submit_cost::WHY_RETRY, added.len() as u64);
}

/// An upload of `changed` (None: all) of `res`, a texture of the console description `desc` with its
/// bytes in `mem`, on `queue`, waited for: for the test of its barriers under the debug layer.
#[doc(hidden)]
pub unsafe fn upload_and_wait(dev: &ID3D12Device, queue: &ID3D12CommandQueue, res: &ID3D12Resource, desc: &[u8; 0x38], mem: &[u8], states: Vec<D3D12_RESOURCE_STATES>, changed: Option<Vec<(usize, usize)>>) -> Result<(), String> {
    let tex = Arc::new(xg::Texture::new(desc).map_err(|hr| format!("layout {hr:#x}"))?);
    if mem.len() < tex.size() as usize {
        return Err(format!("{} bytes of {}", mem.len(), tex.size()));
    }
    let extent = tex.size() as usize;
    let item = texture_upload::Item { res: res.clone(), src: mem.as_ptr() as usize, tex, extent, states, changed, known: None, selection: None, pages: None, unmapped: Vec::new() };
    let (failed, job, _) = own_work(|| texture_upload::submit(dev, queue, &[item]))?;
    if let Err(error) = texture::wait(dev, queue) {
        return texture::drop_after_wait(job, Err(error));
    }
    job.into_iter().for_each(texture_upload::give_back);
    failed.into_iter().next().map_or(Ok(()), |(_, e)| Err(e))
}

/// (`vram::level_pages`) Before an upload of title texture `r`: its levels with texels in `subs`
/// (its subresources as they go up) get their video memory pages if they have none, and those
/// with pages and no texels now give them back (`vram::unmap_levels`) - a texture placed with
/// lazy levels; any other: nothing to do. A level of zeros has no texels: a streamed
/// texture's larger levels before the title has memory behind them (read as zeros,
/// `read_committed`). It keeps no pages, reads as zeros as it would with them, and its copy goes
/// to tiles that are not mapped, which drops it (tiled resources tier 2). Returns the levels that
/// got pages now (`vram::map_levels`).
#[cfg(test)]
unsafe fn map_levels_from_present(r: &ID3D12Resource, count: usize, present: Vec<u32>) -> Vec<u32> {
    // a level that had texels and has none now: the title took its memory, and it gives back its
    // pages (this upload would only have written zeros to them)
    let zero: Vec<u32> = (0..count as u32).filter(|l| !present.contains(l)).collect();
    super::vram::unmap_levels(r, &zero);
    super::vram::map_levels(r, Some(&present))
}

/// (`vram::level_pages`) Every subresource of title texture `tex` at `va` with whether it has
/// texels, checking each level's tiled bytes in place (`Chain::level_has_nonzero` /
/// `volume_has_nonzero`) without allocating or detiling subresources; for `map_levels_by`.
unsafe fn level_texels_in(va: usize, tex: &xg::Texture, extent: usize, pages: Option<&texture_upload::PageMap>) -> Vec<(u32, bool)> {
    let Some(tex) = tex.texels() else { return Vec::new() };
    let c = &tex.chain;
    let (count, present) = if tex.depth > 0 {
        let present: Vec<u32> = texture_upload::read(pages, None, va, extent.min(tex.size() as usize), |mem| {
            (0..c.levels.len()).filter(|&i| c.volume_has_nonzero(mem, i)).map(|i| i as u32).collect()
        });
        (c.levels.len(), present)
    } else {
        let n = tex.array as usize * c.levels.len();
        let mut present = Vec::new();
        for s in 0..tex.array as usize {
            let read_bytes = if tex.array == 1 { extent.min(c.slice_bytes) } else { c.slice_bytes };
            texture_upload::read(pages, None, va + s * c.slice_bytes, read_bytes, |slice| {
                for i in 0..c.levels.len() {
                    if c.level_has_nonzero(slice, i, s) {
                        present.push((s * c.levels.len() + i) as u32);
                    }
                }
            });
        }
        (n, present)
    };
    (0..count as u32).map(|l| (l, present.contains(&l))).collect()
}

#[cfg(test)]
unsafe fn map_levels_with_texels(r: &ID3D12Resource, subs: &[Subresource]) -> Vec<u32> {
    if !super::vram::has_lazy_levels(r.as_raw() as usize) {
        return Vec::new();
    }
    // (one slice: its subresources are its levels)
    let present: Vec<u32> = subs.iter().enumerate().filter(|(_, s)| !all_zero(&s.data)).map(|(i, _)| i as u32).collect();
    map_levels_from_present(r, subs.len(), present)
}

/// `XCL_LEVEL_TEXELS=whole` (or `detile`, its former name): which levels of a texture with lazy
/// levels have texels is decided from all its levels at each upload of it (`level_texels_in`,
/// upstream's way), instead of from the raw bytes of the levels the upload touches
/// (`level_texels`, which also leaves memory that is not committed unread).
fn level_texels_raw() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_LEVEL_TEXELS").map_or(true, |v| !matches!(v.trim(), "whole" | "detile")))
}

/// The levels of a texture of one slice (`c`, its chain) whose bytes `parts` of it meet (None: all
/// of them), each with whether it has texels: `nonzero` of its bytes (`Chain::level_bytes`; the
/// levels of the mip tail share one block, asked once). A level's texels are its bytes in another
/// order, so it has none when all of them are zero; a byte of padding that is not zero only gives
/// a level pages it did not need.
fn level_texels_by(c: &crate::gpu::tiling::Chain, parts: Option<&[(usize, usize)]>, mut nonzero: impl FnMut(std::ops::Range<usize>) -> bool) -> Vec<(u32, bool)> {
    let mut tail = None;
    let mut out = Vec::new();
    for i in 0..c.levels.len() {
        let r = c.level_bytes(i);
        if parts.is_some_and(|p| p.get(p.partition_point(|x| x.1 <= r.start)).is_none_or(|x| x.0 >= r.end)) {
            continue;
        }
        let has = if c.levels[i].tail.is_some() { *tail.get_or_insert_with(|| nonzero(r)) } else { nonzero(r) };
        out.push((i as u32, has));
    }
    out
}

/// `level_texels_by` of a 2D texture of one slice at `va` (the only kind with lazy levels) from
/// its memory, read through `pages` when it has a table of them: a level's bytes are read until
/// the first word that is not zero, and with its regions asked once (`CommitMap`), memory that is
/// not committed is zero without a read. None for any other texture (`subresources_in` then).
unsafe fn level_texels(va: usize, tex: &xg::Texture, extent: usize, pages: Option<&texture_upload::PageMap>, parts: Option<&[(usize, usize)]>) -> Option<Vec<(u32, bool)>> {
    let map = if pages.is_some() { None } else { CommitMap::new(va, extent) };
    let s = tex.texels().filter(|s| s.depth == 0 && s.array == 1)?;
    const READ: usize = 64 << 10;
    Some(level_texels_by(&s.chain, parts, |r| {
        let end = r.end.min(extent);
        (r.start..end).step_by(READ).any(|from| {
            let (at, len) = (va + from, READ.min(end - from));
            // (in no readable run: zeros)
            if let Some(runs) = map.as_ref().and_then(|m| m.runs.get()) {
                if runs.get(runs.partition_point(|x| x.1 <= at)).is_none_or(|x| x.0 >= at + len) {
                    return false;
                }
            }
            texture_upload::read(pages, map.as_ref(), at, len, |b| !all_zero(b))
        })
    }))
}

/// (`vram::level_pages`) The levels of title texture `r` (lazy levels) in `levels` that have texels
/// get their pages if they have none, and those without give theirs back (a group of levels only
/// when all of its levels are among them): `map_levels_with_texels` for some of its levels.
unsafe fn map_levels_by(r: &ID3D12Resource, levels: &[(u32, bool)]) -> Vec<u32> {
    let present: Vec<u32> = levels.iter().filter(|l| l.1).map(|l| l.0).collect();
    let zero: Vec<u32> = levels.iter().filter(|l| !l.1).map(|l| l.0).collect();
    super::vram::unmap_levels(r, &zero);
    super::vram::map_levels(r, Some(&present))
}

/// Whether every byte of `b` is zero (eight at a time: gigabytes a second where it is).
fn all_zero(b: &[u8]) -> bool {
    let mut words = b.chunks_exact(8);
    words.all(|w| u64::from_ne_bytes(w.try_into().unwrap()) == 0) && words.remainder().iter().all(|&x| x == 0)
}

/// `XCL_TRACE_FRAME`: how much of a title texture's top level is not zero, each time it is
/// uploaded (the first 48 uploads of textures of 64x64 and more).
fn note_content(va: usize, r: &ID3D12Resource, subs: &[texture::Subresource]) {
    static N: AtomicU64 = AtomicU64::new(0);
    let Some(top) = subs.first() else { return };
    let d = unsafe { r.GetDesc() };
    if d.Width < 64 || d.Height < 64 || N.fetch_add(1, Ordering::Relaxed) >= 48 {
        return;
    }
    let nonzero = top.data.iter().filter(|&&b| b != 0).count();
    crate::xlog_info!(
        "frame trace: title texture at {va:#x} ({}x{} format {}) uploaded: {nonzero} of {} bytes of level 0 not zero",
        d.Width,
        d.Height,
        d.Format.0,
        top.data.len()
    );
}

/// `XCL_TRACE_FRAME`: what the GPU holds in each level of the first slice of title texture `res`
/// (read back on XCL's queue; the texture is taken to be in a shader-resource state) against the
/// CPU's view of the memory now. Each texture once, four at most (`XCL_TRACE_PROBES=n`: n).
pub unsafe fn probe_gpu_content(res: usize) {
    static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("XCL_TRACE_PROBES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4));
    {
        let mut g = SEEN.lock().unwrap();
        if g.contains(&res) || g.len() >= most {
            return;
        }
        g.push(res);
    }
    let Some((device, va, tex, gpu_written, paged)) = TEXTURES.lock().unwrap().by_res.get(&res).map(|e| (e.device, e.src, Arc::clone(&e.tex), e.gpu_written, e.paged)) else { return };
    let d = device as *mut c_void;
    let r = res as *mut c_void;
    let (Some(dev), Some(r)) = (ID3D12Device::from_raw_borrowed(&d), ID3D12Resource::from_raw_borrowed(&r)) else { return };
    let rd = r.GetDesc();
    let levels = (rd.MipLevels as usize).clamp(1, 16);
    let mut fps = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); levels];
    let (mut rows, mut row_bytes, mut total) = (vec![0u32; levels], vec![0u64; levels], 0u64);
    dev.GetCopyableFootprints(&rd, 0, levels as u32, 0, Some(fps.as_mut_ptr()), Some(rows.as_mut_ptr()), Some(row_bytes.as_mut_ptr()), Some(&mut total));
    let result = own_work(|| -> Result<Vec<Vec<u8>>, String> {
        let queue = upload_queue(dev, device)?;
        if !super::vram::before_execute(&queue) {
            return Err("could not queue a Signal or Wait for texture page mappings".into());
        }
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|e| e.to_string())?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(|e| e.to_string())?;
        let mut rb: Option<ID3D12Resource> = None;
        dev.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: total,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut rb,
        )
        .map_err(|e| e.to_string())?;
        let rb = rb.ok_or("no readback buffer")?;
        let barrier = |sub: u32, a: D3D12_RESOURCE_STATES, b: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(r), Subresource: sub, StateBefore: a, StateAfter: b }),
            },
        };
        let srv = D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE;
        for (i, fp) in fps.iter().enumerate() {
            list.ResourceBarrier(&[barrier(i as u32, srv, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[barrier(i as u32, D3D12_RESOURCE_STATE_COPY_SOURCE, srv)]);
        }
        list.Close().map_err(|e| e.to_string())?;
        let list = list.cast().map_err(|e| e.to_string())?;
        super::real::native_queue_execute(&queue, &list);
        texture::wait(dev, &queue)?;
        let mut p: *mut c_void = std::ptr::null_mut();
        rb.Map(0, None, Some(&mut p)).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(levels);
        for (i, fp) in fps.iter().enumerate() {
            let mut level = Vec::with_capacity(rows[i] as usize * row_bytes[i] as usize);
            for y in 0..rows[i] as usize {
                level.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(fp.Offset as usize + y * fp.Footprint.RowPitch as usize), row_bytes[i] as usize));
            }
            out.push(level);
        }
        rb.Unmap(0, None);
        Ok(out)
    });
    // (a texture read through its pages: where they are kept, with a table of its own)
    let pages = if paged { page_map(va, tex.size() as usize, false) } else { None };
    let cpu = subresources_in(va, &tex, pages.as_deref());
    match result {
        Ok(gpu) => {
            let nonzero = |b: &[u8]| b.iter().filter(|&&x| x != 0).count();
            let per: Vec<String> = gpu
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let c = cpu.get(i).map_or(&[][..], |s| s.data.as_slice());
                    format!("L{i} {} B: GPU {} not zero, CPU {}, {} equal", g.len(), nonzero(g), nonzero(c), g.iter().zip(c.iter()).filter(|(a, b)| a == b).count())
                })
                .collect();
            crate::xlog_info!(
                "frame trace: GPU content of title texture {res:#x} at {va:#x} ({}x{} format {}, {} mips, GPU-written {gpu_written}): {}; first bytes of level 0 {:02x?}",
                rd.Width,
                rd.Height,
                rd.Format.0,
                rd.MipLevels,
                per.join("; "),
                gpu.first().map_or(&[][..], |g| &g[..g.len().min(16)])
            );
        }
        Err(e) => crate::xlog_warn!("frame trace: GPU content of title texture {res:#x}: {e}"),
    }
}

/// XCL's upload queues made so far.
pub(super) fn upload_queues() -> Vec<ID3D12CommandQueue> {
    QUEUES.lock().unwrap().values().cloned().collect()
}

/// XCL's queue for uploads on `dev`.
unsafe fn upload_queue(dev: &ID3D12Device, device: usize) -> Result<ID3D12CommandQueue, String> {
    let mut q = QUEUES.lock().unwrap();
    if let Some(q) = q.get(&device) {
        return Ok(q.clone());
    }
    let made: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(|e| e.to_string())?;
    q.insert(device, made.clone());
    Ok(made)
}

/// Ranges closer than this are scanned as one. A write-watch call costs ~3.5 µs however little it
/// covers, while 2 GiB of committed pages took 0.8–1.3 ms on Windows 11: an extra call breaks even
/// with scanning roughly 5–9 MiB of gap. Four MiB still joins the 1 MiB-spaced sparse ranges that
/// otherwise made thousands of calls per submit, and leaves more unrelated pages out of the walk
/// (`hot_runs` takes the blocks of these ranges; a 1.5 GiB resident benchmark scanned 2.28x faster
/// at 4 MiB than at 64, #2891). Gap pages may be reported too; uploads still keep to the ranges
/// they track.
const WATCH_GAP: usize = 4 << 20;

#[derive(Clone, Copy)]
struct WatchSpan {
    region: usize,
    start: usize,
    end: usize,
}

/// Clip `wanted` to exact overlap/adjacent spans in the disjoint allocations `regions`, then bridge
/// the smallest gaps toward `target_calls`. This is best effort: allocations are never bridged, so
/// the result has at least one call per touched allocation. Invalid or overflowing allocations are
/// ignored. Production keeps using `watch_ranges` until a Windows measurement establishes a target.
fn plan_watch_ranges(regions: &[(usize, usize)], mut wanted: Vec<(usize, usize)>, target_calls: usize) -> Vec<(usize, usize)> {
    wanted.sort_unstable();
    let mut normalized = Vec::<(usize, usize)>::new();
    for (start, end) in wanted {
        if start >= end {
            continue;
        }
        match normalized.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => normalized.push((start, end)),
        }
    }
    let mut exact = Vec::<WatchSpan>::new();
    for (region, &(base, size)) in regions.iter().enumerate() {
        let Some(end) = base.checked_add(size).filter(|&end| end > base) else { continue };
        let first = normalized.partition_point(|&(_, b)| b <= base);
        for &(a, b) in normalized[first..].iter().take_while(|&&(a, _)| a < end) {
            let (start, stop) = (a.max(base), b.min(end));
            if start >= stop {
                continue;
            }
            match exact.last_mut() {
                Some(last) if last.region == region && start <= last.end => last.end = last.end.max(stop),
                _ => exact.push(WatchSpan { region, start, end: stop }),
            }
        }
    }
    if exact.len() > target_calls {
        let mut gaps: Vec<(usize, usize, usize)> = exact
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0].region == pair[1].region)
            .map(|(i, pair)| (pair[1].start - pair[0].end, pair[0].start, i))
            .collect();
        gaps.sort_unstable();
        let bridge_count = gaps.len().min(exact.len() - target_calls);
        let mut bridge = vec![false; exact.len().saturating_sub(1)];
        for &(_, _, i) in &gaps[..bridge_count] {
            bridge[i] = true;
        }
        let mut coalesced = Vec::<WatchSpan>::new();
        for (i, span) in exact.into_iter().enumerate() {
            match coalesced.last_mut() {
                Some(last) if bridge[i - 1] => last.end = span.end,
                _ => coalesced.push(span),
            }
        }
        exact = coalesced;
    }
    exact.sort_unstable_by_key(|s| (s.start, s.end));
    exact.into_iter().map(|s| (s.start, s.end - s.start)).collect()
}

/// The parts of `wanted` (start, end) inside `regions` (base, size), merged (gaps under
/// `WATCH_GAP` too) and sorted, as (base, size) – each within one region (a write-watch call
/// covers one allocation).
fn watch_ranges(regions: &[(usize, usize)], mut wanted: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    wanted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in wanted {
        match merged.last_mut() {
            Some(last) if a <= last.1.saturating_add(WATCH_GAP) => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    // each region against the merged ranges it meets (sorted and disjoint: a binary search, not
    // a pass over all of them – both lists run to thousands while a game streams)
    let mut out = Vec::new();
    for &(base, size) in regions {
        let end = base + size;
        let first = merged.partition_point(|&(_, b)| b <= base);
        for &(a, b) in merged[first..].iter().take_while(|&&(a, _)| a < end) {
            let (lo, hi) = (a.max(base), b.min(end));
            if lo < hi {
                out.push((lo, hi - lo));
            }
        }
    }
    out.sort_unstable();
    out
}

/// Copy `[src, src + len)` into `dst` without faulting if another thread unmaps or
/// decommits a page concurrently: `ReadProcessMemory` catches the fault in kernel mode and returns
/// `0`. Because Windows may return `read == 0` when a fault occurs later in the span, binary-split
/// failed multi-page ranges at 4 KiB boundaries so all still-committed pages are copied in O(log N)
/// calls and only unreadable pages are zeroed.
unsafe fn copy_committed_region(src: usize, dst: *mut u8, len: usize) {
    use crate::hle::vm_stats::os::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const PAGE: usize = 0x1000;

    unsafe fn copy_rec(proc: *mut c_void, src: usize, dst: *mut u8, len: usize) {
        if len == 0 {
            return;
        }
        let mut read = 0usize;
        if ReadProcessMemory(proc, src as *const c_void, dst as *mut c_void, len, &mut read) != 0 {
            return;
        }
        let read = read.min(len);
        let src = src + read;
        let dst = dst.add(read);
        let len = len - read;
        let page_end = (src & !(PAGE - 1)).saturating_add(PAGE).min(src + len);
        if page_end == src + len {
            std::ptr::write_bytes(dst, 0, len);
            return;
        }
        let mid = ((src + len / 2) & !(PAGE - 1)).max(page_end);
        let left = mid - src;
        copy_rec(proc, src, dst, left);
        copy_rec(proc, mid, dst.add(left), len - left);
    }

    copy_rec(GetCurrentProcess(), src, dst, len);
}

/// The bytes at `at` into `to` in one read, all zeros when it fails: for memory committed whole
/// or not at all (a physical page where it is kept), with no question to Windows about it.
pub(super) unsafe fn copy_or_zeros(at: usize, to: &mut [u8]) {
    use crate::hle::vm_stats::os::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut read = 0usize;
    if ReadProcessMemory(GetCurrentProcess(), at as *const c_void, to.as_mut_ptr() as *mut c_void, to.len(), &mut read) == 0 || read < to.len() {
        to.fill(0);
    }
}

/// `len` bytes at `at`: the committed, readable pages copied, the rest zero (a streaming pool
/// has only some of its pages mapped).
#[cfg(test)]
pub(super) unsafe fn read_committed(at: usize, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    read_committed_into(at, &mut out);
    out
}

/// `read_committed` of `out.len()` bytes at `at` into `out` (every byte of it written).
pub(super) unsafe fn read_committed_into(at: usize, out: &mut [u8]) {
    read_committed_in(at, out, None)
}

/// `XCL_READ_COMMIT_MAP=0`: each read of a texture's memory with holes asks Windows about its
/// regions on its own again, instead of once for the texture (`CommitMap`).
fn commit_map_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_READ_COMMIT_MAP").map_or(true, |v| v.trim() != "0"))
}

/// The readable runs of a texture's memory `[from, to)`, asked of `VirtualQuery` once: at the
/// first read of it that `ReadProcessMemory` refuses, so a texture all in committed memory never
/// asks and reads as it always did. Its bytes are read 64 KiB at a time, and a streamed texture
/// the title has committed only part of cost a refused read and a walk of its regions for every
/// 64 KiB of it. Kept for one upload or one look: a page committed after the walk reads as zeros,
/// as a page committed after its read always did (the title's write there is the next look's), and
/// a page decommitted after it reads as zeros (`copy_committed_region`). Reads outside
/// `[from, to)` do not use it.
pub(super) struct CommitMap {
    from: usize,
    to: usize,
    runs: std::sync::OnceLock<Vec<(usize, usize)>>,
}

impl CommitMap {
    /// The map of `len` bytes at `at`, None with `XCL_READ_COMMIT_MAP=0`. Asks Windows nothing yet.
    pub fn new(at: usize, len: usize) -> Option<Self> {
        commit_map_on().then(|| CommitMap { from: at, to: at.saturating_add(len), runs: std::sync::OnceLock::new() })
    }

    /// The readable runs (sorted, disjoint, neighbours joined), walked at the first call.
    unsafe fn runs(&self) -> &[(usize, usize)] {
        self.runs.get_or_init(|| {
            let mut runs: Vec<(usize, usize)> = Vec::new();
            regions(self.from, self.to, |a, z, readable| match runs.last_mut() {
                _ if !readable => {}
                Some(l) if l.1 == a => l.1 = z,
                _ => runs.push((a, z)),
            });
            runs
        })
    }
}

/// The regions of `[at, limit)` in order as `VirtualQuery` sees them, each (from, to, readable);
/// where it stopped (it cannot say past there).
unsafe fn regions(at: usize, limit: usize, mut each: impl FnMut(usize, usize, bool)) -> usize {
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let (mut p, mut queries) = (at, 0u64);
    while p < limit {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        queries += 1;
        if VirtualQuery(p as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.RegionSize == 0 {
            break;
        }
        let end = (m.BaseAddress as usize).saturating_add(m.RegionSize).min(limit);
        if end <= p {
            break;
        }
        let readable = m.State == MEM_COMMIT && m.Protect & 0xEE != 0 && m.Protect & 0x100 == 0; // R / RW / WC / X-R…, no guard
        each(p, end, readable);
        p = end;
    }
    super::submit_cost::count(super::submit_cost::HOLE_QUERIES, queries);
    p
}

/// `out.len()` bytes at `at` into `out` from the readable `runs` (`CommitMap::runs`), zeros
/// between them.
unsafe fn copy_runs(runs: &[(usize, usize)], at: usize, out: &mut [u8]) {
    let limit = at + out.len();
    let (mut p, mut zeros) = (at, 0usize);
    for &(a, z) in &runs[runs.partition_point(|r| r.1 <= at)..] {
        if a >= limit {
            break;
        }
        let (a, z) = (a.max(at), z.min(limit));
        out[p - at..a - at].fill(0);
        zeros += a - p;
        copy_committed_region(a, out.as_mut_ptr().add(a - at), z - a);
        p = z;
    }
    out[p - at..].fill(0);
    super::submit_cost::count(super::submit_cost::HOLE_ZEROS, (zeros + (limit - p)) as u64);
}

/// `read_committed_into`, with the regions of the texture the bytes are of asked once (`map`).
pub(super) unsafe fn read_committed_in(at: usize, out: &mut [u8], map: Option<&CommitMap>) {
    use crate::hle::vm_stats::os::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let len = out.len();
    let Some(limit) = at.checked_add(len) else { return out.fill(0) };
    // (the coherent window is committed as a whole: no `VirtualQuery`, which sizes a region by
    // walking it)
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), len);
        return;
    }
    // All of it readable (the usual case): one copy. `VirtualQuery` scans from the page asked
    // about to the end of its run of like pages, and the title's memory is a few runs of hundreds
    // of MiB – a 16 KiB texture cost ~120 µs at the start of a 64 MiB run, ~1.3 ms of 512 MiB.
    // `ReadProcessMemory` refuses a range with a page that is not committed, no-access or a guard
    // page (and leaves the guard in place: `title_bytes_leave_guard_pages_alone`). Under Wine
    // that test fails with it (#2844), so there it is region by region.
    let mut read = 0usize;
    if len == 0 {
        return;
    }
    let map = map.filter(|m| at >= m.from && limit <= m.to);
    let wine = crate::util::under_wine();
    // (`XCL_LOOK_STATS=2`: the reads with holes, what they cost – the refused ReadProcessMemory
    // as well as the walk, or the copy by a known map's runs – and on which thread)
    let t_holes = super::submit_cost::start();
    // (a texture known to have holes: by its runs, no refused read)
    if let Some(runs) = map.and_then(|m| m.runs.get()) {
        copy_runs(runs, at, out);
    } else if !wine && ReadProcessMemory(GetCurrentProcess(), at as *const c_void, out.as_mut_ptr() as *mut c_void, len, &mut read) != 0 {
        return;
    } else {
        if !wine {
            super::submit_cost::count(super::submit_cost::HOLE_REFUSED, 1);
        }
        if let Some(m) = map {
            copy_runs(m.runs(), at, out);
        } else {
            // with holes: region by region (a refused `ReadProcessMemory` costs more than the walk; a
            // retail title makes its textures before it maps their memory: 13.6 GB of them went up at
            // 0.5 GB/s while its world loaded when every page was tried on its own)
            let mut zeros = 0usize;
            let p = regions(at, limit, |a, z, readable| {
                if readable {
                    copy_committed_region(a, out.as_mut_ptr().add(a - at), z - a);
                } else {
                    out[a - at..z - at].fill(0);
                    zeros += z - a;
                }
            });
            out[p - at..].fill(0);
            super::submit_cost::count(super::submit_cost::HOLE_ZEROS, (zeros + (limit - p)) as u64);
        }
    }
    if let Some(t) = t_holes {
        let us = t.elapsed().as_micros() as u64;
        super::submit_cost::count(super::submit_cost::HOLE_US, us);
        if crate::hle::vm_stats::is_submitter() {
            super::submit_cost::count(super::submit_cost::HOLE_US_SUBMITTER, us);
        }
    }
}

thread_local! {
    /// Reusable copy of title bytes for `with_title_bytes` (a fresh one per texture cost its
    /// allocation and page faults – as much as the detile of a video frame).
    static TITLE_BYTES: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A `TITLE_BYTES` buffer grown past this is let go after its read (a thread does not keep the
/// size of the largest texture it ever read). With `read_buffers` on (the default) a thread keeps
/// at most `read_buffers::THREAD_KEPT`, and larger reads share its spares.
const TITLE_BYTES_KEPT: usize = 64 << 20;

/// Buffers for reads of the title's memory larger than a thread keeps (`with_title_bytes`).
///
/// Every thread that read a texture kept a buffer of up to 64 MiB for its next read, filled (so
/// resident) memory: the submitting threads, the copy workers and the upload helpers each kept
/// the size of the largest texture they read, for good – hundreds of MB of the process's private
/// memory in 1 - 64 MB blocks that no owner shows. Now a thread keeps up to `THREAD_KEPT` (4 MiB);
/// a larger buffer goes to spares shared by all threads after its read, at most
/// `XCL_READ_BUFFERS_MB` (64) of them, each let go after `AGE` unused (`age_out`, from the submits'
/// reclaim). `XCL_READ_BUFFERS_MB=0`: every thread keeps up to 64 MiB, as before.
pub(super) mod read_buffers {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// what a thread keeps of its own
    pub(in super::super) const THREAD_KEPT: usize = 4 << 20;
    /// how long a spare stays unused
    const AGE: Duration = Duration::from_secs(5);

    struct Spare {
        buf: Vec<u8>,
        since: Instant,
    }

    static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());
    /// bytes of the spares (capacity), and reads that took one / made a buffer
    static BYTES: AtomicU64 = AtomicU64::new(0);
    static TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

    fn parse_mb(v: Option<&str>) -> u64 {
        v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64).saturating_mul(1 << 20)
    }

    /// The most bytes of spares (`XCL_READ_BUFFERS_MB`, 64; 0: off).
    fn cap() -> u64 {
        static CAP: OnceLock<u64> = OnceLock::new();
        *CAP.get_or_init(|| parse_mb(std::env::var("XCL_READ_BUFFERS_MB").ok().as_deref()))
    }

    /// Whether threads keep at most `THREAD_KEPT` and share their larger buffers.
    pub(in super::super) fn on() -> bool {
        cap() > 0
    }

    /// The best spare for a read of `len` bytes (the smallest that holds it), or a new empty one.
    pub(in super::super) fn take(len: usize) -> Vec<u8> {
        let found = {
            let mut g = SPARES.lock().unwrap();
            let best = g.iter().enumerate().filter(|(_, s)| s.buf.capacity() >= len).min_by_key(|(_, s)| s.buf.capacity()).map(|(i, _)| i);
            best.map(|i| g.swap_remove(i).buf)
        };
        match found {
            Some(buf) => {
                BYTES.fetch_sub(buf.capacity() as u64, Ordering::Relaxed);
                TAKEN[0].fetch_add(1, Ordering::Relaxed);
                buf
            }
            None => {
                TAKEN[1].fetch_add(1, Ordering::Relaxed);
                Vec::new()
            }
        }
    }

    /// `buf` is done with: a spare, unless that takes the spares past their cap (the largest go).
    pub(in super::super) fn give_back(buf: Vec<u8>) {
        let mut gone = Vec::new();
        {
            let mut g = SPARES.lock().unwrap();
            BYTES.fetch_add(buf.capacity() as u64, Ordering::Relaxed);
            g.push(Spare { buf, since: Instant::now() });
            gone.extend(over_cap(&mut g, cap()));
        }
        // (freed outside the lock)
        drop(gone);
    }

    /// Take the largest spares out of `g` until it holds at most `cap` bytes.
    fn over_cap(g: &mut Vec<Spare>, cap: u64) -> Vec<Vec<u8>> {
        let mut gone = Vec::new();
        while g.iter().map(|s| s.buf.capacity() as u64).sum::<u64>() > cap {
            let Some(i) = g.iter().enumerate().max_by_key(|(_, s)| s.buf.capacity()).map(|(i, _)| i) else { break };
            let s = g.swap_remove(i);
            BYTES.fetch_sub(s.buf.capacity() as u64, Ordering::Relaxed);
            gone.push(s.buf);
        }
        gone
    }

    /// Take the spares unused for `age` or more at `now` out of `g`.
    fn aged(g: &mut Vec<Spare>, now: Instant, age: Duration) -> Vec<Vec<u8>> {
        let mut gone = Vec::new();
        let mut i = 0;
        while i < g.len() {
            if now.saturating_duration_since(g[i].since) >= age {
                let s = g.swap_remove(i);
                BYTES.fetch_sub(s.buf.capacity() as u64, Ordering::Relaxed);
                gone.push(s.buf);
            } else {
                i += 1;
            }
        }
        gone
    }

    /// Let go of the spares unused for `AGE`; the bytes let go.
    pub(in super::super) fn age_out() -> u64 {
        let gone = aged(&mut SPARES.lock().unwrap(), Instant::now(), AGE);
        gone.iter().map(|b| b.capacity() as u64).sum()
    }

    /// (spare bytes, reads that took a spare, reads that made a buffer)
    pub(in super::super) fn stats() -> (u64, u64, u64) {
        (BYTES.load(Ordering::Relaxed), TAKEN[0].load(Ordering::Relaxed), TAKEN[1].load(Ordering::Relaxed))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn spare(bytes: usize, since: Instant) -> Spare {
            Spare { buf: Vec::with_capacity(bytes), since }
        }

        #[test]
        fn the_spares_keep_to_their_cap_and_age() {
            assert_eq!(parse_mb(None), 64 << 20);
            assert_eq!(parse_mb(Some(" 0 ")), 0);
            assert_eq!(parse_mb(Some("x")), 64 << 20);
            let t0 = Instant::now();
            let mut g = vec![spare(8 << 20, t0), spare(32 << 20, t0), spare(16 << 20, t0 + Duration::from_secs(3))];
            let held: u64 = g.iter().map(|s| s.buf.capacity() as u64).sum();
            BYTES.fetch_add(held, Ordering::Relaxed);
            let gone = over_cap(&mut g, 30 << 20);
            assert_eq!(gone.len(), 1, "the largest goes first");
            assert!(gone[0].capacity() >= 32 << 20);
            assert_eq!(g.len(), 2);
            let gone = aged(&mut g, t0 + Duration::from_secs(5), Duration::from_secs(5));
            assert_eq!(gone.len(), 1, "unused for 5 s");
            assert!(g.len() == 1 && g[0].buf.capacity() >= 16 << 20, "the younger stays");
            assert!(aged(&mut g, t0 + Duration::from_secs(7), Duration::from_secs(5)).is_empty());
            let left: u64 = g.iter().map(|s| s.buf.capacity() as u64).sum();
            BYTES.fetch_sub(left, Ordering::Relaxed);
        }
    }
}

/// `f` of the title's `len` bytes at `at`: where they are in the coherent window (committed as a
/// whole, never decommitted), by the GPU's copy in a GPU_UPLOAD segment of a mixed driver window
/// (CPU reads of that video memory through the BAR are slow), else as `read_committed` reads
/// them, into a buffer reused on this thread – the title can decommit its other memory from
/// another thread at any moment, and a read in place then faults.
pub(super) unsafe fn with_title_bytes<R>(at: usize, len: usize, f: impl FnOnce(&[u8]) -> R) -> R {
    with_title_bytes_in(at, len, None, f)
}

/// `with_title_bytes`, with the regions of the texture the bytes are of asked once (`map`).
pub(super) unsafe fn with_title_bytes_in<R>(at: usize, len: usize, map: Option<&CommitMap>, f: impl FnOnce(&[u8]) -> R) -> R {
    if let Some(bytes) = super::uma_driver::read_vram_bytes(at, len) {
        return f(&bytes);
    }
    if crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(at, len)) {
        return f(std::slice::from_raw_parts(at as *const u8, len));
    }
    TITLE_BYTES.with(|b| match b.try_borrow_mut() {
        Ok(mut tls) => {
            // a read larger than a thread keeps: a spare (`read_buffers`), given back after
            let shared = read_buffers::on() && len > read_buffers::THREAD_KEPT && tls.len() < len;
            let mut buf = if shared { read_buffers::take(len) } else { std::mem::take(&mut *tls) };
            if buf.len() < len {
                if read_buffers::on() {
                    // (no room to spare past the read: what a thread keeps stays under its cap)
                    buf.reserve_exact(len - buf.len());
                }
                buf.resize(len, 0);
            }
            // (`read_committed_into` writes every byte: what an earlier read left does not show
            // through a hole)
            read_committed_in(at, &mut buf[..len], map);
            let r = f(&buf[..len]);
            if shared {
                read_buffers::give_back(buf);
            } else if buf.capacity() <= if read_buffers::on() { read_buffers::THREAD_KEPT } else { TITLE_BYTES_KEPT } {
                *tls = buf;
            }
            r
        }
        Err(_) => {
            let mut v = vec![0u8; len];
            read_committed_in(at, &mut v, map);
            f(&v)
        }
    })
}

/// Every subresource (D3D12 order) of a texture from the title's memory at `va`.
#[cfg(test)]
pub(super) unsafe fn subresources(va: usize, tex: &xg::Texture) -> Vec<Subresource> {
    subresources_in(va, tex, None)
}

/// Every subresource (D3D12 order) of a texture from the title's memory at `va`, read through
/// `pages` when it has a table of them.
unsafe fn subresources_in(va: usize, tex: &xg::Texture, pages: Option<&texture_upload::PageMap>) -> Vec<Subresource> {
    let map = CommitMap::new(va, tex.size() as usize);
    let Some(tex) = tex.texels() else { return Vec::new() };
    let c = &tex.chain;
    let bpe = tex.bpe as usize;
    if tex.depth > 0 {
        return texture_upload::read(pages, map.as_ref(), va, tex.size() as usize, |mem| c.levels.iter().enumerate().map(|(i, l)| Subresource { depth: l.depth, rows: l.height, row_bytes: l.width * bpe, data: c.detile_volume(mem, i) }).collect());
    }
    let mut out = Vec::with_capacity(tex.array as usize * c.levels.len());
    for s in 0..tex.array as usize {
        texture_upload::read(pages, map.as_ref(), va + s * c.slice_bytes, c.slice_bytes, |slice| {
            for (i, l) in c.levels.iter().enumerate() {
                out.push(Subresource { depth: 1, rows: l.height, row_bytes: l.width * bpe, data: c.detile_level(slice, i, s) });
            }
        });
    }
    out
}

/// The bounded part of a mapped D3D12 readback buffer which holds one subresource.
/// `width`, `height`, and `depth` are texels (not format blocks); `size` bounds all reads.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(super) struct ReadbackFootprint {
    pub offset: usize,
    pub size: usize,
    pub row_pitch: usize,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub format: u32,
}

#[derive(Debug, PartialEq, Eq)]
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(super) enum ReverseLayoutError {
    UnsupportedLayout,
    Format,
    Subresource,
    Dimensions,
    RowPitch,
    Footprint,
    Destination,
}

/// Put one exact PC readback footprint back into its XG-tiled subresource. This is deliberately
/// pure: callers own both byte slices, and no resource, queue, title address, or COM object is
/// touched. Metadata planes and format conversions are not reconstructible and fail closed.
#[allow(dead_code)] // Stage 3 seam; queue/readback activation is a later change.
pub(super) fn reverse_layout_subresource(
    tex: &xg::Texture,
    format: u32,
    subresource: u32,
    footprint: ReadbackFootprint,
    readback: &[u8],
    console: &mut [u8],
) -> Result<(), ReverseLayoutError> {
    if tex.main != 0 || tex.planes.len() != 1 {
        return Err(ReverseLayoutError::UnsupportedLayout);
    }
    let (surface, plane_offset) = tex.plane_surface(0).ok_or(ReverseLayoutError::UnsupportedLayout)?;
    let (elem_log2, side) = xg::element(format).ok_or(ReverseLayoutError::Format)?;
    if footprint.format != format || surface.bpe != 1u32 << elem_log2 || surface.side != side {
        return Err(ReverseLayoutError::Format);
    }
    let mips = surface.chain.levels.len();
    let (mip, slice) = if surface.depth > 0 {
        let mip = usize::try_from(subresource).map_err(|_| ReverseLayoutError::Subresource)?;
        if mip >= mips {
            return Err(ReverseLayoutError::Subresource);
        }
        (mip, None)
    } else {
        let total = mips.checked_mul(surface.array as usize).ok_or(ReverseLayoutError::Subresource)?;
        let sub = usize::try_from(subresource).map_err(|_| ReverseLayoutError::Subresource)?;
        if sub >= total {
            return Err(ReverseLayoutError::Subresource);
        }
        (sub % mips, Some(sub / mips))
    };
    let level = &surface.chain.levels[mip];
    let width = (surface.width >> mip).max(1);
    let height = (surface.height >> mip).max(1);
    let depth = if surface.depth > 0 { (surface.depth >> mip).max(1) } else { 1 };
    if footprint.width != width || footprint.height != height || footprint.depth != depth {
        return Err(ReverseLayoutError::Dimensions);
    }
    let row_bytes = level.width.checked_mul(surface.bpe as usize).ok_or(ReverseLayoutError::Footprint)?;
    if level.width != (width as usize).div_ceil(side as usize)
        || level.height != (height as usize).div_ceil(side as usize)
        || level.depth != depth as usize
    {
        return Err(ReverseLayoutError::UnsupportedLayout);
    }
    if footprint.row_pitch < row_bytes || footprint.row_pitch % 256 != 0 || footprint.offset % 512 != 0 {
        return Err(ReverseLayoutError::RowPitch);
    }
    let slice_pitch = footprint.row_pitch.checked_mul(level.height).ok_or(ReverseLayoutError::Footprint)?;
    let last_slice = slice_pitch.checked_mul(level.depth.saturating_sub(1)).ok_or(ReverseLayoutError::Footprint)?;
    let last_row = footprint.row_pitch.checked_mul(level.height.saturating_sub(1)).ok_or(ReverseLayoutError::Footprint)?;
    let used = last_slice.checked_add(last_row).and_then(|n| n.checked_add(row_bytes)).ok_or(ReverseLayoutError::Footprint)?;
    let footprint_end = footprint.offset.checked_add(footprint.size).ok_or(ReverseLayoutError::Footprint)?;
    if used > footprint.size || footprint_end > readback.len() {
        return Err(ReverseLayoutError::Footprint);
    }
    let console_size = usize::try_from(tex.size()).map_err(|_| ReverseLayoutError::Destination)?;
    if console.len() < console_size {
        return Err(ReverseLayoutError::Destination);
    }
    let linear_size = row_bytes
        .checked_mul(level.height)
        .and_then(|n| n.checked_mul(level.depth))
        .ok_or(ReverseLayoutError::Footprint)?;
    let mut linear = Vec::new();
    linear.try_reserve_exact(linear_size).map_err(|_| ReverseLayoutError::Footprint)?;
    linear.resize(linear_size, 0);
    for z in 0..level.depth {
        for y in 0..level.height {
            let from = footprint.offset + z * slice_pitch + y * footprint.row_pitch;
            let to = (z * level.height + y) * row_bytes;
            linear[to..to + row_bytes].copy_from_slice(&readback[from..from + row_bytes]);
        }
    }
    let plane_at = usize::try_from(plane_offset).map_err(|_| ReverseLayoutError::Destination)?;
    if let Some(slice) = slice {
        let at = plane_at
            .checked_add(slice.checked_mul(surface.chain.slice_bytes).ok_or(ReverseLayoutError::Destination)?)
            .ok_or(ReverseLayoutError::Destination)?;
        let end = at.checked_add(surface.chain.slice_bytes).ok_or(ReverseLayoutError::Destination)?;
        let dst = console.get_mut(at..end).ok_or(ReverseLayoutError::Destination)?;
        surface.chain.tile_level(dst, mip, slice, &linear);
    } else {
        let bytes = usize::try_from(surface.size()).map_err(|_| ReverseLayoutError::Destination)?;
        let end = plane_at.checked_add(bytes).ok_or(ReverseLayoutError::Destination)?;
        let dst = console.get_mut(plane_at..end).ok_or(ReverseLayoutError::Destination)?;
        surface.chain.tile_volume(dst, mip, &linear);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(super) struct DownloadSubresource {
    pub subresource: u32,
    pub state: D3D12_RESOURCE_STATES,
    pub footprint: ReadbackFootprint,
}

/// Validate driver footprints against the immutable XG layout and explicit tracked states.
/// The driver may add only the required D3D row/placement alignment, never enlarge the work.
fn validate_download_layout(
    tex: &xg::Texture,
    desc: &D3D12_RESOURCE_DESC,
    format: u32,
    selected: &[(u32, D3D12_RESOURCE_STATES)],
    driver: &[(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)],
) -> Result<(Vec<DownloadSubresource>, usize), String> {
    let surface = tex.texels().ok_or("no texel surface")?;
    let (elem_log2, side) = xg::element(format).ok_or("unsupported texture format")?;
    if tex.main != 0
        || tex.planes.len() != 1
        || surface.bpe != 1u32 << elem_log2
        || surface.side != side
        || desc.Dimension.0 as u32 != tex.dimension()
        || desc.SampleDesc.Count != 1
        || desc.SampleDesc.Quality != 0
        || desc.Format.0 as u32 != format
    {
        return Err("unsupported metadata, samples, or format conversion".into());
    }
    let mips = surface.chain.levels.len();
    let layers = if surface.depth > 0 { surface.depth } else { surface.array };
    if desc.Width != surface.width as u64
        || desc.Height != surface.height
        || desc.DepthOrArraySize as u32 != layers
        || desc.MipLevels as usize != mips
        || selected.is_empty()
        || selected.len() != driver.len()
    {
        return Err("resource shape or selection differs from the retained layout".into());
    }
    let subresources = if surface.depth > 0 { mips } else { mips.checked_mul(surface.array as usize).ok_or("subresource count overflow")? };
    let mut seen = Vec::new();
    seen.try_reserve_exact(subresources).map_err(|_| "cannot allocate download selection")?;
    seen.resize(subresources, false);
    let mut out = Vec::new();
    out.try_reserve_exact(selected.len()).map_err(|_| "cannot allocate download layout")?;
    let mut total = 0usize;
    for (&(subresource, state), &(placed, rows, driver_row_bytes)) in selected.iter().zip(driver) {
        if state.0 < 0 {
            return Err("invalid tracked resource state".into());
        }
        let sub = subresource as usize;
        let (mip, depth) = if surface.depth > 0 {
            if sub >= mips { return Err("subresource out of range".into()) }
            (sub, (surface.depth >> sub).max(1))
        } else {
            let count = mips.checked_mul(surface.array as usize).ok_or("subresource count overflow")?;
            if sub >= count { return Err("subresource out of range".into()) }
            (sub % mips, 1)
        };
        if std::mem::replace(&mut seen[sub], true) { return Err("duplicate subresource".into()) }
        let level = &surface.chain.levels[mip];
        let width = (surface.width >> mip).max(1);
        let height = (surface.height >> mip).max(1);
        let row_bytes = level.width.checked_mul(surface.bpe as usize).ok_or("row size overflow")?;
        let expected_pitch = row_bytes.checked_next_multiple_of(256).ok_or("row pitch overflow")?;
        let expected_offset = total.checked_next_multiple_of(512).ok_or("footprint offset overflow")?;
        if placed.Offset != expected_offset as u64
            || placed.Footprint.Format.0 as u32 != format
            || placed.Footprint.Width != width
            || placed.Footprint.Height != height
            || placed.Footprint.Depth != depth
            || placed.Footprint.RowPitch as usize != expected_pitch
            || rows as usize != level.height
            || driver_row_bytes != row_bytes as u64
            || level.depth != depth as usize
        {
            return Err("driver footprint differs from the exact subresource".into());
        }
        let slice_pitch = expected_pitch.checked_mul(level.height).ok_or("slice pitch overflow")?;
        let used = slice_pitch
            .checked_mul(level.depth.saturating_sub(1))
            .and_then(|n| n.checked_add(expected_pitch.checked_mul(level.height.saturating_sub(1))?))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or("footprint size overflow")?;
        total = expected_offset.checked_add(used).ok_or("download size overflow")?;
        out.push(DownloadSubresource {
            subresource,
            state,
            footprint: ReadbackFootprint { offset: expected_offset, size: used, row_pitch: expected_pitch, width, height, depth, format },
        });
    }
    Ok((out, total))
}

struct DownloadObjects {
    _source: ID3D12Resource,
    readback: ID3D12Resource,
    _allocator: ID3D12CommandAllocator,
    list: ID3D12CommandList,
    _queue: ID3D12CommandQueue,
    _fence_hold: ID3D12Fence,
}

/// A closed command list and every object it may reference. The caller must hold its state/order
/// serialization from the supplied state snapshot until `submit` inserts this list immediately
/// after the writers represented by that snapshot; otherwise the recorded barriers are stale.
#[allow(dead_code)]
pub(super) struct TextureDownloadPlan {
    device: ID3D12Device,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    tex: Arc<xg::Texture>,
    source: ID3D12Resource,
    readback: ID3D12Resource,
    allocator: ID3D12CommandAllocator,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    footprints: Vec<DownloadSubresource>,
    bytes: usize,
}

#[allow(dead_code)]
pub(super) struct SubmittedDownload {
    pub ticket: PendingDownload,
    /// `Some` means Execute had no reportable result and the following Signal failed. The ticket
    /// can never be mapped and deliberately retains/leaks its objects rather than releasing them.
    pub signal_error: Option<String>,
}

#[allow(dead_code)]
pub(super) struct PendingDownload {
    tex: Arc<xg::Texture>,
    objects: Option<DownloadObjects>,
    fence: ID3D12Fence,
    fence_value: Option<u64>,
    footprints: Vec<DownloadSubresource>,
    bytes: usize,
}

impl Drop for PendingDownload {
    fn drop(&mut self) {
        let done = self.fence_value.is_some_and(|v| {
            let got = unsafe { super::real::native_fence_completed(&self.fence) };
            got != u64::MAX && got >= v
        });
        if !done {
            if let Some(objects) = self.objects.take() {
                std::mem::forget(objects);
            }
        }
    }
}

#[allow(dead_code)]
impl PendingDownload {
    pub fn is_complete(&self) -> bool {
        self.fence_value.is_some_and(|v| {
            let got = unsafe { super::real::native_fence_completed(&self.fence) };
            got != u64::MAX && got >= v
        })
    }

    /// Copy the mapped readback only after the submission fence is observed. No wait is done.
    pub unsafe fn readback_bytes(&self) -> Result<Option<Vec<u8>>, String> {
        if !self.is_complete() {
            return Ok(None);
        }
        let objects = self.objects.as_ref().ok_or("download objects unavailable")?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.bytes).map_err(|_| "cannot allocate completed texture download")?;
        let mut p = std::ptr::null_mut();
        objects
            .readback
            .Map(0, Some(&D3D12_RANGE { Begin: 0, End: self.bytes }), Some(&mut p))
            .map_err(|e| e.to_string())?;
        if p.is_null() {
            objects.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            return Err("readback Map returned no address".into());
        }
        bytes.extend_from_slice(std::slice::from_raw_parts(p as *const u8, self.bytes));
        objects.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        Ok(Some(bytes))
    }

    pub fn footprints(&self) -> &[DownloadSubresource] { &self.footprints }
    pub fn layout(&self) -> &xg::Texture { &self.tex }

    fn arm(&self, event: windows::Win32::Foundation::HANDLE) {
        if let Some(value) = self.fence_value { unsafe { let _ = self.fence.SetEventOnCompletion(value, event); } }
    }
}

#[allow(dead_code)]
impl TextureDownloadPlan {
    /// Execute the already-closed list at the caller's serialized queue position. Ownership is
    /// transferred to the pending ticket before Execute because ExecuteCommandLists has no status.
    pub unsafe fn submit(self, queue: &ID3D12CommandQueue) -> Result<SubmittedDownload, String> {
        let mut queue_device: Option<ID3D12Device> = None;
        queue.GetDevice(&mut queue_device).map_err(|e| e.to_string())?;
        if queue.GetDesc().Type != self.queue_type
            || queue_device.as_ref().is_none_or(|d| d.as_raw() != self.device.as_raw())
        {
            return Err("texture download queue type or source device differs from its plan".into());
        }
        let mut pending = PendingDownload {
            tex: self.tex,
            objects: Some(DownloadObjects {
                _source: self.source,
                readback: self.readback,
                _allocator: self.allocator,
                list: self.list,
                _queue: queue.clone(),
                _fence_hold: self.fence.clone(),
            }),
            fence: self.fence,
            fence_value: None,
            footprints: self.footprints,
            bytes: self.bytes,
        };
        let list = pending.objects.as_ref().unwrap().list.clone();
        super::real::native_queue_execute(queue, &list);
        let signal_error = match super::real::native_queue_signal(queue, &pending.fence, 1) {
            Ok(()) => { pending.fence_value = Some(1); None }
            Err(e) => Some(e.to_string()),
        };
        Ok(SubmittedDownload { ticket: pending, signal_error })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DownloadWrite { subresource: u32, state: D3D12_RESOURCE_STATES, writer: GpuWriter }

pub(super) struct ReadyDownload { res: usize, generation: u64, target: usize, pages: Option<Vec<usize>>, format: u32, writes: Vec<DownloadWrite>, ticket: PendingDownload }

struct FenceDownloads { fence: ID3D12Fence, value: u64, downloads: Vec<Option<ReadyDownload>> }

#[derive(Default)]
struct FenceDownloadState {
    batches: Vec<FenceDownloads>,
    /// A detached fence is being published outside this mutex. Its mirrored completion must
    /// remain hidden until the owner restores any work which could not be published.
    processing: BTreeSet<usize>,
    /// Ties which have claimed a fence but have not installed their batch yet. Native polling,
    /// event arming, and reservation bookkeeping stay outside this mutex during that interval.
    tying: BTreeMap<usize, usize>,
}

impl FenceDownloadState {
    /// Register an installer. True means this is the first pending work for this fence and must
    /// ensure that a safe baseline exists. Production fences are AddRef-retained for the process
    /// lifetime, so their raw addresses cannot be reused while this state matters.
    fn begin_tie(&mut self, fence: usize) -> bool {
        let initialize_safe = !self.processing.contains(&fence)
            && !self.tying.contains_key(&fence)
            && !self.batches.iter().any(|batch| batch.fence.as_raw() as usize == fence);
        *self.tying.entry(fence).or_insert(0) += 1;
        initialize_safe
    }

    fn finish_tie(&mut self, fence: usize) {
        let count = self.tying.get_mut(&fence).expect("finishing an unregistered texture download tie");
        *count -= 1;
        if *count == 0 { self.tying.remove(&fence); }
    }

    fn tie_in_progress(&self, fence: usize) -> bool {
        self.tying.contains_key(&fence)
    }

    fn begin_processing(&mut self, fence: usize) -> bool {
        !self.tie_in_progress(fence) && self.processing.insert(fence)
    }

    fn any_pending(&self) -> bool {
        !self.batches.is_empty() || !self.processing.is_empty() || !self.tying.is_empty()
    }
}

static FENCE_DOWNLOADS: Mutex<FenceDownloadState> = Mutex::new(FenceDownloadState {
    batches: Vec::new(),
    processing: BTreeSet::new(),
    tying: BTreeMap::new(),
});
static DOWNLOADS_PENDING: AtomicBool = AtomicBool::new(false);
static SCHEDULED_DOWNLOADS: Mutex<BTreeSet<(usize, u64, u64, u32, u64)>> = Mutex::new(BTreeSet::new());
static SAFE_FENCE_VALUES: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

fn ensure_safe_baseline(values: &mut BTreeMap<usize, u64>, fence: usize) {
    values.entry(fence).or_insert(0);
}

fn note_safe_value(values: &mut BTreeMap<usize, u64>, fence: usize, value: u64) {
    values.entry(fence).and_modify(|safe| *safe = (*safe).max(value)).or_insert(value);
}

fn writer_at(entry: &Entry, subresource: usize) -> Option<GpuWriter> {
    match entry.gpu_writers.as_slice() {
        [] => None, [writer] => *writer, writers => writers.get(subresource).copied().flatten(),
    }
}

fn download_writes(res: usize, entry: &Entry, queue: WriterQueueId) -> Vec<DownloadWrite> {
    let n = subresource_count(&entry.tex);
    let scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    (0..n).filter_map(|subresource| {
        let writer = writer_at(entry, subresource)?;
        (writer.queue == queue && !scheduled.contains(&(res, entry.generation, writer.queue.generation, subresource as u32, writer.epoch)))
            .then(|| DownloadWrite { subresource: subresource as u32, state: if entry.states.len() == n { entry.states[subresource] } else { entry.states[0] }, writer })
    }).collect()
}

struct DownloadSnapshot { res: usize, generation: u64, target: usize, pages: Option<Vec<usize>>, format: u32, tex: Arc<xg::Texture>, device: ID3D12Device, source: ID3D12Resource, writes: Vec<DownloadWrite>, plan: Option<TextureDownloadPlan> }

pub(super) struct PreparedDownloads { id: WriterQueueId, snapshots: Vec<DownloadSnapshot> }

pub(super) enum SubmitDownloadsError { Stale, Failed(String) }

fn download_current(entry: &Entry, generation: u64, target: usize, writes: &[DownloadWrite]) -> bool {
    entry.generation == generation && entry.src == target && writes.iter().all(|w| writer_at(entry, w.subresource as usize) == Some(w.writer))
}

/// Build readback lists outside the queue turn. The state is validated again at insertion.
/// Writes owned by another queue are left for a signal on that exact queue.
pub(super) unsafe fn prepare_downloads(queue: *mut c_void) -> PreparedDownloads {
    let id = super::list_x::queue_identity(queue as usize).unwrap_or(WriterQueueId { raw: queue as usize, generation: 0 });
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return PreparedDownloads { id, snapshots: Vec::new() } };
    let queue_type = q.GetDesc().Type;
    if !download_queue_type_supported(queue_type) { return PreparedDownloads { id, snapshots: Vec::new() } }
    let candidates: Vec<DownloadSnapshot> = {
        let table = TEXTURES.lock().unwrap();
        table.by_res.iter().filter_map(|(&res, entry)| {
            let writes = download_writes(res, entry, id);
            if writes.is_empty() { return None }
            let source = ID3D12Resource::from_raw_borrowed(&(res as *mut c_void))?.clone();
            let device = ID3D12Device::from_raw_borrowed(&(entry.device as *mut c_void))?.clone();
            Some(DownloadSnapshot { res, generation: entry.generation, target: entry.src, pages: if entry.paged { mapped_homes(entry.src, entry.tex.size() as usize) } else { None }, format: source.GetDesc().Format.0 as u32,
                tex: Arc::clone(&entry.tex), device, source, writes, plan: None })
        }).collect()
    };
    let mut snapshots = Vec::new();
    for mut snapshot in candidates {
        let selected: Vec<_> = snapshot.writes.iter().map(|w| (w.subresource, w.state)).collect();
        let Ok(plan) = prepare_texture_download(&snapshot.device, &snapshot.source, queue_type, Arc::clone(&snapshot.tex), snapshot.format, &selected) else { continue };
        snapshot.plan = Some(plan);
        snapshots.push(snapshot);
    }
    PreparedDownloads { id, snapshots }
}

/// Validate and insert prepared lists while the caller owns `queue`'s turn. A stale snapshot
/// submits nothing, so the caller can rebuild outside the turn and retry.
pub(super) unsafe fn submit_prepared_downloads(queue: *mut c_void, prepared: PreparedDownloads) -> Result<Vec<ReadyDownload>, SubmitDownloadsError> {
    if prepared.snapshots.is_empty() { return Ok(Vec::new()) }
    if super::list_x::queue_identity(queue as usize) != Some(prepared.id) { return Err(SubmitDownloadsError::Stale) }
    let Some(q) = ID3D12CommandQueue::from_raw_borrowed(&queue) else { return Ok(Vec::new()) };
    let table = TEXTURES.lock().unwrap();
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    let valid = prepared.snapshots.iter().all(|snapshot| {
        table.by_res.get(&snapshot.res).is_some_and(|entry| {
            entry.generation == snapshot.generation
                && entry.src == snapshot.target
                && snapshot.writes.iter().all(|w| {
                    !scheduled.contains(&(snapshot.res, snapshot.generation, w.writer.queue.generation, w.subresource, w.writer.epoch))
                        &&
                    writer_at(entry, w.subresource as usize) == Some(w.writer)
                        && (if entry.states.len() == subresource_count(&entry.tex) {
                            entry.states[w.subresource as usize]
                        } else {
                            entry.states[0]
                        }) == w.state
                })
        })
    });
    if !valid { return Err(SubmitDownloadsError::Stale) }
    let keys: Vec<_> = prepared.snapshots.iter().flat_map(|snapshot| snapshot.writes.iter().map(|write| {
        (snapshot.res, snapshot.generation, write.writer.queue.generation, write.subresource, write.writer.epoch)
    })).collect();
    for &key in &keys { scheduled.insert(key); }
    drop(scheduled);
    drop(table);
    let mut ready = Vec::new();
    for snapshot in prepared.snapshots {
        let submitted = match snapshot.plan.unwrap().submit(q) {
            Ok(submitted) => submitted,
            Err(error) => { rollback_reservations(&keys); return Err(SubmitDownloadsError::Failed(error)) }
        };
        if let Some(error) = submitted.signal_error { rollback_reservations(&keys); return Err(SubmitDownloadsError::Failed(format!("texture download completion signal failed: {error}"))) }
        ready.push(ReadyDownload { res: snapshot.res, generation: snapshot.generation, target: snapshot.target, pages: snapshot.pages, format: snapshot.format, writes: snapshot.writes, ticket: submitted.ticket });
    }
    Ok(ready)
}

fn rollback_reservations(keys: &[(usize, u64, u64, u32, u64)]) {
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    for key in keys { scheduled.remove(key); }
}

/// Tie already-submitted readbacks to the title fence queued immediately after them.
pub(super) unsafe fn tie_downloads(fence: *mut c_void, value: u64, downloads: Vec<ReadyDownload>) {
    if downloads.is_empty() { return }
    let Some(fence) = ID3D12Fence::from_raw_borrowed(&fence).cloned() else { return };
    let key = fence.as_raw() as usize;
    {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        if state.begin_tie(key) {
            ensure_safe_baseline(&mut SAFE_FENCE_VALUES.lock().unwrap(), key);
        }
        DOWNLOADS_PENDING.store(true, Ordering::Release);
    }
    let event = super::fence_x::wake_event();
    for download in &downloads { download.ticket.arm(event); }
    {
        let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
        for download in &downloads { for write in &download.writes {
            scheduled.insert((download.res, download.generation, write.writer.queue.generation, write.subresource, write.writer.epoch));
        } }
    }
    {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        state.batches.push(FenceDownloads { fence: fence.clone(), value, downloads: downloads.into_iter().map(Some).collect() });
        state.finish_tie(key);
        DOWNLOADS_PENDING.store(true, Ordering::Release);
    }
    let _ = fence.SetEventOnCompletion(value, event);
}

fn publish_download(download: &ReadyDownload) -> Result<bool, String> {
    let Some(readback) = (unsafe { download.ticket.readback_bytes()? }) else { return Ok(false) };
    let size = usize::try_from(download.ticket.layout().size()).map_err(|_| "texture download destination is too large")?;
    // (a texture over pages the title mapped: its bytes are where each page is kept, its own
    // address is only reserved)
    let current = match &download.pages {
        Some(homes) => {
            let mut bytes = vec![0u8; size];
            unsafe { texture_upload::PageMap::new(download.target, homes.clone()).copy(download.target, &mut bytes) };
            bytes
        }
        None => unsafe { with_title_bytes(download.target, size, <[u8]>::to_vec) },
    };
    let mut console = Vec::new();
    console.try_reserve_exact(size).map_err(|_| "cannot allocate texture download destination")?;
    console.extend_from_slice(&current);
    for (write, footprint) in download.writes.iter().zip(download.ticket.footprints()) {
        reverse_layout_subresource(download.ticket.layout(), download.format, write.subresource, footprint.footprint, &readback, &mut console)
            .map_err(|e| format!("cannot reverse texture download layout: {e:?}"))?;
    }
    let mut table = TEXTURES.lock().unwrap();
    let Some(entry) = table.by_res.get_mut(&download.res) else { return Ok(true) };
    if !download_current(entry, download.generation, download.target, &download.writes) { return Ok(true) }
    let written = match &download.pages {
        Some(homes) => unsafe { write_changed_mapped_pages(download.target, homes, &mapped_homes(download.target, size).unwrap_or_default(), &current, &console) },
        None => unsafe { write_changed_pages(download.target, &current, &console) },
    };
    if !written { return Ok(false) }
    entry.upload_revision += 1;
    let n = subresource_count(&entry.tex);
    if entry.gpu_writers.len() != n {
        entry.gpu_writers = vec![entry.gpu_writers.first().copied().flatten(); n];
    }
    for write in &download.writes {
        let slot = &mut entry.gpu_writers[write.subresource as usize];
        if *slot == Some(write.writer) { *slot = None; }
    }
    if entry.gpu_writers.iter().all(Option::is_none) {
        entry.gpu_writers.clear();
        let was_watched = !entry.gpu_written;
        entry.gpu_written = false;
        // (the CPU's copy is current again: its writes are watched)
        table.rewatch(download.res, was_watched);
    }
    Ok(true)
}

/// `XCL_DOWNLOAD_NTWRITE=0`: a download checks its changed runs with `VirtualQuery`, region by
/// region, and writes them with `WriteProcessMemory` (`write_changed_pages_queried`, upstream's
/// way). Otherwise the pages of the runs are checked with one working-set query
/// (`runs_writable`) and each run goes out with one `NtWriteVirtualMemory`. The `VirtualQuery`
/// ran on `xcl-fences` while `TEXTURES` was held, the lock the look and the submitting thread
/// take; a `VirtualQuery` sizes a region by walking it (583 µs a call measured on title threads,
/// 582 ms/s of them on XCL's threads).
fn download_ntwrite() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_DOWNLOAD_NTWRITE").map_or(true, |v| v.trim() != "0"))
}

/// Coalesce contiguous changed 4 KiB page slices in `old`/`new` anchored at `at`,
/// returning `(start_offset, end_offset)` runs within `0..new.len()`.
fn changed_page_runs(at: usize, old: &[u8], new: &[u8]) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut offset = 0;
    while offset < new.len() {
        let page_rem = 4096 - (at.wrapping_add(offset) & 4095);
        let end = offset.saturating_add(page_rem).min(new.len());
        if old[offset..end] != new[offset..end] {
            if let Some(last) = runs.last_mut() {
                if last.1 == offset {
                    last.1 = end;
                    offset = end;
                    continue;
                }
            }
            runs.push((offset, end));
        }
        offset = end;
    }
    runs
}

/// Write changed 4 KiB pages without faulting if the title concurrently unmaps one. A changed
/// page that is committed must be writable; otherwise its fence remains hidden and retries.
/// A page the title has not committed (reserved or free) is left out: the title cannot read it, and
/// waiting for it held the fence back for good (a retail game's frame-pacing wait then never ended).
/// A mapped physical page that is only reserved until its first use (`kernelx::lazy`) is one the
/// title can read: it is committed first and written.
/// Contiguous changed pages are coalesced (`changed_page_runs`) into one write each so publishing
/// large GPU-written textures does not pay a per-4 KiB syscall and instruction-cache flush while
/// holding `TEXTURES`. (Under Wine through `WriteProcessMemory`: its `NtWriteVirtualMemory` may
/// not leave a guard page alone.)
unsafe fn write_changed_pages(at: usize, old: &[u8], new: &[u8]) -> bool {
    if old.len() != new.len() { return false }
    // (what the GPU wrote lands here: never a read-only block of the watch trap)
    super::watch_trap::gpu_lands(at, new.len());
    let runs = changed_page_runs(at, old, new);
    if !download_ntwrite() || crate::util::under_wine() { return write_changed_pages_queried(at, &runs, new) }
    // (a committed page guarded or read-only refuses the whole download, as before; reserved and
    // free pages are left out of the runs; a page the title unmaps after the check fails the
    // write itself, which faults nothing)
    if runs.is_empty() { return true }
    let Some(runs) = runs_writable(at, &runs) else { return false };
    runs.iter().all(|&(o, e)| crate::hle::dstorage::write_title(at + o, &new[o..e]))
}

/// The parts of `runs` (`(start, end)` offsets from `at`) to write, found without touching a page:
/// one working-set query over the resident pages; only a run with a page not resident (a guard
/// page, or one not committed, shows as one) asks `VirtualQuery`, region by region. None when a
/// committed page of them is guarded or not writable. Reserved and free pages are left out (the
/// title cannot read them), once the lazy pages of the run are committed (`kernelx::lazy`).
unsafe fn runs_writable(at: usize, runs: &[(usize, usize)]) -> Option<Vec<(usize, usize)>> {
    use crate::hle::vm_stats::os::{K32QueryWorkingSetEx, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE, MEM_RESERVE, PAGE_GUARD};
    use windows_sys::Win32::System::ProcessStatus::PSAPI_WORKING_SET_EX_INFORMATION;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const CHUNK: usize = 1024;
    let writable = |protect: u32| protect & 0xCC != 0 && protect & PAGE_GUARD == 0; // RW / WC / X-RW / X-WC
    let mut ws: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = Vec::new();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for &(offset, run_end) in runs {
        let (first, last) = ((at + offset) >> 12, (at + run_end - 1) >> 12);
        let mut resident = true;
        let mut page = first;
        while page <= last && resident {
            let n = (last - page + 1).min(CHUNK);
            ws.clear();
            ws.extend((page..page + n).map(|p| PSAPI_WORKING_SET_EX_INFORMATION { VirtualAddress: (p << 12) as *mut c_void, VirtualAttributes: std::mem::zeroed() }));
            if K32QueryWorkingSetEx(GetCurrentProcess(), ws.as_mut_ptr().cast(), (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32) == 0 {
                resident = false;
                break;
            }
            for e in &ws {
                let flags = e.VirtualAttributes.Flags;
                let protect = ((flags >> 4) & 0x7FF) as u32;
                if flags & 1 == 0 || protect == 0 {
                    resident = false;
                } else if !writable(protect) {
                    return None;
                }
            }
            page += n;
        }
        if resident {
            out.push((offset, run_end));
            continue;
        }
        let (mut p, end) = (at + offset, at + run_end);
        // (the lazy pages of the run committed already: once a run)
        let mut ensured = false;
        while p < end {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery(p as *const c_void, &mut info, std::mem::size_of_val(&info)) == 0 { return None }
            let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            if next <= p { return None }
            if info.State == MEM_RESERVE && !ensured {
                // (a kernel write does not fault a lazy page in: commit those of the run, ask again)
                ensured = true;
                crate::hle::kernelx::lazy::ensure(p, end - p);
                continue;
            }
            if info.State == MEM_RESERVE || info.State == MEM_FREE {
                note_download_page_left_out("not committed", p);
                p = next;
                continue;
            }
            if info.State != MEM_COMMIT || !writable(info.Protect) { return None }
            let stop = next.min(end);
            match out.last_mut() {
                Some(last) if last.1 == p - at => last.1 = stop - at,
                _ => out.push((p - at, stop - at)),
            }
            p = stop;
        }
    }
    Some(out)
}

/// `write_changed_pages` with a `VirtualQuery` for each region a run meets and one
/// `WriteProcessMemory` for each run within a region (`XCL_DOWNLOAD_NTWRITE=0`, and under Wine).
unsafe fn write_changed_pages_queried(at: usize, runs: &[(usize, usize)], new: &[u8]) -> bool {
    use crate::hle::vm_stats::os::WriteProcessMemory;
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE, MEM_RESERVE, PAGE_GUARD};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let proc = GetCurrentProcess();
    let mut region_end = 0usize;
    // the end of the addresses whose lazy pages were committed already
    let mut ensured = 0usize;
    for &(mut offset, run_end) in runs {
        while offset < run_end {
            let Some(address) = at.checked_add(offset) else { return false };
            if address >= region_end {
                let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                let queried = VirtualQuery(address as *const c_void, &mut info, std::mem::size_of_val(&info)) != 0;
                if queried && info.State == MEM_RESERVE && address >= ensured {
                    // (a kernel call does not fault a lazy page in: commit those of the run, ask again)
                    ensured = at.saturating_add(run_end);
                    crate::hle::kernelx::lazy::ensure(address, ensured - address);
                    continue;
                }
                if queried && (info.State == MEM_RESERVE || info.State == MEM_FREE) {
                    let skip_to = (info.BaseAddress as usize).saturating_add(info.RegionSize);
                    if skip_to <= address {
                        return false;
                    }
                    note_download_page_left_out("not committed", address);
                    offset = run_end.min(skip_to - at);
                    continue;
                }
                if !queried
                    || info.State != MEM_COMMIT
                    || info.Protect & 0xCC == 0
                    || info.Protect & PAGE_GUARD != 0
                {
                    return false;
                }
                region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
                if region_end <= address {
                    return false;
                }
            }
            let chunk_end = run_end.min(region_end.saturating_sub(at));
            let len = chunk_end - offset;
            let mut written = 0;
            if WriteProcessMemory(proc, address as *const c_void, new[offset..chunk_end].as_ptr() as *const c_void, len, &mut written) == 0
                || written != len
            {
                return false;
            }
            offset = chunk_end;
        }
    }
    true
}

/// A download left bytes out at `at` (`why`): logged for the first two and then at powers of two.
fn note_download_page_left_out(why: &str, at: usize) {
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 2 || n.is_power_of_two() {
        crate::xlog_info!("D3D12.X: a texture download left out a page at {at:#x} ({why}; {n} so far)");
    }
}

/// Where each 64 KiB page of `[va, va + size)` is kept (`kernelx::mirrors::resolve`); None when
/// the title mapped none of them.
fn mapped_homes(va: usize, size: usize) -> Option<Vec<usize>> {
    let mut at = Vec::new();
    crate::hle::kernelx::mirrors::resolve(va, size, &mut at)?;
    Some(at)
}

/// `write_changed_pages` for a texture at `at` over pages the title mapped: each 64 KiB page is
/// written where it is kept (`was`, the homes when the download was prepared). A page that shows
/// nothing takes no bytes, and neither does one whose home is another by `now`: the GPU wrote
/// what the earlier mapping showed, and those bytes must not reach the page mapped since.
unsafe fn write_changed_mapped_pages(at: usize, was: &[usize], now: &[usize], old: &[u8], new: &[u8]) -> bool {
    const PAGE: usize = crate::hle::kernelx::mirrors::PAGE;
    if old.len() != new.len() { return false }
    let first = at & !(PAGE - 1);
    let mut done = 0;
    while done < new.len() {
        let a = at + done;
        let (k, off) = ((a - first) / PAGE, a & (PAGE - 1));
        let n = (PAGE - off).min(new.len() - done);
        let home = was.get(k).copied().unwrap_or(0);
        // (bit 0: a page never named, kept at the CPU view's same offset)
        if home != 0 && now.get(k) != Some(&home) {
            note_download_page_left_out("mapped elsewhere since", a);
        } else if home != 0 && !write_changed_pages((home & !1) + off, &old[done..done + n], &new[done..done + n]) {
            return false;
        }
        done += n;
    }
    true
}

fn unschedule(download: &ReadyDownload) {
    unschedule_writes(download.res, download.generation, &download.writes);
}

fn unschedule_writes(res: usize, generation: u64, writes: &[DownloadWrite]) {
    let mut scheduled = SCHEDULED_DOWNLOADS.lock().unwrap();
    for write in writes { scheduled.remove(&(res, generation, write.writer.queue.generation, write.subresource, write.writer.epoch)); }
}

fn batch_ready(blocked: &mut bool, target: u64, completed: u64) -> bool {
    if *blocked || target > completed { *blocked = true; false } else { true }
}

fn take_matching<T>(values: &mut Vec<T>, mut matches: impl FnMut(&T) -> bool) -> Vec<T> {
    let mut taken = Vec::new();
    let mut kept = Vec::with_capacity(values.len());
    for value in values.drain(..) {
        if matches(&value) { taken.push(value) } else { kept.push(value) }
    }
    *values = kept;
    taken
}

/// Put detached older work before work tied to the same fence while it was being processed.
fn restore_before_matching<T>(values: &mut Vec<T>, mut older: Vec<T>, matches: impl FnMut(&T) -> bool) {
    older.extend(take_matching(values, matches));
    values.extend(older);
}

fn matching_through<T>(values: &[T], completed: u64, mut target: impl FnMut(&T) -> Option<u64>) -> bool {
    values.iter().any(|value| target(value).is_some_and(|target| target <= completed))
}

/// Apply every completed download through `value`. False withholds the title's mirrored fence
/// value until a transiently unavailable readback or destination can be retried.
pub(super) fn complete_fence_downloads(fence: usize, value: u64) -> bool {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) { return true }
    let mut batches = {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        if !state.begin_processing(fence) {
            return false;
        }
        let batches = take_matching(&mut state.batches, |batch| batch.fence.as_raw() as usize == fence);
        if batches.is_empty() {
            state.processing.remove(&fence);
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, value);
            return true;
        }
        batches
    };
    let mut ok = true;
    let mut blocked = false;
    for batch in &mut batches {
        if !batch_ready(&mut blocked, batch.value, value) { ok &= batch.value > value; continue }
        for download in &mut batch.downloads {
            let Some(ready) = download.as_ref() else { continue };
            match publish_download(ready) {
                Ok(true) => {
                    unschedule(ready);
                    *download = None;
                }
                Ok(false) => {
                    ok = false;
                    blocked = true;
                }
                Err(error) => {
                    crate::xlog_warn!("D3D12.X: {error}; holding title fence {fence:#x} at {value:#x}");
                    ok = false;
                    blocked = true;
                }
            }
        }
        blocked |= batch.downloads.iter().any(Option::is_some);
    }
    batches.retain(|batch| batch.downloads.iter().any(Option::is_some));
    {
        let mut state = FENCE_DOWNLOADS.lock().unwrap();
        // A tie which arrived while this fence was detached was not in `batches`. If the caller's
        // completed value already covers it, this pass cannot expose that value until another pass
        // publishes the arrival. Check while holding the same lock which accepts new ties.
        ok &= !matching_through(&state.batches, value, |batch| {
            (batch.fence.as_raw() as usize == fence).then_some(batch.value)
        });
        ok &= !state.tie_in_progress(fence);
        restore_before_matching(&mut state.batches, batches, |batch| batch.fence.as_raw() as usize == fence);
        state.processing.remove(&fence);
        if ok {
            note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, value);
        }
        DOWNLOADS_PENDING.store(state.any_pending(), Ordering::Release);
    }
    ok
}

pub(super) fn safe_fence_value(fence: usize, native: u64) -> u64 {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) {
        note_safe_value(&mut SAFE_FENCE_VALUES.lock().unwrap(), fence, native);
        return native;
    }
    if native != u64::MAX && complete_fence_downloads(fence, native) {
        native
    } else {
        SAFE_FENCE_VALUES.lock().unwrap().get(&fence).copied().unwrap_or(0)
    }
}

/// Poll pending title fences even when a title never requested a completed-value mirror.
pub(super) fn poll_fence_downloads() {
    if !DOWNLOADS_PENDING.load(Ordering::Acquire) { return }
    let pending: Vec<_> = {
        let state = FENCE_DOWNLOADS.lock().unwrap();
        state.batches.iter().map(|batch| batch.fence.clone()).collect()
    };
    for fence in pending {
        let value = unsafe { super::real::native_fence_completed(&fence) };
        if value != u64::MAX {
            let _ = complete_fence_downloads(fence.as_raw() as usize, value);
        }
    }
}

fn download_queue_type_supported(ty: D3D12_COMMAND_LIST_TYPE) -> bool {
    matches!(ty, D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
}

/// Build but do not submit a download. Preparation performs no global lookup or queue operation.
#[allow(dead_code)]
pub(super) unsafe fn prepare_texture_download(
    dev: &ID3D12Device,
    source: &ID3D12Resource,
    queue_type: D3D12_COMMAND_LIST_TYPE,
    tex: Arc<xg::Texture>,
    format: u32,
    selected: &[(u32, D3D12_RESOURCE_STATES)],
) -> Result<TextureDownloadPlan, String> {
    if !download_queue_type_supported(queue_type) {
        return Err("texture download requires a direct or compute queue".into());
    }
    let mut source_device: Option<ID3D12Device> = None;
    source.GetDevice(&mut source_device).map_err(|e| e.to_string())?;
    if source_device.as_ref().is_none_or(|d| d.as_raw() != dev.as_raw()) {
        return Err("texture download source belongs to another device".into());
    }
    let desc = source.GetDesc();
    let mut queried = Vec::new();
    queried.try_reserve_exact(selected.len()).map_err(|_| "cannot allocate driver footprints")?;
    let mut base = 0u64;
    for &(subresource, _) in selected {
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (mut rows, mut row_bytes, mut ignored_total) = (0u32, 0u64, 0u64);
        dev.GetCopyableFootprints(&desc, subresource, 1, base, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut ignored_total));
        queried.push((fp, rows, row_bytes));
        let pitch = fp.Footprint.RowPitch as u64;
        let slice_pitch = pitch.checked_mul(rows as u64).ok_or("driver footprint overflow")?;
        base = fp.Offset
            .checked_add(slice_pitch.checked_mul(fp.Footprint.Depth.saturating_sub(1) as u64).ok_or("driver footprint overflow")?)
            .and_then(|n| n.checked_add(pitch.checked_mul(rows.saturating_sub(1) as u64)?))
            .and_then(|n| n.checked_add(row_bytes))
            .ok_or("driver footprint overflow")?;
    }
    let (footprints, bytes) = validate_download_layout(&tex, &desc, format, selected, &queried)?;
    let allocator = dev.CreateCommandAllocator(queue_type).map_err(|e| e.to_string())?;
    let graphics: ID3D12GraphicsCommandList = dev.CreateCommandList(0, queue_type, &allocator, None).map_err(|e| e.to_string())?;
    let mut readback = None;
    dev.CreateCommittedResource(
        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
        D3D12_HEAP_FLAG_NONE,
        &D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        },
        D3D12_RESOURCE_STATE_COPY_DEST,
        None,
        &mut readback,
    ).map_err(|e| e.to_string())?;
    let readback = readback.ok_or("no readback resource")?;
    let barrier = |subresource, before, after| D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
            pResource: std::mem::transmute_copy(source), Subresource: subresource, StateBefore: before, StateAfter: after,
        }) },
    };
    for sub in &footprints {
        if sub.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            graphics.ResourceBarrier(&[barrier(sub.subresource, sub.state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        }
        let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: sub.footprint.offset as u64,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32), Width: sub.footprint.width, Height: sub.footprint.height, Depth: sub.footprint.depth, RowPitch: sub.footprint.row_pitch as u32 },
        } } };
        let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(source), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub.subresource } };
        graphics.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
        if sub.state != D3D12_RESOURCE_STATE_COPY_SOURCE {
            graphics.ResourceBarrier(&[barrier(sub.subresource, D3D12_RESOURCE_STATE_COPY_SOURCE, sub.state)]);
        }
    }
    graphics.Close().map_err(|e| e.to_string())?;
    let list: ID3D12CommandList = graphics.cast().map_err(|e| e.to_string())?;
    let fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| e.to_string())?;
    Ok(TextureDownloadPlan { device: dev.clone(), queue_type, tex, source: source.clone(), readback, allocator, list, fence, footprints, bytes })
}


#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn late_side_retry_is_preserved_after_the_foreground_pass() {
        use super::super::sparse::PreparationOutcome::*;
        let ranges = Arc::new(Vec::new());
        let side = SideWork {
            queue: 0,
            ranges: &ranges,
            out: Mutex::new(Some(SideDone { sparse: RetryRequired, ..SideDone::default() })),
        };
        // The foreground pass was already Ready: joining must not discard this later request.
        let outcome = side.joined(Default::default(), None);
        assert_eq!(outcome, RetryRequired);
        let (mut attempts, mut retries) = (0, 0);
        let result = retry_sparse_refresh(outcome, || {
            attempts += 1;
            if attempts == 1 { RetryRequired } else { Ready }
        }, || retries += 1);
        assert_eq!((result, attempts, retries), (Ready, 2, 1));
    }

    #[test]
    fn late_side_retry_exhaustion_and_untracked_work_stay_failed() {
        use super::super::sparse::PreparationOutcome::*;
        let mut attempts = 0;
        assert_eq!(retry_sparse_refresh(RetryRequired, || { attempts += 1; RetryRequired }, || {}), RetryRequired);
        assert_eq!(attempts, 3);
        let mut attempts = 0;
        assert_eq!(retry_sparse_refresh(RetryRequired, || { attempts += 1; ExecutedUntracked }, || panic!("untracked work retried")), ExecutedUntracked);
        assert_eq!(attempts, 1);
        for outcome in [Ready, ExecutedUntracked] {
            assert_eq!(retry_sparse_refresh(outcome, || panic!("completed or untracked work replayed"), || panic!("unexpected retry")), outcome);
        }
    }

    #[test]
    fn uploaded_ranges_are_trimmed_page_aligned_and_once_until_written() {
        assert_eq!(trim_span(0x1_0001, 0x3_0000), Some((0x1_1000, 0x3_0000)), "only whole pages inside");
        assert_eq!(trim_span(0x1_0000, 0x1_F000), None, "under the least");
        assert_eq!(trim_span(0x1_0000, 0x2_0000), Some((0x1_0000, 0x2_0000)));
        assert_eq!(trim_span(usize::MAX - 10, usize::MAX), None, "no overflow");
        let mut m = BTreeMap::new();
        trimmed_insert(&mut m, 0x10_000, 0x20_000);
        trimmed_insert(&mut m, 0x40_000, 0x50_000);
        assert!(trimmed_covers(&m, 0x10_000, 0x20_000) && trimmed_covers(&m, 0x12_000, 0x18_000));
        assert!(!trimmed_covers(&m, 0x18_000, 0x28_000) && !trimmed_covers(&m, 0x30_000, 0x40_000));
        // touching and overlapping ranges are joined
        trimmed_insert(&mut m, 0x20_000, 0x30_000);
        trimmed_insert(&mut m, 0x2F_000, 0x41_000);
        assert_eq!(m.iter().map(|(&a, &z)| (a, z)).collect::<Vec<_>>(), vec![(0x10_000, 0x50_000)]);
        // a write in the middle cuts it in two; the parts outside stay trimmed
        trimmed_remove(&mut m, 0x20_000, 0x30_000);
        assert_eq!(m.iter().map(|(&a, &z)| (a, z)).collect::<Vec<_>>(), vec![(0x10_000, 0x20_000), (0x30_000, 0x50_000)]);
        assert!(!trimmed_covers(&m, 0x10_000, 0x30_000) && trimmed_covers(&m, 0x30_000, 0x50_000));
        // over the start of one and the end of another
        trimmed_remove(&mut m, 0x1F_000, 0x31_000);
        assert_eq!(m.iter().map(|(&a, &z)| (a, z)).collect::<Vec<_>>(), vec![(0x10_000, 0x1F_000), (0x31_000, 0x50_000)]);
        // over all of them
        trimmed_remove(&mut m, 0, usize::MAX);
        assert!(m.is_empty());
    }

    /// The pages of a texture read through them are queued where they are kept, a 64 KiB span
    /// each, but not a page that shows nothing or one the title never mapped there (bit 0); and
    /// they stay for a target, a texture the GPU wrote or one the CPU does not fill.
    #[test]
    fn page_mapped_uploads_queue_their_kept_pages() {
        const P: usize = crate::hle::kernelx::mirrors::PAGE;
        let (a, b) = (0x7_0000_0000usize, 0x7_0004_0000usize);
        let m = texture_upload::PageMap::new(0x2_0000_8000, vec![b, a, 0, 0x5_0000_0000 | 1, a]);
        assert_eq!(page_trims(&m, 9), vec![(a, a + P, 9), (b, b + P, 9)], "sorted, once each, no 0 or bit-0 entries");
        assert!(page_trims(&texture_upload::PageMap::new(0, vec![0, 1]), 9).is_empty());
        assert!(page_trims(&m, 9).iter().all(|&(lo, hi, _)| trim_span(lo, hi) == Some((lo, hi))), "a whole page: never under the least");
        assert_eq!(page_trim_left(true, false, false), None);
        assert_eq!(page_trim_left(true, true, false), Some(LEFT_TARGET));
        assert_eq!(page_trim_left(true, false, true), Some(LEFT_GPU_WRITTEN));
        assert_eq!(page_trim_left(false, false, false), Some(LEFT_NOT_CPU));
    }

    /// A tick's due spans are joined, and what may not leave the working set is cut out of them,
    /// not the whole joined range with it.
    #[test]
    fn trimmed_ranges_lose_only_the_parts_cut_out() {
        assert_eq!(join_ranges(vec![(0x30_000, 0x40_000), (0x10_000, 0x20_000), (0x20_000, 0x28_000), (0x18_000, 0x1C_000)]), vec![(0x10_000, 0x28_000), (0x30_000, 0x40_000)]);
        let cut = |lo, hi, holes: &[(usize, usize)]| {
            let mut out = Vec::new();
            cut_out(lo, hi, holes.iter().copied(), &mut out);
            out
        };
        assert_eq!(cut(0x10_000, 0x50_000, &[]), vec![(0x10_000, 0x50_000)]);
        // one hole in the middle: the two sides stay
        assert_eq!(cut(0x10_000, 0x50_000, &[(0x20_000, 0x30_000)]), vec![(0x10_000, 0x20_000), (0x30_000, 0x50_000)]);
        // holes over either end, overlapping each other, and outside the range
        assert_eq!(cut(0x10_000, 0x50_000, &[(0, 0x8_000), (0x8_000, 0x12_000), (0x20_000, 0x30_000), (0x28_000, 0x34_000), (0x48_000, 0x60_000), (0x70_000, 0x80_000)]), vec![(0x12_000, 0x20_000), (0x34_000, 0x48_000)]);
        // a hole over all of it
        assert_eq!(cut(0x10_000, 0x50_000, &[(0x10_000, 0x50_000)]), vec![]);
        let mut m = BTreeMap::new();
        trimmed_insert(&mut m, 0x10_000, 0x20_000);
        trimmed_insert(&mut m, 0x30_000, 0x40_000);
        trimmed_insert(&mut m, 0x60_000, 0x70_000);
        assert_eq!(trimmed_overlaps(&m, 0x18_000, 0x38_000), vec![(0x10_000, 0x20_000), (0x30_000, 0x40_000)]);
        assert_eq!(trimmed_overlaps(&m, 0x20_000, 0x30_000), vec![], "touching is not overlapping");
        assert_eq!(trimmed_overlaps(&m, 0, usize::MAX).len(), 3);
    }

    /// A 64x64 R8 texture's upload from memory full of `value`, with that memory.
    fn r8_item(texture: &ID3D12Resource, value: u8) -> (texture_upload::Item, Vec<u8>) {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 61, 1)).unwrap());
        let extent = tex.size() as usize;
        let mem = vec![value; extent];
        (texture_upload::Item { res: texture.clone(), src: mem.as_ptr() as usize, tex, extent, states: vec![D3D12_RESOURCE_STATE_COMMON], changed: None, known: None, selection: None, pages: None, unmapped: Vec::new() }, mem)
    }

    unsafe fn read_r8(dev: &ID3D12Device, queue: &ID3D12CommandQueue, texture: &ID3D12Resource) -> Vec<u8> {
        own_work(|| {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0;
            dev.GetCopyableFootprints(&texture.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            let mut readback = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
            ).unwrap();
            let readback: ID3D12Resource = readback.unwrap();
            let allocator: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let barrier = |before, after| D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Anonymous: D3D12_RESOURCE_BARRIER_0 { Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: std::mem::transmute_copy(texture), Subresource: 0, StateBefore: before, StateAfter: after }) },
                ..Default::default()
            };
            list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&readback), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint } };
            let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(texture), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            crate::gpu::fence::wait(&fence, 1, dev, None, 5_000).unwrap();
            let mut data = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut data)).unwrap();
            let mut out = Vec::with_capacity(64 * 64);
            for y in 0..64 {
                out.extend_from_slice(std::slice::from_raw_parts((data as *const u8).add(footprint.Offset as usize + y * footprint.Footprint.RowPitch as usize), 64));
            }
            readback.Unmap(0, None);
            out
        })
    }

    /// The title queue's upload state for a test: none left by an earlier queue at the same address,
    /// and none left behind.
    struct DirectQueueUploads(usize);

    impl DirectQueueUploads {
        fn new(queue: &ID3D12CommandQueue) -> Self {
            let key = queue.as_raw() as usize;
            let stale = ON_QUEUE.lock().unwrap().remove(&key);
            drop(stale);
            Self(key)
        }
    }

    impl Drop for DirectQueueUploads {
        fn drop(&mut self) {
            let state = ON_QUEUE.lock().unwrap().remove(&self.0);
            drop(state);
        }
    }

    #[test]
    fn gpu_uploads_on_the_title_queue_run_before_its_later_work_and_are_released() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let compute: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
            assert!(title_queue_for(dev, Some(&queue)).is_some());
            assert!(title_queue_for(dev, Some(&compute)).is_none());
            assert!(title_queue_for(dev, None).is_none());
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let key = queue.as_raw() as usize;
            let _queue_uploads = DirectQueueUploads::new(&queue);
            let upload = |value: u8| {
                let (item, _mem) = r8_item(&texture, value);
                own_work(|| submit_on(dev, &queue, &mut [item], false)).unwrap();
            };
            for value in [0x21, 0xC4] {
                upload(value);
                assert_eq!(read_r8(dev, &queue, &texture), vec![value; 64 * 64], "the title queue's next work sees the upload");
            }
            upload(0x5E);
            {
                let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
                let mut slot = state.lock().unwrap();
                let q = slot.as_mut().unwrap();
                assert_eq!(q.value, 3);
                let retired = reclaim(q, 0, 10_000);
                assert!(q.in_flight.is_empty() && q.bytes == 0, "over the cap the oldest uploads are waited for and released");
                assert!(q.fence.GetCompletedValue() >= 3);
                drop(slot);
                retired.into_iter().for_each(texture_upload::give_back);
            }
            assert_eq!(read_r8(dev, &queue, &texture), vec![0x5E; 64 * 64]);

            // A queue can finish without ever submitting another upload. Publish a Job
            // that has actually completed, then exercise the all-queue path independently
            // of the per-submit reclaim above. Run this fixture with XCL_UPLOAD_AGE_S=0 too.
            let quiet: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let _quiet_uploads = DirectQueueUploads::new(&quiet);
            let mark: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let (item, _mem) = r8_item(&texture, 0x91);
            let (failed, job, _) = own_work(|| texture_upload::submit(dev, &quiet, &[item])).unwrap();
            let job = job.expect("a GPU upload");
            if let Err(e) = quiet.Signal(&mark, 1) {
                let _ = texture::drop_after_wait(job, texture::wait(dev, &quiet));
                panic!("quiet queue signal: {e}");
            }
            if let Err(e) = crate::gpu::fence::wait(&mark, 1, dev, None, 5_000) {
                let _ = texture::drop_after_wait(job, Err(e.to_string()));
                panic!("quiet queue completion: {e}");
            }
            assert!(failed.is_empty(), "{failed:?}");
            let bytes = job.bytes;
            IN_FLIGHT.fetch_add(bytes, Ordering::Relaxed);
            let state = queue_upload_state(quiet.as_raw() as usize);
            *state.lock().unwrap() = Some(QueueUploads { fence: mark, value: 1, in_flight: [(1, job)].into(), bytes });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            loop {
                reclaim_finished_uploads();
                let retired = {
                    let slot = state.lock().unwrap();
                    let q = slot.as_ref().unwrap();
                    q.in_flight.is_empty() && q.bytes == 0
                };
                if retired {
                    break;
                }
                assert!(std::time::Instant::now() < deadline, "sweep did not retire the quiet queue's completed upload");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            assert_eq!(read_r8(dev, &quiet, &texture), vec![0x91; 64 * 64]);
        }
    }

    /// An upload on XCL's own queue (for a compute queue's submit) is waited for by the next submit
    /// on each queue, on the GPU and once; the thread that submits does not wait.
    #[test]
    fn gpu_every_queue_waits_once_for_the_uploads_on_the_own_queue() {
        struct ReleaseGate(ID3D12Fence);
        impl Drop for ReleaseGate {
            fn drop(&mut self) {
                let _ = unsafe { self.0.Signal(1) };
            }
        }

        let _guard = TEST_LOCK.lock().unwrap();
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let _release_gate = ReleaseGate(gate.clone());
            let device = raw_device as usize;
            let was = OWN_UPLOADS.lock().unwrap().insert(device, (gate.clone(), 1));
            let types = [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_LIST_TYPE_COPY];
            let queues: Vec<ID3D12CommandQueue> = types.iter().map(|&t| dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: t, ..Default::default() }).unwrap()).collect();
            let done: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let t0 = std::time::Instant::now();
            for (k, q) in queues.iter().enumerate() {
                OWN_WAITED.lock().unwrap().remove(&(q.as_raw() as usize));
                assert!(wait_for_own_uploads(q, Some(device)));
                // (a second time: nothing more to wait for)
                assert!(wait_for_own_uploads(q, None));
                let own: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                q.Signal(&own, 1).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(20));
                assert_eq!(own.GetCompletedValue(), 0, "queue {k} went on without the upload");
                q.Signal(&done, k as u64 + 1).unwrap();
            }
            assert!(t0.elapsed().as_millis() < 2_000, "the submitting thread waited");
            gate.Signal(1).unwrap();
            for (k, q) in queues.iter().enumerate() {
                let own: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                q.Signal(&own, 1).unwrap();
                crate::gpu::fence::wait(&own, 1, dev, None, 5_000).unwrap_or_else(|e| panic!("queue {k}: {e:?}"));
                OWN_WAITED.lock().unwrap().remove(&(q.as_raw() as usize));
            }
            let mut uploads = OWN_UPLOADS.lock().unwrap();
            uploads.remove(&device);
            if let Some(was) = was {
                uploads.insert(device, was);
            }
        }
    }

    #[test]
    fn private_upload_wait_requires_a_live_completion_or_an_accepted_queue_wait() {
        let mut waits = 0;
        assert!(!own_upload_wait_ready(u64::MAX, 7, || panic!("device removal is not a completion")));
        assert!(own_upload_wait_ready(7, 7, || panic!("a completed upload needs no queue wait")));
        assert!(!own_upload_wait_ready(6, 7, || {
            waits += 1;
            false
        }));
        assert!(own_upload_wait_ready(6, 7, || {
            waits += 1;
            true
        }));
        assert_eq!(waits, 2, "a failed wait leaves the same upload to be ordered on retry");
    }

    /// Uploads of one texture that go to different queues end in the order they were made, whichever
    /// queue stands still: an older one on XCL's own queue behind a newer one of a direct queue's
    /// submit, and an older one on a direct queue behind a newer one of a compute queue's.
    #[test]
    fn gpu_uploads_of_a_texture_on_two_queues_keep_their_order() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let Some(mem) = crate::gpu::uma::get().and_then(|u| u.alloc(0x1_0000, 0x1_0000)) else { return };
            let direct: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let compute: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() }).unwrap();
            let own = upload_queue(dev, raw_device as usize).unwrap();
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let key = texture.as_raw() as usize;
            std::ptr::write_bytes(mem, 0, 0x1_0000);
            register(raw_device, texture.as_raw(), mem as usize, &console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1), D3D12_RESOURCE_STATE_COMMON).unwrap();
            let write = |value: u8, q: &ID3D12CommandQueue| {
                std::ptr::write_bytes(mem, value, 0x1_0000);
                note_known_write(mem as usize, 0x1_0000);
                refresh(q.as_raw());
            };
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            write(0x11, &direct);
            assert_eq!(read_r8(dev, &direct, &texture), vec![0x11; 64 * 64]);

            // XCL's own queue stands; an upload for the compute queue is behind that, then one for
            // the direct queue, which has to wait for it
            own.Wait(&gate, 1).unwrap();
            write(0x22, &compute);
            write(0x33, &direct);
            let after: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            direct.Signal(&after, 1).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert_eq!(super::super::real::fence_completed(&after), 0, "the direct queue did not wait for the older upload");
            gate.Signal(1).unwrap();
            assert_eq!(read_r8(dev, &direct, &texture), vec![0x33; 64 * 64], "the newer upload is the one that stays");

            // the direct queue stands with an upload on it; one for the compute queue runs at once on
            // XCL's own queue, and goes up again behind the older one with the direct queue's next
            direct.Wait(&gate, 2).unwrap();
            write(0x44, &direct);
            write(0x55, &compute);
            assert!(AGAIN.lock().unwrap().contains(&key), "it can be overtaken");
            refresh(compute.as_raw());
            assert!(AGAIN.lock().unwrap().contains(&key), "not behind the older one yet");
            refresh(direct.as_raw());
            assert!(!AGAIN.lock().unwrap().contains(&key), "went up again on the direct queue");
            gate.Signal(2).unwrap();
            assert_eq!(read_r8(dev, &direct, &texture), vec![0x55; 64 * 64], "the newer upload is the one that stays");
            // with nothing pending nothing goes up again
            write(0x66, &compute);
            texture::wait(dev, &own).unwrap();
            assert!(!AGAIN.lock().unwrap().contains(&key));
            refresh(direct.as_raw());
            assert_eq!(read_r8(dev, &direct, &texture), vec![0x66; 64 * 64]);
            forget(key);
            crate::gpu::uma::get().unwrap().free(mem as usize);
            dev.GetDeviceRemovedReason().unwrap();
        }
    }

    /// An upload on the title's queue waits there for the texture page mappings made before it,
    /// as one on XCL's upload queue does: without the wait its copy can run into tiles whose
    /// mapping has not run yet (a copy-engine write page fault on NVIDIA).
    #[test]
    fn gpu_a_title_queue_upload_waits_for_the_page_mappings_before_it() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let Some(mapped) = super::super::vram::note_mapping_for_test(dev) else {
                crate::gpu::recomp::runner::skip_test("no texture pages on this device");
                return;
            };
            let key = queue.as_raw() as usize;
            assert!(super::super::vram::waited_for_test(raw_device as usize, key) < mapped);
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let _queue_uploads = DirectQueueUploads::new(&queue);
            let (item, _mem) = r8_item(&texture, 0x3C);
            own_work(|| submit_on(dev, &queue, &mut [item], false)).unwrap();
            // Other tests and late releases map and unmap pages on the same device meanwhile, so
            // the upload waits for the value at its submit: at least the mapping made above, and
            // no more than the device has reached.
            let waited = super::super::vram::waited_for_test(raw_device as usize, key);
            let now = super::super::vram::mapping_value_for_test(raw_device as usize);
            assert!(
                mapped <= waited && waited <= now,
                "the title queue's upload must wait for the page mappings made before it (made {mapped}, waited for {waited}, device at {now})"
            );
            assert_eq!(read_r8(dev, &queue, &texture), vec![0x3C; 64 * 64]);
        }
    }

    #[test]
    fn gpu_an_upload_still_running_is_kept_when_its_wait_times_out() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let gate: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let key = queue.as_raw() as usize;
            let _queue_uploads = DirectQueueUploads::new(&queue);
            let (item, _mem) = r8_item(&texture, 0x77);
            own_work(|| submit_on(dev, &queue, &mut [item], false)).unwrap();
            {
                let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
                let mut slot = state.lock().unwrap();
                let q = slot.as_mut().unwrap();
                let retired = reclaim(q, 0, 50);
                assert_eq!(q.in_flight.len(), 1, "a batch the GPU has not run stays in flight when its wait times out");
                assert!(q.bytes > 0 && retired.is_empty());
            }
            gate.Signal(1).unwrap();
            {
                let state = ON_QUEUE.lock().unwrap().get(&key).unwrap().clone();
                let mut slot = state.lock().unwrap();
                let q = slot.as_mut().unwrap();
                let retired = reclaim(q, 0, 10_000);
                assert!(q.in_flight.is_empty() && q.bytes == 0);
                drop(slot);
                retired.into_iter().for_each(texture_upload::give_back);
            }
            assert_eq!(read_r8(dev, &queue, &texture), vec![0x77; 64 * 64]);
        }
    }

    /// Real uploads, dirty-page detection and a source changing after registration:
    /// bookkeeping alone cannot show that the bytes the GPU sees follow the mirror.
    #[test]
    fn gpu_mirror_upload_follows_cpu_writes_and_later_mapping_changes() {
        use crate::hle::kernelx;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
        use windows_sys::Win32::System::Memory as mem;

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        // Larger than all four UMA windows together. These public allocations
        // must use the watched Windows fallback, reserving space rather than RAM.
        const SIZE: usize = 24usize << 30;
        const OFFSET: usize = 0x2_0000;
        const PAGE: usize = 0x1_0000;
        struct Reservation(usize);
        impl Drop for Reservation {
            fn drop(&mut self) {
                unsafe { kernelx::VirtualFree(self.0 as *mut c_void, 0, mem::MEM_RELEASE); }
            }
        }
        struct RegisteredTexture(usize);
        impl Drop for RegisteredTexture {
            fn drop(&mut self) { forget(self.0); }
        }
        struct PhysicalPage { id: usize, at: usize }
        impl Drop for PhysicalPage {
            fn drop(&mut self) {
                unsafe {
                    if kernelx::physical_page_at(self.at) {
                        kernelx::MapTitlePhysicalPages(self.at as *mut c_void, 1, 0, 4, std::ptr::null_mut());
                    }
                    kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, &mut self.id);
                }
            }
        }
        unsafe fn reserve(protect: u32) -> Reservation {
            let at = kernelx::VirtualAlloc(std::ptr::null(), SIZE, 0x2040_2000, protect) as usize;
            assert_ne!(at, 0, "reserve-only fallback must succeed");
            let reservation = Reservation(at);
            assert!(!crate::gpu::uma::get().unwrap().contains(at), "exercise the Windows fallback");
            assert!(kernelx::in_graphics_reservation(at), "fallback must be write-watched");
            reservation
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let _queue_uploads = DirectQueueUploads::new(&queue);
            let cpu = reserve(mem::PAGE_READWRITE);
            let gpu = reserve(0x801);
            let (src, va) = (cpu.0 + OFFSET, gpu.0 + OFFSET);
            assert_eq!(kernelx::mirrors::source(va), Some(src));
            assert_eq!(kernelx::VirtualAlloc(src as *const c_void, PAGE, mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize, src);
            let console = console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1);
            assert!(xg::Texture::new(&console).unwrap().size() <= PAGE as u64);
            let mut texture = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut texture,
            ).unwrap();
            let texture: ID3D12Resource = texture.unwrap();
            let key = texture.as_raw() as usize;
            register(raw_device, texture.as_raw(), va, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
            let _registered = RegisteredTexture(key);
            for value in [0x3D, 0x9A] {
                std::ptr::write_bytes(src as *mut u8, value, PAGE);
                refresh(queue.as_raw());
                assert_eq!(read_r8(dev, &queue, &texture), vec![value; 64 * 64], "GPU contents follow CPU writes");
                assert_eq!(address(key), Some(va), "the title address stays in the GPU view");
            }
            let (mut count, mut id) = (1usize, 0usize);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut count, &mut id), 1);
            let mut mapped = PhysicalPage { id, at: va };
            assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, &mut mapped.id) as usize, va);
            assert!(kernelx::physical_page_at(va));
            let mut info: mem::MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(mem::VirtualQuery(va as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
            assert_eq!(info.State, mem::MEM_RESERVE, "exercise the lazy mapping before its first touch");
            assert_eq!(mirror_source(va), va, "a mapped lazy page overrides the CPU mirror");
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0; 64 * 64], "the untouched physical page supplies zeros");
            std::ptr::write_bytes(va as *mut u8, 0xC7, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0xC7; 64 * 64]);
            assert_eq!(kernelx::MapTitlePhysicalPages(va as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, va);
            assert!(!kernelx::physical_page_at(va));
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &texture), vec![0x9A; 64 * 64], "unmapping restores the earlier CPU view");
            assert_eq!(address(key), Some(va));

            // the queue's page mappings: a texture registered over a page mapped into the GPU
            // view reads the pool page, where it is kept
            struct Pool(Vec<usize>);
            impl Drop for Pool {
                fn drop(&mut self) {
                    unsafe { kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), self.0.len(), self.0.as_mut_ptr()) };
                }
            }
            let (mut n, mut ids) = (2usize, vec![0usize; 2]);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, ids.as_mut_ptr()), 1);
            let mut pool = Pool(ids);
            let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 2, 0, 4, pool.0.as_mut_ptr()) as usize;
            assert_ne!(home, 0);
            std::ptr::write_bytes(home as *mut u8, 0x51, PAGE);
            std::ptr::write_bytes((home + PAGE) as *mut u8, 0x62, PAGE);
            let g = va + 4 * PAGE;
            map_pages(g, &[[0, 0, 1]], home, 2);
            let mut paged = None;
            dev.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                D3D12_RESOURCE_STATE_COMMON, None, &mut paged,
            ).unwrap();
            let paged: ID3D12Resource = paged.unwrap();
            register(raw_device, paged.as_raw(), g, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
            let _paged = RegisteredTexture(paged.as_raw() as usize);
            assert!(TEXTURES.lock().unwrap().by_res.get(&(paged.as_raw() as usize)).is_some_and(|e| e.paged && e.src == g));
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x51; 64 * 64], "the pool page mapped there");
            // a mapping that changes under it: a pool page written and looked at before it was
            // mapped, with no write since; the same bytes in another page; an unmap
            map_pages(g, &[[0, 1, 1]], home, 2);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "a clean pool page newly mapped");
            std::ptr::write_bytes(home as *mut u8, 0x62, PAGE);
            let reread = rereads();
            map_pages(g, &[[0, 0, 1]], home, 2);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "equal bytes in the old and the new page");
            assert!(rereads() > reread, "read again for the mapping, equal bytes or not");
            map_pages(g, &[[2, 0, 1]], home, 2);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0; 64 * 64], "unmapped: nothing");
            map_pages(g, &[[0, 1, 1]], home, 2);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64]);
            // writes where the page is kept: in the pool; just before the page moves into the CPU
            // view, with no look in between; where it is kept after that; by its page number
            // (`mark_hot`: the looks take those blocks now, not once the walk finds them)
            std::ptr::write_bytes((home + PAGE) as *mut u8, 0x73, PAGE);
            mark_hot(home, 2 * PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x73; 64 * 64], "a write to the pool page");
            std::ptr::write_bytes((home + PAGE) as *mut u8, 0x84, PAGE);
            let kept = src + 6 * PAGE;
            let mut one = [pool.0[1]];
            assert_eq!(kernelx::MapTitlePhysicalPages(kept as *mut c_void, 1, 0, 4, one.as_mut_ptr()) as usize, kept);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x84; 64 * 64], "a write made just before the page moved");
            std::ptr::write_bytes(kept as *mut u8, 0x95, PAGE);
            mark_hot(kept, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x95; 64 * 64], "a write where the page is kept now");
            assert!(kernelx::write_physical_pages(&[pool.0[1]], 0, &[0xA6; PAGE]));
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0xA6; 64 * 64], "a write by page number");
            // the GPU's write of a submitted list stays over a CPU write, and gives way to a later
            // mapping; a CPU write after that goes up
            let write = capture_gpu_write(paged.as_raw() as usize, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES).unwrap();
            publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
            std::ptr::write_bytes(kept as *mut u8, 0xB7, PAGE);
            mark_hot(kept, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0xA6; 64 * 64], "the GPU's");
            map_pages(g, &[[0, 0, 1]], home, 2);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0x62; 64 * 64], "a later mapping takes it back");
            std::ptr::write_bytes(home as *mut u8, 0xC8, PAGE);
            mark_hot(home, PAGE);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &paged), vec![0xC8; 64 * 64], "and a CPU write after it goes up");
            assert_eq!(kernelx::MapTitlePhysicalPages(kept as *mut c_void, 1, 0, 4, std::ptr::null_mut()) as usize, kept);
            dev.GetDeviceRemovedReason().unwrap();
        }
    }

    /// A physical page mapped into a GPU view but not used yet (reserved until its first
    /// access, `kernelx::lazy`) is that address's own source, not the CPU view behind it.
    /// (Test by Kalmarv, review of PR #283.)
    #[test]
    fn a_lazily_mapped_page_in_a_gpu_view_is_its_own_source() {
        use crate::hle::kernelx;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const VIEW: usize = 16 << 20;
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return };
            let cpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
            let gpu = VirtualAlloc(std::ptr::null(), VIEW, MEM_RESERVE, PAGE_READWRITE) as usize;
            kernelx::mirrors::reserved(cpu, VIEW, 0x2040_2000, 0x04);
            kernelx::mirrors::reserved(gpu, VIEW, 0x2040_2000, 0x801);
            assert_eq!(mirror_source(gpu + 0x2_0000), cpu + 0x2_0000); // nothing mapped: the CPU view
            let (mut n, mut pages) = (1usize, [0usize; 1]);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let at = gpu + 0x2_0000;
            // a texture placed there before the page is mapped reads the CPU view …
            let mut d = [0u8; 0x38];
            d[0..4].copy_from_slice(&3u32.to_le_bytes());
            d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
            d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
            d[0x1C..0x1E].copy_from_slice(&1u16.to_le_bytes());
            d[0x1E..0x20].copy_from_slice(&1u16.to_le_bytes());
            d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
            d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
            d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
            let tex = Arc::new(xg::Texture::new(&d).unwrap());
            let mut e = Entry { device: 0, committed_bytes: 0, va: at, src: mirror_source(at), in_gpu_view: true, paged: false, tex, cap: None, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, gpu_writers: Vec::new(), cpu_backed: true, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false };
            assert_eq!(e.src, cpu + 0x2_0000);
            assert!(!recheck_source(&mut e), "nothing changed yet");
            assert_eq!(kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, at);
            // … and the page mapped under it later, uploaded again
            assert!(recheck_source(&mut e));
            assert_eq!(e.src, at);
            assert!(e.pending);
            PENDING.fetch_sub(1, Ordering::Relaxed);
            let before = mirror_source(at);
            (at as *mut u32).write_volatile(7); // its first use commits it
            let after = mirror_source(at);
            let mut none = [0usize; 1];
            kernelx::MapTitlePhysicalPages(at as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), 1, pages.as_mut_ptr());
            kernelx::mirrors::released(cpu);
            VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
            VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
            assert_eq!(after, at);
            assert_eq!(before, at, "a page mapped at the address but not used yet is its source too");
        }
    }

    thread_local! {
        /// the VirtualQuery calls `mirror_source` made on this thread
        pub(super) static QUERIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// `remap_compare` on this thread (None: as the environment says)
        pub(super) static REMAP_COMPARE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// One call of the queue's page-mapping method: `ranges` (kind, start, count) from GPU-view
    /// address `dest` on, in the pool of `pages` pages at `pool`.
    unsafe fn map_pages(dest: usize, ranges: &[[u32; 3]], pool: usize, pages: u32) {
        // (a batch: the first destination, the number of ranges, a pointer to them)
        let batch = [dest as u64, ranges.len() as u64, ranges.as_ptr() as u64];
        assert!(crate::hle::kernelx::mirrors::apply_batches(1, batch.as_ptr() as usize, pool, pages).is_some());
    }

    /// A pair of views of `size` bytes (a size of the test's own: no other test's views pair with
    /// these) and `n` physical pages of the title at their home, the pool: (CPU view, GPU view,
    /// the pages, their home).
    unsafe fn paged_views(size: usize, n: usize) -> (usize, usize, Vec<usize>, usize) {
        use crate::hle::kernelx::{self, mirrors};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_RESERVE, PAGE_READWRITE};
        let cpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        let gpu = VirtualAlloc(std::ptr::null(), size, MEM_RESERVE, PAGE_READWRITE) as usize;
        assert!(cpu != 0 && gpu != 0);
        mirrors::reserved(cpu, size, 0x2040_2000, 0x04);
        assert!(mirrors::reserved(gpu, size, 0x2040_2000, 0x801));
        let (mut k, mut pages) = (n, vec![0usize; n]);
        assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut k, pages.as_mut_ptr()), 1);
        let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), n, 0, 4, pages.as_mut_ptr()) as usize;
        assert_ne!(home, 0);
        (cpu, gpu, pages, home)
    }

    /// The pages and the views of `paged_views` go.
    unsafe fn drop_paged_views(cpu: usize, gpu: usize, mut pages: Vec<usize>) {
        use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE};
        crate::hle::kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), pages.len(), pages.as_mut_ptr());
        crate::hle::kernelx::mirrors::released(cpu);
        VirtualFree(cpu as *mut c_void, 0, MEM_RELEASE);
        VirtualFree(gpu as *mut c_void, 0, MEM_RELEASE);
    }

    /// A texture over GPU-view pages the queue's page mappings named is read at its own address
    /// through a table of where each page is kept, found with no VirtualQuery; one over pages
    /// never named takes the CPU view, as before. The table counts its pages by kind.
    #[test]
    fn a_texture_over_mapped_pages_is_read_where_they_are_kept() {
        use crate::hle::kernelx::mirrors::PAGE;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(179 * PAGE, 2);
            std::ptr::write_bytes(home as *mut u8, 0x5A, PAGE);
            assert_eq!(VirtualAlloc(cpu as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu);
            std::ptr::write_bytes(cpu as *mut u8, 0x77, PAGE);
            // pool page 0 at view page 1, view page 2 unmapped
            map_pages(gpu + PAGE, &[[0, 0, 1], [2, 0, 1]], home, 2);
            let queries = || QUERIES.with(|n| n.get());
            let q = queries();
            assert_eq!(source_of(gpu + PAGE + 0x100, 0x4000), (gpu + PAGE + 0x100, true), "over a mapped page: its own address");
            assert_eq!(source_of(gpu + 2 * PAGE, 0x4000), (gpu + 2 * PAGE, true), "over an unmapped one too");
            assert_eq!(queries(), q, "no VirtualQuery");
            assert_eq!(source_of(gpu + 5 * PAGE, 0x4000), (cpu + 5 * PAGE, false), "never named: the CPU view, as before");
            assert_eq!(queries(), q + 1);
            // a texture over view pages 0 to 3: never named, kept at the pool, nothing, never named
            let before = page_counts();
            let m = page_map(gpu + PAGE - 0x2000, 2 * PAGE + 0x4000, true).expect("a table");
            let after = page_counts();
            assert_eq!(std::array::from_fn::<u64, 4, _>(|k| after[k] - before[k]), [1, 0, 2, 1]);
            assert!(page_map(gpu + PAGE, 0x4000, false).is_some() && page_counts() == after, "a table of its own is not counted");
            assert!(page_map(gpu + 10 * PAGE, PAGE, true).is_none(), "no page named");
            let mut b = vec![0xEEu8; 3 * PAGE];
            m.copy(gpu, &mut b);
            assert!(b[..PAGE].iter().all(|&x| x == 0x77), "the CPU view under a page never named");
            assert!(b[PAGE..2 * PAGE].iter().all(|&x| x == 0x5A), "the pool page where it is kept");
            assert!(b[2 * PAGE..].iter().all(|&x| x == 0), "nothing");
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// The GPU's write of a texture read through its pages counts from the submit of the list
    /// that records it: a mapping changed by a later call takes the texture back (its pages go up
    /// again as they are), one changed before that submit leaves it the GPU's – a list recorded
    /// before the call and submitted after it, a list submitted again – and a list reset writes
    /// nothing more.
    #[test]
    fn a_gpu_write_counts_from_the_submit_of_its_list() {
        use crate::hle::kernelx::mirrors::{self, PAGE};
        use texture_upload::{Again, Change};
        let _guard = TEST_LOCK.lock().unwrap();
        // (no submit looks while a texture of no resource is in the table)
        let _refresh = REFRESH.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(181 * PAGE, 2);
            map_pages(gpu, &[[0, 0, 1]], home, 2);
            recheck_gpu_view_sources();
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
            assert_eq!(tex.size() as usize, PAGE);
            // a key of no resource, never dereferenced
            let res = 0x7E57_0000_5000usize;
            let known: texture_upload::Known = Default::default();
            texture_upload::all_sent(&known, gpu, PAGE);
            let e = Entry { device: 0, va: gpu, src: gpu, in_gpu_view: true, paged: true, tex, cap: None, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true };
            TEXTURES.lock().unwrap().insert(res, e);
            TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
            let state = || TEXTURES.lock().unwrap().by_res.get(&res).map(|e| (e.gpu_written, e.written_call)).unwrap();
            let again = || (AGAIN.lock().unwrap().remove(&res), texture_upload::take_again(&known, 0, 0));
            let page_again = || (true, Again::Now(Change::Parts(vec![(0, PAGE)])));
            let queue = WriterQueueId { raw: 0x7E57_0000_6000, generation: 1 };
            let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

            // recorded before a call, submitted after it
            let w1 = capture_gpu_write(res, all).unwrap();
            assert_eq!(state(), (false, 0), "nothing is marked as it is recorded");
            map_pages(gpu, &[[0, 1, 1]], home, 2);
            let c1 = mirrors::calls();
            publish_gpu_writes(queue, &[w1]);
            assert!(state().0 && state().1 >= c1, "marked and stamped at its submit");
            recheck_gpu_view_sources();
            assert!(state().0, "the GPU's write came after the mapping");
            assert_eq!(again(), (false, Again::Nothing));
            // a mapping changed by a later call takes it back
            map_pages(gpu, &[[2, 0, 1]], home, 2);
            recheck_gpu_view_sources();
            assert!(!state().0, "an older GPU write gives way");
            assert_eq!(again(), page_again(), "the page goes up again as it is, with no comparison");
            // a segment submitted before a call and again after it
            let w2 = capture_gpu_write(res, all).unwrap();
            publish_gpu_writes(queue, &[w2]);
            map_pages(gpu, &[[0, 0, 1]], home, 2);
            publish_gpu_writes(queue, &[w1, w2]);
            recheck_gpu_view_sources();
            assert!(state().0, "the second submit came after the mapping");
            assert_eq!(again(), (false, Again::Nothing));
            // a submit of segments that write nothing marks nothing
            map_pages(gpu, &[[0, 1, 1]], home, 2);
            publish_gpu_writes(queue, &[]);
            recheck_gpu_view_sources();
            assert!(!state().0);
            assert_eq!(again(), page_again());
            forget(res);
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// The pages a mapping changed under a texture read through its pages are compared with what
    /// they held at its last upload (`remap_compare`): a page with the same bytes sends nothing,
    /// other bytes and an unmapped page go up. With the comparison off, and for a render target,
    /// they go up as they are.
    #[test]
    fn remapped_pages_are_compared_with_what_they_held() {
        use crate::hle::kernelx::mirrors::PAGE;
        use texture_upload::{Again, Change};
        let _guard = TEST_LOCK.lock().unwrap();
        // (no submit looks while a texture of no resource is in the table)
        let _refresh = REFRESH.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(185 * PAGE, 3);
            // pool pages 0 and 1 hold the same bytes, page 2 others
            std::ptr::write_bytes(home as *mut u8, 0x3C, 2 * PAGE);
            std::ptr::write_bytes((home + 2 * PAGE) as *mut u8, 0x4D, PAGE);
            map_pages(gpu, &[[0, 0, 1]], home, 3);
            map_pages(gpu + PAGE, &[[0, 0, 1]], home, 3);
            recheck_gpu_view_sources();
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
            assert_eq!(tex.size() as usize, PAGE);
            // keys of no resource, never dereferenced: a texture, a render target
            let (res, rt) = (0x7E57_0000_B000usize, 0x7E57_0000_C000usize);
            let known: texture_upload::Known = Default::default();
            let rt_known: texture_upload::Known = Default::default();
            for (r, at, k, target) in [(res, gpu, &known, false), (rt, gpu + PAGE, &rt_known, true)] {
                texture_upload::all_sent(k, at, PAGE);
                let e = Entry { device: 0, cap: None, va: at, src: at, in_gpu_view: true, paged: true, tex: Arc::clone(&tex), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(k), target, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true };
                TEXTURES.lock().unwrap().insert(r, e);
                TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
            }
            let all: Vec<usize> = (gpu..gpu + PAGE).step_by(0x1000).collect();
            // what an upload compares (and remembers)
            let look = |dirty: &[usize]| {
                let m = page_map(gpu, PAGE, false).unwrap();
                texture_upload::changed(&[texture_upload::Written { src: gpu, size: PAGE, dirty, known: &known, pages: Some(&m) }], true).0.remove(0)
            };
            let whole = Change::Parts(vec![(0, PAGE)]);
            assert_eq!(look(&all), whole, "nothing known of it yet: all of it differs");
            REMAP_COMPARE.with(|c| c.set(Some(true)));
            let remap = |ranges: &[[u32; 3]]| {
                map_pages(gpu, ranges, home, 3);
                recheck_gpu_view_sources();
                assert!(AGAIN.lock().unwrap().remove(&res), "due at the next upload");
                assert_eq!(texture_upload::take_again(&known, 0, 0), Again::Nothing, "nothing sent with no comparison");
                let pages = texture_upload::take_recheck(&known, gpu);
                assert_eq!(pages, all, "its pages under the mapping, to compare");
                look(&pages)
            };
            assert_eq!(remap(&[[0, 1, 1]]), Change::None, "a page with the same bytes: nothing goes up");
            assert_eq!(remap(&[[0, 2, 1]]), whole, "other bytes go up");
            assert_eq!(remap(&[[2, 0, 1]]), whole, "unmapped: zeros");
            // a render target goes up as it is
            map_pages(gpu + PAGE, &[[0, 1, 1]], home, 3);
            recheck_gpu_view_sources();
            assert!(AGAIN.lock().unwrap().remove(&rt));
            assert_eq!(texture_upload::take_again(&rt_known, 0, 0), Again::Now(whole.clone()), "a render target: with no comparison");
            assert!(texture_upload::take_recheck(&rt_known, gpu + PAGE).is_empty());
            // and so does everything with the comparison off
            REMAP_COMPARE.with(|c| c.set(Some(false)));
            map_pages(gpu, &[[0, 0, 1]], home, 3);
            recheck_gpu_view_sources();
            assert!(AGAIN.lock().unwrap().remove(&res));
            assert_eq!(texture_upload::take_again(&known, 0, 0), Again::Now(whole), "off: with no comparison");
            assert!(texture_upload::take_recheck(&known, gpu).is_empty());
            REMAP_COMPARE.with(|c| c.set(None));
            forget(res);
            forget(rt);
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// The GPU wrote a texture after its last upload, and its bytes were copied back (it is no
    /// longer `gpu_written`): what its pages held at that upload is not what the PC texture holds,
    /// so a page mapped under it again with those bytes still goes up.
    #[test]
    fn a_remapped_page_of_a_texture_the_gpu_wrote_is_not_taken_for_what_it_held() {
        use crate::hle::kernelx::mirrors::PAGE;
        use texture_upload::Change;
        let _guard = TEST_LOCK.lock().unwrap();
        // (no submit looks while a texture of no resource is in the table)
        let _refresh = REFRESH.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(187 * PAGE, 2);
            // pool pages 0 and 1 hold the same bytes
            std::ptr::write_bytes(home as *mut u8, 0x5E, 2 * PAGE);
            map_pages(gpu, &[[0, 0, 1]], home, 2);
            recheck_gpu_view_sources();
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
            assert_eq!(tex.size() as usize, PAGE);
            // a key of no resource, never dereferenced
            let res = 0x7E57_0000_D000usize;
            let known: texture_upload::Known = Default::default();
            texture_upload::all_sent(&known, gpu, PAGE);
            let e = Entry { device: 0, cap: None, va: gpu, src: gpu, in_gpu_view: true, paged: true, tex, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, placed: false, unmapped: false, generation: 0, known: Arc::clone(&known), target: false, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true };
            TEXTURES.lock().unwrap().insert(res, e);
            TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
            let all: Vec<usize> = (gpu..gpu + PAGE).step_by(0x1000).collect();
            let look = |dirty: &[usize]| {
                let m = page_map(gpu, PAGE, false).unwrap();
                texture_upload::changed(&[texture_upload::Written { src: gpu, size: PAGE, dirty, known: &known, pages: Some(&m) }], true).0.remove(0)
            };
            REMAP_COMPARE.with(|c| c.set(Some(true)));
            assert_eq!(look(&all), Change::Parts(vec![(0, PAGE)]), "its first upload");
            // the GPU writes it, and its bytes are copied back (`publish_download`)
            let queue = WriterQueueId { raw: 0x7E57_0000_E000, generation: 1 };
            publish_gpu_writes(queue, &[capture_gpu_write(res, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES).unwrap()]);
            {
                let mut t = TEXTURES.lock().unwrap();
                let e = t.by_res.get_mut(&res).unwrap();
                assert!(e.gpu_written);
                e.gpu_writers.clear();
                e.gpu_written = false;
            }
            // a page with the bytes it held at that upload is mapped under it
            map_pages(gpu, &[[0, 1, 1]], home, 2);
            recheck_gpu_view_sources();
            assert!(AGAIN.lock().unwrap().remove(&res), "due at the next upload");
            let compared = texture_upload::take_recheck(&known, gpu);
            assert_eq!(compared, all, "compared");
            assert_eq!(look(&compared), Change::All, "not what the PC texture holds: it goes up");
            REMAP_COMPARE.with(|c| c.set(None));
            forget(res);
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// A texture read through its pages finds its written pages through the GPU-view pages a
    /// write reaches: a write where a mapped page is kept, and one in the CPU view under a page
    /// the queue's page mappings never named; those that differ from what went up are sent.
    #[test]
    fn an_untouched_page_of_a_paged_texture_is_found_written() {
        use crate::hle::kernelx::mirrors::{views_of_written, PAGE};
        use texture_upload::{Change, Written};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(191 * PAGE, 1);
            assert_eq!(VirtualAlloc((cpu + PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu + PAGE);
            std::ptr::write_bytes(home as *mut u8, 0x21, PAGE);
            std::ptr::write_bytes((cpu + PAGE) as *mut u8, 0x43, PAGE);
            // a texture over view pages 0 (the pool page mapped there) and 1 (never named)
            map_pages(gpu, &[[0, 0, 1]], home, 1);
            let m = page_map(gpu, 2 * PAGE, false).expect("a table");
            let known: texture_upload::Known = Default::default();
            texture_upload::all_sent(&known, gpu, 2 * PAGE);
            let compare = |dirty: &[usize]| texture_upload::changed(&[Written { src: gpu, size: 2 * PAGE, dirty, known: &known, pages: Some(&m) }], true).0.remove(0);
            let all: Vec<usize> = (0..2 * PAGE / 0x1000).map(|k| gpu + k * 0x1000).collect();
            assert_eq!(compare(&all), Change::Parts(vec![(0, 2 * PAGE)]), "nothing was known of it");
            // a write where the mapped page is kept, and one in the CPU view under the other page
            let (a, b) = (home + 0x2000, cpu + PAGE + 0x3000);
            let mut written = vec![a, b];
            written.sort_unstable();
            let look = |written: &[usize]| {
                let mut twins = Vec::new();
                views_of_written(written, &mut twins);
                twins.sort_unstable();
                twins.dedup();
                assert!(twins.contains(&(gpu + 0x2000)) && twins.contains(&(gpu + PAGE + 0x3000)), "{twins:x?}");
                compare(&twins)
            };
            assert_eq!(look(&written), Change::None, "they hold what went up");
            *(a as *mut u8) ^= 1;
            *(b as *mut u8) ^= 1;
            assert_eq!(look(&written), Change::Parts(vec![(0x2000, 0x3000), (PAGE + 0x3000, PAGE + 0x4000)]));
            assert_eq!(look(&written), Change::None);
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// `written_pages` reports what was written and not taken, at any number, and leaves it reported.
    #[test]
    fn written_pages_are_reported_without_being_taken() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 1500;
        unsafe {
            let p = VirtualAlloc(std::ptr::null(), N << 12, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert!(written_pages(p, N << 12).is_empty());
            for k in 0..N {
                *((p + (k << 12) + 5) as *mut u8) = 1;
            }
            let all: Vec<usize> = (0..N).map(|k| p + (k << 12)).collect();
            assert_eq!(written_pages(p, N << 12), all);
            assert_eq!(written_pages(p + 0x1800, 0x1000), vec![p + 0x1000, p + 0x2000], "the pages a range lies on");
            // (they are still there for a look)
            let (mut buf, mut dirty, mut page) = (vec![std::ptr::null_mut(); 4096], Vec::new(), 0x1000);
            take_written(p, N << 12, &mut buf, &mut dirty, &mut page, None);
            assert_eq!(dirty, all);
            assert!(written_pages(p, N << 12).is_empty());
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            let plain = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            *(plain as *mut u8) = 1;
            assert!(written_pages(plain, 0x1000).is_empty(), "memory that is not watched");
            VirtualFree(plain as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A submit whose lists were closed before the last look began goes without a look of its own
    /// (`XCL_LOOK_SKIP`) – not once the walk has found a written block since: no look took that one.
    #[test]
    fn a_block_the_walk_found_since_ends_the_skip() {
        let list = 0x7E57_1157usize as *mut c_void;
        note_list_closed(list as usize);
        std::thread::sleep(std::time::Duration::from_millis(2));
        // (other tests' submits only raise the time of the last look)
        let frame = super::super::present::activity().0;
        note_look_began(now_us(), frame);
        let (began, _) = last_look();
        if WALK_FOUND.load(Ordering::Acquire) < began {
            assert!(closed_before_last_look(&[list]));
        }
        WALK_FOUND.store(u64::MAX, Ordering::Release);
        assert!(!closed_before_last_look(&[list]), "the look before did not take the block the walk found");
        // (the next submit of the process looks for itself: nothing is lost by this)
        WALK_FOUND.store(now_us(), Ordering::Release);
        forget_list_closed(list as usize);
    }

    #[test]
    fn closed_timestamp_cleared_on_list_reset() {
        let list = 0x7E57_2001usize as *mut c_void;
        note_list_closed(list as usize);
        let began = now_us() + 1000;
        assert!(closed_before_last_look_in(&[list], began, 5, 5, 0));
        // (a Reset of the list: list_x forgets its close)
        forget_list_closed(list as usize);
        assert!(!is_list_closed_for_test(list as usize), "a reset must clear CLOSED");
        assert!(!closed_before_last_look_in(&[list], began, 5, 5, 0), "reset list must not keep a stale CLOSED timestamp");
    }

    #[test]
    fn closed_timestamp_cleared_on_release_and_pointer_reuse() {
        let list = 0x7E57_2002usize as *mut c_void;
        note_list_closed(list as usize);
        let began = now_us() + 1000;
        assert!(closed_before_last_look_in(&[list], began, 7, 7, 0));
        // Release removes CLOSED before deallocation so a newly allocated list at the same
        // address does not inherit the old object's pre-look close timestamp.
        forget_list_closed(list as usize);
        assert!(!is_list_closed_for_test(list as usize));
        assert!(!closed_before_last_look_in(&[list], began, 7, 7, 0), "reused list pointer must not skip before closing");
    }

    #[test]
    fn new_frame_forces_look_even_for_pre_closed_list() {
        let list = 0x7E57_2003usize as *mut c_void;
        note_list_closed(list as usize);
        let began = now_us() + 1000;
        assert!(closed_before_last_look_in(&[list], began, 10, 10, 0), "same frame skips pre-closed list");
        assert!(!closed_before_last_look_in(&[list], began, 10, 11, 0), "new frame must force at least one fresh look");
        assert!(should_look(closed_before_last_look_in(&[list], began, 10, 11, 0), true, false));
        // `advance_look` advances monotonically across frames and never rewinds on a late round.
        let mut st = (0u64, u64::MAX);
        advance_look(&mut st, 100, 0);
        assert_eq!(st, (100, 0));
        advance_look(&mut st, 200, 0);
        assert_eq!(st, (200, 0));
        advance_look(&mut st, 150, 0);
        assert_eq!(st, (200, 0));
        advance_look(&mut st, 250, 1);
        assert_eq!(st, (250, 1));
        advance_look(&mut st, 300, 0);
        assert_eq!(st, (250, 1));
        forget_list_closed(list as usize);
    }

    #[test]
    fn same_frame_pre_closed_lists_skip_look_when_enabled() {
        let l1 = 0x7E57_2004usize as *mut c_void;
        let l2 = 0x7E57_2005usize as *mut c_void;
        note_list_closed(l1 as usize);
        note_list_closed(l2 as usize);
        let began = now_us() + 1000;
        let old = closed_before_last_look_in(&[l1, l2], began, 12, 12, began - 1);
        assert!(old);
        assert!(!should_look(old, true, false), "XCL_LOOK_SKIP=1 skips look for same-frame pre-closed lists");
        assert!(should_look(old, false, false), "default off still runs look");
        forget_list_closed(l1 as usize);
        forget_list_closed(l2 as usize);
    }

    #[test]
    fn list_closed_after_look_began_runs_look() {
        let l1 = 0x7E57_2006usize as *mut c_void;
        let l2 = 0x7E57_2007usize as *mut c_void;
        note_list_closed(l1 as usize);
        std::thread::sleep(std::time::Duration::from_millis(2));
        let began = now_us();
        std::thread::sleep(std::time::Duration::from_millis(2));
        note_list_closed(l2 as usize);
        let old = closed_before_last_look_in(&[l1, l2], began, 15, 15, 0);
        assert!(!old, "list closed after LOOK_BEGAN must force a look even in the same frame");
        assert!(should_look(old, true, false));
        forget_list_closed(l1 as usize);
        forget_list_closed(l2 as usize);
    }

    #[test]
    fn walk_found_at_or_after_look_began_runs_look() {
        let list = 0x7E57_2008usize as *mut c_void;
        note_list_closed(list as usize);
        let began = now_us() + 1000;
        assert!(closed_before_last_look_in(&[list], began, 20, 20, began - 1));
        assert!(!closed_before_last_look_in(&[list], began, 20, 20, began), "WALK_FOUND == LOOK_BEGAN must run look");
        assert!(!closed_before_last_look_in(&[list], began, 20, 20, began + 1), "WALK_FOUND > LOOK_BEGAN must run look");
        assert!(should_look(closed_before_last_look_in(&[list], began, 20, 20, began), true, false));
        forget_list_closed(list as usize);
    }

    #[test]
    fn look_gen_is_the_exact_rule_unless_asked() {
        assert_eq!(parse_look_gen(None), LookGen::Entry);
        assert_eq!(parse_look_gen(Some("1")), LookGen::Entry);
        assert_eq!(parse_look_gen(Some(" 0 ")), LookGen::Off);
        assert_eq!(parse_look_gen(Some("Close")), LookGen::Close);
    }

    /// A look that began after the submit was called took every page written before the call; one
    /// that began at the same microsecond or earlier did not, nor one the walk found a block after.
    #[test]
    fn only_a_look_begun_after_the_call_is_shared() {
        assert!(look_since_entry_in(100, 101, 0));
        assert!(look_since_entry_in(100, 101, 100));
        assert!(!look_since_entry_in(100, 100, 0), "equal times do not order the look after the call");
        assert!(!look_since_entry_in(100, 99, 0));
        assert!(!look_since_entry_in(0, 0, 0), "no look yet");
        assert!(!look_since_entry_in(100, 101, 101), "the walk found a block when the look began");
        assert!(!look_since_entry_in(100, 101, 500), "the walk found a block after the look began");
    }

    /// A list executed again without a new Close is not taken for one whose writes came before it.
    #[test]
    fn a_submitted_list_needs_a_new_close_to_skip() {
        let list = 0x7E57_2009usize as *mut c_void;
        note_list_closed(list as usize);
        let began = now_us() + 1000;
        assert!(closed_before_last_look_in(&[list], began, 30, 30, 0));
        note_lists_submitted(&[list]);
        assert!(!is_list_closed_for_test(list as usize));
        assert!(!closed_before_last_look_in(&[list], began, 30, 30, 0), "re-execution without Close must look");
        note_list_closed(list as usize);
        assert!(closed_before_last_look_in(&[list], now_us() + 1000, 30, 30, 0));
        forget_list_closed(list as usize);
    }

    #[test]
    fn a_round_in_flight_covers_lists_closed_before_it_began() {
        assert!(round_covers_in(Some(10), Some((11, 4)), 4, 0));
        assert!(!round_covers_in(Some(11), Some((11, 4)), 4, 0), "closed when the round began");
        assert!(!round_covers_in(Some(12), Some((11, 4)), 4, 0), "closed after the round began");
        assert!(!round_covers_in(Some(10), Some((11, 4)), 5, 0), "the round began in an earlier frame");
        assert!(!round_covers_in(Some(10), Some((11, 4)), 4, 11), "the walk found a block since");
        assert!(!round_covers_in(None, Some((11, 4)), 4, 0), "a list not seen closing");
        assert!(!round_covers_in(Some(10), None, 4, 0), "no round in flight");
    }

    /// A submit waiting for a round wakes when the round ends (not at its timeout), and a list's
    /// close wakes the look thread once.
    #[test]
    fn a_round_end_wakes_its_waiter_and_a_kick_wakes_the_thread() {
        let began = now_us();
        let round = round_began(began, 0);
        assert_eq!(round_in_flight(), Some((began, 0)));
        let ender = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            drop(round);
        });
        let t = std::time::Instant::now();
        wait_round_end(began, std::time::Duration::from_secs(10));
        assert!(t.elapsed() < std::time::Duration::from_secs(5), "the waiter slept to its timeout");
        assert_eq!(round_in_flight(), None);
        ender.join().unwrap();
        kick_round();
        assert!(wait_kick(std::time::Duration::from_secs(5)));
        assert!(!wait_kick(std::time::Duration::from_millis(1)), "a kick is taken once");
    }

    /// Pages found ahead of a submit are kept until one takes them, are not reported again, and a
    /// page written after that is found again.
    #[test]
    fn pages_found_ahead_are_kept_for_the_next_submit() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const N: usize = 256;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N << 12, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
            let ahead = Mutex::new(Vec::new());
            let write = |k: usize| ((base + (k << 12)) as *mut u8).write_volatile(1);
            for k in (0..N).step_by(2) {
                write(k);
            }
            assert_eq!(take_piece(base, N << 12, &mut buf, &ahead), N / 2, "past a full buffer too");
            assert_eq!(*ahead.lock().unwrap(), (0..N).step_by(2).map(|k| base + (k << 12)).collect::<Vec<_>>());
            let (mut dirty, mut page) = (Vec::new(), 0u32);
            take_written(base, N << 12, &mut buf, &mut dirty, &mut page, None);
            assert!(dirty.is_empty(), "a look does not find them again");
            write(8);
            write(9);
            assert_eq!(take_piece(base, N << 12, &mut buf, &ahead), 2);
            assert_eq!(ahead.lock().unwrap()[N / 2..], [base + 0x8000, base + 0x9000], "written again: found again, behind the others");
            // (only of its own piece)
            write(0);
            write(200);
            assert_eq!(take_piece(base + (100 << 12), 100 << 12, &mut buf, &ahead), 0);
            assert_eq!(take_piece(base + (100 << 12), 101 << 12, &mut buf, &ahead), 1);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// More written pages than one call reports: each is found once, in order, and the look
    /// resets them – a buffer that fills in the middle of the range and one that fills exactly.
    #[test]
    fn written_pages_past_a_full_buffer_are_all_found_once() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 1000;
        const PAGE: usize = 0x1000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert!(base != 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
            let (mut dirty, mut page) = (Vec::new(), 0u32);
            take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
            for written in [(0..PAGES).filter(|i| i % 7 != 3).collect::<Vec<_>>(), (0..128).map(|i| i * 5).collect()] {
                let want: Vec<usize> = written.iter().map(|i| base + i * PAGE).collect();
                for &a in &want {
                    (a as *mut u8).write_volatile(1);
                }
                dirty.clear();
                take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
                assert_eq!(page as usize, PAGE);
                assert_eq!(dirty, want, "{} pages written", want.len());
                dirty.clear();
                take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
                assert!(dirty.is_empty(), "the look reset what it reported");
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A write-watch call asks for `first_len` addresses first, never for more than the pages left,
    /// and with `XCL_WATCH_SMALL_CALLS=0` for the whole buffer every call, as before.
    #[test]
    fn write_watch_calls_ask_for_what_their_range_can_hold() {
        const PAGE: usize = 0x1000;
        let base = 0x7_0000_0000usize;
        assert_eq!(watch_call_len(16384, base, base + (64 << 20), true, 512), 512);
        assert_eq!(watch_call_len(16384, base, base + (64 << 20), true, 64), 64, "a number given");
        assert_eq!(watch_call_len(16384, base, base + (64 << 20), false, 512), 16384, "after a full reply: the whole buffer");
        assert_eq!(watch_call_len(16384, base, base + 100 * PAGE, true, 512), 100, "a range of fewer pages");
        assert_eq!(watch_call_len(16384, base + 600 * PAGE, base + 1000 * PAGE, false, 512), 400, "the pages left");
        assert_eq!(watch_call_len(64, base, base + (64 << 20), true, 512), 64, "never more than the buffer");
        assert_eq!(watch_call_len(16384, base + 0x800, base + PAGE + 1, true, 512), 2, "the pages a range lies on");
        assert_eq!(watch_call_len(16384, base, base + 100 * PAGE, true, 0), 16384, "XCL_WATCH_SMALL_CALLS=0");
        assert_eq!(watch_call_len(16384, base, base + 100 * PAGE, false, 0), 16384, "XCL_WATCH_SMALL_CALLS=0");
    }

    /// A look's empty call asks for `first_watch_call_len` addresses, not for its whole 16384-entry
    /// buffer, and a range with more written pages than that still has each of them found once and
    /// reset.
    #[test]
    fn a_look_asks_for_few_addresses_first_and_loses_none() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 1000;
        const PAGE: usize = 0x1000;
        let first_len = first_watch_call_len();
        if first_len == 0 || first_len >= 600 {
            return;
        }
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 16384];
            let (mut dirty, mut page) = (Vec::new(), 0u32);
            take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
            let mut m = WatchMeasurement::default();
            dirty.clear();
            assert!(take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, Some(&mut m)));
            assert!(dirty.is_empty());
            assert_eq!((m.calls, m.asked), (1, first_len as u64), "an empty look asks for first_len addresses");
            // more than first_len pages written, and every page written (the second call fills exactly)
            for written in [600usize, PAGES] {
                for k in 0..written {
                    ((base + k * PAGE) as *mut u8).write_volatile(1);
                }
                let mut m = WatchMeasurement::default();
                dirty.clear();
                assert!(take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, Some(&mut m)));
                assert_eq!(dirty, (0..written).map(|k| base + k * PAGE).collect::<Vec<_>>(), "{written} pages written");
                assert_eq!((m.calls, m.asked), (2, PAGES as u64), "first_len addresses, then the pages left");
                dirty.clear();
                take_written(base, PAGES * PAGE, &mut buf, &mut dirty, &mut page, None);
                assert!(dirty.is_empty(), "the look reset what it reported");
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    #[ignore = "manual Windows GetWriteWatch timing"]
    fn benchmark_write_watch_calls_against_gap_bytes() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGE: usize = 0x1000;
        const SIZE: usize = 49 << 20;
        fn distribution(mut samples: Vec<u64>) -> (u64, u64, u64) {
            samples.sort_unstable();
            (samples[0], samples[samples.len() / 2], samples[samples.len() - 1])
        }
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 64];
            let (mut dirty, mut page) = (Vec::with_capacity(64), 0u32);
            assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
            for gap_mb in [4usize, 6, 8, 10, 16] {
                let gap = gap_mb << 20;
                let spans: Vec<usize> = (0..4).map(|i| base + i * (PAGE + gap)).collect();
                let mut samples: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
                for trial in 0..9 {
                    let order = if trial % 2 == 0 { [false, true] } else { [true, false] };
                    for merged in order {
                        for written in [false, true] {
                            dirty.clear();
                            assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
                            dirty.clear();
                            if written {
                                for &at in &spans { (at as *mut u8).write_volatile(1) }
                            }
                            let mut measurement = WatchMeasurement::default();
                            if merged {
                                assert!(take_written(spans[0], spans[3] + PAGE - spans[0], &mut buf, &mut dirty, &mut page, Some(&mut measurement)));
                                assert_eq!(measurement.calls, 1);
                            } else {
                                for &at in &spans {
                                    assert!(take_written(at, PAGE, &mut buf, &mut dirty, &mut page, Some(&mut measurement)));
                                }
                                assert_eq!(measurement.calls, spans.len() as u64);
                            }
                            dirty.sort_unstable();
                            assert_eq!(dirty, if written { spans.clone() } else { Vec::new() });
                            samples[(merged as usize) * 2 + written as usize].push(measurement.elapsed_ns);
                        }
                    }
                }
                println!("gap {gap_mb} MiB ns min/median/max: separate clean {:?}, dirty {:?}; merged clean {:?}, dirty {:?}", distribution(samples[0].clone()), distribution(samples[1].clone()), distribution(samples[2].clone()), distribution(samples[3].clone()));
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Whether an empty `GetWriteWatch(RESET)` call costs more over memory whose pages are there
    /// (touched, so their page tables exist, as the title's are) than over memory never touched (as
    /// in `benchmark_write_watch_call_sizes`), whether it goes with the bytes covered, and whether
    /// another thread of the process changing its address space (commits and decommits, as the
    /// title and the driver do) makes it wait. Run it quiet and with the machine busy and paging.
    #[test]
    #[ignore = "manual Windows GetWriteWatch timing"]
    fn benchmark_write_watch_over_touched_memory() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGE: usize = 0x1000;
        const SIZE: usize = 512 << 20;
        const SMALL: usize = 64 << 20;
        unsafe fn median_us(base: usize, size: usize, buf: &mut [*mut c_void]) -> f64 {
            let mut page = 0u32;
            let mut s: Vec<u64> = (0..200)
                .map(|_| {
                    let mut n = buf.len();
                    let t = std::time::Instant::now();
                    assert_eq!(GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as *const c_void, size, buf.as_mut_ptr(), &mut n, &mut page), 0);
                    let took = t.elapsed().as_nanos() as u64;
                    assert_eq!(n, 0, "the region stays clean");
                    took
                })
                .collect();
            s.sort_unstable();
            s[s.len() / 2] as f64 / 1e3
        }
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 512];
            let mut dirty = Vec::new();
            let mut page = 0u32;
            assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
            let untouched = median_us(base, SMALL, &mut buf);
            for at in (base..base + SIZE).step_by(PAGE) {
                (at as *mut u8).write_volatile(1);
            }
            dirty.clear();
            assert!(take_written(base, SIZE, &mut buf, &mut dirty, &mut page, None));
            assert_eq!(dirty.len(), SIZE / PAGE);
            let (small, all) = (median_us(base, SMALL, &mut buf), median_us(base, SIZE, &mut buf));
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let churn = {
                let stop = std::sync::Arc::clone(&stop);
                std::thread::spawn(move || {
                    let region = VirtualAlloc(std::ptr::null(), 64 << 20, MEM_RESERVE, PAGE_READWRITE) as usize;
                    assert_ne!(region, 0);
                    let mut k = 0usize;
                    while !stop.load(Ordering::Relaxed) {
                        let at = region + (k % 32) * (2 << 20);
                        if !VirtualAlloc(at as *const c_void, 2 << 20, MEM_COMMIT, PAGE_READWRITE).is_null() {
                            (at as *mut u8).write_volatile(1);
                            VirtualFree(at as *mut c_void, 2 << 20, MEM_DECOMMIT);
                        }
                        k += 1;
                    }
                    VirtualFree(region as *mut c_void, 0, MEM_RELEASE);
                })
            };
            let (small_churn, all_churn) = (median_us(base, SMALL, &mut buf), median_us(base, SIZE, &mut buf));
            stop.store(true, Ordering::Relaxed);
            churn.join().unwrap();
            println!(
                "empty RESET call median us: 64 MiB untouched {untouched:.1}; touched: 64 MiB {small:.1}, 512 MiB {all:.1}; touched with a thread committing and decommitting: 64 MiB {small_churn:.1}, 512 MiB {all_churn:.1}"
            );
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The hypothesis behind `first_watch_call_len`: an empty `GetWriteWatch(RESET)` call costs more
    /// the more addresses it asks for. Times such calls over the same clean 64 MiB, the sizes taken
    /// in turn; run it with the machine busy and paging as well as quiet.
    #[test]
    #[ignore = "manual Windows GetWriteWatch timing"]
    fn benchmark_write_watch_call_sizes() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const SIZE: usize = 64 << 20;
        const COUNTS: [usize; 4] = [64, 512, 4096, 16384];
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as *const c_void;
            assert!(!base.is_null());
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 16384];
            let mut page = 0u32;
            // (clean to begin with: whatever is reported is reset first)
            let mut n = buf.len();
            while GetWriteWatch(WRITE_WATCH_FLAG_RESET, base, SIZE, buf.as_mut_ptr(), &mut n, &mut page) == 0 && n == buf.len() {
                n = buf.len();
            }
            let mut samples: [Vec<u64>; 4] = std::array::from_fn(|_| Vec::new());
            for trial in 0..400 {
                for k in 0..COUNTS.len() {
                    let i = (k + trial) % COUNTS.len();
                    let mut n = COUNTS[i];
                    let t = std::time::Instant::now();
                    assert_eq!(GetWriteWatch(WRITE_WATCH_FLAG_RESET, base, SIZE, buf.as_mut_ptr(), &mut n, &mut page), 0);
                    samples[i].push(t.elapsed().as_nanos() as u64);
                    assert_eq!(n, 0, "the region stays clean");
                }
            }
            for (count, mut s) in COUNTS.into_iter().zip(samples) {
                s.sort_unstable();
                println!("lpdwCount {count:>5}: empty RESET call over 64 MiB ns min/median/max {}/{}/{}", s[0], s[s.len() / 2], s[s.len() - 1]);
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    const SRV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
    const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    pub(super) static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn gpu_owned_metadata_accepts_exact_colour_layouts_only() {
        let desc = console_desc(3, 64, 64, 2, 3, 28, 0x105);
        let with_flags = |mut d: [u8; 0x38], flags: u32| {
            d[0x30..0x34].copy_from_slice(&flags.to_le_bytes());
            d
        };
        let pc = |d: &[u8; 0x38]| unsafe {
            std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(d).as_ptr() as *const D3D12_RESOURCE_DESC)
        };

        let uav = with_flags(desc, 4);
        let tex = gpu_owned_layout(&uav, &pc(&uav)).expect("single-plane UAV layout");
        assert_eq!(subresource_count(&tex), 6);

        let rt = with_flags(console_desc(3, 128, 128, 1, 1, 28, 0x105), 1);
        let tex = gpu_owned_layout(&rt, &pc(&rt)).expect("render target with non-texel CMASK metadata");
        assert_eq!(tex.planes.len(), 2);
        assert_eq!(subresource_count(&tex), 1);

        let depth = with_flags(desc, 2);
        assert!(gpu_owned_layout(&depth, &pc(&depth)).is_err());
        let msaa = {
            let mut d = with_flags(desc, 1);
            d[0x24..0x28].copy_from_slice(&4u32.to_le_bytes());
            d
        };
        assert!(gpu_owned_layout(&msaa, &pc(&msaa)).is_err());
        let promoted = with_flags(console_desc(3, 64, 64, 1, 1, 67, 0x105), 1);
        assert_ne!(u32::from_le_bytes(promoted[0x20..0x24].try_into().unwrap()), pc(&promoted).Format.0 as u32);
        assert!(gpu_owned_layout(&promoted, &pc(&promoted)).is_err());
        let planar = with_flags(console_desc(3, 64, 64, 1, 1, 45, 0x105), 1);
        assert!(gpu_owned_layout(&planar, &pc(&planar)).is_err());
        let mut wrong_shape = pc(&uav);
        wrong_shape.MipLevels -= 1;
        assert!(gpu_owned_layout(&uav, &wrong_shape).is_err());
    }

    /// One state while every subresource has it, one each while they differ.
    #[test]
    fn transitions_per_subresource_and_back_to_one_state() {
        let mut s = vec![D3D12_RESOURCE_STATE_COMMON];
        apply_transition(&mut s, 4, ALL, SRV);
        assert_eq!(s, vec![SRV]);
        apply_transition(&mut s, 4, 2, D3D12_RESOURCE_STATE_COPY_SOURCE);
        assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
        apply_transition(&mut s, 4, 9, D3D12_RESOURCE_STATE_COPY_DEST); // no subresource 9
        assert_eq!(s, vec![SRV, SRV, D3D12_RESOURCE_STATE_COPY_SOURCE, SRV]);
        apply_transition(&mut s, 4, 2, SRV);
        assert_eq!(s, vec![SRV]);
        apply_transition(&mut s, 4, 1, D3D12_RESOURCE_STATE_COPY_DEST);
        apply_transition(&mut s, 4, ALL, D3D12_RESOURCE_STATE_COMMON);
        assert_eq!(s, vec![D3D12_RESOURCE_STATE_COMMON]);
        // a texture of one subresource: subresource 0 is all of it
        let mut one = vec![SRV];
        apply_transition(&mut one, 1, 0, D3D12_RESOURCE_STATE_COPY_SOURCE);
        assert_eq!(one, vec![D3D12_RESOURCE_STATE_COPY_SOURCE]);
    }

    #[test]
    fn submitted_gpu_writes_keep_generation_queue_epoch_and_subresource() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 2, 3, 28, 0x105)).unwrap());
        let res = 0x7E57_1000_1000usize;
        let entry = |tex: &Arc<xg::Texture>| Entry {
            device: 0,
            committed_bytes: 0,
            va: 0x7E57_1000_0000,
            src: 0x7E57_1000_0000,
            in_gpu_view: false,
            tex: Arc::clone(tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let generation = {
            let mut t = TEXTURES.lock().unwrap();
            t.insert(res, entry(&tex));
            t.by_res[&res].generation
        };
        let first = GpuWrite { res, generation, subresource: 2, capture: 0 };
        let q1 = WriterQueueId { raw: 0x1000, generation: 7 };
        publish_gpu_writes(q1, &[first]);
        let first_epoch = {
            let t = TEXTURES.lock().unwrap();
            let e = &t.by_res[&res];
            assert!(e.gpu_written);
            assert_eq!(e.gpu_writers.len(), 6);
            assert!(e.gpu_writers.iter().enumerate().all(|(i, w)| (i == 2) == w.is_some()));
            let w = e.gpu_writers[2].unwrap();
            assert_eq!(w.queue, q1);
            w.epoch
        };

        let q2 = WriterQueueId { raw: 0x2000, generation: 9 };
        publish_gpu_writes(q2, &[GpuWrite { res, generation, subresource: 4, capture: 0 }]);
        {
            let t = TEXTURES.lock().unwrap();
            let e = &t.by_res[&res];
            assert_eq!(e.gpu_writers[2].unwrap().queue, q1);
            let last = e.gpu_writers[4].unwrap();
            assert_eq!(last.queue, q2);
            assert!(last.epoch > first_epoch);
            let q1_writes = download_writes(res, e, q1);
            let q2_writes = download_writes(res, e, q2);
            assert_eq!(q1_writes.iter().map(|w| w.subresource).collect::<Vec<_>>(), [2]);
            assert_eq!(q2_writes.iter().map(|w| w.subresource).collect::<Vec<_>>(), [4]);
            let key = (res, generation, q1.generation, 2, first_epoch);
            SCHEDULED_DOWNLOADS.lock().unwrap().insert(key);
            assert!(download_writes(res, e, q1).is_empty(), "an in-flight epoch is not downloaded twice");
            SCHEDULED_DOWNLOADS.lock().unwrap().remove(&key);
        }

        let stale = download_writes(res, &TEXTURES.lock().unwrap().by_res[&res], q1);
        let key = (res, generation, q1.generation, 2, first_epoch);
        SCHEDULED_DOWNLOADS.lock().unwrap().insert(key);
        publish_gpu_writes(q2, &[GpuWrite { res, generation, subresource: 2, capture: 0 }]);
        assert!(!download_current(&TEXTURES.lock().unwrap().by_res[&res], generation, 0x7E57_1000_0000, &stale));
        unschedule_writes(res, generation, &stale);
        assert!(!SCHEDULED_DOWNLOADS.lock().unwrap().contains(&key));

        // Reusing the resource address creates another registration generation: a captured
        // effect from the old object must not mark it.
        {
            let mut t = TEXTURES.lock().unwrap();
            t.remove(res);
            t.insert(res, entry(&tex));
            assert_ne!(t.by_res[&res].generation, generation);
        }
        publish_gpu_writes(q1, &[first]);
        assert!(!TEXTURES.lock().unwrap().by_res[&res].gpu_written);
        TEXTURES.lock().unwrap().remove(res);
    }

    #[test]
    fn fence_download_batches_preserve_insertion_order() {
        let mut blocked = false;
        assert!(!batch_ready(&mut blocked, 20, 10));
        assert!(!batch_ready(&mut blocked, 5, 10), "later eligible batch passed an earlier one");
        blocked = true;
        assert!(!batch_ready(&mut blocked, 10, 10), "later batch passed an incomplete one");
    }

    #[test]
    fn detached_fence_batches_return_before_concurrent_arrivals() {
        let mut batches = vec![(1, "old-a"), (2, "other-a"), (1, "old-b")];
        let mut detached = take_matching(&mut batches, |batch| batch.0 == 1);
        assert_eq!(detached, [(1, "old-a"), (1, "old-b")]);
        assert_eq!(batches, [(2, "other-a")]);

        // The first old batch completed while detached; two newer batches were tied meanwhile.
        detached.remove(0);
        batches.extend([(1, "new-a"), (2, "other-b"), (1, "new-b")]);
        restore_before_matching(&mut batches, detached, |batch| batch.0 == 1);
        assert_eq!(
            batches.iter().filter(|batch| batch.0 == 1).map(|batch| batch.1).collect::<Vec<_>>(),
            ["old-b", "new-a", "new-b"],
            "an unresolved older download must keep later fence work hidden",
        );
        assert_eq!(
            batches.iter().filter(|batch| batch.0 == 2).map(|batch| batch.1).collect::<Vec<_>>(),
            ["other-a", "other-b"],
            "processing one fence must preserve another fence's order",
        );
    }

    #[test]
    fn concurrent_arrival_through_completed_value_withholds_visibility() {
        let arrivals = [(2, 4), (1, 11), (2, 7)];
        let for_fence_one = |batch: &(usize, u64)| (batch.0 == 1).then_some(batch.1);
        assert!(!matching_through(&arrivals, 10, for_fence_one), "a future arrival does not hide value 10");

        let arrivals = [(2, 4), (1, 11), (1, 10)];
        assert!(
            matching_through(&arrivals, 10, for_fence_one),
            "a concurrent arrival covered by value 10 must be published before value 10 is visible",
        );
    }

    #[test]
    fn in_progress_tie_withholds_fence_processing() {
        let mut state = FenceDownloadState::default();
        let mut safe = BTreeMap::from([(7, 99)]);
        if state.begin_tie(7) { ensure_safe_baseline(&mut safe, 7); }
        assert_eq!(safe[&7], 99, "first pending work preserves the last exposed completion");
        if state.begin_tie(7) { note_safe_value(&mut safe, 7, 123); }
        assert_eq!(safe[&7], 99, "another installer must not advance the safe baseline");
        assert!(state.any_pending());
        assert!(!state.begin_processing(7), "completion must not pass a partially installed tie");
        state.finish_tie(7);
        assert!(!state.begin_processing(7), "every installer must finish before completion starts");
        state.finish_tie(7);
        assert!(state.begin_processing(7));

        assert!(FenceDownloadState::default().begin_tie(8));
        ensure_safe_baseline(&mut safe, 8);
        assert_eq!(safe[&8], 0, "a fence never exposed before starts from the conservative baseline");
    }

    #[test]
    fn download_reservation_rollback_clears_every_key() {
        let keys = [(0xBAD0, 1, 2, 3, 4), (0xBAD1, 5, 6, 7, 8)];
        SCHEDULED_DOWNLOADS.lock().unwrap().extend(keys);
        rollback_reservations(&keys);
        assert!(keys.iter().all(|key| !SCHEDULED_DOWNLOADS.lock().unwrap().contains(key)));
    }

    /// A texture kept in step: the title's transitions count once their list is submitted, in
    /// submission order, each time it is; a Reset forgets them; other resources are not noted.
    #[test]
    fn transitions_apply_when_their_list_is_submitted() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // RGBA8 64×64, 3 mips, 2 slices (6 subresources), 4KB_S
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&3u32.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&64u64.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&64u32.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&2u16.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&3u16.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&28u32.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&0x105u32.to_le_bytes());
        let tex = Arc::new(xg::Texture::new(&d).unwrap());
        assert_eq!(subresource_count(&tex), 6);
        // fake resource / list keys, never dereferenced: GPU-written, so no refresh uploads it
        let (res, other) = (0x7E57_0000_1000usize, 0x7E57_0000_2000usize);
        TEXTURES.lock().unwrap().insert(res, Entry { device: 0, committed_bytes: 0, va: 0x7E57_0000_0000, src: 0x7E57_0000_0000, in_gpu_view: false, paged: false, tex, cap: None, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: true, upload_revision: 0, written_call: 0, gpu_writers: Vec::new(), cpu_backed: true, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false });
        TEXTURES_LEN.fetch_add(1, Ordering::Relaxed);
        let states = || TEXTURES.lock().unwrap().by_res.get(&res).unwrap().states.clone();
        let e1 = capture_transitions(&[(res, ALL, SRV), (other, ALL, D3D12_RESOURCE_STATE_RENDER_TARGET), (res, 4, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        assert_eq!(e1.len(), 2, "only the texture kept in step is captured");
        assert_eq!(states(), vec![D3D12_RESOURCE_STATE_COMMON], "recorded, not run yet");
        let e2 = capture_transitions(&[(res, 4, SRV), (res, 0, D3D12_RESOURCE_STATE_COPY_DEST)]);
        publish_submission_effects(None, &[], &e1);
        let mut want = vec![SRV; 6];
        want[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
        assert_eq!(states(), want);
        publish_submission_effects(None, &[], &e2);
        want[4] = SRV;
        want[0] = D3D12_RESOURCE_STATE_COPY_DEST;
        assert_eq!(states(), want);
        // l1 runs again (a closed list may): its transitions again, after l2's
        publish_submission_effects(None, &[], &e2);
        publish_submission_effects(None, &[], &e1);
        assert_eq!(states(), {
            let mut w = vec![SRV; 6];
            w[4] = D3D12_RESOURCE_STATE_COPY_SOURCE;
            w
        });
        forget(res);
    }

    /// The title's bytes outside the coherent window are read as `read_committed` reads them (the
    /// pages that are not committed as zeros, never what an earlier read on the thread left);
    /// inside it they are used where they are.
    #[test]
    fn title_bytes_are_copied_outside_the_coherent_window() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert!(!VirtualAlloc(base as *const c_void, 3 << 12, MEM_COMMIT, PAGE_READWRITE).is_null());
            for page in 0..3usize {
                std::ptr::write_bytes((base + (page << 12)) as *mut u8, 0xA0 + page as u8, 1 << 12);
            }
            with_title_bytes(base, 3 << 12, |b| {
                assert_ne!(b.as_ptr() as usize, base, "memory outside the coherent window is not read in place");
                assert_eq!(b, &read_committed(base, 3 << 12)[..]);
                assert!((0..3usize).all(|p| b[p << 12..(p + 1) << 12].iter().all(|&x| x == 0xA0 + p as u8)));
            });
            VirtualFree((base + (1 << 12)) as *mut c_void, 1 << 12, MEM_DECOMMIT);
            // the hole reads as zeros, not as the page the last (as large) read copied
            with_title_bytes(base, 3 << 12, |b| {
                assert_eq!(b, &read_committed(base, 3 << 12)[..]);
                assert!(b[..1 << 12].iter().all(|&x| x == 0xA0) && b[1 << 12..2 << 12].iter().all(|&x| x == 0) && b[2 << 12..].iter().all(|&x| x == 0xA2));
            });
            // a shorter read after a longer one: its hole too, and only its length
            with_title_bytes(base + (1 << 12), 1 << 12, |b| assert!(b.len() == 1 << 12 && b.iter().all(|&x| x == 0)));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
            // a read of more than `TITLE_BYTES_KEPT` does not stay with the thread
            let big = (65 << 20) + 1;
            let at = VirtualAlloc(std::ptr::null(), big, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            if at != 0 {
                std::ptr::write_bytes(at as *mut u8, 0x6D, big);
                with_title_bytes(at, big, |b| assert!(b.len() == big && b.iter().all(|&x| x == 0x6D)));
                assert!(TITLE_BYTES.with(|b| b.borrow().capacity()) <= TITLE_BYTES_KEPT, "the buffer of a large read is let go");
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
            }
        }
        let Some(u) = crate::gpu::uma::get() else { return println!("title_bytes_are_copied_outside_the_coherent_window: no UMA, in-place read not checked") };
        let Some(p) = u.committed_window().and_then(|k| u.alloc_in(k, 1 << 16, 1 << 16)) else {
            return println!("title_bytes_are_copied_outside_the_coherent_window: no coherent window, in-place read not checked");
        };
        unsafe {
            std::ptr::write_bytes(p, 0x5C, 1 << 16);
            with_title_bytes(p as usize, 1 << 16, |b| {
                assert_eq!(b.as_ptr(), p as *const u8, "the coherent window is read in place");
                assert!(b.len() == 1 << 16 && b.iter().all(|&x| x == 0x5C));
            });
        }
        u.free(p as usize);
    }

    /// Hot blocks in different ranges of one allocation go into one run (up to the gap); a run never
    /// goes from one allocation into the next, even one right after it, and without the allocations
    /// (`XCL_WATCH_MERGE_ALLOC=0`) each range has runs of its own, as before.
    #[test]
    fn hot_runs_go_across_the_ranges_of_one_allocation_only() {
        const MB: usize = 1 << 20;
        let base = 0x10_0000_0000usize;
        let allocations = [(base, 256 * MB), (base + 256 * MB, 256 * MB)];
        let wanted = vec![(base, base + 2 * MB), (base + 32 * MB, base + 34 * MB), (base + 254 * MB, base + 258 * MB)];
        let ranges = watch_ranges(&allocations, wanted);
        assert_eq!(ranges, vec![(base, 2 * MB), (base + 32 * MB, 2 * MB), (base + 254 * MB, 2 * MB), (base + 256 * MB, 2 * MB)]);
        let runs = |hot: &[usize], allocations: Option<&[(usize, usize)]>| runs_of_hot(hot.iter().copied(), &ranges, allocations, 64 * MB);
        let two_ranges = [base, base + 32 * MB];
        assert_eq!(runs(&two_ranges, Some(&allocations)), vec![(base, 34 * MB)], "two ranges of one allocation: one run");
        assert_eq!(runs(&two_ranges, None), vec![(base, 2 * MB), (base + 32 * MB, 2 * MB)], "XCL_WATCH_MERGE_ALLOC=0");
        let two_allocations = [base + 254 * MB, base + 256 * MB];
        assert_eq!(runs(&two_allocations, Some(&allocations)), vec![(base + 254 * MB, 2 * MB), (base + 256 * MB, 2 * MB)], "two allocations: two runs");
        let far = [base + 32 * MB, base + 254 * MB];
        assert_eq!(runs(&far, Some(&allocations)), vec![(base + 32 * MB, 2 * MB), (base + 254 * MB, 2 * MB)], "further apart than the gap");
        let all = [base, base + 32 * MB, base + 254 * MB, base + 256 * MB];
        let merged = runs(&all, Some(&allocations));
        assert_eq!(merged, vec![(base, 34 * MB), (base + 254 * MB, 2 * MB), (base + 256 * MB, 2 * MB)]);
        assert_eq!(runs(&all, None).len(), 4);
        for &(at, len) in &merged {
            assert!(allocations.iter().any(|&(a, n)| at >= a && at + len <= a + n), "{at:#x}+{len:#x} inside one allocation");
        }
    }

    /// The look diagnostic's counterfactual (`look_miss`): runs of other blocks and gaps, the looks' rule.
    #[test]
    fn hot_runs_of_other_blocks_and_gaps() {
        const MB: usize = 1 << 20;
        let (base, kb256) = (0x10_0000_0000usize, 256 << 10);
        let (ranges, hot, pieces) = ([(base, 64 * MB)], [base, base + 8 * MB], [base, base + MB + kb256]);
        assert_eq!(runs_of_hot_with(hot, &ranges, None, 64 * MB, hot_block()), runs_of_hot(hot, &ranges, None, 64 * MB));
        assert_eq!(runs_of_hot_with(hot, &ranges, None, 4 * MB, 2 * MB), vec![(base, 2 * MB), (base + 8 * MB, 2 * MB)]);
        assert_eq!(runs_of_hot_with(pieces, &ranges, None, 4 * MB, kb256), vec![(base, MB + 2 * kb256)]);
        assert_eq!(runs_of_hot_with(pieces, &ranges, None, 0, kb256), vec![(base, kb256), (base + MB + kb256, kb256)]);
    }

    /// A run across the ranges of one allocation is cut where more than the cross-range gap lies
    /// between two ranges: every byte of the ranges it covered (cold ones bridged inside a range,
    /// a whole cold range between two hot ones) stays covered, only bytes outside every range go,
    /// and with the gap as wide as the in-range one nothing changes.
    #[test]
    fn cross_range_runs_are_cut_between_ranges_only() {
        const MB: usize = 1 << 20;
        let base = 0x10_0000_0000usize;
        let allocations = [(base, 256 * MB)];
        let ranges = vec![(base, 20 * MB), (base + 32 * MB, 2 * MB), (base + 44 * MB, 4 * MB), (base + 60 * MB, 10 * MB)];
        let hot = [base, base + 16 * MB, base + 60 * MB];
        let runs = runs_of_hot(hot.iter().copied(), &ranges, Some(&allocations), 64 * MB);
        assert_eq!(runs, vec![(base, 62 * MB)], "today: one run across four ranges");
        let split = split_across(&runs, &ranges, 8 * MB);
        assert_eq!(split, vec![(base, 20 * MB), (base + 32 * MB, 2 * MB), (base + 44 * MB, 4 * MB), (base + 60 * MB, 2 * MB)]);
        assert_eq!(split_across(&runs, &ranges, 10 * MB), vec![(base, 20 * MB), (base + 32 * MB, 16 * MB), (base + 60 * MB, 2 * MB)], "10 MiB between: bridged");
        assert_eq!(split_across(&runs, &ranges, 64 * MB), runs, "as wide as the gap: as before");
        let inside = runs_of_hot([base, base + 16 * MB].into_iter(), &ranges, Some(&allocations), 64 * MB);
        assert_eq!(split_across(&inside, &ranges, 0), inside, "a run inside one range: as it was");
        // every byte of the ranges a run covered is covered still, and nothing outside them is
        let covers = |runs: &[(usize, usize)], at: usize| runs.iter().any(|&(b, n)| b <= at && at < b + n);
        let in_ranges = |at: usize| ranges.iter().any(|&(b, n)| b <= at && at < b + n);
        for xgap in [0, 4 * MB, 8 * MB, 12 * MB, 64 * MB] {
            let split = split_across(&runs, &ranges, xgap);
            assert!(split.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "sorted, disjoint");
            for page in (base..base + 80 * MB).step_by(0x1000) {
                if in_ranges(page) {
                    assert_eq!(covers(&split, page), covers(&runs, page), "{page:#x} in a range, xgap {xgap:#x}");
                } else if covers(&split, page) {
                    assert!(covers(&runs, page) && xgap > 0, "{page:#x} outside the ranges, xgap {xgap:#x}");
                }
            }
        }
    }

    /// A block stays hot while younger than `hot_for` or fewer than K presents old (up to 10 s): one
    /// written every 1.8 s, once a frame at 0.55 fps or one frame in three at 1.7 fps, stays hot
    /// across its writes; with K = 0 (`XCL_WATCH_HOT_PRESENTS=0`) it cools after 1.5 s, as before.
    #[test]
    fn a_block_stays_hot_for_k_presents_up_to_the_cap() {
        use std::time::Duration;
        let keep = Duration::from_millis(1500);
        let ms = Duration::from_millis;
        assert!(still_hot(ms(1499), 100, keep, 4), "younger than hot_for: hot whatever the presents");
        assert!(still_hot(ms(1800), 1, keep, 4), "written once a frame, 1.8 s frames");
        assert!(still_hot(ms(1800), 3, keep, 4), "written one frame in three: 3 presents old");
        assert!(!still_hot(ms(1800), 4, keep, 4), "K presents old: cooled");
        assert!(!still_hot(ms(1800), 1, keep, 0), "K = 0: by the wall clock only, as before");
        assert!(!still_hot(ms(1500), 0, keep, 0));
        assert!(still_hot(ms(9999), 0, keep, 4), "no present (a load screen): hot up to the cap");
        assert!(!still_hot(ms(10_000), 0, keep, 4), "the cap");
        // the clock the looks, the walk and `all_hot` share
        let t0 = std::time::Instant::now();
        let stamp = HotStamp { at: t0, presents: 10 };
        let clock = |after: u64, presents: u64, frames: u64| HotClock { now: t0 + ms(after), presents, keep, frames };
        assert!(clock(1800, 13, 4).hot(&stamp) && clock(1800, 13, 4).hot_by_presents_only(&stamp));
        assert!(!clock(1800, 14, 4).hot(&stamp));
        assert!(clock(1000, 30, 4).hot(&stamp) && !clock(1000, 30, 4).hot_by_presents_only(&stamp));
        assert!(!clock(1800, 11, 0).hot(&stamp));
        assert_eq!(clock(2000, 12, 4).stamp(), HotStamp { at: t0 + ms(2000), presents: 12 });
        // the walk stamps a block again once it is older than hot_for, as before, also one the
        // present count keeps hot: the fresh stamp holds it hot at least as long as before
        assert!(clock(1800, 11, 4).hot(&stamp) && clock(1800, 11, 4).walk_restamps(&stamp));
        assert!(!clock(1000, 11, 4).walk_restamps(&stamp), "younger than hot_for: left as it is");
        let again = clock(1800, 11, 4).stamp();
        assert!(clock(1800 + 1499, 14, 4).hot(&again) && !clock(1800 + 1499, 14, 4).hot(&stamp), "three quick presents: the old stamp cooled, the fresh one did not");
        for (after, presents) in [(1500, 10), (1800, 14), (3000, 11), (12_000, 10)] {
            let c = clock(after, presents, 4);
            assert!(c.hot(&stamp) || c.walk_restamps(&stamp), "a cooled block is always stamped again");
        }
        // a block written every 1.8 s, a present every 1.8 s: hot at each write, for 20 writes
        let mut s = stamp;
        for k in 1..=20u64 {
            let c = clock(1800 * k, 10 + k, 4);
            assert!(c.hot(&s), "write {k}: still hot");
            s = c.stamp();
        }
    }

    /// When the look diagnostic (`look_miss`) is told a block cooled: `hot_for` after its stamp by
    /// the wall clock alone, as on the diagnostic's own branch; with the present count, the look
    /// that found it cooled, but never before `hot_for` nor after the cap.
    #[test]
    fn a_cooled_block_is_told_when_it_cooled() {
        use std::time::Duration;
        let (keep, ms) = (Duration::from_millis(1500), Duration::from_millis);
        let t0 = std::time::Instant::now();
        let stamp = HotStamp { at: t0, presents: 10 };
        let clock = |after: u64, presents: u64, frames: u64| HotClock { now: t0 + ms(after), presents, keep, frames };
        assert_eq!(clock(1800, 11, 0).cooled_at(&stamp), t0 + keep, "by the wall clock only: hot_for after the stamp");
        assert!(!clock(2500, 14, 4).hot(&stamp));
        assert_eq!(clock(2500, 14, 4).cooled_at(&stamp), t0 + ms(2500), "K presents went by: the look that found it");
        assert_eq!(clock(14_000, 10, 4).cooled_at(&stamp), t0 + HOT_PRESENTS_CAP, "no present: the cap");
        assert_eq!(clock(1000, 30, 4).cooled_at(&stamp), t0 + keep, "never before hot_for");
    }

    /// `all_hot` asks what the submit's look took: a texture inside its runs is all hot, one with a
    /// part outside them is not although the hot map holds all its blocks (made hot after the look
    /// made its runs); `runs_cover` follows runs that touch.
    #[test]
    fn all_hot_asks_the_runs_the_look_took() {
        const MB: usize = 1 << 20;
        let base = 0x7E00_0000_0000usize;
        let runs = [(base, 4 * MB), (base + 4 * MB, 2 * MB), (base + 16 * MB, 2 * MB)];
        assert!(runs_cover(&runs, base + MB, 5 * MB), "across two runs that touch");
        assert!(runs_cover(&runs, base + 16 * MB, 2 * MB));
        assert!(!runs_cover(&runs, base + 5 * MB, 2 * MB), "past the end of a run");
        assert!(!runs_cover(&runs, base + 15 * MB, 2 * MB), "starts before a run");
        assert!(!runs_cover(&[], base, MB));
        assert!(runs_cover(&runs, base + 40 * MB, 0), "nothing to cover");
        if !hot_looks() || !all_hot_taken() {
            return;
        }
        {
            let clock = HotClock::now();
            let mut g = HOT.lock().unwrap();
            let h = g.get_or_insert_with(HotBlocks::default);
            for k in 0..16 {
                h.hot.insert(base + k * 2 * MB, clock.stamp());
            }
        }
        LOOK_RUNS.with(|r| *r.borrow_mut() = Some(runs.to_vec()));
        assert!(all_hot(base + MB, 5 * MB));
        assert!(!all_hot(base + 8 * MB, MB), "hot in the map, not taken by the look");
        LOOK_RUNS.with(|r| *r.borrow_mut() = None);
        assert!(all_hot(base + 8 * MB, MB), "no look of its own: the hot map");
        {
            let mut g = HOT.lock().unwrap();
            if let Some(h) = g.as_mut() {
                h.hot.retain(|&b, _| !(base..base + 32 * MB).contains(&b));
            }
        }
    }

    /// The walk leaves out the hot blocks at either end of a step and the runs of them inside it at
    /// least `split` long, and walks through shorter runs (one call cheaper than two); a step with
    /// no hot block is one part, and one all hot is none.
    #[test]
    fn the_walk_leaves_out_hot_blocks_at_the_ends_and_long_runs_inside() {
        const MB: usize = 1 << 20;
        let base = 0x10_0000_0000usize;
        let (lo, hi) = (base, base + 32 * MB);
        let parts = |hot: &[usize]| cold_parts(lo, hi, hot.iter().map(|&k| base + k * 2 * MB), 2 * MB, 8 * MB);
        assert_eq!(parts(&[]), vec![(lo, hi)], "nothing hot: the step whole");
        assert_eq!(parts(&(0..16).collect::<Vec<_>>()), vec![], "all hot: no call");
        assert_eq!(parts(&[0, 1, 15]), vec![(base + 4 * MB, base + 30 * MB)], "hot ends: left out");
        assert_eq!(parts(&[5]), vec![(lo, hi)], "one hot block inside: walked through");
        assert_eq!(parts(&[5, 6, 7]), vec![(lo, hi)], "6 MB of hot blocks inside: walked through");
        assert_eq!(parts(&[5, 6, 7, 8]), vec![(lo, base + 10 * MB), (base + 18 * MB, hi)], "8 MB of them: two calls around them");
        assert_eq!(parts(&[0, 5, 6, 7, 8, 9, 15]), vec![(base + 2 * MB, base + 10 * MB), (base + 20 * MB, base + 30 * MB)]);
        // a part that does not start or end on a block: the hot blocks it starts and ends in are
        // left out, a short one inside is not
        let parts = cold_parts(base + MB, base + 9 * MB, [base, base + 4 * MB, base + 8 * MB], 2 * MB, 8 * MB);
        assert_eq!(parts, vec![(base + 2 * MB, base + 8 * MB)]);
        // the parts lie inside the step, in order, and leave out only hot blocks
        let hot = [1usize, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14];
        let parts = cold_parts(lo, hi, hot.iter().map(|&k| base + k * 2 * MB), 2 * MB, 8 * MB);
        let mut at = lo;
        for &(s, e) in &parts {
            assert!(at <= s && s < e && e <= hi);
            assert!((at..s).step_by(2 * MB).all(|b| hot.contains(&((b - base) / (2 * MB)))), "{at:#x}..{s:#x} left out but not hot");
            at = e;
        }
        assert!((at..hi).step_by(2 * MB).all(|b| hot.contains(&((b - base) / (2 * MB)))));
    }

    /// A run across ranges whose call fails, and whose ranges' calls fail too (memory not watched,
    /// or gone), leaves merging on: only a call that works over one of its ranges turns it off.
    #[test]
    fn a_run_failing_in_each_of_its_ranges_too_leaves_merging_on() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const MB: usize = 1 << 20;
        unsafe {
            // (reserved without MEM_WRITE_WATCH: every write-watch call over it fails)
            let base = VirtualAlloc(std::ptr::null(), 4 * MB, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let ranges = [(base, MB), (base + 2 * MB, MB)];
            let mut buf = vec![std::ptr::null_mut::<c_void>(); 16384];
            let (mut dirty, mut page) = (Vec::new(), 0u32);
            assert!(!take_written(base, 3 * MB, &mut buf, &mut dirty, &mut page, None));
            retake_by_range(&ranges, (base, 3 * MB), &mut buf, &mut dirty, &mut page, None);
            assert!(dirty.is_empty());
            assert!(!MERGE_FAILED.load(Ordering::Relaxed), "every range failing too is no reason to stop merging");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Only the wanted parts of the watched regions are scanned, merged, one region each.
    #[test]
    fn watch_ranges_clip_and_merge() {
        let regions = [(0x10000, 0x10000), (0x40000, 0x10000), (0x1000_0000, 0x1000_0000)];
        let wanted = vec![(0x12000, 0x13000), (0x11000, 0x12800), (0x1F000, 0x41000), (0x60000, 0x61000)];
        assert_eq!(watch_ranges(&regions, wanted), vec![(0x11000, 0xF000), (0x40000, 0x10000)]);
        // ranges a gap of under WATCH_GAP apart: one scan; further apart: two
        let wanted = vec![(0x1000_0000, 0x1000_1000), (0x1008_0000, 0x1008_1000), (0x1100_0000, 0x1100_1000), (0x1800_0000, 0x1800_1000)];
        assert_eq!(watch_ranges(&regions, wanted), vec![(0x1000_0000, 0x8_1000), (0x1100_0000, 0x1000), (0x1800_0000, 0x1000)]);
        // a merged range over two regions: a piece in each, whatever order the regions come in
        let regions = [(0x40000, 0x10000), (0x10000, 0x10000)];
        assert_eq!(watch_ranges(&regions, vec![(0x18000, 0x48000)]), vec![(0x18000, 0x8000), (0x40000, 0x8000)]);
        // a region between two merged ranges, and one past them all
        let regions = [(0x2000_0000, 0x10_0000), (0x9000_0000, 0x1000)];
        assert_eq!(watch_ranges(&regions, vec![(0x1000_0000, 0x1000_1000), (0x2008_0000, 0x2009_0000)]), vec![(0x2008_0000, 0x1_0000)]);
    }

    #[test]
    fn watch_ranges_merge_at_the_gap_limit_and_split_past_it() {
        let base = 0x1000_0000usize;
        let regions = [(base, 4 * WATCH_GAP)];
        let first = (base, base + 0x1000);
        let at_limit = (first.1 + WATCH_GAP, first.1 + WATCH_GAP + 0x1000);
        assert_eq!(watch_ranges(&regions, vec![at_limit, first]), vec![(base, 2 * 0x1000 + WATCH_GAP)]);

        let past_limit = (first.1 + WATCH_GAP + 1, first.1 + WATCH_GAP + 0x1001);
        assert_eq!(watch_ranges(&regions, vec![past_limit, first]), vec![(base, 0x1000), (past_limit.0, 0x1000)]);

        // (#2891) ranges 6 MiB apart are two scans: the gap is not walked
        let six_away = (first.1 + (6 << 20), first.1 + (6 << 20) + 0x1000);
        assert_eq!(watch_ranges(&[(base, 64 << 20)], vec![first, six_away]), vec![(base, 0x1000), (six_away.0, 0x1000)]);
    }

    #[test]
    fn watch_ranges_are_sorted_disjoint_in_region_and_cover_every_wanted_part() {
        let regions = [(0x4000_0000usize, 0x100_0000usize), (0x1000_0000, 0x200_0000), (0x8000_0000, 0x20_0000)];
        let wanted = vec![
            (0x0FFF_F000, 0x1000_2000),
            (0x1008_0000, 0x1008_1000),
            (0x11FF_F000, 0x1200_1000),
            (0x4000_8000, 0x4000_A000),
            (0x40FF_F000, 0x4100_1000),
            (0x8008_0000, 0x8008_1000),
            (0xA000_0000, 0xA000_1000),
        ];
        let ranges = watch_ranges(&regions, wanted.clone());

        assert!(ranges.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "ranges must be sorted and disjoint: {ranges:x?}");
        for &(base, size) in &ranges {
            let end = base + size;
            assert!(size > 0 && regions.iter().any(|&(rbase, rsize)| rbase <= base && end <= rbase + rsize), "range {base:#x}..{end:#x} is outside one allocation");
        }
        for &(start, end) in &wanted {
            for &(rbase, rsize) in &regions {
                let (lo, hi) = (start.max(rbase), end.min(rbase + rsize));
                if lo < hi {
                    assert!(ranges.iter().any(|&(base, size)| base <= lo && hi <= base + size), "wanted part {lo:#x}..{hi:#x} is not covered");
                }
            }
        }
    }

    #[test]
    fn budgeted_watch_ranges_merge_exact_spans_by_smallest_gap() {
        let regions = [(100, 100)];
        let wanted = vec![(165, 175), (150, 160), (120, 130), (100, 110), (135, 145), (108, 120)];
        assert_eq!(plan_watch_ranges(&regions, wanted.clone(), usize::MAX), vec![(100, 30), (135, 10), (150, 10), (165, 10)]);
        assert_eq!(plan_watch_ranges(&regions, wanted.clone(), 3), vec![(100, 45), (150, 10), (165, 10)], "equal gaps choose the lower address");
        assert_eq!(plan_watch_ranges(&regions, wanted.into_iter().rev().collect(), 2), vec![(100, 60), (165, 10)], "input order does not change the selected gaps");
    }

    #[test]
    fn budgeted_watch_ranges_do_not_bridge_allocations_or_invalid_regions() {
        let regions = [(100, 20), (120, 20), (usize::MAX - 4, 8), (200, 0)];
        let wanted = vec![(105, 135), (usize::MAX - 3, usize::MAX), (200, 210)];
        assert_eq!(plan_watch_ranges(&regions, wanted, 0), vec![(105, 15), (120, 15)], "zero target cannot merge two allocations");
    }

    #[test]
    fn watched_texture_span_rejects_size_and_rounding_overflow() {
        assert_eq!(watched_texture_span(0x1234, 1), Some((0x1000, 0x2000)));
        assert_eq!(watched_texture_span(0x1234, 0), None);
        assert_eq!(watched_texture_span(usize::MAX - 0xFFF, 0x1000), None);
        assert_eq!(watched_texture_span(usize::MAX - 0x800, 1), None);
    }

    #[test]
    fn texture_upload_selection_preserves_flag_and_page_boundaries() {
        const PAGE: usize = 0x1000;
        let dirty = [0x1000usize, 0x4000];
        for cpu_backed in [false, true] {
            for pending in [false, true] {
                for gpu_written in [false, true] {
                    let selected = texture_needs_upload(cpu_backed, pending, gpu_written, || {
                        let i = dirty.partition_point(|&p| p + PAGE <= 0x1800);
                        dirty.get(i).is_some_and(|&p| p < 0x1800 + PAGE)
                    });
                    assert_eq!(selected, cpu_backed && (pending || !gpu_written), "cpu {cpu_backed}, pending {pending}, GPU-written {gpu_written}");
                }
            }
        }
        let overlap = |src: usize, dirty: &[usize]| {
            let i = dirty.partition_point(|&p| p + PAGE <= src);
            dirty.get(i).is_some_and(|&p| p < src + PAGE)
        };
        assert!(!texture_needs_upload(true, false, false, || overlap(0x2000, &[0x1000])), "page end equals texture start");
        assert!(!texture_needs_upload(true, false, false, || overlap(0x1000, &[0x2000])), "page start equals texture end");
        assert!(texture_needs_upload(true, false, false, || overlap(0x1800, &[0x1000])), "half-open ranges overlap");
    }

    #[test]
    fn texture_upload_selection_reads_dirty_overlap_only_when_needed() {
        let calls = std::cell::Cell::new(0);
        let selected = |cpu_backed, pending, gpu_written| {
            texture_needs_upload(cpu_backed, pending, gpu_written, || {
                calls.set(calls.get() + 1);
                true
            })
        };
        assert!(!selected(false, true, false));
        assert!(selected(true, true, true));
        assert!(!selected(true, false, true));
        assert_eq!(calls.get(), 0, "an excluded or pending entry evaluated its dirty range");
        assert!(selected(true, false, false));
        assert_eq!(calls.get(), 1);
    }

    #[cfg(feature = "texture-selection-bench")]
    #[test]
    fn texture_selection_fixture_keeps_empty_gate_and_exact_aliases() {
        assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::Empty).scan(), (0, 0));
        assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::AllPending).scan().0, 128);
        assert_eq!(TextureSelectionBench::new(128, TextureSelectionScenario::AllGpuWritten).scan().0, 0);
        let mixed = TextureSelectionBench::new(32, TextureSelectionScenario::MixedAliases);
        {
            let entries = mixed.entries.lock().unwrap();
            assert_eq!((entries[&1].src, entries[&1].size), (entries[&2].src, entries[&2].size), "alias fixture ranges differ");
        }
        let entry = |src| TextureSelectionBenchEntry {
            src,
            size: TextureSelectionBench::PAGE,
            cpu_backed: true,
            pending: false,
            gpu_written: false,
        };
        let aliases = TextureSelectionBench {
            entries: Mutex::new(BTreeMap::from([(1, entry(0x1000)), (2, entry(0x1000))])),
            dirty: vec![0x1000],
            pending: std::sync::atomic::AtomicUsize::new(0),
        };
        assert_eq!(aliases.scan(), (2, 3), "exact-range aliases remain distinct candidates");
    }

    #[test]
    fn budgeted_watch_ranges_cover_every_wanted_byte() {
        let regions = [(20, 20), (80, 30), (45, 10)];
        let wanted = vec![(10, 25), (24, 29), (35, 50), (52, 54), (70, 87), (90, 120)];
        for budget in [usize::MAX, 4, 1] {
            let planned = plan_watch_ranges(&regions, wanted.clone(), budget);
            for &(base, size) in &regions {
                for at in base..base + size {
                    let wanted_here = wanted.iter().any(|&(a, b)| a <= at && at < b);
                    let covered = planned.iter().any(|&(a, n)| a <= at && at < a + n);
                    assert!(!wanted_here || covered, "{at} is missing with budget {budget}");
                }
            }
        }
    }

    #[test]
    fn failed_upload_requeues_only_the_exact_cpu_generation() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap());
        let entry = |generation, gpu_written| Entry {
            device: 0,
            committed_bytes: 0,
            va: 0x1000,
            src: 0x1000,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let mut table = Table::new();
        table.by_res.insert(1, entry(7, false));
        table.by_res.insert(2, entry(8, false));
        table.by_res.insert(3, entry(9, true));

        assert_eq!(requeue_generations(&mut table, &[(1, 7), (2, 7), (3, 9), (4, 1)]), [1]);
        assert!(table.by_res[&1].pending);
        assert!(table.pending_res.contains(&1) && table.pending_res.len() == 1, "nv's pending set follows");
        assert!(!table.by_res[&2].pending, "a replacement generation owns its own pending state");
        assert!(!table.by_res[&3].pending, "GPU-written content must not be overwritten by a retry");
    }

    /// The side part of a refresh (`XCL_LOOK_OVERLAP`) takes the new CPU-backed textures as the
    /// submit's selection would have: pending ones go up whole and stop being pending, GPU-written
    /// ones too (pending wins); a GPU-owned one and one no longer pending leave the set untaken; one
    /// with something to send again stays for the selection.
    #[test]
    fn the_side_part_takes_the_new_textures_the_selection_would_send_whole() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap());
        let entry = |pending, gpu_written, cpu_backed| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va: 0x1000,
            src: 0x1000,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending,
            gpu_written,
            gpu_writers: Vec::new(),
            cpu_backed,
            placed: false,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let mut table = Table::new();
        table.by_res.insert(1, entry(true, false, true));
        table.by_res.insert(2, entry(true, true, true));
        table.by_res.insert(3, entry(true, false, false));
        table.by_res.insert(4, entry(false, false, true));
        table.by_res.insert(5, entry(true, false, true));
        table.pending_res.extend([1, 2, 3, 4, 5, 6]);
        let mut taken = take_new_in(&mut table, |r| r == 5);
        taken.sort_unstable();
        assert_eq!(taken, [1, 2]);
        assert!(!table.by_res[&1].pending && !table.by_res[&2].pending);
        assert!(table.by_res[&3].pending, "a GPU-owned texture is never sent and keeps its flag, as in the selection");
        assert!(table.by_res[&5].pending, "one with something to send again is the selection's");
        assert_eq!(table.pending_res.iter().copied().collect::<Vec<_>>(), [5]);
        // (nothing new: nothing taken, nothing left)
        table.pending_res.clear();
        assert!(take_new_in(&mut table, |_| false).is_empty());
    }

    /// The pool compaction's refusals: the first reason that holds, a pending texture only
    /// without `XCL_VRAM_COMPACT_PENDING`, an open capture last.
    #[test]
    fn a_texture_may_move_only_when_kept_in_step_with_the_cpu() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap());
        let entry = |placed, cpu_backed, gpu_written, unmapped, target, pending| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va: 0x1000,
            src: 0x1000,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending,
            gpu_written,
            gpu_writers: Vec::new(),
            cpu_backed,
            placed,
            unmapped,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target,
        };
        let ok = entry(true, true, false, false, false, false);
        assert_eq!(move_veto(Some(&ok), false, false), None);
        assert_eq!(move_veto(None, false, true), Some(0), "not listed: released, or a shadowed alias");
        assert_eq!(move_veto(Some(&entry(false, true, false, false, false, false)), false, true), Some(1));
        assert_eq!(move_veto(Some(&entry(true, false, false, false, false, false)), false, true), Some(1));
        assert_eq!(move_veto(Some(&entry(true, true, true, false, false, true)), false, true), Some(2), "the first that holds");
        assert_eq!(move_veto(Some(&entry(true, true, false, true, false, false)), false, true), Some(3));
        assert_eq!(move_veto(Some(&entry(true, true, false, false, true, false)), false, true), Some(4));
        let pending = entry(true, true, false, false, false, true);
        assert_eq!(move_veto(Some(&pending), false, false), Some(5));
        assert_eq!(move_veto(Some(&pending), false, true), None, "its upload waits for the page fence");
        assert_eq!(move_veto(Some(&ok), true, true), Some(6));
        assert_eq!(MOVE_VETOES[5], "pending");
    }

    /// A GPU-written texture on the shared pages at `src` (its last GPU write: `epoch`), for the
    /// `take_freed` tests.
    fn freed_entry(tex: &Arc<xg::Texture>, src: usize, epoch: u64) -> Entry {
        let gpu_writers = vec![Some(GpuWriter { epoch, queue: WriterQueueId { raw: 0x7e57, generation: 1 } })];
        Entry { device: 0, cap: None, committed_bytes: 0, va: src, src, in_gpu_view: false, paged: false, tex: Arc::clone(tex), states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: true, upload_revision: 0, written_call: 0, gpu_writers, cpu_backed: true, placed: true, unmapped: false, generation: 0, known: Default::default(), target: false }
    }

    /// The title frees all of a GPU-written texture's memory (VirtualFree, still gone at the submit):
    /// counted only with `count`; with `1` it forgets the GPU's writes and goes up whole.
    #[test]
    fn a_whole_range_free_makes_a_gpu_written_texture_pending() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let size = tex.size() as usize;
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            let table = Mutex::new(Table::new());
            table.lock().unwrap().insert(1, freed_entry(&tex, at, 3));
            assert_ne!(VirtualFree(at as *mut c_void, size, MEM_DECOMMIT), 0);
            let freed = || vec![(at, at + size, 5)];
            let gone = crate::hle::kernelx::title_page_gone;

            let out = take_freed_with(&table, freed(), FreeForgets::Count, |_| true, gone);
            assert_eq!((out.found, out.bytes, out.added.len()), (1, size as u64, 0), "counted only");
            assert!(table.lock().unwrap().by_res[&1].gpu_written);

            let out = take_freed_with(&table, freed(), FreeForgets::On, |_| true, gone);
            assert_eq!(out.added, [1]);
            let t = table.lock().unwrap();
            assert!(t.by_res[&1].pending && !t.by_res[&1].gpu_written, "it forgets the GPU's writes and goes up whole");
            assert!(t.pending_res.contains(&1));
            drop(t);
            // (one without level pages is left alone)
            table.lock().unwrap().insert(2, freed_entry(&tex, at, 3));
            assert_eq!(take_freed_with(&table, freed(), FreeForgets::On, |_| false, gone).found, 0);
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A free of part of a GPU-written texture's memory changes nothing (a streamed level let go:
    /// the GPU's writes to the rest stand).
    #[test]
    fn a_partial_free_keeps_the_gpu_writes() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let (at, size) = (0x7e57_0000_0000usize, tex.size() as usize);
        let table = Mutex::new(Table::new());
        table.lock().unwrap().insert(1, freed_entry(&tex, at, 3));
        for part in [(at, at + size / 2, 5), (at + 0x1000, at + size, 5), (at - 0x1_0000, at + size - 1, 5)] {
            let out = take_freed_with(&table, vec![part], FreeForgets::On, |_| true, |_| true);
            assert_eq!((out.found, out.added.len()), (0, 0), "{part:x?}");
        }
        let t = table.lock().unwrap();
        assert!(t.by_res[&1].gpu_written && !t.by_res[&1].pending);
    }

    /// Memory freed and committed again before the submit is the title's again: nothing changes.
    #[test]
    fn a_free_and_recommit_before_the_submit_keeps_the_gpu_writes() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let size = tex.size() as usize;
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            let table = Mutex::new(Table::new());
            table.lock().unwrap().insert(1, freed_entry(&tex, at, 3));
            assert_ne!(VirtualFree(at as *mut c_void, size, MEM_DECOMMIT), 0);
            assert!(!VirtualAlloc(at as *const c_void, size, MEM_COMMIT, PAGE_READWRITE).is_null());
            let out = take_freed_with(&table, vec![(at, at + size, 5)], FreeForgets::On, |_| true, crate::hle::kernelx::title_page_gone);
            assert_eq!((out.found, out.back, out.added.len()), (0, 1, 0));
            let t = table.lock().unwrap();
            assert!(t.by_res[&1].gpu_written && !t.by_res[&1].pending);
            drop(t);
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Two freed ranges with memory between them never cover a texture over that memory; ranges
    /// that touch do.
    #[test]
    fn a_gap_between_freed_ranges_is_not_covered() {
        assert_eq!(merge_freed(vec![(0x3000, 0x4000, 2), (0x1000, 0x2000, 7), (0x2000, 0x3000, 4)]), [(0x1000, 0x4000, 2)], "touching ranges join");
        assert_eq!(merge_freed(vec![(0x3000, 0x4000, 2), (0x1000, 0x2000, 7)]), [(0x1000, 0x2000, 7), (0x3000, 0x4000, 2)], "a gap keeps them apart");
        assert_eq!(freed_covering(&merge_freed(vec![(0x1000, 0x2000, 7), (0x3000, 0x4000, 2)]), 0x1000, 0x4000), None);
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let (at, size) = (0x7e57_0000_0000usize, tex.size() as usize);
        let mid = at + size / 2;
        let table = Mutex::new(Table::new());
        table.lock().unwrap().insert(1, freed_entry(&tex, at, 3));
        let gap = vec![(at, mid - 0x1000, 5), (mid, at + size, 5)];
        let out = take_freed_with(&table, gap, FreeForgets::On, |_| true, |_| true);
        assert_eq!((out.found, out.added.len()), (0, 0), "the page between the ranges was not freed");
        assert!(table.lock().unwrap().by_res[&1].gpu_written);
        let out = take_freed_with(&table, vec![(mid, at + size, 6), (at, mid, 5)], FreeForgets::On, |_| true, |_| true);
        assert_eq!(out.added, [1], "two frees that meet cover it");
    }

    /// A texture with a GPU write captured in a list and not submitted yet, or submitted after the
    /// free, is left alone: that list may write it after its pages went.
    #[test]
    fn a_gpu_write_newer_than_the_free_is_left_alone() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let size = tex.size() as usize;
        let (a, b) = (0x7e57_0000_0000usize, 0x7e57_1000_0000usize);
        let table = Mutex::new(Table::new());
        {
            let mut t = table.lock().unwrap();
            // a write submitted after the free (epoch 9 against 5)
            t.insert(1, freed_entry(&tex, a, 9));
            // a write captured and not submitted yet
            t.insert(2, freed_entry(&tex, b, 3));
            t.open_capture(2);
        }
        let freed = || vec![(a, a + size, 5), (b, b + size, 5)];
        let out = take_freed_with(&table, freed(), FreeForgets::On, |_| true, |_| true);
        assert_eq!((out.found, out.raced, out.added.len()), (0, 2, 0));
        let t = table.lock().unwrap();
        assert!(t.by_res[&1].gpu_written && t.by_res[&2].gpu_written);
        drop(t);
        // (its submit closes the capture: then the texture is found)
        let capture = table.lock().unwrap().open_captures[&2][0];
        table.lock().unwrap().close_capture(2, capture);
        let out = take_freed_with(&table, freed(), FreeForgets::On, |_| true, |_| true);
        assert_eq!((out.raced, out.added.clone()), (1, vec![2]));
    }


    #[test]
    fn small_cpu_filled_target_accepts_wide_glyph_atlas_and_rejects_large_or_depth() {
        assert!(is_small_cpu_filled_target(2048, 128, 1, 0x300005), "2048x128 R8 glyph atlas must sync");
        assert!(is_small_cpu_filled_target(1024, 1024, 1, 0x1));
        assert!(is_small_cpu_filled_target(64, 64, 1, 0x5));
        assert!(!is_small_cpu_filled_target(1, 1, 1, 0x1), "1x1 placeholders skipped");
        assert!(!is_small_cpu_filled_target(2560, 1440, 1, 0x1), "full-screen RT skipped");
        assert!(!is_small_cpu_filled_target(2048, 1024, 1, 0x1), ">1M pixel RT skipped");
        assert!(!is_small_cpu_filled_target(256, 256, 1, 0x2), "depth buffers skipped");
        assert!(!is_small_cpu_filled_target(256, 256, 4, 0x1), "MSAA RTs skipped");
    }

    pub(in crate::hle::d3d12x) fn console_desc(dim: u32, w: u64, h: u32, array_or_depth: u16, mips: u16, format: u32, layout: u32) -> [u8; 0x38] {
        let mut d = [0u8; 0x38];
        d[0..4].copy_from_slice(&dim.to_le_bytes());
        d[0x10..0x18].copy_from_slice(&w.to_le_bytes());
        d[0x18..0x1C].copy_from_slice(&h.to_le_bytes());
        d[0x1C..0x1E].copy_from_slice(&array_or_depth.to_le_bytes());
        d[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
        d[0x20..0x24].copy_from_slice(&format.to_le_bytes());
        d[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
        d[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
        d
    }

    #[test]
    fn committed_sampled_bytes_follow_device_shadowing_and_release() {
        const M: u64 = 1 << 20;
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let entry = |device, va, committed_bytes, placed| Entry {
            device,
            committed_bytes,
            va,
            src: va,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let mut table = Table::new();
        table.insert(1, entry(7, 0x10_0000, 3 * M, false));
        table.insert(2, entry(7, 0x10_2000, 2 * M, false)); // shadows 1, which remains live
        table.insert(3, entry(7, 0x20_0000, 8 * M, true)); // shared pages, not committed
        table.insert(4, entry(8, 0x30_0000, 11 * M, false));
        assert_eq!(table.committed_bytes_for(7), (2, 5 * M));
        assert_eq!(table.committed_bytes_for(8), (1, 11 * M));
        assert!(table.remove(2).0);
        assert_eq!(table.committed_bytes_for(7), (1, 3 * M), "the uncovered sampled texture is counted once");
        assert!(table.remove(1).0);
        assert_eq!(table.committed_bytes_for(7), (0, 0), "logical release removes the partial diagnostic owner");
    }

    fn readback_for(tex: &xg::Texture, format: u32, subresource: u32) -> (ReadbackFootprint, Vec<u8>, Vec<u8>) {
        let s = tex.texels().unwrap();
        let mips = s.chain.levels.len();
        let mip = subresource as usize % mips;
        let l = &s.chain.levels[mip];
        let (w, h) = ((s.width >> mip).max(1), (s.height >> mip).max(1));
        let depth = if s.depth > 0 { (s.depth >> mip).max(1) } else { 1 };
        let row_bytes = l.width * s.bpe as usize;
        let row_pitch = row_bytes.next_multiple_of(256);
        let slice_pitch = row_pitch * l.height;
        let size = slice_pitch * (l.depth - 1) + row_pitch * (l.height - 1) + row_bytes;
        let mut readback = vec![0xE7; 512 + size + 31];
        let mut linear = vec![0; row_bytes * l.height * l.depth];
        for z in 0..l.depth {
            for y in 0..l.height {
                for x in 0..row_bytes {
                    let v = (z * 71 + y * 17 + x * 3 + 5) as u8;
                    readback[512 + z * slice_pitch + y * row_pitch + x] = v;
                    linear[(z * l.height + y) * row_bytes + x] = v;
                }
            }
        }
        (ReadbackFootprint { offset: 512, size, row_pitch, width: w, height: h, depth, format }, readback, linear)
    }

    fn driver_download_layout(
        tex: &xg::Texture,
        format: u32,
        selected: &[(u32, D3D12_RESOURCE_STATES)],
    ) -> Vec<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)> {
        let s = tex.texels().unwrap();
        let mips = s.chain.levels.len();
        let mut end = 0usize;
        selected
            .iter()
            .map(|&(sub, _)| {
                let mip = if s.depth > 0 { sub as usize } else { sub as usize % mips };
                let l = &s.chain.levels[mip];
                let row_bytes = l.width * s.bpe as usize;
                let pitch = row_bytes.next_multiple_of(256);
                let offset = end.next_multiple_of(512);
                end = offset + pitch * l.height * (l.depth - 1) + pitch * (l.height - 1) + row_bytes;
                (
                    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset as u64,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format as i32),
                            Width: (s.width >> mip).max(1),
                            Height: (s.height >> mip).max(1),
                            Depth: if s.depth > 0 { (s.depth >> mip).max(1) } else { 1 },
                            RowPitch: pitch as u32,
                        },
                    },
                    l.height as u32,
                    row_bytes as u64,
                )
            })
            .collect()
    }

    #[test]
    fn download_plans_use_writer_capable_queue_types() {
        assert!(download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_DIRECT));
        assert!(download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_COMPUTE));
        assert!(!download_queue_type_supported(D3D12_COMMAND_LIST_TYPE_COPY));
    }

    #[test]
    fn download_layout_preserves_explicit_states_and_bounds_array_and_volume_footprints() {
        let array_desc = console_desc(3, 17, 9, 2, 3, 28, 0x105);
        let array = xg::Texture::new(&array_desc).unwrap();
        let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&array_desc).as_ptr() as *const _) };
        let selected = [(0, D3D12_RESOURCE_STATE_COMMON), (5, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
        let driver = driver_download_layout(&array, 28, &selected);
        let (layout, bytes) = validate_download_layout(&array, &desc, 28, &selected, &driver).unwrap();
        assert_eq!(layout.iter().map(|s| (s.subresource, s.state)).collect::<Vec<_>>(), selected);
        assert_eq!(bytes, layout.last().unwrap().footprint.offset + layout.last().unwrap().footprint.size);

        let volume_desc = console_desc(4, 32, 16, 8, 4, 28, 0x105);
        let volume = xg::Texture::new(&volume_desc).unwrap();
        let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&volume_desc).as_ptr() as *const _) };
        let selected = [(0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS), (2, D3D12_RESOURCE_STATE_COPY_SOURCE)];
        let driver = driver_download_layout(&volume, 28, &selected);
        let (layout, _) = validate_download_layout(&volume, &desc, 28, &selected, &driver).unwrap();
        assert!(layout[1].footprint.offset >= layout[0].footprint.offset + layout[0].footprint.size);
        assert_eq!((layout[1].footprint.width, layout[1].footprint.height, layout[1].footprint.depth), (8, 4, 2));
    }

    #[test]
    fn download_layout_rejects_stale_or_driver_enlarged_selections() {
        let bytes = console_desc(3, 16, 8, 2, 2, 28, 0x105);
        let tex = xg::Texture::new(&bytes).unwrap();
        let desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&bytes).as_ptr() as *const _) };
        let selected = [(0, D3D12_RESOURCE_STATE_COMMON), (3, D3D12_RESOURCE_STATE_RENDER_TARGET)];
        let exact = driver_download_layout(&tex, 28, &selected);
        let mut bad = exact.clone();
        bad[1].0.Footprint.RowPitch += 256;
        assert!(validate_download_layout(&tex, &desc, 28, &selected, &bad).is_err());
        let mut bad = exact.clone();
        bad[0].2 += 4;
        assert!(validate_download_layout(&tex, &desc, 28, &selected, &bad).is_err());
        let duplicate = [(0, D3D12_RESOURCE_STATE_COMMON), (0, D3D12_RESOURCE_STATE_RENDER_TARGET)];
        assert!(validate_download_layout(&tex, &desc, 28, &duplicate, &driver_download_layout(&tex, 28, &duplicate)).is_err());
        let invalid_state = [(0, D3D12_RESOURCE_STATES(-1))];
        assert!(validate_download_layout(&tex, &desc, 28, &invalid_state, &driver_download_layout(&tex, 28, &invalid_state)).is_err());
        assert!(validate_download_layout(&tex, &desc, 28, &selected[..1], &exact).is_err());
        let mut wrong_dimension = desc;
        wrong_dimension.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        assert!(validate_download_layout(&tex, &wrong_dimension, 28, &selected, &exact).is_err());

        let rgba = xg::Texture::new(&console_desc(3, 4, 4, 1, 1, 28, 0x105)).unwrap();
        let bc = console_desc(3, 4, 4, 1, 1, 77, 0x105); // both rows are 16 bytes; block side differs
        let bc_desc: D3D12_RESOURCE_DESC = unsafe { std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&bc).as_ptr() as *const _) };
        let one = [(0, D3D12_RESOURCE_STATE_RENDER_TARGET)];
        assert!(validate_download_layout(&rgba, &bc_desc, 77, &one, &driver_download_layout(&rgba, 77, &one)).is_err());
        let mut rt = console_desc(3, 16, 8, 1, 1, 28, 0x105);
        rt[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
        let rt = xg::Texture::new(&rt).unwrap();
        assert!(validate_download_layout(&rt, &desc, 28, &one, &driver_download_layout(&rt, 28, &one)).is_err());
    }

    #[test]
    fn reverse_layout_tiles_an_edge_array_mip_without_touching_guards() {
        let tex = xg::Texture::new(&console_desc(3, 17, 9, 2, 3, 28, 0x105)).unwrap();
        let sub = 5; // array slice 1, mip 2
        let (fp, readback, linear) = readback_for(&tex, 28, sub);
        let size = tex.size() as usize;
        let mut console = vec![0xCD; size + 37];
        reverse_layout_subresource(&tex, 28, sub, fp, &readback, &mut console).unwrap();

        let s = tex.texels().unwrap();
        let slice = &console[s.chain.slice_bytes..2 * s.chain.slice_bytes];
        assert_eq!(s.chain.detile_level(slice, 2, 1), linear);
        assert!(console[size..].iter().all(|&b| b == 0xCD), "destination guard changed");
        assert!(readback[..512].iter().all(|&b| b == 0xE7));
        assert!(readback[512 + fp.size..].iter().all(|&b| b == 0xE7));
    }

    #[test]
    fn reverse_layout_handles_volume_depth_and_block_geometry() {
        let volume = xg::Texture::new(&console_desc(4, 32, 16, 8, 4, 28, 0x105)).unwrap();
        let (fp, readback, linear) = readback_for(&volume, 28, 2);
        assert_eq!((fp.width, fp.height, fp.depth), (8, 4, 2));
        let mut console = vec![0u8; volume.size() as usize];
        reverse_layout_subresource(&volume, 28, 2, fp, &readback, &mut console).unwrap();
        assert_eq!(volume.texels().unwrap().chain.detile_volume(&console, 2), linear);

        let blocks = xg::Texture::new(&console_desc(3, 10, 9, 1, 1, 71, 0x105)).unwrap();
        let (fp, readback, linear) = readback_for(&blocks, 71, 0);
        assert_eq!((fp.width, fp.height, fp.depth), (10, 9, 1));
        assert_eq!(blocks.texels().unwrap().chain.levels[0].width, 3);
        let mut console = vec![0u8; blocks.size() as usize];
        reverse_layout_subresource(&blocks, 71, 0, fp, &readback, &mut console).unwrap();
        assert_eq!(blocks.texels().unwrap().chain.detile_level(&console, 0, 0), linear);
    }

    #[test]
    fn reverse_layout_rejects_metadata_malformed_footprints_and_truncation() {
        let tex = xg::Texture::new(&console_desc(3, 16, 8, 1, 1, 28, 0x105)).unwrap();
        let (fp, readback, _) = readback_for(&tex, 28, 0);
        let mut console = vec![0u8; tex.size() as usize];
        let call = |f: ReadbackFootprint, src: &[u8], dst: &mut [u8]| reverse_layout_subresource(&tex, 28, 0, f, src, dst);
        assert_eq!(call(ReadbackFootprint { format: 87, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Format));
        assert_eq!(reverse_layout_subresource(&tex, 28, 1, fp, &readback, &mut console), Err(ReverseLayoutError::Subresource));
        assert_eq!(call(ReadbackFootprint { width: 15, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Dimensions));
        assert_eq!(call(ReadbackFootprint { row_pitch: 255, ..fp }, &readback, &mut console), Err(ReverseLayoutError::RowPitch));
        assert_eq!(call(ReadbackFootprint { offset: 1, ..fp }, &readback, &mut console), Err(ReverseLayoutError::RowPitch));
        assert_eq!(call(ReadbackFootprint { size: fp.size - 1, ..fp }, &readback, &mut console), Err(ReverseLayoutError::Footprint));
        assert_eq!(call(fp, &readback[..512 + fp.size - 1], &mut console), Err(ReverseLayoutError::Footprint));
        assert_eq!(call(fp, &readback, &mut console[..tex.size() as usize - 1]), Err(ReverseLayoutError::Destination));
        let overflow = ReadbackFootprint { offset: usize::MAX & !511, ..fp };
        assert_eq!(call(overflow, &readback, &mut console), Err(ReverseLayoutError::Footprint));

        let mut rt = console_desc(3, 16, 8, 1, 1, 28, 0x105);
        rt[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
        let rt = xg::Texture::new(&rt).unwrap();
        let mut rt_console = vec![0u8; rt.size() as usize];
        assert_eq!(reverse_layout_subresource(&rt, 28, 0, fp, &readback, &mut rt_console), Err(ReverseLayoutError::UnsupportedLayout));
    }

    /// Overlapping textures shadow earlier ones so dead placements never re-upload over shared
    /// `vram::Pages` tiles; different-range overlaps request unmapping while exact same-range
    /// overlaps stay mapped; releasing a newer placement reactivates uncovered older ones.
    #[test]
    fn overlapping_placements_retire_superseded_entries() {
        let tex_16k = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let tex_64k = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
        assert_eq!((tex_16k.size(), tex_64k.size()), (0x4000, 0x1_0000));
        let entry = |va: usize, tex: &Arc<xg::Texture>, pending: bool, placed: bool| Entry {
            device: 0,
            committed_bytes: 0,
            va,
            src: va,
            in_gpu_view: false,
            paged: false,
            tex: Arc::clone(tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending,
            gpu_written: false,
            upload_revision: 0,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
        };
        let mut tbl = Table::new();
        // Two adjacent placed 16 KiB textures + one placed 64 KiB texture after them.
        assert_eq!(tbl.insert(1, entry(0x10_0000, &tex_16k, true, true)), (1, vec![]));
        assert_eq!(tbl.insert(2, entry(0x10_4000, &tex_16k, true, true)), (1, vec![]));
        assert_eq!(tbl.insert(3, entry(0x11_0000, &tex_64k, false, true)), (0, vec![]));
        assert_eq!(tbl.by_res.len(), 3);
        // Exact same-range sibling over 2 shadows 2 without unmapping (tiles are shared).
        assert_eq!(tbl.insert(20, entry(0x10_4000, &tex_16k, false, true)), (-1, vec![]));
        assert!(!tbl.by_res.contains_key(&2) && tbl.shadowed.contains_key(&2));
        // A 64 KiB placed texture at 0x10_0000 supersedes 1, 20, and shadowed sibling 2 (all different range).
        let (delta, mut unmap) = tbl.insert(4, entry(0x10_0000, &tex_64k, true, true));
        unmap.sort_unstable();
        assert_eq!((delta, unmap), (0, vec![1, 2, 20]));
        assert!(tbl.by_res.contains_key(&3) && tbl.by_res.contains_key(&4));
        // Releasing 4 uncovers newest non-overlapping shadowed entries (1 and 20) and requests remap.
        let (removed, delta, mut remap, _) = tbl.remove(4);
        remap.sort_unstable();
        assert_eq!((removed, delta, remap), (true, 1, vec![1, 20]));
        assert!(tbl.by_res.contains_key(&1) && tbl.by_res.contains_key(&20) && tbl.shadowed.contains_key(&2));
        // Releasing 20 uncovers 2; releasing middle of a 3-chain still uncovers oldest when top goes.
        let (removed, _, remap, _) = tbl.remove(20);
        assert_eq!((removed, remap), (true, vec![2]));
        assert!(tbl.by_res.contains_key(&2));
        assert_eq!(tbl.insert(5, entry(0x10_8000, &tex_64k, true, true)).0, 1);
        assert_eq!(tbl.overlapping(0x10_0000, 0x1_0000), vec![(1, 0x10_0000), (2, 0x10_4000), (5, 0x10_8000)]);
        // Two committed resources with the exact same range coexist; a shifted one shadows them.
        assert_eq!(tbl.insert(10, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
        assert_eq!(tbl.insert(11, entry(0x20_0000, &tex_16k, true, false)), (1, vec![]));
        assert!(tbl.by_res.contains_key(&10) && tbl.by_res.contains_key(&11));
        assert_eq!(tbl.insert(12, entry(0x20_0000, &tex_64k, true, false)), (-1, vec![]));
        assert!(!tbl.by_res.contains_key(&10) && !tbl.by_res.contains_key(&11) && tbl.by_res.contains_key(&12));

        // A larger texture B parked A and its neighbors. C shadowed B from its far end.
        // Releasing B must reconsider A even though C remains active and cannot uncover it.
        tbl.insert(30, entry(0x30_0000, &tex_16k, false, true)); // A, still named
        tbl.insert(31, entry(0x30_4000, &tex_16k, false, true)); // no descriptor
        tbl.insert(32, entry(0x30_c000, &tex_16k, false, true)); // still covered by C
        tbl.insert(33, entry(0x30_0000, &tex_64k, false, true)); // B
        tbl.insert(34, entry(0x30_c000, &tex_16k, false, true)); // C
        let generation = tbl.shadowed[&30].generation;
        assert!(tbl.shadowed[&30].unmapped);
        assert_eq!(tbl.remove(33).1, 0, "release leaves the parked texture out of the upload queue");
        assert_eq!(tbl.take_released_shadows(), [(tbl.shadowed[&31].generation, 31), (generation, 30)]);
        assert!(tbl.shadowed.contains_key(&31) && tbl.shadowed.contains_key(&32));
        assert!(tbl.by_res.contains_key(&34));
        assert!(tbl.take_released_shadows().is_empty(), "candidates are consumed once per refresh");
        assert!(!tbl.retry_released_shadow(30, generation + 1), "stale mappings cannot retry");
        assert!(tbl.retry_released_shadow(30, generation));
        assert!(!tbl.retry_released_shadow(30, generation), "a retry is deduplicated");
        assert_eq!(tbl.take_released_shadows(), [(generation, 30)]);
        tbl.shadowed.get_mut(&30).unwrap().unmapped = false; // the submit's remap succeeded
        assert_eq!(tbl.uncover(30, 0), Some((1, false)));
        assert!(tbl.pending_res.contains(&30) && tbl.by_res[&30].pending);
    }

    /// Real GPU: render targets at two addresses of one physical page (mapped at the second after
    /// the first, as a retail game aliases its targets) share one page of video memory, as on the
    /// console; a target on another physical page gets its own.
    #[test]
    fn render_targets_on_one_physical_page_share_its_video_memory() {
        // (a test that panicked holding these locks does not fail this one too)
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::hle::kernelx;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const NAME: &str = "render_targets_on_one_physical_page_share_its_video_memory";
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return println!("SKIPPED {NAME}: software adapter");
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return println!("SKIPPED {NAME}: tiled tier < 2");
            }
            // (`vram::place` keeps no render target on pages below resource heap tier 2)
            if opts.ResourceHeapTier.0 < 2 {
                return println!("SKIPPED {NAME}: resource heap tier < 2");
            }
            if crate::gpu::uma::get().is_none() {
                return println!("SKIPPED {NAME}: no UMA");
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            // a 128x128 R8G8B8A8 render target: one 64 KiB page on the console and on the PC
            let mut rt = console_desc(3, 128, 128, 1, 1, 28, 0x109);
            rt[0x30..0x34].copy_from_slice(&1u32.to_le_bytes());
            let place = |va: usize| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, rt.as_ptr(), D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX at {va:#x}: {hr:#x}");
                assert!(super::super::vram::is_placed_texture(p as usize), "expected a vram::Pages target at {va:#x}");
                ID3D12Resource::from_raw(p)
            };
            let dev_pages = || super::super::vram::page_bytes_for(dev.as_raw() as usize).0;
            let lost = || super::super::vram::tiles_unaccounted_for(dev.as_raw() as usize);
            let space = VirtualAlloc(std::ptr::null(), 6 << 20, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(space, 0);
            let (a, b, c, d) = (space, space + (1 << 20), space + (2 << 20), space + (3 << 20));
            let (e, f) = (space + (4 << 20), space + (5 << 20));
            let (mut n, mut pages) = (4usize, [0usize; 4]);
            assert_eq!(kernelx::AllocateTitlePhysicalPages(std::ptr::null_mut(), 0, &mut n, pages.as_mut_ptr()), 1);
            let (before, lost_before) = (dev_pages(), lost());
            assert_eq!(kernelx::MapTitlePhysicalPages(a as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, a);
            let first = place(a);
            // the same page at a second address: the console's alias of `a`
            assert_eq!(kernelx::MapTitlePhysicalPages(b as *mut c_void, 1, 0, 4, pages.as_mut_ptr()) as usize, b);
            let second = place(b);
            let shared = dev_pages() - before;
            // another physical page: video memory of its own
            assert_eq!(kernelx::MapTitlePhysicalPages(c as *mut c_void, 1, 0, 4, pages.as_mut_ptr().add(1)) as usize, c);
            let third = place(c);
            let all = dev_pages() - before;
            // a target at `d` with no page mapped (keyed by its address), then a page mapped there
            // and a second target: its page is keyed by the physical page, which has none yet
            let fourth = place(d);
            assert_eq!(kernelx::MapTitlePhysicalPages(d as *mut c_void, 1, 0, 4, pages.as_mut_ptr().add(2)) as usize, d);
            let fifth = place(d);
            let tile = |texture: &ID3D12Resource| {
                let (own, extra) = super::super::vram::mapped_tiles_for(dev.as_raw() as usize, texture.as_raw() as usize).unwrap();
                assert_eq!(own.len(), 1);
                assert!(extra.is_empty());
                own[0]
            };
            let independent_tile = tile(&third);
            let home = kernelx::MapTitlePhysicalPages(std::ptr::null_mut(), 1, 0, 4, pages.as_mut_ptr().add(3)) as usize;
            assert_ne!(home, 0);
            let home_target = place(home);
            let home_tile = tile(&home_target);
            assert_eq!(kernelx::MapTitlePhysicalPages(e as *mut c_void, 1, 0, 4, pages.as_mut_ptr().add(3)) as usize, e);
            assert_eq!(kernelx::MapTitlePhysicalPages(f as *mut c_void, 1, 0, 4, pages.as_mut_ptr().add(3)) as usize, f);
            // Place both aliases after the CPU-side bytes moved to f.
            let older_alias = place(e);
            let latest_alias = place(f);
            let alias_tiles = [tile(&older_alias), tile(&latest_alias)];
            assert_eq!(kernelx::MapTitlePhysicalPages(f as *mut c_void, 1, 0, 4, pages.as_mut_ptr().add(1)) as usize, f);
            let rebound = place(f);
            let rebound_tile = tile(&rebound);
            let lost_after = lost();
            drop((first, second, third, fourth, fifth, home_target, older_alias, latest_alias, rebound));
            let mut none = [0usize; 1];
            kernelx::MapTitlePhysicalPages(a as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::MapTitlePhysicalPages(b as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::MapTitlePhysicalPages(c as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::MapTitlePhysicalPages(d as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::MapTitlePhysicalPages(e as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::MapTitlePhysicalPages(f as *mut c_void, 1, 0, 4, none.as_mut_ptr());
            kernelx::FreeTitlePhysicalPages(std::ptr::null_mut(), pages.len(), pages.as_mut_ptr());
            VirtualFree(space as *mut c_void, 0, MEM_RELEASE);
            assert_eq!(shared, 0x1_0000, "two targets on one physical page: one page of video memory");
            assert_eq!(all, 0x2_0000, "a target on another physical page: a page of its own");
            assert_eq!(rebound_tile, independent_tile, "a fresh placement follows the rebound physical page");
            assert_ne!(home_tile, independent_tile, "different physical pages have independent tiles");
            assert_eq!(alias_tiles, [home_tile; 2], "the explicit home and both guest aliases share one tile");
            assert_eq!(lost_after, lost_before, "every pool tile taken is a page's");
        }
    }

    /// Sampling a shadowed texture makes it active, mapped and pending again.
    #[test]
    fn a_sampled_shadowed_texture_is_active_again() {
        let tex_16k = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let tex_64k = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x105)).unwrap());
        let entry = |va: usize, tex: &Arc<xg::Texture>, pending: bool, placed: bool| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va,
            src: va,
            in_gpu_view: false,
            paged: false,
            tex: Arc::clone(tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending,
            gpu_written: false,
            upload_revision: 0,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
        };
        let mut tbl = Table::new();
        assert_eq!(tbl.insert(1, entry(0x10_4000, &tex_16k, true, true)), (1, vec![]));
        assert_eq!(tbl.insert(2, entry(0x10_0000, &tex_64k, true, true)), (0, vec![1]));
        assert!(tbl.shadowed[&1].unmapped);
        assert_eq!(tbl.uncover(2, 1), None, "an active texture is not shadowed");

        assert_eq!(tbl.uncover(1, 1), Some((0, true)));
        assert!(tbl.by_res[&1].pending && !tbl.by_res[&1].unmapped);
        // (the registration generation is kept: what was captured for 1 still finds it)
        assert!(tbl.by_res[&1].generation < tbl.shadowed[&2].generation);
        assert!(!tbl.by_res.contains_key(&2) && !tbl.shadowed[&2].unmapped);
        assert_eq!(tbl.overlapping(0x10_0000, 0x1_0000), vec![(1, 0x10_4000)]);
        assert_eq!(tbl.pending_res, [1].into_iter().collect());
        // (2 is displaced: a draw recorded before may still sample it, so its source stays watched)
        assert!(tbl.displaced[&2].whole);
        assert_eq!(tbl.touched_by(&[0x10_4000]), [1, 2].into_iter().collect());

        assert_eq!(tbl.uncover(2, 1), Some((0, false)));
        assert!(tbl.shadowed.contains_key(&1) && !tbl.shadowed[&1].unmapped);
        assert!(tbl.displaced[&1].whole && tbl.shadowed[&1].pending, "1 still goes up at the next submit");
        let (removed, _, remap, _) = tbl.remove(2);
        assert_eq!((removed, remap), (true, vec![]));
        assert!(tbl.by_res.contains_key(&1));

        let mut gpu_alias = entry(0x20_0000, &tex_16k, false, false);
        gpu_alias.gpu_written = true;
        assert_eq!(tbl.insert(10, entry(0x20_0000, &tex_16k, false, false)), (0, vec![]));
        assert_eq!(tbl.insert(11, gpu_alias), (0, vec![]));
        assert_eq!(tbl.insert(12, entry(0x20_0000, &tex_64k, false, false)), (0, vec![]));
        assert_eq!(tbl.uncover(10, 1), Some((1, false)));
        assert_eq!(tbl.uncover(11, 1), Some((0, false)));
        assert!(tbl.by_res.contains_key(&10) && !tbl.by_res[&11].pending && tbl.shadowed.contains_key(&12));

        // An uploaded A that B shadows again keeps its source watched, over the refreshes before
        // the frame a draw that sampled it may wait for its submit to (#2956 review)
        let mut dirty_tbl = Table::new();
        let mut b = entry(0x30_0000, &tex_64k, false, true);
        b.src = 0x5000_0000;
        let mut a = entry(0x30_4000, &tex_16k, false, true);
        a.src = 0x4000_0000;
        let (block_a, block_b) = (0x4000_0000 >> SRC_COARSE_SHIFT, 0x5000_0000 >> SRC_COARSE_SHIFT);
        assert_eq!(dirty_tbl.insert(20, b).0, 0);
        assert_eq!(dirty_tbl.insert(21, a).0, 0);
        assert_eq!(dirty_tbl.uncover(20, 5), Some((1, true)));
        assert!(dirty_tbl.coarse.contains_key(&block_a), "A's source stays watched");
        assert!(!dirty_tbl.displaced[&21].whole);
        assert_eq!(dirty_tbl.touched_by(&[0x4000_0000]), [21].into_iter().collect(), "a write there makes A go up");
        dirty_tbl.expire_displaced(4);
        assert!(dirty_tbl.coarse.contains_key(&block_a), "kept over a refresh before its frame");
        dirty_tbl.expire_displaced(5);
        assert!(!dirty_tbl.displaced.contains_key(&21) && !dirty_tbl.coarse.contains_key(&block_a));
        assert!(dirty_tbl.touched_by(&[0x4000_0000]).is_empty());
        // made active again or released, a displaced texture leaves `displaced` with its watch
        assert_eq!(dirty_tbl.uncover(21, 9), Some((0, false)));
        assert!(dirty_tbl.displaced[&20].whole);
        assert_eq!(dirty_tbl.coarse.get(&block_a), Some(&1));
        assert_eq!(dirty_tbl.uncover(20, 9), Some((0, false)));
        assert_eq!((dirty_tbl.coarse.get(&block_a), dirty_tbl.coarse.get(&block_b)), (Some(&1), Some(&1)), "linked once each");
        assert_eq!(dirty_tbl.remove(21), (true, 0, vec![], Some(D3D12_RESOURCE_STATE_COMMON)));
        assert!(dirty_tbl.displaced.is_empty() && !dirty_tbl.coarse.contains_key(&block_a));
    }

    /// Real GPU: one draw samples two overlapping textures, A then B. B shadows A again before
    /// the submit, and A is uploaded all the same (it read its old texels before).
    #[test]
    fn gpu_both_overlapping_textures_a_draw_samples_go_up() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};

        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if super::super::backend() != super::super::Backend::Real {
            crate::gpu::recomp::runner::skip_test("no GPU");
            return;
        }
        struct Registered(usize);
        impl Drop for Registered {
            fn drop(&mut self) { forget(self.0); }
        }
        unsafe {
            let raw_device = super::super::real::device_raw();
            let dev = ID3D12Device::from_raw_borrowed(&raw_device).unwrap();
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let console = console_desc(3, 64, 64, 1, 1, DXGI_FORMAT_R8_UNORM.0 as u32, 1);
            let size = xg::Texture::new(&console).unwrap().size() as usize;
            let base = VirtualAlloc(std::ptr::null(), 2 * size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            let make = || {
                let mut t = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 64, Height: 64, DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R8_UNORM, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default() },
                    D3D12_RESOURCE_STATE_COMMON, None, &mut t,
                ).unwrap();
                t.unwrap()
            };
            let (a, b): (ID3D12Resource, ID3D12Resource) = (make(), make());
            let (ka, kb) = (a.as_raw() as usize, b.as_raw() as usize);
            std::ptr::write_bytes(base as *mut u8, 0x11, 2 * size);
            register(raw_device, a.as_raw(), base, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
            let _ra = Registered(ka);
            refresh(queue.as_raw());
            // B lies over the second half of A and shadows it
            register(raw_device, b.as_raw(), base + size / 2, &console, D3D12_RESOURCE_STATE_COMMON).unwrap();
            let _rb = Registered(kb);
            refresh(queue.as_raw());
            assert!(TEXTURES.lock().unwrap().shadowed.contains_key(&ka));
            assert_eq!(read_r8(dev, &queue, &a), vec![0x11; 64 * 64]);
            // the title writes the memory under both, then one draw samples A and B
            std::ptr::write_bytes(base as *mut u8, 0x33, 2 * size);
            uncover_drawn(&[ka, kb]);
            assert!(TEXTURES.lock().unwrap().shadowed.contains_key(&ka), "B is the active one");
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &a), vec![0x33; 64 * 64], "A goes up although B shadowed it again");
            assert_eq!(read_r8(dev, &queue, &b), vec![0x33; 64 * 64]);
            // the frames the draw could wait go by and A is only shadowed while the title writes
            // again; then a draw samples A and B, and B (the GPU wrote it) shadows A again
            TEXTURES.lock().unwrap().expire_displaced(u64::MAX);
            std::ptr::write_bytes(base as *mut u8, 0x44, 2 * size);
            refresh(queue.as_raw());
            let write = capture_gpu_write(kb, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES).unwrap();
            publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
            uncover_drawn(&[ka, kb]);
            assert_eq!(PENDING.load(Ordering::Relaxed), 0);
            assert!(TEXTURES.lock().unwrap().displaced[&ka].whole);
            refresh(queue.as_raw());
            assert_eq!(read_r8(dev, &queue, &a), vec![0x44; 64 * 64], "displaced A goes up with no written page and no pending texture");
            drop((_rb, _ra));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Real GPU (#248): placed title textures share `vram::Pages` so streaming unreleased
    /// overlapping placements stays bounded in video memory, superseded textures never corrupt
    /// newer placements on shared tiles, 4 KiB-aligned neighbours never false-alias, and mip
    /// chains (including packed mips), cubemap arrays (`extra_pages`) and 3D volumes upload intact.
    #[test]
    fn placed_title_textures_share_vram_and_preserve_pixels() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no adapter");
                return;
            };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: software adapter");
                return;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no D3D12 device");
                return;
            };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: tiled tier < 2");
                return;
            }
            // An adapter that reports tier 2 but refuses a reserved cube with packed mips
            // (GitHub's runner) does not run the shared-page path this test is about.
            {
                let mut cube: D3D12_RESOURCE_DESC = std::ptr::read_unaligned(super::super::device_x::pc_resource_desc(&console_desc(3, 256, 256, 6, 9, 28, 0x105)).as_ptr() as *const _);
                cube.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
                let mut r: Option<ID3D12Resource> = None;
                if dev.CreateReservedResource(&cube, D3D12_RESOURCE_STATE_COMMON, None, &mut r).is_err() || r.is_none() {
                    println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: this adapter makes no reserved cube with mips");
                    return;
                }
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let Some(uma) = crate::gpu::uma::get() else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: no UMA");
                return;
            };
            let pool_size = 16usize << 20;
            let Some(base) = uma.alloc(pool_size, 0x1_0000).map(|p| p as usize) else {
                println!("SKIPPED placed_title_textures_share_vram_and_preserve_pixels: UMA alloc failed");
                return;
            };
            let memory: IDXGIAdapter3 = adapter.cast().unwrap();
            let local_vram = || {
                let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let _ = memory.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut i);
                i.CurrentUsage
            };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let place_tex = |va: usize, desc: &[u8; 0x38]| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, desc.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                // (a sub-page one with no page of its own: on 4 KiB units, `small_tex::place_first`)
                assert!(super::super::vram::is_placed_texture(p as usize) || super::super::small_tex::holds(p as usize), "expected shared vram::Pages texture at {va:#x}");
                ID3D12Resource::from_raw(p)
            };
            let write_tiled = |va: usize, desc: &[u8; 0x38], seed: u8| {
                let tex = xg::Texture::new(desc).unwrap();
                let s = tex.texels().unwrap();
                let bytes = std::slice::from_raw_parts_mut(va as *mut u8, tex.size() as usize);
                bytes.fill(0);
                if s.depth > 0 {
                    for (m, l) in s.chain.levels.iter().enumerate() {
                        let pat: Vec<u8> = (0..l.width * l.height * l.depth * s.bpe as usize).map(|k| seed.wrapping_add(m as u8).wrapping_add((k * 13) as u8)).collect();
                        s.chain.tile_volume(bytes, m, &pat);
                    }
                } else {
                    for slice in 0..s.array as usize {
                        let dst = &mut bytes[slice * s.chain.slice_bytes..(slice + 1) * s.chain.slice_bytes];
                        for (m, l) in s.chain.levels.iter().enumerate() {
                            let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize).map(|k| seed.wrapping_add((slice * 31 + m * 7) as u8).wrapping_add((k * 13) as u8)).collect();
                            s.chain.tile_level(dst, m, slice, &pat);
                        }
                    }
                }
            };
            let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
                let rd = r.GetDesc();
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
                dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
                let mut rb: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb,
                )
                .unwrap();
                let rb = rb.unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.Close().unwrap();
                own_work(|| {
                    super::super::vram::before_execute(&queue);
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    texture::wait(&dev, &queue).unwrap();
                });
                let mut p = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).unwrap();
                let slice_pitch = fp.Footprint.RowPitch as usize * rows as usize;
                let mut out = Vec::with_capacity(fp.Footprint.Depth as usize * rows as usize * row_bytes as usize);
                for z in 0..fp.Footprint.Depth as usize {
                    for y in 0..rows as usize {
                        out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(z * slice_pitch + y * fp.Footprint.RowPitch as usize), row_bytes as usize));
                    }
                }
                rb.Unmap(0, None);
                out
            };

            // 1. Streaming 512 unreleased 1 MiB textures (512 MiB placed) across 16 MiB stays bounded
            // with zero additional page growth after the 16 MiB working set is covered.
            let dev_key = dev.as_raw() as usize;
            let dev_pages = || super::super::vram::page_bytes_for(dev_key).0;
            let stream_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 64KB_S, 1 MiB
            let (pages0, vram0, kept0) = (dev_pages(), local_vram(), counts().0);
            let mut leaked_refs = Vec::with_capacity(512);
            for k in 0..16usize {
                leaked_refs.push(place_tex(base + k * (1 << 20), &stream_desc));
            }
            let (pages16, vram16) = (dev_pages(), local_vram());
            for k in 16..512usize {
                leaked_refs.push(place_tex(base + (k % 16) * (1 << 20), &stream_desc));
            }
            let (pages_delta, vram_delta, vram_after_fill, kept_delta) = (
                dev_pages() - pages0,
                local_vram().saturating_sub(vram0) as usize,
                local_vram().saturating_sub(vram16) as usize,
                counts().0 - kept0,
            );
            println!("512 unreleased 1 MiB textures over 16 MiB: +{pages_delta} B pages (after fill: +{} B), +{vram_delta} B local VRAM (after fill: +{vram_after_fill} B), +{kept_delta} active kept", dev_pages() - pages16);
            assert_eq!(pages_delta, 16 << 20, "pages must equal covered 16 MiB, not 512 MiB");
            assert_eq!(dev_pages(), pages16, "no pages added after working set is covered");
            // (the process's local video memory is not asserted: other GPU tests in the process
            // allocate at the same time - on an RX 9070 it read +672 MB under --test-threads=4 and
            // stayed within the bound alone; the page count above is what this change controls)
            let _ = vram_after_fill;
            assert_eq!(kept_delta, 16, "superseded placements must be retired from active tracking");

            // 2. Overlap integrity (rows 4, 5, 6) + unmap/remap on different-range overlap:
            // (a) Exact same range: old object sees new uploads (row 4); releasing new object
            // reactivates old object for subsequent CPU rewrites (row 6).
            let same_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
            let same_a = place_tex(base + 0x1000, &same_desc); // 4 KiB offset too!
            write_tiled(base + 0x1000, &same_desc, 0x1A);
            refresh(queue.as_raw());
            let same_b = place_tex(base + 0x1000, &same_desc);
            write_tiled(base + 0x1000, &same_desc, 0x2B);
            refresh(queue.as_raw());
            let want_2b = subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap()).swap_remove(0).data;
            assert_eq!(read_sub(&same_b, 0), want_2b, "row 3: new placement readback");
            assert_eq!(read_sub(&same_a, 0), want_2b, "row 4: older exact-range alias shares tiles");
            drop(same_b);
            write_tiled(base + 0x1000, &same_desc, 0x3C);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&same_a, 0), subresources(base + 0x1000, &xg::Texture::new(&same_desc).unwrap())[0].data, "row 6: releasing newer placement reactivates older one");
            drop(same_a);

            // (b) Partial / different-range overlap (row 5 + unmap dead tail + remap on release):
            let old_desc = console_desc(3, 512, 512, 1, 1, 28, 0x109); // 1 MiB
            let new_desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB
            drop(leaked_refs);
            let old_res = place_tex(base, &old_desc);
            write_tiled(base, &old_desc, 0xAA);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data);
            // Place B at base + 256 KiB (overlaps old_res tail); writing into old_res's first
            // 256 KiB must NOT re-upload old_res over B (row 5).
            let new_res = place_tex(base + 0x4_0000, &new_desc);
            write_tiled(base + 0x4_0000, &new_desc, 0x55);
            refresh(queue.as_raw());
            let want_b = subresources(base + 0x4_0000, &xg::Texture::new(&new_desc).unwrap()).swap_remove(0).data;
            *(base as *mut u8) ^= 0xFF; // dirty page outside B, inside old_res
            refresh(queue.as_raw());
            assert_eq!(read_sub(&new_res, 0), want_b, "row 5: stale shadowed texture corrupted B");
            // Releasing B remaps previously-unmapped old_res cleanly and restores its pixels.
            drop(new_res);
            write_tiled(base, &old_desc, 0xD4);
            refresh(queue.as_raw());
            assert_eq!(read_sub(&old_res, 0), subresources(base, &xg::Texture::new(&old_desc).unwrap())[0].data, "reactivated unmapped texture remapped cleanly");
            drop(old_res);

            // 3. 4 KiB-aligned adjacent textures inside one 64 KiB page + straddling page boundary,
            // plus reclaiming dead extra_pages when overwritten by a larger placement without Release.
            let d16 = console_desc(3, 64, 64, 1, 1, 28, 0x105); // 4KB_S, 16 KiB
            let d64 = console_desc(3, 128, 128, 1, 1, 28, 0x105); // 4KB_S, 64 KiB
            let adj_specs = [(0x0000usize, d16, 0x11u8), (0x4000, d16, 0x22), (0x8000, d16, 0x33), (0xC000, d64, 0x44), (0x1_C000, d16, 0x55)];
            let adj: Vec<_> = adj_specs.iter().map(|&(off, d, _)| place_tex(base + off, &d)).collect();
            for &(off, d, seed) in &adj_specs {
                write_tiled(base + off, &d, seed);
            }
            refresh(queue.as_raw());
            for (r, &(off, d, _)) in adj.iter().zip(&adj_specs) {
                assert_eq!(read_sub(r, 0), subresources(base + off, &xg::Texture::new(&d).unwrap())[0].data, "4 KiB neighbour at +{off:#x} crosstalk");
            }
            let pages_before_reuse = dev_pages();
            // Binding sweeps pages idle for two seconds, so the device-wide count can fall
            // here even when this placement shares the extra tile it already has.
            let first = adj[1].as_raw() as usize;
            let before = super::super::vram::mapped_tiles_for(dev_key, first);
            let reused = place_tex(base + 0x4000, &d16);
            if super::super::vram::is_placed_texture(first) {
                let before = before.expect("the first unaligned placement is mapped");
                assert!(!before.1.is_empty(), "a 16 KiB texture in a 64 KiB page uses an extra tile");
                assert_eq!(
                    super::super::vram::mapped_tiles_for(dev_key, first).as_ref(),
                    Some(&before),
                    "the first placement keeps its tiles when the va is placed again",
                );
                assert_eq!(
                    super::super::vram::mapped_tiles_for(dev_key, reused.as_raw() as usize).as_ref().map(|t| &t.1),
                    Some(&before.1),
                    "reusing unaligned va must share extra_pages tile",
                );
            } else {
                assert_eq!(dev_pages(), pages_before_reuse, "reusing unaligned va must share extra_pages tile");
            }
            // Overwrite the first 64 KiB (covering +0x0000, +0x4000 (both adj[1] & reused), +0x8000, +0xC000)
            // WITHOUT releasing adj/reused: dead extra_pages (+0x4000, +0x8000) must drop immediately!
            // (with XCL_SMALL_TEXTURES_FIRST those two are on 4 KiB units, with no extra pages)
            let unaligned_on_pages = [1, 2].iter().any(|&k| super::super::vram::is_placed_texture(adj[k].as_raw() as usize));
            let cover = place_tex(base, &d64);
            let pages_after_cover = dev_pages();
            if unaligned_on_pages {
                assert!(pages_after_cover < pages_before_reuse, "superseded unaligned extra_pages must be reclaimed immediately ({pages_before_reuse} -> {pages_after_cover})");
            }
            drop((cover, reused, adj));

            // 4. Full mip chain (standard + packed mips, RGBA8 & BC7), tiny all-packed mips,
            // 6-slice cubemap (exercises extra_pages reuse), and 3D volume texture (Tier 3).
            let shapes = [
                ("2D 512x512 RGBA8 10 mips", console_desc(3, 512, 512, 1, 10, 28, 0x109)),
                ("2D 1024x1024 BC7 11 mips", console_desc(3, 1024, 1024, 1, 11, 98, 0x109)),
                ("2D 64x64 RGBA8 all-packed 7 mips", console_desc(3, 64, 64, 1, 7, 28, 0x105)),
                ("2D 256x256x6 cubemap 9 mips", console_desc(3, 256, 256, 6, 9, 28, 0x105)),
                ("3D 64x64x64 4 mips", console_desc(4, 64, 64, 64, 4, 28, 0x105)),
            ];
            for (label, d) in shapes {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), base as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "{label}: hr {hr:#x}");
                let res = ID3D12Resource::from_raw(p);
                let is_3d = u32::from_le_bytes(d[0..4].try_into().unwrap()) == 4;
                let array = u16::from_le_bytes(d[0x1C..0x1E].try_into().unwrap());
                let placed = super::super::vram::is_placed_texture(res.as_raw() as usize);
                if array > 1 && !is_3d {
                    // arrays and cubes with packed mips: a driver may refuse them reserved (GitHub's
                    // runner did with this cube); the texture is then committed – what the pixels
                    // below check either way
                    if !placed {
                        println!("{label}: not reserved on this adapter (committed instead)");
                    }
                } else if (!is_3d || opts.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0)
                    && !(is_3d
                        && xg::Texture::new(&d)
                            .unwrap()
                            .texels()
                            .is_some_and(|s| s.first_tail < s.chain.levels.len()))
                {
                    assert!(placed, "{label} should use shared vram::Pages");
                } else if is_3d
                    && xg::Texture::new(&d)
                        .unwrap()
                        .texels()
                        .is_some_and(|s| s.first_tail < s.chain.levels.len())
                {
                    assert!(
                        !placed,
                        "{label} has an XG packed mip tail; use the committed detile/upload path"
                    );
                }
                write_tiled(base, &d, 0x71);
                refresh(queue.as_raw());
                let want = subresources(base, &xg::Texture::new(&d).unwrap());
                for (sub, exp) in want.iter().enumerate() {
                    assert_eq!(read_sub(&res, sub as u32), exp.data, "{label}: subresource {sub} mismatch");
                }
                // Placing a second cubemap at the same va must reuse every tile including extra_pages.
                if label.contains("cubemap") {
                    // Binding sweeps unrelated targets idle for two seconds, so a device-wide
                    // byte count can fall here even when every tile of this cube is shared.
                    let mappings = super::super::vram::tile_mappings_for(dev.as_raw() as usize, res.as_raw() as usize).expect("cube is mapped");
                    assert!(!mappings.0.is_empty() || !mappings.1.is_empty(), "cube must have mapped tiles");
                    let res2 = place_tex(base, &d);
                    assert_eq!(super::super::vram::tile_mappings_for(dev.as_raw() as usize, res2.as_raw() as usize).as_ref(), Some(&mappings),
                        "the second cube must reuse every title-page and extra-page tile");
                    assert_eq!(super::super::vram::tile_mappings_for(dev.as_raw() as usize, res.as_raw() as usize).as_ref(), Some(&mappings),
                        "the original cube must keep the same tile mappings");
                    println!("{label}: reused {} title-page tiles and {} extra-page tiles", mappings.0.len(), mappings.1.len());
                    drop(res2);
                }
                drop(res);
            }
            uma.free(base);
        }
    }

    #[test]
    fn range_is_fully_watched_handles_gaps_and_adjacent_spans() {
        let watched = [(0x10_0000usize, 0x1_0000usize), (0x11_0000, 0x2_0000), (0x20_0000, 0x1_0000)];
        assert!(range_is_fully_watched(0x10_0000, 0x8000, &watched));
        // Spanning two adjacent watched ranges is fully watched.
        assert!(range_is_fully_watched(0x10_F000, 0x4000, &watched));
        assert!(range_is_fully_watched(0x10_0000, 0x3_0000, &watched));
        // Crossing an unwatched gap or starting outside watched ranges is not fully watched.
        assert!(!range_is_fully_watched(0x12_F000, 0x2000, &watched));
        assert!(!range_is_fully_watched(0x13_0000, 0x1000, &watched));
        assert!(!range_is_fully_watched(0x0F_F000, 0x2000, &watched));
        assert!(!range_is_fully_watched(0x30_0000, 0x4000, &watched));
        assert!(!range_is_fully_watched(0x10_0000, 0x1000, &[]));
    }

    /// `XCL_TEXTURE_STREAM_LEVELS`: an open texture is rechecked past its last milestone at that
    /// milestone's spacing doubled, up to `STREAM_OPEN_DOUBLINGS` times.
    #[test]
    fn open_stream_rechecks_space_out() {
        let n = STREAM_RECHECK_MILESTONES.len();
        let last = STREAM_RECHECK_MILESTONES[n - 1];
        assert_eq!((0..n as u8).map(stream_recheck_target).collect::<Vec<_>>(), STREAM_RECHECK_MILESTONES.map(Some));
        assert_eq!(stream_recheck_target(n as u8), Some(2 * last));
        assert_eq!(stream_recheck_target((n + STREAM_OPEN_DOUBLINGS - 1) as u8), Some(last << STREAM_OPEN_DOUBLINGS));
        assert_eq!(stream_recheck_target(u8::MAX), Some(last << STREAM_OPEN_DOUBLINGS), "never further apart");
    }

    /// `XCL_TEXTURE_STREAM_LEVELS`: the spans a fingerprint reads are the start, middle and end as
    /// before, then the start of each level none of them holds, up to `STREAM_SAMPLE_MOST`; a
    /// level 1 between the mip tail and level 0 is sampled, and a write there changes the
    /// fingerprint, which the start/mid/end one misses.
    #[test]
    fn fingerprint_spans_sample_each_level_start() {
        const S: usize = STREAM_SAMPLE_SLICE;
        assert_eq!(fingerprint_spans(3 * S, &[(0, S)]), [(0, 3 * S)], "a small texture is read whole");
        let size = 64 * S;
        let base = [(0, S), ((size - S) / 2, S), (size - S, S)];
        assert_eq!(fingerprint_spans(size, &[]), base);
        // (GFX10: mip tail first, level 2, level 1, level 0 last; the tail's start and a level
        // inside the middle slice add nothing)
        let levels = [(16 * S, 64 * S), (4 * S, 16 * S), (S + 100, 4 * S), (0, S), ((size - S) / 2 + 8, (size - S) / 2 + 16)];
        let spans = fingerprint_spans(size, &levels);
        assert_eq!(spans[..3], base);
        assert_eq!(spans[3..], [(16 * S, S), (4 * S, S), (S + 100, S)]);
        let many: Vec<(usize, usize)> = (1..40).map(|k| (k * S + 1, k * S + 2)).collect();
        let spans = fingerprint_spans(size, &many);
        assert_eq!(spans.len(), STREAM_SAMPLE_MOST);
        assert_eq!(spans[3], (S + 1, 1), "a level smaller than a slice is read to its end");

        let mut mem = vec![0u8; size];
        let va = mem.as_ptr() as usize;
        let (before, plain) = unsafe { (fingerprint_in(va, size, &levels), sample_fingerprint(va, size)) };
        assert_eq!(unsafe { fingerprint_in(va, size, &[]) }, plain, "without levels: the fingerprint as before");
        mem[4 * S + 10] = 1;
        let va = mem.as_ptr() as usize;
        assert_eq!(unsafe { sample_fingerprint(va, size) }, plain, "start/mid/end miss a write at level 1's start");
        assert_ne!(unsafe { fingerprint_in(va, size, &levels) }, before, "the level starts see it");
    }

    #[test]
    fn sample_fingerprint_detects_start_mid_and_end_changes_in_large_textures() {
        let mut small = vec![0u8; 32 * 1024];
        let h0 = unsafe { sample_fingerprint(small.as_ptr() as usize, small.len()) };
        small[12345] = 0x5A;
        let h1 = unsafe { sample_fingerprint(small.as_ptr() as usize, small.len()) };
        assert_ne!(h0, h1, "small texture mutation must change fingerprint");

        let mut large = vec![0u8; 256 * 1024];
        let base = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
        // Start 16 KiB slice
        large[1024] = 0x11;
        let hs = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
        assert_ne!(base, hs, "start-slice write must change fingerprint");
        // Middle 16 KiB slice
        large[128 * 1024] = 0x22;
        let hm = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
        assert_ne!(hs, hm, "mid-slice write must change fingerprint");
        // End 16 KiB slice
        let last = large.len() - 1;
        large[last] = 0x33;
        let he = unsafe { sample_fingerprint(large.as_ptr() as usize, large.len()) };
        assert_ne!(hm, he, "end-slice write must change fingerprint");
    }

    #[test]
    fn gpu_owned_alias_generations_restore_the_previous_address_owner() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let entry = |cpu_backed: bool| Entry {
            device: 0,
            committed_bytes: 0,
            va: 0x20_0000,
            src: 0x20_0000,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: !cpu_backed,
            gpu_writers: Vec::new(),
            cpu_backed,
            placed: !cpu_backed,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let mut t = Table::new();
        t.insert(1, entry(true));
        let cpu_generation = t.by_res[&1].generation;
        t.insert(2, entry(false));
        let first_gpu_generation = t.by_res[&2].generation;
        assert!(t.shadowed.contains_key(&1));
        t.insert(3, entry(false));
        assert!(t.shadowed.contains_key(&2));
        assert!(t.by_res[&3].generation > first_gpu_generation && first_gpu_generation > cpu_generation);

        t.remove(3);
        assert!(t.by_res.contains_key(&2), "the previous exact-range GPU alias returns");
        t.remove(2);
        assert!(t.by_res.get(&1).is_some_and(|e| e.cpu_backed && e.generation == cpu_generation));
    }

    /// A texture the GPU wrote is never uploaded from its source: its blocks are not watched
    /// while it is `gpu_written`, and are again once the CPU's copy is current (#2754).
    #[test]
    fn gpu_written_textures_leave_the_watched_blocks_until_they_are_current_again() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 1, 28, 0x105)).unwrap());
        let entry = |src: usize, gpu_written: bool| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va: src,
            src,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let (a, b) = (0x4000_0000usize, 0x5000_0000usize);
        let blocks = |t: &Table| t.coarse.keys().map(|&k| k << SRC_COARSE_SHIFT).collect::<Vec<_>>();
        let mut t = Table::new();
        t.insert(1, entry(a, false));
        t.insert(2, entry(b, true));
        assert_eq!(blocks(&t), vec![a], "a GPU-written texture's source is not watched");
        assert_eq!(t.touched_by(&[b]), std::collections::BTreeSet::from([2]), "but is still found under a written page");

        // the GPU writes the first one: its block goes
        t.by_res.get_mut(&1).unwrap().gpu_written = true;
        t.rewatch(1, true);
        assert!(blocks(&t).is_empty());
        // downloaded (the CPU's copy current again): watched again
        t.by_res.get_mut(&1).unwrap().gpu_written = false;
        t.rewatch(1, false);
        assert_eq!(blocks(&t), vec![a]);
        t.rewatch(1, true);
        assert_eq!(blocks(&t), vec![a], "no change, no count");

        // a shadowed texture never counts; it does once it is uncovered, by its own state
        t.insert(3, entry(a + 0x1000, true));
        assert!(t.shadowed.contains_key(&1) && blocks(&t).is_empty(), "the newer GPU-written one covers it");
        t.rewatch(1, true);
        assert!(blocks(&t).is_empty(), "a shadowed entry is not counted");
        t.remove(3);
        assert_eq!(blocks(&t), vec![a], "uncovered: watched again");
        t.remove(1);
        t.remove(2);
        assert!(t.coarse.is_empty() && t.src_pieces.is_empty());
    }

    #[test]
    fn join_blocks_joins_neighbours_only() {
        assert_eq!(join_blocks([], SRC_PIECE_SHIFT), vec![]);
        assert_eq!(join_blocks([3, 4, 5, 7, 9, 10], SRC_PIECE_SHIFT), vec![(3 << 20, 6 << 20), (7 << 20, 8 << 20), (9 << 20, 11 << 20)]);
        assert_eq!(join_blocks([1], SRC_COARSE_SHIFT), vec![(16 << 20, 32 << 20)]);
        assert_eq!(span_bytes(&join_blocks([3, 4, 5, 7], SRC_PIECE_SHIFT)), 4 << 20);
    }

    /// The cap on the shown part (`capped_shown_watch`) compares the bytes covered together.
    #[test]
    fn union_bytes_counts_the_overlap_once() {
        assert_eq!(union_bytes(&[(0, 10), (20, 30)], &[(5, 25)]), 30);
        assert_eq!(union_bytes(&[], &[(5, 25)]), 20);
        assert_eq!(union_bytes(&[(0, 10)], &[(10, 12)]), 12);
    }

    /// The line on the sparse and shown parts of the watched ranges: each part exact and as
    /// watched alone (gaps up to 8 MiB joined), and all of them together.
    #[test]
    fn watched_split_line_gives_each_part_exact_and_as_watched() {
        let base = 0x6_0000_0000usize;
        let mib = 1usize << 20;
        let regions = [(base, 64 * mib)];
        let split = super::super::sparse::WatchedSplit {
            own: vec![(base, base + 2 * mib), (base + 4 * mib, base + 5 * mib), (base + 100 * mib, base + 101 * mib)],
            sources: vec![(base + 40 * mib, base + 41 * mib)],
            lazy: 3 * mib,
            all_holes: 0,
        };
        let shown = [(base + 60 * mib, base + 62 * mib)];
        let line = watched_split_line(&regions, split, &shown, &[]);
        assert!(line.contains("the windows' own tiles 3/5 (3 MB of them listed with no video memory, 0 MB with video memory and every CPU page a hole)"), "{line}");
        assert!(line.contains("the CPU tiles GPU views show 1/1,"), "{line}");
        assert!(line.contains(&format!("the places of shown pages by {} 2/2 (with the CPU views outside the sparse windows, ", if crate::hle::kernelx::mirrors::exact_places() { "64 KiB places" } else { "16 MiB blocks" })), "{line}");
        assert!(line.contains("; the places of the pages under the CPU-backed textures read through them (0 MB in 0 spans) alone: 0/0); together 6/8"), "{line}");
    }

    /// The textures' part of the watched ranges (`watch_texture_pieces`): the 1 MiB pieces of the
    /// CPU-backed textures only, as they come, move and go; the 16 MiB blocks of all of them for
    /// `XCL_WATCH_TEXTURE_PIECES=0`.
    #[test]
    fn texture_watch_takes_the_pieces_of_cpu_backed_textures() {
        // 256 KiB RGBA8
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 256, 256, 1, 1, 28, 0x109)).unwrap());
        let size = tex.size() as usize;
        assert!(size > 0 && size <= 1 << 20);
        let entry = |at: usize, cpu_backed: bool| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va: at,
            src: at,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: !cpu_backed,
            gpu_writers: Vec::new(),
            cpu_backed,
            placed: !cpu_backed,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        // (one CPU-backed texture straddling two pieces, one in the next piece, a GPU-owned one
        // 40 MiB on)
        let base = 0x4000_0000usize;
        let mut t = Table::new();
        t.insert(1, entry(base + (1 << 20) - 0x1_0000, true));
        t.insert(2, entry(base + (2 << 20) + 0x8_0000, true));
        t.insert(3, entry(base + (40 << 20), false));
        assert_eq!(t.texture_watch(true), vec![(base, base + (3 << 20))]);
        // (the GPU-owned one is GPU-written from the start: not watched by blocks either, #3242)
        assert_eq!(t.texture_watch(false), vec![(base, base + (16 << 20))]);
        // a GPU-owned texture over a CPU-backed one: the CPU-backed one is shadowed, its pieces go
        t.insert(4, entry(base + (2 << 20) + 0x8_0000, false));
        assert!(t.shadowed.contains_key(&2));
        assert_eq!(t.texture_watch(true), vec![(base, base + (2 << 20))]);
        // and come back with it
        t.remove(4);
        assert!(t.by_res.contains_key(&2));
        assert_eq!(t.texture_watch(true), vec![(base, base + (3 << 20))]);
        // a source that moves (`recheck_gpu_view_sources`) moves its pieces
        t.unlink_src(2, base + (2 << 20) + 0x8_0000, size, true, true);
        t.link_src(2, base + (8 << 20), size, true, true);
        assert_eq!(t.texture_watch(true), vec![(base, base + (2 << 20)), (base + (8 << 20), base + (9 << 20))]);
        t.unlink_src(2, base + (8 << 20), size, true, true);
        t.link_src(2, base + (2 << 20) + 0x8_0000, size, true, true);
        t.remove(1);
        t.remove(2);
        t.remove(3);
        assert!(t.texture_watch(true).is_empty() && t.fine.is_empty());
        assert!(t.texture_watch(false).is_empty() && t.coarse.is_empty());
    }

    #[test]
    fn stream_recheck_schedule_catches_late_writes_and_resets_milestones() {
        // (STREAM_RECHECK is shared with the other stream recheck test)
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
        let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
        let size = tex.size() as usize;
        let mut backing = vec![0u8; size];
        let va = backing.as_ptr() as usize;
        let res_id = 0x7410_0001usize;
        let gpu_res_id = 0x7410_0002usize;

        let e_stream = Entry {
            device: 0,
            committed_bytes: 0,
            va,
            src: va,
            in_gpu_view: false,
            paged: false,
            tex: Arc::clone(&tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            upload_revision: 0,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
        };
        let e_gpu = Entry {
            device: 0,
            committed_bytes: 0,
            va: va + size,
            src: va,
            in_gpu_view: false,
            paged: false,
            tex: Arc::clone(&tex),
            cap: None,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: true,
            upload_revision: 0,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
        };
        {
            let mut t = TEXTURES.lock().unwrap();
            let (d1, _) = t.insert(res_id, e_stream);
            let (d2, _) = t.insert(gpu_res_id, e_gpu);
            adjust_pending(d1 + d2);
        }
        let fp0 = unsafe { sample_fingerprint(va, size) };
        {
            let mut g = STREAM_RECHECK.lock().unwrap();
            g.insert(res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp0) });
            g.insert(gpu_res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp0) });
        }

        // Before first milestone (+4 frames -> frame 104), nothing is checked or re-queued.
        backing[size - 16] = 0xAB;
        unsafe { recheck_streamed_unwatched_at(&[], 103, &budget) };
        assert!(!TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending);

        // At milestone 0 (frame 104), late write is detected: pending becomes true, schedule resets
        // to base_frame=104, stage=0, and the gpu_written entry is pruned without re-queuing.
        unsafe { recheck_streamed_unwatched_at(&[], 104, &budget) };
        {
            let mut t = TEXTURES.lock().unwrap();
            let e = t.by_res.get_mut(&res_id).unwrap();
            assert!(e.pending, "late write to unwatched texture must re-queue upload at milestone 0");
            e.pending = false;
            PENDING.fetch_sub(1, Ordering::Relaxed);
            assert!(!t.by_res.get(&gpu_res_id).unwrap().pending, "gpu_written texture must not be re-queued");
        }
        {
            let g = STREAM_RECHECK.lock().unwrap();
            assert!(!g.contains_key(&gpu_res_id), "gpu_written texture must be pruned from STREAM_RECHECK");
            let st = g.get(&res_id).copied().expect("schedule reset after change");
            assert_eq!((st.base_frame, st.stage), (104, 0));
            assert_ne!(st.last_fp, Some(fp0));
        }

        // Advance through all 5 milestones with no further writes: entry must not re-queue and must
        // clean itself up after milestone 4 (+400 frames -> frame 504).
        for f in [108, 116, 144, 224, 504] {
            unsafe { recheck_streamed_unwatched_at(&[], f, &budget) };
            assert!(!TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending, "unchanged texture must not re-queue at frame {f}");
        }
        assert!(!STREAM_RECHECK.lock().unwrap().contains_key(&res_id), "entry must retire after final 400-frame milestone");

        forget(res_id);
        forget(gpu_res_id);
    }

    #[test]
    fn retiring_overlapping_textures_removes_stream_recheck_entries() {
        let _guard = TEST_LOCK.lock().unwrap();
        let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109);
        let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
        let size = tex.size() as usize;
        let (shadowed, active, disjoint) = (0x7ffe_7100_0001usize, 0x7ffe_7100_0002, 0x7ffe_7100_0003);
        let base = 0x7e57_1100_0000usize;
        let marker = StreamRecheck { base_frame: 0, stage: 0, last_fp: Some(0x2460) };
        let entry = |va| Entry {
            device: 0,
            cap: None,
            committed_bytes: 0,
            va,
            src: va,
            in_gpu_view: false,
            tex: Arc::clone(&tex),
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: false,
            unmapped: false,
            generation: 0,
            paged: false,
            upload_revision: 0,
            written_call: 0,
            known: Default::default(),
            target: false,
        };
        let had_overlap = {
            let mut t = TEXTURES.lock().unwrap();
            for (res, va) in [(shadowed, base), (active, base + size / 2), (disjoint, base + size * 2)] {
                let (delta, _) = t.insert(res, entry(va));
                adjust_pending(delta);
            }
            update_lengths(&t);
            t.shadowed.contains_key(&shadowed) && t.by_res.contains_key(&active)
        };
        {
            let mut recheck = STREAM_RECHECK.lock().unwrap();
            for res in [shadowed, active, disjoint] {
                recheck.insert(res, marker);
            }
        }

        unsafe { retire_overlapping(base + size * 3 / 4, 1) };

        let retired = {
            let t = TEXTURES.lock().unwrap();
            [shadowed, active].into_iter().all(|res| !t.by_res.contains_key(&res) && !t.shadowed.contains_key(&res))
        };
        let remaining = {
            let recheck = STREAM_RECHECK.lock().unwrap();
            [shadowed, active, disjoint].map(|res| recheck.get(&res).copied())
        };
        for res in [shadowed, active, disjoint] {
            forget(res);
        }
        drop(_guard);
        assert!(had_overlap && retired, "the overlapping active and shadowed textures must retire");
        assert_eq!(remaining, [None, None, Some(marker)]);
    }

    /// A texture read through its pages (`Entry::paged`) stays in the milestone schedule and is
    /// fingerprinted where its pages are kept: a write there after a zeroed upload, which no
    /// write watch reports, queues it again.
    #[test]
    fn stream_recheck_catches_a_late_write_under_a_paged_texture() {
        use crate::hle::kernelx::mirrors::PAGE;
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(193 * PAGE, 1);
            map_pages(gpu, &[[0, 0, 1]], home, 1);
            let desc = console_desc(3, 128, 128, 1, 1, 28, 0x109); // 64 KiB RGBA8: one page
            let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
            let size = tex.size() as usize;
            assert!(size <= PAGE);
            let res_id = 0x7410_0101usize;
            let e = Entry { device: 0, va: gpu, src: gpu, in_gpu_view: true, paged: true, tex, cap: None, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true };
            {
                let mut t = TEXTURES.lock().unwrap();
                let (d, _) = t.insert(res_id, e);
                adjust_pending(d);
            }
            // (the baseline of an upload made before the title's bytes arrived: zeros)
            let fp0 = paged_fingerprint(gpu, size, &[], &page_map(gpu, size, false).unwrap());
            STREAM_RECHECK.lock().unwrap().insert(res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp0) });
            std::ptr::write_bytes((home + size - 64) as *mut u8, 0x5A, 64);
            recheck_streamed_unwatched_at(&[], 104, &budget);
            let pending = {
                let mut t = TEXTURES.lock().unwrap();
                let e = t.by_res.get_mut(&res_id).unwrap();
                let p = e.pending;
                if p {
                    e.pending = false;
                    PENDING.fetch_sub(1, Ordering::Relaxed);
                }
                p
            };
            let entry = STREAM_RECHECK.lock().unwrap().get(&res_id).copied();
            STREAM_RECHECK.lock().unwrap().remove(&res_id);
            forget(res_id);
            drop_paged_views(cpu, gpu, pages);
            assert!(pending, "the write where its page is kept queues it again");
            assert!(entry.is_some_and(|st| st.base_frame == 104 && st.last_fp != Some(fp0)), "its schedule starts again from the change: {entry:?}");
        }
    }

    /// A paged texture's fingerprint probes every 64 KiB page: the texels of one page in the
    /// middle of it, arriving late where that page is kept, change it (a start / middle / end
    /// sample of the whole texture reads none of that page's middle).
    #[test]
    fn a_paged_fingerprint_sees_a_late_page_inside_the_texture() {
        use crate::hle::kernelx::mirrors::PAGE;
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(197 * PAGE, 4);
            map_pages(gpu, &[[0, 0, 4]], home, 4);
            let size = 4 * PAGE;
            let fp = || paged_fingerprint(gpu, size, &[], &page_map(gpu, size, false).unwrap());
            let fp0 = fp();
            std::ptr::write_bytes((home + PAGE + PAGE / 2) as *mut u8, 0x5A, 64);
            let fp1 = fp();
            let edge_src = gpu + PAGE - 64;
            let edge_size = PAGE + 128;
            let unaligned = || paged_fingerprint(edge_src, edge_size, &[], &page_map(edge_src, edge_size, false).unwrap());
            let edge_before = unaligned();
            std::ptr::write_bytes((home + 2 * PAGE + 64) as *mut u8, 0xA3, 64);
            let outside = unaligned();
            std::ptr::write_bytes((home + 2 * PAGE) as *mut u8, 0xB4, 64);
            let inside = unaligned();
            drop_paged_views(cpu, gpu, pages);
            assert_ne!(fp0, fp1, "a late page in the middle of the texture is seen");
            assert_eq!(edge_before, outside, "bytes beyond the unaligned resident extent are ignored");
            assert_ne!(edge_before, inside, "the last partially covered physical page is sampled");
        }
    }

    /// At most `PAGED_CHECKS_PER_FRAME` paged textures are fingerprinted in a frame: the others
    /// stay due and are checked in the next one.
    #[test]
    fn paged_rechecks_keep_to_the_frame_budget() {
        use crate::hle::kernelx::mirrors::PAGE;
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let n = PAGED_CHECKS_PER_FRAME + 1;
            let (cpu, gpu, pages, home) = paged_views(233 * PAGE, n);
            map_pages(gpu, &[[0, 0, n as u32]], home, n as u32);
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x109)).expect("layout"));
            let size = tex.size() as usize;
            assert!(size <= PAGE);
            let ids: Vec<usize> = (0..n).map(|k| 0x7410_0200 + k).collect();
            for (k, &id) in ids.iter().enumerate() {
                let va = gpu + k * PAGE;
                let e = Entry { device: 0, va, src: va, in_gpu_view: true, paged: true, tex: Arc::clone(&tex), cap: None, states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false, upload_revision: 0, written_call: 0, placed: false, unmapped: false, generation: 0, known: Default::default(), target: false, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true };
                let (d, _) = TEXTURES.lock().unwrap().insert(id, e);
                adjust_pending(d);
                let fp = paged_fingerprint(va, size, &[], &page_map(va, size, false).unwrap());
                STREAM_RECHECK.lock().unwrap().insert(id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(fp) });
            }
            let checked = || ids.iter().filter(|id| STREAM_RECHECK.lock().unwrap().get(id).is_some_and(|st| st.stage == 1)).count();
            recheck_streamed_unwatched_at(&[], 104, &budget);
            let first = checked();
            recheck_streamed_unwatched_at(&[], 104, &budget);
            let same_frame = checked();
            recheck_streamed_unwatched_at(&[], 105, &budget);
            let second = checked();
            for &id in &ids {
                STREAM_RECHECK.lock().unwrap().remove(&id);
                forget(id);
            }
            drop_paged_views(cpu, gpu, pages);
            assert_eq!((first, same_frame, second), (PAGED_CHECKS_PER_FRAME, PAGED_CHECKS_PER_FRAME, n), "the frame's budget, then the others");
        }
    }

    /// Seeds and rechecks spend the same frame allowance. A deferred seed still queues one
    /// whole upload to catch bytes that arrived after the original upload.
    #[test]
    fn paged_seeds_share_the_frame_budget_and_recover_a_deferred_baseline() {
        use crate::hle::kernelx::mirrors::PAGE;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;

        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            // The software adapter gives the upload entries resource identities. No GPU work is submitted.
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return crate::gpu::recomp::runner::skip_test("no GPU") };
            let Ok(warp) = factory.EnumWarpAdapter::<IDXGIAdapter>() else { return crate::gpu::recomp::runner::skip_test("no GPU") };
            let mut dev: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_11_0, &mut dev).is_err() {
                return crate::gpu::recomp::runner::skip_test("no GPU");
            }
            let dev = dev.unwrap();
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: PAGE as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let resource = || {
                let mut res: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
                res.unwrap()
            };
            let seeded = resource();
            let deferred = resource();
            let check_id = 0x7410_0301usize;
            let (seed_id, deferred_id) = (seeded.as_raw() as usize, deferred.as_raw() as usize);
            let (cpu, gpu, pages, home) = paged_views(239 * PAGE, 3);
            map_pages(gpu, &[[0, 0, 3]], home, 3);
            let (deferred_va, check_va) = (gpu + PAGE, gpu + 2 * PAGE);
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 128, 128, 1, 1, 28, 0x109)).expect("layout"));
            let size = tex.size() as usize;
            assert!((64..=PAGE).contains(&size));
            let register = |id, va| {
                let entry = Entry {
                    device: 0, va, src: va, in_gpu_view: true, paged: true, tex: Arc::clone(&tex), cap: None,
                    states: vec![D3D12_RESOURCE_STATE_COMMON], pending: false, gpu_written: false,
                    upload_revision: 0,
                    written_call: 0, placed: false, unmapped: false, generation: 0, known: Default::default(),
                    target: false, committed_bytes: 0, gpu_writers: Vec::new(), cpu_backed: true,
                };
                let mut table = TEXTURES.lock().unwrap();
                let (delta, _) = table.insert(id, entry);
                adjust_pending(delta);
                table.by_res[&id].generation
            };
            let seed_gen = register(seed_id, gpu);
            let deferred_gen = register(deferred_id, deferred_va);
            register(check_id, check_va);
            let due = |res: &ID3D12Resource, src, generation| Due {
                res: res.clone(), device: 0, src, tex: Arc::clone(&tex), extent: size, states: vec![D3D12_RESOURCE_STATE_COMMON],
                known: Default::default(), whole: true, again: texture_upload::Change::None, target: false, recheck: Vec::new(),
                pages: page_map(src, size, false), selection: UploadSelection { generation, revision: 0 },
            };
            let state = |id| STREAM_RECHECK.lock().unwrap().get(&id).copied().unwrap();
            seed_stream_recheck(&[due(&seeded, gpu, seed_gen.wrapping_add(1))], &[], 102, &budget);
            assert!(!STREAM_RECHECK.lock().unwrap().contains_key(&seed_id), "a stale upload cannot seed the current registration");
            let check_fp = paged_fingerprint(check_va, size, &[], &page_map(check_va, size, false).unwrap());
            STREAM_RECHECK.lock().unwrap().insert(check_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(check_fp) });
            for _ in 0..PAGED_CHECKS_PER_FRAME - 2 {
                assert!(budget.lock().unwrap().take(104));
            }
            seed_stream_recheck(&[due(&seeded, gpu, seed_gen)], &[], 104, &budget);
            assert!(state(seed_id).last_fp.is_some());
            recheck_streamed_unwatched_at(&[], 104, &budget);
            assert_eq!(state(check_id).stage, 1);
            seed_stream_recheck(&[due(&deferred, deferred_va, deferred_gen)], &[], 104, &budget);
            assert_eq!(state(deferred_id), StreamRecheck { base_frame: 104, stage: 0, last_fp: None });

            std::ptr::write_bytes((home + PAGE + size - 64) as *mut u8, 0xA5, 64);
            recheck_streamed_unwatched_at(&[], 107, &budget);
            assert!(!TEXTURES.lock().unwrap().by_res[&deferred_id].pending);
            recheck_streamed_unwatched_at(&[], 108, &budget);
            let recovery = state(deferred_id);
            assert_eq!(recovery.base_frame, 108);
            assert!(recovery.last_fp.is_some());
            {
                let mut table = TEXTURES.lock().unwrap();
                assert!(std::mem::take(&mut table.by_res.get_mut(&deferred_id).unwrap().pending));
                assert!(table.pending_res.remove(&deferred_id));
                PENDING.fetch_sub(1, Ordering::Relaxed);
            }
            while budget.lock().unwrap().take(108) {}
            seed_stream_recheck(&[due(&deferred, deferred_va, deferred_gen)], &[], 108, &budget);
            assert_eq!(state(deferred_id), recovery, "the deferred recovery upload keeps its baseline");
            recheck_streamed_unwatched_at(&[], 112, &budget);
            assert!(!TEXTURES.lock().unwrap().by_res[&deferred_id].pending, "no second recovery without a change");
            assert_eq!(state(deferred_id).stage, 1);

            for id in [seed_id, deferred_id, check_id] {
                forget(id);
            }
            drop_paged_views(cpu, gpu, pages);
        }
    }

    /// A partial upload does not replace the baseline of the last whole upload: an unwatched write
    /// it did not send is still caught at the milestone.
    #[test]
    fn stream_recheck_keeps_the_whole_upload_baseline_over_partial_uploads() {
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            // (software adapter only: the resource only gives the Due its key)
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
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 0x1_0000,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
            let res = res.unwrap();
            let res_id = res.as_raw() as usize;

            let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
            let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
            let size = tex.size() as usize;
            let mut backing = vec![0u8; size];
            let va = backing.as_ptr() as usize;
            let entry = Entry {
                device: 0,
                va,
                src: va,
                in_gpu_view: false,
                paged: false,
                tex: Arc::clone(&tex),
                cap: None,
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                pending: false,
                gpu_written: false,
                upload_revision: 0,
                written_call: 0,
                placed: false,
                unmapped: false,
                generation: 0,
                known: Default::default(),
                target: false,
                committed_bytes: 0,
                gpu_writers: Vec::new(),
                cpu_backed: true,
            };
            let generation = {
                let mut t = TEXTURES.lock().unwrap();
                let (d, _) = t.insert(res_id, entry);
                adjust_pending(d);
                t.by_res[&res_id].generation
            };
            let due = |whole: bool| Due {
                res: res.clone(),
                device: 0,
                src: va,
                tex: Arc::clone(&tex),
                extent: size,
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                known: Default::default(),
                whole,
                again: texture_upload::Change::None,
                recheck: Vec::new(),
                target: false,
                pages: None,
                selection: UploadSelection { generation, revision: 0 },
            };

            // The whole upload at frame 0 sets the baseline.
            seed_stream_recheck(&[due(true)], &[], 0, &budget);
            let fp0 = sample_fingerprint(va, size);
            assert_eq!(STREAM_RECHECK.lock().unwrap().get(&res_id).copied(), Some(StreamRecheck { base_frame: 0, stage: 0, last_fp: Some(fp0) }));

            // An unwatched page is written, then a partial upload (of other pages) runs at frame 2.
            backing[size - 16] = 0xCD;
            seed_stream_recheck(&[due(false)], &[], 2, &budget);
            assert_eq!(
                STREAM_RECHECK.lock().unwrap().get(&res_id).copied(),
                Some(StreamRecheck { base_frame: 0, stage: 0, last_fp: Some(fp0) }),
                "a partial upload must not replace the baseline or move the schedule"
            );

            // At frame 6 milestone 0 is due from either base frame, and it finds what the GPU does
            // not hold yet.
            recheck_streamed_unwatched_at(&[], 6, &budget);
            {
                let mut t = TEXTURES.lock().unwrap();
                let e = t.by_res.get_mut(&res_id).unwrap();
                assert!(e.pending, "the unwatched write the partial upload did not send must queue the texture");
                e.pending = false;
                PENDING.fetch_sub(1, Ordering::Relaxed);
            }

            forget(res_id);
        }
    }

    /// A partial upload of a texture whose recheck entry has retired makes an entry without a
    /// baseline: its first milestone queues a whole upload, which sets the baseline.
    #[test]
    fn stream_recheck_partial_upload_without_an_entry_queues_a_whole_upload() {
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        unsafe {
            // (software adapter only: the resource only gives the Due its key)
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
            let hp = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let rd = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 0x1_0000,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut res: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COMMON, None, &mut res).unwrap();
            let res = res.unwrap();
            let res_id = res.as_raw() as usize;

            let desc = console_desc(3, 256, 256, 1, 1, 28, 0x109); // 256 KiB RGBA8
            let tex = Arc::new(xg::Texture::new(&desc).expect("layout"));
            let size = tex.size() as usize;
            let mut backing = vec![0u8; size];
            let va = backing.as_ptr() as usize;
            let entry = Entry {
                device: 0,
                va,
                src: va,
                in_gpu_view: false,
                paged: false,
                tex: Arc::clone(&tex),
                cap: None,
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                pending: false,
                gpu_written: false,
                upload_revision: 0,
                written_call: 0,
                placed: false,
                unmapped: false,
                generation: 0,
                known: Default::default(),
                target: false,
                committed_bytes: 0,
                gpu_writers: Vec::new(),
                cpu_backed: true,
            };
            let generation = {
                let mut t = TEXTURES.lock().unwrap();
                let (d, _) = t.insert(res_id, entry);
                adjust_pending(d);
                t.by_res[&res_id].generation
            };
            let due = |whole: bool| Due {
                res: res.clone(),
                device: 0,
                src: va,
                tex: Arc::clone(&tex),
                extent: size,
                states: vec![D3D12_RESOURCE_STATE_COMMON],
                known: Default::default(),
                whole,
                again: texture_upload::Change::None,
                recheck: Vec::new(),
                target: false,
                pages: None,
                selection: UploadSelection { generation, revision: 0 },
            };
            let pending = || TEXTURES.lock().unwrap().by_res.get(&res_id).unwrap().pending;
            let entry = || STREAM_RECHECK.lock().unwrap().get(&res_id).copied();

            // A whole upload at frame 0, then every milestone finds nothing new and the entry retires.
            seed_stream_recheck(&[due(true)], &[], 0, &budget);
            for f in [4, 16, 56, 176, 576] {
                recheck_streamed_unwatched_at(&[], f, &budget);
                assert!(!pending(), "unchanged texture must not re-queue at frame {f}");
            }
            assert_eq!(entry(), None, "entry must retire after final 400-frame milestone");

            // An unwatched page is written, a partial upload (of other pages) runs at frame 600, and
            // another unwatched page is written after it.
            backing[16] = 0x11;
            seed_stream_recheck(&[due(false)], &[], 600, &budget);
            assert_eq!(entry(), Some(StreamRecheck { base_frame: 600, stage: 0, last_fp: None }), "a partial upload without an entry makes one without a baseline");
            backing[size - 16] = 0x22;
            // A later partial upload leaves that entry as it is.
            seed_stream_recheck(&[due(false)], &[], 602, &budget);
            assert_eq!(entry(), Some(StreamRecheck { base_frame: 600, stage: 0, last_fp: None }), "a partial upload must not touch an existing entry");

            recheck_streamed_unwatched_at(&[], 603, &budget);
            assert!(!pending(), "nothing is checked before the first milestone");
            recheck_streamed_unwatched_at(&[], 604, &budget);
            {
                let mut t = TEXTURES.lock().unwrap();
                let e = t.by_res.get_mut(&res_id).unwrap();
                assert!(e.pending, "the first milestone of an entry without a baseline must queue the texture");
                e.pending = false;
                PENDING.fetch_sub(1, Ordering::Relaxed);
            }

            // The whole upload that follows sets the baseline: with no further write, the next
            // milestone queues nothing.
            seed_stream_recheck(&[due(true)], &[], 605, &budget);
            let fp = sample_fingerprint(va, size);
            assert_eq!(entry(), Some(StreamRecheck { base_frame: 605, stage: 0, last_fp: Some(fp) }));
            recheck_streamed_unwatched_at(&[], 609, &budget);
            assert!(!pending(), "after the whole upload an unchanged texture must not re-queue");
            assert_eq!(entry(), Some(StreamRecheck { base_frame: 605, stage: 1, last_fp: Some(fp) }));

            forget(res_id);
        }
    }

    /// Real GPU, `vram::level_pages` (`XCL_TEXTURE_LEVEL_PAGES=1`): a sampled texture placed on the
    /// shared pages gets the pages of a level when an upload has texels for it. Its memory has
    /// every level but the largest at first, as a title streams a texture: no page before the
    /// first upload, then pages for those levels only and their texels right, zeros where there
    /// are none. With memory under the largest level too, a texture placed there again (as a
    /// title does) takes that level's pages - the others are shared - and holds all of it. A
    /// texture the GPU writes gets the pages of all its levels. When the title takes the memory
    /// from under the largest level again, that level gives its pages back at the next upload
    /// (the other texture on them keeps them), and gets them again with its texels. A small level
    /// that shares its pages with levels that keep texels clears with the next upload.
    #[test]
    fn a_placed_texture_gets_the_pages_of_a_level_with_its_texels() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const NAME: &str = "a_placed_texture_gets_the_pages_of_a_level_with_its_texels";
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return println!("SKIPPED {NAME}: software adapter");
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return println!("SKIPPED {NAME}: tiled tier < 2");
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            // 1024x1024 RGBA8, 11 levels, 64 KiB blocks: 5.4 MiB on the console
            let d = console_desc(3, 1024, 1024, 1, 11, 28, 0x109);
            let place_tex = |va: usize| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                ID3D12Resource::from_raw(p)
            };
            let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
                let rd = r.GetDesc();
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
                dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
                let mut rb: Option<ID3D12Resource> = None;
                let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
                let rb = rb.unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.Close().unwrap();
                own_work(|| {
                    super::super::vram::before_execute(&queue);
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    texture::wait(&dev, &queue).unwrap();
                });
                let mut p = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).unwrap();
                let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
                for y in 0..rows as usize {
                    out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
                }
                rb.Unmap(0, None);
                out
            };
            let tex = xg::Texture::new(&d).unwrap();
            let surface = tex.texels().unwrap();
            let (size, chain) = (tex.size() as usize, &surface.chain);
            // the whole texture as the title will have it (no byte of a level zero), and what its
            // levels then hold
            let mut whole = vec![0u8; size];
            for (m, l) in chain.levels.iter().enumerate() {
                let pat: Vec<u8> = (0..l.width * l.height * surface.bpe as usize).map(|k| 1 + ((m * 7 + k * 13) % 251) as u8).collect();
                chain.tile_level(&mut whole[..chain.slice_bytes], m, 0, &pat);
            }
            let want = subresources(whole.as_ptr() as usize, &tex);
            assert_eq!(want.len(), 11);
            // its place in the title's memory: everything below mip 0 is there (the levels follow
            // each other from the smallest to mip 0, `tiling::Chain`)
            let at = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(at, 0);
            let top = chain.levels[0].offset;
            assert!(top > 0 && top % 0x1000 == 0 && top < size, "mip 0 is the last part of the slice: from {top:#x} of {size:#x}");
            assert!(!VirtualAlloc(at as *const c_void, top, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::copy_nonoverlapping(whole.as_ptr(), at as *mut u8, top);

            super::super::vram::LEVEL_PAGES_FOR_TEST.store(true, Ordering::Relaxed);
            let dev_key = dev.as_raw() as usize;
            let dev_pages = || super::super::vram::page_bytes_for(dev_key).0;
            let p0 = dev_pages();
            let small = place_tex(at);
            super::super::vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::Relaxed);
            if !super::super::vram::has_lazy_levels(small.as_raw() as usize) {
                // (not reserved, or a tiling that does not add up: it has its pages as before)
                drop(small);
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
                return println!("SKIPPED {NAME}: this adapter's texture was not placed with lazy levels");
            }
            super::super::vram::LEVEL_PAGES_FOR_TEST.store(true, Ordering::Relaxed);
            assert_eq!(dev_pages(), p0, "no pages before the first upload");
            // the tiles of mip 0 and of all of it, as this driver lays them out
            let (mut all, mut n, mut mip0) = (0u32, 1u32, D3D12_SUBRESOURCE_TILING::default());
            dev.GetResourceTiling(&small, Some(&mut all), None, None, Some(&mut n), 0, &mut mip0);
            let top_tiles = mip0.WidthInTiles * mip0.HeightInTiles as u32 * mip0.DepthInTiles as u32;
            assert!(n == 1 && top_tiles > 0 && top_tiles < all, "mip 0 has tiles of its own: {top_tiles} of {all}");
            refresh(queue.as_raw());
            assert_eq!(dev_pages() - p0, ((all - top_tiles) as usize) << 16, "pages for the levels with texels, none for mip 0");
            for sub in 1..11u32 {
                assert!(read_sub(&small, sub) == want[sub as usize].data, "level {sub} after the first upload");
            }
            assert!(read_sub(&small, 0).iter().all(|&b| b == 0), "a level without pages reads as zeros");
            // (what its upload read is not kept: mip 0 may have been written while it was read)
            assert!(super::super::vram::has_unmapped_levels(small.as_raw() as usize));
            // the title maps memory under mip 0 and fills it
            assert!(!VirtualAlloc((at + top) as *const c_void, size - top, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::copy_nonoverlapping(whole.as_ptr().add(top), (at + top) as *mut u8, size - top);
            let full = place_tex(at);
            refresh(queue.as_raw());
            assert_eq!(dev_pages() - p0, (all as usize) << 16, "mip 0's pages come with its texels; the other levels' are shared");
            assert!(!super::super::vram::has_unmapped_levels(full.as_raw() as usize));
            for sub in 0..11u32 {
                assert!(read_sub(&full, sub) == want[sub as usize].data, "level {sub} once all of it is there");
            }
            // what the GPU writes needs pages under all of the texture: the first one's mip 0 gets
            // the pages of its address, which hold what the second one's upload put there
            let write = capture_gpu_write(small.as_raw() as usize, ALL).unwrap();
            publish_gpu_writes(WriterQueueId { raw: queue.as_raw() as usize, generation: 1 }, &[write]);
            assert_eq!(dev_pages() - p0, (all as usize) << 16, "the same pages");
            assert!(read_sub(&small, 0) == want[0].data, "a GPU-written texture has pages under all its levels");
            // the title takes the memory from under mip 0 again (a streamed level it let go): the
            // second texture's next upload finds mip 0 all zeros, and mip 0 gives back its pages;
            // the first one, on the same pages, keeps them
            let full_key = full.as_raw() as usize;
            assert_eq!(super::super::vram::mapped_level_tiles(full_key), Some(all as u64));
            assert_ne!(VirtualFree((at + top) as *mut c_void, size - top, MEM_DECOMMIT), 0);
            // (kernelx tells of the unmap: the next submit uploads the texture over it, whose look
            // at its levels gives the pages back - `XCL_TEXTURE_UNMAP_RELOOK`)
            note_unmapped(at + top, size - top);
            take_unmapped();
            // (`XCL_TEXTURE_UNMAP_PARTS`: only its unmapped bytes, through `AGAIN`; =0: all of it)
            let pending = TEXTURES.lock().unwrap().by_res.get(&full_key).is_some_and(|e| e.pending);
            if unmap_parts() {
                assert!(!pending && AGAIN.lock().unwrap().contains(&full_key), "the unmapped bytes of the texture over them go up again");
            } else {
                assert!(pending, "the texture over the unmapped memory goes up again");
            }
            refresh(queue.as_raw());
            assert_eq!(super::super::vram::mapped_level_tiles(full_key), Some((all - top_tiles) as u64), "mip 0 gave its pages back at the submit");
            assert!(map_levels_with_texels(&full, &subresources(at, &tex)).is_empty(), "no level got pages");
            assert_eq!(super::super::vram::mapped_level_tiles(full_key), Some((all - top_tiles) as u64), "mip 0 gave its pages back");
            assert!(super::super::vram::has_unmapped_levels(full_key));
            assert!(read_sub(&full, 0).iter().all(|&b| b == 0), "a level that gave its pages back reads as zeros");
            for sub in 1..11u32 {
                assert!(read_sub(&full, sub) == want[sub as usize].data, "level {sub} keeps its pages and texels");
            }
            assert!(read_sub(&small, 0) == want[0].data, "the other texture on those pages keeps them");
            // mip 0's texels come back: its pages too, the ones the other texture holds
            assert!(!VirtualAlloc((at + top) as *const c_void, size - top, MEM_COMMIT, PAGE_READWRITE).is_null());
            std::ptr::copy_nonoverlapping(whole.as_ptr().add(top), (at + top) as *mut u8, size - top);
            assert_eq!(map_levels_with_texels(&full, &subresources(at, &tex)), vec![0], "mip 0 got its pages again");
            assert_eq!(super::super::vram::mapped_level_tiles(full_key), Some(all as u64));
            assert!(read_sub(&full, 0) == want[0].data, "mip 0 on the pages the other texture kept");
            // a small level whose pages hold levels that keep texels: zeros there clear it at the
            // next upload, and its neighbours keep their texels
            let cpu = std::slice::from_raw_parts_mut(at as *mut u8, chain.slice_bytes);
            chain.tile_level(cpu, 10, 0, &vec![0u8; want[10].data.len()]);
            // The synthetic allocation here is not write-watched. Queue the normal batch update.
            {
                let mut t = TEXTURES.lock().unwrap();
                let key = full.as_raw() as usize;
                let e = t.by_res.get_mut(&key).unwrap();
                assert!(!e.pending, "the preceding refresh uploaded this texture");
                e.pending = true;
                t.pending_res.insert(key);
                adjust_pending(1);
            }
            refresh(queue.as_raw());
            assert!(read_sub(&full, 10).iter().all(|&b| b == 0), "a small level sharing the zero span was cleared");
            assert!(read_sub(&full, 0) == want[0].data, "mip 0 kept its texels");
            assert!(read_sub(&full, 1) == want[1].data, "a nonzero mip kept its texels");
            assert!(read_sub(&full, 9) == want[9].data, "the small level's neighbour kept its texels");
            super::super::vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::Relaxed);
            drop((small, full));
            VirtualFree(at as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Real GPU, `vram::level_pages`: a GPU write into one level of a texture with lazy levels gives
    /// pages only to that level's group (`vram::map_levels_for_write`), and the other groups it
    /// leaves without pages are counted. A write into all subresources, into a plane past the
    /// levels, or with `XCL_GPU_WRITE_LEVELS=all` gives all its groups pages, as before.
    #[test]
    fn a_gpu_write_gives_pages_only_to_the_level_group_it_writes() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const NAME: &str = "a_gpu_write_gives_pages_only_to_the_level_group_it_writes";
        const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return println!("SKIPPED {NAME}: software adapter");
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return println!("SKIPPED {NAME}: tiled tier < 2");
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            // 1024x1024 RGBA8, 11 levels, 64 KiB blocks, over memory that is only reserved: no
            // level has texels, so none gets pages from an upload
            let d = console_desc(3, 1024, 1024, 1, 11, 28, 0x109);
            let size = xg::Texture::new(&d).unwrap().size() as usize;
            let mut reserved = Vec::new();
            let mut place_tex = || -> ID3D12Resource {
                let va = VirtualAlloc(std::ptr::null(), size.next_multiple_of(0x1_0000), MEM_RESERVE, PAGE_READWRITE) as usize;
                assert_ne!(va, 0);
                reserved.push(va);
                let mut p = std::ptr::null_mut();
                let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                ID3D12Resource::from_raw(p)
            };
            let mapped = |r: &ID3D12Resource| super::super::vram::mapped_level_tiles(r.as_raw() as usize);
            let skipped = |r: &ID3D12Resource| super::super::vram::write_skipped_level_tiles(r.as_raw() as usize);

            super::super::vram::LEVEL_PAGES_FOR_TEST.store(true, Ordering::Relaxed);
            let one = place_tex();
            if !super::super::vram::has_lazy_levels(one.as_raw() as usize) {
                super::super::vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::Relaxed);
                drop(one);
                reserved.iter().for_each(|&va| _ = VirtualFree(va as *mut c_void, 0, MEM_RELEASE));
                return println!("SKIPPED {NAME}: this adapter's texture was not placed with lazy levels");
            }
            // level 3 (128x128, 64 KiB) has tiles of its own on this driver, or nothing to test
            let (mut all, mut n, mut packed, mut level3) = (0u32, 1u32, D3D12_PACKED_MIP_INFO::default(), D3D12_SUBRESOURCE_TILING::default());
            dev.GetResourceTiling(&one, Some(&mut all), Some(&mut packed), None, Some(&mut n), 3, &mut level3);
            let level3_tiles = level3.WidthInTiles * level3.HeightInTiles as u32 * level3.DepthInTiles as u32;
            if packed.NumStandardMips <= 3 || level3_tiles == 0 {
                super::super::vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::Relaxed);
                drop(one);
                reserved.iter().for_each(|&va| _ = VirtualFree(va as *mut c_void, 0, MEM_RELEASE));
                return println!("SKIPPED {NAME}: level 3 is in the packed levels on this adapter");
            }
            assert_eq!(mapped(&one), Some(0), "no pages before a write or texels");

            // a copy into level 3: only its group gets pages, the others are counted as left out
            let _ = capture_gpu_write(one.as_raw() as usize, 3);
            assert_eq!(mapped(&one), Some(level3_tiles as u64), "only the written level's group has pages");
            assert_eq!(skipped(&one), Some((all - level3_tiles) as u64), "the groups the write left out are counted");
            // a copy into all of it (CopyResource): every group, and nothing left out any more
            let _ = capture_gpu_write(one.as_raw() as usize, ALL);
            assert_eq!(mapped(&one), Some(all as u64), "a write into all subresources gives all groups pages");
            assert_eq!(skipped(&one), Some(0));

            // a subresource past the levels (a plane above the first): all of it
            let plane = place_tex();
            assert_eq!(mapped(&plane), Some(0));
            let _ = capture_gpu_write(plane.as_raw() as usize, 11);
            assert_eq!(mapped(&plane), Some(all as u64), "a write past the levels gives all groups pages");
            assert_eq!(skipped(&plane), Some(0));

            // XCL_GPU_WRITE_LEVELS=all: a write into one level gives all groups pages, as before
            let old = place_tex();
            super::super::vram::GPU_WRITE_LEVELS_ALL_FOR_TEST.store(true, Ordering::Relaxed);
            let _ = capture_gpu_write(old.as_raw() as usize, 3);
            super::super::vram::GPU_WRITE_LEVELS_ALL_FOR_TEST.store(false, Ordering::Relaxed);
            assert_eq!(mapped(&old), Some(all as u64), "XCL_GPU_WRITE_LEVELS=all maps every group");
            assert_eq!(skipped(&old), Some(0));

            super::super::vram::LEVEL_PAGES_FOR_TEST.store(false, Ordering::Relaxed);
            drop((one, plane, old));
            reserved.iter().for_each(|&va| _ = VirtualFree(va as *mut c_void, 0, MEM_RELEASE));
        }
    }

    /// `read_committed` copies committed pages and leaves uncommitted gaps zeroed, including
    /// unaligned start/end offsets.
    #[test]
    fn read_committed_copies_committed_pages_and_zeroes_gaps() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(VirtualAlloc(base as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            assert_ne!(VirtualAlloc((base + 2 * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            std::ptr::write_bytes(base as *mut u8, 0x3A, PAGE);
            std::ptr::write_bytes((base + 2 * PAGE) as *mut u8, 0x7C, PAGE);

            let start = base + 0x0B00;
            let len = 2 * PAGE + 0x0500;
            let got = read_committed(start, len);
            assert_eq!(got.len(), len);
            assert!(got[..PAGE - 0x0B00].iter().all(|&b| b == 0x3A));
            assert!(got[PAGE - 0x0B00..2 * PAGE - 0x0B00].iter().all(|&b| b == 0));
            assert!(got[2 * PAGE - 0x0B00..].iter().all(|&b| b == 0x7C));

            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Which levels have texels, decided from their raw bytes (`level_texels_by`), is what
    /// detiling them decides, for tiled and linear layouts: a level's texels come from its own
    /// bytes only (the levels in the mip tail from the shared block), and any byte of them shows.
    #[test]
    fn raw_level_texels_match_detiled_levels() {
        for k in [(3u32, 200u64, 72u32, 5u16, 28u32, 0x105u32), (3, 256, 256, 9, 98, 0x10A), (3, 1030, 516, 8, 71, 0x109), (3, 512, 300, 10, 10, 0x11B), (3, 2048, 1024, 12, 98, 0x11B), (3, 4, 4, 1, 28, 0x105), (3, 777, 555, 1, 61, 1)] {
            let tex = xg::Texture::new(&console_desc(k.0, k.1, k.2, 1, k.3, k.4, k.5)).unwrap();
            let c = &tex.texels().unwrap().chain;
            for j in 0..c.levels.len() {
                for fill in [0xA5u8, 0] {
                    let mut mem = vec![0u8; c.slice_bytes];
                    let r = c.level_bytes(j);
                    // all of level j's bytes, or one at its end
                    match fill {
                        0 => mem[r.end - 1] = 1,
                        v => mem[r.clone()].fill(v),
                    }
                    let raw: Vec<u32> = level_texels_by(c, None, |r| !all_zero(&mem[r])).into_iter().filter(|l| l.1).map(|l| l.0).collect();
                    let detiled: Vec<u32> = (0..c.levels.len()).filter(|&i| !all_zero(&c.detile_level(&mem, i, 0))).map(|i| i as u32).collect();
                    if fill != 0 {
                        assert_eq!(raw, detiled, "{k:x?}, level {j} filled");
                    } else {
                        // (a byte of padding has no texel: raw says more, never less)
                        assert!(detiled.iter().all(|l| raw.contains(l)), "{k:x?}, last byte of level {j}: {raw:?} {detiled:?}");
                    }
                }
            }
        }
    }

    /// Only the levels whose bytes the parts meet are looked at, the mip tail once.
    #[test]
    fn level_texels_look_at_the_levels_parts_meet() {
        let tex = xg::Texture::new(&console_desc(3, 2048, 1024, 1, 12, 98, 0x11B)).unwrap();
        let c = &tex.texels().unwrap().chain;
        let (n, first_tail) = (c.levels.len() as u32, c.first_tail() as u32);
        assert!(first_tail > 2 && first_tail < n);
        let looked = |parts: Option<&[(usize, usize)]>| {
            let mut asked = 0;
            let levels: Vec<u32> = level_texels_by(c, parts, |_| {
                asked += 1;
                true
            })
            .into_iter()
            .map(|l| l.0)
            .collect();
            (levels, asked)
        };
        assert_eq!(looked(None), ((0..n).collect(), first_tail + 1));
        assert_eq!(looked(Some(&[])), (vec![], 0));
        let l0 = c.level_bytes(0);
        assert_eq!(looked(Some(&[(l0.start, l0.start + 1)])).0, vec![0]);
        assert_eq!(looked(Some(&[(l0.end - 1, l0.end + 4096)])).0, vec![0]);
        assert_eq!(looked(Some(&[(0, 1)])), ((first_tail..n).collect(), 1));
        let l2 = c.level_bytes(2);
        assert_eq!(looked(Some(&[(l2.end - 1, l2.end + 1)])).0, vec![1, 2]);
        assert_eq!(looked(Some(&[(0, 1), (l2.start, l2.start + 1)])), ([2].into_iter().chain(first_tail..n).collect(), 2));
    }

    /// Reads through a texture's `CommitMap` give what `read_committed` gives, piece by piece: the
    /// regions are asked once, at the first refused read, and a texture all in committed memory
    /// never asks.
    #[test]
    fn commit_map_reads_match_read_committed() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 5 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            for (k, v) in [(0usize, 0x11u8), (1, 0x22), (3, 0x44)] {
                assert_ne!(VirtualAlloc((base + k * PAGE) as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
                std::ptr::write_bytes((base + k * PAGE) as *mut u8, v, PAGE);
            }
            // all committed: the read that always was
            let whole = CommitMap::new(base + 0x100, 2 * PAGE - 0x200).unwrap();
            let mut out = vec![0u8; PAGE];
            read_committed_in(base + 0x100, &mut out, Some(&whole));
            assert_eq!(out, read_committed(base + 0x100, PAGE));
            if !crate::util::under_wine() {
                assert!(whole.runs.get().is_none(), "no region was asked about");
            }
            // with holes: one walk, its runs joined
            let (at, len) = (base + 0x0B00, 5 * PAGE - 0x1600);
            let map = CommitMap::new(at, len).unwrap();
            for (from, n) in [(0usize, 0x8000usize), (0x8000, PAGE), (PAGE + 0x8000, PAGE), (2 * PAGE + 0x8000, PAGE + 0x1234), (0, len)] {
                let mut out = vec![0xEEu8; n];
                read_committed_in(at + from, &mut out, Some(&map));
                assert_eq!(out, read_committed(at + from, n), "{from:#x} + {n:#x}");
            }
            assert_eq!(map.runs.get().unwrap(), &vec![(at, base + 2 * PAGE), (base + 3 * PAGE, base + 4 * PAGE)]);
            // (a read outside the texture does not go by its map)
            let mut out = vec![0u8; PAGE];
            read_committed_in(base, &mut out, Some(&map));
            assert!(out.iter().all(|&b| b == 0x11));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// `read_committed` must not fault with 0xC0000005 when another thread concurrently
    /// decommits/recommits pages between `VirtualQuery` and the copy, and surrounding committed
    /// pages must remain intact.
    #[test]
    fn read_committed_tolerates_concurrent_decommit() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        const PAGES: usize = 16;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(VirtualAlloc(base as *const c_void, PAGES * PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            // Keep first and last 64 KiB pages permanently committed with known sentinels; race the middle.
            std::ptr::write_bytes(base as *mut u8, 0x5A, PAGE);
            std::ptr::write_bytes((base + (PAGES - 1) * PAGE) as *mut u8, 0xA5, PAGE);

            let stop = Arc::new(AtomicBool::new(false));
            let stop_w = Arc::clone(&stop);
            let mutator = std::thread::spawn(move || {
                let mut i = 0usize;
                while !stop_w.load(Ordering::Relaxed) {
                    let slot = 1 + (i % (PAGES - 2));
                    let p = (base + slot * PAGE) as *const c_void;
                    let _ = VirtualFree(p as *mut c_void, PAGE, MEM_DECOMMIT);
                    let q = VirtualAlloc(p, PAGE, MEM_COMMIT, PAGE_READWRITE);
                    if !q.is_null() {
                        std::ptr::write_bytes(q as *mut u8, 0x3C, 4096);
                    }
                    i = i.wrapping_add(1);
                }
            });

            // Unaligned start/end across the racing region (mirrors the streaming pool layout).
            let off = 0x0B00;
            let len = (PAGES - 1) * PAGE + 0x0500;
            for _ in 0..400 {
                let out = read_committed(base + off, len);
                assert_eq!(out.len(), len);
                assert!(out[..PAGE - off].iter().all(|&b| b == 0x5A));
                assert!(out[len - (off + 0x0500)..].iter().all(|&b| b == 0xA5));
            }

            stop.store(true, Ordering::Relaxed);
            mutator.join().unwrap();
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn batch_fits_caps_items_bytes_and_device() {
        // Empty batch always accepts its first upload, even when larger than BATCH_BYTES.
        assert!(batch_fits(0, 0, 0, 1, BATCH_BYTES + 4096));
        // Once an oversized texture is in the batch, the next upload starts a new batch.
        assert!(!batch_fits(1, BATCH_BYTES + 4096, 1, 1, 4096));

        // Many tiny textures split at BATCH_ITEMS even when well below BATCH_BYTES.
        assert!(batch_fits(BATCH_ITEMS - 1, (BATCH_ITEMS - 1) * 4096, 1, 1, 4096));
        assert!(!batch_fits(BATCH_ITEMS, BATCH_ITEMS * 4096, 1, 1, 4096));

        // Byte cap accepts exact BATCH_BYTES, splits past it, and does not overflow.
        assert!(batch_fits(1, BATCH_BYTES - 4096, 1, 1, 4096));
        assert!(!batch_fits(1, BATCH_BYTES - 4096, 1, 1, 4097));
        assert!(!batch_fits(1, usize::MAX - 10, 1, 1, 100));

        // Different device always starts a new batch.
        assert!(!batch_fits(1, 4096, 1, 2, 4096));
    }

    /// Hashing the title's bytes must not fault with 0xC0000005 when another thread decommits
    /// and commits pages of them meanwhile (memory outside the coherent window is not read in
    /// place).
    #[test]
    fn title_bytes_survive_concurrent_decommit() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = 0x10000;
        const PAGES: usize = 16;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            assert_ne!(VirtualAlloc(base as *const c_void, PAGES * PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            let stop = Arc::new(AtomicBool::new(false));
            let stop_w = Arc::clone(&stop);
            // decommits made while the hashing ran (none: the test would prove nothing)
            let decommits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let decommits_w = Arc::clone(&decommits);
            // each 4 KiB of the title's bytes holds its own number: a read sees it, or zeros where
            // a page was decommitted (a recommitted page reads as zeros; a page decommitted while
            // it was copied, its number then zeros)
            let tag = |k: usize| 1 + (k % 255) as u8;
            for k in 0..PAGES * PAGE / 4096 {
                std::ptr::write_bytes((base + k * 4096) as *mut u8, tag(k), 4096);
            }
            let mutator = std::thread::spawn(move || {
                let mut i = 0usize;
                while !stop_w.load(Ordering::Relaxed) {
                    let p = (base + (1 + i % (PAGES - 2)) * PAGE) as *mut c_void;
                    let freed = VirtualFree(p, PAGE, MEM_DECOMMIT) != 0;
                    decommits_w.fetch_add(1, Ordering::Relaxed);
                    assert!(freed, "decommit");
                    assert!(!VirtualAlloc(p, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null(), "recommit");
                    i = i.wrapping_add(1);
                }
            });
            // (the mutator is running before the first hash)
            while decommits.load(Ordering::Relaxed) == 0 && !mutator.is_finished() {
                std::thread::yield_now();
            }
            let before = decommits.load(Ordering::Relaxed);
            for _ in 0..2000 {
                let ok = with_title_bytes(base, PAGES * PAGE, |b| {
                    std::hint::black_box(texture_upload::content_hash(b));
                    b.chunks(4096).enumerate().all(|(k, c)| {
                        let n = c.iter().position(|&x| x != tag(k)).unwrap_or(c.len());
                        c[n..].iter().all(|&x| x == 0)
                    })
                });
                if !ok {
                    stop.store(true, Ordering::Relaxed);
                    let _ = mutator.join();
                    panic!("a read returned bytes that were neither the title's nor zeros");
                }
            }
            let during = decommits.load(Ordering::Relaxed) - before;
            stop.store(true, Ordering::Relaxed);
            mutator.join().unwrap();
            assert!(during > 0, "no page was decommitted while the bytes were hashed");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A guard or no-access page in the title's bytes reads as zeros, and the guard stays (a
    /// title's guard page is its own: reading must not use it up).
    #[test]
    fn title_bytes_leave_guard_pages_alone() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            std::ptr::write_bytes(base as *mut u8, 0x77, 3 << 12);
            let mut old = 0;
            assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_NOACCESS, &mut old), 0);
            with_title_bytes(base, 3 << 12, |b| {
                assert!(b[..1 << 12].iter().all(|&x| x == 0x77));
                assert!(b[1 << 12..].iter().all(|&x| x == 0), "guard and no-access pages read as zeros");
            });
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery((base + (1 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
            assert_ne!(m.Protect & PAGE_GUARD, 0, "the guard page is still a guard page");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn changed_runs_merge_neighbouring_pages() {
        // (half a page in: the first and last pages are cut to the slices)
        let at = 0x10_0800;
        let old = vec![0u8; 5 << 12];
        let mut new = old.clone();
        for i in [10, 0x800 + 5, 0x2800 + 7, (5 << 12) - 1] { new[i] = 1; }
        assert_eq!(changed_page_runs(at, &old, &new), vec![(0, 0x1800), (0x2800, 0x3800), (0x4800, 0x5000)]);
        assert!(changed_page_runs(at, &old, &old).is_empty());
    }

    #[test]
    fn download_writes_leave_guard_pages_alone() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 << 12, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            std::ptr::write_bytes(base as *mut u8, 0x11, 3 << 12);
            let mut old = 0;
            assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
            let before = vec![0x11u8; 3 << 12];
            let mut after = before.clone();
            after[(1 << 12) + 3] = 0x22;
            assert!(!write_changed_pages(base, &before, &after), "a changed guard page refuses the download");
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery((base + (1 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
            assert_ne!(m.Protect & PAGE_GUARD, 0, "the guard page is still a guard page");
            // (pages either side of it, two runs: written, the guard still in place)
            let mut after = before.clone();
            after[5] = 0x33;
            after[(2 << 12) + 5] = 0x44;
            assert!(write_changed_pages(base, &before, &after));
            assert_eq!(*(base as *const u8).add(5), 0x33);
            assert_eq!(*(base as *const u8).add((2 << 12) + 5), 0x44);
            VirtualQuery((base + (1 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
            assert_ne!(m.Protect & PAGE_GUARD, 0, "the guard page is still a guard page");
            assert_eq!(m.State, MEM_COMMIT);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn download_writes_refuse_read_only_pages() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READONLY, PAGE_READWRITE};
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 2 << 12, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            std::ptr::write_bytes(base as *mut u8, 0x11, 2 << 12);
            let mut old = 0;
            assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READONLY, &mut old), 0);
            let before = vec![0x11u8; 2 << 12];
            let mut after = before.clone();
            after[(1 << 12) + 9] = 0x22;
            assert!(!write_changed_pages(base, &before, &after), "a changed read-only page refuses the download");
            assert!(std::slice::from_raw_parts((base + (1 << 12)) as *const u8, 1 << 12).iter().all(|&x| x == 0x11), "the read-only page is unchanged");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Unmapped ranges a withdrawal looks in are sorted and joined where they overlap or touch,
    /// never across a gap.
    #[test]
    fn unmapped_ranges_join_where_they_touch() {
        assert_eq!(join_ranges(vec![(30, 40), (0, 10), (10, 20), (35, 50)]), [(0, 20), (30, 50)]);
        assert_eq!(join_ranges(vec![(0, 10), (11, 20)]), [(0, 10), (11, 20)]);
        assert!(join_ranges(Vec::new()).is_empty());
    }

    /// `XCL_TEXTURE_UNMAP_PARTS`: a texture sends up the bytes of it the title unmapped, as offsets
    /// into it, clipped to it, sorted and joined; nothing for ranges beside it.
    #[test]
    fn unmapped_parts_are_the_texture_bytes_in_the_ranges() {
        let (src, size) = (0x10_0000usize, 0x4_0000usize);
        // (one before it reaching into it, one inside, one past its end, one beside it)
        let ranges = [(0x10_3000, 0x10_5000), (0x0F_0000, 0x10_1000), (0x13_8000, 0x15_0000), (0x20_0000, 0x21_0000), (0x10_4000, 0x10_6000)];
        assert_eq!(unmapped_parts(src, size, &join_ranges(ranges.to_vec())), [(0, 0x1000), (0x3000, 0x6000), (0x3_8000, 0x4_0000)]);
        assert!(unmapped_parts(src, size, &[(0, src), (src + size, src + 2 * size)]).is_empty(), "touching is not inside");
        assert_eq!(unmapped_parts(src, size, &[(0, usize::MAX)]), [(0, size)], "all of it");
        // (many ranges before and after it: only those over it count)
        let many: Vec<(usize, usize)> = (0..2048usize).map(|k| (k * 0x2000, k * 0x2000 + 0x1000)).collect();
        assert_eq!(unmapped_parts(src, size, &join_ranges(many)), (0..0x20).map(|k| (k * 0x2000, k * 0x2000 + 0x1000)).collect::<Vec<_>>());
    }

    #[test]
    fn unmapped_ranges_join_rising_runs_and_stay_few() {
        let mut r = Vec::new();
        assert!(!add_unmapped(&mut r, 0x1000, 0x2000));
        assert!(!add_unmapped(&mut r, 0x2000, 0x3000));
        assert!(!add_unmapped(&mut r, 0x8000, 0x9000));
        assert!(!add_unmapped(&mut r, 0x7000, 0x8800));
        assert_eq!(r, vec![(0x1000, 0x3000), (0x7000, 0x9000)]);
        let mut first_join = None;
        for k in 0..2 * UNMAPPED_MOST {
            if add_unmapped(&mut r, 0x10_0000 + k * 0x2000, 0x10_1000 + k * 0x2000) && first_join.is_none() {
                first_join = Some(k);
            }
        }
        // (said once they are joined in pairs over the gaps between them, not before: no
        // withdrawal may trust them then)
        assert_eq!(first_join, Some(UNMAPPED_MOST - 2));
        assert!(r.len() <= UNMAPPED_MOST);
        assert!(r.len() > UNMAPPED_MOST / 4, "joined with neighbours, not into one range over all: {}", r.len());
        assert_eq!(r[0].0, 0x1000, "joined, nothing lost");
        assert!(r.iter().any(|x| x.1 == 0x10_1000 + (2 * UNMAPPED_MOST - 1) * 0x2000));
        for k in 0..2 * UNMAPPED_MOST {
            let (lo, hi) = (0x10_0000 + k * 0x2000, 0x10_1000 + k * 0x2000);
            assert!(r.iter().any(|x| x.0 <= lo && hi <= x.1), "{lo:#x} is still in a range");
        }
        // (a range far from the others joins one neighbour, not all of them)
        assert!(r.iter().all(|x| x.1 - x.0 < 0x10_0000 + UNMAPPED_MOST * 0x2000));
    }

    #[test]
    fn title_queue_upload_states_are_leased_and_serialized_per_queue() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (first_key, second_key) = (0x7ffe_7100usize, 0x7ffe_7200usize);
        ON_QUEUE.lock().unwrap().remove(&first_key);
        ON_QUEUE.lock().unwrap().remove(&second_key);

        let first = queue_upload_state(first_key);
        let second = queue_upload_state(second_key);
        let first_guard = first.lock().unwrap();
        assert!(ON_QUEUE.try_lock().is_ok(), "one queue must not hold the upload registry");
        assert!(second.try_lock().is_ok(), "one queue must not serialize another queue's uploads");

        let removed = ON_QUEUE.lock().unwrap().remove(&first_key).unwrap();
        assert!(Arc::ptr_eq(&first, &removed), "registry removal returns the leased generation");
        let replacement = queue_upload_state(first_key);
        assert!(!Arc::ptr_eq(&first, &replacement), "raw-address reuse gets a fresh queue-local state");

        drop(first_guard);
        drop(removed);
        ON_QUEUE.lock().unwrap().remove(&first_key);
        ON_QUEUE.lock().unwrap().remove(&second_key);
    }

    #[test]
    fn changed_page_runs_coalesces_contiguous_and_skips_unchanged() {
        assert!(changed_page_runs(0x10000, &[], &[]).is_empty());
        let old = vec![0u8; 4 << 12];
        assert!(changed_page_runs(0x10000, &old, &old).is_empty());

        // Pages 0, 1, 3 changed -> two coalesced runs: [0..8192) and [12288..16384).
        let mut new = old.clone();
        new[10] = 1;
        new[(1 << 12) + 5] = 2;
        new[(3 << 12) + 99] = 3;
        assert_eq!(changed_page_runs(0x10000, &old, &new), vec![(0, 2 << 12), (3 << 12, 4 << 12)]);

        // Unaligned base (0x10200): first page slice is 0xE00 bytes, second is 0x1000, third is 0x200.
        let old_u = vec![0u8; 2 << 12];
        let mut new_u = old_u.clone();
        new_u[0] = 0xAA;
        new_u[0xE00] = 0xBB;
        assert_eq!(changed_page_runs(0x10200, &old_u, &new_u), vec![(0, 0x1E00)]);
        new_u[0] = 0;
        assert_eq!(changed_page_runs(0x10200, &old_u, &new_u), vec![(0xE00, 0x1E00)]);
    }

    #[test]
    fn write_changed_pages_coalesces_writes_and_respects_vm_protections() {
        use windows_sys::Win32::System::Memory::{
            GetWriteWatch, ResetWriteWatch, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
            MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
            PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        unsafe {
            let pages = 4usize;
            let len = pages << 12;
            let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            std::ptr::write_bytes(base as *mut u8, 0x11, len);
            assert_eq!(ResetWriteWatch(base as *const c_void, len), 0);

            let old = vec![0x11u8; len];
            let mut new = old.clone();
            // Modify pages 0, 1, and 3; leave page 2 untouched.
            new[0] = 0x22;
            new[1 << 12] = 0x33;
            new[3 << 12] = 0x44;
            assert!(write_changed_pages(base, &old, &new));

            let got = std::slice::from_raw_parts(base as *const u8, len);
            assert_eq!(got, new.as_slice());

            let mut dirty = [std::ptr::null_mut::<c_void>(); 8];
            let mut count = dirty.len();
            let mut gran = 0u32;
            assert_eq!(GetWriteWatch(0, base as *const c_void, len, dirty.as_mut_ptr(), &mut count, &mut gran), 0);
            let mut addrs: Vec<usize> = dirty[..count].iter().map(|&p| p as usize).collect();
            addrs.sort_unstable();
            assert_eq!(addrs, vec![base, base + (1 << 12), base + (3 << 12)], "unchanged page 2 must not be dirtied");

            // A read-only or guard page inside a changed run must fail closed without clearing PAGE_GUARD.
            let mut prev = 0;
            assert_ne!(VirtualProtect((base + (1 << 12)) as *const c_void, 1 << 12, PAGE_READONLY, &mut prev), 0);
            assert_ne!(VirtualProtect((base + (2 << 12)) as *const c_void, 1 << 12, PAGE_READWRITE | PAGE_GUARD, &mut prev), 0);
            let mut new2 = new.clone();
            new2[0] = 0x55;
            new2[1 << 12] = 0x66;
            assert!(!write_changed_pages(base, &new, &new2), "read-only page in changed run must fail closed");

            let mut new3 = new.clone();
            new3[2 << 12] = 0x77;
            assert!(!write_changed_pages(base, &new, &new3), "guard page in changed run must fail closed");
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery((base + (2 << 12)) as *const c_void, &mut m, std::mem::size_of_val(&m));
            assert_ne!(m.Protect & PAGE_GUARD, 0, "guard page must remain armed");

            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }
    /// Unmapping a superseded placed texture waits for any in-flight `refresh` (`upload_batch`)
    /// to finish so `Pages.queue` cannot unmap tiles out from under `upload_queue`.
    #[test]
    fn superseded_unmap_waits_for_in_flight_refresh() {
        use std::sync::atomic::AtomicBool;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::*;
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap();
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory6>() else {
                crate::gpu::recomp::runner::skip_test("no DXGI factory");
                return;
            };
            let selector = crate::gpu::adapter::Selector::from_env_or("auto");
            let Some((adapter, _)) = crate::gpu::adapter::candidates(&factory, &selector).into_iter().next() else {
                crate::gpu::recomp::runner::skip_test("no adapter");
                return;
            };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                crate::gpu::recomp::runner::skip_test("software adapter");
                return;
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else {
                crate::gpu::recomp::runner::skip_test("no D3D12 device");
                return;
            };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                crate::gpu::recomp::runner::skip_test("tiled tier < 2");
                return;
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let Some(uma) = crate::gpu::uma::get() else {
                crate::gpu::recomp::runner::skip_test("no UMA");
                return;
            };
            let Some(base) = uma.alloc(0x1_0000, 0x1_0000).map(|p| p as usize) else {
                crate::gpu::recomp::runner::skip_test("UMA alloc failed");
                return;
            };
            let d = console_desc(3, 128, 128, 1, 1, 28, 0x105); // 64 KiB
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let mut p = std::ptr::null_mut();
            let hr = super::super::device_x::create_placed_resource_x(dev.as_raw(), base as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p);
            assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
            let res = ID3D12Resource::from_raw(p);
            assert!(super::super::vram::is_placed_texture(res.as_raw() as usize));

            let refresh_guard = REFRESH.lock().unwrap();
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let t = std::thread::spawn(move || {
                retire_overlapping(base, 0x1_0000);
                done_bg.store(true, Ordering::Release);
            });
            std::thread::sleep(std::time::Duration::from_millis(30));
            assert!(!done.load(Ordering::Acquire), "unmapping superseded tiles must wait while refresh holds REFRESH");
            drop(refresh_guard);
            t.join().unwrap();
            assert!(done.load(Ordering::Acquire));
            drop(res);
            uma.free(base);
        }
    }

    #[test]
    fn write_changed_pages_leaves_out_pages_the_title_has_not_committed() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let len = 4usize << 12;
            let base = VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            // Pages 0 and 3 committed, 1 and 2 only reserved (a sparse home not in use).
            for page in [0usize, 3] {
                assert_ne!(VirtualAlloc((base + (page << 12)) as *const c_void, 1 << 12, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            }
            let old = vec![0u8; len];
            let new = vec![0x5au8; len];
            assert!(write_changed_pages(base, &old, &new), "reserved pages must not hold the download back");
            for page in [0usize, 3] {
                let got = std::slice::from_raw_parts((base + (page << 12)) as *const u8, 1 << 12);
                assert!(got.iter().all(|&b| b == 0x5a), "committed page {page} must be written");
            }
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A mapped physical page still reserved until its first use (`kernelx::lazy`) is memory the
    /// title can read: a download commits it and writes it, where a plain reservation is left out.
    #[test]
    fn write_changed_pages_commits_a_lazy_page_and_writes_it() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        const PAGE: usize = crate::hle::kernelx::mirrors::PAGE;
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(base, 0);
            // page 0 committed, page 1 lazy, page 2 a plain reservation
            assert_ne!(VirtualAlloc(base as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE), std::ptr::null_mut());
            crate::hle::kernelx::lazy::mark(base + PAGE);
            let old = vec![0u8; 3 * PAGE];
            let new = vec![0x5au8; 3 * PAGE];
            assert!(write_changed_pages(base, &old, &new));
            let got = std::slice::from_raw_parts(base as *const u8, 2 * PAGE);
            assert!(got.iter().all(|&b| b == 0x5a), "the committed page and the lazy page hold the GPU's bytes");
            let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(VirtualQuery((base + 2 * PAGE) as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
            assert_eq!(m.State, MEM_RESERVE, "a plain reservation stays as it was");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A download to a texture over pages the title mapped reaches each page where it is kept
    /// (the texture's own address is only reserved), and not a page mapped there since.
    #[test]
    fn a_download_over_mapped_pages_is_written_where_they_are_kept() {
        use crate::hle::kernelx::mirrors::PAGE;
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, PAGE_READWRITE};
        let _guard = TEST_LOCK.lock().unwrap();
        unsafe {
            let Some(_) = crate::gpu::uma::get() else { return crate::gpu::recomp::runner::skip_test("no unified memory") };
            let (cpu, gpu, pages, home) = paged_views(193 * PAGE, 2);
            std::ptr::write_bytes(home as *mut u8, 0x5A, 2 * PAGE);
            assert_eq!(VirtualAlloc(cpu as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, cpu);
            std::ptr::write_bytes(cpu as *mut u8, 0x77, PAGE);
            // view page 0 never named, pool page 0 at view page 1, view page 2 unmapped
            map_pages(gpu + PAGE, &[[0, 0, 1], [2, 0, 1]], home, 2);
            let size = 3 * PAGE;
            let was = mapped_homes(gpu, size).expect("a table");
            let mut old = vec![0u8; size];
            texture_upload::PageMap::new(gpu, was.clone()).copy(gpu, &mut old);
            let new = vec![0xC3u8; size];
            let pool = |page: usize| std::slice::from_raw_parts((home + page * PAGE) as *const u8, PAGE);
            // the view page shows pool page 1 by now: neither pool page takes the GPU's bytes
            map_pages(gpu + PAGE, &[[0, 1, 1]], home, 2);
            let now = mapped_homes(gpu, size).expect("a table");
            assert_ne!(was[1], now[1]);
            assert!(write_changed_mapped_pages(gpu, &was, &now, &old, &new));
            assert!(pool(0).iter().chain(pool(1)).all(|&b| b == 0x5A), "a page mapped since is left alone");
            assert!(std::slice::from_raw_parts(cpu as *const u8, PAGE).iter().all(|&b| b == 0xC3), "a page never named: the CPU view");
            std::ptr::write_bytes(cpu as *mut u8, 0x77, PAGE);
            // the mapping unchanged: the pool page takes them, the unmapped page holds nothing back
            assert!(write_changed_mapped_pages(gpu, &was, &was, &old, &new));
            assert!(pool(0).iter().all(|&b| b == 0xC3), "the pool page where it is kept");
            assert!(pool(1).iter().all(|&b| b == 0x5A), "no other pool page");
            assert!(std::slice::from_raw_parts(cpu as *const u8, PAGE).iter().all(|&b| b == 0xC3));
            drop_paged_views(cpu, gpu, pages);
        }
    }
}

#[cfg(test)]
mod restore_first_tests {
    use super::*;
    use super::tests::{console_desc, TEST_LOCK};

    /// `XCL_RESTORE_FIRST`: the textures marked go first, each part keeping its order.
    #[test]
    fn restored_textures_go_first_in_their_order() {
        let mut v = vec![10, 11, 12, 13, 14];
        assert_eq!(first_where(&mut v, &[false, true, false, true, false]), 2);
        assert_eq!(v, [11, 13, 10, 12, 14]);
        let mut v = vec![1, 2];
        assert_eq!(first_where(&mut v, &[false, false]), 0);
        assert_eq!(v, [1, 2]);
        let mut v = vec![1, 2, 3];
        assert_eq!(first_where(&mut v, &[false, false, true]), 1);
        assert_eq!(v, [3, 1, 2]);
    }

    /// The names are taken once: an upload call takes those of its textures, the others stay.
    #[test]
    fn restore_names_are_taken_once() {
        let base = 0x7ff0_0000_0000usize;
        RESTORE_FIRST.lock().unwrap().extend([base + 1, base + 2]);
        assert_eq!(take_restore_first(&[base + 2, base + 3]), [true, false]);
        assert_eq!(take_restore_first(&[base + 2]), [false], "taken once");
        assert_eq!(take_restore_first(&[base + 1]), [true]);
    }

    fn fake_placed_entry(va: usize, tex: &Arc<xg::Texture>, cap: Option<usize>) -> Entry {
        Entry {
            device: 0,
            committed_bytes: 0,
            va,
            src: va,
            in_gpu_view: false,
            paged: false,
            tex: Arc::clone(tex),
            cap,
            states: vec![D3D12_RESOURCE_STATE_COMMON],
            pending: false,
            gpu_written: false,
            upload_revision: 0,
            written_call: 0,
            gpu_writers: Vec::new(),
            cpu_backed: true,
            placed: true,
            unmapped: false,
            generation: 0,
            known: Default::default(),
            target: false,
        }
    }

    #[test]
    fn staged_texture_upload_uses_latest_trackable_destination_state() {
        let mut table = Table::new();
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 2, 71, 0x105)).unwrap());
        let res = 101;
        let entry = fake_placed_entry(0x10_0000, &tex, None);
        let known = Arc::clone(&entry.known);
        let picked = entry.states.clone();
        table.insert(res, entry);
        let selection = table.by_res[&res].upload_selection();

        let srv = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let entry = table.by_res.get_mut(&res).unwrap();
        apply_transition(&mut entry.states, 2, 1, srv);
        assert_eq!(picked, vec![D3D12_RESOURCE_STATE_COMMON]);
        assert_eq!(upload_states_in(&table, res, &known, selection).unwrap(), [D3D12_RESOURCE_STATE_COMMON, srv]);

        table.insert(res, fake_placed_entry(0x10_0000, &tex, None));
        assert!(upload_states_in(&table, res, &known, selection).is_none());
    }

    #[test]
    fn staged_pending_texture_keeps_a_prior_writer_until_overtaken() {
        let mut table = Table::new();
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 64, 64, 1, 2, 71, 0x105)).unwrap());
        let res = 101;
        let queue = WriterQueueId { raw: 0x7e57, generation: 1 };
        let mut entry = fake_placed_entry(0x10_0000, &tex, None);
        entry.pending = true;
        entry.gpu_written = true;
        entry.note_gpu_writer(2, 0, GpuWriter { epoch: 1, queue });
        let known = Arc::clone(&entry.known);
        table.insert(res, entry);

        assert_eq!(take_new_in(&mut table, |_| false), [res]);
        let selection = table.by_res[&res].upload_selection();
        assert!(upload_states_in(&table, res, &known, selection).is_some(), "the pending texture already had a writer");
        assert_eq!(requeue_uploads(&mut table, [(res, selection)], |entry, selected| selected.matches(entry)), [res]);
        assert_eq!(take_new_in(&mut table, |_| false), [res]);

        let entry = table.by_res.get_mut(&res).unwrap();
        entry.note_gpu_writer(2, 1, GpuWriter { epoch: 2, queue });
        assert!(upload_states_in(&table, res, &known, selection).is_none(), "the second write overtook staging");
        assert!(requeue_uploads(&mut table, [(res, selection)], |entry, selected| selected.matches(entry)).is_empty());
        assert!(take_new_in(&mut table, |_| false).is_empty());

        let entry = table.by_res.get_mut(&res).unwrap();
        entry.gpu_writers.clear();
        entry.gpu_written = false;
        assert!(upload_states_in(&table, res, &known, selection).is_none(), "retiring write records cannot revive an old upload");
    }

    #[test]
    fn streamed_mip_cap_keeps_packed_4kb_neighbours_active_and_ignores_neighbour_mips() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 1024, 1024, 1, 9, 71, 0x105)).unwrap());
        assert_eq!(tex.size(), 0xab000);
        let cap = tex.resident_mip_bytes(3).map(|b| b as usize);
        assert_eq!(cap, Some(0x3000));

        let mut t = Table::new();
        let (_, unmap_a) = t.insert(101, fake_placed_entry(0x10_0000, &tex, cap));
        let (_, unmap_b) = t.insert(102, fake_placed_entry(0x10_4000, &tex, cap));
        assert!(unmap_a.is_empty());
        assert!(unmap_b.is_empty());
        assert!(t.by_res.contains_key(&101) && t.by_res.contains_key(&102));
        assert!(t.shadowed.is_empty());

        let mut buf = vec![0u8; 0x10000];
        buf[..0x3000].fill(0xAA);
        buf[0x4000..0x8000].fill(0xFF);
        let c = &tex.texels().unwrap().chain;
        for i in 0..3 {
            assert!(!c.level_has_nonzero(&buf[..0x3000], i, 0), "mip {i} past cap must not be marked present");
        }
        for i in 3..c.levels.len() {
            assert!(c.level_has_nonzero(&buf[..0x3000], i, 0), "resident mip {i} must be marked present");
        }
    }

    #[test]
    fn sync_srv_at_requires_remap_and_keeps_the_widest_view() {
        let tex = Arc::new(xg::Texture::new(&console_desc(3, 1024, 1024, 1, 9, 71, 0x105)).unwrap());
        let cap3 = tex.resident_mip_bytes(3);
        assert_eq!(cap3, Some(0x3000));

        let mut t = Table::new();
        t.insert(201, fake_placed_entry(0x10_0000, &tex, Some(0x3000)));
        assert!(t.sync_srv_at(201, cap3, None).is_none(), "same active cap");

        let (_, unmap_alias) = t.insert(202, fake_placed_entry(0x10_0000, &tex, Some(0x3000)));
        assert!(unmap_alias.is_empty());
        assert!(t.sync_srv_at(201, cap3, None).is_none(), "mapped exact-range alias");

        let (_, unmap_full) = t.insert(203, fake_placed_entry(0x10_0000, &tex, None));
        assert_eq!(unmap_full, vec![202, 201]);
        let generation = t.shadowed.get(&201).unwrap().generation;
        assert!(t.sync_srv_at(201, cap3, None).is_none(), "failed remap keeps it shadowed");
        let (_, unmap, _) = t.sync_srv_at(201, cap3, Some(generation)).expect("successful remap can reactivate");
        assert_eq!(unmap, vec![203]);
        assert!(t.by_res.get(&201).is_some_and(|e| !e.unmapped && e.pending && e.cap == Some(0x3000) && e.generation == generation));
        assert!(t.sync_srv_at(203, None, None).is_none(), "unchanged whole view must not take over again");

        t.insert(205, fake_placed_entry(0x20_0000, &tex, Some(0x1000)));
        assert!(t.sync_srv_at(205, cap3, None).is_some(), "a wider view expands the extent");
        assert!(t.sync_srv_at(205, Some(0x1000), None).is_none(), "an older narrow update cannot shrink it");
        assert_eq!(t.by_res[&205].extent(), 0x3000);
        assert!(t.sync_srv_at(205, None, None).is_some(), "a full view expands the extent");
        assert!(t.sync_srv_at(205, cap3, None).is_none(), "a narrow update cannot remove full coverage");
        assert_eq!(t.by_res[&205].extent(), tex.size() as usize);
    }

    /// The stream recheck of a texture bounded to its resident mips fingerprints the bytes its
    /// whole upload seeded (`Due::extent`): unchanged, it is not uploaded again.
    #[test]
    fn stream_recheck_fingerprints_a_capped_texture_over_its_resident_bytes() {
        let _guard = TEST_LOCK.lock().unwrap();
        let budget = Mutex::new(PagedProbeBudget::default());
        unsafe {
            let tex = Arc::new(xg::Texture::new(&console_desc(3, 1024, 1024, 1, 9, 71, 0x105)).unwrap());
            let cap = tex.resident_mip_bytes(3).unwrap() as usize;
            let mut backing = vec![0x33u8; tex.size() as usize];
            let va = backing.as_mut_ptr() as usize;
            let res_id = 0x7410_0301usize;
            {
                let mut t = TEXTURES.lock().unwrap();
                let (d, _) = t.insert(res_id, fake_placed_entry(va, &tex, Some(cap)));
                adjust_pending(d);
            }
            // (the baseline of its whole upload: `seed_stream_recheck` over its extent)
            let baseline = stream_fingerprint(va, cap, &tex, None);
            STREAM_RECHECK.lock().unwrap().insert(res_id, StreamRecheck { base_frame: 100, stage: 0, last_fp: Some(baseline) });
            std::ptr::write_bytes((va as *mut u8).add(cap), 0x55, backing.len() - cap);
            recheck_streamed_unwatched_at(&[], 104, &budget);
            let pending = TEXTURES.lock().unwrap().by_res.get(&res_id).is_some_and(|e| e.pending);
            let stage = STREAM_RECHECK.lock().unwrap().remove(&res_id).map(|s| s.stage);
            forget(res_id);
            assert!(!pending, "an unchanged capped texture is not uploaded again");
            assert_eq!(stage, Some(1));
        }
    }

    /// Real GPU: two textures bounded to their resident mips and packed 16 KiB apart (`MostDetailedMip`
    /// 3 of a 1024x1024 BC1: 12 KiB of 684 KiB) are placed with that extent, so neither takes the
    /// title pages under the other, and with lazy levels, so only levels with texels get pages; each
    /// then holds its own texels (placed at full size, both owned the pages from the next 64 KiB
    /// boundary on, and the second upload overwrote the first one's resident levels).
    #[test]
    fn capped_textures_are_placed_on_their_resident_bytes_with_lazy_levels() {
        let _vram_guard = super::super::vram::VRAM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows::Win32::Graphics::Dxgi::*;
        const NAME: &str = "capped_textures_are_placed_on_their_resident_bytes_with_lazy_levels";
        unsafe {
            let factory: IDXGIFactory4 = CreateDXGIFactory1().expect("DXGI factory");
            let Ok(adapter) = factory.EnumAdapters1(0) else { return println!("SKIPPED {NAME}: no adapter") };
            if adapter.GetDesc1().is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0) {
                return println!("SKIPPED {NAME}: software adapter");
            }
            let mut dev: Option<ID3D12Device> = None;
            let _ = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut dev);
            let Some(dev) = dev else { return println!("SKIPPED {NAME}: no D3D12 device") };
            let mut opts = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            if dev.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &mut opts as *mut _ as *mut c_void, std::mem::size_of_val(&opts) as u32).is_err()
                || opts.ResourceHeapTier.0 < 2
                || opts.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
            {
                return println!("SKIPPED {NAME}: tiled tier < 2");
            }
            super::super::real::adopt(dev.as_raw(), super::super::real::Kind::Device);
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let Some(uma) = crate::gpu::uma::get() else { return println!("SKIPPED {NAME}: no UMA") };
            let Some(mem) = uma.alloc(4 << 20, 0x1_0000).map(|p| p as usize) else { return println!("SKIPPED {NAME}: UMA alloc failed") };
            let riid = &ID3D12Resource::IID as *const windows::core::GUID as *const windows_sys::core::GUID;
            let d = console_desc(3, 1024, 1024, 1, 9, 71, 0x105);
            let tex = xg::Texture::new(&d).unwrap();
            let cap = tex.resident_mip_bytes(3).unwrap();
            // The title's memory holds only the resident levels (3..8, at the start of the
            // texture's bytes); the bytes after them are the next texture's.
            let resident = |seed: u8| -> Vec<u8> {
                let s = tex.texels().unwrap();
                let mut full = vec![0u8; tex.size() as usize];
                for (m, l) in s.chain.levels.iter().enumerate().skip(3) {
                    let pat: Vec<u8> = (0..l.width * l.height * s.bpe as usize).map(|k| seed.wrapping_add(m as u8 * 7).wrapping_add((k * 13) as u8)).collect();
                    s.chain.tile_level(&mut full, m, 0, &pat);
                }
                full
            };
            let (full_a, full_b) = (resident(0x11), resident(0x77));
            // (at full size both would own 11 pages from `mem + 0x1_0000`, the packed levels' tile
            // among them: on the same page)
            let (va_a, va_b) = (mem + 0x8000, mem + 0xC000);
            std::ptr::copy_nonoverlapping(full_a.as_ptr(), va_a as *mut u8, cap as usize);
            std::ptr::copy_nonoverlapping(full_b.as_ptr(), va_b as *mut u8, cap as usize);
            let place = |va: usize| -> ID3D12Resource {
                let mut p = std::ptr::null_mut();
                let hr = with_resident_cap(Some(cap), || super::super::device_x::create_placed_resource_x(dev.as_raw(), va as u64, d.as_ptr(), D3D12_RESOURCE_STATE_COMMON.0 as u32, std::ptr::null(), riid, &mut p));
                assert!(hr >= 0 && !p.is_null(), "CreatePlacedResourceX failed: {hr:#x}");
                ID3D12Resource::from_raw(p)
            };
            let (a, b) = (place(va_a), place(va_b));
            let placed = |r: &ID3D12Resource| (super::super::vram::placed_console_bytes(r.as_raw() as usize), super::super::vram::has_lazy_levels(r.as_raw() as usize));
            let got = (placed(&a), placed(&b));
            assert_eq!(refresh(queue.as_raw()), super::super::sparse::PreparationOutcome::Ready);
            let read_sub = |r: &ID3D12Resource, sub: u32| -> Vec<u8> {
                let rd = r.GetDesc();
                let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
                let (mut rows, mut row_bytes, mut total) = (0u32, 0u64, 0u64);
                dev.GetCopyableFootprints(&rd, sub, 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total));
                let buffer = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: total, Height: 1, DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default() };
                let mut rb: Option<ID3D12Resource> = None;
                dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut rb).unwrap();
                let rb = rb.unwrap();
                let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap();
                let dst = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(&rb), Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp } };
                let src = D3D12_TEXTURE_COPY_LOCATION { pResource: std::mem::transmute_copy(r), Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub } };
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                list.Close().unwrap();
                own_work(|| {
                    assert!(super::super::vram::before_execute(&queue));
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                    texture::wait(&dev, &queue).unwrap();
                });
                let mut p = std::ptr::null_mut();
                rb.Map(0, None, Some(&mut p)).unwrap();
                let mut out = Vec::with_capacity(rows as usize * row_bytes as usize);
                for y in 0..rows as usize {
                    out.extend_from_slice(std::slice::from_raw_parts((p as *const u8).add(y * fp.Footprint.RowPitch as usize), row_bytes as usize));
                }
                rb.Unmap(0, None);
                out
            };
            let (want_a, want_b) = (subresources(full_a.as_ptr() as usize, &tex), subresources(full_b.as_ptr() as usize, &tex));
            let wrong: Vec<String> = (3..9u32)
                .flat_map(|m| [("A", &a, &want_a), ("B", &b, &want_b)].map(|(n, r, w)| (read_sub(r, m) != w[m as usize].data).then(|| format!("{n} level {m}"))))
                .flatten()
                .collect();
            drop((a, b));
            uma.free(mem);
            assert!(wrong.is_empty(), "resident levels that do not hold their own texture's texels: {wrong:?}");
            assert_eq!(got, ((Some(cap), true), (Some(cap), true)), "placed with the resident extent, lazy levels");
        }
    }
}

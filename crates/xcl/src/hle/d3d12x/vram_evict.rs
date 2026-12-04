//! The governor's census of the textures on the target pages (`vram_budget`, every 10 s on its
//! thread): of the sampled textures whose levels get pages one by one, the pages only they use
//! (a shared page counted once, not once a texture as `page_split` counts them), those no index
//! of the shared view heap names now (no T# can sample them: a T# samples whatever its index
//! names, `console_heap::view_state`), those no bind read for long (`XCL_VRAM_USE_STAMPS`), those
//! never read, and those a withdrawal may take (`title_textures::withdrawable_idle`).
//!
//! `PAGES` is held for at most `PER_LOCK` textures at a time (every title submit takes it in
//! `vram::before_execute`), the texture table and the view names each alone after it.
//!
//! While local video memory is over the governor's line, its step after the two-pass buffers
//! takes textures with no view off the shared pages (`XCL_VRAM_WITHDRAW_VIEWLESS`,
//! `placements::withdraw_cold_now`), up to `XCL_VRAM_EVICT_MB` (256) of pages only they use a
//! pass: those of pool heaps nothing else holds pages of first (they empty and go back), then the
//! heaps with the fewest such pages, the largest textures of a heap first; with
//! `XCL_VRAM_WITHDRAW_HELPS_HEAP` (on) only from heaps that can go back then (`pick_helping`). With
//! `XCL_VRAM_COLD_EVICT=1` (off by default) its last step takes textures with views that no bind
//! read for `cold_frames` frames and `cold_secs` seconds the same way; more than one in ten of
//! those back within 2 s doubles the frames (`thrash_guard`).

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::vram::Seen;

/// textures looked at with one `PAGES` lock (and one `TEXTURES` lock)
const PER_LOCK: usize = 2048;
/// the least time between two censuses
const CENSUS_EVERY: Duration = Duration::from_secs(10);
/// the frames kept for `Frames::age` (one a governor pass, a second apart)
const FRAMES_KEPT: usize = 900;

/// `XCL_VRAM_COLD_FRAMES` (240): a texture no bind read for this many frames is cold (with
/// `cold_secs` as well).
pub(super) fn cold_frames() -> u32 {
    static N: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_VRAM_COLD_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(240).max(1))
}

/// `cold_frames` times this (`thrash_guard`: doubled while textures withdrawn cold come back fast)
static COLD_MUL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// `cold_frames` as the thrash guard has it now.
fn cold_frames_now() -> u32 {
    cold_frames().saturating_mul(COLD_MUL.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether the thrash guard doubles the cold frames: of `withdrawn` textures withdrawn cold since
/// it last looked (at least 10), more than one in ten came back within 2 s (`fast`).
pub(super) fn thrashing(withdrawn: u64, fast: u64) -> bool {
    withdrawn >= 10 && fast * 10 > withdrawn
}

/// `XCL_VRAM_COLD_S` (8): ... and for this many seconds (a title at a few frames a second).
pub(super) fn cold_secs() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_VRAM_COLD_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// When each frame was shown, as the governor saw them once a second: how long ago a stamp's
/// frame was.
#[derive(Default)]
pub(super) struct Frames(VecDeque<(u32, Instant)>);

impl Frames {
    /// At `now` the frame shown is `frame`.
    pub(super) fn note(&mut self, frame: u32, now: Instant) {
        if self.0.back().is_none_or(|&(f, _)| f != frame) {
            self.0.push_back((frame, now));
        }
        while self.0.len() > FRAMES_KEPT {
            self.0.pop_front();
        }
    }

    /// How long before `now` frame `frame` was shown: the first look that saw it or a later one
    /// (one older than every look kept: as old as the oldest).
    pub(super) fn age(&self, frame: u32, now: Instant) -> Duration {
        let at = self.0.iter().find(|&&(f, _)| f >= frame).or(self.0.front()).map_or(now, |&(_, t)| t);
        now.saturating_duration_since(at)
    }
}

/// Whether a texture last read at frame `last` (None: never) is cold at frame `now` (`cold_frames`
/// and `cold_secs` both past). Never read is not cold: what was never seen read may be read in
/// ways the stamps do not see.
pub(super) fn is_cold(last: Option<u32>, now: u32, age: impl Fn(u32) -> Duration) -> bool {
    last.is_some_and(|f| now.saturating_sub(f) >= cold_frames_now() && age(f) >= Duration::from_secs(cold_secs()))
}

/// What the census found of one texture.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Looked {
    pub seen: Seen,
    /// indexes of the shared view heap that name it now; None: not known (no shared heap)
    pub live_slots: Option<u32>,
    /// the latest frame a bind read one of them at
    pub last: Option<u32>,
    pub withdrawable: bool,
}

/// `look` of `keys`, `per` at a time (each call one lock of the caller's).
pub(super) fn walk<K, T>(keys: &[K], per: usize, mut look: impl FnMut(&[K]) -> Vec<T>) -> Vec<T> {
    let mut out = Vec::with_capacity(keys.len());
    for chunk in keys.chunks(per.max(1)) {
        out.extend(look(chunk));
    }
    out
}

/// The census now: the sampled textures with pages by level, each with its views and whether a
/// withdrawal may take it.
pub(super) fn census() -> Vec<Looked> {
    let keys = super::vram::census_keys();
    let seen: Vec<Seen> = walk(&keys, PER_LOCK, |k| {
        let mut s = super::vram::census_look(k);
        s.retain(|t| t.by_level);
        s
    });
    let res: Vec<usize> = seen.iter().map(|s| s.res).collect();
    let ok: Vec<bool> = walk(&res, PER_LOCK, super::title_textures::withdrawable_idle);
    seen.into_iter()
        .zip(ok)
        .map(|(seen, withdrawable)| {
            let view = super::console_heap::view_state(seen.res);
            Looked { live_slots: view.map(|v| v.0), last: view.and_then(|v| v.1), withdrawable, seen }
        })
        .collect()
}

/// What the census line counts: [textures, unique pages] of all, of those with no view, cold,
/// never read, and withdrawable; and all their pages counted once a texture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Counts {
    pub all: [u64; 2],
    pub counted: u64,
    pub no_view: [u64; 2],
    pub cold: [u64; 2],
    pub never: [u64; 2],
    pub withdrawable: u64,
}

pub(super) fn counts(looked: &[Looked], now: u32, age: impl Fn(u32) -> Duration) -> Counts {
    let mut c = Counts::default();
    let add = |a: &mut [u64; 2], l: &Looked| {
        a[0] += 1;
        a[1] += l.seen.unique as u64;
    };
    for l in looked.iter().filter(|l| l.seen.mapped) {
        add(&mut c.all, l);
        c.counted += l.seen.counted as u64;
        if l.live_slots == Some(0) {
            add(&mut c.no_view, l);
        } else if l.last.is_none() {
            add(&mut c.never, l);
        } else if is_cold(l.last, now, &age) {
            add(&mut c.cold, l);
        }
        c.withdrawable += l.withdrawable as u64;
    }
    c
}

pub(super) fn census_line(c: &Counts) -> String {
    let mb = |t: u64| super::vram::page_bytes_of(t) >> 20;
    format!(
        "vram census: sampled-by-level textures {}, unique pages {} MB (of {} MB counted per texture); no view {} ({} MB); cold >= {} frames and {} s {} ({} MB); never stamped {} ({} MB); withdrawable {}",
        c.all[0], mb(c.all[1]), mb(c.counted), c.no_view[0], mb(c.no_view[1]), cold_frames_now(), cold_secs(), c.cold[0], mb(c.cold[1]), c.never[0], mb(c.never[1]), c.withdrawable
    )
}

/// `XCL_VRAM_EVICT_MB` (256): the most MB of pages a pass of the governor takes off the shared
/// pages by withdrawing textures (pages only they use).
fn evict_tiles() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let mb = *N.get_or_init(|| std::env::var("XCL_VRAM_EVICT_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256));
    (mb << 20) / super::vram::page_bytes_of(1)
}

/// `XCL_VRAM_WITHDRAW_HELPS_HEAP` (on; `=0` off): the governor withdraws a texture only when that
/// helps a pool heap go back (`pick_helping`): the heap is left with nothing that keeps it – no
/// tile but the pages of other textures the compaction may move, and at most half used, so the
/// compaction empties it if withdrawing does not – and the candidates go heap by heap, so a pass's
/// budget empties whole heaps. Video memory goes back only by whole heaps: own21's world withdrew
/// 1,079 textures (659 MB) and the pool heaps gave back nothing, the holes left between pages
/// that stayed. Off: `pick`, as before. Read once.
pub(super) fn withdraw_helps_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_WITHDRAW_HELPS_HEAP").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "vram governor: XCL_VRAM_WITHDRAW_HELPS_HEAP={} - {}",
            on as u8,
            if on { "textures are withdrawn only from pool heaps that can then go back, heap by heap" } else { "textures are withdrawn from the heaps with the fewest pinned pages first, as before" }
        );
        on
    })
}

/// `pick`, or `pick_helping` with `XCL_VRAM_WITHDRAW_HELPS_HEAP`; `looked`: the whole census.
fn pick_for(cands: &[&Looked], looked: &[Looked], heaps: &[(usize, u32, u32, u32)], budget: u64) -> (Vec<usize>, usize) {
    if withdraw_helps_heap() {
        pick_helping(cands, looked, heaps, budget)
    } else {
        pick(cands, heaps, budget)
    }
}

/// `pick` that takes only candidates helping a heap go back. Per pool heap (`heaps`: device,
/// heap, tiles, in use) the tiles in use that no candidate alone holds are pinned, and of those
/// the ones no other texture of the census (`looked`, not a candidate) that the compaction may move
/// (`withdrawable`) alone holds are kept: shared pages, pages of other kinds, of textures that may
/// not move. A heap is helped when none is kept and at most half its tiles are pinned (the
/// compaction's own limit, `TilePool::compaction_victims`). A candidate with no page in a helped
/// heap is not taken: its pages would leave a hole that frees nothing. The others go by their
/// best heap (fewest pinned, then the heap itself, so one heap's candidates go together), the
/// largest first, until their pages only they use reach `budget` tiles. Returns the indexes of
/// `cands` taken and the heaps that empty.
pub(super) fn pick_helping(cands: &[&Looked], looked: &[Looked], heaps: &[(usize, u32, u32, u32)], budget: u64) -> (Vec<usize>, usize) {
    use std::collections::{HashMap, HashSet};
    let mut evictable: HashMap<(usize, u32), u64> = HashMap::new();
    for c in cands {
        for &(h, n) in &c.seen.heaps {
            *evictable.entry((c.seen.dev, h)).or_default() += n as u64;
        }
    }
    let taking: HashSet<usize> = cands.iter().map(|c| c.seen.res).collect();
    let mut movable: HashMap<(usize, u32), u64> = HashMap::new();
    for l in looked.iter().filter(|l| l.seen.mapped && l.withdrawable && !taking.contains(&l.seen.res)) {
        for &(h, n) in &l.seen.heaps {
            *movable.entry((l.seen.dev, h)).or_default() += n as u64;
        }
    }
    // (pinned, helped) of each heap
    let state: HashMap<(usize, u32), (u64, bool)> = heaps
        .iter()
        .map(|&(d, h, tiles, used)| {
            let pinned = (used as u64).saturating_sub(evictable.get(&(d, h)).copied().unwrap_or(0));
            let kept = pinned.saturating_sub(movable.get(&(d, h)).copied().unwrap_or(0));
            ((d, h), (pinned, kept == 0 && pinned * 2 <= tiles as u64))
        })
        .collect();
    // (a candidate's best helped heap: fewest pinned, then the heap)
    let best = |c: &Looked| c.seen.heaps.iter().filter_map(|&(h, _)| state.get(&(c.seen.dev, h)).filter(|s| s.1).map(|s| (s.0, c.seen.dev, h))).min();
    let mut order: Vec<(usize, (u64, usize, u32))> = (0..cands.len()).filter(|&k| cands[k].seen.unique > 0).filter_map(|k| best(cands[k]).map(|b| (k, b))).collect();
    order.sort_by_key(|&(k, b)| (b, std::cmp::Reverse(cands[k].seen.unique), cands[k].seen.res));
    let (mut taken, mut tiles) = (Vec::new(), 0u64);
    for (k, _) in order {
        if tiles >= budget {
            break;
        }
        tiles += cands[k].seen.unique as u64;
        taken.push(k);
    }
    // (a heap with nothing pinned empties when every candidate with pages there is taken)
    let mut left: HashMap<(usize, u32), u64> = evictable;
    for &k in &taken {
        for &(h, n) in &cands[k].seen.heaps {
            if let Some(l) = left.get_mut(&(cands[k].seen.dev, h)) {
                *l -= n as u64;
            }
        }
    }
    let empty = left.iter().filter(|&(key, &l)| l == 0 && state.get(key).is_some_and(|s| s.0 == 0)).count();
    (taken, empty)
}

/// Which of `cands` to withdraw, heap by heap: per pool heap (`heaps`: device, heap, tiles, in
/// use) the tiles in use that no candidate alone holds are pinned; the candidates of heaps with
/// none pinned go first (those heaps empty and go back), then by the fewest pinned, the largest
/// first, until their pages only they use reach `budget` tiles. Returns the indexes of `cands`
/// taken and the heaps that empty.
pub(super) fn pick(cands: &[&Looked], heaps: &[(usize, u32, u32, u32)], budget: u64) -> (Vec<usize>, usize) {
    use std::collections::HashMap;
    let mut evictable: HashMap<(usize, u32), u64> = HashMap::new();
    for c in cands {
        for &(h, n) in &c.seen.heaps {
            *evictable.entry((c.seen.dev, h)).or_default() += n as u64;
        }
    }
    let pinned: HashMap<(usize, u32), u64> = heaps.iter().map(|&(d, h, _, used)| ((d, h), (used as u64).saturating_sub(evictable.get(&(d, h)).copied().unwrap_or(0)))).collect();
    let pins = |c: &Looked| c.seen.heaps.iter().map(|&(h, _)| pinned.get(&(c.seen.dev, h)).copied().unwrap_or(u64::MAX)).min().unwrap_or(u64::MAX);
    let mut order: Vec<usize> = (0..cands.len()).filter(|&k| cands[k].seen.unique > 0).collect();
    order.sort_by_key(|&k| (pins(cands[k]), std::cmp::Reverse(cands[k].seen.unique), cands[k].seen.res));
    let (mut taken, mut tiles) = (Vec::new(), 0u64);
    for k in order {
        if tiles >= budget {
            break;
        }
        tiles += cands[k].seen.unique as u64;
        taken.push(k);
    }
    // (a heap with nothing pinned empties when every candidate with pages there is taken)
    let mut left: HashMap<(usize, u32), u64> = evictable;
    for &k in &taken {
        for &(h, n) in &cands[k].seen.heaps {
            if let Some(l) = left.get_mut(&(cands[k].seen.dev, h)) {
                *l -= n as u64;
            }
        }
    }
    let empty = left.iter().filter(|&(key, &l)| l == 0 && pinned.get(key) == Some(&0)).count();
    (taken, empty)
}

/// `XCL_VRAM_PRIORITY=2`: each live pool heap with tiles in use (`heaps`: device, heap, tiles, in
/// use) and whether it is to be LOW: every tile in use there is a page that only one texture holds
/// (`Seen::heaps`), of a texture on the pages that no view names or that is cold (`is_cold` at
/// frame `now`). A heap with a shared page, a page of another kind or of a texture read lately
/// stays at its class's priority (`vram::set_heap_levels`).
pub(super) fn heap_levels(looked: &[Looked], heaps: &[(usize, u32, u32, u32)], now: u32, age: impl Fn(u32) -> Duration) -> Vec<(usize, u32, bool)> {
    use std::collections::HashMap;
    let mut idle: HashMap<(usize, u32), u64> = HashMap::new();
    for l in looked.iter().filter(|l| l.seen.mapped && (l.live_slots == Some(0) || is_cold(l.last, now, &age))) {
        for &(h, n) in &l.seen.heaps {
            *idle.entry((l.seen.dev, h)).or_default() += n as u64;
        }
    }
    heaps.iter().filter(|h| h.3 > 0).map(|&(d, h, _, used)| (d, h, idle.get(&(d, h)).copied().unwrap_or(0) >= used as u64)).collect()
}

/// The governor's census state: the frames seen, when the last census ran, and what it found.
#[derive(Default)]
pub(super) struct Governor {
    pub frames: Frames,
    last: Option<Instant>,
    looked: Vec<Looked>,
    /// `placements::cold_totals` when the thrash guard last looked
    totals: (u64, u64),
}

impl Governor {
    /// One governor pass at `now` (frame `frame`): the census and its lines when one is due.
    /// Returns it, for the steps that act on it.
    pub(super) fn pass(&mut self, frame: u32, now: Instant) -> Option<Vec<Looked>> {
        self.frames.note(frame, now);
        if self.last.is_some_and(|at| now.saturating_duration_since(at) < CENSUS_EVERY) {
            return None;
        }
        self.last = Some(now);
        let looked = census();
        let c = counts(&looked, frame, |f| self.frames.age(f, now));
        crate::xlog_info!("{}", census_line(&c));
        let (binds, slots, ns, max) = super::bind::stamp_cost();
        crate::xlog_info!("stamps: binds {binds}, slots read {slots}, ns per bind {ns} (max {max}) (XCL_VRAM_USE_STAMPS={}, XCL_VRAM_STAMP_SLOTS={})", super::console_heap::use_stamps() as u8, super::console_heap::stamp_slots());
        if super::placements::withdraw_viewless() || super::placements::cold_evict() {
            crate::xlog_info!("{}", super::placements::cold_line(super::placements::Cold::Viewless, (0, 0, 0)));
        }
        self.thrash_guard();
        // (`XCL_VRAM_PRIORITY=2`: heaps holding only such textures' pages LOW, the others back)
        if super::vram::priority_mode() >= 2 {
            let levels = heap_levels(&looked, &super::vram::pool_heap_use(), frame, |f| self.frames.age(f, now));
            let low = levels.iter().filter(|l| l.2).count();
            let (lowered, raised) = super::vram::set_heap_levels(&levels);
            if lowered + raised > 0 {
                crate::xlog_info!("vram governor: residency priority low for {low} of {} pool heaps holding only textures with no view or cold ({lowered} lowered, {raised} raised; XCL_VRAM_PRIORITY=2)", levels.len());
            }
        }
        self.looked = looked.clone();
        Some(looked)
    }

    /// `XCL_VRAM_COLD_EVICT`: more than one in ten of the textures withdrawn cold since the last
    /// look back within 2 s doubles the frames a texture must go unread (at most 64 times).
    fn thrash_guard(&mut self) {
        let now = super::placements::cold_totals();
        let (withdrawn, fast) = (now.0 - self.totals.0, now.1 - self.totals.1);
        if withdrawn < 10 {
            return;
        }
        self.totals = now;
        if thrashing(withdrawn, fast) {
            let mul = COLD_MUL.load(std::sync::atomic::Ordering::Relaxed);
            if mul < 64 {
                COLD_MUL.store(mul * 2, std::sync::atomic::Ordering::Relaxed);
                crate::xlog_info!("vram governor: {fast} of {withdrawn} textures withdrawn cold came back within 2 s: a texture is cold from {} frames on now (XCL_VRAM_COLD_EVICT)", cold_frames_now());
            }
        }
    }

    /// The last step while over the line (`XCL_VRAM_COLD_EVICT`, off by default): textures with
    /// views that no bind read for long at the last census leave the shared pages, as those with
    /// no view do; a bind that reads a view of one since brings it back (`placements::
    /// withdraw_cold_now`, `bind::note_table_uses`). Never one never read. Returns the bytes of
    /// the pages only they used.
    pub(super) fn withdraw_cold(&mut self, frame: u32, now: Instant) -> u64 {
        if !super::placements::cold_evict() {
            return 0;
        }
        let frames = &self.frames;
        let cands: Vec<&Looked> = self
            .looked
            .iter()
            .filter(|l| l.seen.mapped && l.seen.by_level && l.withdrawable && l.live_slots.is_some_and(|n| n > 0) && is_cold(l.last, frame, |f| frames.age(f, now)))
            .collect();
        if cands.is_empty() {
            return 0;
        }
        let (taken, empty) = pick_for(&cands, &self.looked, &super::vram::pool_heap_use(), evict_tiles());
        let res: Vec<usize> = taken.iter().map(|&k| cands[k].seen.res).collect();
        let seqs = super::placements::sampled_seqs(&res);
        let picks: Vec<(usize, u64, u32)> = taken.iter().zip(seqs).filter_map(|(&k, s)| s.map(|s| (cands[k].seen.res, s, cands[k].last.unwrap_or(0)))).collect();
        let done = super::placements::withdraw_cold_now(&picks, super::placements::Cold::Cold);
        let tiles: u64 = taken.iter().map(|&k| cands[k]).filter(|c| done.contains(&c.seen.res)).map(|c| c.seen.unique as u64).sum();
        for l in self.looked.iter_mut().filter(|l| res.contains(&l.seen.res)) {
            l.seen.mapped = false;
        }
        let bytes = super::vram::page_bytes_of(tiles);
        if !done.is_empty() {
            crate::xlog_info!("{}", super::placements::cold_line(super::placements::Cold::Cold, (done.len(), bytes, empty)));
        }
        bytes
    }

    /// The step while over the line (`XCL_VRAM_WITHDRAW_VIEWLESS`): textures with no view at the
    /// last census leave the shared pages (`pick`, `placements::withdraw_cold_now`). Returns the
    /// bytes of the pages only they used: they go to cooling once the queues are past the work
    /// before, and free video memory as their heaps empty.
    pub(super) fn withdraw_viewless(&mut self) -> u64 {
        if !super::placements::withdraw_viewless() {
            return 0;
        }
        let cands: Vec<&Looked> = self.looked.iter().filter(|l| l.seen.mapped && l.seen.by_level && l.withdrawable && l.live_slots == Some(0)).collect();
        if cands.is_empty() {
            return 0;
        }
        let (taken, empty) = pick_for(&cands, &self.looked, &super::vram::pool_heap_use(), evict_tiles());
        let res: Vec<usize> = taken.iter().map(|&k| cands[k].seen.res).collect();
        let seqs = super::placements::sampled_seqs(&res);
        let picks: Vec<(usize, u64, u32)> = res.iter().zip(seqs).filter_map(|(&r, s)| s.map(|s| (r, s, 0))).collect();
        let done = super::placements::withdraw_cold_now(&picks, super::placements::Cold::Viewless);
        let tiles: u64 = taken.iter().map(|&k| cands[k]).filter(|c| done.contains(&c.seen.res)).map(|c| c.seen.unique as u64).sum();
        // (taken, or not one to take now: not again before the next census)
        for l in self.looked.iter_mut().filter(|l| res.contains(&l.seen.res)) {
            l.seen.mapped = false;
        }
        let bytes = super::vram::page_bytes_of(tiles);
        if !done.is_empty() {
            crate::xlog_info!("{}", super::placements::cold_line(super::placements::Cold::Viewless, (done.len(), bytes, empty)));
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The census looks at every texture, a chunk of at most the given size at a time.
    #[test]
    fn the_census_walk_visits_all_and_holds_each_lock_for_a_chunk_at_most() {
        let keys: Vec<usize> = (0..10_000).collect();
        let mut calls = Vec::new();
        let out = walk(&keys, PER_LOCK, |k| {
            calls.push(k.len());
            k.to_vec()
        });
        assert_eq!(out, keys, "every key, in order");
        assert!(calls.iter().all(|&n| n <= PER_LOCK), "{calls:?}");
        assert_eq!(calls.len(), 10_000usize.div_ceil(PER_LOCK));
        assert!(PER_LOCK <= 8192);
    }

    /// A stamp's age is from the first look that saw its frame; past the kept looks, the oldest.
    #[test]
    fn a_frames_age_is_from_the_first_look_that_saw_it() {
        let t0 = Instant::now();
        let s = Duration::from_secs;
        let mut f = Frames::default();
        f.note(10, t0);
        f.note(10, t0 + s(1));
        f.note(40, t0 + s(2));
        f.note(70, t0 + s(3));
        assert_eq!(f.age(10, t0 + s(13)), s(13));
        assert_eq!(f.age(20, t0 + s(13)), s(11), "between looks: the next look");
        assert_eq!(f.age(5, t0 + s(13)), s(13), "older than every look: the oldest");
        assert_eq!(f.age(99, t0 + s(13)), s(13), "newer than every look kept: the oldest is all known (a test only)");
    }

    /// Cold takes both the frames and the seconds; never read is never cold.
    #[test]
    fn cold_needs_frames_and_seconds_and_a_stamp() {
        let old = |_| Duration::from_secs(60);
        let young = |_| Duration::from_secs(1);
        assert!(is_cold(Some(100), 100 + cold_frames(), old));
        assert!(!is_cold(Some(100), 100 + cold_frames() - 1, old), "too few frames");
        assert!(!is_cold(Some(100), 100 + cold_frames(), young), "too few seconds");
        assert!(!is_cold(None, 10_000, old), "never stamped");
    }

    /// The thrash guard doubles the cold frames past one fast restore in ten, from 10 withdrawn.
    #[test]
    fn the_thrash_guard_needs_more_than_one_fast_restore_in_ten() {
        assert!(!thrashing(9, 9), "too few to say");
        assert!(!thrashing(10, 1));
        assert!(thrashing(10, 2));
        assert!(!thrashing(100, 10));
        assert!(thrashing(100, 11));
    }

    /// Heaps nothing else holds pages of go first (they empty), then the fewest pinned, the
    /// largest first, within the budget.
    #[test]
    fn the_pick_empties_heaps_with_nothing_pinned_first() {
        let t = |res, heaps: Vec<(u32, u32)>| Looked { seen: Seen { res, by_level: true, mapped: true, unique: heaps.iter().map(|h| h.1).sum(), heaps, ..Default::default() }, live_slots: Some(0), withdrawable: true, ..Default::default() };
        // heap 1: 10 in use, all of candidates 1 and 2; heap 2: 100 in use, 40 of candidate 3;
        // heap 3: 50 in use, 50 of candidate 4 and none else
        let cands = [t(1, vec![(1, 4)]), t(2, vec![(1, 6)]), t(3, vec![(2, 40)]), t(4, vec![(3, 50)]), t(5, vec![])];
        let refs: Vec<&Looked> = cands.iter().collect();
        let heaps = [(0, 1, 256, 10), (0, 2, 256, 100), (0, 3, 256, 50)];
        let (taken, empty) = pick(&refs, &heaps, 1_000);
        let res: Vec<usize> = taken.iter().map(|&k| refs[k].seen.res).collect();
        assert_eq!(res, [4, 2, 1, 3], "heaps 3 and 1 have nothing pinned (largest first), then heap 2; one with no pages of its own is not taken");
        assert_eq!(empty, 2);
        let (taken, empty) = pick(&refs, &heaps, 50);
        assert_eq!(taken.iter().map(|&k| refs[k].seen.res).collect::<Vec<_>>(), [4], "the budget is reached");
        assert_eq!(empty, 1);
        let (taken, empty) = pick(&refs, &heaps, 55);
        assert_eq!(taken.len(), 2, "one more, past the budget by its size at most");
        assert_eq!(empty, 1, "heap 1 keeps candidate 1's pages");
    }

    /// `XCL_VRAM_WITHDRAW_HELPS_HEAP`: only candidates on a heap that can then go back are taken
    /// (nothing kept there but pages the compaction may move, at most half pinned), heap by heap;
    /// a candidate whose pages would only leave a hole stays.
    #[test]
    fn the_helping_pick_takes_only_what_lets_a_heap_go_back() {
        let t = |res, heaps: Vec<(u32, u32)>, ok: bool, live: Option<u32>| Looked { seen: Seen { res, by_level: true, mapped: true, unique: heaps.iter().map(|h| h.1).sum(), heaps, ..Default::default() }, live_slots: live, withdrawable: ok, ..Default::default() };
        // heap 1: 10 in use, all of candidates 1 and 2 (empties); heap 2: 100 in use, 40 of
        // candidate 3, the rest unknown (kept); heap 3: 50 in use, 20 of candidate 4 and 30 of
        // texture 6, which may move (helped); heap 4: 40 in use, 10 of candidate 5 and 30 of
        // texture 7, which may not (kept); heap 5: 64 in use, 4 of candidate 8, 60 of texture 9
        // that may move (over half pinned: kept)
        let looked = [
            t(1, vec![(1, 4)], true, Some(0)),
            t(2, vec![(1, 6)], true, Some(0)),
            t(3, vec![(2, 40)], true, Some(0)),
            t(4, vec![(3, 20)], true, Some(0)),
            t(5, vec![(4, 10)], true, Some(0)),
            t(6, vec![(3, 30)], true, Some(2)),
            t(7, vec![(4, 30)], false, Some(2)),
            t(8, vec![(5, 4)], true, Some(0)),
            t(9, vec![(5, 60)], true, Some(2)),
        ];
        let cands: Vec<&Looked> = looked.iter().filter(|l| l.live_slots == Some(0)).collect();
        let heaps = [(0, 1, 64, 10), (0, 2, 256, 100), (0, 3, 64, 50), (0, 4, 64, 40), (0, 5, 64, 64)];
        let (taken, empty) = pick_helping(&cands, &looked, &heaps, 1_000);
        let res: Vec<usize> = taken.iter().map(|&k| cands[k].seen.res).collect();
        assert_eq!(res, [2, 1, 4], "heap 1 empties (largest first), heap 3 is left to the compaction; heaps 2, 4 and 5 keep theirs");
        assert_eq!(empty, 1);
        let (taken, _) = pick_helping(&cands, &looked, &heaps, 6);
        assert_eq!(taken.iter().map(|&k| cands[k].seen.res).collect::<Vec<_>>(), [2], "the budget is reached");
        // the old pick takes them all, holes or not
        assert_eq!(pick(&cands, &heaps, 1_000).0.len(), 6);
    }

    /// `XCL_VRAM_PRIORITY=2`: a heap goes LOW only when every tile in use there is a page of its
    /// own of a texture with no view or cold.
    #[test]
    fn a_heap_is_low_only_with_nothing_but_idle_textures_pages() {
        let t = |res, heaps: Vec<(u32, u32)>, live: Option<u32>, last: Option<u32>| Looked { seen: Seen { res, by_level: true, mapped: true, unique: heaps.iter().map(|h| h.1).sum(), heaps, ..Default::default() }, live_slots: live, last, withdrawable: true };
        let looked = [
            t(1, vec![(1, 4), (2, 3)], Some(0), None), // no view
            t(2, vec![(1, 6)], Some(1), Some(5)),       // cold
            t(3, vec![(2, 5)], Some(1), Some(999)),     // read lately
            t(4, vec![(3, 8)], Some(0), None),
        ];
        let heaps = [(0, 1, 64, 10), (0, 2, 64, 8), (0, 3, 64, 9), (0, 4, 64, 0)];
        let levels = heap_levels(&looked, &heaps, 1_000, |_| Duration::from_secs(60));
        assert_eq!(levels, [(0, 1, true), (0, 2, false), (0, 3, false)], "heap 2 has a texture read lately, heap 3 a tile no idle texture holds; an empty heap is left alone");
    }

    /// The census counts each texture once, in the first of: no view, never read, cold.
    #[test]
    fn the_census_counts_by_view_and_use() {
        let t = |res, unique, live, last, ok| Looked { seen: Seen { res, by_level: true, mapped: true, unique, counted: unique + 1, ..Default::default() }, live_slots: live, last, withdrawable: ok };
        let looked = [t(1, 10, Some(0), Some(5), true), t(2, 20, Some(2), None, false), t(3, 30, Some(1), Some(5), true), t(4, 40, Some(1), Some(995), false), t(5, 50, None, None, false)];
        let c = counts(&looked, 1_000, |_| Duration::from_secs(60));
        assert_eq!(c.all, [5, 150]);
        assert_eq!(c.counted, 155);
        assert_eq!(c.no_view, [1, 10]);
        assert_eq!(c.never, [2, 70], "never read, and not known (no shared heap)");
        assert_eq!(c.cold, [1, 30]);
        assert_eq!(c.withdrawable, 2);
        let line = census_line(&c);
        assert!(line.starts_with("vram census: sampled-by-level textures 5, unique pages 9 MB (of 9 MB counted per texture); no view 1 (0 MB)"), "{line}");
    }
}

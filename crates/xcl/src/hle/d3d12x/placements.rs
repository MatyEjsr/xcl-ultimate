//! The live placements of the title's textures on video memory shared by address (`vram`): each
//! PC texture, the title pages it has (`vram::owned_pages`: tile i on the page at `start + i *
//! 64 KiB`), its kind and when it came. Two textures on the same pages share video memory as on
//! the console – what one is written with, the other shows.
//!
//! `XCL_PLACE_CHECK=1` logs placements over the pages of a live texture (the first 32 in full)
//! and counts them every 2 s, by how their pages lie and by kind.
//!
//! A placement over other pages of a live target supersedes it (`supersedes`; `XCL_PLACE_RETIRE=0`
//! turns it off): what is uploaded into or drawn to the newer one then no longer shows in the
//! older one's tiles. Its tiles leave the shared pages once the queues are past the work submitted
//! before (`late_release::hold_unmap`), and come back when the title uses it again (a barrier or a
//! copy of it: `note_use`) or releases the newer ones over it while it still holds it.
//!
//! A target the title holds whose own pages it unmapped all leaves the shared pages too
//! (withdrawn: `XCL_VRAM_WITHDRAW_UNMAPPED`), and so does a sampled texture kept in step with the
//! title's memory whose memory it unmapped, decommitted or freed (`XCL_VRAM_WITHDRAW_SAMPLED`,
//! the textures made for views by address among them). A withdrawn sampled texture comes back,
//! and goes up whole, when the title maps memory under it again, uses it (`note_use`), makes a
//! view of it by address (`restore_sampled`), or writes its memory (its upload: `restore_sampled`).
//!
//! While video memory is over the governor's line, a sampled texture no view names (`Cold::
//! Viewless`, `XCL_VRAM_WITHDRAW_VIEWLESS`) leaves the shared pages too, its title memory still
//! mapped (`withdraw_cold_now`): no T# can sample it, since a T# samples whatever its index in the
//! shared view heap names now. It comes back, up whole, with a view made of it (`view_named`), a
//! use (`note_use`), or its upload (`restore_sampled`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::{ID3D12Resource, D3D12_RESOURCE_DESC};

/// What the GPU does with a placed texture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// a render target, depth buffer or UAV texture (`vram::gpu_owned`)
    Target,
    /// sampled: kept in step with the title's memory (`title_textures`)
    Sampled,
}

impl Kind {
    fn word(self) -> &'static str {
        match self {
            Kind::Target => "target",
            Kind::Sampled => "sampled",
        }
    }
}

/// Where a placement's video memory is: the title's pages of a device, or an arena (`vram`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Backing {
    Pages(usize),
    Arena(u64),
}

/// The PC description of a placed texture, for the log.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(super) struct Desc {
    pub width: u64,
    pub height: u32,
    pub depth: u16,
    pub mips: u16,
    pub format: i32,
    pub flags: i32,
}

impl Desc {
    pub(super) fn of(d: &D3D12_RESOURCE_DESC) -> Desc {
        Desc { width: d.Width, height: d.Height, depth: d.DepthOrArraySize, mips: d.MipLevels, format: d.Format.0, flags: d.Flags.0 }
    }

    /// Whether a reserved texture of this description has the texels of one of `other`'s on the
    /// same tiles: the same size and levels and a texel of the same size (e.g. R9G9B9E5 sampled
    /// over an R32_UINT UAV target).
    pub(super) fn same_texels(&self, other: &Desc) -> bool {
        let plain = |f: i32| !matches!(f, 0 | 5..=8 | 66 | 68..=84 | 94..=99) && f < 100;
        let texel = |f: i32| super::targets::texel_bytes(windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f));
        (self.width, self.height, self.depth, self.mips) == (other.width, other.height, other.depth, other.mips)
            && (self.format == other.format || (plain(self.format) && plain(other.format) && texel(self.format) == texel(other.format)))
    }
}

impl std::fmt::Display for Desc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}x{} format {} flags {:#x} {} mips", self.width, self.height, self.depth, self.format, self.flags, self.mips)
    }
}

#[derive(Clone, Debug)]
struct Placement {
    /// the title address it was placed at (`vram::canonical_va`)
    va: usize,
    /// its title pages `[start, end)` (none of its own: `start == end`)
    start: usize,
    end: usize,
    backing: Backing,
    kind: Kind,
    seq: u64,
    at: Instant,
    desc: Desc,
    /// the title released it: it goes on the PC once the GPU is past it (`late_release`)
    released: bool,
    /// false: superseded, its tiles off the shared pages (or about to be)
    mapped: bool,
    /// the newer placements it is superseded by
    under: Vec<usize>,
    /// the older ones it supersedes
    over: Vec<usize>,
    /// its own pages the title unmapped since it was placed (`Registry::title_pages`): one bit a
    /// 64 KiB page of `[start, end)`; None: none
    gone: Option<Vec<u64>>,
    /// the bits set in `gone`
    gone_pages: usize,
    /// off the shared pages because the title unmapped all its own pages (not superseded: `under`
    /// is empty); it comes back when the title maps a page under it or uses it
    withdrawn: bool,
    /// withdrawn by the governor with its title memory mapped (`withdraw_cold`): why, when, and
    /// (`Cold::Cold`) the latest frame a bind read a view of it at then
    cold: Option<(Cold, Instant, u32)>,
    /// it came back within `cold_bar` of a withdrawal by the governor: not taken again
    barred: bool,
    /// when it was last withdrawn (any way), for the governor's residency line (`note_back`)
    withdrawn_at: Option<Instant>,
}

/// Why the governor took a sampled texture off the shared pages with its title memory mapped
/// (`Registry::withdraw_cold`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Cold {
    /// no index of the shared view heap names it (`XCL_VRAM_WITHDRAW_VIEWLESS`)
    Viewless,
    /// no bind read a view of it for long (`XCL_VRAM_COLD_EVICT`)
    Cold,
}

/// What brought a texture the governor withdrew back (`Registry::use_again_how`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum How {
    /// a view made of it (`view_named`)
    View,
    /// a copy, a barrier or a descriptor table of the title's (`note_use`)
    Use,
    /// its upload, or a view of it by address (`restore_sampled`)
    Upload,
}

/// Whether a placement of this kind and backing can be withdrawn when the title unmaps its pages:
/// a target on the shared pages, and a sampled texture on them with `sampled`
/// (`XCL_VRAM_WITHDRAW_SAMPLED`).
fn withdrawable(kind: Kind, backing: Backing, sampled: bool) -> bool {
    matches!(backing, Backing::Pages(_)) && (kind == Kind::Target || sampled && kind == Kind::Sampled)
}

impl Placement {
    /// Its own 64 KiB pages.
    fn pages(&self) -> usize {
        (self.end - self.start) / PAGE
    }

    /// Whether the title unmapped every one of its own pages (at least one).
    fn all_gone(&self) -> bool {
        self.gone_pages != 0 && self.gone_pages == self.pages()
    }

    /// Mark its own pages in `[lo, hi)` unmapped (`gone`) or mapped again; returns whether any
    /// bit changed.
    fn mark(&mut self, lo: usize, hi: usize, gone: bool) -> bool {
        let (a, b) = (lo.max(self.start), hi.min(self.end));
        if a >= b || (!gone && self.gone.is_none()) {
            return false;
        }
        let n = self.pages();
        let bits = self.gone.get_or_insert_with(|| vec![0u64; n.div_ceil(64)]);
        let mut changed = false;
        for i in (a - self.start) / PAGE..(b - self.start).div_ceil(PAGE).min(n) {
            let (w, m) = (i / 64, 1u64 << (i % 64));
            if (bits[w] & m != 0) != gone {
                bits[w] ^= m;
                changed = true;
                if gone {
                    self.gone_pages += 1;
                } else {
                    self.gone_pages -= 1;
                }
            }
        }
        if self.gone_pages == 0 {
            self.gone = None;
        }
        changed
    }
}

/// the title's pages (`vram`'s 64 KiB)
const PAGE: usize = 0x1_0000;

/// How a newer placement's pages lie to an older one's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Overlap {
    /// the same pages: one memory under two descriptions
    Same,
    /// all its pages are the older one's
    Inside,
    /// all the older one's pages are its
    Around,
    /// some of each one's pages are the other's
    Partial,
}

impl Overlap {
    fn words(self) -> &'static str {
        match self {
            Overlap::Same => "on the same pages as",
            Overlap::Inside => "inside",
            Overlap::Around => "around",
            Overlap::Partial => "partly over",
        }
    }
}

/// How placement `new`'s pages lie to `old`'s (None: they share no video memory). Placements at
/// one address share their tiles past their own pages too (`vram::Pages::extra_pages`).
fn overlap(new: &Placement, old: &Placement) -> Option<Overlap> {
    if new.backing != old.backing {
        return None;
    }
    let shared = new.start < old.end && old.start < new.end;
    if !shared && new.va != old.va {
        return None;
    }
    Some(if (new.start, new.end) == (old.start, old.end) {
        Overlap::Same
    } else if old.start <= new.start && new.end <= old.end {
        Overlap::Inside
    } else if new.start <= old.start && old.end <= new.end {
        Overlap::Around
    } else {
        Overlap::Partial
    })
}

/// Whether a newer placement lying `overlap` to an older one supersedes it: a target the title
/// still holds, mapped, on the title's pages (an arena has no tiles to unmap), and on other pages
/// than the newer one (the same pages are one memory under two descriptions, shared as on the
/// console). An older sampled texture is retired by `title_textures` (under a sampled one:
/// `Table::insert`; under a target: `retire_overlapping`).
pub(super) fn supersedes(overlap: Overlap, old_kind: Kind, old_backing: Backing, old_released: bool, old_mapped: bool) -> bool {
    overlap != Overlap::Same && old_kind == Kind::Target && matches!(old_backing, Backing::Pages(_)) && !old_released && old_mapped
}

/// A placement over the pages of an older live one.
#[derive(Clone, Debug)]
pub(super) struct Case {
    pub old: usize,
    pub overlap: Overlap,
    /// (the newer one's, the older one's)
    pub kinds: (Kind, Kind),
    /// placements between them
    pub ago: u64,
    pub ms: u64,
    /// the older one was released by the title and is not gone on the PC yet
    pub released: bool,
    pub old_desc: Desc,
    /// the older one's (address, first page, end of its pages)
    pub old_range: (usize, usize, usize),
    pub old_seq: u64,
    /// the newer one supersedes it
    pub retired: bool,
}

/// the placements are found by the 2 MiB blocks of the title's addresses they cover
const BLOCK_SHIFT: usize = 21;

#[derive(Default)]
struct Registry {
    live: HashMap<usize, Placement>,
    /// block → the placements over it
    blocks: BTreeMap<usize, Vec<usize>>,
    seq: u64,
    /// the superseded and withdrawn ones the title holds (`SUPERSEDED`)
    unmapped: usize,
    /// of them the withdrawn ones (`Registry::title_pages`)
    withdrawn: usize,
    /// of those the sampled ones (`Registry::withdraw_sampled`)
    withdrawn_sampled: usize,
    /// of those the ones the governor withdrew (`Registry::withdraw_cold`)
    cold: usize,
}

/// What a placement found (`Registry::place`).
#[derive(Default)]
struct Placed {
    seq: u64,
    /// with `look`: the older ones on its video memory, oldest first
    cases: Vec<Case>,
    /// the older ones it supersedes
    victims: Vec<usize>,
    /// ones to map again (`Registry::release`)
    remap: Vec<usize>,
}

impl Registry {
    /// The blocks of `p`'s pages and of its address.
    fn blocks_of(p: &Placement) -> std::ops::RangeInclusive<usize> {
        let last = if p.end > p.start { p.end - 1 } else { p.start };
        (p.va.min(p.start) >> BLOCK_SHIFT)..=(last.max(p.va) >> BLOCK_SHIFT)
    }

    /// The live placements but `p` itself that share video memory with `p`.
    fn over(&self, res: usize, p: &Placement) -> Vec<(usize, Overlap)> {
        let mut out: Vec<(usize, Overlap)> = Vec::new();
        for b in Self::blocks_of(p) {
            for &o in self.blocks.get(&b).into_iter().flatten() {
                if o == res || out.iter().any(|&(k, _)| k == o) {
                    continue;
                }
                if let Some(ov) = self.live.get(&o).and_then(|old| overlap(p, old)) {
                    out.push((o, ov));
                }
            }
        }
        out
    }

    /// Texture `res` placed; with `look`, the older live ones it shares video memory with, and
    /// with `retire` the ones it supersedes (`supersedes`).
    #[allow(clippy::too_many_arguments)]
    fn place(&mut self, res: usize, va: usize, (start, end): (usize, usize), backing: Backing, kind: Kind, desc: Desc, now: Instant, look: bool, retire: bool) -> Placed {
        // (an object's address again: the one before went without a word)
        let remap = self.remove(res).unwrap_or_default();
        self.seq += 1;
        let mut p = Placement { va, start, end: end.max(start), backing, kind, seq: self.seq, at: now, desc, released: false, mapped: true, under: Vec::new(), over: Vec::new(), gone: None, gone_pages: 0, withdrawn: false, cold: None, barred: false, withdrawn_at: None };
        let found = if look || retire { self.over(res, &p) } else { Vec::new() };
        let mut out = Placed { seq: self.seq, remap, ..Default::default() };
        for &(o, overlap) in &found {
            let Some(old) = self.live.get_mut(&o) else { continue };
            let same_view = p.desc.format != 0 && p.va == old.va && p.desc.same_texels(&old.desc);
            let retired = retire && !same_view && supersedes(overlap, old.kind, old.backing, old.released, old.mapped);
            if look {
                out.cases.push(Case {
                    old: o,
                    overlap,
                    kinds: (kind, old.kind),
                    ago: p.seq - old.seq,
                    ms: now.saturating_duration_since(old.at).as_millis() as u64,
                    released: old.released,
                    old_desc: old.desc,
                    old_range: (old.va, old.start, old.end),
                    old_seq: old.seq,
                    retired,
                });
            }
            if retired {
                old.mapped = false;
                old.under.push(res);
                p.over.push(o);
                self.unmapped += 1;
                out.victims.push(o);
            }
        }
        out.cases.sort_by_key(|c| c.old_seq);
        out.victims.sort_by_key(|o| self.live.get(o).map_or(0, |q| q.seq));
        for b in Self::blocks_of(&p) {
            self.blocks.entry(b).or_default().push(res);
        }
        self.live.insert(res, p);
        out
    }

    /// The title released `res`; it stays until it is gone on the PC (`remove`). Returns the older
    /// ones it superseded that are to be mapped again: the title holds them, and no other newer one
    /// it holds lies over other pages of them (those supersede them from now on).
    fn release(&mut self, res: usize) -> Vec<usize> {
        let Some(p) = self.live.get_mut(&res).filter(|p| !p.released) else { return Vec::new() };
        p.released = true;
        if !p.mapped {
            // (its tiles go with it: `vram::forget`)
            self.unmapped -= 1;
            if std::mem::take(&mut p.withdrawn) {
                self.withdrawn -= 1;
                if p.kind == Kind::Sampled {
                    self.withdrawn_sampled -= 1;
                    note_withdrawn_sampled(res, false);
                }
                if let Some((why, ..)) = p.cold.take() {
                    self.cold -= 1;
                    note_cold(res, false);
                    if why == Cold::Cold {
                        for i in super::console_heap::naming(res) {
                            super::console_heap::clear_evicted(i);
                        }
                    }
                }
            }
        }
        let (over, under) = (std::mem::take(&mut p.over), std::mem::take(&mut p.under));
        for n in under {
            if let Some(q) = self.live.get_mut(&n) {
                q.over.retain(|&r| r != res);
            }
        }
        let mut remap = Vec::new();
        for o in over {
            let Some(old) = self.live.get_mut(&o) else { continue };
            old.under.retain(|&r| r != res);
            if !old.under.is_empty() || old.released || old.mapped {
                continue;
            }
            let old = old.clone();
            let newer: Vec<usize> = self
                .over(o, &old)
                .into_iter()
                .filter(|&(n, ov)| ov != Overlap::Same && self.live.get(&n).is_some_and(|q| q.seq > old.seq && !q.released))
                .map(|(n, _)| n)
                .collect();
            for n in &newer {
                if let Some(q) = self.live.get_mut(n) {
                    q.over.push(o);
                }
            }
            if let Some(old) = self.live.get_mut(&o) {
                if !newer.is_empty() {
                    old.under = newer;
                } else if old.all_gone() && old.kind == Kind::Target && withdraw_unmapped() {
                    // (the title unmapped all its pages meanwhile: it stays off them, withdrawn)
                    old.withdrawn = true;
                    self.withdrawn += 1;
                } else {
                    old.mapped = true;
                    self.unmapped -= 1;
                    remap.push(o);
                }
            }
        }
        remap
    }

    /// `res` is gone on the PC (None: it was not here); what to map again, as `release`.
    fn remove(&mut self, res: usize) -> Option<Vec<usize>> {
        let remap = self.release(res);
        let p = self.live.remove(&res)?;
        for b in Self::blocks_of(&p) {
            if let Some(v) = self.blocks.get_mut(&b) {
                v.retain(|&r| r != res);
                if v.is_empty() {
                    self.blocks.remove(&b);
                }
            }
        }
        Some(remap)
    }

    /// The title uses superseded `res` again: it is mapped again (the title shares the memory, as
    /// the console lets it). Returns the newer ones it was superseded by (none: it was not).
    #[cfg(test)]
    fn use_again(&mut self, res: usize) -> Vec<usize> {
        self.use_again_any(res).unwrap_or_default()
    }

    /// `use_again` for a superseded or withdrawn `res`: Some(the newer ones it was superseded
    /// by – none for a withdrawn one) when it goes back on the shared pages, None when it was on
    /// them (or released).
    fn use_again_any(&mut self, res: usize) -> Option<Vec<usize>> {
        self.use_again_how(res, How::Use)
    }

    /// `use_again_any`, with what brought it back (`how`) counted for one the governor withdrew:
    /// one back within `cold_bar` of its withdrawal is not taken again (`barred`).
    fn use_again_how(&mut self, res: usize, how: How) -> Option<Vec<usize>> {
        let p = self.live.get_mut(&res).filter(|p| !p.mapped && !p.released)?;
        p.mapped = true;
        self.unmapped -= 1;
        if std::mem::take(&mut p.withdrawn) {
            note_back(p.withdrawn_at.take(), match how {
                How::Use => 1,
                How::View => 2,
                How::Upload => 3,
            });
            self.withdrawn -= 1;
            if p.kind == Kind::Sampled {
                self.withdrawn_sampled -= 1;
                note_withdrawn_sampled(res, false);
                // (what is unmapped under it is not known from here on: a later unmap is looked
                // at afresh)
                p.gone = None;
                p.gone_pages = 0;
            }
            if let Some((why, at, _)) = p.cold.take() {
                self.cold -= 1;
                note_cold(res, false);
                // (a bind reading an index that named it would bring it back again: not any more)
                if why == Cold::Cold {
                    for i in super::console_heap::naming(res) {
                        super::console_heap::clear_evicted(i);
                    }
                }
                let after = at.elapsed();
                p.barred |= after < cold_bar();
                note_cold_restored(why, how, after);
            }
        }
        let under = std::mem::take(&mut p.under);
        for n in &under {
            if let Some(q) = self.live.get_mut(n) {
                q.over.retain(|&r| r != res);
            }
        }
        Some(under)
    }

    /// The title unmapped (`gone`) or mapped pages at the addresses of `ranges` (`[lo, hi)`, each
    /// within one 2 MiB block or a few). A GPU-owned target on the shared pages the title still
    /// holds whose own pages are all unmapped now is withdrawn: returned first, its tiles to
    /// leave the shared pages once the queues are past the work before (`late_release`). A
    /// withdrawn one with a page mapped again under it goes back on them: returned second, to
    /// be mapped again before the title's next submit. Superseded ones only keep count.
    #[cfg(test)]
    fn title_pages(&mut self, ranges: &[(usize, usize)], gone: bool, withdraw: bool) -> (Vec<usize>, Vec<usize>) {
        let (out, back, _) = self.title_pages_with(ranges, gone, withdraw, false);
        (out, back)
    }

    /// `title_pages`, with `sampled` (`XCL_VRAM_WITHDRAW_SAMPLED`) for sampled textures on the
    /// shared pages too: their pages are marked, one withdrawn goes back with a page mapped under
    /// it (second), and one whose own pages are all unmapped now is returned third with its
    /// sequence number, to be withdrawn once `title_textures` says it may (`withdraw_sampled`).
    fn title_pages_with(&mut self, ranges: &[(usize, usize)], gone: bool, withdraw: bool, sampled: bool) -> (Vec<usize>, Vec<usize>, Vec<(usize, u64)>) {
        let (mut out, mut back, mut maybe) = (Vec::new(), Vec::new(), Vec::new());
        let mut seen: Vec<usize> = Vec::new();
        for &(lo, hi) in ranges {
            if hi <= lo {
                continue;
            }
            seen.clear();
            for b in (lo >> BLOCK_SHIFT)..=((hi - 1) >> BLOCK_SHIFT) {
                for &o in self.blocks.get(&b).into_iter().flatten() {
                    if seen.contains(&o) {
                        continue;
                    }
                    seen.push(o);
                    let Some(p) = self.live.get_mut(&o) else { continue };
                    if p.released || !withdrawable(p.kind, p.backing, sampled) || !p.mark(lo, hi, gone) {
                        continue;
                    }
                    if gone && withdraw && p.mapped && p.all_gone() {
                        if p.kind == Kind::Sampled {
                            maybe.push((o, p.seq));
                            continue;
                        }
                        p.mapped = false;
                        p.withdrawn = true;
                        p.withdrawn_at = Some(Instant::now());
                        self.unmapped += 1;
                        self.withdrawn += 1;
                        out.push(o);
                    } else if !gone && p.withdrawn {
                        note_back(p.withdrawn_at.take(), 0);
                        p.mapped = true;
                        p.withdrawn = false;
                        self.unmapped -= 1;
                        self.withdrawn -= 1;
                        if p.kind == Kind::Sampled {
                            self.withdrawn_sampled -= 1;
                            note_withdrawn_sampled(o, false);
                        }
                        // (one the governor withdrew whose memory the title unmapped and maps
                        // again meanwhile)
                        if p.cold.take().is_some() {
                            self.cold -= 1;
                            note_cold(o, false);
                        }
                        back.push(o);
                    }
                }
            }
        }
        (out, back, maybe)
    }

    /// Sampled texture `res` (placement `seq`, on the shared pages, held by the title, mapped)
    /// leaves the shared pages, withdrawn: with `all_gone`, only if the title's unmapping of its
    /// own pages still stands (`title_pages_with`). Returns whether it did.
    fn withdraw_sampled(&mut self, res: usize, seq: u64, all_gone: bool) -> bool {
        let Some(p) = self.live.get_mut(&res) else { return false };
        if p.seq != seq || p.kind != Kind::Sampled || p.released || !p.mapped || p.withdrawn || !matches!(p.backing, Backing::Pages(_)) || (all_gone && !p.all_gone()) {
            return false;
        }
        if !all_gone {
            // (its memory decommitted or freed: no page event marked its pages; all of them are
            // gone, so a physical page mapped under it later brings it back, `title_pages_with`)
            let (start, end) = (p.start, p.end);
            p.mark(start, end, true);
        }
        p.mapped = false;
        p.withdrawn = true;
        p.withdrawn_at = Some(Instant::now());
        self.unmapped += 1;
        self.withdrawn += 1;
        self.withdrawn_sampled += 1;
        note_withdrawn_sampled(res, true);
        true
    }

    /// Sampled texture `res` (placement `seq`, on the shared pages, held by the title, mapped,
    /// not barred) leaves the shared pages for `why`, its title memory still mapped: unlike
    /// `withdraw_sampled` none of its pages is marked gone (the title unmapped none), so a page
    /// event does not bring it back – a view, a use or its upload does. Returns whether it did.
    fn withdraw_cold(&mut self, res: usize, seq: u64, why: Cold, stamp: u32, now: Instant) -> bool {
        let Some(p) = self.live.get_mut(&res) else { return false };
        if p.seq != seq || p.kind != Kind::Sampled || p.released || !p.mapped || p.withdrawn || p.barred || !matches!(p.backing, Backing::Pages(_)) {
            return false;
        }
        p.mapped = false;
        p.withdrawn = true;
        p.withdrawn_at = Some(now);
        p.cold = Some((why, now, stamp));
        self.unmapped += 1;
        self.withdrawn += 1;
        self.withdrawn_sampled += 1;
        self.cold += 1;
        note_withdrawn_sampled(res, true);
        note_cold(res, true);
        true
    }

    /// The title addresses that nothing may back for placement `res` (placement `seq`, else none)
    /// to be withdrawn: its first and last own page (`every`: each of its own pages), and its first
    /// bytes when they lie on a page before its own (its address not 64 KiB aligned: on GFX10 a
    /// texture's smallest levels come first, there, and the title may still sample them). `every`
    /// for a withdrawal no page event stands behind (`withdraw_sampled` without `all_gone`): its
    /// unmapped ranges say only that the title unmapped memory around it, not that a page between
    /// its first and last is gone.
    fn must_be_gone(&self, res: usize, seq: u64, every: bool) -> Vec<usize> {
        let Some(p) = self.live.get(&res).filter(|p| p.seq == seq && p.end > p.start) else { return Vec::new() };
        let mut at = if every { (p.start..p.end).step_by(PAGE).collect() } else { vec![p.start, p.end - 1] };
        if p.va < p.start {
            at.push(p.va);
        }
        at
    }

    /// The sampled textures on the shared pages, held and mapped, with own pages all inside
    /// `ranges` (sorted, those touching joined: `join_ranges`): (texture, sequence number, its own
    /// pages `[start, end)`).
    fn sampled_within(&self, ranges: &[(usize, usize)]) -> Vec<(usize, u64, usize, usize)> {
        let mut out: Vec<(usize, u64, usize, usize)> = Vec::new();
        let mut seen: HashSet<usize> = HashSet::new();
        for &(lo, hi) in ranges {
            if hi <= lo {
                continue;
            }
            for b in (lo >> BLOCK_SHIFT)..=((hi - 1) >> BLOCK_SHIFT) {
                for &o in self.blocks.get(&b).into_iter().flatten() {
                    let Some(p) = self.live.get(&o) else { continue };
                    if p.kind != Kind::Sampled || p.released || !p.mapped || p.end <= p.start || !matches!(p.backing, Backing::Pages(_)) {
                        continue;
                    }
                    if lo <= p.start && p.end <= hi && seen.insert(o) {
                        out.push((o, p.seq, p.start, p.end));
                    }
                }
            }
        }
        out
    }

    /// `SUPERSEDED`, `SUPERSEDED_BY_PLACEMENT` and `WITHDRAWN_SAMPLED` from the counts now.
    fn publish(&self) {
        SUPERSEDED.store(self.unmapped, Ordering::Relaxed);
        SUPERSEDED_BY_PLACEMENT.store(self.unmapped - self.withdrawn, Ordering::Relaxed);
        WITHDRAWN_SAMPLED.store(self.withdrawn_sampled, Ordering::Relaxed);
        COLD_WITHDRAWN.store(self.cold, Ordering::SeqCst);
    }

    /// The withdrawn ones by why, each (textures, own pages): [targets whose pages the title
    /// unmapped, sampled textures whose pages the title unmapped, sampled textures the governor
    /// withdrew (no view, or cold)].
    fn withdrawn_split(&self) -> [(usize, usize); 3] {
        let mut out = [(0, 0); 3];
        for p in self.live.values().filter(|p| p.withdrawn) {
            let k = if p.kind != Kind::Sampled { 0 } else if p.cold.is_none() { 1 } else { 2 };
            out[k].0 += 1;
            out[k].1 += p.pages();
        }
        out
    }

    /// The withdrawn ones (`title_pages`) and their own pages.
    fn withdrawn_pages(&self) -> (usize, usize) {
        self.live.values().filter(|p| p.withdrawn).fold((0, 0), |(n, pages), p| (n + 1, pages + p.pages()))
    }

    /// The withdrawn sampled ones and their own pages.
    fn withdrawn_sampled_pages(&self) -> (usize, usize) {
        self.live.values().filter(|p| p.withdrawn && p.kind == Kind::Sampled).fold((0, 0), |(n, pages), p| (n + 1, pages + p.pages()))
    }

    /// Whether a placement on the shared pages the title holds was placed at address `va` (its
    /// tiles past its own pages are keyed by that address: `vram::Pages::extra_pages`).
    fn on_pages_at(&self, va: usize) -> bool {
        self.blocks.get(&(va >> BLOCK_SHIFT)).into_iter().flatten().any(|o| {
            self.live.get(o).is_some_and(|p| p.va == va && !p.released && matches!(p.backing, Backing::Pages(_)))
        })
    }

    /// Whether `res` is superseded (its tiles are to leave the shared pages).
    fn superseded(&self, res: usize) -> bool {
        self.live.get(&res).is_some_and(|p| !p.mapped && !p.released)
    }
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

thread_local! {
    /// This thread holds `REGISTRY` (`lock`).
    static REGISTRY_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `REGISTRY` locked by this thread: `REGISTRY_HELD` set while it is.
struct Locked(std::sync::MutexGuard<'static, Option<Registry>>);

impl std::ops::Deref for Locked {
    type Target = Option<Registry>;
    fn deref(&self) -> &Option<Registry> {
        &self.0
    }
}

impl std::ops::DerefMut for Locked {
    fn deref_mut(&mut self) -> &mut Option<Registry> {
        &mut self.0
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        REGISTRY_HELD.with(|h| h.set(false));
    }
}

/// Locks `REGISTRY`. The lock is not reentrant: a thread that holds it and locks it again (a COM
/// reference released under it whose release reaches `released`/`gone`) would wait for itself
/// for good. Debug builds stop there instead.
fn lock() -> Locked {
    debug_assert!(
        !REGISTRY_HELD.with(|h| h.get()),
        "placements: REGISTRY locked again by the thread that holds it (a resource released under the lock?)"
    );
    let g = REGISTRY.lock().unwrap();
    REGISTRY_HELD.with(|h| h.set(true));
    Locked(g)
}

/// `XCL_PLACE_CHECK=1`: placements over the pages of live ones logged and counted.
pub(super) fn check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_PLACE_CHECK").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: XCL_PLACE_CHECK=1 - placements over the pages of live textures are logged (the first 32) and counted every 2 s");
        }
        on
    })
}

/// `XCL_PLACE_RETIRE` (on; `=0` off): a placement over other pages of a live target supersedes it.
pub(super) fn retire() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("XCL_PLACE_RETIRE").is_ok_and(|v| v.trim() == "0");
        if !on {
            crate::xlog_info!("D3D12.X: XCL_PLACE_RETIRE=0 - a target stays on the pages of a newer placement over it");
        }
        on
    })
}

/// superseded and withdrawn placements the title holds (`Registry::unmapped`): with none,
/// `note_use` takes no lock
static SUPERSEDED: AtomicUsize = AtomicUsize::new(0);
/// of them the superseded ones (`any_superseded`: the draws look for them in their descriptor
/// tables; a withdrawn one has no memory under it on the console, so no draw reads it, and it
/// comes back with the title's mapping – no per-draw cost for those)
static SUPERSEDED_BY_PLACEMENT: AtomicUsize = AtomicUsize::new(0);
/// of them the withdrawn sampled ones (`Registry::withdrawn_sampled`): with none, an upload or a
/// view by address takes no lock here (`restore_sampled`)
static WITHDRAWN_SAMPLED: AtomicUsize = AtomicUsize::new(0);
/// The withdrawn sampled textures (those `Registry::withdrawn_sampled` counts), for
/// `restore_sampled`: a view by address of a texture not among them takes no registry lock. A
/// leaf lock: taken alone, or under the registry.
static WITHDRAWN_SAMPLED_SET: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// Sampled texture `res` is withdrawn now (`on`) or not any more (`WITHDRAWN_SAMPLED_SET`).
fn note_withdrawn_sampled(res: usize, on: bool) {
    let mut g = WITHDRAWN_SAMPLED_SET.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    if on {
        set.insert(res);
    } else {
        set.remove(&res);
    }
}

/// of the withdrawn sampled ones those the governor withdrew (`Registry::cold`): with none, a view
/// made takes no lock here (`view_named`)
static COLD_WITHDRAWN: AtomicUsize = AtomicUsize::new(0);
/// The textures the governor withdrew (those `Registry::cold` counts), for `view_named`: a view
/// of a texture not among them takes no registry lock. A leaf lock, as `WITHDRAWN_SAMPLED_SET`.
static COLD_SET: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// The textures the governor is about to withdraw (`withdraw_cold_now`): a view made of one
/// meanwhile takes it out (a veto), and it is not withdrawn. A leaf lock.
static COLD_PENDING: Mutex<Option<HashSet<usize>>> = Mutex::new(None);
/// the textures in `COLD_PENDING` (SeqCst: see `view_named`)
static COLD_PENDING_N: AtomicUsize = AtomicUsize::new(0);
/// Since the last `cold_line`: [withdrawn with no view, withdrawn cold, brought back by a view,
/// by a use, by an upload or a view by address, back within `FAST`, barred]
static COLD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
/// Of the textures withdrawn cold (`XCL_VRAM_COLD_EVICT`) since the start: [withdrawn, back
/// within `FAST`] – the governor's thrash guard (`vram_evict`)
static COLD_TOTALS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (withdrawn cold, of them back within 2 s) since the start.
pub(super) fn cold_totals() -> (u64, u64) {
    (COLD_TOTALS[0].load(Ordering::Relaxed), COLD_TOTALS[1].load(Ordering::Relaxed))
}

/// a texture the governor withdrew back within this is a fast restore (counted)
const FAST: std::time::Duration = std::time::Duration::from_secs(2);

/// Texture `res` the governor withdrew is so now (`on`) or not any more (`COLD_SET`).
fn note_cold(res: usize, on: bool) {
    let mut g = COLD_SET.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    if on {
        set.insert(res);
    } else {
        set.remove(&res);
    }
}

/// One the governor withdrew for `why` came back by `how`, `after` its withdrawal.
fn note_cold_restored(why: Cold, how: How, after: std::time::Duration) {
    if why == Cold::Cold && after < FAST {
        COLD_TOTALS[1].fetch_add(1, Ordering::Relaxed);
    }
    let k = match how {
        How::View => 2,
        How::Use => 3,
        How::Upload => 4,
    };
    COLD_STATS[k].fetch_add(1, Ordering::Relaxed);
    if after < FAST {
        COLD_STATS[5].fetch_add(1, Ordering::Relaxed);
    }
    if after < cold_bar() {
        COLD_STATS[6].fetch_add(1, Ordering::Relaxed);
    }
}

/// `XCL_VRAM_COLD_BAR_S` (30): a texture the governor withdrew that came back within this is not
/// withdrawn again (it is in use: taking it again would only cost its upload).
fn cold_bar() -> std::time::Duration {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_secs(*S.get_or_init(|| std::env::var("XCL_VRAM_COLD_BAR_S").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30)))
}

/// `XCL_VRAM_WITHDRAW_VIEWLESS` (on; `=0` off): while local video memory is over the governor's
/// line, sampled textures whose levels get their pages one by one, kept in step with the title's
/// memory (`title_textures::withdrawable_idle`), that no index of the shared view heap names
/// leave the shared pages (`withdraw_cold_now`): no T# can sample them. They come back, up whole,
/// with a view made of them, a use or their upload; their levels read zeros until it lands, never
/// another texture's bytes. Not without the shared view heap (what names a texture is not known).
pub(super) fn withdraw_viewless() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_WITHDRAW_VIEWLESS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_WITHDRAW_VIEWLESS={} - {}",
            on as u8,
            if on { "while video memory is over the governor's line, sampled textures no view names leave the shared pages until a view, a use or their upload brings them back" } else { "textures no view names keep their pages, as before" }
        );
        on
    })
}

/// Whether the governor has withdrawn any texture now (one atomic load).
pub(super) fn any_cold_withdrawn() -> bool {
    COLD_WITHDRAWN.load(Ordering::SeqCst) != 0
}

/// The governor takes the sampled textures `picks` (texture, placement sequence number) off the
/// shared pages for `why`, with their title memory mapped: those `title_textures` keeps in step
/// with the title's memory with no upload waiting (asked with no lock of this module held), that
/// still have no view when looked at under the registry's lock after they were made pending (a
/// view made meanwhile vetoes them: `view_named`). Their tiles leave once the queues are past the
/// work submitted before (`late_release::hold_unmap`), and go to cooling then. Returns those
/// withdrawn.
///
/// The order with `view_named` (no restore lost): this thread puts a texture in `COLD_PENDING`
/// (SeqCst), then reads what names it; a thread making a view of it names it (the slot), then
/// (SeqCst) looks in `COLD_PENDING`. One of them sees the other: either the view is seen here
/// and the texture stays, or the view's thread takes it out of `COLD_PENDING` (the check below
/// then refuses it) or finds it withdrawn under the registry's lock after this, and brings it
/// back.
///
/// `Cold::Cold` (`XCL_VRAM_COLD_EVICT`): each pick carries the latest frame a bind read a view of
/// it at, at the census; one read since is not taken. The indexes that name it are marked
/// (`console_heap::set_evicted`) before the stamps are read again: a bind stamps, then looks at
/// the marks, so it either is seen here or sees the mark and brings it back (`note_use`).
pub(super) fn withdraw_cold_now(picks: &[(usize, u64, u32)], why: Cold) -> Vec<usize> {
    if picks.is_empty() {
        return Vec::new();
    }
    pend(picks, true);
    std::sync::atomic::fence(Ordering::SeqCst);
    let res: Vec<usize> = picks.iter().map(|p| p.0).collect();
    let ok = super::title_textures::withdrawable_idle(&res);
    let now = Instant::now();
    let victims: Vec<ID3D12Resource> = {
        let mut g = lock();
        let out: Vec<usize> = match g.as_mut() {
            None => Vec::new(),
            Some(r) => {
                let pending = COLD_PENDING.lock().unwrap();
                let still = |m: usize| pending.as_ref().is_some_and(|p| p.contains(&m));
                let mut out: Vec<usize> = picks
                    .iter()
                    .zip(&ok)
                    .filter(|&(&(m, _, stamp), &ok)| ok && still(m) && cold_still(m, why, stamp))
                    .map(|(m, _)| *m)
                    .filter(|&(m, seq, stamp)| r.withdraw_cold(m, seq, why, stamp, now))
                    .map(|m| m.0)
                    .collect();
                drop(pending);
                if why == Cold::Cold {
                    for &m in &out {
                        for i in super::console_heap::naming(m) {
                            super::console_heap::set_evicted(i);
                        }
                    }
                    std::sync::atomic::fence(Ordering::SeqCst);
                    // (read since the check above, before the marks: back now, nothing unmapped yet)
                    out.retain(|&m| {
                        let stamp = picks.iter().find(|p| p.0 == m).map_or(0, |p| p.2);
                        if cold_still(m, why, stamp) {
                            return true;
                        }
                        r.use_again_how(m, How::Use);
                        false
                    });
                }
                r.publish();
                out
            }
        };
        COLD_STATS[if why == Cold::Viewless { 0 } else { 1 }].fetch_add(out.len() as u64, Ordering::Relaxed);
        WITHDRAW_TOTAL[if why == Cold::Viewless { 2 } else { 3 }].fetch_add(out.len() as u64, Ordering::Relaxed);
        if why == Cold::Cold {
            COLD_TOTALS[0].fetch_add(out.len() as u64, Ordering::Relaxed);
        }
        out.iter().filter_map(|&o| unsafe { resource(o) }).collect()
    };
    pend(picks, false);
    let out = victims.iter().map(|v| v.as_raw() as usize).collect();
    for v in victims {
        super::late_release::hold_unmap(v);
    }
    out
}

/// The placement sequence numbers of the sampled textures `res` on the shared pages the title
/// holds, mapped (None: not one now), for `withdraw_cold_now`. One lock.
pub(super) fn sampled_seqs(res: &[usize]) -> Vec<Option<u64>> {
    let g = lock();
    res.iter()
        .map(|r| g.as_ref().and_then(|g| g.live.get(r)).filter(|p| p.kind == Kind::Sampled && !p.released && p.mapped && !p.barred).map(|p| p.seq))
        .collect()
}

/// `picks` are about to be withdrawn (`on`: in `COLD_PENDING`), or not any more (those a view
/// vetoed are out already).
fn pend(picks: &[(usize, u64, u32)], on: bool) {
    let mut g = COLD_PENDING.lock().unwrap();
    let set = g.get_or_insert_with(HashSet::new);
    for &(r, ..) in picks {
        if if on { set.insert(r) } else { set.remove(&r) } {
            if on {
                COLD_PENDING_N.fetch_add(1, Ordering::SeqCst);
            } else {
                COLD_PENDING_N.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

/// Under the registry's lock, after `COLD_PENDING`: whether texture `res` still may be withdrawn
/// for `why` – no index of the shared view heap names it (`Viewless`), or no bind read a view of
/// it since frame `stamp`, the latest the census saw (`Cold`).
fn cold_still(res: usize, why: Cold, stamp: u32) -> bool {
    match why {
        Cold::Viewless => super::console_heap::view_state(res).is_some_and(|(live, _)| live == 0),
        Cold::Cold => super::console_heap::view_state(res).is_some_and(|(_, last)| !stamped_since(last, stamp)),
    }
}

/// Whether a texture whose views were last read at `last` (None: never) was read after frame
/// `stamp`.
fn stamped_since(last: Option<u32>, stamp: u32) -> bool {
    last.is_some_and(|f| f > stamp)
}

/// `XCL_VRAM_COLD_EVICT` (off; `=1` on): while local video memory is over the governor's line,
/// sampled textures as `withdraw_viewless` takes, but with views, that no bind read for
/// `XCL_VRAM_COLD_FRAMES` frames and `XCL_VRAM_COLD_S` seconds leave the shared pages too, and come
/// back as those do or when a bind reads a view of them. Off by default: a bind reads only the
/// first `XCL_VRAM_STAMP_SLOTS` slots of a table, and a shader can read a T# from any memory, so
/// a texture sampled only that way stays black until the title uses, views or writes it.
pub(super) fn cold_evict() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_COLD_EVICT").is_ok_and(|v| v.trim() == "1") && super::console_heap::use_stamps();
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_COLD_EVICT={} - {}",
            on as u8,
            if on { "while video memory is over the governor's line, textures no bind read for long leave the shared pages too (a texture sampled past the stamped slots can stay black until the title uses it)" } else { "textures with views keep their pages (=1 takes cold ones; needs XCL_VRAM_USE_STAMPS)" }
        );
        on
    })
}

/// An index of the shared view heap names `res` now (a view made, or copied there): one the
/// governor withdrew comes back on the shared pages and goes up whole; one it is about to
/// withdraw is not (a veto). One atomic load (after a fence) while it withdraws none and none is
/// pending. Called with no lock of `console_heap` held.
pub(super) fn view_named(res: usize) {
    if res == 0 || res == super::console_heap::GONE {
        return;
    }
    // (the slot is named before this: see `withdraw_cold_now`)
    std::sync::atomic::fence(Ordering::SeqCst);
    let vetoed = COLD_PENDING_N.load(Ordering::SeqCst) != 0 && {
        let mut g = COLD_PENDING.lock().unwrap();
        let gone = g.as_mut().is_some_and(|p| p.remove(&res));
        if gone {
            COLD_PENDING_N.fetch_sub(1, Ordering::SeqCst);
        }
        gone
    };
    if !vetoed && (!any_cold_withdrawn() || !COLD_SET.lock().unwrap().as_ref().is_some_and(|s| s.contains(&res))) {
        return;
    }
    let held = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return };
        if !r.live.get(&res).is_some_and(|p| p.withdrawn && p.cold.is_some()) || r.use_again_how(res, How::View).is_none() {
            return;
        }
        r.publish();
        unsafe { map_again(&[res]) }
    };
    drop(held);
    super::title_textures::upload_restored(&[res]);
}

/// The governor's line on what it withdrew (`vram_evict`): the textures it holds off the shared
/// pages now, and since the last line those withdrawn and what brought them back.
pub(super) fn cold_line(why: Cold, withdrew: (usize, u64, usize)) -> String {
    let s: [u64; 7] = std::array::from_fn(|k| COLD_STATS[k].swap(0, Ordering::Relaxed));
    let (n, unique, empty) = withdrew;
    format!(
        "vram governor: withdrew {n} textures {} ({} MB unique, {empty} heaps now empty); since the last line {} with no view and {} cold withdrawn; restored {} (by SRV {}, copy/barrier {}, upload {}; fast restores under 2 s {}); barred {}; {} held off the shared pages now (XCL_VRAM_WITHDRAW_VIEWLESS={}, XCL_VRAM_COLD_EVICT={})",
        if why == Cold::Viewless { "with no view" } else { "cold" },
        unique >> 20, s[0], s[1], s[2] + s[3] + s[4], s[2], s[3], s[4], s[5], s[6], COLD_WITHDRAWN.load(Ordering::Relaxed), withdraw_viewless() as u8, cold_evict() as u8
    )
}

/// `withdraw_sampled` has been read (`sampled_withdraw_on`: kernelx asks with its locks held,
/// where the first read's log line is not written)
static WITHDRAW_SAMPLED_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `XCL_VRAM_WITHDRAW_UNMAPPED` (on; `=0` off): a GPU-owned target the title holds whose own
/// pages it has all unmapped (`MapTitlePhysicalPages` / `XMemMapPhysicalPagesScatter` with page
/// 0) leaves the shared pages, as a superseded one does, and comes back on them when the title
/// maps a page under it again or uses it (`title_pages_changed`). On the console nothing backs
/// such a target: the GPU would fault on it, so the title neither draws to it nor reads it. On
/// the PC its pages held video memory for as long as the title kept the object – a streaming
/// title keeps many while it maps its physical pages elsewhere.
pub(super) fn withdraw_unmapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = !std::env::var("XCL_VRAM_WITHDRAW_UNMAPPED").is_ok_and(|v| v.trim() == "0");
        if !on {
            crate::xlog_info!("D3D12.X: XCL_VRAM_WITHDRAW_UNMAPPED=0 - targets over title pages unmapped keep their video memory, as before");
        }
        on
    })
}

/// `XCL_VRAM_WITHDRAW_SAMPLED` (on; `=0` off): a sampled texture on the shared pages that is kept
/// in step with the title's memory (CPU-backed, not GPU-written: `title_textures::withdrawable`)
/// whose own pages the title unmapped, decommitted or freed all leaves the shared pages, as a
/// target does with `XCL_VRAM_WITHDRAW_UNMAPPED`: on the console nothing backs it, so the title
/// does not sample it. A retail title's sampled textures over its streamed-out memory kept their
/// pages (3.9 GB of target pages, growing only). Also read by the first placement on the pages
/// (`vram::place_pages`), so `sampled_withdraw_on` is set before kernelx asks.
pub(super) fn withdraw_sampled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = withdraw_unmapped() && std::env::var("XCL_VRAM_WITHDRAW_SAMPLED").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_WITHDRAW_SAMPLED={} - {}",
            on as u8,
            if on { "sampled textures whose memory the title unmapped leave the shared pages until it maps, writes or uses it again" } else { "sampled textures keep their pages over memory the title unmapped, as before" }
        );
        WITHDRAW_SAMPLED_ON.store(on, Ordering::Relaxed);
        on
    })
}

/// `withdraw_sampled` without reading the variable (false until it is read): for kernelx, which
/// asks with its locks held.
pub(super) fn sampled_withdraw_on() -> bool {
    WITHDRAW_SAMPLED_ON.load(Ordering::Relaxed)
}

/// Since the start, for the governor's residency line (`vram_budget`): [targets withdrawn because
/// the title unmapped their pages, sampled textures withdrawn so, sampled textures withdrawn with
/// no view, withdrawn cold].
static WITHDRAW_TOTAL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Since the start: withdrawn textures back on the shared pages [mapped again with a page under
/// them, by a use, by a view, by an upload or a view by address, of all of them back within `FAST`].
static RETURN_TOTAL: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: withdrawn textures the title used, viewed or wrote (they came back then).
static USED_WHILE_WITHDRAWN_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Since the last `take_back_after`: [back, the milliseconds they were off the shared pages in
/// all, the most of one].
static BACK_AFTER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A withdrawn texture (withdrawn at `at`) is back on the shared pages by `how`
/// (`RETURN_TOTAL`'s index).
fn note_back(at: Option<Instant>, how: usize) {
    RETURN_TOTAL[how].fetch_add(1, Ordering::Relaxed);
    let Some(at) = at else { return };
    let after = at.elapsed();
    if after < FAST {
        RETURN_TOTAL[4].fetch_add(1, Ordering::Relaxed);
    }
    let ms = after.as_millis() as u64;
    BACK_AFTER[0].fetch_add(1, Ordering::Relaxed);
    BACK_AFTER[1].fetch_add(ms, Ordering::Relaxed);
    BACK_AFTER[2].fetch_max(ms, Ordering::Relaxed);
}

/// The withdrawals and returns since the start, for the governor's residency line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WithdrawTotals {
    /// `WITHDRAW_TOTAL`
    pub withdrawn: [u64; 4],
    /// `RETURN_TOTAL`
    pub returned: [u64; 5],
    pub used_while_withdrawn: u64,
}

pub(super) fn withdraw_totals() -> WithdrawTotals {
    WithdrawTotals {
        withdrawn: std::array::from_fn(|k| WITHDRAW_TOTAL[k].load(Ordering::Relaxed)),
        returned: std::array::from_fn(|k| RETURN_TOTAL[k].load(Ordering::Relaxed)),
        used_while_withdrawn: USED_WHILE_WITHDRAWN_TOTAL.load(Ordering::Relaxed),
    }
}

/// (back, average and most milliseconds off the shared pages) since the last call.
pub(super) fn take_back_after() -> (u64, u64, u64) {
    let n = BACK_AFTER[0].swap(0, Ordering::Relaxed);
    let sum = BACK_AFTER[1].swap(0, Ordering::Relaxed);
    let max = BACK_AFTER[2].swap(0, Ordering::Relaxed);
    (n, sum.checked_div(n).unwrap_or(0), max)
}

/// The withdrawn textures now by why, each (textures, bytes of their own pages): [targets the title
/// unmapped, sampled textures the title unmapped, sampled textures the governor withdrew].
pub(super) fn withdrawn_split() -> [(usize, usize); 3] {
    lock().as_ref().map_or([(0, 0); 3], Registry::withdrawn_split).map(|(n, pages)| (n, pages * PAGE))
}

/// Since the last `withdrawn_line`: [targets withdrawn, mapped again with a page under them,
/// used by the title while withdrawn (mapped again then), sampled textures withdrawn].
static WITHDRAW_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The title mapped or unmapped its physical pages: `events` in the order it did, each
/// `(lo, hi, gone)` – `[lo, hi)` unmapped (`gone`: page 0) or mapped. Targets whose own pages are
/// all unmapped now leave the shared pages once the queues are past the work submitted before
/// (`late_release::hold_unmap`, as superseded ones); withdrawn ones with a page mapped again
/// under them go back on them now, before the title can submit work that uses them (the queues
/// wait for the mapping: `vram::before_execute`). Called with no lock of the kernel's held.
pub(super) fn title_pages_changed(events: &[(usize, usize, bool)]) {
    if events.is_empty() || !withdraw_unmapped() {
        return;
    }
    let sampled = withdraw_sampled();
    let (victims, held, back_sampled, maybe) = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return };
        let (mut out, mut back, mut maybe) = (Vec::new(), Vec::new(), Vec::new());
        let mut i = 0;
        while i < events.len() {
            // (a run of one kind, adjacent ranges joined)
            let gone = events[i].2;
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            while let Some(&(lo, hi, _)) = events.get(i).filter(|e| e.2 == gone) {
                match ranges.last_mut() {
                    Some(last) if last.1 == lo => last.1 = hi,
                    _ => ranges.push((lo, hi)),
                }
                i += 1;
            }
            let (o, b, m) = r.title_pages_with(&ranges, gone, true, sampled);
            out.extend(o);
            back.extend(b);
            maybe.extend(m);
        }
        // (one withdrawn and mapped again in this call is on the shared pages, and the reverse)
        out.retain(|o| r.live.get(o).is_some_and(|p| p.withdrawn));
        back.retain(|b| r.live.get(b).is_some_and(|p| p.mapped));
        maybe.retain(|&(m, seq)| r.live.get(&m).is_some_and(|p| p.seq == seq && p.mapped && p.all_gone()));
        out.sort_unstable();
        out.dedup();
        back.sort_unstable();
        back.dedup();
        maybe.sort_unstable();
        maybe.dedup();
        r.publish();
        WITHDRAW_STATS[0].fetch_add(out.len() as u64, Ordering::Relaxed);
        WITHDRAW_TOTAL[0].fetch_add(out.len() as u64, Ordering::Relaxed);
        WITHDRAW_STATS[1].fetch_add(back.len() as u64, Ordering::Relaxed);
        let victims: Vec<ID3D12Resource> = out.iter().filter_map(|&o| unsafe { resource(o) }).collect();
        let back_sampled: Vec<usize> = back.iter().copied().filter(|b| r.live.get(b).is_some_and(|p| p.kind == Kind::Sampled)).collect();
        let held = unsafe { map_again(&back) };
        (victims, held, back_sampled, maybe)
    };
    drop(held);
    for v in victims {
        super::late_release::hold_unmap(v);
    }
    // (sampled ones back on the pages go up whole: what their pages hold is not known)
    if !back_sampled.is_empty() {
        super::title_textures::upload_restored(&back_sampled);
    }
    // (withdrawn at the next submit, where `title_textures` is asked: not on the title's thread
    // that maps its pages)
    if !maybe.is_empty() {
        super::title_textures::note_withdraw_candidates(maybe);
    }
}

/// The sampled textures `maybe` (texture, placement sequence number) whose own pages the title
/// unmapped all leave the shared pages: those `title_textures` keeps in step with the title's
/// memory alone (`withdrawable`, asked with no lock of this module held), still as they were
/// (with `all_gone`: the unmapping still stands, `Registry::withdraw_sampled`). Their tiles leave
/// once the queues are past the work submitted before (`late_release::hold_unmap`). Returns those
/// withdrawn.
pub(super) fn withdraw_sampled_now(maybe: Vec<(usize, u64)>, all_gone: bool) -> Vec<usize> {
    let res: Vec<usize> = maybe.iter().map(|m| m.0).collect();
    let ok = super::title_textures::withdrawable(&res);
    // (only with nothing backing its first and last own page now - every own page without
    // `all_gone` -, nor the page of its first bytes when they lie before its own pages - not 64 KiB
    // aligned; on GFX10 its smallest levels, which the title may still sample: `must_be_gone`,
    // `kernelx::title_pages_gone` asked with no lock of this module held)
    let checks: Vec<Vec<usize>> = {
        let g = lock();
        maybe.iter().zip(&ok).map(|(&(m, seq), &ok)| if ok { g.as_ref().map_or(Vec::new(), |r| r.must_be_gone(m, seq, !all_gone)) } else { Vec::new() }).collect()
    };
    let ok: Vec<bool> = ok.iter().zip(&checks).map(|(&ok, at)| ok && !at.is_empty() && crate::hle::kernelx::title_pages_gone(at)).collect();
    let victims: Vec<ID3D12Resource> = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return Vec::new() };
        let out: Vec<usize> = maybe.iter().zip(&ok).filter(|&(_, &ok)| ok).map(|(m, _)| *m).filter(|&(m, seq)| r.withdraw_sampled(m, seq, all_gone)).map(|m| m.0).collect();
        r.publish();
        WITHDRAW_STATS[3].fetch_add(out.len() as u64, Ordering::Relaxed);
        WITHDRAW_TOTAL[1].fetch_add(out.len() as u64, Ordering::Relaxed);
        out.iter().filter_map(|&o| unsafe { resource(o) }).collect()
    };
    let out = victims.iter().map(|v| v.as_raw() as usize).collect();
    for v in victims {
        super::late_release::hold_unmap(v);
    }
    out
}

/// Of `res`, those that are withdrawn sampled textures now (one lock for all of them).
pub(super) fn withdrawn_sampled_of(res: &[usize]) -> Vec<bool> {
    let g = lock();
    res.iter().map(|r| g.as_ref().and_then(|g| g.live.get(r)).is_some_and(|p| p.withdrawn && p.kind == Kind::Sampled)).collect()
}

/// The sampled textures on the shared pages the title holds whose own pages lie all inside
/// `ranges` (memory it decommitted or freed, `title_textures::take_unmapped`; sorted and joined
/// there): (texture, placement sequence number, own pages `[start, end)`).
pub(super) fn sampled_within(ranges: &[(usize, usize)]) -> Vec<(usize, u64, usize, usize)> {
    lock().as_ref().map_or(Vec::new(), |r| r.sampled_within(ranges))
}

/// Whether any sampled texture is withdrawn now (one atomic load).
pub(super) fn any_withdrawn_sampled() -> bool {
    WITHDRAWN_SAMPLED.load(Ordering::Relaxed) != 0
}

/// A withdrawn sampled texture `res` is to be read or written again (its upload, a view of it by
/// address): it goes back on the shared pages now (the work recorded next waits for the mapping:
/// `vram::before_execute`). Returns whether it was withdrawn: it then has to go up whole (the
/// caller's upload, or `title_textures::upload_whole`). No lock but one atomic load while none is
/// withdrawn.
pub(super) fn restore_sampled(res: usize) -> bool {
    if res == 0 || !any_withdrawn_sampled() {
        return false;
    }
    // (not one of the withdrawn ones: the registry, which the title's mapping thread holds while it
    // maps pages, is not waited for)
    if !WITHDRAWN_SAMPLED_SET.lock().unwrap().as_ref().is_some_and(|w| w.contains(&res)) {
        return false;
    }
    let held = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return false };
        if !r.live.get(&res).is_some_and(|p| p.withdrawn && p.kind == Kind::Sampled) || r.use_again_how(res, How::Upload).is_none() {
            return false;
        }
        r.publish();
        WITHDRAW_STATS[2].fetch_add(1, Ordering::Relaxed);
        USED_WHILE_WITHDRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
        unsafe { map_again(&[res]) }
    };
    drop(held);
    true
}

/// The targets withdrawn now (`title_pages_changed`) and the bytes of their own pages, for the
/// governor's line (`vram_budget`).
pub(super) fn withdrawn_now() -> (usize, usize) {
    let (n, pages) = lock().as_ref().map_or((0, 0), Registry::withdrawn_pages);
    (n, pages * PAGE)
}

/// The `XCL_ACTIVITY` line of `title_pages_changed`: the targets withdrawn now and their own
/// pages, and what was withdrawn and mapped again since the last line.
pub(super) fn withdrawn_line() -> String {
    let ((n, pages), (ns, sampled_pages)) = lock().as_ref().map_or(((0, 0), (0, 0)), |r| (r.withdrawn_pages(), r.withdrawn_sampled_pages()));
    let s: [u64; 4] = std::array::from_fn(|k| WITHDRAW_STATS[k].swap(0, Ordering::Relaxed));
    format!(
        "textures over title pages unmapped (XCL_VRAM_WITHDRAW_UNMAPPED): {}, sampled ones too (XCL_VRAM_WITHDRAW_SAMPLED): {}; {n} off the shared pages now ({} MB of their own pages), {ns} of them sampled ({} MB); since the last line {} targets and {} sampled textures withdrawn, {} mapped again with a page under them, {} used, viewed or written by the title while withdrawn",
        if withdraw_unmapped() { "on" } else { "off" },
        if sampled_withdraw_on() { "on" } else { "off" },
        (pages * PAGE) >> 20, (sampled_pages * PAGE) >> 20, s[0], s[3], s[1], s[2]
    )
}

/// The counts of the 2 s line: [made, aliases at the same range, over released ones not gone
/// yet, partial (tt, st, ts, ss), one inside the other (tt, st, ts, ss), aliases of a sampled
/// texture over a target, older ones superseded, their tiles taken off the shared pages,
/// superseded ones used again] – tt: a target over a target, st: a sampled texture over a
/// target, ...
static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
static LAST_LINE: Mutex<Option<Instant>> = Mutex::new(None);

/// The kinds' place in `COUNTS`' groups of four.
fn kinds_index((new, old): (Kind, Kind)) -> usize {
    (new == Kind::Sampled) as usize + 2 * (old == Kind::Sampled) as usize
}

/// The 2 s line of `counts` (`COUNTS`).
fn counts_line(c: &[u64; 15]) -> String {
    let p = c[3] + c[4] + c[5] + c[6];
    let i = c[7] + c[8] + c[9] + c[10];
    format!(
        "D3D12.X: placements (2 s): {} made, {} aliases at the same range ({} sampled over a target), {p} partial overlaps (tt/st/ts/ss {}/{}/{}/{}), {i} one inside the other (tt/st/ts/ss {}/{}/{}/{}), {} over ones the title released (not gone yet); {} older ones superseded, {} retired (off the shared pages), {} used again",
        c[0], c[1], c[11], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[2], c[12], c[13], c[14]
    )
}

/// The full line of a case (the first 32).
fn case_line(res: usize, seq: u64, kind: Kind, desc: &Desc, (va, start, end): (usize, usize, usize), c: &Case) -> String {
    format!(
        "D3D12.X: placement #{seq} ({} {desc}, object {res:#x}) at {va:#x}, pages {start:#x}..{end:#x}, is {} #{} ({} {}, object {:#x}) at {:#x}, pages {:#x}..{:#x}, placed {} placements / {} ms before{}{}",
        kind.word(),
        c.overlap.words(),
        c.old_seq,
        c.kinds.1.word(),
        c.old_desc,
        c.old,
        c.old_range.0,
        c.old_range.1,
        c.old_range.2,
        c.ago,
        c.ms,
        if c.released { ", released by the title (not gone yet)" } else { "" },
        if c.retired { "; it supersedes it" } else { "" }
    )
}

/// The cases of a placement into `COUNTS`, the first 32 logged; the 2 s line when it is due.
fn note(res: usize, seq: u64, kind: Kind, desc: &Desc, range: (usize, usize, usize), cases: &[Case]) {
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    for c in cases {
        let k = match c.overlap {
            Overlap::Same => 1,
            Overlap::Partial => 3 + kinds_index(c.kinds),
            Overlap::Inside | Overlap::Around => 7 + kinds_index(c.kinds),
        };
        COUNTS[k].fetch_add(1, Ordering::Relaxed);
        if c.overlap == Overlap::Same && c.kinds == (Kind::Sampled, Kind::Target) {
            COUNTS[11].fetch_add(1, Ordering::Relaxed);
        }
        if c.released {
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
        if c.retired {
            COUNTS[12].fetch_add(1, Ordering::Relaxed);
        }
        // (an alias in full only of another kind: a sampled one is uploaded over what the GPU wrote)
        if (c.overlap != Overlap::Same || c.kinds.0 != c.kinds.1) && LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
            crate::xlog_info!("{}", case_line(res, seq, kind, desc, range, c));
        }
    }
    let now = Instant::now();
    let due = {
        let mut last = LAST_LINE.lock().unwrap();
        let due = last.is_some_and(|t| now.duration_since(t).as_secs() >= 2);
        if due || last.is_none() {
            *last = Some(now);
        }
        due
    };
    if due {
        let c: [u64; 15] = std::array::from_fn(|k| COUNTS[k].swap(0, Ordering::Relaxed));
        crate::xlog_info!("{}", counts_line(&c));
    }
}

/// A reference of XCL's own to placement `raw`, one the title holds (its release takes the
/// registry's lock first: `released`). Dropped outside that lock: it may be the last one.
unsafe fn resource(raw: usize) -> Option<ID3D12Resource> {
    let p = raw as *mut c_void;
    ID3D12Resource::from_raw_borrowed(&p).cloned()
}

/// The superseded ones of `remap` go back on the shared pages (`vram::remap_if_unmapped`), under
/// the registry's lock: a deferred unmap (`unmap_if_superseded`) is before or after it. Returns
/// the references taken, to drop outside the lock.
unsafe fn map_again(remap: &[usize]) -> Vec<ID3D12Resource> {
    let held: Vec<ID3D12Resource> = remap.iter().filter_map(|&o| resource(o)).collect();
    for r in &held {
        super::vram::remap_if_unmapped(r);
    }
    held
}

/// Texture `res` placed at title address `va` on `pages` (`[start, end)`: its own title pages),
/// its tiles mapped. Returns the older targets it supersedes: their tiles are to leave the shared
/// pages once the queues are past the work submitted before (`late_release::hold_unmap`).
pub(super) fn placed(res: usize, va: usize, pages: (usize, usize), backing: Backing, kind: Kind, desc: &D3D12_RESOURCE_DESC) -> Vec<ID3D12Resource> {
    let (look, retire) = (check(), retire());
    let desc = Desc::of(desc);
    let (out, victims, held) = {
        let mut g = lock();
        let r = g.get_or_insert_with(Registry::default);
        let out = r.place(res, va, pages, backing, kind, desc, Instant::now(), look, retire);
        r.publish();
        let victims: Vec<ID3D12Resource> = out.victims.iter().filter_map(|&o| unsafe { resource(o) }).collect();
        let held = unsafe { map_again(&out.remap) };
        (out, victims, held)
    };
    drop(held);
    if look {
        note(res, out.seq, kind, &desc, (va, pages.0, pages.1.max(pages.0)), &out.cases);
    }
    victims
}

/// The title ranges `[va, end of its pages)` of the GPU-owned placed textures the title holds
/// that are on their video memory (not superseded), for `sparse::tile_split_line` (`XCL_ACTIVITY`).
pub(super) fn target_ranges() -> Vec<(usize, usize)> {
    let g = lock();
    let Some(r) = g.as_ref() else { return Vec::new() };
    r.live.values().filter(|p| p.kind == Kind::Target && !p.released && p.mapped && p.end > p.start).map(|p| (p.va.min(p.start), p.end)).collect()
}

/// Whether a placement on the shared pages the title holds was placed at (canonical) address `va`
/// (`small_tex::place_first`: a texture there shares its tiles past its own pages only there).
pub(super) fn on_pages_at(va: usize) -> bool {
    lock().as_ref().is_some_and(|r| r.on_pages_at(va))
}

/// What `f` does to the registry, and the ones it says to map again mapped again.
fn settle(f: impl FnOnce(&mut Registry) -> Vec<usize>) {
    let held = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return };
        let remap = f(r);
        r.publish();
        unsafe { map_again(&remap) }
    };
    drop(held);
}

/// The title released placed texture `res` (`vram::forget`, after its pages went idle): the
/// older targets only it superseded go back on the shared pages.
pub(super) fn released(res: usize) {
    settle(|r| r.release(res));
}

/// Resource `res` is gone on the PC (or goes now).
pub(super) fn gone(res: usize) {
    settle(|r| r.remove(res).unwrap_or_default());
}

/// A superseded target's tiles leave the shared pages (`late_release::hold_unmap`, the queues
/// past the work submitted before) – unless the title used it again in the meantime, released
/// it, or released the newer ones over it.
///
/// The held unmaps this completes hand back their references, dropped only after the registry
/// is let go: one may be the last reference to a target the title released while its unmap was
/// held (a withdrawn one, in streaming), and its release (`real::res_release` ->
/// `vram::forget_for_recycle` -> `released`) locks the registry again on this thread.
pub(super) unsafe fn unmap_if_superseded(res: &ID3D12Resource) {
    let g = lock();
    let key = res.as_raw() as usize;
    let done = if g.as_ref().is_some_and(|r| r.superseded(key)) {
        // (a withdrawn target's pages wait longer with what they hold: `title_pages_changed`; a
        // withdrawn sampled texture's go to cooling, it goes up whole when it comes back)
        let withdrawn = g.as_ref().and_then(|r| r.live.get(&key)).filter(|p| p.withdrawn).map(|p| p.kind);
        // (one the governor took cold that a bind read since: back, not unmapped – the mapping is
        // cancelled under the registry's lock, as `note_use` does)
        let cold = g.as_ref().and_then(|r| r.live.get(&key)).and_then(|p| p.cold).filter(|c| c.0 == Cold::Cold);
        if cold.is_some_and(|c| super::console_heap::view_state(key).is_some_and(|(_, last)| stamped_since(last, c.2))) {
            let mut g = g;
            let back = g.as_mut().is_some_and(|r| r.use_again_how(key, How::Use).is_some());
            let held = if back {
                g.as_ref().unwrap().publish();
                map_again(&[key])
            } else {
                Vec::new()
            };
            drop(g);
            drop(held);
            if back {
                super::title_textures::upload_restored(&[key]);
            }
            return;
        }
        if withdrawn == Some(Kind::Sampled) {
            super::vram::unmap_withdrawn_sampled(res)
        } else if withdrawn.is_some() {
            super::vram::unmap_withdrawn_target(res)
        } else {
            COUNTS[13].fetch_add(1, Ordering::Relaxed);
            super::vram::unmap_superseded_target(res)
        }
    } else {
        Vec::new()
    };
    drop(g);
    drop(done);
}

/// Whether any live target is currently superseded by a newer placement (withdrawn ones are
/// not counted: `SUPERSEDED_BY_PLACEMENT`).
pub(super) fn any_superseded() -> bool {
    SUPERSEDED_BY_PLACEMENT.load(Ordering::Relaxed) != 0
}

/// The title uses `res` (a barrier, a copy, or a descriptor table): a superseded target goes back on the shared pages –
/// on the console the title may use both over one memory when it knows they share it. Logged
/// once for each pair (the first 64). The work recorded now waits for the mapping
/// (`vram::before_execute` at its submit).
pub(super) fn note_use(res: usize) {
    if res == 0 || SUPERSEDED.load(Ordering::Relaxed) == 0 {
        return;
    }
    use_now(res);
}

/// A bind read an index the governor marked (`XCL_VRAM_COLD_EVICT`, `bind::note_table_uses`):
/// `note_use` without its quick look at `SUPERSEDED`, which the governor publishes only after it
/// marks the indexes – the registry's lock waits for it instead.
pub(super) fn note_bound_marked(res: usize) {
    if res != 0 {
        use_now(res);
    }
}

/// `note_use` past its quick look.
fn use_now(res: usize) {
    static LOGGED: Mutex<Option<std::collections::HashSet<(u64, u64)>>> = Mutex::new(None);
    let (held, sampled) = {
        let mut g = lock();
        let Some(r) = g.as_mut() else { return };
        let sampled = r.live.get(&res).is_some_and(|p| p.kind == Kind::Sampled && p.withdrawn);
        let Some(under) = r.use_again_any(res) else { return };
        r.publish();
        if under.is_empty() {
            // (a withdrawn one: `title_pages_changed`)
            WITHDRAW_STATS[2].fetch_add(1, Ordering::Relaxed);
            USED_WHILE_WITHDRAWN_TOTAL.fetch_add(1, Ordering::Relaxed);
        } else {
            COUNTS[14].fetch_add(1, Ordering::Relaxed);
        }
        if let Some(old) = r.live.get(&res) {
            for n in &under {
                let Some(new) = r.live.get(n) else { continue };
                let mut seen = LOGGED.lock().unwrap();
                let seen = seen.get_or_insert_with(Default::default);
                if seen.len() < 64 && seen.insert((old.seq, new.seq)) {
                    crate::xlog_info!(
                        "D3D12.X: a superseded texture is used again: #{} ({} {}, object {res:#x}) at {:#x}, pages {:#x}..{:#x}, under #{} ({} {}, object {n:#x}) at {:#x}, pages {:#x}..{:#x}, placed {} placements later; it goes back on the shared pages",
                        old.seq, old.kind.word(), old.desc, old.va, old.start, old.end, new.seq, new.kind.word(), new.desc, new.va, new.start, new.end, new.seq - old.seq
                    );
                }
            }
        }
        (unsafe { map_again(&[res]) }, sampled)
    };
    drop(held);
    // (a sampled one back on the pages goes up whole: what its pages hold is not known)
    if sampled {
        super::title_textures::upload_restored(&[res]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K64: usize = 0x1_0000;
    const MIB: usize = 1 << 20;

    /// A placement looked at, not retiring: (its sequence number, its cases).
    fn place(r: &mut Registry, res: usize, va: usize, pages: (usize, usize), kind: Kind) -> (u64, Vec<Case>) {
        on(r, res, va, pages, Backing::Pages(1), kind)
    }

    fn on(r: &mut Registry, res: usize, va: usize, pages: (usize, usize), backing: Backing, kind: Kind) -> (u64, Vec<Case>) {
        let p = r.place(res, va, pages, backing, kind, Desc::default(), Instant::now(), true, false);
        (p.seq, p.cases)
    }

    /// A placement retiring, not looked at: (the ones it supersedes, the ones to map again).
    fn retiring(r: &mut Registry, res: usize, at: usize, len: usize, kind: Kind) -> (Vec<usize>, Vec<usize>) {
        let p = r.place(res, at, (at, at + len), Backing::Pages(1), kind, Desc::default(), Instant::now(), false, true);
        assert!(p.cases.is_empty(), "not looked at");
        (p.victims, p.remap)
    }

    /// The superseded ones the title holds, as the registry counts them and as they are.
    fn superseded(r: &Registry) -> Vec<usize> {
        let mut v: Vec<usize> = r.live.keys().copied().filter(|&k| r.superseded(k)).collect();
        v.sort_unstable();
        assert_eq!(v.len(), r.unmapped);
        v
    }

    fn overlaps(cases: &[Case]) -> Vec<(usize, Overlap)> {
        cases.iter().map(|c| (c.old, c.overlap)).collect()
    }

    /// Placements are classified by how their pages lie to the live ones'.
    #[test]
    fn a_placement_is_classified_by_its_pages() {
        let mut r = Registry::default();
        let x = 0x40_0000_0000usize;
        // a 14.4 MiB target, then: the same pages, an R8 target inside it, one partly over its end,
        // one around all of it, one past it
        assert!(place(&mut r, 1, x, (x, x + 0xe7_0000), Kind::Target).1.is_empty());
        assert_eq!(overlaps(&place(&mut r, 2, x, (x, x + 0xe7_0000), Kind::Target).1), [(1, Overlap::Same)]);
        let (_, c) = place(&mut r, 3, x + 0xba_0000, (x + 0xba_0000, x + 0xe4_0000), Kind::Target);
        assert_eq!(overlaps(&c), [(1, Overlap::Inside), (2, Overlap::Inside)]);
        let (_, c) = place(&mut r, 4, x + 0xe0_0000, (x + 0xe0_0000, x + 0x120_0000), Kind::Sampled);
        assert_eq!(overlaps(&c), [(1, Overlap::Partial), (2, Overlap::Partial), (3, Overlap::Partial)]);
        assert_eq!(c[0].kinds, (Kind::Sampled, Kind::Target));
        let (_, c) = place(&mut r, 5, x - K64, (x - K64, x + 0x200_0000), Kind::Sampled);
        assert_eq!(overlaps(&c), [(1, Overlap::Around), (2, Overlap::Around), (3, Overlap::Around), (4, Overlap::Around)]);
        assert!(place(&mut r, 6, x + 0x200_0000, (x + 0x200_0000, x + 0x210_0000), Kind::Sampled).1.is_empty());
    }

    /// Ranges that only touch share nothing; nor do placements on other video memory.
    #[test]
    fn neighbours_and_other_memory_share_nothing() {
        let mut r = Registry::default();
        let x = 0x10_0000_0000usize;
        place(&mut r, 1, x, (x, x + 4 * MIB), Kind::Target);
        assert!(place(&mut r, 2, x + 4 * MIB, (x + 4 * MIB, x + 8 * MIB), Kind::Target).1.is_empty());
        assert!(place(&mut r, 3, x - MIB, (x - MIB, x), Kind::Sampled).1.is_empty());
        // (another device's pages, an arena)
        assert!(on(&mut r, 4, x, (x, x + 4 * MIB), Backing::Pages(2), Kind::Target).1.is_empty());
        assert!(on(&mut r, 5, x, (x, x + 4 * MIB), Backing::Arena(7), Kind::Target).1.is_empty());
        let (_, c) = on(&mut r, 6, x + MIB, (x + MIB, x + 2 * MIB), Backing::Arena(7), Kind::Target);
        assert_eq!(overlaps(&c), [(5, Overlap::Inside)]);
    }

    /// A texture at a 4 KiB-aligned address with no page of its own (`vram::owned_pages`) shares
    /// tiles only with one at the same address.
    #[test]
    fn textures_without_pages_of_their_own_share_by_address() {
        let mut r = Registry::default();
        let x = 0x20_0000_0000usize + 0x1000;
        let first = x.next_multiple_of(K64);
        place(&mut r, 1, x, (first, first), Kind::Sampled);
        assert!(place(&mut r, 2, x + 0x2000, (first, first), Kind::Sampled).1.is_empty(), "another address: other tiles");
        assert_eq!(overlaps(&place(&mut r, 3, x, (first, first), Kind::Sampled).1), [(1, Overlap::Same)]);
        // (one with pages from the next 64 KiB on)
        assert_eq!(overlaps(&place(&mut r, 4, x, (first, first + K64), Kind::Target).1), [(1, Overlap::Around), (3, Overlap::Around)]);
    }

    /// A placement over 2 MiB blocks is found from each of them, and once.
    #[test]
    fn a_large_placement_is_found_once_from_every_block() {
        let mut r = Registry::default();
        let x = 0x30_0000_0000usize;
        place(&mut r, 1, x, (x, x + 64 * MIB), Kind::Target);
        for at in [x, x + 31 * MIB, x + 64 * MIB - K64] {
            let (_, c) = place(&mut r, 100 + at, at, (at, at + K64), Kind::Sampled);
            assert_eq!(overlaps(&c), [(1, Overlap::Inside)], "at {at:#x}");
            r.remove(100 + at);
        }
    }

    /// Sequence numbers and ages count placements; a released one is found until it is gone, and
    /// an object's address placed again is a new placement.
    #[test]
    fn released_ones_stay_until_gone_and_sequence_numbers_count_placements() {
        let mut r = Registry::default();
        let x = 0x50_0000_0000usize;
        let (s1, _) = place(&mut r, 1, x, (x, x + 2 * MIB), Kind::Target);
        place(&mut r, 2, x + 8 * MIB, (x + 8 * MIB, x + 9 * MIB), Kind::Target);
        assert!(r.release(1).is_empty());
        let (s3, c) = place(&mut r, 3, x + MIB, (x + MIB, x + 3 * MIB), Kind::Sampled);
        assert_eq!((s3 - s1, c.len(), c[0].ago, c[0].old_seq, c[0].released), (2, 1, 2, s1, true));
        assert!(r.remove(1).is_some() && r.remove(1).is_none());
        assert!(place(&mut r, 4, x, (x, x + MIB), Kind::Target).1.is_empty(), "1 is gone, 3 starts where 4 ends");
        // (the address of object 4 again, elsewhere: the old placement is not found)
        let (_, c) = place(&mut r, 4, x + 8 * MIB, (x + 8 * MIB, x + 9 * MIB), Kind::Target);
        assert_eq!(overlaps(&c), [(2, Overlap::Same)]);
        assert!(place(&mut r, 5, x, (x, x + K64), Kind::Target).1.is_empty(), "object 4 was moved, object 3 starts past it");
        assert!(r.blocks.values().flatten().all(|res| r.live.contains_key(res)));
    }

    /// The 2 s line's counts by kind: the newer one's first.
    #[test]
    fn the_counts_line_names_the_kinds_newer_first() {
        assert_eq!(kinds_index((Kind::Target, Kind::Target)), 0);
        assert_eq!(kinds_index((Kind::Sampled, Kind::Target)), 1);
        assert_eq!(kinds_index((Kind::Target, Kind::Sampled)), 2);
        assert_eq!(kinds_index((Kind::Sampled, Kind::Sampled)), 3);
        let line = counts_line(&[9, 2, 1, 1, 2, 0, 0, 0, 0, 3, 0, 1, 4, 3, 1]);
        assert!(line.starts_with("D3D12.X: placements (2 s): 9 made, 2 aliases at the same range (1 sampled over a target), 3 partial overlaps (tt/st/ts/ss 1/2/0/0), 3 one inside the other (tt/st/ts/ss 0/0/3/0)"), "{line}");
        assert!(line.ends_with("; 4 older ones superseded, 3 retired (off the shared pages), 1 used again"), "{line}");
    }

    /// Only a target the title holds, still mapped, on the title's pages, and on other pages than
    /// the newer one is superseded.
    #[test]
    fn only_a_held_mapped_target_on_other_pages_is_superseded() {
        let pages = Backing::Pages(1);
        for o in [Overlap::Inside, Overlap::Around, Overlap::Partial] {
            assert!(supersedes(o, Kind::Target, pages, false, true), "{o:?}");
        }
        assert!(!supersedes(Overlap::Same, Kind::Target, pages, false, true), "an alias stays shared");
        assert!(!supersedes(Overlap::Partial, Kind::Sampled, pages, false, true), "title_textures retires sampled ones");
        assert!(!supersedes(Overlap::Partial, Kind::Target, Backing::Arena(3), false, true), "no tiles in an arena");
        assert!(!supersedes(Overlap::Partial, Kind::Target, pages, true, true), "released");
        assert!(!supersedes(Overlap::Partial, Kind::Target, pages, false, false), "superseded already");
    }

    /// A sampled texture over part of a target supersedes it; the target is mapped again when the
    /// newer one is released while the title holds it. An alias and an older sampled one are not.
    #[test]
    fn a_placement_over_other_pages_of_a_target_supersedes_it_until_released() {
        let mut r = Registry::default();
        let x = 0x60_0000_0000usize;
        assert_eq!(retiring(&mut r, 1, x, 0xe7_0000, Kind::Target), (vec![], vec![]));
        assert_eq!(retiring(&mut r, 2, x, 0xe7_0000, Kind::Target), (vec![], vec![]), "the same pages: an alias");
        assert_eq!(retiring(&mut r, 3, x + 16 * MIB, MIB, Kind::Sampled), (vec![], vec![]));
        assert_eq!(retiring(&mut r, 4, x + 0xe0_0000, 2 * MIB, Kind::Sampled), (vec![1, 2], vec![]), "over both aliases' ends");
        assert_eq!(superseded(&r), [1, 2]);
        assert!(r.use_again(3).is_empty(), "never superseded");
        assert_eq!(retiring(&mut r, 5, x + 16 * MIB + K64, K64, Kind::Target), (vec![], vec![]), "over a sampled one: title_textures");
        let mut back = r.release(4);
        back.sort_unstable();
        assert_eq!(back, [1, 2]);
        assert!(superseded(&r).is_empty());
        assert!(r.release(4).is_empty(), "once");
    }

    /// A placement over several targets supersedes each; with one of them released by the title
    /// first, only the others are mapped again.
    #[test]
    fn a_placement_over_several_targets_supersedes_each() {
        let mut r = Registry::default();
        let x = 0x70_0000_0000usize;
        for k in 0..3 {
            retiring(&mut r, 1 + k, x + k * 4 * MIB, 4 * MIB, Kind::Target);
        }
        assert_eq!(retiring(&mut r, 9, x + MIB, 10 * MIB, Kind::Target).0, [1, 2, 3], "partly, around, partly");
        assert!(r.release(2).is_empty(), "the older one released: nothing to map again");
        assert_eq!(superseded(&r), [1, 3]);
        assert_eq!(r.remove(9), Some(vec![1, 3]));
        assert!(superseded(&r).is_empty());
        assert!(r.live[&1].over.is_empty() && r.live[&1].under.is_empty());
    }

    /// When the newer one goes while a still newer one the title holds lies over other pages of
    /// the old one, that one supersedes it from then on.
    #[test]
    fn the_next_newer_one_keeps_a_target_superseded() {
        let mut r = Registry::default();
        let x = 0x80_0000_0000usize;
        retiring(&mut r, 1, x, 8 * MIB, Kind::Target);
        assert_eq!(retiring(&mut r, 2, x, 2 * MIB, Kind::Sampled).0, [1]);
        assert_eq!(retiring(&mut r, 3, x + 6 * MIB, 4 * MIB, Kind::Sampled).0, Vec::<usize>::new(), "superseded already");
        assert!(r.release(2).is_empty(), "3 still lies over it");
        assert_eq!(superseded(&r), [1]);
        assert_eq!(r.live[&1].under, [3]);
        assert_eq!(r.release(3), [1]);
        assert!(superseded(&r).is_empty());
    }

    /// A superseded target the title uses again goes back on the shared pages, and the newer
    /// one's release then has nothing to map again.
    #[test]
    fn a_superseded_target_used_again_is_mapped_again() {
        let mut r = Registry::default();
        let x = 0x90_0000_0000usize;
        retiring(&mut r, 1, x, 4 * MIB, Kind::Target);
        assert_eq!(retiring(&mut r, 2, x + 3 * MIB, 4 * MIB, Kind::Target).0, [1]);
        assert_eq!(r.use_again(1), [2]);
        assert!(superseded(&r).is_empty());
        assert!(r.use_again(1).is_empty(), "once");
        assert!(r.release(2).is_empty());
        // (superseded again by a later placement; then the title releases the old one)
        assert_eq!(retiring(&mut r, 3, x + MIB, MIB, Kind::Sampled).0, [1]);
        assert!(r.release(1).is_empty() && superseded(&r).is_empty());
        assert!(r.use_again(1).is_empty(), "released");
        assert!(r.remove(3).unwrap().is_empty());
    }

    /// A target the title holds leaves the shared pages once all its own pages are unmapped (in
    /// any number of calls), and comes back when a page under it is mapped again. Unmapping a
    /// page twice, or pages next to it, changes nothing.
    #[test]
    fn a_target_with_all_its_pages_unmapped_is_withdrawn_until_one_is_mapped() {
        let mut r = Registry::default();
        let x = 0xa0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Target);
        assert_eq!(r.title_pages(&[(x - K64, x + K64)], true, true), (vec![], vec![]), "one of four");
        assert_eq!(r.title_pages(&[(x, x + K64)], true, true), (vec![], vec![]), "the same page again");
        assert_eq!(r.live[&1].gone_pages, 1);
        assert_eq!(r.title_pages(&[(x + K64, x + 4 * K64)], true, true), (vec![1], vec![]), "the other three");
        assert!(r.superseded(1) && r.live[&1].withdrawn);
        assert_eq!((r.unmapped, r.withdrawn), (1, 1));
        assert_eq!(r.withdrawn_pages(), (1, 4));
        assert_eq!(r.title_pages(&[(x + 4 * K64, x + 8 * K64)], true, true), (vec![], vec![]), "past its pages");
        assert_eq!(r.title_pages(&[(x + 2 * K64, x + 3 * K64)], false, true), (vec![], vec![1]), "a page mapped under it");
        assert!(!r.superseded(1) && !r.live[&1].withdrawn);
        assert_eq!((r.unmapped, r.withdrawn, r.live[&1].gone_pages), (0, 0, 3));
        assert_eq!(r.title_pages(&[(x + 2 * K64, x + 3 * K64)], true, true), (vec![1], vec![]), "and unmapped again");
        assert!(r.release(1).is_empty());
        assert_eq!((r.unmapped, r.withdrawn), (0, 0), "released: its tiles go with it");
        assert_eq!(r.title_pages(&[(x, x + 4 * K64)], false, true), (vec![], vec![]));
    }

    /// A texture the governor withdraws keeps its pages unmarked (the title unmapped none: no page
    /// event brings it back), counts as withdrawn sampled and as the governor's, and comes back
    /// with a use; back within the bar it is not taken again. A target, one released or one
    /// already off the pages is not taken.
    #[test]
    fn the_governor_withdraws_a_sampled_texture_without_marking_its_pages() {
        let mut r = Registry::default();
        let x = 0xe0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Sampled);
        retiring(&mut r, 2, x + MIB, 4 * K64, Kind::Target);
        let (s1, s2) = (r.live[&1].seq, r.live[&2].seq);
        let now = Instant::now();
        assert!(!r.withdraw_cold(1, s1 + 1, Cold::Viewless, 0, now), "another placement at that object");
        assert!(!r.withdraw_cold(2, s2, Cold::Viewless, 0, now), "a target");
        assert!(r.withdraw_cold(1, s1, Cold::Viewless, 0, now));
        assert!(!r.withdraw_cold(1, s1, Cold::Viewless, 0, now), "once");
        assert!(r.live[&1].gone.is_none() && r.live[&1].gone_pages == 0, "no page marked gone");
        assert!(r.superseded(1), "its unmap goes through `unmap_if_superseded`");
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled, r.cold), (1, 1, 1, 1));
        // (a page event over it does not bring it back: none of its pages was marked)
        assert_eq!(r.title_pages_with(&[(x, x + 4 * K64)], false, true, true), (vec![], vec![], vec![]));
        assert!(r.live[&1].withdrawn);
        assert_eq!(r.use_again_how(1, How::View), Some(vec![]), "a view of it: back");
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled, r.cold), (0, 0, 0, 0));
        assert!(r.live[&1].cold.is_none() && r.live[&1].barred, "back at once: barred");
        assert!(!r.withdraw_cold(1, s1, Cold::Viewless, 0, now), "the thrash bar holds");
        // (released while withdrawn: the counts go with it)
        retiring(&mut r, 3, x + 2 * MIB, 4 * K64, Kind::Sampled);
        assert!(r.withdraw_cold(3, r.live[&3].seq, Cold::Viewless, 0, now));
        assert!(r.release(3).is_empty());
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled, r.cold), (0, 0, 0, 0));
        assert!(!r.withdraw_cold(3, r.live[&3].seq, Cold::Viewless, 0, now), "released");
    }

    /// A texture withdrawn cold is taken only if no bind read a view of it after the frame the
    /// census saw: a read since (a later stamp) keeps it; one never read is never cold.
    #[test]
    fn a_texture_read_since_the_census_is_not_withdrawn_cold() {
        assert!(!stamped_since(Some(100), 100), "the frame the census saw");
        assert!(stamped_since(Some(101), 100), "read since");
        assert!(!stamped_since(None, 100));
        let mut r = Registry::default();
        retiring(&mut r, 1, 0xe1_0000_0000usize, 4 * K64, Kind::Sampled);
        let s1 = r.live[&1].seq;
        assert!(r.withdraw_cold(1, s1, Cold::Cold, 100, Instant::now()));
        assert_eq!(r.live[&1].cold.map(|c| (c.0, c.2)), Some((Cold::Cold, 100)), "the frame it was last read at is kept");
        assert_eq!(r.use_again_how(1, How::Use), Some(vec![]), "a bind read it: back");
        assert!(r.live[&1].cold.is_none() && r.live[&1].barred);
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled, r.cold), (0, 0, 0, 0));
    }

    /// A view named while a texture is about to be withdrawn takes it out of the pending ones: the
    /// governor's check under the registry's lock then refuses it.
    #[test]
    fn a_view_named_while_pending_vetoes_the_withdrawal() {
        // (addresses no other test uses: `COLD_PENDING` is the process's)
        let (a, b) = (0x7fff_0000_1000usize, 0x7fff_0000_2000usize);
        pend(&[(a, 1, 0), (b, 1, 0)], true);
        assert!(COLD_PENDING_N.load(Ordering::SeqCst) >= 2);
        view_named(a);
        let pending = |r: usize| COLD_PENDING.lock().unwrap().as_ref().is_some_and(|p| p.contains(&r));
        assert!(!pending(a), "vetoed");
        assert!(pending(b), "the other stays pending");
        pend(&[(a, 1, 0), (b, 1, 0)], false);
        assert!(!pending(b));
    }

    /// With `XCL_VRAM_WITHDRAW_SAMPLED` a sampled texture on the shared pages whose own pages are all
    /// unmapped is a candidate, withdrawn only once asked (and still as it was), and goes back with
    /// a page mapped under it or used; its count is kept apart from the targets'.
    #[test]
    fn a_sampled_texture_with_all_its_pages_unmapped_is_withdrawn_once_asked() {
        let mut r = Registry::default();
        let x = 0xd0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Sampled);
        retiring(&mut r, 2, x + MIB, 4 * K64, Kind::Target);
        let seq = r.live[&1].seq;
        assert_eq!(r.title_pages_with(&[(x, x + 2 * K64)], true, true, true), (vec![], vec![], vec![]), "half of it");
        assert_eq!(r.title_pages_with(&[(x + 2 * K64, x + 4 * K64), (x + MIB, x + MIB + 4 * K64)], true, true, true), (vec![2], vec![], vec![(1, seq)]));
        assert!(r.live[&1].mapped && !r.live[&1].withdrawn, "only a candidate");
        assert!(!r.withdraw_sampled(1, seq + 1, true), "another placement at that object");
        assert!(r.withdraw_sampled(1, seq, true));
        assert!(!r.withdraw_sampled(1, seq, true), "once");
        assert!(!r.withdraw_sampled(2, r.live[&2].seq, false), "a target is not withdrawn this way");
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled), (2, 2, 1));
        assert_eq!(r.withdrawn_sampled_pages(), (1, 4));
        assert_eq!(r.title_pages_with(&[(x + K64, x + 2 * K64)], false, true, true), (vec![], vec![1], vec![]), "a page mapped under it");
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled), (1, 1, 0));
        // (unmapped again, then used while withdrawn: back, and what was unmapped is forgotten)
        assert_eq!(r.title_pages_with(&[(x + K64, x + 2 * K64)], true, true, true), (vec![], vec![], vec![(1, seq)]));
        assert!(r.withdraw_sampled(1, seq, true));
        assert_eq!(r.use_again_any(1), Some(vec![]));
        assert_eq!((r.withdrawn_sampled, r.live[&1].gone_pages), (0, 0));
        // (without `sampled` a sampled texture's pages are not even marked)
        assert_eq!(r.title_pages_with(&[(x, x + 4 * K64)], true, true, false), (vec![], vec![], vec![]));
        assert_eq!(r.live[&1].gone_pages, 0);
        // (released while withdrawn: the counts go with it)
        assert!(r.withdraw_sampled(1, seq, false), "with its memory decommitted (no page events)");
        assert!(r.release(1).is_empty());
        assert_eq!((r.withdrawn, r.withdrawn_sampled), (1, 0));
    }

    /// A sampled texture withdrawn because its memory was decommitted has all its own pages marked
    /// gone, so a physical page mapped under it later brings it back; one not 64 KiB aligned
    /// names the page of its first bytes, which has to be gone too (`must_be_gone`).
    #[test]
    fn a_decommitted_sampled_texture_comes_back_with_a_page_mapped_under_it() {
        let mut r = Registry::default();
        let x = 0xf0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Sampled);
        let seq = r.live[&1].seq;
        assert!(r.withdraw_sampled(1, seq, false));
        assert_eq!(r.live[&1].gone_pages, 4, "all its own pages gone");
        assert_eq!(r.title_pages_with(&[(x + K64, x + 2 * K64)], false, true, true), (vec![], vec![1], vec![]), "a page mapped under it");
        assert!(r.live[&1].mapped && !r.live[&1].withdrawn);
        assert_eq!((r.unmapped, r.withdrawn, r.withdrawn_sampled), (0, 0, 0));
        assert_eq!(r.must_be_gone(1, seq, false), [x, x + 4 * K64 - 1], "64 KiB aligned: its first bytes on its own pages");
        // (no page event behind it: every own page, not only the first and last)
        assert_eq!(r.must_be_gone(1, seq, true), [x, x + K64, x + 2 * K64, x + 3 * K64]);
        place(&mut r, 2, x + MIB + 0x1000, (x + MIB + K64, x + MIB + 3 * K64), Kind::Sampled);
        let seq2 = r.live[&2].seq;
        assert_eq!(r.must_be_gone(2, seq2, false), [x + MIB + K64, x + MIB + 3 * K64 - 1, x + MIB + 0x1000], "the page of its first bytes too");
        assert_eq!(r.must_be_gone(2, seq2, true), [x + MIB + K64, x + MIB + 2 * K64, x + MIB + 0x1000]);
        assert_eq!(r.must_be_gone(2, seq2 + 1, true), Vec::<usize>::new(), "another placement at that object");
    }

    /// The sampled textures whose own pages lie all inside freed ranges, each once.
    #[test]
    fn sampled_textures_within_freed_ranges() {
        let mut r = Registry::default();
        let x = 0xe0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Sampled);
        retiring(&mut r, 2, x + 4 * K64, 4 * K64, Kind::Sampled);
        retiring(&mut r, 3, x + 8 * K64, 4 * K64, Kind::Target);
        retiring(&mut r, 4, x + 4 * MIB - 2 * K64, 4 * K64, Kind::Sampled);
        let within = |r: &Registry, ranges: &[(usize, usize)]| r.sampled_within(ranges).into_iter().map(|w| w.0).collect::<Vec<_>>();
        assert_eq!(within(&r, &[(x, x + 6 * K64)]), [1], "2 is half inside");
        assert_eq!(within(&r, &[(x, x + 12 * K64)]), [1, 2], "a target is not");
        assert_eq!(within(&r, &[(x + 2 * MIB, x + 6 * MIB)]), [4], "across two blocks, once");
        let seq = r.live[&1].seq;
        assert!(r.withdraw_sampled(1, seq, false));
        assert_eq!(within(&r, &[(x, x + 6 * K64)]), Vec::<usize>::new(), "withdrawn already");
        assert!(withdrawable(Kind::Sampled, Backing::Pages(1), true) && !withdrawable(Kind::Sampled, Backing::Pages(1), false));
        assert!(withdrawable(Kind::Target, Backing::Pages(1), false) && !withdrawable(Kind::Target, Backing::Arena(1), true));
    }

    /// Only a GPU-owned target on the shared pages that the title holds is withdrawn; without
    /// `withdraw` the pages are only marked.
    #[test]
    fn only_held_targets_on_the_pages_are_withdrawn() {
        let mut r = Registry::default();
        let x = 0xb0_0000_0000usize;
        retiring(&mut r, 1, x, 2 * K64, Kind::Sampled);
        r.place(2, x + MIB, (x + MIB, x + MIB + 2 * K64), Backing::Arena(7), Kind::Target, Desc::default(), Instant::now(), false, true);
        retiring(&mut r, 3, x + 4 * MIB, 2 * K64, Kind::Target);
        assert!(r.release(3).is_empty());
        retiring(&mut r, 4, x + 8 * MIB, 2 * K64, Kind::Target);
        assert_eq!(r.title_pages(&[(x + 8 * MIB, x + 8 * MIB + 2 * K64)], true, false), (vec![], vec![]), "not withdrawing");
        assert!(r.live[&4].all_gone() && !r.live[&4].withdrawn);
        let all = [(x, x + 2 * K64), (x + MIB, x + MIB + 2 * K64), (x + 4 * MIB, x + 4 * MIB + 2 * K64)];
        assert_eq!(r.title_pages(&all, true, true), (vec![], vec![]), "sampled, in an arena, released");
        assert_eq!(r.unmapped, 0);
    }

    /// A superseded target whose pages the title unmapped stays off the shared pages when the
    /// newer one goes (withdrawn), and comes back with its memory; used again while withdrawn it
    /// goes back on them, superseded by nothing.
    #[test]
    fn a_superseded_target_with_its_pages_unmapped_stays_off_them() {
        let mut r = Registry::default();
        let x = 0xc0_0000_0000usize;
        retiring(&mut r, 1, x, 4 * K64, Kind::Target);
        assert_eq!(retiring(&mut r, 2, x + 2 * K64, 4 * K64, Kind::Target).0, [1]);
        assert_eq!(r.title_pages(&[(x, x + 4 * K64)], true, true), (vec![], vec![]), "superseded already: only marked");
        assert!(r.release(2).is_empty(), "withdrawn instead of mapped again");
        assert!(r.live[&1].withdrawn);
        assert_eq!((r.unmapped, r.withdrawn), (1, 1));
        assert_eq!(r.use_again_any(1), Some(vec![]), "used while withdrawn: back on the pages");
        assert_eq!((r.unmapped, r.withdrawn), (0, 0));
        assert_eq!(r.use_again_any(1), None, "once");
    }

    #[test]
    fn a_placement_on_the_pages_is_found_at_its_address_only() {
        let mut r = Registry::default();
        place(&mut r, 1, 0x40_0000, (0x40_0000, 0x42_0000), Kind::Target);
        place(&mut r, 2, 0x50_1000, (0x51_0000, 0x51_0000), Kind::Sampled);
        assert!(r.on_pages_at(0x40_0000));
        assert!(!r.on_pages_at(0x41_0000), "inside its own pages: not at its address");
        assert!(r.on_pages_at(0x50_1000), "one without pages of its own: at its address");
        assert!(!r.on_pages_at(0x50_2000));
        r.release(2);
        assert!(!r.on_pages_at(0x50_1000), "released by the title");
    }

    /// A sampled alias at the same address with the same texels (e.g. R9G9B9E5 over an R32_UINT
    /// UAV target) must not supersede the target even when their owned page ranges differ by a
    /// trailing page.
    #[test]
    fn same_address_same_texels_alias_pair_does_not_supersede() {
        let mut r = Registry::default();
        let at = 0x10_7720_7400usize;
        let p0 = at.next_multiple_of(K64);
        let d = |format: i32, flags: i32| Desc { width: 640, height: 360, depth: 1, mips: 1, format, flags };
        let out_uav = r.place(1, at, (p0, p0 + 14 * K64), Backing::Pages(1), Kind::Target, d(42, 4), Instant::now(), false, true);
        assert!(out_uav.victims.is_empty());
        let out_srv = r.place(2, at, (p0, p0 + 15 * K64), Backing::Pages(1), Kind::Sampled, d(67, 0), Instant::now(), false, true);
        assert!(out_srv.victims.is_empty(), "same-VA same-texels alias must not supersede its UAV target");
        assert!(!r.superseded(1));
        assert_eq!(r.unmapped, 0);
    }

    /// A target superseded by a newer overlapping placement at another address is remapped when
    /// used again (e.g. via descriptor-table binding).
    #[test]
    fn superseded_target_remaps_on_use_again() {
        let mut r = Registry::default();
        let at = 0x10_b69b_c200usize;
        let p0 = at.next_multiple_of(K64);
        let d = |format: i32| Desc { width: 480, height: 272, depth: 1, mips: 1, format, flags: 4 };
        r.place(10, at, (p0, p0 + 7 * K64), Backing::Pages(1), Kind::Target, d(24), Instant::now(), false, true);
        let out = r.place(11, at - 0x7_f800, (p0 - 7 * K64, p0 + K64), Backing::Pages(1), Kind::Target, d(42), Instant::now(), false, true);
        assert_eq!(out.victims, vec![10]);
        assert!(r.superseded(10));
        assert_eq!(r.unmapped, 1);
        assert_eq!(r.use_again(10), vec![11]);
        assert!(!r.superseded(10));
        assert_eq!(r.unmapped, 0);
    }
}

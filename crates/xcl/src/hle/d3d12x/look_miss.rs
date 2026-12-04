//! Diagnostic (`XCL_LOOK_STATS=2`, changes nothing): what the hot looks for CPU writes miss
//! (`title_textures::take_hot`), one line every 10 s. A write to a block that cooled (no write found
//! for `hot_for`) waits for the walk to make it hot again; submits until then read it as it was. The
//! line has: the pages looks took from blocks the walk made hot, and how long and how many submits
//! after they cooled; those blocks by time and presents since; the gap between two looks finding
//! writes in a block; walk finds next to a block hot at the look before (±1 block, same range); the
//! bytes a look would cover with 2 MiB or 256 KiB blocks and 4/16/64 MiB gaps (every 64th look, after
//! its time was taken; 256 KiB is an upper bound); `upload_all`'s `written_pages` peeks.
//!
//! Lock order: `MISS` is a leaf, taken by the submitting thread after a look's `end_looking` with
//! `HOT` let go (holding `ONE_LOOK` only), by the look-ahead thread after its round and by the walk
//! after it let go of `HOT`; never with `HOT` or `WATCH_CACHE` held, and nothing is locked under it
//! (the counterfactual's runs are made and the line is logged after it is let go).

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// the counterfactual's small block (and the pieces counted), its large one, its gaps
const FINE: usize = 256 << 10;
const COARSE: usize = 2 << 20;
const GAPS: [usize; 3] = [4 << 20, 16 << 20, 64 << 20];
/// the upper ends of the steps by ms, submits (0, 1-3, 4-15, …) and presents (0, 1, 2, 3, 4-7, more)
const MS_STEPS: [u64; 7] = [250, 500, 1_000, 2_000, 4_000, 8_000, 16_000];
const SUBMIT_STEPS: [u64; 5] = [1, 4, 16, 64, 256];
const PRESENT_STEPS: [u64; 5] = [1, 2, 3, 4, 8];
/// a block's record untouched for this long goes; the looks' marks are kept for a minute
const FORGET: Duration = Duration::from_secs(120);
const MARKS_FOR: Duration = Duration::from_secs(60);

/// a moment: when, presents and submits so far (`present::activity`)
type Mark = (Instant, u64, u64);

/// The step of `v` (`steps`: their upper ends, ascending).
fn step(steps: &[u64], v: u64) -> usize {
    steps.partition_point(|&e| e <= v)
}

/// The `q` % percentile of `v` (0: none).
fn percentile(v: &mut [u64], q: usize) -> u64 {
    if v.is_empty() {
        return 0;
    }
    let k = (v.len() - 1) * q / 100;
    *v.select_nth_unstable(k).1
}

/// What the walk found in one step (`title_textures::walk`).
#[derive(Default)]
pub(super) struct WalkFinds {
    /// (piece of `FINE`, or of the block when smaller; pages found in it), ascending
    pub(super) pieces: Vec<(usize, u32)>,
    /// the blocks it made hot, with when one still in the hot map had cooled
    pub(super) made: Vec<(usize, Option<Instant>)>,
}

impl WalkFinds {
    /// Pages the walk found written (ascending), blocks of `block`.
    pub(super) fn add_pages(&mut self, pages: impl IntoIterator<Item = usize>, block: usize) {
        for p in pages.into_iter().map(|p| p & !(FINE.min(block) - 1)) {
            match self.pieces.last_mut() {
                Some(l) if l.0 == p => l.1 += 1,
                _ => self.pieces.push((p, 1)),
            }
        }
    }

    pub(super) fn clear(&mut self) {
        self.pieces.clear();
        self.made.clear();
    }
}

/// The counters of one line.
#[derive(Default)]
struct Period {
    /// looks, bytes their runs covered
    looks: u64,
    covered: u64,
    /// misses: pages, blocks, blocks never seen hot, ms and submits after the walk found them
    miss: [u64; 5],
    miss_ms: [u64; MS_STEPS.len() + 1],
    miss_submits: [u64; SUBMIT_STEPS.len() + 1],
    /// reheats, blocks the walk made hot that were never seen hot
    reheats: u64,
    first: u64,
    reheat_ms: [u64; MS_STEPS.len() + 1],
    reheat_presents: [u64; PRESENT_STEPS.len() + 1],
    /// re-write gaps (ms, 65536 at most); all of them, those at least `hot_for`
    gaps: Vec<u64>,
    gaps_n: [u64; 2],
    /// pages in blocks the walk made hot, those next to a hot block, such blocks
    walk: [u64; 3],
    /// bytes covered [256 KiB, 2 MiB][gap], and of how many looks
    would: [[u64; GAPS.len()]; 2],
    would_n: u64,
}

#[derive(Default)]
struct Miss {
    /// block -> when it left the hot set (`hot_runs` dropped it)
    cooled: HashMap<usize, Instant>,
    /// block -> when the walk made it hot, and when it had cooled (None: never seen hot)
    walked: HashMap<usize, (Mark, Option<Instant>)>,
    /// block -> when a look last found a written page in it; piece -> when a look or the walk did
    found: HashMap<usize, Instant>,
    fine: HashMap<usize, Instant>,
    /// the hot blocks the last look made its runs of (ascending)
    hot: Vec<usize>,
    /// the marks of the looks, oldest first
    marks: VecDeque<Mark>,
    /// looks so far, the one the counterfactual was last made after, when the line began
    seq: u64,
    counterfactual_at: u64,
    since: Option<Instant>,
    p: Period,
}

impl Miss {
    /// The mark of the first look at `c` or after it (`now` when none was).
    fn at(&self, c: Instant, now: Mark) -> Mark {
        self.marks.get(self.marks.partition_point(|m| m.0 < c)).copied().unwrap_or(now)
    }

    /// The walk found `finds` in `[lo, hi)` (one watched range), blocks of `block`.
    fn walk_found(&mut self, (lo, hi): (usize, usize), finds: &WalkFinds, block: usize, now: Mark) {
        for &(p, _) in &finds.pieces {
            self.fine.insert(p & !(FINE - 1), now.0);
        }
        let mut made: Vec<usize> = Vec::with_capacity(finds.made.len());
        for &(b, seen) in &finds.made {
            let cooled = self.cooled.remove(&b);
            let cooled = seen.or(cooled);
            if let Some(c) = cooled {
                self.p.reheats += 1;
                self.p.reheat_ms[step(&MS_STEPS, now.0.saturating_duration_since(c).as_millis() as u64)] += 1;
                self.p.reheat_presents[step(&PRESENT_STEPS, now.1.saturating_sub(self.at(c, now).1))] += 1;
            } else {
                self.p.first += 1;
            }
            self.walked.insert(b, (now, cooled));
            made.push(b);
        }
        made.sort_unstable();
        let hot = |b: usize| self.hot.binary_search(&b).is_ok();
        let mut last = usize::MAX;
        for &(p, n) in &finds.pieces {
            let b = p & !(block - 1);
            if made.binary_search(&b).is_err() {
                continue;
            }
            self.p.walk[0] += n as u64;
            if (b > lo && hot(b - block)) || (b + block < hi && hot(b + block)) {
                self.p.walk[1] += n as u64;
                self.p.walk[2] += (b != last) as u64;
                last = b;
            }
        }
    }

    /// A look took `pages` (about ascending) over runs covering `covered` bytes; its `hot_runs`
    /// dropped `cooled` and made the runs of `hot`.
    #[allow(clippy::too_many_arguments)]
    fn look_took(&mut self, pages: &[usize], cooled: &[(usize, Instant)], hot: Vec<usize>, covered: usize, block: usize, keep: Duration, now: Mark) {
        self.cooled.extend(cooled.iter().copied());
        self.marks.push_back(now);
        while self.marks.front().is_some_and(|m| now.0.saturating_duration_since(m.0) > MARKS_FOR) {
            self.marks.pop_front();
        }
        self.since.get_or_insert(now.0);
        (self.seq, self.p.looks, self.p.covered, self.hot) = (self.seq + 1, self.p.looks + 1, self.p.covered + covered as u64, hot);
        let (mut blocks, mut piece): (Vec<(usize, u64)>, usize) = (Vec::new(), usize::MAX);
        for &p in pages {
            // (a map insert a piece, not a page: this is inside the look's time)
            if p & !(FINE - 1) != piece {
                piece = p & !(FINE - 1);
                self.fine.insert(piece, now.0);
            }
            match blocks.last_mut() {
                Some(l) if l.0 == p & !(block - 1) => l.1 += 1,
                _ => blocks.push((p & !(block - 1), 1)),
            }
        }
        blocks.sort_unstable();
        blocks.dedup_by(|a, b| a.0 == b.0 && {
            b.1 += a.1;
            true
        });
        for (b, n) in blocks {
            if let Some((walk, cooled)) = self.walked.remove(&b) {
                let m = &mut self.p.miss;
                m[0] += n;
                m[1] += 1;
                m[2] += cooled.is_none() as u64;
                m[3] += now.0.saturating_duration_since(walk.0).as_millis() as u64;
                m[4] += now.2.saturating_sub(walk.2);
                if let Some(c) = cooled {
                    self.p.miss_ms[step(&MS_STEPS, now.0.saturating_duration_since(c).as_millis() as u64)] += 1;
                    self.p.miss_submits[step(&SUBMIT_STEPS, now.2.saturating_sub(self.at(c, now).2))] += 1;
                }
            }
            if let Some(before) = self.found.insert(b, now.0) {
                let gap = now.0.saturating_duration_since(before);
                self.p.gaps_n[0] += 1;
                self.p.gaps_n[1] += (gap >= keep) as u64;
                if self.p.gaps.len() < 1 << 16 {
                    self.p.gaps.push(gap.as_millis() as u64);
                }
            }
        }
    }

    /// The hot sets of the counterfactual every 64th look: (2 MiB blocks, 256 KiB pieces).
    fn counterfactual_due(&mut self, block: usize, keep: Duration, now: Instant) -> Option<(Vec<usize>, Vec<usize>)> {
        if self.seq == self.counterfactual_at || self.seq % 64 != 0 || self.hot.is_empty() {
            return None;
        }
        self.counterfactual_at = self.seq;
        Some(grids(&self.hot, &self.fine, block, keep, now))
    }

    /// The line once 10 s passed; the counters start again and old records go.
    fn line(&mut self, keep: Duration, now: Instant, peeks: [u64; 4]) -> Option<String> {
        let secs = now.saturating_duration_since(self.since?).as_secs_f64();
        if secs < 10.0 {
            return None;
        }
        let mut p = std::mem::take(&mut self.p);
        self.since = Some(now);
        for m in [&mut self.cooled, &mut self.found, &mut self.fine] {
            m.retain(|_, t| now.saturating_duration_since(*t) < FORGET);
        }
        self.walked.retain(|_, (w, _)| now.saturating_duration_since(w.0) < FORGET);
        let per = |v: u64, of: u64| v as f64 / of.max(1) as f64;
        let mb = |v: u64, of: u64| per(v, of) / (1u64 << 20) as f64;
        let hist = |h: &[u64]| h.iter().map(u64::to_string).collect::<Vec<_>>().join("/");
        let (median, p90) = (percentile(&mut p.gaps, 50), percentile(&mut p.gaps, 90));
        let w = p.would.map(|g| g.map(|v| format!("{:.0}", mb(v, p.would_n))).join("/"));
        let m = p.miss;
        Some(format!(
            "D3D12.X: look misses ({secs:.0} s, {} looks): {} pages in {} blocks the walk had made hot taken ({} of the blocks never seen hot), {:.0} ms and {:.1} submits after the walk found them on average; they left the hot set before, ms <250/<500/<1000/<2000/<4000/<8000/<16000/more: {}, submits 0/1-3/4-15/16-63/64-255/more: {}; reheats: {} blocks the walk found written after they cooled ({} never seen hot), cooled before ms: {}, presents 0/1/2/3/4-7/more: {}; re-write gap of a block between looks finding writes: median {median} ms, p90 {p90} ms, {} of {} at least hot_for ({} ms); frontier: {} of the {} pages the walk found in blocks it made hot ({} blocks) next to a block hot at the look before; a look would cover with 2 MiB blocks and a gap of 4/16/64 MiB {} MB, with 256 KiB {} MB ({} samples; the looks covered {:.0} MB); upload_all peeked at written_pages {} times ({:.2} ms, {:.0} MB, {} pages found)",
            p.looks, m[0], m[1], m[2], per(m[3], m[1]), per(m[4], m[1]), hist(&p.miss_ms), hist(&p.miss_submits),
            p.reheats, p.first, hist(&p.reheat_ms), hist(&p.reheat_presents), p.gaps_n[1], p.gaps_n[0], keep.as_millis(),
            p.walk[1], p.walk[0], p.walk[2], w[1], w[0], p.would_n, mb(p.covered, p.looks),
            peeks[0], peeks[1] as f64 / 1e6, mb(peeks[2], 1), peeks[3]
        ))
    }
}

/// The counterfactual's hot sets from the hot blocks `hot` (ascending, `block` long): 2 MiB blocks,
/// and 256 KiB pieces (of larger blocks: those of `fine` found within `keep`, all of a block with none).
fn grids(hot: &[usize], fine: &HashMap<usize, Instant>, block: usize, keep: Duration, now: Instant) -> (Vec<usize>, Vec<usize>) {
    let coarsen = |to: usize| {
        let mut v: Vec<usize> = hot.iter().map(|&b| b & !(to - 1)).collect();
        v.dedup();
        v
    };
    if block <= FINE {
        return (coarsen(COARSE), coarsen(FINE));
    }
    let mut pieces: Vec<usize> =
        fine.iter().filter(|&(&p, t)| now.saturating_duration_since(*t) < keep && hot.binary_search(&(p & !(block - 1))).is_ok()).map(|(&p, _)| p).collect();
    pieces.sort_unstable();
    let mut all = Vec::with_capacity(pieces.len());
    for &b in hot {
        match &pieces[pieces.partition_point(|&p| p < b)..pieces.partition_point(|&p| p < b + block)] {
            [] => all.extend((b..b + block).step_by(FINE)),
            some => all.extend_from_slice(some),
        }
    }
    (coarsen(COARSE), all)
}

static MISS: Mutex<Option<Miss>> = Mutex::new(None);

/// `upload_all`'s peeks at written pages: [peeks, ns, bytes peeked at, pages found]
static PEEKS: super::look_stats::Sums<4> = super::look_stats::Sums::new();

fn with<R>(f: impl FnOnce(&mut Miss) -> R) -> R {
    f(MISS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Miss::default))
}

fn mark_now() -> Mark {
    let (presents, submits) = super::present::activity();
    (Instant::now(), presents, submits)
}

/// The blocks a look-ahead round's `hot_runs` dropped, each with when it cooled.
pub(super) fn cooled(blocks: &[(usize, Instant)]) {
    if !blocks.is_empty() {
        with(|s| s.cooled.extend(blocks.iter().copied()));
    }
}

/// The walk's finds in one step of the range `[lo, hi)`, blocks of `block`.
pub(super) fn walk_found(range: (usize, usize), finds: &WalkFinds, block: usize) {
    if !finds.pieces.is_empty() || !finds.made.is_empty() {
        let now = mark_now();
        with(|s| s.walk_found(range, finds, block, now));
    }
}

/// A look took `pages` over runs covering `covered` bytes; its `hot_runs` dropped `cooled` and made
/// its runs of `hot`.
pub(super) fn look_took(pages: &[usize], cooled: &[(usize, Instant)], hot: Vec<usize>, covered: usize, block: usize, keep: Duration) {
    let now = mark_now();
    with(|s| s.look_took(pages, cooled, hot, covered, block, keep, now));
}

/// After a look's time was taken: the counterfactual when due (`covered`: the bytes the runs of
/// these hot blocks (ascending) of this size with this gap cover), and the line.
pub(super) fn after_look(block: usize, keep: Duration, mut covered: impl FnMut(&[usize], usize, usize) -> u64) {
    let now = Instant::now();
    let due = with(|s| s.counterfactual_due(block, keep, now));
    let would = due.map(|(coarse, fine)| [GAPS.map(|gap| covered(&fine, FINE, gap)), GAPS.map(|gap| covered(&coarse, COARSE, gap))]);
    let line = with(|s| {
        if let Some(w) = would {
            s.p.would_n += 1;
            s.p.would.iter_mut().flatten().zip(w.iter().flatten()).for_each(|(a, b)| *a += b);
        }
        // (the peeks are taken only with the line)
        s.since.is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_secs(10)).then(|| s.line(keep, now, PEEKS.take())).flatten()
    });
    if let Some(line) = line {
        crate::xlog_info!("{line}");
    }
}

/// `upload_all` peeked at the written pages of `bytes` of a texture in `took` and found `pages`.
pub(super) fn peek(took: Duration, bytes: usize, pages: usize) {
    for (k, v) in [1, took.as_nanos() as u64, bytes as u64, pages as u64].into_iter().enumerate() {
        PEEKS.add(k, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;
    const BASE: usize = 0x10_0000_0000;

    #[test]
    fn steps_percentiles_and_pieces() {
        assert_eq!([0, 249, 250, 999, 1_000, 16_000].map(|v| step(&MS_STEPS, v)), [0, 0, 1, 2, 3, 7]);
        assert_eq!([0, 1, 3, 4, 7, 8].map(|v| step(&PRESENT_STEPS, v)), [0, 1, 3, 4, 4, 5]);
        let mut v: Vec<u64> = (1..=100).rev().collect();
        assert_eq!((percentile(&mut v, 50), percentile(&mut v, 90), percentile(&mut [], 50)), (50, 90, 0));
        let mut f = WalkFinds::default();
        f.add_pages([BASE, BASE + 0x1000, BASE + FINE, BASE + 3 * MB], 2 * MB);
        assert_eq!(f.pieces, vec![(BASE, 2), (BASE + FINE, 1), (BASE + 3 * MB, 1)]);
        f.clear();
        f.add_pages([BASE, BASE + (64 << 10)], 64 << 10);
        assert_eq!(f.pieces, vec![(BASE, 1), (BASE + (64 << 10), 1)]);
    }

    /// A block cools, the walk finds it written two presents later, the next look takes it: a
    /// reheat, a miss after the cooling, and a frontier find next to a block hot before.
    #[test]
    fn a_cooled_block_the_walk_finds_is_a_reheat_and_a_miss() {
        let (block, keep, t0) = (2 * MB, Duration::from_millis(1500), Instant::now());
        let at = |ms: u64| t0 + Duration::from_millis(ms);
        let mut s = Miss::default();
        s.look_took(&[BASE + 0x1000], &[], vec![BASE, BASE + block], 4 * MB, block, keep, (at(0), 10, 100));
        s.look_took(&[BASE + 0x2000], &[], vec![BASE, BASE + block], 4 * MB, block, keep, (at(1000), 11, 130));
        assert_eq!((s.p.gaps_n, s.p.gaps.clone()), ([1, 0], vec![1000]));
        // block 2 (next to the hot block 1) cooled at 1200 ms, the look at 1300 ms dropped it
        s.look_took(&[], &[(BASE + 2 * block, at(1200))], vec![BASE, BASE + block], 4 * MB, block, keep, (at(1300), 11, 140));
        let mut f = WalkFinds::default();
        f.add_pages([BASE + 2 * block, BASE + 2 * block + 0x1000, BASE + 2 * block + FINE, BASE + 20 * block], block);
        f.made.extend([(BASE + 2 * block, None), (BASE + 20 * block, None)]);
        s.walk_found((BASE, BASE + 64 * MB), &f, block, (at(2000), 13, 170));
        assert_eq!((s.p.reheats, s.p.first, s.p.reheat_ms[2], s.p.reheat_presents[2]), (1, 1, 1, 1));
        assert_eq!(s.p.walk, [4, 3, 1]);
        s.look_took(&[BASE + 2 * block + 0x1000, BASE + 20 * block], &[], vec![BASE], 8 * MB, block, keep, (at(2100), 13, 175));
        // (900 ms after the cooling; the first look after it was at 140 submits)
        assert_eq!((s.p.miss, s.p.miss_ms[2], s.p.miss_submits[step(&SUBMIT_STEPS, 35)]), ([2, 2, 1, 200, 10], 1, 1));
        assert!(s.walked.is_empty() && s.cooled.is_empty());
        // one still in the hot map counts from when it cooled there
        f.clear();
        f.add_pages([BASE + 40 * block], block);
        f.made.push((BASE + 40 * block, Some(at(2050))));
        s.walk_found((BASE, BASE + 128 * MB), &f, block, (at(2150), 13, 176));
        assert_eq!((s.p.reheats, s.p.reheat_ms[0], s.p.reheat_presents[0]), (2, 1, 1));
        assert!(s.line(keep, at(5000), [0; 4]).is_none());
        let line = s.line(keep, at(10_000), [2, 3_000_000, 4 * MB as u64, 7]).unwrap();
        assert!(line.contains("2 pages in 2 blocks the walk had made hot") && line.contains("written_pages 2 times (3.00 ms, 4 MB, 7 pages"), "{line}");
        assert_eq!((s.p.looks, s.p.reheats), (0, 0));
    }

    #[test]
    fn the_counterfactual_hot_sets() {
        let (block, keep, now) = (2 * MB, Duration::from_millis(1500), Instant::now() + Duration::from_secs(10));
        // block 0: a piece found lately, one long ago; block 1: none (made hot by a commit); one not hot
        let fine = HashMap::from([(BASE + FINE, now - Duration::from_millis(100)), (BASE + 2 * FINE, now - Duration::from_secs(5)), (BASE + 8 * MB, now)]);
        let (coarse, pieces) = grids(&[BASE, BASE + block], &fine, block, keep, now);
        assert_eq!(coarse, vec![BASE, BASE + block]);
        assert_eq!(pieces, std::iter::once(BASE + FINE).chain((BASE + block..BASE + 2 * block).step_by(FINE)).collect::<Vec<_>>());
        let small = 64 << 10;
        assert_eq!(grids(&[BASE, BASE + small, BASE + FINE + small], &fine, small, keep, now), (vec![BASE], vec![BASE, BASE + FINE]));
        let mut s = Miss { hot: vec![BASE], seq: 63, ..Miss::default() };
        assert!(s.counterfactual_due(block, keep, now).is_none());
        s.seq = 64;
        assert!(s.counterfactual_due(block, keep, now).is_some() && s.counterfactual_due(block, keep, now).is_none());
    }
}

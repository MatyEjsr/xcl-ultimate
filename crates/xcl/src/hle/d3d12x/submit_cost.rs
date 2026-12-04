//! Diagnostic: where the time of a title's submit (ExecuteCommandLists) goes, as averages over the
//! last 1024 of them (logged; a few relaxed adds a submit).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Cumulative microseconds by stage, and the submits counted.
static SUM: [AtomicU64; STAGES] = [const { AtomicU64::new(0) }; STAGES];
const LOCK: usize = 0;
const REFRESH: usize = 1;
const DRIVER: usize = 2;
const AFTER: usize = 3;
const TOTAL: usize = 4;
const N: usize = 5;
const RECHECK: usize = 6;
const RANGES: usize = 7;
const TEXTURES: usize = 8;
/// what lies between the stages above: the whole call of the refresh (its lock wait and the
/// refresh with what it does around them), the lists made ready for the PC, the waits for a list's
/// previous submit, the whole of the lists' submission (the driver and after stages of each piece
/// with the work between pieces), and the end after it
const CALL: usize = 9;
const LISTS: usize = 10;
const PREVIOUS: usize = 11;
const EXEC: usize = 12;
const END: usize = 13;
/// between the pieces of a submit split at a wait (`list_x::execute_with_waits_on`): the waits,
/// the sparse windows brought up to date again, and how many splits (a count)
const SPLIT_WAITS: usize = 14;
const SPLIT_SPARSE: usize = 15;
const SPLITS: usize = 16;
const STAGES: usize = 17;

pub(super) fn add(stage: usize, d: Duration) {
    SUM[stage].fetch_add(d.as_micros() as u64, Ordering::Relaxed);
}

pub(super) fn call(d: Duration) {
    add(CALL, d);
}

pub(super) fn lists(d: Duration) {
    add(LISTS, d);
}

pub(super) fn previous(d: Duration) {
    add(PREVIOUS, d);
}

pub(super) fn exec(d: Duration) {
    add(EXEC, d);
}

pub(super) fn end(d: Duration) {
    add(END, d);
}

/// A submit was split at a wait: the wait's time, and that of the sparse windows' update after it.
pub(super) fn split(waits: Duration, sparse: Duration) {
    add(SPLIT_WAITS, waits);
    add(SPLIT_SPARSE, sparse);
    SUM[SPLITS].fetch_add(1, Ordering::Relaxed);
}

/// The part of the average line for what lies outside the stages it names, from the averages a
/// submit (`ms`, ms; `SPLITS` as a count a submit): the refresh's call around its lock wait and
/// itself, the lists made ready, the waits for previous submits, the splits (the submission but its
/// driver and after stages and those waits), and the end.
fn outside_part(ms: &[f64; STAGES]) -> String {
    let entry = (ms[CALL] - ms[LOCK] - ms[REFRESH]).max(0.0);
    let splits = (ms[EXEC] - ms[DRIVER] - ms[AFTER] - ms[PREVIOUS]).max(0.0);
    format!(
        "outside them: entry {:.2}, lists {:.2}, previous submits {:.2}, splits {:.2} (waits {:.2}, sparse again {:.2}; {:.2} a submit), end {:.2}",
        entry, ms[LISTS], ms[PREVIOUS], splits, ms[SPLIT_WAITS], ms[SPLIT_SPARSE], ms[SPLITS], ms[END]
    )
}

/// the wait for the refresh lock, and the refresh itself
pub(super) fn lock_wait(d: Duration) {
    add(LOCK, d);
}

pub(super) fn refresh(d: Duration) {
    add(REFRESH, d);
}

/// the PC ExecuteCommandLists of a chunk of the title's lists, and everything XCL does after it
pub(super) fn driver(d: Duration) {
    add(DRIVER, d);
}

pub(super) fn after(d: Duration) {
    add(AFTER, d);
}

/// parts of the refresh: re-checking the sources in GPU views, the watched ranges, the textures'
/// uploads (beside the parts `sparse` counts)
pub(super) fn recheck(d: Duration) {
    add(RECHECK, d);
}

pub(super) fn ranges(d: Duration) {
    add(RANGES, d);
}

pub(super) fn textures(d: Duration) {
    add(TEXTURES, d);
}

/// The texture uploads: [looked at, unchanged, uploaded, bytes compared, bytes uploaded, µs
/// comparing, batches, µs uploading].
static TEX: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Textures with written pages were compared with what those held.
pub(super) fn textures_compared(textures: usize, unchanged: usize, bytes: usize, took: Duration) {
    TEX[0].fetch_add(textures as u64, Ordering::Relaxed);
    TEX[1].fetch_add(unchanged as u64, Ordering::Relaxed);
    TEX[3].fetch_add(bytes as u64, Ordering::Relaxed);
    TEX[5].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

/// A batch of textures, or of parts of them, went up.
pub(super) fn textures_uploaded(textures: usize, bytes: usize, took: Duration) {
    TEX[2].fetch_add(textures as u64, Ordering::Relaxed);
    TEX[4].fetch_add(bytes as u64, Ordering::Relaxed);
    TEX[6].fetch_add(1, Ordering::Relaxed);
    TEX[7].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
}

/// `XCL_LOOK_STATS=2` (`look_stats::deep`): the parts of the refresh beside the ones the average
/// line names, those of its texture uploads, the reads of title memory with holes and why textures
/// went up whole – µs for a part, else a count (bytes, calls). Added from any thread (the refresh of
/// `title_textures::refresh` too, as the average line's look and textures are); `IN_FLIGHT_MOST` is
/// a maximum, taken at each line.
static PART: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
/// the refresh outside the look, sparse, ranges, recheck and textures (`rest`): the look's
/// diagnostics, the sparse update as a whole and the part of it that is not its lock, scan and
/// upload (gates, retries; with how many retries), the video memory's tile mappings, the twins of
/// written pages, the streamed textures rechecked, the ones under unmapped memory, the selection of
/// textures, the stream recheck seeded and the wait for XCL's own uploads
pub(super) const DIAG: usize = 0;
pub(super) const SPARSE: usize = 1;
pub(super) const SPARSE_GATES: usize = 2;
pub(super) const SPARSE_RETRIES: usize = 3;
pub(super) const VRAM: usize = 4;
pub(super) const TWINS: usize = 5;
pub(super) const STREAM: usize = 6;
pub(super) const UNMAPPED: usize = 7;
pub(super) const SELECT: usize = 8;
pub(super) const SEED: usize = 9;
pub(super) const OWN_WAIT: usize = 10;
/// the textures: the levels given pages (and the bytes of the textures they were read for), the
/// upload buffer taken (misses of the free list, the bytes made for them), filled, the list recorded
/// and executed, the uploads in flight reclaimed (sleeps, the most bytes in flight), the tile
/// mappings before the upload
pub(super) const LEVELS: usize = 11;
pub(super) const LEVELS_BYTES: usize = 12;
pub(super) const TAKE: usize = 13;
pub(super) const TAKE_MISSES: usize = 14;
pub(super) const TAKE_NEW_BYTES: usize = 15;
pub(super) const FILL: usize = 16;
pub(super) const RECORD: usize = 17;
pub(super) const RECLAIM: usize = 18;
pub(super) const RECLAIM_SLEEPS: usize = 19;
pub(super) const IN_FLIGHT_MOST: usize = 20;
pub(super) const SUBMIT_VRAM: usize = 21;
/// reads of title memory with holes (`read_committed_in`): ReadProcessMemory refused, VirtualQuery
/// calls (the per-read walk and `CommitMap`'s), µs of the read refused and its walk or map, or of
/// the copy by a known map's runs (all threads, the submitting one's), bytes zero-filled
pub(super) const HOLE_REFUSED: usize = 22;
pub(super) const HOLE_QUERIES: usize = 23;
pub(super) const HOLE_US: usize = 24;
pub(super) const HOLE_US_SUBMITTER: usize = 25;
pub(super) const HOLE_ZEROS: usize = 26;
/// the textures put in a batch, those whole, and the bytes of both kinds
pub(super) const UPLOADS: usize = 27;
pub(super) const WHOLE: usize = 28;
pub(super) const WHOLE_BYTES: usize = 29;
pub(super) const PARTS_BYTES: usize = 30;
/// why a texture went up whole (or will): pending when registered, its source changed, its page
/// mappings changed while shadowed, memory under it unmapped, the stream recheck, a failed batch
/// retried, a texture with no page hashes written, its hashes forgotten (a level left without
/// pages), a level given fresh pages
pub(super) const WHY_NEW: usize = 31;
pub(super) const WHY_SOURCE: usize = 32;
pub(super) const WHY_MAPPING: usize = 33;
pub(super) const WHY_UNMAPPED: usize = 34;
pub(super) const WHY_STREAM: usize = 35;
pub(super) const WHY_RETRY: usize = 36;
pub(super) const WHY_EMPTY: usize = 37;
pub(super) const WHY_FORGOTTEN: usize = 38;
pub(super) const WHY_FRESH: usize = 39;
const PARTS: usize = 40;

/// The start of a part (`XCL_LOOK_STATS=2` only: None and no clock read otherwise).
#[inline]
pub(super) fn start() -> Option<Instant> {
    super::look_stats::deep().then(Instant::now)
}

/// The part `i` that began at `t0` (`start`) is done.
#[inline]
pub(super) fn part(i: usize, t0: Option<Instant>) {
    if let Some(t0) = t0 {
        PART[i].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `n` more of count `i` (`XCL_LOOK_STATS=2` only).
#[inline]
pub(super) fn count(i: usize, n: u64) {
    if super::look_stats::deep() {
        PART[i].fetch_add(n, Ordering::Relaxed);
    }
}

/// `v` for the maximum `i` (`XCL_LOOK_STATS=2` only).
#[inline]
pub(super) fn most(i: usize, v: u64) {
    if super::look_stats::deep() {
        PART[i].fetch_max(v, Ordering::Relaxed);
    }
}

/// The lines of the parts, from what was added in 1024 submits (`d`; `IN_FLIGHT_MOST` the most
/// seen), the average line's rest and textures and the textures line's compare (ms a submit).
/// `unnamed` and `other` are what the named parts leave of rest and textures: not kept at 0, so an
/// overlap shows as well as a gap.
fn parts_lines(d: &[u64; PARTS], rest: f64, textures: f64, compare: f64) -> (String, String) {
    let ms = |i: usize| d[i] as f64 / 1024.0 / 1000.0;
    let mb = |i: usize| d[i] as f64 / 1e6;
    let named = ms(DIAG) + ms(SPARSE_GATES) + ms(VRAM) + ms(TWINS) + ms(STREAM) + ms(UNMAPPED) + ms(SELECT) + ms(SEED) + ms(OWN_WAIT);
    let tex = compare + ms(LEVELS) + ms(TAKE) + ms(FILL) + ms(RECORD) + ms(RECLAIM) + ms(SUBMIT_VRAM);
    let parts = format!(
        "submit cost, refresh parts of these 1024 (ms a submit): diag {:.2}, sparse {:.2} (gates+retries {:.2}, {} retries), vram {:.2}, twins {:.2}, stream recheck {:.2}, unmapped {:.2}, select {:.2}, seed {:.2}, own-uploads wait {:.2}, unnamed {:.2} | textures {:.2} = compare {:.2} + levels {:.2} ({:.1} MB read) + take {:.2} ({} misses, {:.1} MB new) + fill {:.2} + record/exec {:.2} + reclaim {:.2} ({} sleeps, most in flight {:.0} MB) + vram {:.2} + other {:.2}",
        ms(DIAG),
        ms(SPARSE),
        ms(SPARSE_GATES),
        d[SPARSE_RETRIES],
        ms(VRAM),
        ms(TWINS),
        ms(STREAM),
        ms(UNMAPPED),
        ms(SELECT),
        ms(SEED),
        ms(OWN_WAIT),
        rest - named,
        textures,
        compare,
        ms(LEVELS),
        mb(LEVELS_BYTES),
        ms(TAKE),
        d[TAKE_MISSES],
        mb(TAKE_NEW_BYTES),
        ms(FILL),
        ms(RECORD),
        ms(RECLAIM),
        d[RECLAIM_SLEEPS],
        d[IN_FLIGHT_MOST] as f64 / (1u64 << 20) as f64,
        ms(SUBMIT_VRAM),
        textures - tex
    );
    let reads = format!(
        "submit cost, texture reads and whole uploads of these 1024: hole reads {} refused, {} VirtualQuery, {:.1} ms all threads ({:.1} on the submitting thread), {:.1} MB zeros | whole {} of {} uploads (new {}, source {}, mapping {}, unmapped {}, stream {}, retry {}, empty hashes {}, forgotten {}, fresh level {}); {:.1} MB whole, {:.1} MB parts",
        d[HOLE_REFUSED],
        d[HOLE_QUERIES],
        d[HOLE_US] as f64 / 1e3,
        d[HOLE_US_SUBMITTER] as f64 / 1e3,
        mb(HOLE_ZEROS),
        d[WHOLE],
        d[UPLOADS],
        d[WHY_NEW],
        d[WHY_SOURCE],
        d[WHY_MAPPING],
        d[WHY_UNMAPPED],
        d[WHY_STREAM],
        d[WHY_RETRY],
        d[WHY_EMPTY],
        d[WHY_FORGOTTEN],
        d[WHY_FRESH],
        mb(WHOLE_BYTES),
        mb(PARTS_BYTES)
    );
    (parts, reads)
}

/// A whole submit (from the hook's entry) is done.
pub(super) fn done(t0: Instant) {
    add(TOTAL, t0.elapsed());
    // `XCL_LOOK_STATS=2`: the title's submits for `api_cost` (and the thread that makes them),
    // not XCL's own ones inside a submit or a present: those are in that one's time
    if super::look_stats::deep() && !super::title_textures::is_own_work() && !super::present::presenting() {
        crate::hle::api_cost::note_submitter();
        crate::hle::api_cost::add(crate::hle::api_cost::Call::Submit, t0.elapsed());
    }
    let n = SUM[N].fetch_add(1, Ordering::Relaxed) + 1;
    if n % 1024 != 0 {
        return;
    }
    struct Last {
        sum: [u64; STAGES],
        parts: [u64; 4],
        tex: [u64; 8],
        part: [u64; PARTS],
        at: Instant,
    }
    static LAST: Mutex<Option<Last>> = Mutex::new(None);
    let mut g = LAST.lock().unwrap();
    let now: [u64; STAGES] = std::array::from_fn(|i| SUM[i].load(Ordering::Relaxed));
    // [look, STATE lock wait, chunk scan, upload] µs inside the refreshes
    let parts = super::sparse::timing_totals();
    let tex: [u64; 8] = std::array::from_fn(|i| TEX[i].load(Ordering::Relaxed));
    let deep = super::look_stats::deep();
    let mut part: [u64; PARTS] = std::array::from_fn(|i| if deep { PART[i].load(Ordering::Relaxed) } else { 0 });
    // (a maximum over these 1024: taken, and the next ones start again)
    let most = if deep { PART[IN_FLIGHT_MOST].swap(0, Ordering::Relaxed) } else { 0 };
    part[IN_FLIGHT_MOST] = 0;
    if let Some(l) = g.as_ref() {
        let x = |i: usize| tex[i].saturating_sub(l.tex[i]);
        crate::xlog_info!(
            "submit cost, textures in these 1024: {} with written pages ({} unchanged), {:.1} MB compared in {:.1} ms; {} uploaded, {:.1} MB in {} batches, {:.1} ms",
            x(0),
            x(1),
            x(3) as f64 / 1e6,
            x(5) as f64 / 1e3,
            x(2),
            x(4) as f64 / 1e6,
            x(6),
            x(7) as f64 / 1e3
        );
        let d = |i: usize| now[i].saturating_sub(l.sum[i]) as f64 / 1024.0 / 1000.0;
        let p = |i: usize| parts[i].saturating_sub(l.parts[i]) as f64 / 1024.0 / 1000.0;
        let refresh = d(REFRESH);
        let rest = refresh - p(0) - p(1) - p(2) - p(3) - d(RANGES) - d(RECHECK) - d(TEXTURES);
        let mut ms: [f64; STAGES] = std::array::from_fn(d);
        ms[SPLITS] = now[SPLITS].saturating_sub(l.sum[SPLITS]) as f64 / 1024.0;
        crate::xlog_info!(
            "submit cost, average of 1024 ExecuteCommandLists: {:.2} ms in all = {:.2} refresh lock wait + {:.2} refresh (look {:.2}, ranges {:.2}, recheck {:.2}, sparse lock {:.2}, scan {:.2}, upload {:.2}, textures {:.2}, rest {:.2}) + {:.2} driver + {:.2} after ({:.0} submits/s); {}",
            d(TOTAL),
            d(LOCK),
            refresh,
            p(0),
            d(RANGES),
            d(RECHECK),
            p(1),
            p(2),
            p(3),
            d(TEXTURES),
            rest,
            d(DRIVER),
            d(AFTER),
            1024.0 / l.at.elapsed().as_secs_f64().max(1e-3),
            outside_part(&ms)
        );
        if deep {
            let mut delta: [u64; PARTS] = std::array::from_fn(|i| part[i].saturating_sub(l.part[i]));
            delta[IN_FLIGHT_MOST] = most;
            let (parts, reads) = parts_lines(&delta, rest, d(TEXTURES), x(5) as f64 / 1024.0 / 1000.0);
            crate::xlog_info!("{parts}");
            crate::xlog_info!("{reads}");
        }
    }
    *g = Some(Last { sum: now, parts, tex, part, at: Instant::now() });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The part for what lies outside the named stages: the refresh's call less its lock wait and
    /// itself, the submission less its driver, after and previous-submit parts; never below 0.
    #[test]
    fn the_outside_part_is_what_the_named_stages_leave() {
        let mut ms = [0.0f64; STAGES];
        ms[LOCK] = 0.5;
        ms[REFRESH] = 5.0;
        ms[CALL] = 5.75;
        ms[LISTS] = 0.1;
        ms[DRIVER] = 0.25;
        ms[AFTER] = 1.0;
        ms[PREVIOUS] = 0.5;
        ms[EXEC] = 3.0;
        ms[SPLIT_WAITS] = 0.25;
        ms[SPLIT_SPARSE] = 1.0;
        ms[SPLITS] = 0.5;
        ms[END] = 0.2;
        assert_eq!(outside_part(&ms), "outside them: entry 0.25, lists 0.10, previous submits 0.50, splits 1.25 (waits 0.25, sparse again 1.00; 0.50 a submit), end 0.20");
        ms[CALL] = 1.0;
        ms[EXEC] = 0.0;
        assert!(outside_part(&ms).starts_with("outside them: entry 0.00, lists 0.10, previous submits 0.50, splits 0.00"));
    }

    /// The parts' lines: `unnamed` is the rest less the named parts of it (gates, not the whole
    /// sparse update, whose lock, scan and upload rest has without), `other` the textures less
    /// theirs, neither kept at 0; counts and the most in flight as they are.
    #[test]
    fn the_parts_leave_unnamed_and_other() {
        let mut d = [0u64; PARTS];
        let ms = |v: f64| (v * 1024.0 * 1000.0) as u64;
        d[DIAG] = ms(0.25);
        d[SPARSE] = ms(4.0);
        d[SPARSE_GATES] = ms(1.0);
        d[SPARSE_RETRIES] = 3;
        d[VRAM] = ms(0.5);
        d[SELECT] = ms(2.0);
        d[OWN_WAIT] = ms(0.25);
        d[LEVELS] = ms(3.0);
        d[LEVELS_BYTES] = 12_500_000;
        d[TAKE] = ms(0.5);
        d[TAKE_MISSES] = 2;
        d[FILL] = ms(4.0);
        d[RECORD] = ms(1.0);
        d[IN_FLIGHT_MOST] = 600 << 20;
        d[UPLOADS] = 10;
        d[WHOLE] = 4;
        d[WHY_EMPTY] = 3;
        d[HOLE_US] = 2500;
        let (parts, reads) = parts_lines(&d, 5.0, 10.0, 0.5);
        assert!(parts.contains("sparse 4.00 (gates+retries 1.00, 3 retries)"), "{parts}");
        assert!(parts.contains("own-uploads wait 0.25, unnamed 1.00 |"), "{parts}");
        assert!(parts.contains("levels 3.00 (12.5 MB read) + take 0.50 (2 misses, 0.0 MB new)"), "{parts}");
        assert!(parts.contains("(0 sleeps, most in flight 600 MB) + vram 0.00 + other 1.00"), "{parts}");
        assert!(reads.contains("2.5 ms all threads"), "{reads}");
        assert!(reads.contains("whole 4 of 10 uploads (new 0, source 0, mapping 0, unmapped 0, stream 0, retry 0, empty hashes 3,"), "{reads}");
        // named parts past the rest: a negative remainder, not hidden
        let (parts, _) = parts_lines(&d, 3.0, 8.0, 0.5);
        assert!(parts.contains("unnamed -1.00 |") && parts.ends_with("other -1.00"), "{parts}");
    }
}

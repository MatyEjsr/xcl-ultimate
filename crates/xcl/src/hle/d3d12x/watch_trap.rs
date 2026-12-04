//! `XCL_WATCH_TRAP=1`: the looks for CPU writes leave out watched memory nobody writes.
//!
//! A look before a submit and the walk (`title_textures`) pay for every byte their write-watch
//! calls cover (~1.2 µs per MiB with writes in it, ~0.65 µs without), written or not. A 2 MiB
//! block (`BLOCK`) of a watched range that the looks or the walk found clean `cold_looks` times
//! in a row is made read-only and left out of the looks' runs and the walk's calls. The first
//! write there faults into `handler`, which gives the block its protection back and lists it
//! (`take_thawed`): the next look makes it hot, so it is looked at again at once, and the write
//! itself happens after the handler, so the write watch reports it as before. Every other give-back
//! (a check before XCL writes, a guard, the title's VirtualQuery, an audit, ...) lists its span the
//! same way (`give_back`): a write after it does not fault, so only the hot map brings the block
//! back into the looks. A block given back needs twice the clean looks before it is made read-only
//! again, up to `BACKOFF_MOST` times (`take_thawed`): one written every frame or so would otherwise
//! pay a protection and a fault each time for a few looks left out. A look makes a block read-only
//! only when that takes it out of the look's runs (`worth`). A block is made
//! read-only only when every page of its part of the range is committed read-write – or, with
//! `XCL_WATCH_TRAP_HOLES` (on unless `0`), reserved only (a hole: a sparse tile or a mapped page not
//! committed yet) or committed without write access (kept), both left as they are; a look that
//! makes one read-only takes what was written since it last looked there, and the walk, which
//! takes nothing, asks the write watch once more after the protection and gives the block back
//! if anything was written (`freeze_then`).
//!
//! What the handler cannot catch, and what is done about it:
//! - A kernel write into a read-only page fails instead of faulting. The title's file reads
//!   (ReadFile, ReadFileEx, ReadFileScatter) give their buffers, byte count and OVERLAPPED their
//!   protection back and keep them pinned (never read-only) until the read is over: when the call
//!   returns, or for a pending read when its OVERLAPPED says done (or the title starts another
//!   call with it, or `GIVE_UP` passed). XCL's own kernel copies into the title's memory
//!   (`dstorage::write_title`, the DirectStorage pool's `NtWriteVirtualMemory`) hold a `guard`.
//! - Checks that read the protection before XCL writes (DirectStorage destinations, CPU writes
//!   for the GPU, frame signals, emulated stores, GPU-written texture downloads) give it back
//!   first, and the title's own VirtualQuery is told the protection it gave.
//! - Memory the GPU's work lands in through the CPU (copy backs of sparse tiles and their
//!   immediates, CPU writes for the GPU, texture downloads) is never made read-only again
//!   (`gpu_lands`), and the committed coherent windows (the GPU opens them as heaps) never are.
//! - Commits, decommits, frees and protection changes through kernelx, the physical-page paths
//!   and sparse commits give the blocks they meet their protection back first (`guard`,
//!   `changed`); spans no longer in the watched ranges are given back (`prune`); and every
//!   `AUDIT_PASSES`-th walk pass also covers the read-only spans and gives back one with a written
//!   page (counted, and logged: it should not happen).
//! - A hole committed or a kept part given write access: the paths above and kernelx's lazy first
//!   touches (`committing`) give the span back; every look also asks about some holes and kept
//!   parts again (`recheck`) and gives back a span where one is writable now (counted, and logged:
//!   it should not happen). A write fault in a hole or kept part gives the span back and is left to
//!   the next handler (a lazy page's commit, the title's own access violation).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_FREE};

/// the unit made read-only (its part of one watched range)
pub(super) const BLOCK: usize = 2 << 20;
/// looks a block must be found clean before it is made read-only: protecting 2 MiB costs about
/// 36 µs, looking at it ~1 µs, so it pays once a block stays cold ~40 looks (one to two frames)
const COLD_LOOKS: u32 = 64;
/// blocks made read-only per look at most (~36 µs each), so a cold world goes over in steps
const PROTECTS_PER_LOOK: usize = 32;
/// a stretch of read-only spans inside a look's run or a walk call at least this long is left out
/// of it (two calls around it); a shorter one is looked at through (a call costs about as much as
/// walking 6 MiB of committed pages on a quiet machine), one at either end always left out. The
/// least `cut_least` measures, and what it is until it has measured.
pub(super) const CUT: usize = 8 << 20;
/// the smallest span made read-only (a range's sliver in a block is not worth a protection)
const LEAST: usize = 64 << 10;
/// every so many walk passes the walk covers the read-only spans too (`audit`)
const AUDIT_PASSES: u64 = 16;
/// a pending read whose OVERLAPPED still says pending after this long is let go (it may be
/// another call's by now; letting go only lets its blocks go read-only again)
const GIVE_UP: Duration = Duration::from_secs(10);
/// holes and kept parts of read-only spans asked about again per look (`rechecks`)
const RECHECKS: usize = 128;
/// read-only spans with nothing to protect (all holes or kept parts) made per look, as a multiple
/// of `protects_per_look` (no VirtualProtect: only the queries)
const HOLE_SPANS_PER_PROTECT: usize = 4;
/// the stats line comes at most this often
const REPORT_EVERY: Duration = Duration::from_secs(10);

const PAGE_READWRITE: u32 = 0x04;
const PAGE_READONLY: u32 = 0x02;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// protection modifiers kept as they are (PAGE_NOCACHE, PAGE_WRITECOMBINE)
const MODIFIERS: u32 = 0x200 | 0x400;
const STATUS_PENDING: usize = 0x103;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// an OVERLAPPED's size (Internal, InternalHigh, Offset/Pointer, hEvent)
const OVERLAPPED_LEN: usize = 32;
/// give-backs listed for the next look at most (the handler allocates nothing; one past this is
/// found by the walk instead, and counted)
const THAWED_MOST: usize = 16384;
/// how many times a block's clean looks double at most after give-backs (`COLD_LOOKS` 64: 1,024)
const BACKOFF_MOST: u8 = 4;

/// `XCL_WATCH_COLD_LOOKS` (1-4096): the clean looks before a block is made read-only, else
/// `COLD_LOOKS`. A world on an RTX 3060 Ti spent 10-16 ms of a look in calls over memory that
/// had been written within the last 64 looks and was clean in this one (trial, 2026-11-27).
fn cold_looks() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| parse_switch(std::env::var("XCL_WATCH_COLD_LOOKS").ok().as_deref()).map_or(COLD_LOOKS, |n| n as u32))
}

/// `XCL_WATCH_PROTECTS` (1-4096): blocks made read-only per look (or per walked range) at most,
/// else `PROTECTS_PER_LOOK`.
fn protects_per_look() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| parse_switch(std::env::var("XCL_WATCH_PROTECTS").ok().as_deref()).unwrap_or(PROTECTS_PER_LOOK))
}

/// `XCL_WATCH_TRAP_HOLES` (1 unless `0`): a span may be made read-only with pages in it reserved
/// only or committed without write access; those are left as they are (`Cold::holes`, `kept`).
/// own19's world refused most clean blocks of the sparse windows and the title's mapped pages
/// this way (tiles and pages not committed yet, kernelx's lazy pages), so its looks kept covering
/// ~11 GB they would not have had to. A commit there gives the span back first: kernelx's
/// VirtualAlloc and its physical pages (`guard`), sparse commits (`changed`), lazy first touches
/// (`committing`); one that does not is found by `recheck`. `0`: such spans stay writable, as
/// before.
fn holes_allowed() -> bool {
    #[cfg(test)]
    if HOLES_OFF.load(Ordering::Relaxed) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_TRAP_HOLES").map_or(true, |v| v.trim() != "0"))
}

/// (tests: own19's rule, no holes in a read-only span)
#[cfg(test)]
static HOLES_OFF: AtomicBool = AtomicBool::new(false);

/// `XCL_WATCH_TRAP_RECHECKS` (0-65536, 128 unless given; 0: off): the holes and kept parts of the
/// read-only spans asked about again per look, round robin (`recheck`, ~1 µs a query).
fn rechecks() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_WATCH_TRAP_RECHECKS").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(RECHECKS, |n| n.min(65536)))
}

/// `XCL_WATCH_RECHECK_US` (0-1000000, 2000 unless given; 0: no limit, as before): the time a
/// look's recheck may take on the thread that submits; the pieces it did not get to are left to
/// the walk's next pass (and the next look goes on from there). A query costs ~1 µs on a quiet
/// machine, but one sizing a large region took 583 µs on the texture-download path while the
/// system paged (not measured here), and up to 128 of them a look sit inside the look's time.
/// Until a span is given back it stays out of the looks, but its write-watch bits stay: no write
/// is lost, it is only taken later.
fn recheck_budget() -> Option<Duration> {
    static US: OnceLock<u64> = OnceLock::new();
    let us = *US.get_or_init(|| std::env::var("XCL_WATCH_RECHECK_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).map_or(2000, |n| n.min(1_000_000)));
    (us != 0).then(|| Duration::from_micros(us))
}

/// `XCL_WATCH_RECHECK_SAME` (1 unless `0`): a span a recheck found a hole or kept part of writable
/// in is given back and counted only when it is still read-only as it was when the recheck asked
/// (`Cold::made`). The queries run without `COLD`; a span given back in the meantime by a path that
/// told the trap (a guard, `committing`), then committed, was counted as a miss (214 were counted
/// in a 70 s world, 2026-12; how many of them were this is not known), and one made read-only again
/// meanwhile was given back for nothing.
/// `0`: every span found is given back and counted, as before.
fn recheck_same() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_RECHECK_SAME").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_WATCH_SKIP_LANDS` (1 unless `0`): blocks kept writable for the GPU's landings (`LANDS`)
/// count no clean looks and are never candidates (`counted`). They are refused at every try all
/// the same, and each refusal starts their count again, so they were tried and refused every
/// `cold_looks` looks (93 spans, 186 MB "GPU landing" in a 70 s world, 2026-12). `0`: counted, as
/// before.
fn skip_lands() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_SKIP_LANDS").map_or(true, |v| v.trim() != "0"))
}

/// `XCL_WATCH_TRAP_MERGE` (1 unless `0`): a span that holds read-only spans narrower than itself
/// (a block's part of a range that grew around them) is made read-only whole: those inside are
/// given their protection back and the union is protected, all under `COLD` (`freeze_with`). They
/// were refused as an overlap at every try (353 spans, 680 MB in a 70 s world, 2026-12), so the
/// block stayed in the looks. `0`: refused, as before.
fn merge_inner() -> bool {
    #[cfg(test)]
    if MERGE_OFF.load(Ordering::Relaxed) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WATCH_TRAP_MERGE").map_or(true, |v| v.trim() != "0"))
}

/// (tests: no merging, as before)
#[cfg(test)]
static MERGE_OFF: AtomicBool = AtomicBool::new(false);

/// the most `cut_least` measures (a read-only stretch longer than this inside a run is always left
/// out of it)
const CUT_MOST: usize = 256 << 20;
/// write-watch calls that found nothing fitted at a time (`note_clean_call`)
const FIT_CALLS: u32 = 256;

/// `XCL_WATCH_CUT_MB` (1-4096): the shortest read-only stretch inside a look's run or a walk call
/// that is left out of it (two calls around it), fixed; 8 was the size before. Unless given, it is
/// measured (`note_clean_call`): a call's own cost over its cost per MiB walked, at least `CUT`
/// and at most `CUT_MOST`. In a retail title's world a call took ~88 µs and a MiB ~1.2 µs, so a
/// stretch under ~70 MiB cost more as one more call than walked through.
fn cut_fixed() -> Option<usize> {
    static N: OnceLock<Option<usize>> = OnceLock::new();
    *N.get_or_init(|| parse_switch(std::env::var("XCL_WATCH_CUT_MB").ok().as_deref()).map(|mb| mb << 20))
}

/// A tuning switch's value: a number from 1 to 4096, else None (the default).
fn parse_switch(v: Option<&str>) -> Option<usize> {
    v.and_then(|v| v.trim().parse().ok()).filter(|n| (1..=4096).contains(n))
}

/// A read-only span: its end, the allocation it lies in and its committed parts with the
/// protection they had (made read-only); with `XCL_WATCH_TRAP_HOLES`, its pages reserved only
/// (`holes`) and those committed without write access (`kept`, with their protection), left as
/// they are and looked at again by `recheck`; `made`, which freeze made it (a recheck that asked
/// about it without the lock tells it from one made at the same start since).
struct Cold {
    end: usize,
    allocation: usize,
    parts: Vec<(usize, usize, u32)>,
    holes: Vec<(usize, usize)>,
    kept: Vec<(usize, usize, u32)>,
    made: u64,
}

/// the next `Cold::made`
static MADE: AtomicU64 = AtomicU64::new(0);

/// read-only spans by start (one block's part of one watched range)
static COLD: Mutex<BTreeMap<usize, Cold>> = Mutex::new(BTreeMap::new());
/// bytes read-only now (no lock: the guards and checks skip the lock while it is 0)
static COLD_BYTES: AtomicUsize = AtomicUsize::new(0);
/// blocks with a kernel write into them in flight (a read, a kernel copy) -> how many
static PINS: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// blocks the GPU's work lands in through the CPU: never made read-only (`gpu_lands`)
static LANDS: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
/// pending title reads
static PENDING: Mutex<Vec<Read>> = Mutex::new(Vec::new());
/// the looks' clean counts: block -> (its span looked at, looks found clean in a row)
static LOOKS: Mutex<BTreeMap<usize, ((usize, usize), u32)>> = Mutex::new(BTreeMap::new());
/// blocks ever made read-only (for `was_ours`)
static EVER: Mutex<BTreeSet<usize>> = Mutex::new(BTreeSet::new());
/// spans (start, end) given back since the last look (capacity reserved by `install`)
static THAWED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// block -> how many times its clean looks doubled (`take_thawed`, `BACKOFF_MOST` at most)
static BACKOFF: Mutex<BTreeMap<usize, u8>> = Mutex::new(BTreeMap::new());
static INSTALLED: AtomicBool = AtomicBool::new(false);

/// What the stats line counts (`report`).
#[derive(Clone, Copy)]
enum Stat {
    /// write faults that gave a span back
    Faults,
    /// spans made read-only by the looks
    MadeByLooks,
    /// spans made read-only by the walk
    MadeByWalk,
    /// spans given back by a change (commit, free, protection, kernel write, a check)
    GivenBack,
    /// spans given back because they left the watched ranges
    Pruned,
    /// committed regions a give-back could not make writable again
    NotGivenBack,
    /// spans that could not be made read-only (pinned, not all committed read-write, ...)
    Refused,
    /// spans the walk made read-only and gave back at once (written meanwhile)
    Undone,
    /// looks with the trap, and bytes their runs left out
    Looks,
    LookBytesLeftOut,
    /// bytes the looks covered
    LookBytes,
    /// walk passes, and bytes they left out
    WalkPasses,
    WalkBytesLeftOut,
    /// written pages an audit found in read-only spans
    AuditFound,
    /// blocks kept writable for the GPU's landings
    Lands,
    /// give-backs not listed for the next look (`THAWED` full: the walk finds their writes)
    NotListed,
    /// candidates a look left writable: read-only, they would still lie inside its runs
    NotWorth,
    /// read-only spans with holes or kept parts made (`XCL_WATCH_TRAP_HOLES`), and of those with
    /// nothing to protect
    MadeWithHoles,
    MadeHolesOnly,
    /// read-only spans a recheck found a hole or kept part of writable in (a commit or protection
    /// change that did not give the span back): given back
    RecheckFound,
    /// write faults outside a span's protected parts (a hole, a kept part): given back, and the
    /// fault left to the next handler
    FaultsPassedOn,
    /// spans made read-only over read-only spans inside them (`XCL_WATCH_TRAP_MERGE`)
    Merged,
    /// spans a recheck found writable that had been given back or made again meanwhile (no miss)
    RecheckGone,
    /// looks whose recheck ran out of time and left the rest to the walk (`XCL_WATCH_RECHECK_US`)
    RecheckLeft,
}
const STATS_LEN: usize = 24;
static STATS: [AtomicU64; STATS_LEN] = [const { AtomicU64::new(0) }; STATS_LEN];

fn count(s: Stat, n: u64) {
    STATS[s as usize].fetch_add(n, Ordering::Relaxed);
}

#[cfg(test)]
fn stat(s: Stat) -> u64 {
    STATS[s as usize].load(Ordering::Relaxed)
}

/// Why a span was not made read-only (`freeze`), counted by reason and place (`REFUSED`) for the
/// stats line, and the first `SAMPLES` of each logged with the region that refused it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    /// under `LEAST`
    Small,
    /// in a committed coherent window (`excluded`)
    Excluded,
    /// it meets a read-only span of another shape
    Overlap,
    /// it is read-only already, as it is
    AlreadyCold,
    /// a block of it has a kernel write in flight (`PINS`)
    Pinned,
    /// a block of it is kept writable for the GPU's landings (`LANDS`)
    Lands,
    /// a VirtualQuery inside it failed
    QueryFailed,
    /// a page of it is reserved only
    Hole,
    /// a page of it is committed but not plain read-write
    NotReadWrite,
    /// it lies in two allocations
    TwoAllocations,
    /// a page of it is free (no allocation)
    Free,
    /// VirtualProtect failed
    ProtectFailed,
}
const REFUSALS: usize = 12;
const REFUSAL_NAMES: [&str; REFUSALS] =
    ["under the least size", "coherent window", "overlap", "already read-only", "pinned", "GPU landing", "query failed", "reserved page", "not read-write", "two allocations", "free page", "protect failed"];
/// where a refused span lies: a sparse window, a graphics reservation of the title, elsewhere
const PLACES: usize = 3;
const PLACE_NAMES: [&str; PLACES] = ["sparse", "graphics", "other"];
/// refused spans and bytes by reason and place
static REFUSED: [[[AtomicU64; 2]; PLACES]; REFUSALS] = [const { [const { [const { AtomicU64::new(0) }; 2] }; PLACES] }; REFUSALS];
/// refusals of each reason logged with their region
static SAMPLED: [AtomicU64; REFUSALS] = [const { AtomicU64::new(0) }; REFUSALS];
/// the first refusals of each reason logged
const SAMPLES: u64 = 3;

fn place_of(a: usize) -> usize {
    if crate::gpu::uma::get().is_some_and(|u| u.is_sparse(a)) {
        0
    } else if crate::hle::kernelx::in_graphics_reservation(a) {
        1
    } else {
        2
    }
}

/// `[a, a + n)` refused for `why`, at `at` (the page that refused it, else `a`): counted, and the
/// first few of each reason logged with that page's region. (Not under `COLD`: the place asks
/// kernelx's lock.)
fn note_refusal(why: Refusal, a: usize, n: usize, at: usize) {
    let place = place_of(a);
    REFUSED[why as usize][place][0].fetch_add(1, Ordering::Relaxed);
    REFUSED[why as usize][place][1].fetch_add(n as u64, Ordering::Relaxed);
    if SAMPLED[why as usize].fetch_add(1, Ordering::Relaxed) < SAMPLES {
        let region = match unsafe { query_raw(at) } {
            Some(m) => format!(
                "region {:#x}+{:#x} state {:#x} protection {:#x} type {:#x} allocation {:#x}",
                m.BaseAddress as usize, m.RegionSize, m.State, m.Protect, m.Type, m.AllocationBase as usize
            ),
            None => "no region".into(),
        };
        crate::xlog_info!("watch trap: refused {a:#x}+{n:#x} ({}): {} at {at:#x}, {region}", PLACE_NAMES[place], REFUSAL_NAMES[why as usize]);
    }
}

/// The refusals so far for the stats line: by reason, spans and MB, and MB by place.
fn refusals_line() -> String {
    let mut out = String::new();
    for (i, name) in REFUSAL_NAMES.iter().enumerate() {
        let by: [(u64, u64); PLACES] = std::array::from_fn(|p| (REFUSED[i][p][0].load(Ordering::Relaxed), REFUSED[i][p][1].load(Ordering::Relaxed)));
        let spans: u64 = by.iter().map(|b| b.0).sum();
        if spans == 0 {
            continue;
        }
        let mb: u64 = by.iter().map(|b| b.1).sum::<u64>() >> 20;
        if !out.is_empty() {
            out.push_str(", ");
        }
        out.push_str(&format!("{name} {spans} spans {mb} MB ({} {} / {} {} / {} {} MB)", PLACE_NAMES[0], by[0].1 >> 20, PLACE_NAMES[1], by[1].1 >> 20, PLACE_NAMES[2], by[2].1 >> 20));
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

/// A title read in flight: its OVERLAPPED, the spans the kernel writes, since when.
struct Read {
    ov: usize,
    spans: Vec<(usize, usize)>,
    since: Instant,
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_WATCH_TRAP").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!(
                "watch trap: on (blocks of {} MiB clean for {} looks or walk passes are made read-only, {} at most a look, XCL_WATCH_COLD_LOOKS / XCL_WATCH_PROTECTS; a write gives one back)",
                BLOCK >> 20,
                cold_looks(),
                protects_per_look()
            );
        }
        on
    })
}

fn install() {
    if !INSTALLED.load(Ordering::Acquire) {
        let mut t = THAWED.lock().unwrap_or_else(|e| e.into_inner());
        if !INSTALLED.load(Ordering::Acquire) {
            t.reserve_exact(THAWED_MOST);
            unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
            INSTALLED.store(true, Ordering::Release);
        }
    }
}

unsafe fn protect_raw(a: usize, n: usize, p: u32) -> bool {
    let mut old = 0u32;
    windows_sys::Win32::System::Memory::VirtualProtect(a as *const c_void, n, p, &mut old) != 0
}

unsafe fn query_raw(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    (windows_sys::Win32::System::Memory::VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0).then_some(m)
}

/// Give a read-only span its protection back. A part still as it was made (committed, read-only,
/// in the same allocation) gets it in one call; otherwise (pages decommitted or freed since, the
/// address taken by another allocation) only its pages that are committed read-only in the same
/// allocation do, region by region – nothing else's protection is changed. (No allocation, no
/// lock: the handler calls it.)
unsafe fn thaw(c: &Cold) {
    for &(a, n, p) in &c.parts {
        let end = a + n;
        let mut at = a;
        while at < end {
            let Some(m) = query_raw(at) else { break };
            let next = (m.BaseAddress as usize + m.RegionSize).min(end);
            let ours = m.State == MEM_COMMIT && m.Protect & !MODIFIERS == PAGE_READONLY && m.AllocationBase as usize == c.allocation;
            if ours && !protect_raw(at, next - at, p) {
                count(Stat::NotGivenBack, 1);
            }
            at = next;
        }
    }
}

/// The read-only span starting at `s` dropped, listed for the next look (`take_thawed`) and given
/// its protection back. Listed first: a write after the protection is back does not fault, and a
/// look that has the span listed covers its block from then on. (`THAWED` never grows here: the
/// handler calls it.)
unsafe fn give_back(cold: &mut BTreeMap<usize, Cold>, s: usize) {
    let Some(c) = cold.remove(&s) else { return };
    COLD_BYTES.fetch_sub(c.end - s, Ordering::Relaxed);
    list_thawed(s, c.end);
    thaw(&c);
}

/// `[s, end)` listed for the next look (`take_thawed`), or counted when the list is full.
fn list_thawed(s: usize, end: usize) {
    let mut t = THAWED.lock().unwrap_or_else(|e| e.into_inner());
    if t.len() < t.capacity() {
        t.push((s, end));
    } else {
        count(Stat::NotListed, 1);
    }
}

/// The read-only spans meeting `[a, a + n)` given back (`give_back`): how many.
unsafe fn thaw_range(cold: &mut BTreeMap<usize, Cold>, a: usize, n: usize) -> usize {
    let end = a.saturating_add(n);
    let from = cold.range(..=a).next_back().filter(|(_, c)| c.end > a).map_or(a, |(&s, _)| s);
    let hit: Vec<usize> = cold.range(from..end).map(|(&s, _)| s).collect();
    for &s in &hit {
        give_back(cold, s);
    }
    hit.len()
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    let r = &*(*info).ExceptionRecord;
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 || r.ExceptionInformation[0] != 1 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let at = r.ExceptionInformation[1];
    if COLD_BYTES.load(Ordering::Acquire) == 0 && !was_ours(at) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = cold.range(..=at).next_back().filter(|(_, c)| at < c.end).map(|(&s, _)| s) else {
        // another thread gave the span back after this write faulted (and listed it, `give_back`):
        // go on if it may write now
        drop(cold);
        let now = query_raw(at).is_some_and(|m| m.State == MEM_COMMIT && matches!(m.Protect & !MODIFIERS, PAGE_READWRITE | PAGE_EXECUTE_READWRITE));
        return if now && was_ours(at) { EXCEPTION_CONTINUE_EXECUTION } else { EXCEPTION_CONTINUE_SEARCH };
    };
    // (a write to a hole or a kept part: not ours to let through – a lazy page's first touch, the
    // title's own access violation – so the next handler sees it, with the span given back)
    let protected = cold.get(&s).is_some_and(|c| c.parts.iter().any(|&(p, len, _)| p <= at && at < p + len));
    give_back(&mut cold, s);
    drop(cold);
    if !protected {
        count(Stat::FaultsPassedOn, 1);
        return EXCEPTION_CONTINUE_SEARCH;
    }
    count(Stat::Faults, 1);
    EXCEPTION_CONTINUE_EXECUTION
}

/// Whether `at` lies in a block this trap has made read-only at some point (a write fault there
/// that finds the page writable again lost a race with another thread's `thaw`).
fn was_ours(at: usize) -> bool {
    EVER.lock().unwrap_or_else(|e| e.into_inner()).contains(&(at & !(BLOCK - 1)))
}

/// The spans (start, end) given back since the last call (the caller makes their blocks hot, under
/// the lock its looks read the hot blocks under), each block's clean looks doubled
/// (`BACKOFF_MOST` times at most).
pub(super) fn take_thawed() -> Vec<(usize, usize)> {
    let spans: Vec<(usize, usize)> = THAWED.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect();
    if !spans.is_empty() {
        let mut b = BACKOFF.lock().unwrap_or_else(|e| e.into_inner());
        for &(s, _) in &spans {
            let e = b.entry(s & !(BLOCK - 1)).or_insert(0);
            *e = (*e + 1).min(BACKOFF_MOST);
        }
    }
    spans
}

/// Whether the span starting at `a` is read-only now.
pub(super) fn still_cold(a: usize) -> bool {
    COLD_BYTES.load(Ordering::Acquire) != 0 && COLD.lock().unwrap_or_else(|e| e.into_inner()).contains_key(&a)
}

/// `[a, a + n)` is about to be committed, decommitted, freed or given another protection, or XCL
/// asks whether it may write there: the read-only spans it meets get their protection back.
pub fn changed(a: usize, n: usize) {
    if on() {
        changed_now(a, n);
    }
}

fn changed_now(a: usize, n: usize) {
    if n == 0 || COLD_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let k = unsafe { thaw_range(&mut cold, a, n) };
    count(Stat::GivenBack, k as u64);
}

/// `[a, a + n)` is about to be committed, or was just committed, by a path that holds no `guard`
/// and may run inside an exception handler (kernelx's lazy pages on first touch): the read-only
/// spans it meets – it may be one of their holes – are given back. Allocates nothing and takes only
/// `COLD` and `THAWED`, as the handler does.
pub fn committing(a: usize, n: usize) {
    // (no `on()`: nothing is read-only unless the trap is on, and its first call may log)
    if n == 0 || COLD_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let end = a.saturating_add(n);
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let mut k = 0;
    loop {
        let from = cold.range(..=a).next_back().filter(|(_, c)| c.end > a).map_or(a, |(&s, _)| s);
        let Some(s) = cold.range(from..end).next().map(|(&s, _)| s) else { break };
        unsafe { give_back(&mut cold, s) };
        k += 1;
    }
    drop(cold);
    count(Stat::GivenBack, k);
}

/// The next span start a recheck goes on from (`recheck`).
static RECHECK_AT: AtomicUsize = AtomicUsize::new(0);

/// Whether a page of `[a, a + n)` is committed with write access now (a hole committed, a kept
/// part given write access).
unsafe fn writable_now(a: usize, n: usize) -> bool {
    let end = a + n;
    let mut at = a;
    while at < end {
        let Some(m) = query_raw(at) else { break };
        if m.State == MEM_COMMIT && m.Protect & WRITABLE != 0 {
            return true;
        }
        let next = m.BaseAddress as usize + m.RegionSize;
        if next <= at {
            break;
        }
        at = next;
    }
    false
}

/// a look's recheck ran out of time (`recheck_budget`): the walk's next pass goes on with it
static RECHECK_LEFT: AtomicBool = AtomicBool::new(false);

/// A hole or kept part of a read-only span to ask about again: the span's start and `made`, and
/// the piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    s: usize,
    made: u64,
    at: usize,
    len: usize,
}

/// The holes and kept parts of the read-only spans from `RECHECK_AT` on, whole spans until there
/// are `budget` pieces (round robin: `RECHECK_AT` goes on after them, or back to the start).
fn recheck_pieces(budget: usize) -> Vec<Piece> {
    let mut pieces = Vec::new();
    let cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let from = RECHECK_AT.load(Ordering::Relaxed);
    let mut next = 0;
    for (&s, c) in cold.range(from..) {
        if pieces.len() >= budget {
            next = s;
            break;
        }
        pieces.extend(c.holes.iter().map(|&(at, len)| Piece { s, made: c.made, at, len }));
        pieces.extend(c.kept.iter().map(|&(at, len, _)| Piece { s, made: c.made, at, len }));
    }
    RECHECK_AT.store(next, Ordering::Relaxed);
    pieces
}

/// The spans of `found` (pieces found writable, asked about without the lock) given back: with
/// `same`, only those still read-only as they were asked about (the others were given back
/// meanwhile, by a path that told the trap, or made again since: no miss). Returns the starts
/// given back as misses, and how many were no misses.
unsafe fn recheck_give_back(found: &[Piece], same: bool) -> (Vec<usize>, u64) {
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let (mut missed, mut gone) = (Vec::new(), 0);
    for f in found {
        if !same || cold.get(&f.s).is_some_and(|c| c.made == f.made) {
            give_back(&mut cold, f.s);
            missed.push(f.s);
        } else {
            gone += 1;
        }
    }
    (missed, gone)
}

/// `recheck_until` on the thread that submits: a look's share, at most `recheck_budget` long.
pub(super) fn recheck() {
    recheck_until(recheck_budget().map(|d| Instant::now() + d));
}

/// The holes and kept parts of the read-only spans asked about again, `rechecks` of them a look,
/// round robin: a span where one is committed with write access now (a commit or protection change
/// that did not give it back first) is given back, counted and logged – it should not happen. The
/// write itself is not lost: its write-watch bit stays until the look after the give-back takes it.
/// Past `deadline` the pieces left (at least one is asked about) are left to the walk's next pass
/// (`RECHECK_LEFT`), and the round robin goes on from the first span not done.
fn recheck_until(deadline: Option<Instant>) {
    let budget = rechecks();
    if budget == 0 || COLD_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    // (the pieces gathered under the lock, asked about without it)
    let pieces = recheck_pieces(budget);
    let mut found: Vec<Piece> = Vec::new();
    for (i, p) in pieces.iter().enumerate() {
        if i > 0 && deadline.is_some_and(|d| Instant::now() >= d) {
            // (from the span of the first piece not asked about; one already found is given back
            // below and gone from it)
            RECHECK_AT.store(p.s, Ordering::Relaxed);
            RECHECK_LEFT.store(true, Ordering::Relaxed);
            count(Stat::RecheckLeft, 1);
            break;
        }
        if found.last().map(|f| f.s) != Some(p.s) && unsafe { writable_now(p.at, p.len) } {
            found.push(*p);
        }
    }
    if found.is_empty() {
        return;
    }
    let (found, gone) = unsafe { recheck_give_back(&found, recheck_same()) };
    count(Stat::RecheckGone, gone);
    if found.is_empty() {
        return;
    }
    let k = found.len() as u64;
    let before = STATS[Stat::RecheckFound as usize].fetch_add(k, Ordering::Relaxed);
    if before == 0 || before.ilog2() != (before + k).ilog2() {
        crate::xlog_warn!(
            "watch trap: a recheck found {k} read-only spans (the first at {:#x}) with a hole or kept part writable now ({} so far): committed or given write access without a give-back; given back",
            found[0],
            before + k
        );
    }
}

/// The GPU's work lands in `[a, a + n)` through the CPU (a copy back, an immediate, a write XCL
/// makes for the GPU, a texture download): given back now, and its blocks never made read-only.
pub fn gpu_lands(a: usize, n: usize) {
    if !on() || a == 0 || n == 0 {
        return;
    }
    {
        let mut l = LANDS.lock().unwrap_or_else(|e| e.into_inner());
        for b in blocks(a, n) {
            if l.insert(b) {
                count(Stat::Lands, 1);
            }
        }
    }
    changed_now(a, n);
}

fn blocks(a: usize, n: usize) -> impl Iterator<Item = usize> {
    let first = a & !(BLOCK - 1);
    let last = (a + n.max(1) - 1) & !(BLOCK - 1);
    (first..=last).step_by(BLOCK)
}

fn pin(a: usize, n: usize, by: i32) {
    let mut pins = PINS.lock().unwrap_or_else(|e| e.into_inner());
    for b in blocks(a, n) {
        let e = pins.entry(b).or_insert(0);
        *e = e.saturating_add_signed(by);
        if *e == 0 {
            pins.remove(&b);
        }
    }
}

/// Pinned and writable while it lives: memory a call is about to write from the kernel, commit,
/// decommit or give another protection.
pub struct Guard(usize, usize);

impl Drop for Guard {
    fn drop(&mut self) {
        release(self.0, self.1);
    }
}

fn hold(a: usize, n: usize) {
    if a != 0 && n != 0 {
        pin(a, n, 1);
        changed_now(a, n);
    }
}

fn release(a: usize, n: usize) {
    if a != 0 && n != 0 {
        pin(a, n, -1);
    }
}

/// `[a, a + n)` is written by the kernel, committed, decommitted or given another protection by
/// the call made while the guard lives.
pub fn guard(a: usize, n: usize) -> Guard {
    if !on() || a == 0 || n == 0 {
        return Guard(0, 0);
    }
    hold(a, n);
    Guard(a, n)
}

/// `guard` for a VirtualFree of `[a, a + n)`; `n == 0` (a release) means the whole allocation.
pub fn guard_free(a: usize, n: usize) -> Guard {
    if !on() || a == 0 {
        return Guard(0, 0);
    }
    if n != 0 {
        return guard(a, n);
    }
    let mut at = a;
    while let Some(m) = unsafe { query_raw(at) } {
        if m.AllocationBase as usize != a {
            break;
        }
        at = m.BaseAddress as usize + m.RegionSize;
    }
    guard(a, at.saturating_sub(a))
}

/// Before a title's file read into `bufs`, with its byte count output `read` and OVERLAPPED `ov`
/// (0: none): all of them written by the kernel, so given back and pinned.
pub fn read_start(bufs: &[(usize, usize)], read: usize, ov: usize) {
    if !on() {
        return;
    }
    retire_reused(ov);
    for &(b, n) in bufs {
        hold(b, n);
    }
    hold(read, 4);
    hold(ov, OVERLAPPED_LEN);
}

/// After it: a pending read stays pinned until its OVERLAPPED says done (`retire_reads`); one that
/// is over is let go.
pub fn read_end(bufs: &[(usize, usize)], read: usize, ov: usize, pending: bool) {
    if !on() {
        return;
    }
    release(read, 4);
    if pending && ov != 0 {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(Read { ov, spans: bufs.to_vec(), since: Instant::now() });
        return;
    }
    for &(b, n) in bufs {
        release(b, n);
    }
    release(ov, OVERLAPPED_LEN);
}

fn let_go(r: Read) {
    for (b, n) in r.spans {
        release(b, n);
    }
    release(r.ov, OVERLAPPED_LEN);
}

/// A pending read whose OVERLAPPED the title is about to use for another call: that read is over
/// (an OVERLAPPED may be used again only then). One whose status still says pending (a title that
/// breaks the rule) is left to `retire_reads`.
fn retire_reused(ov: usize) {
    if ov == 0 {
        return;
    }
    let over: Vec<Read> = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if !p.iter().any(|r| r.ov == ov) || unsafe { overlapped_status(ov) } == Some(STATUS_PENDING) {
            return;
        }
        let (over, still) = p.drain(..).partition(|r| r.ov == ov);
        *p = still;
        over
    };
    over.into_iter().for_each(let_go);
}

/// The pending reads that are over (their OVERLAPPED says done, or `GIVE_UP` passed) let go.
pub(super) fn retire_reads() {
    let over: Vec<Read> = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        if p.is_empty() {
            return;
        }
        let (over, still) = p.drain(..).partition(|r| unsafe { overlapped_status(r.ov) } != Some(STATUS_PENDING) || r.since.elapsed() >= GIVE_UP);
        *p = still;
        over
    };
    over.into_iter().for_each(let_go);
}

/// `OVERLAPPED::Internal` without faulting if the title has freed it.
unsafe fn overlapped_status(ov: usize) -> Option<usize> {
    use crate::hle::vm_stats::os::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let (mut v, mut done) = (0usize, 0usize);
    (ReadProcessMemory(GetCurrentProcess(), ov as *const c_void, &mut v as *mut usize as *mut c_void, 8, &mut done) != 0 && done == 8).then_some(v)
}

/// A region `VirtualQuery` reported: base, size, state, protection, allocation base.
#[derive(Clone, Copy, Debug)]
struct Region {
    base: usize,
    size: usize,
    state: u32,
    protect: u32,
    allocation: usize,
}

/// What `freeze` makes read-only: the allocation the span lies in and its committed read-write
/// parts with the protection they had; with holes allowed, its parts reserved only and those
/// committed without write access (with their protection), left as they are.
#[derive(Debug, PartialEq, Eq)]
struct Plan {
    allocation: usize,
    parts: Vec<(usize, usize, u32)>,
    holes: Vec<(usize, usize)>,
    kept: Vec<(usize, usize, u32)>,
}

const PAGE_NOACCESS: u32 = 0x01;
const PAGE_EXECUTE: u32 = 0x10;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_GUARD: u32 = 0x100;
/// the protections that allow a write (PAGE_READWRITE, PAGE_WRITECOPY, PAGE_EXECUTE_READWRITE,
/// PAGE_EXECUTE_WRITECOPY)
const WRITABLE: u32 = 0x04 | 0x08 | 0x40 | 0x80;

/// Whether committed pages with protection `p` cannot be written without a fault this trap sees
/// or a protection change: no write access, and no guard page (a write to one is let through
/// after its guard exception, which the handler never sees).
fn unwritable(p: u32) -> bool {
    p & PAGE_GUARD == 0 && matches!(p & !MODIFIERS, PAGE_NOACCESS | PAGE_READONLY | PAGE_EXECUTE | PAGE_EXECUTE_READ)
}

/// Whether a region refuses a span on its own (`writable_parts` asks no further).
fn refuses(r: &Region, holes: bool) -> bool {
    match r.state {
        MEM_COMMIT => r.protect & !MODIFIERS != PAGE_READWRITE && !(holes && unwritable(r.protect)),
        MEM_FREE => true,
        _ => !holes,
    }
}

/// `[a, a + n)` as `regions` (ascending, the first containing `a`, covering it) report it: the
/// plan if every page is committed plain read-write (modifiers kept) in one allocation – or, with
/// `holes`, reserved only or committed without write access – else why not and where. Without
/// `holes`, a span with a page reserved only is never made read-only: a commit there would make it
/// writable unseen by the looks.
fn classify(regions: &[Region], a: usize, n: usize, holes: bool) -> Result<Plan, (Refusal, usize)> {
    let end = a + n;
    let mut at = a;
    let (mut parts, mut hole, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    let mut allocation = None;
    for r in regions {
        if at >= end {
            break;
        }
        let next = (r.base + r.size).min(end);
        if r.base > at || next <= at {
            return Err((Refusal::QueryFailed, at));
        }
        if r.state == MEM_FREE {
            return Err((Refusal::Free, at));
        }
        if *allocation.get_or_insert(r.allocation) != r.allocation {
            return Err((Refusal::TwoAllocations, at));
        }
        if r.state != MEM_COMMIT {
            if !holes {
                return Err((Refusal::Hole, at));
            }
            hole.push((at, next - at));
        } else if r.protect & !MODIFIERS == PAGE_READWRITE {
            parts.push((at, next - at, r.protect));
        } else if holes && unwritable(r.protect) {
            kept.push((at, next - at, r.protect));
        } else {
            return Err((Refusal::NotReadWrite, at));
        }
        at = next;
    }
    match allocation {
        Some(allocation) if at >= end => Ok(Plan { allocation, parts, holes: hole, kept }),
        _ => Err((Refusal::QueryFailed, at)),
    }
}

/// `classify` of `[a, a + n)` as Windows reports it now.
unsafe fn writable_parts(a: usize, n: usize, holes: bool) -> Result<Plan, (Refusal, usize)> {
    use crate::hle::vm_stats::os::VirtualQuery;
    let end = a + n;
    let mut at = a;
    let mut regions = Vec::new();
    while at < end {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 {
            return Err((Refusal::QueryFailed, at));
        }
        let r = Region { base: m.BaseAddress as usize, size: m.RegionSize, state: m.State, protect: m.Protect, allocation: m.AllocationBase as usize };
        let next = r.base + r.size;
        regions.push(r);
        // (a region that refuses the span ends the queries: `classify` stops there)
        if next <= at || refuses(&r, holes) {
            break;
        }
        at = next;
    }
    classify(&regions, a, n, holes)
}

/// Whether `[a, a + n)` lies in memory never made read-only: a committed coherent window (the GPU
/// opens it as a heap at its address and writes it itself).
fn excluded(a: usize, n: usize) -> bool {
    crate::gpu::uma::get().is_some_and(|u| u.is_committed(a) || u.is_committed(a + n - 1))
}

/// Make `[a, a + n)` read-only unless it may not be (see `writable_parts`, `excluded`, pins, GPU
/// landings): whether a page of it was protected (else it is all holes or kept parts); else why it
/// stays as it is, and the page that refused it.
unsafe fn freeze(a: usize, n: usize) -> Result<bool, (Refusal, usize)> {
    freeze_with(a, n, holes_allowed())
}

/// `freeze`, with holes and kept parts allowed or not. Read-only spans inside it are made one with
/// it (`merge_inner`); one that meets it otherwise refuses it (an overlap).
unsafe fn freeze_with(a: usize, n: usize, holes: bool) -> Result<bool, (Refusal, usize)> {
    use crate::hle::vm_stats::os::VirtualProtect;
    if n < LEAST {
        return Err((Refusal::Small, a));
    }
    if excluded(a, n) {
        return Err((Refusal::Excluded, a));
    }
    // (before any page is read-only: a write there must find the handler)
    install();
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let end = a.saturating_add(n);
    // (the read-only spans it meets: none, itself, or with `merge_inner` spans inside it only)
    let from = cold.range(..a).next_back().filter(|(_, c)| c.end > a).map_or(a, |(&s, _)| s);
    let inner: Vec<usize> = cold.range(from..end).map(|(&s, _)| s).collect();
    if let Some(&s) = inner.first() {
        if s == a && cold[&s].end == end {
            return Err((Refusal::AlreadyCold, a));
        }
        if !merge_inner() || !inner.iter().all(|&s| s >= a && cold[&s].end <= end) {
            return Err((Refusal::Overlap, s.max(a)));
        }
    }
    if let Some(b) = blocks(a, n).find(|b| PINS.lock().unwrap_or_else(|e| e.into_inner()).contains_key(b)) {
        return Err((Refusal::Pinned, b.max(a)));
    }
    if let Some(b) = blocks(a, n).find(|b| LANDS.lock().unwrap_or_else(|e| e.into_inner()).contains(b)) {
        return Err((Refusal::Lands, b.max(a)));
    }
    // (spans inside it: given their protection back, not listed, so its own queries see the pages
    // as the title has them; it protects them again below. Writes meanwhile are in the write watch
    // and taken by `freeze_then`'s `after`, as for any span made read-only. If it is refused after
    // all, they are listed for the next look then, after their protection is back rather than
    // before it as `give_back` does: a write in between stays in the write watch until a look
    // takes it, and the look after the listing covers them)
    // (their bytes stay in `COLD_BYTES` until the union is in or they are listed: the guards,
    // `committing` and the handler skip `COLD` while it is 0, and one that skipped it here would
    // not wait for the union's protection)
    let mut was = Vec::with_capacity(inner.len());
    for &s in &inner {
        if let Some(c) = cold.remove(&s) {
            thaw(&c);
            was.push((s, c.end));
        }
    }
    let was_bytes: usize = was.iter().map(|&(s, e)| e - s).sum();
    let list = |was: &[(usize, usize)]| {
        was.iter().for_each(|&(s, e)| list_thawed(s, e));
        COLD_BYTES.fetch_sub(was_bytes, Ordering::Relaxed);
    };
    let Plan { allocation, parts, holes, kept } = writable_parts(a, n, holes).inspect_err(|_| list(&was))?;
    // (before the first page is read-only: a write that faults while `COLD` holds no span yet, or
    // finds the page writable again after a rollback below, is ours (`was_ours`) and goes on)
    EVER.lock().unwrap_or_else(|e| e.into_inner()).extend(blocks(a, n));
    for (i, &(p, len, prot)) in parts.iter().enumerate() {
        let mut old = 0u32;
        if VirtualProtect(p as *const c_void, len, PAGE_READONLY | (prot & MODIFIERS), &mut old) == 0 {
            for &(p, len, prot) in &parts[..i] {
                protect_raw(p, len, prot);
            }
            list(&was);
            return Err((Refusal::ProtectFailed, p));
        }
    }
    let protected = !parts.is_empty();
    if !holes.is_empty() || !kept.is_empty() {
        count(Stat::MadeWithHoles, 1);
        count(Stat::MadeHolesOnly, !protected as u64);
    }
    count(Stat::Merged, !was.is_empty() as u64);
    let made = MADE.fetch_add(1, Ordering::Relaxed);
    cold.insert(a, Cold { end: a + n, allocation, parts, holes, kept, made });
    COLD_BYTES.fetch_add(n - was_bytes, Ordering::Release);
    Ok(protected)
}

/// What `freeze_then` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Froze {
    /// read-only now
    Made,
    /// read-only now with nothing protected: all its pages are holes or kept parts (no
    /// VirtualProtect; see `HOLE_SPANS_PER_PROTECT`)
    MadeHoles,
    /// left as it was (and its clean count starts again)
    Refused,
    /// made read-only, then given back: `after` found it written
    Undone,
    /// read-only already, as it is (the walk looks through short read-only stretches and finds
    /// them clean): left as it is, not a refusal, and its clean count goes on
    AlreadyCold,
}

/// Make `[a, a + n)` read-only, then `after()`: what was written up to the protection is taken
/// (a look) or found (the walk, which gives the span back then: false).
pub(super) unsafe fn freeze_then(a: usize, n: usize, after: impl FnOnce() -> bool) -> Froze {
    let protected = match freeze(a, n) {
        Ok(protected) => protected,
        Err((Refusal::AlreadyCold, _)) => return Froze::AlreadyCold,
        Err((why, at)) => {
            count(Stat::Refused, 1);
            note_refusal(why, a, n, at);
            refused(a);
            return Froze::Refused;
        }
    };
    if after() {
        return if protected { Froze::Made } else { Froze::MadeHoles };
    }
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    thaw_range(&mut cold, a, n);
    count(Stat::Undone, 1);
    Froze::Undone
}

/// A span that could not be made read-only is tried again after another `cold_looks` looks, not
/// at every look.
fn refused(a: usize) {
    if let Some(e) = LOOKS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&(a & !(BLOCK - 1))) {
        e.1 = 0;
    }
}

/// The part of block `b` in `ranges` (sorted, disjoint), if exactly one range meets it.
fn span_in(ranges: &[(usize, usize)], b: usize) -> Option<(usize, usize)> {
    let i = ranges.partition_point(|&(base, size)| base + size <= b);
    let &(base, size) = ranges.get(i).filter(|&&(base, _)| base < b + BLOCK)?;
    if ranges.get(i + 1).is_some_and(|&(next, _)| next < b + BLOCK) {
        return None;
    }
    let (lo, hi) = (base.max(b), (base + size).min(b + BLOCK));
    Some((lo, hi - lo))
}

/// Whether `pieces` (sorted, disjoint; neighbours may touch) cover all of `[at, at + len)`.
fn covers(pieces: &[(usize, usize)], at: usize, len: usize) -> bool {
    let end = at + len;
    let mut at = at;
    let mut i = pieces.partition_point(|&(base, size)| base + size <= at);
    while at < end {
        match pieces.get(i) {
            Some(&(base, size)) if base <= at => at = base + size,
            _ => return false,
        }
        i += 1;
    }
    true
}

/// The blocks the pages `written` lie in.
pub(super) fn blocks_of(written: &[usize]) -> BTreeSet<usize> {
    written.iter().map(|&p| p & !(BLOCK - 1)).collect()
}

/// After a look over `looked` (sorted, disjoint): each block whose part of `ranges` it covered
/// whole counts one more clean look, or starts again when it was `written`; blocks it did not
/// cover lose their count. Returns the spans clean for `cold_looks` looks, doubled per give-back
/// (`BACKOFF`), not read-only yet.
pub(super) fn look_candidates(ranges: &[(usize, usize)], looked: &[(usize, usize)], written: &BTreeSet<usize>) -> Vec<(usize, usize)> {
    // (`LANDS` before `LOOKS`: nothing holds it while it takes another lock)
    let lands = skip_lands().then(|| LANDS.lock().unwrap_or_else(|e| e.into_inner()));
    let none = BTreeSet::new();
    let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let backoff = BACKOFF.lock().unwrap_or_else(|e| e.into_inner());
    let (next, out) = counted(&looks, ranges, looked, written, cold_looks(), &backoff, lands.as_deref().unwrap_or(&none));
    *looks = next;
    out
}

/// `look_candidates`' counting, with `was` the counts before and `need` the clean looks wanted,
/// doubled for a block as many times as `backoff` says; blocks in `skip` count nothing (and are
/// never candidates).
fn counted(
    was: &BTreeMap<usize, ((usize, usize), u32)>,
    ranges: &[(usize, usize)],
    looked: &[(usize, usize)],
    written: &BTreeSet<usize>,
    need: u32,
    backoff: &BTreeMap<usize, u8>,
    skip: &BTreeSet<usize>,
) -> (BTreeMap<usize, ((usize, usize), u32)>, Vec<(usize, usize)>) {
    let mut next = BTreeMap::new();
    let mut out = Vec::new();
    let mut last = usize::MAX;
    for &(a, n) in looked {
        for b in blocks(a, n) {
            if b == last {
                continue;
            }
            last = b;
            if skip.contains(&b) {
                continue;
            }
            let Some(span) = span_in(ranges, b) else { continue };
            if !covers(looked, span.0, span.1) {
                continue;
            }
            let before = was.get(&b).filter(|(s, _)| *s == span).map_or(0, |&(_, k)| k);
            let k = if written.contains(&b) { 0 } else { before.saturating_add(1) };
            next.insert(b, (span, k));
            let need = need << backoff.get(&b).copied().unwrap_or(0);
            if k >= need && span.1 >= LEAST {
                out.push(span);
            }
        }
    }
    (next, out)
}

/// The shortest read-only stretch inside a run that `cut` leaves out: `XCL_WATCH_CUT_MB`, else as
/// measured (`note_clean_call`), `CUT` until then.
pub(super) fn cut_least() -> usize {
    cut_fixed().unwrap_or_else(|| CUT_NOW.load(Ordering::Relaxed))
}

/// what `note_clean_call` measured for `cut_least`
static CUT_NOW: AtomicUsize = AtomicUsize::new(CUT);
/// the write-watch calls that found nothing, fitted since the last measure
static FIT: Mutex<Fit> = Mutex::new(Fit { n: 0, sx: 0.0, sy: 0.0, sxx: 0.0, sxy: 0.0 });

/// Whether the looks' write-watch calls are to be timed for `note_clean_call`.
pub(super) fn fits_cut() -> bool {
    on() && cut_fixed().is_none()
}

/// A look's write-watch call over `bytes` that found no written page took `took`. Every
/// `FIT_CALLS` such calls the cost of a call and of a MiB it walks are fitted (`Fit::line`), and
/// `cut_least` is the call's cost over the MiB's (`cut_from`). Only calls that found nothing: a
/// read-only stretch has no written page, and resetting written ones costs on its own.
pub(super) fn note_clean_call(took: Duration, bytes: usize) {
    let line = {
        let mut f = FIT.lock().unwrap_or_else(|e| e.into_inner());
        // (a call the scheduler held up for milliseconds says nothing of the walk)
        f.add(bytes as f64 / (1u64 << 20) as f64, (took.as_nanos() as f64 / 1e3).min(10_000.0));
        if f.n < FIT_CALLS {
            return;
        }
        std::mem::take(&mut *f).line()
    };
    let Some((per_call, per_mib)) = line else { return };
    let least = cut_from(per_call, per_mib);
    let was = CUT_NOW.swap(least, Ordering::Relaxed);
    // (logged the first time and when it moves by half or more)
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    let logged = LOGGED.load(Ordering::Relaxed);
    if least != was && (logged == 0 || least >= logged + logged / 2 || least <= logged - logged / 3) {
        LOGGED.store(least, Ordering::Relaxed);
        crate::xlog_info!(
            "watch trap: a write-watch call costs {per_call:.0} us and a MiB it walks {per_mib:.2} us: read-only stretches inside a run of {} MiB or more are left out of it (XCL_WATCH_CUT_MB)",
            least >> 20
        );
    }
}

/// A least-squares line through write-watch calls: MiB walked (x) against µs (y).
#[derive(Clone, Copy, Debug, Default)]
struct Fit {
    n: u32,
    sx: f64,
    sy: f64,
    sxx: f64,
    sxy: f64,
}

impl Fit {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.sxy += x * y;
    }

    /// A call's own cost and a MiB's (µs): none unless the calls were of sizes at least 2 MiB
    /// apart on average (else the slope is noise) and both come out above 0.
    fn line(&self) -> Option<(f64, f64)> {
        let n = self.n as f64;
        if self.n < 2 {
            return None;
        }
        let (mx, my) = (self.sx / n, self.sy / n);
        let var = self.sxx / n - mx * mx;
        if var < 4.0 {
            return None;
        }
        let per_mib = (self.sxy / n - mx * my) / var;
        let per_call = my - per_mib * mx;
        (per_mib > 0.0 && per_call > 0.0).then_some((per_call, per_mib))
    }
}

/// The stretch a call costs as much as walking: `per_call / per_mib` MiB, from `CUT` to `CUT_MOST`.
fn cut_from(per_call: f64, per_mib: f64) -> usize {
    let mib = (per_call / per_mib).clamp(0.0, (CUT_MOST >> 20) as f64);
    ((mib as usize) << 20).clamp(CUT, CUT_MOST)
}

/// `runs` (sorted, disjoint (base, len)) without the read-only stretches at their ends and those
/// inside at least `least` long, and the stretches left out (sorted).
pub(super) fn cut(runs: &[(usize, usize)], least: usize) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    if COLD_BYTES.load(Ordering::Acquire) == 0 {
        return (runs.to_vec(), Vec::new());
    }
    let cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    cut_with(runs, least, &cold, |c| c.end)
}

fn cut_with<V>(runs: &[(usize, usize)], least: usize, cold: &BTreeMap<usize, V>, end_of: impl Fn(&V) -> usize) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (mut kept, mut left) = (Vec::with_capacity(runs.len()), Vec::new());
    for &(base, len) in runs {
        let end = base + len;
        // the read-only stretches meeting the run, clipped to it (spans that touch joined)
        let mut stretches: Vec<(usize, usize)> = Vec::new();
        let first = cold.range(..=base).next_back().filter(|(_, v)| end_of(v) > base).map(|(&s, _)| s).unwrap_or(base);
        for (&s, v) in cold.range(first..end) {
            let (lo, hi) = (s.max(base), end_of(v).min(end));
            if lo >= hi {
                continue;
            }
            match stretches.last_mut() {
                Some(last) if last.1 >= lo => last.1 = last.1.max(hi),
                _ => stretches.push((lo, hi)),
            }
        }
        let mut from = base;
        for (lo, hi) in stretches {
            if lo == base || hi == end || hi - lo >= least {
                if lo > from {
                    kept.push((from, lo - from));
                }
                left.push((lo, hi - lo));
                from = hi;
            }
        }
        if from < end {
            kept.push((from, end - from));
        }
    }
    (kept, left)
}

/// `ranges` minus the read-only spans (`cold`: by start, `end_of` their ends), as pieces within
/// one block each. The spans are walked once while the ranges ascend, as a look's do: two map
/// queries per span were 0.2 ms a look with 9,000 spans.
fn hot_pieces<V>(ranges: &[(usize, usize)], cold: &BTreeMap<usize, V>, end_of: impl Fn(&V) -> usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let all = || cold.iter().map(|(&s, v)| (s, end_of(v))).peekable();
    // `last`: the span with the greatest start up to `seen`; `spans`: the ones after it
    let (mut spans, mut last, mut seen) = (all(), None::<(usize, usize)>, 0);
    for &(base, size) in ranges {
        let end = base + size;
        let mut at = base;
        if base < seen {
            (spans, last) = (all(), None);
        }
        while at < end {
            seen = at;
            while let Some(&span) = spans.peek().filter(|span| span.0 <= at) {
                last = Some(span);
                spans.next();
            }
            let block_end = ((at & !(BLOCK - 1)) + BLOCK).min(end);
            // the read-only span covering `at`, else the next one starting before `block_end`
            if let Some((_, e)) = last.filter(|&(_, e)| e > at) {
                at = e.min(end);
                continue;
            }
            let stop = spans.peek().map_or(block_end, |&(s, _)| s.min(block_end));
            out.push((at, stop - at));
            at = stop;
        }
    }
    out
}

/// The watched ranges changed: read-only spans no longer inside one are given back (nothing looks
/// at them; a write there would only fault).
pub(super) fn prune(ranges: &[(usize, usize)]) {
    if COLD_BYTES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
    let gone: Vec<usize> = cold.iter().filter(|(&s, c)| !covers(ranges, s, c.end - s)).map(|(&s, _)| s).collect();
    for &s in &gone {
        unsafe { give_back(&mut cold, s) };
    }
    count(Stat::Pruned, gone.len() as u64);
}

/// One look without the hot blocks (`XCL_WATCH_HOT=0`): `take(base, len, dirty)` (false: its
/// write-watch call failed) is called on the watched pieces that are not read-only (neighbours in
/// one call), and clean blocks are made read-only, each taken once more right after its
/// protection. (Every read-only span is left out of it: the give-backs need no hot map.)
pub(super) unsafe fn look(ranges: &[(usize, usize)], dirty: &mut Vec<usize>, mut take: impl FnMut(usize, usize, &mut Vec<usize>) -> bool) {
    retire_reads();
    take_thawed();
    let pieces = hot_pieces(ranges, &COLD.lock().unwrap_or_else(|e| e.into_inner()), |c| c.end);
    let from = dirty.len();
    // pieces that touch go in one call (a range lies in one allocation; pieces of two ranges
    // never merge)
    let range_of = |a: usize| ranges.partition_point(|&(b, _)| b <= a).saturating_sub(1);
    let mut i = 0;
    while i < pieces.len() {
        let (a, mut n) = pieces[i];
        let r = range_of(a);
        let mut j = i + 1;
        while j < pieces.len() && pieces[j].0 == a + n && range_of(pieces[j].0) == r {
            n += pieces[j].1;
            j += 1;
        }
        take(a, n, dirty);
        i = j;
    }
    let written = blocks_of(&dirty[from..]);
    freeze_after_look(ranges, &pieces, &written, false, |a, n| take(a, n, dirty));
    let watched: usize = ranges.iter().map(|r| r.1).sum();
    let hot: usize = pieces.iter().map(|p| p.1).sum();
    note_look(hot, watched.saturating_sub(hot));
}

/// The clean blocks of a look over `looked` made read-only (`protects_per_look` at most), each
/// taken (`take`) right after its protection; one whose take failed (false: what was written before
/// the protection may be untaken) is given back at once. With `only_worth`, only those that leave
/// the look's runs `looked` (`worth`). The spans made read-only.
pub(super) unsafe fn freeze_after_look(
    ranges: &[(usize, usize)],
    looked: &[(usize, usize)],
    written: &BTreeSet<usize>,
    only_worth: bool,
    mut take: impl FnMut(usize, usize) -> bool,
) -> Vec<(usize, usize)> {
    let mut made = Vec::new();
    let candidates = look_freeze_candidates(ranges, looked, written, only_worth);
    let mut budget = Budget::default();
    for (a, n) in candidates {
        if budget.spent() {
            break;
        }
        let froze = freeze_then(a, n, || take(a, n));
        if budget.note(froze) {
            made.push((a, n));
        }
    }
    count(Stat::MadeByLooks, made.len() as u64);
    made
}

/// The clean blocks of a look over `looked` that `freeze_after_look` would make read-only, counted
/// (`look_candidates`) but not made read-only: with `only_worth`, only those that leave the look's
/// runs (`worth`).
pub(super) fn look_freeze_candidates(ranges: &[(usize, usize)], looked: &[(usize, usize)], written: &BTreeSet<usize>, only_worth: bool) -> Vec<(usize, usize)> {
    let candidates = look_candidates(ranges, looked, written);
    if only_worth {
        worth(looked, candidates)
    } else {
        candidates
    }
}

/// `XCL_WATCH_FREEZE_BEHIND` (on unless `0`; with `XCL_WATCH_TRAP=1`): the clean blocks a look before
/// a submit found are made read-only by a thread of its own after the look (`freeze_behind`), as
/// the walk makes its own, rather than by the look on the submitting thread. A protection there is
/// a VirtualQuery, a VirtualProtect and one more write-watch call, each waiting for the process's
/// memory lock (a retail title's world: 88-350 µs a write-watch call while it paged), up to
/// `protects_per_look` (32) of them a look. `0`: the look makes them read-only, as before.
pub(super) fn freeze_behind_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let trap = on();
        let behind = trap && parse_on_unless_zero(std::env::var("XCL_WATCH_FREEZE_BEHIND").ok().as_deref());
        if trap {
            crate::xlog_info!(
                "watch trap: XCL_WATCH_FREEZE_BEHIND={}: {}",
                u8::from(behind),
                if behind {
                    "the clean blocks a look finds are made read-only by a thread of its own after the look, not on the submitting thread (0: by the look, as before)"
                } else {
                    "the clean blocks a look finds are made read-only by the look on the submitting thread, as before"
                }
            );
        }
        behind
    })
}

fn parse_on_unless_zero(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

/// The clean blocks of the looks (`look_freeze_candidates`) made read-only off the submitting
/// thread (`freeze_behind_on`): each under `turn()` (held from before its protection until its
/// check is done), then `freeze_then` with `clean_now` (the write watch asked without a reset after
/// the protection, as the walk does: a span written since its look took it is given back and
/// listed for the next look, `thaw_range`). `protects_per_look` at most, as a look. The spans made
/// read-only.
///
/// `turn` must keep the looks out (`title_textures`: `ONE_LOOK`): between its protection and its
/// check a span is read-only but may hold pages written before the protection, and a look that
/// left it out of its runs then (`cut`) would miss them for its submit; the span is given back
/// and listed only after the check, for the look after.
pub(super) unsafe fn freeze_behind<T>(spans: Vec<(usize, usize)>, clean_now: impl Fn(usize, usize) -> bool, mut turn: impl FnMut() -> T) -> Vec<(usize, usize)> {
    let mut made = Vec::new();
    let mut budget = Budget::default();
    for (a, n) in spans {
        if budget.spent() {
            break;
        }
        let froze = {
            let _turn = turn();
            freeze_then(a, n, || clean_now(a, n))
        };
        if budget.note(froze) {
            made.push((a, n));
        }
    }
    count(Stat::MadeByLooks, made.len() as u64);
    made
}

/// The spans a look or a walked range made read-only so far: `protects_per_look` protected ones at
/// most, and `HOLE_SPANS_PER_PROTECT` times that with nothing to protect.
#[derive(Default)]
struct Budget {
    protected: usize,
    holes_only: usize,
}

impl Budget {
    fn spent(&self) -> bool {
        self.protected >= protects_per_look() || self.holes_only >= HOLE_SPANS_PER_PROTECT * protects_per_look()
    }

    /// Whether `froze` made the span read-only (counted).
    fn note(&mut self, froze: Froze) -> bool {
        match froze {
            Froze::Made => self.protected += 1,
            Froze::MadeHoles => self.holes_only += 1,
            _ => return false,
        }
        true
    }
}

/// The `candidates` whose protection takes them out of a look's `runs` (sorted, disjoint):
/// together with the read-only spans and the other candidates, at a run's end or in a stretch at
/// least `cut_least` long (`cut`). One inside a run would be looked through all the same, and only
/// cost a protection and a fault; it stays a candidate. Spans read-only already are left out.
fn worth(runs: &[(usize, usize)], candidates: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if candidates.is_empty() {
        return candidates;
    }
    let mut spans: BTreeMap<usize, usize> = candidates.iter().map(|&(a, n)| (a, a + n)).collect();
    // (only the runs a candidate lies in, and the read-only spans meeting them)
    let with: Vec<(usize, usize)> = runs.iter().copied().filter(|&(b, n)| spans.range(b..b + n).next().is_some()).collect();
    let mut cold_now = BTreeSet::new();
    if COLD_BYTES.load(Ordering::Acquire) != 0 {
        let cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
        for &(b, n) in &with {
            let from = cold.range(..=b).next_back().filter(|(_, c)| c.end > b).map_or(b, |(&s, _)| s);
            for (&s, c) in cold.range(from..b + n) {
                match spans.get(&s) {
                    // (a candidate from the same start past its end: `freeze_with` makes them one)
                    Some(&e) if c.end < e && merge_inner() => {}
                    _ => {
                        spans.insert(s, c.end);
                        cold_now.insert(s);
                    }
                }
            }
        }
    }
    let before = candidates.len();
    let out = worth_with(&with, candidates, &spans, &cold_now, cut_least());
    count(Stat::NotWorth, (before - out.len()) as u64);
    out
}

/// `worth` with `spans` the candidates and read-only spans by start (-> end), `cold_now` the starts
/// of those read-only already, `least` the stretch `cut` leaves out.
fn worth_with(runs: &[(usize, usize)], candidates: Vec<(usize, usize)>, spans: &BTreeMap<usize, usize>, cold_now: &BTreeSet<usize>, least: usize) -> Vec<(usize, usize)> {
    let (_, left) = cut_with(runs, least, spans, |&e| e);
    candidates.into_iter().filter(|&(a, n)| !cold_now.contains(&a) && covers(&left, a, n)).collect()
}

/// A look's bytes: those its calls covered and those it left out as read-only.
pub(super) fn note_look(covered: usize, left_out: usize) {
    recheck();
    count(Stat::Looks, 1);
    count(Stat::LookBytes, covered as u64);
    count(Stat::LookBytesLeftOut, left_out as u64);
    report();
}

/// The walk's clean counts (its thread's own): block -> (span, passes found clean in a row).
#[derive(Default)]
pub(super) struct Walk {
    clean: BTreeMap<usize, ((usize, usize), u32)>,
    passes: u64,
    audit: bool,
}

impl Walk {
    /// A pass begins: whether it is an audit pass (it covers the read-only spans too).
    pub(super) fn pass(&mut self) -> bool {
        self.passes += 1;
        self.audit = self.passes.is_multiple_of(AUDIT_PASSES);
        count(Stat::WalkPasses, 1);
        // (what a look's recheck had no time for, off the thread that submits)
        if RECHECK_LEFT.swap(false, Ordering::Relaxed) {
            recheck_until(None);
        }
        self.audit
    }

    /// The parts (lo, hi) of a step the walk calls over: without the read-only stretches (but in
    /// an audit pass).
    pub(super) fn parts(&self, parts: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        if self.audit || COLD_BYTES.load(Ordering::Acquire) == 0 {
            return parts;
        }
        let runs: Vec<(usize, usize)> = parts.iter().map(|&(lo, hi)| (lo, hi - lo)).collect();
        let (kept, left) = cut(&runs, cut_least());
        count(Stat::WalkBytesLeftOut, left.iter().map(|l| l.1 as u64).sum());
        kept.into_iter().map(|(a, n)| (a, a + n)).collect()
    }

    /// Pages an audit pass found written: one in a read-only span (a write that neither faulted
    /// nor came through a guard) gives that span back, and is counted.
    pub(super) fn audit(&self, pages: &[usize]) {
        if !self.audit || pages.is_empty() || COLD_BYTES.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut cold = COLD.lock().unwrap_or_else(|e| e.into_inner());
        let mut found = 0;
        for &p in pages {
            if cold.range(..=p).next_back().is_some_and(|(_, c)| p < c.end) {
                found += 1;
                unsafe { thaw_range(&mut cold, p, 1) };
            }
        }
        drop(cold);
        if found > 0 {
            let before = STATS[Stat::AuditFound as usize].fetch_add(found, Ordering::Relaxed);
            if before == 0 || (before + found).is_power_of_two() {
                crate::xlog_warn!("watch trap: an audit found {} written pages in read-only spans ({} so far): memory changed without a guard; given back", found, before + found);
            }
        }
    }

    /// A walked range `range` is done: `walked` (lo, hi) the parts its calls covered, `found` the
    /// blocks (of any size up to `BLOCK`) it found written. Returns the spans clean for
    /// `cold_looks` passes.
    pub(super) fn range_done(&mut self, ranges: &[(usize, usize)], range: (usize, usize), walked: &[(usize, usize)], found: &[usize]) -> Vec<(usize, usize)> {
        let looked: Vec<(usize, usize)> = walked.iter().map(|&(lo, hi)| (lo, hi - lo)).collect();
        let written: BTreeSet<usize> = found.iter().map(|&b| b & !(BLOCK - 1)).collect();
        let (lo, hi) = (range.0 & !(BLOCK - 1), range.0 + range.1);
        let mut was = self.clean.split_off(&lo);
        let mut after = was.split_off(&hi);
        let lands = skip_lands().then(|| LANDS.lock().unwrap_or_else(|e| e.into_inner()));
        let none = BTreeSet::new();
        let (next, out) = counted(&was, ranges, &looked, &written, cold_looks(), &BACKOFF.lock().unwrap_or_else(|e| e.into_inner()), lands.as_deref().unwrap_or(&none));
        self.clean.extend(next);
        self.clean.append(&mut after);
        out
    }

    /// The walk's spans made read-only, each asked once more after the protection (`clean_now`):
    /// written meanwhile, it is given back, and its block returned for the hot map.
    pub(super) unsafe fn freeze(&mut self, spans: Vec<(usize, usize)>, clean_now: impl Fn(usize, usize) -> bool) -> (Vec<(usize, usize)>, Vec<usize>) {
        let (mut made, mut undone) = (Vec::new(), Vec::new());
        let mut budget = Budget::default();
        for (a, n) in spans {
            if budget.spent() {
                break;
            }
            let froze = freeze_then(a, n, || clean_now(a, n));
            match froze {
                Froze::Made | Froze::MadeHoles => {
                    budget.note(froze);
                    made.push((a, n));
                }
                Froze::Undone => undone.push(a),
                Froze::AlreadyCold => {}
                Froze::Refused => {
                    if let Some(e) = self.clean.get_mut(&(a & !(BLOCK - 1))) {
                        e.1 = 0;
                    }
                }
            }
        }
        count(Stat::MadeByWalk, made.len() as u64);
        (made, undone)
    }
}

/// The stats line, every `REPORT_EVERY` at most: what is read-only, the faults in the window, and
/// what the looks and the walk left out.
fn report() {
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_MS: AtomicU64 = AtomicU64::new(REPORT_EVERY.as_millis() as u64);
    static LAST: Mutex<[u64; STATS_LEN]> = Mutex::new([0; STATS_LEN]);
    let ms = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    let due = NEXT_MS.load(Ordering::Relaxed);
    if ms < due || NEXT_MS.compare_exchange(due, ms + REPORT_EVERY.as_millis() as u64, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let now: [u64; STATS_LEN] = std::array::from_fn(|i| STATS[i].load(Ordering::Relaxed));
    let d = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d: [u64; STATS_LEN] = std::array::from_fn(|i| now[i] - last[i]);
        *last = now;
        d
    };
    let (spans, mb) = {
        let c = COLD.lock().unwrap_or_else(|e| e.into_inner());
        (c.len(), COLD_BYTES.load(Ordering::Relaxed) >> 20)
    };
    let looks = d[Stat::Looks as usize].max(1);
    let passes = d[Stat::WalkPasses as usize].max(1);
    // (presents and ExecuteCommandLists in the window: how many looks a frame takes)
    let (presents, executes) = {
        static LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
        let now = super::present::activity();
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = (now.0 - last.0, now.1 - last.1);
        *last = now;
        d
    };
    crate::xlog_info!(
        "watch trap: {mb} MB read-only in {spans} spans; last {} s: {} write faults, {} made read-only by the looks and {} by the walk, {} given back by changes and {} left the ranges; looks covered {} MB and left out {} MB a look on average ({} looks), the walk left out {} MB a pass ({} passes); so far {} faults, {} refused, {} undone, {} candidates left writable inside the looks' runs, {} give-backs not listed for the looks, {} blocks kept writable for GPU landings, {} reads pending, {} regions not given back, {} written pages found read-only by audits; {} looks for {} presents and {} ExecuteCommandLists ({:.1} looks a present); refused by reason so far: {}; {} spans made read-only with holes or kept parts ({} with nothing to protect, XCL_WATCH_TRAP_HOLES), {} write faults outside the protected parts passed on, {} spans a recheck found writable (should be 0; {} more had been given back or made again meanwhile), {} rechecks left to the walk (XCL_WATCH_RECHECK_US); {} spans made one with the read-only spans inside them (XCL_WATCH_TRAP_MERGE); read-only stretches inside a run left out from {} MiB (XCL_WATCH_CUT_MB)",
        REPORT_EVERY.as_secs(),
        d[Stat::Faults as usize],
        d[Stat::MadeByLooks as usize],
        d[Stat::MadeByWalk as usize],
        d[Stat::GivenBack as usize],
        d[Stat::Pruned as usize],
        (d[Stat::LookBytes as usize] / looks) >> 20,
        (d[Stat::LookBytesLeftOut as usize] / looks) >> 20,
        d[Stat::Looks as usize],
        (d[Stat::WalkBytesLeftOut as usize] / passes) >> 20,
        d[Stat::WalkPasses as usize],
        now[Stat::Faults as usize],
        now[Stat::Refused as usize],
        now[Stat::Undone as usize],
        now[Stat::NotWorth as usize],
        now[Stat::NotListed as usize],
        now[Stat::Lands as usize],
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).len(),
        now[Stat::NotGivenBack as usize],
        now[Stat::AuditFound as usize],
        d[Stat::Looks as usize],
        presents,
        executes,
        d[Stat::Looks as usize] as f64 / presents.max(1) as f64,
        refusals_line(),
        now[Stat::MadeWithHoles as usize],
        now[Stat::MadeHolesOnly as usize],
        now[Stat::FaultsPassedOn as usize],
        now[Stat::RecheckFound as usize],
        now[Stat::RecheckGone as usize],
        now[Stat::RecheckLeft as usize],
        now[Stat::Merged as usize],
        cut_least() >> 20
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{GetWriteWatch, VirtualAlloc, VirtualFree, VirtualQuery, MEM_RELEASE, MEM_RESERVE};
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn freeze_behind_is_on_unless_zero() {
        assert!(parse_on_unless_zero(None));
        assert!(parse_on_unless_zero(Some("1")));
        assert!(!parse_on_unless_zero(Some("0")));
        assert!(!parse_on_unless_zero(Some(" 0 ")));
    }

    #[test]
    fn switches_take_1_to_4096_else_the_default() {
        assert_eq!(parse_switch(Some(" 16 ")), Some(16));
        assert_eq!(parse_switch(Some("4096")), Some(4096));
        assert_eq!(parse_switch(Some("0")), None);
        assert_eq!(parse_switch(Some("4097")), None);
        assert_eq!(parse_switch(Some("x")), None);
        assert_eq!(parse_switch(None), None);
    }

    #[test]
    fn hot_pieces_skip_read_only_spans_and_split_at_blocks() {
        let b = 0x4000_0000usize;
        let ranges = [(b, 3 * BLOCK)];
        let cold = BTreeMap::from([(b + BLOCK, b + 2 * BLOCK)]);
        assert_eq!(hot_pieces(&ranges, &cold, |&e| e), vec![(b, BLOCK), (b + 2 * BLOCK, BLOCK)]);
        let cold = BTreeMap::from([(b + 0x1000, b + 0x3000)]);
        assert_eq!(hot_pieces(&[(b, 0x5000)], &cold, |&e| e), vec![(b, 0x1000), (b + 0x3000, 0x2000)]);
    }

    /// The one walk over the spans gives the pieces a query per span gave: spans that start
    /// before a range, end past it, lie between ranges or touch each other, and ranges that
    /// ascend, overlap or come out of order.
    #[test]
    fn hot_pieces_walk_matches_a_query_per_span() {
        fn by_query(ranges: &[(usize, usize)], cold: &BTreeMap<usize, usize>) -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            for &(base, size) in ranges {
                let end = base + size;
                let mut at = base;
                while at < end {
                    let block_end = ((at & !(BLOCK - 1)) + BLOCK).min(end);
                    if let Some((_, &e)) = cold.range(..=at).next_back().filter(|(_, &e)| e > at) {
                        at = e.min(end);
                        continue;
                    }
                    let stop = cold.range(at..block_end).next().map_or(block_end, |(&s, _)| s);
                    out.push((at, stop - at));
                    at = stop;
                }
            }
            out
        }
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        };
        let b = 0x4000_0000usize;
        for round in 0..200 {
            let mut cold = BTreeMap::new();
            let mut at = b - 0x40_0000;
            for _ in 0..next(60) {
                at += next(701) * 0x1000;
                let end = at + (1 + next(600)) * 0x1000;
                cold.insert(at, end);
                at = end;
            }
            let mut ranges = Vec::new();
            let mut at = b;
            for _ in 0..1 + next(8) {
                at += next(900) * 0x1000;
                let size = (1 + next(1500)) * 0x1000;
                ranges.push((at, size));
                at += if round % 3 == 2 { size / 2 } else { size };
            }
            if round % 5 == 4 {
                ranges.reverse();
            }
            assert_eq!(hot_pieces(&ranges, &cold, |&e| e), by_query(&ranges, &cold), "round {round}: {ranges:x?} {cold:x?}");
        }
    }

    /// A run loses the read-only stretches at its ends and the long ones inside; a short one
    /// inside stays covered; spans that touch are one stretch; spans outside the runs are no
    /// business of theirs.
    #[test]
    fn cut_leaves_out_read_only_stretches_at_the_ends_and_long_ones_inside() {
        let b = 0x4000_0000usize;
        let m = 1usize << 20;
        let cold = BTreeMap::from([
            (b - 4 * m, b + 2 * m),        // over the run's start
            (b + 10 * m, b + 12 * m),      // short, inside: stays
            (b + 20 * m, b + 24 * m),      // touches the next: one stretch of 8 MiB
            (b + 24 * m, b + 28 * m),
            (b + 60 * m, b + 70 * m),      // over the run's end
            (b + 100 * m, b + 120 * m),    // outside the runs
        ]);
        let (kept, left) = cut_with(&[(b, 64 * m), (b + 90 * m, 4 * m)], CUT, &cold, |&e| e);
        assert_eq!(kept, vec![(b + 2 * m, 18 * m), (b + 28 * m, 32 * m), (b + 90 * m, 4 * m)]);
        assert_eq!(left, vec![(b, 2 * m), (b + 20 * m, 8 * m), (b + 60 * m, 4 * m)]);
        // a run all read-only is left out whole
        let (kept, left) = cut_with(&[(b + 100 * m, 4 * m)], CUT, &cold, |&e| e);
        assert!(kept.is_empty());
        assert_eq!(left, vec![(b + 100 * m, 4 * m)]);
    }

    /// A block counts a clean look only when the look covered its part of the one range that meets
    /// it whole; a write starts it again; a block two ranges meet never counts; blocks not looked
    /// at lose their count.
    #[test]
    fn clean_counts_need_the_whole_span_and_one_range() {
        let b = 0x4000_0000usize;
        let ranges = [(b, 2 * BLOCK), (b + 2 * BLOCK + 0x1000, BLOCK - 0x1000), (b + 3 * BLOCK + 0x8000, 0x8000)];
        let looked = [(b, 3 * BLOCK + 0x20000)];
        let mut was = BTreeMap::new();
        for k in 1..=3 {
            let (next, out) = counted(&was, &ranges, &looked, &BTreeSet::new(), 3, &BTreeMap::new(), &BTreeSet::new());
            assert_eq!(next.get(&b).map(|e| e.1), Some(k));
            assert_eq!(next.get(&(b + 2 * BLOCK)).map(|e| e.0), Some((b + 2 * BLOCK + 0x1000, BLOCK - 0x1000)), "its part of the range");
            assert!(next.contains_key(&(b + 3 * BLOCK)), "a range's sliver of 32 KiB counts, but is never a candidate");
            if k == 3 {
                assert_eq!(out, vec![(b, BLOCK), (b + BLOCK, BLOCK), (b + 2 * BLOCK + 0x1000, BLOCK - 0x1000)]);
            } else {
                assert!(out.is_empty());
            }
            was = next;
        }
        // written: starts again; the others go on
        let (next, _) = counted(&was, &ranges, &looked, &BTreeSet::from([b + BLOCK]), 3, &BTreeMap::new(), &BTreeSet::new());
        assert_eq!(next.get(&(b + BLOCK)).map(|e| e.1), Some(0));
        assert_eq!(next.get(&b).map(|e| e.1), Some(4));
        // a look that covered only part of a block's span: that block loses its count
        let (next, _) = counted(&next, &ranges, &[(b, BLOCK + 0x1000)], &BTreeSet::new(), 3, &BTreeMap::new(), &BTreeSet::new());
        assert_eq!(next.get(&b).map(|e| e.1), Some(5));
        assert!(!next.contains_key(&(b + BLOCK)));
        // two ranges in one block: never counted
        let two = [(b, 0x10000), (b + 0x20000, 0x10000)];
        let (next, _) = counted(&BTreeMap::new(), &two, &[(b, 0x30000)], &BTreeSet::new(), 1, &BTreeMap::new(), &BTreeSet::new());
        assert!(next.is_empty());
    }

    /// A block given back needs twice the clean looks per give-back before it is a candidate again.
    #[test]
    fn a_block_given_back_needs_more_clean_looks() {
        let b = 0x4000_0000usize;
        let ranges = [(b, 2 * BLOCK)];
        let looked = [(b, 2 * BLOCK)];
        let backoff = BTreeMap::from([(b + BLOCK, 2u8)]);
        let mut was = BTreeMap::new();
        let mut first = BTreeMap::new();
        for k in 1..=12u32 {
            let (next, out) = counted(&was, &ranges, &looked, &BTreeSet::new(), 3, &backoff, &BTreeSet::new());
            for s in out {
                first.entry(s.0).or_insert(k);
            }
            was = next;
        }
        assert_eq!(first, BTreeMap::from([(b, 3), (b + BLOCK, 12)]));
    }

    /// A look makes a clean block read-only only when that takes it out of the look's runs: at a
    /// run's end, or with read-only spans and other candidates in a stretch of `CUT` or more; a
    /// lone one inside a run stays writable, and a span read-only already is no candidate.
    #[test]
    fn a_look_freezes_only_blocks_that_leave_its_runs() {
        let b = 0x4000_0000usize;
        let run = [(b, 32 * BLOCK)];
        let span = |i: usize| (b + i * BLOCK, BLOCK);
        let spans = |v: &[(usize, usize)]| v.iter().map(|&(a, n)| (a, a + n)).collect::<BTreeMap<_, _>>();
        // a lone block inside, one at either end
        let c = vec![span(0), span(10), span(31)];
        assert_eq!(worth_with(&run, c.clone(), &spans(&c), &BTreeSet::new(), CUT), vec![span(0), span(31)]);
        // four together inside: 8 MiB, left out of the run
        let c = vec![span(10), span(11), span(12), span(13)];
        assert_eq!(worth_with(&run, c.clone(), &spans(&c), &BTreeSet::new(), CUT), c);
        // two candidates beside two read-only spans: 8 MiB together; those read-only stay out
        let c = vec![span(10), span(13)];
        let mut all = spans(&c);
        all.extend(spans(&[span(11), span(12)]));
        let cold_now = BTreeSet::from([span(11).0, span(12).0]);
        assert_eq!(worth_with(&run, c.clone(), &all, &cold_now, CUT), c);
        let c = vec![span(11), span(20)];
        assert!(worth_with(&run, c.clone(), &all, &cold_now, CUT).is_empty(), "read-only already, and a lone one");
    }

    fn region(base: usize, size: usize, state: u32, protect: u32, allocation: usize) -> Region {
        Region { base, size, state, protect, allocation }
    }

    /// `classify` makes a plan of a span committed read-write in one allocation (the first region
    /// may start before it, the last end past it), and says why and where it refuses one that is
    /// not. With holes, pages reserved only and committed without write access go into the plan
    /// as they are; writable ones of another kind, free pages and a second allocation do not.
    #[test]
    fn classify_says_why_a_span_cannot_be_made_read_only() {
        let b = 0x4000_0000usize;
        let rw = |base, size| region(base, size, MEM_COMMIT, PAGE_READWRITE, b);
        let plan = |parts: Vec<(usize, usize, u32)>, holes: Vec<(usize, usize)>, kept: Vec<(usize, usize, u32)>| Ok(Plan { allocation: b, parts, holes, kept });
        let wc = PAGE_READWRITE | 0x400;
        let all = [region(b - 0x1000, 0x3000, MEM_COMMIT, PAGE_READWRITE, b), region(b + 0x2000, 0x10000, MEM_COMMIT, wc, b)];
        for holes in [false, true] {
            assert_eq!(classify(&all, b, 0x8000, holes), plan(vec![(b, 0x2000, PAGE_READWRITE), (b + 0x2000, 0x6000, wc)], vec![], vec![]));
        }
        let hole = [rw(b, 0x2000), region(b + 0x2000, 0x1000, MEM_RESERVE, 0, b), rw(b + 0x3000, 0x5000)];
        assert_eq!(classify(&hole, b, 0x8000, false), Err((Refusal::Hole, b + 0x2000)));
        assert_eq!(classify(&hole, b, 0x8000, true), plan(vec![(b, 0x2000, PAGE_READWRITE), (b + 0x3000, 0x5000, PAGE_READWRITE)], vec![(b + 0x2000, 0x1000)], vec![]));
        let only_holes = [region(b - 0x10000, 0x20000, MEM_RESERVE, 0, b)];
        assert_eq!(classify(&only_holes, b, 0x8000, true), plan(vec![], vec![(b, 0x8000)], vec![]), "nothing to protect");
        let read_only = [rw(b, 0x2000), region(b + 0x2000, 0x6000, MEM_COMMIT, PAGE_READONLY, b)];
        assert_eq!(classify(&read_only, b, 0x8000, false), Err((Refusal::NotReadWrite, b + 0x2000)));
        assert_eq!(classify(&read_only, b, 0x8000, true), plan(vec![(b, 0x2000, PAGE_READWRITE)], vec![], vec![(b + 0x2000, 0x6000, PAGE_READONLY)]));
        // writable otherwise, or a guard page (its write goes on after the guard exception): refused
        for p in [PAGE_EXECUTE_READWRITE, 0x08, PAGE_READONLY | PAGE_GUARD, PAGE_READWRITE | PAGE_GUARD] {
            let other = [rw(b, 0x2000), region(b + 0x2000, 0x6000, MEM_COMMIT, p, b)];
            assert_eq!(classify(&other, b, 0x8000, true), Err((Refusal::NotReadWrite, b + 0x2000)), "{p:#x}");
        }
        let two = [rw(b, 0x2000), region(b + 0x2000, 0x6000, MEM_RESERVE, 0, b + 0x2000)];
        assert_eq!(classify(&two, b, 0x8000, true), Err((Refusal::TwoAllocations, b + 0x2000)));
        let free = [rw(b, 0x2000), region(b + 0x2000, 0x6000, MEM_FREE, 0x01, 0)];
        assert_eq!(classify(&free, b, 0x8000, true), Err((Refusal::Free, b + 0x2000)));
        assert_eq!(classify(&[rw(b, 0x2000)], b, 0x8000, true), Err((Refusal::QueryFailed, b + 0x2000)), "regions that end short");
    }

    /// A refused span is counted by its reason.
    #[test]
    fn refusals_are_counted_by_reason() {
        let _serial = serial();
        let refused = |r: Refusal| -> u64 { (0..PLACES).map(|p| REFUSED[r as usize][p][0].load(Ordering::Relaxed)).sum() };
        HOLES_OFF.store(true, Ordering::Relaxed);
        unsafe {
            let raw = VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_WRITE_WATCH | MEM_TOP_DOWN, PAGE_READWRITE) as usize;
            assert_ne!(raw, 0);
            let base = (raw + BLOCK - 1) & !(BLOCK - 1);
            assert_eq!(VirtualAlloc(base as *const c_void, BLOCK, MEM_COMMIT, PAGE_READONLY) as usize, base);
            let (before, total) = (refused(Refusal::NotReadWrite), stat(Stat::Refused));
            assert_eq!(freeze_then(base, BLOCK, || true), Froze::Refused);
            assert_eq!(refused(Refusal::NotReadWrite) - before, 1);
            assert_eq!(stat(Stat::Refused) - total, 1);
            let before = refused(Refusal::Small);
            assert_eq!(freeze_then(base, 0x1000, || true), Froze::Refused);
            assert_eq!(refused(Refusal::Small) - before, 1);
            assert!(refusals_line().contains("not read-write"));
            VirtualFree(raw as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// (from the top of the address space: tests that free an address and expect it to stay free
    /// sit low)
    const MEM_TOP_DOWN: u32 = 0x10_0000;

    /// The trap keeps one state per process: tests that freeze take turns, with the clean counts
    /// of an earlier test's blocks gone.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        LOOKS.lock().unwrap_or_else(|e| e.into_inner()).clear();
        BACKOFF.lock().unwrap_or_else(|e| e.into_inner()).clear();
        THAWED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        HOLES_OFF.store(false, Ordering::Relaxed);
        MERGE_OFF.store(false, Ordering::Relaxed);
        g
    }

    unsafe fn written(base: usize, n: usize) -> Vec<usize> {
        let mut buf = vec![std::ptr::null_mut::<c_void>(); 4096];
        let (mut k, mut g) = (buf.len(), 0u32);
        assert_eq!(GetWriteWatch(WRITE_WATCH_FLAG_RESET, base as *const c_void, n, buf.as_mut_ptr(), &mut k, &mut g), 0);
        buf[..k].iter().map(|&p| p as usize).collect()
    }

    unsafe fn clean_now(base: usize, n: usize) -> bool {
        let mut buf = [std::ptr::null_mut::<c_void>(); 1];
        let (mut k, mut g) = (1usize, 0u32);
        GetWriteWatch(0, base as *const c_void, n, buf.as_mut_ptr(), &mut k, &mut g) == 0 && k == 0
    }

    /// A write-watched block of its own, committed read-write, aligned to `BLOCK`.
    unsafe fn watched_block() -> usize {
        let raw = VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_WRITE_WATCH | MEM_TOP_DOWN, PAGE_READWRITE) as usize;
        assert_ne!(raw, 0);
        VirtualFree(raw as *mut c_void, 0, MEM_RELEASE);
        let base = (raw + BLOCK - 1) & !(BLOCK - 1);
        let at = VirtualAlloc(base as *const c_void, BLOCK, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
        assert_eq!(at, base);
        base
    }

    fn is_cold(a: usize) -> bool {
        COLD.lock().unwrap().contains_key(&a)
    }

    unsafe fn protection(at: usize) -> u32 {
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        assert_ne!(VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)), 0);
        m.Protect
    }

    /// A block left clean goes read-only and out of the looks; a write to it faults once, is
    /// listed for the next look and seen by it, and the block is looked at again. A pinned one
    /// (a read into it) is given back and never made read-only meanwhile.
    #[test]
    fn a_cold_block_traps_its_first_write_and_the_look_sees_it() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            let ranges = [(base, BLOCK)];
            let mut dirty = Vec::new();
            let take = |a: usize, n: usize, d: &mut Vec<usize>| {
                d.extend(written(a, n));
                true
            };
            for _ in 0..COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert!(dirty.is_empty());
            assert!(is_cold(base), "clean block made read-only");
            assert_eq!(protection(base), PAGE_READONLY);
            take_thawed();
            std::ptr::write_volatile((base + 5 * 0x1000) as *mut u8, 9);
            assert!(!is_cold(base), "the write gave it back");
            assert_eq!(take_thawed(), vec![(base, base + BLOCK)], "listed for the next look");
            look(&ranges, &mut dirty, take);
            assert_eq!(dirty, vec![base + 5 * 0x1000]);
            dirty.clear();
            for _ in 0..2 * COLD_LOOKS - 1 {
                look(&ranges, &mut dirty, take);
            }
            assert!(!is_cold(base), "given back once: twice the clean looks");
            look(&ranges, &mut dirty, take);
            assert!(is_cold(base));
            hold(base + 0x8000, 0x1000);
            assert!(!is_cold(base), "a pin gives it back");
            assert_eq!(take_thawed(), vec![(base, base + BLOCK)], "a give-back without a fault is listed too");
            for _ in 0..COLD_LOOKS + 1 {
                look(&ranges, &mut dirty, take);
            }
            assert!(!is_cold(base), "pinned");
            release(base + 0x8000, 0x1000);
            changed_now(base, BLOCK);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A clean block that cannot be made read-only (here, with `XCL_WATCH_TRAP_HOLES=0`: committed
    /// read-only by the title, or with a page only reserved) is tried once, then again only after
    /// another COLD_LOOKS looks. With holes allowed, both are read-only spans with nothing to
    /// protect.
    #[test]
    fn a_block_that_cannot_be_made_read_only_waits_before_the_next_try() {
        let _serial = serial();
        HOLES_OFF.store(true, Ordering::Relaxed);
        unsafe {
            let raw = VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE | MEM_WRITE_WATCH | MEM_TOP_DOWN, PAGE_READWRITE) as usize;
            assert_ne!(raw, 0);
            let base = (raw + BLOCK - 1) & !(BLOCK - 1);
            assert_eq!(VirtualAlloc(base as *const c_void, BLOCK, MEM_COMMIT, PAGE_READONLY) as usize, base);
            let ranges = [(base, BLOCK)];
            let mut dirty = Vec::new();
            let take = |_: usize, _: usize, _: &mut Vec<usize>| true;
            let before = stat(Stat::Refused);
            for _ in 0..COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert_eq!(stat(Stat::Refused) - before, 1, "tried once it was clean for COLD_LOOKS looks");
            for _ in 1..COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert_eq!(stat(Stat::Refused) - before, 1, "not tried again at every look");
            look(&ranges, &mut dirty, take);
            assert_eq!(stat(Stat::Refused) - before, 2, "tried again after COLD_LOOKS more looks");
            assert!(!is_cold(base));
            // reserved only (a hole): never read-only either
            let hole = base + BLOCK;
            for _ in 0..COLD_LOOKS {
                look(&[(hole, BLOCK)], &mut dirty, take);
            }
            assert!(!is_cold(hole), "a span with a page reserved only is never read-only");
            HOLES_OFF.store(false, Ordering::Relaxed);
            assert_eq!(freeze_with(base, BLOCK, true), Ok(false), "kept as it is: nothing to protect");
            assert_eq!(freeze_with(hole, BLOCK, true), Ok(false), "a hole: nothing to protect");
            assert!(is_cold(base) && is_cold(hole));
            assert_eq!(protection(base), PAGE_READONLY);
            changed_now(base, 2 * BLOCK);
            assert!(!is_cold(base) && !is_cold(hole));
            assert_eq!(protection(base), PAGE_READONLY, "the title's protection left as it was");
            VirtualFree(raw as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A read-only block with 64 KiB decommitted inside it by a path that did not tell the trap:
    /// giving it back makes the pages that are left writable, and leaves the others alone.
    #[test]
    fn a_partly_decommitted_cold_block_is_given_back_where_committed() {
        let _serial = serial();
        unsafe {
            use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
            let base = watched_block();
            let ranges = [(base, BLOCK)];
            let mut dirty = Vec::new();
            let take = |a: usize, n: usize, d: &mut Vec<usize>| {
                d.extend(written(a, n));
                true
            };
            for _ in 0..COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert!(is_cold(base));
            assert_ne!(VirtualFree((base + 0x10000) as *mut c_void, 0x10000, MEM_DECOMMIT), 0);
            changed_now(base, BLOCK);
            for at in [base, base + 0x20000, base + BLOCK - 0x1000] {
                assert_eq!(protection(at), PAGE_READWRITE, "{at:#x} given back");
            }
            std::ptr::write_volatile((base + 0x20000) as *mut u8, 1);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Memory the GPU's work lands in is given back and never made read-only again.
    #[test]
    fn gpu_landings_keep_a_block_writable() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            let ranges = [(base, BLOCK)];
            let mut dirty = Vec::new();
            let take = |a: usize, n: usize, d: &mut Vec<usize>| {
                d.extend(written(a, n));
                true
            };
            for _ in 0..COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert!(is_cold(base));
            // (what `gpu_lands` does: the switch is off in tests)
            LANDS.lock().unwrap().insert(base);
            changed_now(base + 0x100, 8);
            assert!(!is_cold(base));
            for _ in 0..2 * COLD_LOOKS {
                look(&ranges, &mut dirty, take);
            }
            assert!(!is_cold(base), "never again");
            assert_eq!(protection(base), PAGE_READWRITE);
            LANDS.lock().unwrap().remove(&base);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The walk makes a clean block read-only only if nothing was written by the time it is: a
    /// write the walk did not take (it takes nothing) gives the block back at once.
    #[test]
    fn the_walk_gives_a_block_back_when_it_was_written_before_the_protection() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            let ranges = [(base, BLOCK)];
            written(base, BLOCK);
            let mut w = Walk::default();
            let mut spans = Vec::new();
            for _ in 0..COLD_LOOKS {
                w.pass();
                spans = w.range_done(&ranges, (base, BLOCK), &[(base, base + BLOCK)], &[]);
            }
            assert_eq!(spans, vec![(base, BLOCK)]);
            // written after the walk's last call over it
            std::ptr::write_volatile((base + 0x3000) as *mut u8, 1);
            let (made, undone) = w.freeze(spans.clone(), |a, n| clean_now(a, n));
            assert!(made.is_empty() && undone == vec![base] && !is_cold(base), "given back");
            assert_eq!(protection(base), PAGE_READWRITE);
            assert_eq!(written(base, BLOCK), vec![base + 0x3000], "the write is still reported");
            let (made, _) = w.freeze(spans, |a, n| clean_now(a, n));
            assert_eq!(made, vec![(base, BLOCK)]);
            assert!(is_cold(base));
            // an audit pass that finds a written page there (a change no guard told) gives it back
            for _ in 0..AUDIT_PASSES {
                if w.pass() {
                    break;
                }
            }
            w.audit(&[base + 0x7000]);
            assert!(!is_cold(base));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// The walk offering a span that is read-only already (it looks through short read-only
    /// stretches) leaves it as it is: no refusal, no protect used up, its clean count not reset.
    #[test]
    fn a_span_read_only_already_is_no_refusal() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            assert!(freeze(base, BLOCK).is_ok());
            let mut w = Walk::default();
            w.clean.insert(base, ((base, BLOCK), 7));
            let before = stat(Stat::Refused);
            assert_eq!(freeze_then(base, BLOCK, || true), Froze::AlreadyCold);
            let (made, undone) = w.freeze(vec![(base, BLOCK)], |_, _| true);
            assert!(made.is_empty() && undone.is_empty());
            assert_eq!(stat(Stat::Refused), before, "not counted");
            assert_eq!(w.clean.get(&base).map(|e| e.1), Some(7), "clean count kept");
            assert!(is_cold(base));
            // another shape over it is still refused (an overlap)
            assert_eq!(freeze_then(base, BLOCK / 2, || true), Froze::Refused);
            changed_now(base, BLOCK);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// `committing` gives back the read-only spans its range meets, and lists them for the next
    /// look; spans it does not meet stay read-only.
    #[test]
    fn committing_gives_back_the_spans_it_meets() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            assert!(freeze(base, BLOCK / 2).is_ok() && freeze(base + BLOCK / 2, BLOCK / 2).is_ok());
            take_thawed();
            committing(base + BLOCK / 2 - 0x1000, 0x1000);
            assert!(!is_cold(base) && is_cold(base + BLOCK / 2));
            assert_eq!(take_thawed(), vec![(base, base + BLOCK / 2)]);
            committing(base, BLOCK);
            assert!(!is_cold(base + BLOCK / 2));
            assert_eq!(protection(base + BLOCK - 0x1000), PAGE_READWRITE);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A write-watched block whose second 64 KiB page is reserved only (a hole), the rest
    /// committed read-write, made read-only with the hole in it.
    unsafe fn cold_block_with_a_hole() -> usize {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let base = watched_block();
        assert_ne!(VirtualFree((base + 0x10000) as *mut c_void, 0x10000, MEM_DECOMMIT), 0);
        assert_eq!(freeze_with(base, BLOCK, true), Ok(true));
        assert!(is_cold(base));
        assert_eq!(protection(base), PAGE_READONLY);
        base
    }

    /// A commit of a hole through a path that tells the trap (`committing`, kernelx's lazy pages)
    /// gives the span back and lists it for the next look, which sees the write after it.
    #[test]
    fn committing_a_hole_gives_its_span_back() {
        let _serial = serial();
        unsafe {
            let base = cold_block_with_a_hole();
            take_thawed();
            committing(base + 0x10000, 0x10000);
            assert!(!is_cold(base));
            assert_eq!(take_thawed(), vec![(base, base + BLOCK)], "listed for the next look");
            assert_eq!(protection(base), PAGE_READWRITE);
            assert_eq!(VirtualAlloc((base + 0x10000) as *const c_void, 0x10000, MEM_COMMIT, PAGE_READWRITE) as usize, base + 0x10000);
            written(base, BLOCK);
            std::ptr::write_volatile((base + 0x10010) as *mut u8, 3);
            assert_eq!(written(base, BLOCK), vec![base + 0x10000]);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A first touch of a lazy page in a hole of a read-only span: the page is committed, the
    /// span given back, and the write goes on (whichever handler sees it first).
    #[test]
    fn a_write_to_a_lazy_hole_commits_it_and_gives_the_span_back() {
        let _serial = serial();
        unsafe {
            let base = cold_block_with_a_hole();
            crate::hle::kernelx::lazy::mark(base + 0x10000);
            std::ptr::write_volatile((base + 0x10020) as *mut u8, 5);
            assert_eq!(std::ptr::read_volatile((base + 0x10020) as *const u8), 5);
            assert!(!is_cold(base));
            assert_eq!(protection(base), PAGE_READWRITE);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A write to a protected part of a span with a hole faults once, gives the span back and is
    /// seen by the next look.
    #[test]
    fn a_write_to_a_protected_part_beside_a_hole_is_seen() {
        let _serial = serial();
        unsafe {
            let base = cold_block_with_a_hole();
            written(base, BLOCK);
            let faults = stat(Stat::Faults);
            std::ptr::write_volatile((base + 0x30000) as *mut u8, 1);
            assert_eq!(stat(Stat::Faults) - faults, 1);
            assert!(!is_cold(base));
            assert_eq!(written(base, BLOCK), vec![base + 0x30000]);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A hole committed by a path that did not tell the trap is found by a recheck and its span
    /// given back; the write made meanwhile is still reported.
    #[test]
    fn a_recheck_finds_a_hole_committed_behind_the_trap() {
        let _serial = serial();
        unsafe {
            let base = cold_block_with_a_hole();
            recheck();
            assert!(is_cold(base), "nothing changed");
            written(base, BLOCK);
            assert_eq!(VirtualAlloc((base + 0x10000) as *const c_void, 0x10000, MEM_COMMIT, PAGE_READWRITE) as usize, base + 0x10000);
            std::ptr::write_volatile((base + 0x10000) as *mut u8, 1);
            let found = stat(Stat::RecheckFound);
            take_thawed();
            // (round robin: one round over all spans at most)
            for _ in 0..2 {
                recheck();
            }
            assert_eq!(stat(Stat::RecheckFound) - found, 1);
            assert!(!is_cold(base));
            assert_eq!(take_thawed(), vec![(base, base + BLOCK)]);
            assert_eq!(written(base, BLOCK), vec![base + 0x10000]);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// Spans that left the watched ranges are given back.
    #[test]
    fn prune_gives_back_spans_outside_the_ranges() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            assert!(freeze(base, BLOCK).is_ok());
            prune(&[(base, BLOCK)]);
            assert!(is_cold(base), "still watched");
            prune(&[(base, BLOCK / 2)]);
            assert!(!is_cold(base));
            assert_eq!(protection(base + BLOCK - 0x1000), PAGE_READWRITE);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A pending read whose OVERLAPPED is used for the next read is over: it is let go then. One
    /// still pending stays pinned until its OVERLAPPED says done.
    #[test]
    fn an_overlapped_used_again_retires_its_earlier_read() {
        let _serial = serial();
        let pinned = |a: usize| PINS.lock().unwrap().contains_key(&(a & !(BLOCK - 1)));
        let pending = || PENDING.lock().unwrap().len();
        unsafe {
            let mem = VirtualAlloc(std::ptr::null(), 4 * BLOCK, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert_ne!(mem, 0);
            let base = (mem + BLOCK - 1) & !(BLOCK - 1);
            let (first, second, ov) = (base + 0x3000, base + BLOCK + 0x5000, base + 2 * BLOCK);
            let start = |buf: usize| {
                retire_reused(ov);
                hold(buf, 0x2000);
                hold(ov, OVERLAPPED_LEN);
                *(ov as *mut usize) = STATUS_PENDING;
                PENDING.lock().unwrap().push(Read { ov, spans: vec![(buf, 0x2000)], since: Instant::now() });
            };
            start(first);
            retire_reads();
            assert!(pinned(first) && pending() == 1, "a pending read stays pinned");
            retire_reused(ov);
            assert!(pinned(first) && pending() == 1, "used again while it says pending: kept");
            *(ov as *mut usize) = 0;
            start(second);
            assert!(!pinned(first) && pinned(second) && pending() == 1, "the first read is let go at the second's start");
            *(ov as *mut usize) = 0;
            retire_reads();
            assert!(!pinned(second) && !pinned(ov) && pending() == 0);
            VirtualFree(mem as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A block kept writable for the GPU's landings counts no clean looks and is never a candidate;
    /// its neighbour goes on as before.
    #[test]
    fn blocks_kept_for_gpu_landings_count_no_clean_looks() {
        let b = 0x4000_0000usize;
        let ranges = [(b, 2 * BLOCK)];
        let (next, out) = counted(&BTreeMap::new(), &ranges, &ranges, &BTreeSet::new(), 1, &BTreeMap::new(), &BTreeSet::from([b + BLOCK]));
        assert_eq!(out, vec![(b, BLOCK)]);
        assert!(next.contains_key(&b) && !next.contains_key(&(b + BLOCK)));
    }

    /// The stretch `cut` leaves out is a call's cost over a MiB's, fitted through calls of
    /// different sizes, from `CUT` to `CUT_MOST`; calls of one size, or a slope at or under 0,
    /// measure nothing.
    #[test]
    fn the_cut_is_a_calls_cost_over_a_mibs() {
        let mut f = Fit::default();
        for i in 0..64 {
            let x = (i % 16) as f64 * 4.0;
            f.add(x, 88.0 + 1.25 * x);
        }
        let (per_call, per_mib) = f.line().unwrap();
        assert!((per_call - 88.0).abs() < 1e-6 && (per_mib - 1.25).abs() < 1e-9, "{per_call} {per_mib}");
        assert_eq!(cut_from(per_call, per_mib), 70 << 20);
        assert_eq!(cut_from(3.0, 1.2), CUT, "a quiet machine: the least");
        assert_eq!(cut_from(350.0, 0.5), CUT_MOST, "the most");
        let mut same = Fit::default();
        for _ in 0..64 {
            same.add(2.0, 90.0);
        }
        assert_eq!(same.line(), None, "one size");
        let mut down = Fit::default();
        for i in 0..64 {
            let x = (i % 16) as f64 * 4.0;
            down.add(x, 200.0 - x);
        }
        assert_eq!(down.line(), None, "a slope under 0");
    }

    /// A span around a read-only span narrower than itself is made read-only whole: the one inside
    /// is not given back to the looks, and a write there faults once and gives the whole span
    /// back. With `XCL_WATCH_TRAP_MERGE=0` it is refused as an overlap, as before.
    #[test]
    fn a_span_around_read_only_spans_is_made_read_only_whole() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            let inner = base + 0x40000;
            assert_eq!(freeze(inner, 0x40000), Ok(true));
            take_thawed();
            MERGE_OFF.store(true, Ordering::Relaxed);
            assert_eq!(freeze_then(base, BLOCK, || true), Froze::Refused, "an overlap, as before");
            MERGE_OFF.store(false, Ordering::Relaxed);
            let merged = stat(Stat::Merged);
            written(base, BLOCK);
            assert_eq!(freeze_then(base, BLOCK, || true), Froze::Made);
            assert_eq!(stat(Stat::Merged) - merged, 1);
            assert!(is_cold(base) && !is_cold(inner));
            assert_eq!(COLD.lock().unwrap()[&base].end, base + BLOCK);
            assert!(take_thawed().is_empty(), "the span inside is not listed for the looks");
            for at in [base, inner, inner + 0x3F000, base + BLOCK - 0x1000] {
                assert_eq!(protection(at), PAGE_READONLY, "{at:#x}");
            }
            let faults = stat(Stat::Faults);
            std::ptr::write_volatile((inner + 0x1000) as *mut u8, 1);
            assert_eq!(stat(Stat::Faults) - faults, 1);
            assert!(!is_cold(base));
            assert_eq!(take_thawed(), vec![(base, base + BLOCK)]);
            assert_eq!(written(base, BLOCK), vec![inner + 0x1000]);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A span around a read-only span that is refused after all (here a page the title made
    /// read-only, without holes) gives the span inside its protection back and lists it for the
    /// next look.
    #[test]
    fn a_merge_refused_gives_the_spans_inside_back() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            let theirs = base + BLOCK - 0x10000;
            assert!(protect_raw(theirs, 0x10000, PAGE_READONLY));
            let inner = base + 0x40000;
            assert_eq!(freeze_with(inner, 0x40000, false), Ok(true));
            take_thawed();
            assert_eq!(freeze_with(base, BLOCK, false), Err((Refusal::NotReadWrite, theirs)));
            assert!(!is_cold(inner) && !is_cold(base));
            assert_eq!(protection(inner), PAGE_READWRITE);
            assert_eq!(take_thawed(), vec![(inner, inner + 0x40000)], "listed for the next look");
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A candidate from the start of a narrower read-only span is worth making read-only (the two
    /// become one); with `XCL_WATCH_TRAP_MERGE=0` it is read-only already there, as before.
    #[test]
    fn a_candidate_around_a_read_only_span_is_worth_it() {
        let _serial = serial();
        unsafe {
            let base = watched_block();
            assert_eq!(freeze(base, BLOCK / 2), Ok(true));
            assert_eq!(worth(&[(base, BLOCK)], vec![(base, BLOCK)]), vec![(base, BLOCK)]);
            MERGE_OFF.store(true, Ordering::Relaxed);
            assert!(worth(&[(base, BLOCK)], vec![(base, BLOCK)]).is_empty());
            MERGE_OFF.store(false, Ordering::Relaxed);
            changed_now(base, BLOCK);
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A span a recheck asked about and found writable counts as a miss only when it is still
    /// read-only as it was asked about: one given back meanwhile by a path that told the trap, or
    /// made read-only again since, is not given back or counted (`XCL_WATCH_RECHECK_SAME=0`: it
    /// is, as before).
    #[test]
    fn a_recheck_counts_only_spans_still_as_it_asked() {
        let _serial = serial();
        unsafe {
            let base = cold_block_with_a_hole();
            RECHECK_AT.store(0, Ordering::Relaxed);
            let asked: Vec<Piece> = recheck_pieces(usize::MAX).into_iter().filter(|p| p.s == base).collect();
            assert_eq!(asked.len(), 1);
            // given back by a guard or a first touch, then committed, before the recheck took `COLD`
            committing(base + 0x10000, 0x10000);
            assert_eq!(VirtualAlloc((base + 0x10000) as *const c_void, 0x10000, MEM_COMMIT, PAGE_READWRITE) as usize, base + 0x10000);
            assert!(writable_now(asked[0].at, asked[0].len));
            assert_eq!(recheck_give_back(&asked, true), (vec![], 1), "given back meanwhile: no miss");
            // made read-only again since (the committed hole is a protected part now)
            assert_eq!(freeze_with(base, BLOCK, true), Ok(true));
            assert_eq!(recheck_give_back(&asked, true), (vec![], 1), "made again: no miss");
            assert!(is_cold(base), "the span made since is left as it is");
            assert_eq!(recheck_give_back(&asked, false), (vec![base], 0), "as before");
            assert!(!is_cold(base));
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A recheck out of time asks about one piece at least and leaves the rest to the walk's next
    /// pass, which gives back the span it finds.
    #[test]
    fn a_recheck_out_of_time_leaves_the_rest_to_the_walk() {
        let _serial = serial();
        unsafe {
            let (one, two) = (cold_block_with_a_hole(), cold_block_with_a_hole());
            let (lo, hi) = (one.min(two), one.max(two));
            for b in [lo, hi] {
                assert_eq!(VirtualAlloc((b + 0x10000) as *const c_void, 0x10000, MEM_COMMIT, PAGE_READWRITE) as usize, b + 0x10000);
            }
            RECHECK_AT.store(lo, Ordering::Relaxed);
            RECHECK_LEFT.store(false, Ordering::Relaxed);
            let (left, found) = (stat(Stat::RecheckLeft), stat(Stat::RecheckFound));
            recheck_until(Some(Instant::now()));
            assert_eq!(stat(Stat::RecheckLeft) - left, 1);
            assert!(!is_cold(lo) && is_cold(hi), "the first piece only");
            assert!(RECHECK_LEFT.load(Ordering::Relaxed));
            Walk::default().pass();
            assert!(!is_cold(hi), "the walk went on with it");
            assert!(!RECHECK_LEFT.load(Ordering::Relaxed));
            assert_eq!(stat(Stat::RecheckFound) - found, 2);
            for b in [lo, hi] {
                VirtualFree(b as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}

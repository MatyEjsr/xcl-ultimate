//! `XCL_MEM_TRACE`: where the process's commit and video memory go, from a thread of its own every
//! 10 s. A retail title's world grew the commit by about 1 GB a minute (write-combined video memory
//! spilled to system memory, XCL's sparse windows, the driver's arenas) while the card's own memory
//! stayed at its budget and the non-local part grew, and the activity sampler's owners did not say
//! which. The trace reads only counters and asks Windows: it waits for no XCL lock (two leaf maps
//! are only tried) and never builds a `memory_report::snapshot`.
//!
//! On with `XCL_MEM_TRACE=1` or `XCL_ACTIVITY`, off with `XCL_MEM_TRACE=0`; off, the only cost is
//! the `enabled` check where an upload buffer, a sparse block, a title heap or committed resource
//! or a pipeline is made, and a relaxed load at a pipeline's use.

use std::sync::atomic::{AtomicU64, Ordering};

const PERIOD: std::time::Duration = std::time::Duration::from_secs(10);

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wanted(std::env::var("XCL_MEM_TRACE").ok().as_deref(), std::env::var_os("XCL_ACTIVITY").is_some()))
}

/// `XCL_MEM_TRACE=1` on, `0` off, anything else (or unset): on with `XCL_ACTIVITY`.
fn wanted(trace: Option<&str>, activity: bool) -> bool {
    match trace.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => activity,
    }
}

/// Start the trace's thread (when `enabled`).
pub fn start() {
    if !enabled() {
        return;
    }
    let spawned = std::thread::Builder::new().name("xcl-mem-trace".into()).spawn(|| {
        let (mut last, mut last_owners, mut last_ram): (Option<Sample>, Option<Owners>, Option<Ram>) = (None, None, None);
        let mut trim = HeapTrim::default();
        let mut census = super::mem_census::Census::default();
        loop {
            std::thread::sleep(PERIOD);
            let (now, owners, ram) = (sample(), owners(), ram());
            for line in now.lines(last.as_ref()).into_iter().chain(owners.lines(last_owners.as_ref())).chain(ram.lines(last_ram.as_ref())) {
                crate::xlog_info!("{line}");
            }
            if let Some((_, allocated, committed, _, _)) = owners.heaps {
                trim.tick(allocated, committed);
            }
            if let Some(line) = census.tick() {
                crate::xlog_info!("{line}");
            }
            (last, last_owners, last_ram) = (Some(now), Some(owners), Some(ram));
        }
    });
    match spawned {
        Ok(_) => {
            crate::xlog_info!("memory trace: every {} s (XCL_MEM_TRACE=0 turns it off)", PERIOD.as_secs());
            super::mem_census::log_switch();
        }
        Err(e) => crate::xlog_warn!("memory trace: could not start its thread: {e}"),
    }
}

// ---------------------------------------------------------------------------------------
// texture upload buffers
// ---------------------------------------------------------------------------------------

/// texture upload buffers [made, released], and their bytes [made, released]
static UPLOADS: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Whether the `n`th event (from 1) of a kind is logged: the first 256, then at powers of two.
fn logged_at(n: u64) -> bool {
    n <= 256 || n.is_power_of_two()
}

/// A texture upload buffer of `bytes` mapped at `at` was made (`made`) or released: counted, and
/// logged at a bounded rate with the running totals, so the write-combined regions a sampler of the
/// process's address space sees can be matched to them by address.
pub(super) fn upload_buffer(made: bool, at: usize, bytes: u64) {
    if !enabled() {
        return;
    }
    super::mem_census::mapped(at, usize::try_from(bytes).unwrap_or(usize::MAX), made);
    let k = if made { 0 } else { 1 };
    let n = UPLOADS[k].fetch_add(1, Ordering::Relaxed) + 1;
    UPLOADS[k + 2].fetch_add(bytes, Ordering::Relaxed);
    if !logged_at(n) {
        return;
    }
    let (alive, free) = super::texture_upload::staging_bytes();
    crate::xlog_info!(
        "memory trace: texture upload buffer {} at {at:#x}, {} KB (the {n}th {}; {} MB of upload buffers alive, {} MB of them free, {} MB in flight)",
        if made { "made" } else { "released" },
        bytes >> 10,
        if made { "made" } else { "released" },
        alive >> 20,
        free >> 20,
        super::title_textures::upload_in_flight_bytes() >> 20
    );
}

/// the heap types of `title_memory` (an unknown one is the console's)
const HEAP_TYPES: [&str; 6] = ["console type", "DEFAULT", "UPLOAD", "READBACK", "CUSTOM", "GPU_UPLOAD"];
/// heaps and committed resources the title made: [heaps, committed resources] x `HEAP_TYPES` x
/// [bytes, count]
static TITLE: [AtomicU64; 24] = [const { AtomicU64::new(0) }; 24];

/// The title made a heap (or a committed resource, `committed`) of `bytes` of D3D12 heap type
/// `heap_type`. (Counted as made: their releases are not seen.)
pub(super) fn title_memory(committed: bool, heap_type: i32, bytes: u64) {
    let k = title_slot(committed, heap_type);
    TITLE[k].fetch_add(bytes, Ordering::Relaxed);
    TITLE[k + 1].fetch_add(1, Ordering::Relaxed);
}

/// Where in `TITLE` the bytes of a heap (or committed resource) of `heap_type` are, their count next.
fn title_slot(committed: bool, heap_type: i32) -> usize {
    let ty = if (1..=5).contains(&heap_type) { heap_type as usize } else { 0 };
    (usize::from(committed) * HEAP_TYPES.len() + ty) * 2
}

/// What holds the memory, by owner, for the trace's further lines.
#[derive(Clone, Debug, Default, PartialEq)]
struct Owners {
    title: [u64; 24],
    /// bytes of the sparse windows' blocks by `sparse::OWNER_NAMES`
    sparse: [u64; 8],
    /// the title's physical pages: live, away from home (None: not known now), freed while mapped
    pages: (usize, Option<usize>, usize),
    /// `kernelx::pagelog` events so far by kind
    page_events: Vec<(&'static str, u64)>,
    /// `sent` hash boxes and the bytes of one, boxes dropped cold so far, pages stale now
    sent: (u64, usize, u64, u64),
    /// pipelines built by what built them, and of those built ahead the ones unused
    built: ([u64; 4], [u64; 3]),
    /// the process's heaps: (heaps, allocated, committed, reserved bytes, the largest committed)
    heaps: Option<(usize, u64, u64, u64, u64)>,
}

fn owners() -> Owners {
    let mut title = [0; 24];
    for (k, t) in title.iter_mut().enumerate() {
        *t = TITLE[k].load(Ordering::Relaxed);
    }
    Owners {
        title,
        sparse: super::sparse::owned_bytes(),
        pages: crate::hle::kernelx::physical_pages(),
        page_events: crate::hle::kernelx::pagelog::count_list(),
        sent: super::sparse::sent_boxes(),
        built: super::pso_async::built_by_origin(),
        heaps: process_heaps(),
    }
}

impl Owners {
    fn lines(&self, last: Option<&Owners>) -> Vec<String> {
        let mb = |b: u64| b / MB;
        let sparse: Vec<String> = super::sparse::OWNER_NAMES.iter().zip(self.sparse).enumerate().map(|(k, (name, b))| match last {
            Some(l) if l.sparse[k] != b => format!("{name} {} ({})", mb(b), delta(b, l.sparse[k])),
            _ => format!("{name} {}", mb(b)),
        }).collect();
        let page = crate::hle::kernelx::PHYS_PAGE_SIZE as u64;
        let (live, away, freed) = (self.pages.0 as u64, self.pages.1, self.pages.2 as u64);
        let away = away.map_or("? away from home, ? at home".to_string(), |a| format!("{a} away from home, {} at home", live.saturating_sub(a as u64)));
        let mut lines = vec![format!(
            "memory trace: sparse blocks by owner (MB, change in 10 s): {}; sent hashes {} boxes ({} MB), {} dropped cold, {} stale pages (XCL_SENT_HASH_AGE_S=0: kept); title physical pages {live} live ({} MB), {away}, {freed} freed while mapped and kept ({} MB)",
            sparse.join(", "),
            self.sent.0,
            mb(self.sent.0.saturating_mul(self.sent.1 as u64)),
            self.sent.2,
            self.sent.3,
            mb(live * page),
            mb(freed * page)
        )];
        let title = |committed: bool| -> String {
            let made: Vec<String> = HEAP_TYPES.iter().enumerate().filter_map(|(ty, name)| {
                let k = title_slot(committed, ty as i32);
                (self.title[k + 1] != 0).then(|| format!("{name} {} MB ({})", mb(self.title[k]), self.title[k + 1]))
            }).collect();
            if made.is_empty() { "none".to_string() } else { made.join(", ") }
        };
        let (built, unused) = self.built;
        let heaps = self.heaps.map_or("unknown".to_string(), |(n, allocated, committed, reserved, largest)| {
            format!("{n} heaps, {} MB allocated, {} MB committed (the largest {} MB), {} MB reserved", mb(allocated), mb(committed), mb(largest), mb(reserved))
        });
        lines.push(format!(
            "memory trace: title heaps made: {}; title committed resources made: {}; pipelines built: {} by the preload of earlier runs' ({} unused), {} by the backlog ahead ({} unused), {} by other workers before their use ({} unused), {} at or after their first use; process heaps: {heaps}",
            title(false), title(true), built[0], unused[0], built[1], unused[1], built[2], unused[2], built[3]
        ));
        // (an empty list: the counts were busy, nothing to compare with)
        if let Some(l) = last.filter(|l| !l.page_events.is_empty()) {
            let events: Vec<String> = self.page_events.iter().filter_map(|&(what, n)| {
                let then = l.page_events.iter().find(|e| e.0 == what).map_or(0, |e| e.1);
                (n > then).then(|| format!("{} {what}", n - then))
            }).collect();
            if !events.is_empty() {
                lines.push(format!("memory trace: page events in 10 s: {}", events.join(", ")));
            }
        }
        lines
    }
}

/// Each of the process's heaps: (handle, allocated, committed bytes).
fn heap_list() -> Vec<(usize, u64, u64)> {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HeapSummary, HEAP_SUMMARY};
    unsafe {
        let n = GetProcessHeaps(0, std::ptr::null_mut()) as usize;
        let mut heaps = vec![std::ptr::null_mut(); n + 16];
        let got = (GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) as usize).min(heaps.len());
        heaps[..got]
            .iter()
            .filter_map(|&h| {
                let mut s: HEAP_SUMMARY = std::mem::zeroed();
                s.cb = std::mem::size_of::<HEAP_SUMMARY>() as u32;
                (HeapSummary(h, 0, &mut s) != 0).then(|| (h as usize, s.cbAllocated as u64, s.cbCommitted as u64))
            })
            .collect()
    }
}

/// `heap_list`, taken at most every `PERIOD` (the activity sampler's owner line asks every 2 s;
/// a leaf lock, held over `HeapSummary` only).
pub(super) fn recent_heaps() -> Vec<(usize, u64, u64)> {
    static RECENT: std::sync::Mutex<Option<(std::time::Instant, Vec<(usize, u64, u64)>)>> = std::sync::Mutex::new(None);
    let mut g = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_ref() {
        Some((at, heaps)) if at.elapsed() < PERIOD => heaps.clone(),
        _ => {
            let heaps = heap_list();
            *g = Some((std::time::Instant::now(), heaps.clone()));
            heaps
        }
    }
}

/// `XCL_HEAP_TRIM=0`: the process's heaps keep what they committed and freed, as before.
/// Otherwise, every `HEAP_TRIM_EVERY` on the trace's thread, while the heaps hold more than
/// `HEAP_TRIM_SLACK` committed beyond what is allocated, Windows is asked to give back their free
/// pages (`HeapOptimizeResources` over every heap of the process): the own10 run ended with
/// 2,438 MB committed for 1,957 MB allocated, the largest heap 2,104 MB. Not while driver builds
/// run (they allocate from the heaps), unless they kept it waiting `HEAP_TRIM_WAIT` ticks.
fn heap_trim_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_HEAP_TRIM").map_or(true, |v| v.trim() != "0");
        let slack = match heap_trim_slack_mb() {
            0 => "over 512 MB of them (XCL_HEAP_TRIM_SLACK_MB=0)".to_string(),
            n => format!("over {n} MB of them or a tenth of what they commit (at least 64 MB), whichever is less (XCL_HEAP_TRIM_SLACK_MB=0: over 512 MB)"),
        };
        crate::xlog_info!(
            "memory trace: XCL_HEAP_TRIM={} – {}",
            u8::from(on),
            if on { format!("the process's heaps give back their free pages every 30 s while they hold {slack} (0: off)") } else { "the process's heaps keep their free pages".to_string() }
        );
        on
    })
}

const HEAP_TRIM_EVERY: u32 = 3;
/// the slack a trim waits for with `XCL_HEAP_TRIM_SLACK_MB=0`
const HEAP_TRIM_SLACK: u64 = 512 * MB;

/// `XCL_HEAP_TRIM_SLACK_MB` (256; 0: a fixed `HEAP_TRIM_SLACK`, as before): the own11 run's heaps
/// held 268 MB they did not use, never enough for a trim at 512 MB.
fn heap_trim_slack_mb() -> u64 {
    static SLACK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SLACK.get_or_init(|| parse_slack_mb(std::env::var("XCL_HEAP_TRIM_SLACK_MB").ok().as_deref()))
}

/// A value of `XCL_HEAP_TRIM_SLACK_MB` (unset or not a number: 256).
fn parse_slack_mb(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse().ok()).unwrap_or(256)
}

/// The free bytes the heaps hold beyond which a trim is due, for `committed` bytes committed and
/// `slack_mb` (`heap_trim_slack_mb`): the lesser of `slack_mb` and a tenth of `committed`, but not
/// under `HEAP_TRIM_LEAST` (small heaps early in a run would give back and commit again every
/// 30 s); with `slack_mb` 0, `HEAP_TRIM_SLACK`.
fn heap_trim_slack(committed: u64, slack_mb: u64) -> u64 {
    match slack_mb {
        0 => HEAP_TRIM_SLACK,
        n => n.saturating_mul(MB).min((committed / 10).max(HEAP_TRIM_LEAST)),
    }
}

/// the least slack a trim waits for (`heap_trim_slack`)
const HEAP_TRIM_LEAST: u64 = 64 * MB;
/// due ticks a trim waits for driver builds at most
const HEAP_TRIM_WAIT: u32 = 4;
/// the heaps' trims: [trims, bytes given back]
static HEAP_TRIMS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// When the process's heaps are trimmed (on the trace's thread, a tick every `PERIOD`).
#[derive(Default)]
struct HeapTrim {
    ticks: u32,
    /// due ticks put off for driver builds
    waited: u32,
}

impl HeapTrim {
    fn tick(&mut self, allocated: u64, committed: u64) {
        self.ticks += 1;
        if self.ticks % HEAP_TRIM_EVERY != 0 || !heap_trim_on() {
            return;
        }
        let building = super::real::driver_build_counts().0 > 0;
        let slack = heap_trim_slack(committed, heap_trim_slack_mb());
        if !heap_trim_due(allocated, committed, slack, building, self.waited) {
            self.waited = if committed.saturating_sub(allocated) > slack { self.waited + 1 } else { 0 };
            return;
        }
        self.waited = 0;
        let before: u64 = heap_list().iter().map(|h| h.2).sum();
        if !optimize_heaps() {
            return;
        }
        let after: u64 = heap_list().iter().map(|h| h.2).sum();
        HEAP_TRIMS[0].fetch_add(1, Ordering::Relaxed);
        HEAP_TRIMS[1].fetch_add(before.saturating_sub(after), Ordering::Relaxed);
    }
}

/// Whether the heaps are trimmed now: more than `slack` (`heap_trim_slack`) committed beyond what
/// is allocated, and no driver build running (`building`) unless the trim waited `HEAP_TRIM_WAIT`
/// due ticks for them already (`waited`).
fn heap_trim_due(allocated: u64, committed: u64, slack: u64, building: bool, waited: u32) -> bool {
    committed.saturating_sub(allocated) > slack && (!building || waited >= HEAP_TRIM_WAIT)
}

/// `HeapSetInformation(NULL, HeapOptimizeResources)`: every heap of the process gives back its
/// free pages. False if Windows refuses.
fn optimize_heaps() -> bool {
    use windows_sys::Win32::System::Memory::{HeapOptimizeResources, HeapSetInformation};
    /// `HEAP_OPTIMIZE_RESOURCES_INFORMATION`
    #[repr(C)]
    struct Optimize {
        version: u32,
        flags: u32,
    }
    let info = Optimize { version: 1, flags: 0 };
    unsafe { HeapSetInformation(std::ptr::null_mut(), HeapOptimizeResources, &info as *const Optimize as *const _, std::mem::size_of::<Optimize>()) != 0 }
}

/// `HeapSummary` over all of the process's heaps (the C runtime's, the driver's, DXC's).
fn process_heaps() -> Option<(usize, u64, u64, u64, u64)> {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HeapSummary, HEAP_SUMMARY};
    unsafe {
        let n = GetProcessHeaps(0, std::ptr::null_mut()) as usize;
        let mut heaps = vec![std::ptr::null_mut(); n + 16];
        let got = (GetProcessHeaps(heaps.len() as u32, heaps.as_mut_ptr()) as usize).min(heaps.len());
        if got == 0 {
            return None;
        }
        let mut sum = (got, 0u64, 0u64, 0u64, 0u64);
        for &h in &heaps[..got] {
            let mut s: HEAP_SUMMARY = std::mem::zeroed();
            s.cb = std::mem::size_of::<HEAP_SUMMARY>() as u32;
            if HeapSummary(h, 0, &mut s) != 0 {
                sum.1 += s.cbAllocated as u64;
                sum.2 += s.cbCommitted as u64;
                sum.3 += s.cbReserved as u64;
                sum.4 = sum.4.max(s.cbCommitted as u64);
            }
        }
        Some(sum)
    }
}

// ---------------------------------------------------------------------------------------
// the process's RAM
// ---------------------------------------------------------------------------------------

/// The process's RAM: its working set and what XCL takes out of it or keeps in it.
#[derive(Clone, Debug, Default, PartialEq)]
struct Ram {
    /// the working set and its peak
    working_set: Option<(u64, u64)>,
    /// uploaded texture memory taken out of the working set (`title_textures::trimmed_stats`):
    /// bytes, ranges, ranges left in it, uploads waiting for the GPU
    trimmed: (u64, u64, u64, usize),
    /// the ranges left in it so far by reason (`title_textures::TRIM_LEFT_NAMES`)
    left_why: [u64; 7],
    /// addresses a physical page was freed at while mapped that are still committed
    /// (`kernelx::physical_pages_kept`)
    kept: usize,
    /// the process's heaps with the most committed: (handle, allocated, committed bytes)
    heaps: Vec<(usize, u64, u64)>,
    /// the heaps named by owner: the title's XMemAlloc heap (`kernelx::xmem_heap_bytes`) and the
    /// DXC compilers' (`dxc::heaps`)
    xmem_heap: Option<usize>,
    dxc_heaps: Vec<usize>,
    /// the heaps' trims (`HeapTrim`): trims, bytes they gave back
    heap_trims: (u64, u64),
    /// `TitleMemoryStatus` answered: calls, the last `avail`, the least (u64::MAX: none)
    status: (u64, u64, u64),
}

/// the heaps `Ram::heaps` names
const HEAPS_NAMED: usize = 6;

fn ram() -> Ram {
    let mut heaps = heap_list();
    heaps.sort_unstable_by_key(|h| std::cmp::Reverse(h.2));
    heaps.truncate(HEAPS_NAMED);
    Ram {
        working_set: working_set(),
        trimmed: super::title_textures::trimmed_stats(),
        left_why: super::title_textures::trim_left(),
        kept: crate::hle::kernelx::physical_pages_kept(),
        heaps,
        xmem_heap: crate::hle::kernelx::xmem_heap_bytes().0,
        dxc_heaps: crate::gpu::recomp::dxc::heaps(),
        heap_trims: (HEAP_TRIMS[0].load(Ordering::Relaxed), HEAP_TRIMS[1].load(Ordering::Relaxed)),
        status: crate::hle::kernelx::title_memory_status_calls(),
    }
}

impl Ram {
    /// The RAM line, and the heaps' line when they are known.
    fn lines(&self, last: Option<&Ram>) -> Vec<String> {
        let mut lines = vec![self.line(last)];
        if !self.heaps.is_empty() {
            let mb = |b: u64| b / MB;
            let owner = |h: usize| if Some(h) == self.xmem_heap { " (title XMemAlloc)" } else if self.dxc_heaps.contains(&h) { " (DXC)" } else { "" };
            let heaps: Vec<String> = self.heaps.iter().map(|&(h, allocated, committed)| format!("{h:#x}{} {}/{}", owner(h), mb(allocated), mb(committed))).collect();
            lines.push(format!(
                "memory trace: process heaps with the most committed (MB allocated/committed): {}; {} trims gave back {} MB (XCL_HEAP_TRIM=0: none)",
                heaps.join(", "),
                self.heap_trims.0,
                mb(self.heap_trims.1)
            ));
        }
        lines
    }

    fn line(&self, last: Option<&Ram>) -> String {
        let mb = |b: u64| b / MB;
        let ws = self.working_set.map_or("working set unknown".to_string(), |(ws, peak)| format!("working set {} MB, peak {} MB", mb(ws), mb(peak)));
        let (bytes, ranges, left, waiting) = self.trimmed;
        let why: Vec<String> = super::title_textures::TRIM_LEFT_NAMES.iter().zip(self.left_why).filter(|w| w.1 != 0).map(|(name, n)| format!("{name} {n}")).collect();
        let why = if why.is_empty() { String::new() } else { format!(" ({})", why.join(", ")) };
        let trimmed_since = last.map_or(String::new(), |l| format!(" ({} MB in 10 s)", delta(bytes, l.trimmed.0)));
        let kept = self.kept as u64 * crate::hle::kernelx::PHYS_PAGE_SIZE as u64;
        let (calls, avail, least) = self.status;
        let status = match calls {
            0 => "never asked".to_string(),
            _ => format!(
                "{calls} calls{}, avail {} MB last, {} MB least",
                last.map_or(String::new(), |l| format!(" ({} in 10 s)", calls.saturating_sub(l.status.0))),
                mb(avail),
                mb(least)
            ),
        };
        format!(
            "memory trace: RAM: {ws}; uploaded texture memory taken out of the working set {} MB{trimmed_since} in {ranges} ranges, {left} left in it{why}, {waiting} uploads waiting (XCL_TRIM_UPLOADED=0: none; XCL_TRIM_UPLOADED_PAGES=0: not the pages of paged textures); addresses of pages freed while mapped still committed {} ({} MB); TitleMemoryStatus {status}",
            mb(bytes),
            self.kept,
            mb(kept)
        )
    }
}

fn working_set() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
        (K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c, c.cb) != 0).then(|| (b(c.WorkingSetSize), b(c.PeakWorkingSetSize)))
    }
}

// ---------------------------------------------------------------------------------------
// the sample
// ---------------------------------------------------------------------------------------

/// The job object's memory: its limits (0: none) and what it has committed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct JobMemory {
    process_limit: u64,
    job_limit: u64,
    /// None: the system does not say (before Windows 10)
    commit: Option<u64>,
    peak: u64,
}

/// What XCL keeps in system memory the GPU reads or writes (non-local when the driver puts it
/// there), in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct NonLocal {
    /// texture upload buffers alive, those of them free, those the GPU has not read yet
    staging: u64,
    staging_free: u64,
    staging_in_flight: u64,
    /// upload buffers made and released so far
    made: u64,
    released: u64,
    /// the sparse windows' readback buffers (up to 32 pooled), and how many
    readback: u64,
    readbacks: u64,
    /// the sparse windows' upload ring, its readback buffer and its zero buffer
    sparse_staging: u64,
    /// the coherent window remade as driver heaps (`uma_driver`)
    uma_heaps: u64,
    /// the coherent window (commit)
    uma_window: u64,
    /// the title's GPU heaps the coherent window had no room for, alive: in windows of their own
    /// (`XCL_COHERENT_HEAP_WINDOWS`) and in plain memory, which the GPU does not see
    title_heaps: (u64, u64),
    /// spare buffers for reads of the title's memory (`title_textures::read_buffers`): bytes, reads
    /// that took one, reads that made one
    read_spares: (u64, u64, u64),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample {
    /// the process's commit and its peak
    commit: Option<(u64, u64)>,
    job: Option<JobMemory>,
    /// (local, non-local, local budget)
    video: Option<(u64, u64, u64)>,
    /// the system's commit and its limit
    system: (u64, u64),
    non_local: NonLocal,
}

fn sample() -> Sample {
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let (staging, staging_free) = super::texture_upload::staging_bytes();
    let (readback, readbacks) = super::sparse::readback_buffer_bytes();
    let non_local = NonLocal {
        staging,
        staging_free,
        staging_in_flight: super::title_textures::upload_in_flight_bytes(),
        made: UPLOADS[0].load(Ordering::Relaxed),
        released: UPLOADS[1].load(Ordering::Relaxed),
        readback,
        readbacks,
        sparse_staging: super::sparse::staging_buffer_bytes(),
        uma_heaps: super::uma_driver::heap_bytes(),
        // (the heaps' own windows, `XCL_COHERENT_HEAP_WINDOWS`, are `title_heaps`)
        uma_window: crate::gpu::uma::existing().map_or(0, |u| b(u.coherent_size())),
        title_heaps: (b(crate::hle::kernelx::own_window_heap_bytes()), b(crate::hle::kernelx::plain_gpu_heap_bytes())),
        read_spares: super::title_textures::read_buffers::stats(),
    };
    Sample {
        commit: process_commit(),
        job: job_memory(),
        video: super::real::video_memory(),
        system: crate::host::system_commit(),
        non_local,
    }
}

const MB: u64 = 1 << 20;

/// `now - then` in MB, with its sign.
fn delta(now: u64, then: u64) -> String {
    format!("{:+}", (i128::from(now) - i128::from(then)) / i128::from(MB))
}

impl Sample {
    /// The trace's lines, with what changed since `last` (None: the first).
    fn lines(&self, last: Option<&Sample>) -> Vec<String> {
        let mb = |b: u64| b / MB;
        let since = |now: u64, then: Option<u64>| then.map_or(String::new(), |then| format!(" ({} MB in 10 s)", delta(now, then)));
        let mut memory = match self.commit {
            Some((commit, peak)) => format!("process commit {} MB{}, peak {} MB", mb(commit), since(commit, last.and_then(|l| l.commit).map(|c| c.0)), mb(peak)),
            None => "process commit unknown".to_string(),
        };
        match self.job {
            Some(j) => {
                memory += &match j.commit {
                    Some(c) => format!("; job commit {} MB, peak {} MB", mb(c), mb(j.peak)),
                    None => format!("; job peak {} MB", mb(j.peak)),
                };
                if j.job_limit != 0 {
                    memory += &format!(", job limit {} MB", mb(j.job_limit));
                }
                if j.process_limit != 0 {
                    memory += &format!(", process limit {} MB", mb(j.process_limit));
                }
                if j.job_limit == 0 && j.process_limit == 0 {
                    memory += ", no limit";
                }
            }
            None => memory += "; not in a job",
        }
        match self.video {
            Some((local, non_local, budget)) => {
                let then = last.and_then(|l| l.video);
                memory += &format!(
                    "; video memory {} MB local{} of a {} MB budget, {} MB non-local{}",
                    mb(local),
                    since(local, then.map(|v| v.0)),
                    mb(budget),
                    mb(non_local),
                    since(non_local, then.map(|v| v.1))
                );
            }
            None => memory += "; video memory unknown",
        }
        if self.system.1 != 0 {
            memory += &format!("; system commit {} of {} MB", mb(self.system.0), mb(self.system.1));
        }
        let n = &self.non_local;
        let in_flight = n.staging_in_flight.min(n.staging.saturating_sub(n.staging_free));
        let parts = format!(
            "memory trace: XCL's system memory the GPU uses (MB): upload staging {} filling or kept, {} in flight, {} free ({} made, {} released{}); sparse readback buffers {} ({}); sparse staging {}; coherent window driver heaps {}; coherent window {} (commit); title GPU heaps {} in windows of their own, {} in plain memory the GPU does not see; title read buffers {} spare ({} reads took one, {} made one; XCL_READ_BUFFERS_MB=0: each thread keeps up to 64 MiB)",
            mb(n.staging.saturating_sub(n.staging_free).saturating_sub(in_flight)),
            mb(in_flight),
            mb(n.staging_free),
            n.made,
            n.released,
            last.map_or(String::new(), |l| format!(", {} MB alive in 10 s", delta(n.staging, l.non_local.staging))),
            mb(n.readback),
            n.readbacks,
            mb(n.sparse_staging),
            mb(n.uma_heaps),
            mb(n.uma_window),
            mb(n.title_heaps.0),
            mb(n.title_heaps.1),
            mb(n.read_spares.0),
            n.read_spares.1,
            n.read_spares.2
        );
        vec![format!("memory trace: {memory}"), parts]
    }
}

fn process_commit() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
        (K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0)
            .then(|| (b(c.PrivateUsage), b(c.PeakPagefileUsage)))
    }
}

/// The memory of the job the process is in (None: in none, or the system does not say).
fn job_memory() -> Option<JobMemory> {
    use windows_sys::Win32::System::JobObjects::*;
    /// `JOBOBJECT_MEMORY_USAGE_INFORMATION` (Windows 10 and later; not in windows-sys)
    #[repr(C)]
    #[derive(Default)]
    struct Usage {
        job_memory: u64,
        peak_job_memory_used: u64,
    }
    const JOB_OBJECT_MEMORY_USAGE_INFORMATION: JOBOBJECTINFOCLASS = 28;
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    unsafe {
        // (no handle: the job of the calling process)
        let mut x: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        let size = std::mem::size_of_val(&x) as u32;
        if QueryInformationJobObject(std::ptr::null_mut(), JobObjectExtendedLimitInformation, &mut x as *mut _ as *mut _, size, std::ptr::null_mut()) == 0 {
            return None;
        }
        let flags = x.BasicLimitInformation.LimitFlags;
        let mut usage = Usage::default();
        let size = std::mem::size_of_val(&usage) as u32;
        let known = QueryInformationJobObject(std::ptr::null_mut(), JOB_OBJECT_MEMORY_USAGE_INFORMATION, &mut usage as *mut _ as *mut _, size, std::ptr::null_mut()) != 0;
        Some(JobMemory {
            process_limit: if flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0 { b(x.ProcessMemoryLimit) } else { 0 },
            job_limit: if flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 { b(x.JobMemoryLimit) } else { 0 },
            commit: known.then_some(usage.job_memory),
            peak: if known { usage.peak_job_memory_used } else { b(x.PeakJobMemoryUsed) },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_trace_is_on_with_its_switch_or_the_activity_sampler() {
        assert!(!wanted(None, false), "off by default");
        assert!(wanted(None, true), "on with XCL_ACTIVITY");
        assert!(wanted(Some("1"), false));
        assert!(!wanted(Some("0"), true), "XCL_MEM_TRACE=0 wins over XCL_ACTIVITY");
        assert!(!wanted(Some(" 0 "), true));
        assert!(wanted(Some("yes"), true) && !wanted(Some("yes"), false), "another value: as XCL_ACTIVITY says");
    }

    #[test]
    fn buffer_events_are_logged_at_a_bounded_rate() {
        let logged = (1..=100_000u64).filter(|&n| logged_at(n)).count();
        assert_eq!(logged, 256 + 8, "the first 256, then 512, 1024, … 65536 (2^9..=2^16)");
        assert!(logged_at(1) && logged_at(256) && !logged_at(257) && logged_at(512));
    }

    #[test]
    fn the_owner_lines_split_the_memory_and_count_what_changed() {
        let mut first = Owners { pages: (100, Some(30), 4), page_events: vec![("page mapped", 10)], sent: (512, 4096, 9, 3), built: ([5, 6, 7, 8], [1, 2, 3]), heaps: Some((3, 10 * MB, 20 * MB, 64 * MB, 12 * MB)), ..Default::default() };
        first.sparse[1] = 16 * MB;
        title_counts(&mut first.title, false, 1, 64 * MB);
        title_counts(&mut first.title, true, 2, 32 * MB);
        title_counts(&mut first.title, true, 2, 16 * MB);
        title_counts(&mut first.title, true, 77, MB);
        let lines = first.lines(None);
        assert_eq!(lines.len(), 2, "no page events before a second sample: {lines:?}");
        assert!(lines[0].starts_with("memory trace: sparse blocks by owner (MB, change in 10 s): other 0, list mirrors 16, heap blocks 0,"), "{}", lines[0]);
        assert!(lines[0].ends_with("; sent hashes 512 boxes (2 MB), 9 dropped cold, 3 stale pages (XCL_SENT_HASH_AGE_S=0: kept); title physical pages 100 live (6 MB), 30 away from home, 70 at home, 4 freed while mapped and kept (0 MB)"), "{}", lines[0]);
        assert_eq!(lines[1], "memory trace: title heaps made: DEFAULT 64 MB (1); title committed resources made: console type 1 MB (1), UPLOAD 48 MB (2); pipelines built: 5 by the preload of earlier runs' (1 unused), 6 by the backlog ahead (2 unused), 7 by other workers before their use (3 unused), 8 at or after their first use; process heaps: 3 heaps, 10 MB allocated, 20 MB committed (the largest 12 MB), 64 MB reserved");
        let mut later = Owners { pages: (100, None, 4), page_events: vec![("page mapped", 13), ("page freed while mapped", 2)], heaps: None, ..first.clone() };
        later.sparse[1] = 48 * MB;
        let lines = later.lines(Some(&first));
        assert!(lines[0].contains("list mirrors 48 (+32), heap blocks 0,") && lines[0].contains("? away from home, ? at home"), "{}", lines[0]);
        assert!(lines[1].ends_with("process heaps: unknown"), "{}", lines[1]);
        assert_eq!(lines[2], "memory trace: page events in 10 s: 3 page mapped, 2 page freed while mapped");
        let busy = Owners { page_events: Vec::new(), ..first.clone() };
        assert_eq!(later.lines(Some(&busy)).len(), 2, "no counts to compare with: no page events line");
    }

    #[test]
    fn the_ram_line_says_what_left_the_working_set() {
        let first = Ram { working_set: Some((9_000 * MB, 12_000 * MB)), trimmed: (300 * MB, 40, 2, 5), kept: 32, ..Default::default() };
        assert_eq!(
            first.line(None),
            "memory trace: RAM: working set 9000 MB, peak 12000 MB; uploaded texture memory taken out of the working set 300 MB in 40 ranges, 2 left in it, 5 uploads waiting (XCL_TRIM_UPLOADED=0: none; XCL_TRIM_UPLOADED_PAGES=0: not the pages of paged textures); addresses of pages freed while mapped still committed 32 (2 MB); TitleMemoryStatus never asked"
        );
        assert_eq!(first.lines(None).len(), 1, "no heaps known: no heaps line");
        let why = Ram { left_why: [3, 0, 1, 0, 0, 0, 7], ..first.clone() };
        assert!(why.line(None).contains(" 2 left in it (view 3, target 1, hot 7), 5 uploads waiting"), "{}", why.line(None));
        let later = Ram { working_set: None, trimmed: (420 * MB, 50, 2, 0), heaps: vec![(0x1F0000, 1_900 * MB, 2_104 * MB), (0x2A0000, 3 * MB, 8 * MB)], heap_trims: (2, 300 * MB), ..first.clone() };
        let named = Ram { xmem_heap: Some(0x2A0000), dxc_heaps: vec![0x1F0000], ..later.clone() };
        assert!(named.lines(None)[1].contains("0x1f0000 (DXC) 1900/2104, 0x2a0000 (title XMemAlloc) 3/8;"), "{}", named.lines(None)[1]);
        let lines = later.lines(Some(&first));
        assert!(lines[0].starts_with("memory trace: RAM: working set unknown; uploaded texture memory taken out of the working set 420 MB (+120 MB in 10 s) in 50 ranges"), "{}", lines[0]);
        assert_eq!(lines[1], "memory trace: process heaps with the most committed (MB allocated/committed): 0x1f0000 1900/2104, 0x2a0000 3/8; 2 trims gave back 300 MB (XCL_HEAP_TRIM=0: none)");
        let asked = Ram { status: (25, 0, 0), ..later.clone() };
        assert!(asked.line(Some(&Ram { status: (5, 100 * MB, 0), ..later })).ends_with("; TitleMemoryStatus 25 calls (20 in 10 s), avail 0 MB last, 0 MB least"));
    }

    #[test]
    fn the_heaps_are_trimmed_past_their_slack_and_out_of_the_way_of_builds() {
        // XCL_HEAP_TRIM_SLACK_MB=0: 512 MB, as before. own10's end: 1,957 MB allocated, 2,438
        // committed: 481 MB of slack, not enough
        let old = |committed: u64| heap_trim_slack(committed, 0);
        assert!(!heap_trim_due(1_957 * MB, 2_438 * MB, old(2_438 * MB), false, 0));
        assert!(heap_trim_due(1_957 * MB, 2_500 * MB, old(2_500 * MB), false, 0));
        // driver builds running: put off, but not for ever
        assert!(!heap_trim_due(1_957 * MB, 2_500 * MB, old(2_500 * MB), true, 0));
        assert!(!heap_trim_due(1_957 * MB, 2_500 * MB, old(2_500 * MB), true, HEAP_TRIM_WAIT - 1));
        assert!(heap_trim_due(1_957 * MB, 2_500 * MB, old(2_500 * MB), true, HEAP_TRIM_WAIT));
        // more allocated than committed (counts taken at different moments): none
        assert!(!heap_trim_due(3_000 * MB, 2_500 * MB, old(2_500 * MB), false, 9));
    }

    #[test]
    fn the_heaps_slack_is_256_mb_or_a_tenth_of_their_commit() {
        assert_eq!(parse_slack_mb(None), 256);
        assert_eq!(parse_slack_mb(Some(" 128 ")), 128);
        assert_eq!(parse_slack_mb(Some("0")), 0);
        assert_eq!(parse_slack_mb(Some("lots")), 256);
        // own11's end: 1,939 MB allocated, 2,207 committed, 268 MB of slack: min(256, 220) is due
        let slack = heap_trim_slack(2_207 * MB, 256);
        assert_eq!(slack, 2_207 * MB / 10);
        assert!(heap_trim_due(1_939 * MB, 2_207 * MB, slack, false, 0));
        assert!(!heap_trim_due(1_939 * MB, 2_207 * MB, heap_trim_slack(2_207 * MB, 0), false, 0), "not with XCL_HEAP_TRIM_SLACK_MB=0");
        // small heaps: not under 64 MB
        assert_eq!(heap_trim_slack(200 * MB, 256), 64 * MB);
        assert_eq!(heap_trim_slack(200 * MB, 32), 32 * MB, "a smaller XCL_HEAP_TRIM_SLACK_MB still wins");
        // large heaps: 256 MB caps it
        assert_eq!(heap_trim_slack(8_000 * MB, 256), 256 * MB);
        assert!(!heap_trim_due(7_800 * MB, 8_000 * MB, heap_trim_slack(8_000 * MB, 256), false, 0));
    }

    /// `title_memory` into `title` instead of the process's counters.
    fn title_counts(title: &mut [u64; 24], committed: bool, heap_type: i32, bytes: u64) {
        let k = title_slot(committed, heap_type);
        title[k] += bytes;
        title[k + 1] += 1;
    }

    #[test]
    fn the_lines_say_where_the_memory_is_and_what_changed() {
        let first = Sample {
            commit: Some((10_000 * MB, 12_000 * MB)),
            job: Some(JobMemory { process_limit: 0, job_limit: 30_720 * MB, commit: Some(11_000 * MB), peak: 13_000 * MB }),
            video: Some((7_300 * MB, 4_000 * MB, 7_300 * MB)),
            system: (20_000 * MB, 40_000 * MB),
            non_local: NonLocal {
                staging: 600 * MB,
                staging_free: 100 * MB,
                staging_in_flight: 300 * MB,
                made: 40,
                released: 10,
                readback: 32 * MB,
                readbacks: 2,
                sparse_staging: 81 * MB,
                uma_heaps: 0,
                uma_window: 4_096 * MB,
                title_heaps: (1_536 * MB, 1_162 * MB),
                read_spares: (48 * MB, 7, 3),
            },
        };
        let lines = first.lines(None);
        assert_eq!(lines[0], "memory trace: process commit 10000 MB, peak 12000 MB; job commit 11000 MB, peak 13000 MB, job limit 30720 MB; video memory 7300 MB local of a 7300 MB budget, 4000 MB non-local; system commit 20000 of 40000 MB");
        assert_eq!(lines[1], "memory trace: XCL's system memory the GPU uses (MB): upload staging 200 filling or kept, 300 in flight, 100 free (40 made, 10 released); sparse readback buffers 32 (2); sparse staging 81; coherent window driver heaps 0; coherent window 4096 (commit); title GPU heaps 1536 in windows of their own, 1162 in plain memory the GPU does not see; title read buffers 48 spare (7 reads took one, 3 made one; XCL_READ_BUFFERS_MB=0: each thread keeps up to 64 MiB)");
        let later = Sample {
            commit: Some((9_500 * MB, 12_000 * MB)),
            job: None,
            video: Some((7_300 * MB, 4_200 * MB, 7_300 * MB)),
            system: (0, 0),
            non_local: NonLocal { staging: 700 * MB, staging_in_flight: 900 * MB, ..first.non_local },
        };
        let lines = later.lines(Some(&first));
        assert_eq!(lines[0], "memory trace: process commit 9500 MB (-500 MB in 10 s), peak 12000 MB; not in a job; video memory 7300 MB local (+0 MB in 10 s) of a 7300 MB budget, 4200 MB non-local (+200 MB in 10 s)");
        assert!(lines[1].contains("upload staging 0 filling or kept, 600 in flight, 100 free (40 made, 10 released, +100 MB alive in 10 s)"), "in flight is never more than what is not free: {}", lines[1]);
    }
}

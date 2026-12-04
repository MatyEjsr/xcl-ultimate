//! `XCL_MEM_CENSUS`: every 60 s, on the memory trace's thread, a walk of the process's address
//! space that puts each committed byte with an owner. The owner line's parts come from counters,
//! and in the own11 run 6-7 GB of the commit had no counter at all: this walk asks Windows which
//! regions are committed and matches them with the ranges XCL knows (the UMA windows, the sparse
//! windows and the homes of the title's physical pages in them, the GPU views, the memory
//! committed on first touch, pages mapped away from home, the title's GPU heaps in plain memory,
//! its other graphics reservations and its plain reservations, thread stacks, XCL's mapped D3D12
//! buffers), first match first; what is left is named by region (process heaps, write-combined
//! driver memory) or listed as unknown with its largest regions.
//!
//! On with `XCL_ACTIVITY` or `XCL_MEM_TRACE=1` (the memory trace's thread), off with
//! `XCL_MEM_CENSUS=0`. The range sets are taken with `try_lock` only (a busy one is skipped and
//! named), the walk holds no XCL lock and uses the real `VirtualQuery` (never the title's hook,
//! which shows the coherent window otherwise), and runs in slices of at most `SLICE` that step
//! aside while a look is at its write-watch calls.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// how often a census starts
const EVERY: Duration = Duration::from_secs(60);
/// the longest a slice of the walk runs before it rests
const SLICE: Duration = Duration::from_millis(50);
/// slices a tick of the memory trace runs at most (a walk not done by then goes on at the next)
const SLICES_PER_TICK: u32 = 20;
/// regions walked between two looks at whether to step aside
const STEP: u64 = 64;

pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| super::mem_trace::enabled() && std::env::var("XCL_MEM_CENSUS").map_or(true, |v| v.trim() != "0"))
}

/// The one line on the switch, when the memory trace starts.
pub(super) fn log_switch() {
    if enabled() {
        crate::xlog_info!("memory census: every {} s, the committed address space by owner (XCL_MEM_CENSUS=0: off)", EVERY.as_secs());
    } else if super::mem_trace::enabled() {
        crate::xlog_info!("memory census: off (XCL_MEM_CENSUS=0)");
    }
}

/// XCL's mapped D3D12 buffers (texture upload buffers, the sparse windows' readback and staging
/// buffers): address → bytes, kept only while `enabled` (a leaf lock).
static MAPPED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// XCL mapped a D3D12 buffer of `bytes` at `at` (`alive`), or let it go.
pub(super) fn mapped(at: usize, bytes: usize, alive: bool) {
    if at == 0 || !enabled() {
        return;
    }
    let mut g = MAPPED.lock().unwrap_or_else(|e| e.into_inner());
    if alive {
        g.insert(at, bytes);
    } else {
        g.remove(&at);
    }
}

/// The classes the range sets give, in the order they are tried.
const CLASSES: [&str; 11] = [
    "UMA",
    "sparse homes",
    "sparse other",
    "GPU views",
    "lazy",
    "pages away",
    "title GPU heaps in plain memory",
    "other title graphics",
    "title plain",
    "stacks",
    "D3D12 mapped",
];
/// the classes of what no range set holds, by region: process heaps (the region's allocation
/// base is a heap), write-combined memory (the driver's), and unknown
const HEAPS: usize = CLASSES.len();
const WRITE_COMBINED: usize = CLASSES.len() + 1;
const UNKNOWN: usize = CLASSES.len() + 2;
const ALL: usize = CLASSES.len() + 3;

/// sorted disjoint [start, end) ranges
type Ranges = Vec<(usize, usize)>;

/// `ranges` sorted, the empty ones dropped and those that touch or overlap merged.
fn merged(mut ranges: Ranges) -> Ranges {
    ranges.retain(|r| r.1 > r.0);
    ranges.sort_unstable();
    let mut out: Ranges = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// `[start, start + n)` ranges of (start, n) pairs, merged.
fn spans(v: impl IntoIterator<Item = (usize, usize)>) -> Ranges {
    merged(v.into_iter().map(|(a, n)| (a, a.saturating_add(n))).collect())
}

/// The bytes of `[lo, hi)` in each of `sets` (tried in order: a byte counts for the first set
/// that holds it), and what none holds as [start, end) pieces.
fn classify(lo: usize, hi: usize, sets: &[Ranges]) -> (Vec<u64>, Ranges) {
    let mut bytes = vec![0u64; sets.len()];
    let mut pieces: Ranges = vec![(lo, hi)];
    for (k, set) in sets.iter().enumerate() {
        if pieces.is_empty() {
            break;
        }
        let mut left = Vec::with_capacity(pieces.len());
        for (a, b) in pieces {
            let mut at = a;
            let mut i = set.partition_point(|r| r.1 <= a);
            while at < b && i < set.len() && set[i].0 < b {
                let (s, e) = (set[i].0.max(at), set[i].1.min(b));
                if s > at {
                    left.push((at, s));
                }
                bytes[k] += (e - s) as u64;
                at = e;
                i += 1;
            }
            if at < b {
                left.push((at, b));
            }
        }
        pieces = left;
    }
    (bytes, pieces)
}

/// What a census sees of one region left over by the range sets: heap memory when its
/// allocation base is one of `heaps`, write-combined when its protection says so, else unknown.
fn rest_class(allocation_base: usize, protect: u32, heaps: &[usize]) -> usize {
    const PAGE_WRITECOMBINE: u32 = 0x400;
    if heaps.binary_search(&allocation_base).is_ok() {
        HEAPS
    } else if protect & PAGE_WRITECOMBINE != 0 {
        WRITE_COMBINED
    } else {
        UNKNOWN
    }
}

/// One walk of the address space, done in slices.
struct Pass {
    started: Instant,
    /// the next address to ask about
    cursor: usize,
    /// the range sets (`CLASSES`), and the names of those skipped (busy)
    sets: Vec<Ranges>,
    busy: Vec<&'static str>,
    /// the process's heaps (sorted handles) and what their summary says is committed
    heaps: Vec<usize>,
    heaps_committed: u64,
    threads: usize,
    /// committed bytes by class (`ALL`): private, mapped
    private: [u64; ALL],
    mapped: [u64; ALL],
    /// the largest unknown private regions: (base, bytes, protection)
    unknown: Vec<(usize, u64, u32)>,
    regions: u64,
    slices: u32,
    walking: Duration,
}

/// The census of the memory trace's thread (`tick` every 10 s).
#[derive(Default)]
pub(super) struct Census {
    pass: Option<Pass>,
    next: Option<Instant>,
}

impl Census {
    /// A tick of the memory trace: a pass is started when one is due, and walked for at most
    /// `SLICES_PER_TICK` slices; its line when it is done.
    pub(super) fn tick(&mut self) -> Option<String> {
        if !enabled() {
            return None;
        }
        if self.pass.is_none() && self.next.is_none_or(|at| Instant::now() >= at) {
            self.pass = Some(start());
            self.next = Some(Instant::now() + EVERY);
        }
        let pass = self.pass.as_mut()?;
        for k in 0..SLICES_PER_TICK {
            if k > 0 {
                std::thread::sleep(SLICE);
            }
            if unsafe { walk(pass) } {
                let line = pass.line(super::memory_report::process_commit());
                self.pass = None;
                return Some(line);
            }
        }
        None
    }
}

/// A pass with the range sets taken now (each with `try_lock`: a busy one is skipped).
fn start() -> Pass {
    let mut busy = Vec::new();
    let mut take = |name: &'static str, v: Option<Ranges>| v.unwrap_or_else(|| {
        busy.push(name);
        Vec::new()
    });
    let (mut uma, mut sparse, mut views) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(u) = crate::gpu::uma::existing() {
        for k in 0..u.shader_windows() {
            let w = u.window(k);
            if u.is_committed_window(k) {
                uma.push(w);
            } else if u.is_sparse_window(k) {
                sparse.push(w);
            } else if u.is_view_window(k) {
                views.push(w);
            }
        }
    }
    let homes = take("homes", crate::hle::kernelx::physical_homes_try());
    let sparse = spans(sparse);
    // (the homes in the sparse windows; one in plain memory is the title's plain memory)
    let in_sparse = |a: usize| sparse.get(sparse.partition_point(|r| r.1 <= a)).is_some_and(|r| r.0 <= a);
    let sparse_homes = merged(homes.into_iter().filter(|h| in_sparse(h.0)).collect());
    let lazy = take("lazy", crate::hle::kernelx::lazy::committed_ranges_try().map(merged));
    let away = take("pages away", crate::hle::kernelx::away_addresses().map(|v| spans(v.into_iter().map(|a| (a, crate::hle::kernelx::PHYS_PAGE_SIZE)))));
    let plain_heaps = take("title GPU heaps", crate::hle::kernelx::plain_gpu_heaps().map(spans));
    let graphics = take("graphics reservations", crate::hle::kernelx::graphics_reservations_try().map(spans));
    let plain = take("title plain", crate::hle::kernelx::title_plain_try().map(spans));
    let mapped = take("D3D12 mapped", MAPPED.try_lock().ok().map(|g| spans(g.iter().map(|(&a, &n)| (a, n)))));
    let (stacks, threads) = thread_stacks();
    let heap_list = super::mem_trace::recent_heaps();
    let mut heaps: Vec<usize> = heap_list.iter().map(|h| h.0).collect();
    heaps.sort_unstable();
    Pass {
        started: Instant::now(),
        cursor: 0,
        sets: vec![spans(uma), sparse_homes, sparse.clone(), spans(views), lazy, away, plain_heaps, graphics, plain, stacks, mapped],
        busy,
        heaps,
        heaps_committed: heap_list.iter().map(|h| h.2).sum(),
        threads,
        private: [0; ALL],
        mapped: [0; ALL],
        unknown: Vec::new(),
        regions: 0,
        slices: 0,
        walking: Duration::ZERO,
    }
}

/// A slice of `pass`'s walk: true when it reached the end of the address space.
unsafe fn walk(pass: &mut Pass) -> bool {
    use crate::hle::vm_stats::os::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_MAPPED, MEM_PRIVATE};
    let began = Instant::now();
    pass.slices += 1;
    let mut n = 0u64;
    let done = loop {
        if n > 0 && n % STEP == 0 {
            if began.elapsed() >= SLICE {
                break false;
            }
            // (out of the way of a look's write-watch calls, as `trim_range`: a few ms at most)
            for _ in 0..8 {
                if !super::title_textures::looking() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(pass.cursor as *const std::ffi::c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.RegionSize == 0 {
            break true;
        }
        n += 1;
        let (lo, hi) = (m.BaseAddress as usize, (m.BaseAddress as usize).saturating_add(m.RegionSize));
        if m.State == MEM_COMMIT && (m.Type == MEM_PRIVATE || m.Type == MEM_MAPPED) {
            let (bytes, rest) = classify(lo, hi, &pass.sets);
            let sums = if m.Type == MEM_PRIVATE { &mut pass.private } else { &mut pass.mapped };
            for (k, b) in bytes.into_iter().enumerate() {
                sums[k] += b;
            }
            let left: u64 = rest.iter().map(|r| (r.1 - r.0) as u64).sum();
            if left > 0 {
                let class = rest_class(m.AllocationBase as usize, m.Protect, &pass.heaps);
                sums[class] += left;
                if class == UNKNOWN && m.Type == MEM_PRIVATE {
                    pass.unknown.push((lo, left, m.Protect));
                    if pass.unknown.len() > 64 {
                        pass.unknown.sort_unstable_by_key(|u| std::cmp::Reverse(u.1));
                        pass.unknown.truncate(8);
                    }
                }
            }
        }
        if hi <= pass.cursor {
            break true;
        }
        pass.cursor = hi;
    };
    pass.regions += n;
    pass.walking += began.elapsed();
    done
}

impl Pass {
    /// The census's line, against the process's commit (`commit`).
    fn line(&mut self, commit: Option<u64>) -> String {
        let mb = |b: u64| b >> 20;
        let p = &self.private;
        let mut parts: Vec<String> = CLASSES.iter().enumerate().map(|(k, name)| match k {
            9 => format!("{name} {} ({} threads)", mb(p[k]), self.threads),
            _ => format!("{name} {}", mb(p[k])),
        }).collect();
        parts.push(format!("write-combined {}", mb(p[WRITE_COMBINED])));
        parts.push(format!("heaps {} (by the first region of each; {} committed in their summary)", mb(p[HEAPS]), mb(self.heaps_committed)));
        self.unknown.sort_unstable_by_key(|u| std::cmp::Reverse(u.1));
        self.unknown.truncate(8);
        let largest: Vec<String> = self.unknown.iter().map(|&(base, bytes, protect)| format!("{base:#x} {} MB {protect:#x}", mb(bytes))).collect();
        parts.push(format!("unknown {} [8 largest unknown: {}]", mb(p[UNKNOWN]), largest.join(", ")));
        let mapped: Vec<String> = (0..ALL).filter(|&k| self.mapped[k] != 0).map(|k| format!("{} {}", class_name(k), mb(self.mapped[k]))).collect();
        let private: u64 = p.iter().sum();
        format!(
            "memory census (MB, private committed): {}; {}mapped {}{}; private committed {} of a process commit of {}; {} regions in {} ms ({} slices, {} s)",
            parts.join(", "),
            if self.busy.is_empty() { String::new() } else { format!("skipped as busy: {}; ", self.busy.join(", ")) },
            mb(self.mapped.iter().sum()),
            if mapped.is_empty() { String::new() } else { format!(" ({})", mapped.join(", ")) },
            mb(private),
            commit.map_or("?".to_string(), |c| mb(c).to_string()),
            self.regions,
            self.walking.as_millis(),
            self.slices,
            self.started.elapsed().as_secs()
        )
    }
}

fn class_name(k: usize) -> &'static str {
    match k {
        HEAPS => "heaps",
        WRITE_COMBINED => "write-combined",
        UNKNOWN => "unknown",
        _ => CLASSES[k],
    }
}

/// The stacks of the process's threads as [DeallocationStack, StackBase) ranges, and how many
/// threads: from each thread's TEB (`NtQueryInformationThread`), read with `ReadProcessMemory` (a
/// thread that ends meanwhile is skipped, never a fault).
fn thread_stacks() -> (Ranges, usize) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, OpenThread, THREAD_QUERY_INFORMATION};
    /// `THREAD_BASIC_INFORMATION`
    #[repr(C)]
    struct Basic {
        exit_status: i32,
        teb: usize,
        client_id: [usize; 2],
        affinity: usize,
        priority: [i32; 2],
    }
    type Query = unsafe extern "system" fn(isize, u32, *mut std::ffi::c_void, u32, *mut u32) -> i32;
    static QUERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let query = *QUERY.get_or_init(|| unsafe {
        let ntdll = windows_sys::Win32::System::LibraryLoader::GetModuleHandleA(c"ntdll.dll".as_ptr() as *const u8);
        if ntdll.is_null() {
            return 0;
        }
        windows_sys::Win32::System::LibraryLoader::GetProcAddress(ntdll, c"NtQueryInformationThread".as_ptr() as *const u8).map_or(0, |f| f as usize)
    });
    if query == 0 {
        return (Vec::new(), 0);
    }
    let query: Query = unsafe { std::mem::transmute::<usize, Query>(query) };
    let mut stacks = Vec::new();
    let mut threads = 0;
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return (Vec::new(), 0);
        }
        let pid = GetCurrentProcessId();
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            if te.th32OwnerProcessID == pid {
                threads += 1;
                let h = OpenThread(THREAD_QUERY_INFORMATION, 0, te.th32ThreadID);
                if !h.is_null() {
                    let mut b: Basic = std::mem::zeroed();
                    // (ThreadBasicInformation)
                    if query(h as isize, 0, &mut b as *mut Basic as *mut _, std::mem::size_of::<Basic>() as u32, std::ptr::null_mut()) >= 0 && b.teb != 0 {
                        // NT_TIB::StackBase at 0x8, TEB::DeallocationStack at 0x1478 (x64)
                        let read = |at: usize| {
                            let mut v = 0usize;
                            let mut got = 0usize;
                            (crate::hle::vm_stats::os::ReadProcessMemory(GetCurrentProcess(), at as *const _, &mut v as *mut usize as *mut _, 8, &mut got) != 0 && got == 8).then_some(v)
                        };
                        if let (Some(base), Some(bottom)) = (read(b.teb + 0x8), read(b.teb + 0x1478)) {
                            if bottom != 0 && bottom < base {
                                stacks.push((bottom, base));
                            }
                        }
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
    (merged(stacks), threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_merged_and_sorted() {
        assert_eq!(merged(vec![(30, 40), (0, 10), (10, 20), (35, 50), (60, 60)]), vec![(0, 20), (30, 50)]);
        assert_eq!(spans([(100, 0x10), (0x110, 4), (0x112, 4)]), vec![(100, 116), (0x110, 0x116)]);
    }

    #[test]
    fn a_region_is_split_by_the_first_set_that_holds_each_byte() {
        // a region [0, 100) over three sets that overlap one another
        let sets = vec![
            vec![(10, 20), (90, 120)],
            vec![(15, 40)],
            vec![(0, 5), (30, 60)],
        ];
        let (bytes, rest) = classify(0, 100, &sets);
        assert_eq!(bytes, vec![10 + 10, 20, 5 + 20], "first match wins: [15, 20) is the first set's, [30, 40) the second's");
        assert_eq!(rest, vec![(5, 10), (60, 90)]);
        assert_eq!(bytes.iter().sum::<u64>() + rest.iter().map(|r| (r.1 - r.0) as u64).sum::<u64>(), 100, "each byte once");
        // a region no set touches, and one wholly inside the first
        assert_eq!(classify(200, 300, &sets), (vec![0, 0, 0], vec![(200, 300)]));
        assert_eq!(classify(92, 96, &sets), (vec![4, 0, 0], Vec::new()));
        // an empty (busy) set holds nothing
        assert_eq!(classify(0, 10, &[Vec::new(), vec![(0, 10)]]).0, vec![0, 10]);
    }

    #[test]
    fn what_no_set_holds_is_named_by_its_region() {
        let heaps = [0x1000, 0x5000];
        assert_eq!(rest_class(0x5000, 0x04, &heaps), HEAPS);
        assert_eq!(rest_class(0x9000, 0x404, &heaps), WRITE_COMBINED);
        assert_eq!(rest_class(0x9000, 0x04, &heaps), UNKNOWN);
    }

    #[test]
    fn the_line_names_every_class_and_the_largest_unknown() {
        const M: u64 = 1 << 20;
        let mut pass = start();
        pass.private = [0; ALL];
        pass.mapped = [0; ALL];
        pass.private[0] = 512 * M;
        pass.private[9] = 64 * M;
        pass.private[UNKNOWN] = 300 * M;
        pass.mapped[10] = 32 * M;
        pass.threads = 40;
        pass.unknown = (0..10).map(|k| (0x1000_0000 * (k + 1), (k as u64 + 1) * 10 * M, 4)).collect();
        pass.busy = vec!["lazy"];
        let line = pass.line(Some(27_000 * M));
        assert!(line.starts_with("memory census (MB, private committed): UMA 512, sparse homes 0,"), "{line}");
        assert!(line.contains("stacks 64 (40 threads), D3D12 mapped 0, write-combined 0, heaps 0 (by the first region of each;"), "{line}");
        assert!(line.contains("unknown 300 [8 largest unknown: 0xa0000000 100 MB 0x4, 0x90000000 90 MB 0x4,"), "{line}");
        assert!(!line.contains("0x20000000 20 MB"), "only the 8 largest: {line}");
        assert!(line.contains("; skipped as busy: lazy; mapped 32 (D3D12 mapped 32); private committed 876 of a process commit of 27000;"), "{line}");
    }

    #[test]
    fn a_walk_of_this_process_finds_its_own_stack_and_ends() {
        let mut pass = start();
        assert!(pass.threads >= 1);
        let here = &pass as *const Pass as usize;
        assert!(pass.sets[9].iter().any(|r| r.0 <= here && here < r.1), "this thread's stack is among the stacks");
        let mut slices = 0;
        while !unsafe { walk(&mut pass) } {
            slices += 1;
            assert!(slices < 10_000, "the walk ends");
        }
        assert!(pass.private[9] > 0, "committed stack pages are counted as stacks");
        assert!(pass.regions > 0);
    }
}

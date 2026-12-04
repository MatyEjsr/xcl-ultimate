//! Physical pages mapped into the title's own reservations, committed on first use.
//!
//! A title maps its physical pages wherever it reserved address space and places resources
//! there – render targets and depth buffers too, which on the PC live in video memory
//! (`d3d12x::vram`); the CPU never touches those pages. Committed at map time they doubled
//! that memory (a retail game: 5.4 GB of mapped pages next to its video-memory targets, past
//! the system's commit). So a page whose contents are still zero is mapped as reserved address
//! space only: the CPU's first access faults, the page is committed (zeros, as the page holds)
//! and the access goes on. Kernel calls do not fault in the title – they fail – so the buffers
//! of the file calls XCL routes, and DirectStorage's destinations, are committed first
//! (`ensure`).

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, Once, RwLock};

use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};
use crate::hle::vm_stats::os::{
    VirtualAlloc, VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE,
    PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
};

const PAGE: usize = 0x1_0000;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

/// pages (64 KiB) mapped but not committed yet
static LAZY: RwLock<BTreeSet<usize>> = RwLock::new(BTreeSet::new());

/// What the pages committed on first touch are, for `committed_bytes` (taken under `LAZY`).
struct Owners {
    /// mapped pages committed on first touch that are still mapped there (`unmark` forgets them)
    used: BTreeSet<usize>,
    /// texture memory (`mark_texture`: start → end), which stays with its address
    textures: BTreeMap<usize, usize>,
}

static OWNERS: Mutex<Owners> = Mutex::new(Owners { used: BTreeSet::new(), textures: BTreeMap::new() });
/// bytes committed on first touch: [of pages mapped by kernelx, of texture memory]
static COMMITTED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The bytes committed on first touch (`memory_report`): of the pages kernelx mapped that are
/// still mapped where they were used, and of `d3d12x` texture memory (`mark_texture`). Memory
/// the title gives back with VirtualFree while pages are still mapped in it is not seen.
pub fn committed_bytes() -> (u64, u64) {
    (COMMITTED[0].load(Ordering::Relaxed), COMMITTED[1].load(Ordering::Relaxed))
}

/// The memory committed on first touch as [start, end) ranges – the mapped pages used and the
/// texture memory (all of it: the census asks Windows which pages are committed) – or None while
/// the owners are busy (the memory census never waits). Kept only with `XCL_ACTIVITY`.
pub fn committed_ranges_try() -> Option<Vec<(usize, usize)>> {
    let o = OWNERS.try_lock().ok()?;
    Some(o.used.iter().map(|&p| (p, p + PAGE)).chain(o.textures.iter().map(|(&a, &e)| (a, e))).collect())
}

fn install() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        // (read here, not first in the exception handler)
        counted();
        AddVectoredExceptionHandler(1, Some(handler));
    });
}

/// Commit `page` if it is a lazy one (true: it was).
unsafe fn commit(page: usize) -> bool {
    let mut g = LAZY.write().unwrap_or_else(|e| e.into_inner());
    if !g.remove(&page) {
        return false;
    }
    // (the watch trap's read-only spans the page lies in as a hole are given back: committed, it
    // is writable without a fault, so the looks must cover it again. Before, as a guard would, and
    // after, for a span made read-only meanwhile; neither allocates.)
    crate::hle::d3d12x::watch_trap::committing(page, PAGE);
    if VirtualAlloc(page as *const c_void, PAGE, MEM_COMMIT, PAGE_READWRITE).is_null() {
        return false;
    }
    crate::hle::d3d12x::watch_trap::committing(page, PAGE);
    if counted() {
        let mut o = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
        if o.textures.range(..=page).next_back().is_some_and(|(_, &end)| page < end) {
            COMMITTED[1].fetch_add(PAGE as u64, Ordering::Relaxed);
        } else if o.used.insert(page) {
            COMMITTED[0].fetch_add(PAGE as u64, Ordering::Relaxed);
        }
    }
    true
}

/// Whether first touches are counted by owner (`committed_bytes`): only for the `XCL_ACTIVITY`
/// memory report, so without it a first touch (in the exception handler) and an unmap take no
/// further lock and allocate nothing, as before.
fn counted() -> bool {
    cfg!(test) || crate::hle::d3d12x::memory_report::enabled()
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    let r = &*(*info).ExceptionRecord;
    if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let page = r.ExceptionInformation[1] & !(PAGE - 1);
    let lazy = LAZY.read().unwrap_or_else(|e| e.into_inner()).contains(&page);
    if lazy && commit(page) || allows(r.ExceptionInformation[0], r.ExceptionInformation[1]) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

unsafe fn allows(access: usize, at: usize) -> bool {
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(at as *const c_void, &mut m, std::mem::size_of_val(&m)) == 0 || m.State != MEM_COMMIT || m.Protect & PAGE_GUARD != 0 {
        return false;
    }
    let writes = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let reads = writes | PAGE_READONLY | PAGE_EXECUTE_READ;
    match access {
        0 => m.Protect & reads != 0,
        1 => m.Protect & writes != 0,
        _ => false,
    }
}

/// `page` (reserved, 64 KiB aligned) is mapped: committed on first use.
pub fn mark(page: usize) {
    install();
    let mut g = LAZY.write().unwrap_or_else(|e| e.into_inner());
    g.insert(page);
    // (a page used here before that went without `unmark`: what was committed is gone)
    forget_used(page);
}

/// `len` bytes of texture memory reserved at `p` (64 KiB aligned): its pages are committed on
/// first use and stay with the address; `committed_bytes` counts them apart.
pub(crate) fn mark_texture(p: usize, len: usize) {
    install();
    let mut g = LAZY.write().unwrap_or_else(|e| e.into_inner());
    if counted() {
        OWNERS.lock().unwrap_or_else(|e| e.into_inner()).textures.insert(p, p + len);
    }
    g.extend((p..p + len).step_by(PAGE));
}

/// `page` is no longer mapped where it was used (called under `LAZY`).
fn forget_used(page: usize) {
    if counted() && OWNERS.lock().unwrap_or_else(|e| e.into_inner()).used.remove(&page) {
        COMMITTED[0].fetch_sub(PAGE as u64, Ordering::Relaxed);
    }
}

/// `page` is unmapped: true if it was never used (nothing to keep of it).
pub(super) fn unmark(page: usize) -> bool {
    let mut g = LAZY.write().unwrap_or_else(|e| e.into_inner());
    if g.remove(&page) {
        return true;
    }
    forget_used(page);
    false
}

/// Whether `page` is mapped and still not committed.
pub(super) fn is_marked(page: usize) -> bool {
    LAZY.read().unwrap_or_else(|e| e.into_inner()).contains(&page)
}

/// The lazy pages of `[p, p + len)` committed – memory a kernel call or XCL writes.
pub fn ensure(p: usize, len: usize) {
    if len == 0 {
        return;
    }
    let pages: Vec<usize> = {
        let g = LAZY.read().unwrap_or_else(|e| e.into_inner());
        if g.is_empty() {
            return;
        }
        g.range(p & !(PAGE - 1)..p.saturating_add(len)).copied().collect()
    };
    for page in pages {
        unsafe { commit(page) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{VirtualFree, MEM_RELEASE, MEM_RESERVE};

    /// A lazy page reads as zeros on first touch, keeps what is written; `ensure` commits it
    /// without a fault.
    #[test]
    fn a_lazy_page_is_committed_on_first_use() {
        unsafe {
            let r = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            mark(r);
            mark(r + PAGE);
            assert_eq!(std::ptr::read_volatile((r + 8) as *const u32), 0);
            std::ptr::write_volatile((r + 8) as *mut u32, 7);
            assert_eq!(std::ptr::read_volatile((r + 8) as *const u32), 7);
            assert!(!unmark(r), "used: no longer lazy");
            ensure(r + PAGE + 4, 4);
            assert!(!LAZY.read().unwrap().contains(&(r + PAGE)));
            assert!(crate::gpu::shader::readable(r + PAGE, 4));
            VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A mapped page used and then unmapped leaves the count; texture memory is counted apart.
    #[test]
    fn pages_committed_on_first_touch_are_counted_by_owner_until_unmapped() {
        let used = |page: usize| OWNERS.lock().unwrap().used.contains(&page);
        unsafe {
            let r = VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            mark(r);
            std::ptr::write_volatile(r as *mut u32, 1);
            assert!(used(r), "committed on first touch: counted");
            assert!(!unmark(r));
            assert!(!used(r), "unmapped: no longer counted");
            mark_texture(r + PAGE, 2 * PAGE);
            ensure(r + 2 * PAGE, 4);
            assert!(!used(r + 2 * PAGE), "texture memory is not a mapped page");
            assert!(is_marked(r + PAGE), "untouched texture memory stays lazy");
            assert!(committed_bytes().1 >= PAGE as u64);
            // (the address space goes back: nothing of it stays known)
            unmark(r + PAGE);
            OWNERS.lock().unwrap().textures.remove(&(r + PAGE));
            VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn threads_first_touching_one_lazy_page_together_all_go_on() {
        const THREADS: usize = 8;
        const PAGES: usize = 256;
        unsafe {
            let r = VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
            for i in 0..PAGES {
                mark(r + i * PAGE);
            }
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS));
            let handles: Vec<_> = (0..THREADS)
                .map(|t| {
                    let barrier = barrier.clone();
                    std::thread::spawn(move || {
                        for i in 0..PAGES {
                            barrier.wait();
                            std::ptr::write_volatile((r + i * PAGE + t * 64) as *mut u64, (i * THREADS + t) as u64);
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap();
            }
            for i in 0..PAGES {
                for t in 0..THREADS {
                    assert_eq!(std::ptr::read_volatile((r + i * PAGE + t * 64) as *const u64), (i * THREADS + t) as u64);
                }
            }
            VirtualFree(r as *mut c_void, 0, MEM_RELEASE);
        }
    }
}

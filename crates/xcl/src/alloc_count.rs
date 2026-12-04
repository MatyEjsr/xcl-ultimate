//! XCL's own Rust heap, counted: the bytes and blocks XCL's code holds through the global
//! allocator, by size class. Without it the process heap (the own11 run: 1,939 MB allocated) mixed
//! XCL's records with the title's C runtime, the D3D12 runtime and the driver, and nothing said
//! whose they were (`memory_report`'s "process heaps: XCL" part).
//!
//! `XCL_ALLOC_COUNT=0`: not counted (the allocator is `System` with one relaxed load in front).
//! Read once, at the process's first allocation, from the environment block – it must be in the
//! environment the process starts with, a later `set_var` is not seen. The allocator never
//! allocates, logs or takes a lock: each thread adds to one of `SHARDS` cache-line-sized shards
//! (by its thread id) with relaxed atomics, and the sums are taken only when asked.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU8, Ordering};

/// shards of the counts (threads by their id; a power of two)
const SHARDS: usize = 16;
/// the size classes' names: up to 64 B, 1 KB, 64 KB, 1 MB, more
pub const CLASSES: [&str; 5] = ["up to 64 B", "up to 1 KB", "up to 64 KB", "up to 1 MB", "over 1 MB"];

/// `Counting::state` before the switch is read, on, off
const UNKNOWN: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;

/// One thread group's counts: live bytes and blocks by size class (a cache line pair of its own,
/// so threads in other shards never share its line).
#[repr(align(128))]
struct Shard {
    bytes: [AtomicI64; CLASSES.len()],
    blocks: [AtomicI64; CLASSES.len()],
}

/// The global allocator: `System`, counted while `XCL_ALLOC_COUNT` is not `0`.
pub struct Counting {
    state: AtomicU8,
    shards: [Shard; SHARDS],
}

/// What is live now: bytes and blocks, and both by size class (`CLASSES`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Live {
    pub bytes: u64,
    pub blocks: u64,
    pub classes: [(u64, u64); CLASSES.len()],
}

/// The size class of a block of `size` bytes.
#[inline]
fn class(size: usize) -> usize {
    match size {
        0..=64 => 0,
        65..=1024 => 1,
        1025..=65536 => 2,
        65537..=1048576 => 3,
        _ => 4,
    }
}

/// The shard of the calling thread (thread ids are multiples of 4).
#[inline]
fn shard() -> usize {
    (unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize >> 2) & (SHARDS - 1)
}

/// Whether `XCL_ALLOC_COUNT` is `0` (surrounding blanks allowed), read into a buffer on the stack:
/// no allocation, so it can run inside the allocator.
fn switched_off() -> bool {
    const NAME: [u16; 16] = {
        let s = b"XCL_ALLOC_COUNT\0";
        let mut w = [0u16; 16];
        let mut i = 0;
        while i < s.len() {
            w[i] = s[i] as u16;
            i += 1;
        }
        w
    };
    let mut buf = [0u16; 16];
    let n = unsafe { windows_sys::Win32::System::Environment::GetEnvironmentVariableW(NAME.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) } as usize;
    // (0: unset; n >= the buffer: too long to be "0")
    n != 0 && n < buf.len() && value_is_off(&buf[..n])
}

/// Whether a value of `XCL_ALLOC_COUNT` (UTF-16) turns the count off: `0`, blanks around it allowed.
fn value_is_off(v: &[u16]) -> bool {
    let blank = |c: &u16| *c == b' ' as u16 || *c == b'\t' as u16;
    let start = v.iter().position(|c| !blank(c)).unwrap_or(v.len());
    let end = v.iter().rposition(|c| !blank(c)).map_or(start, |e| e + 1);
    v[start..end] == [b'0' as u16]
}

impl Counting {
    /// The process's allocator: counts unless `XCL_ALLOC_COUNT=0` (read at its first allocation).
    pub const fn new() -> Self {
        Self::with_state(UNKNOWN)
    }

    const fn with_state(state: u8) -> Self {
        Counting {
            state: AtomicU8::new(state),
            shards: [const { Shard { bytes: [const { AtomicI64::new(0) }; CLASSES.len()], blocks: [const { AtomicI64::new(0) }; CLASSES.len()] } }; SHARDS],
        }
    }

    /// Whether this allocator counts. Decided once and never changed after: a block freed is
    /// counted off only if it was counted on.
    #[inline]
    fn counting(&self) -> bool {
        match self.state.load(Ordering::Relaxed) {
            ON => true,
            OFF => false,
            _ => self.decide(),
        }
    }

    #[cold]
    fn decide(&self) -> bool {
        let want = if switched_off() { OFF } else { ON };
        // (two threads deciding at once read the same environment; the first store stands)
        match self.state.compare_exchange(UNKNOWN, want, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => want == ON,
            Err(now) => now == ON,
        }
    }

    /// `n` blocks (1 or -1) of `size` bytes came or went.
    #[inline]
    fn add(&self, size: usize, n: i64) {
        let s = &self.shards[shard()];
        let c = class(size);
        s.bytes[c].fetch_add(n * size as i64, Ordering::Relaxed);
        s.blocks[c].fetch_add(n, Ordering::Relaxed);
    }

    /// A block of `old` bytes is `new` bytes now.
    #[inline]
    fn resized(&self, old: usize, new: usize) {
        let (a, b) = (class(old), class(new));
        if a == b {
            self.shards[shard()].bytes[a].fetch_add(new as i64 - old as i64, Ordering::Relaxed);
        } else {
            self.add(old, -1);
            self.add(new, 1);
        }
    }

    /// The live bytes and blocks (None: not counted). The shards are summed one at a time, so
    /// a block moving between them meanwhile can be off by its size for this sum.
    pub fn live(&self) -> Option<Live> {
        if self.state.load(Ordering::Relaxed) != ON {
            return None;
        }
        let mut live = Live::default();
        for c in 0..CLASSES.len() {
            let (mut bytes, mut blocks) = (0i64, 0i64);
            for s in &self.shards {
                bytes = bytes.wrapping_add(s.bytes[c].load(Ordering::Relaxed));
                blocks = blocks.wrapping_add(s.blocks[c].load(Ordering::Relaxed));
            }
            let (bytes, blocks) = (bytes.max(0) as u64, blocks.max(0) as u64);
            live.classes[c] = (bytes, blocks);
            live.bytes += bytes;
            live.blocks += blocks;
        }
        Some(live)
    }
}

impl Default for Counting {
    fn default() -> Self {
        Self::new()
    }
}

unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() && self.counting() {
            self.add(layout.size(), 1);
        }
        p
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() && self.counting() {
            self.add(layout.size(), 1);
        }
        p
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        System.dealloc(p, layout);
        if self.counting() {
            self.add(layout.size(), -1);
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = System.realloc(p, layout, new_size);
        if !q.is_null() && self.counting() {
            self.resized(layout.size(), new_size);
        }
        q
    }
}

/// XCL's live heap bytes and blocks (None: `XCL_ALLOC_COUNT=0`).
pub fn live() -> Option<Live> {
    crate::ALLOC.live()
}

/// The one line on the switch, at the run's start.
pub fn log_switch() {
    match live() {
        Some(l) => crate::xlog_info!("memory: XCL_ALLOC_COUNT=1 – XCL's own heap blocks are counted by size ({} MB in {} blocks so far; 0: not counted, read when the process starts)", l.bytes >> 20, l.blocks),
        None => crate::xlog_info!("memory: XCL_ALLOC_COUNT=0 – XCL's own heap blocks are not counted (the memory report's process heaps lump XCL with the title and the driver)"),
    }
}

/// `live` by size class for a log line: "up to 64 B 12 MB (300000), …".
pub fn classes_text(l: &Live) -> String {
    CLASSES.iter().zip(l.classes).map(|(name, (bytes, blocks))| format!("{name} {} MB ({blocks})", bytes >> 20)).collect::<Vec<_>>().join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alloc_realloc_and_free_keep_the_sums_exact() {
        let a = Counting::with_state(ON);
        unsafe {
            let l = Layout::from_size_align(40, 8).unwrap();
            let p = a.alloc(l);
            let z = a.alloc_zeroed(Layout::from_size_align(5000, 64).unwrap());
            assert!(!p.is_null() && !z.is_null());
            assert_eq!(std::slice::from_raw_parts(z, 5000).iter().copied().max(), Some(0));
            let live = a.live().unwrap();
            assert_eq!((live.bytes, live.blocks), (5040, 2));
            assert_eq!(live.classes[0], (40, 1));
            assert_eq!(live.classes[2], (5000, 1));
            // larger, within the class, then into another class, then smaller again
            let p = a.realloc(p, l, 60);
            assert_eq!(a.live().unwrap().classes[0], (60, 1));
            let p = a.realloc(p, Layout::from_size_align(60, 8).unwrap(), 2_000_000);
            let live = a.live().unwrap();
            assert_eq!((live.classes[0], live.classes[4]), ((0, 0), (2_000_000, 1)));
            let p = a.realloc(p, Layout::from_size_align(2_000_000, 8).unwrap(), 100);
            let live = a.live().unwrap();
            assert_eq!((live.bytes, live.blocks, live.classes[1]), (5100, 2, (100, 1)));
            a.dealloc(p, Layout::from_size_align(100, 8).unwrap());
            a.dealloc(z, Layout::from_size_align(5000, 64).unwrap());
        }
        assert_eq!(a.live(), Some(Live::default()));
    }

    #[test]
    fn threads_counting_at_once_sum_exactly() {
        let a = Counting::with_state(ON);
        const THREADS: usize = 8;
        const N: usize = 2000;
        let kept: Vec<(usize, Layout)> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..THREADS)
                .map(|t| {
                    let a = &a;
                    s.spawn(move || unsafe {
                        let mut kept = Vec::with_capacity(N);
                        for i in 0..N {
                            let l = Layout::from_size_align(1 + (i * 37 + t) % 3000, 8).unwrap();
                            let p = a.alloc(l);
                            if i % 2 == 0 {
                                a.dealloc(p, l);
                            } else {
                                kept.push((p as usize, l));
                            }
                        }
                        kept
                    })
                })
                .collect();
            threads.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        let want: u64 = (0..THREADS).flat_map(|t| (0..N).filter(|i| i % 2 == 1).map(move |i| (1 + (i * 37 + t) % 3000) as u64)).sum();
        let live = a.live().unwrap();
        assert_eq!((live.bytes, live.blocks), (want, (THREADS * N / 2) as u64));
        for (p, l) in kept {
            unsafe { a.dealloc(p as *mut u8, l) };
        }
        assert_eq!(a.live(), Some(Live::default()));
    }

    #[test]
    fn off_counts_nothing_and_the_switch_reads_zero_only() {
        let a = Counting::with_state(OFF);
        unsafe {
            let l = Layout::from_size_align(100, 8).unwrap();
            let p = a.alloc(l);
            a.dealloc(p, l);
        }
        assert_eq!(a.live(), None);
        let w = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        assert!(value_is_off(&w("0")) && value_is_off(&w(" 0\t")));
        assert!(!value_is_off(&w("1")) && !value_is_off(&w("")) && !value_is_off(&w("00")) && !value_is_off(&w("off")));
        assert_eq!((class(64), class(65), class(1024), class(65536), class(1 << 20), class((1 << 20) + 1)), (0, 1, 1, 2, 3, 4));
    }

    #[test]
    fn the_process_allocator_counts_by_default() {
        // (the test process starts without XCL_ALLOC_COUNT unless a run sets it)
        if std::env::var_os("XCL_ALLOC_COUNT").is_some() {
            return;
        }
        assert!(live().is_some(), "counted by default");
        let v: Vec<u8> = Vec::with_capacity(64 << 20);
        let after = live().unwrap();
        assert!(after.classes[4].1 >= 1 && after.classes[4].0 >= 64 << 20, "a 64 MB block alive is counted: {after:?}");
        drop(v);
    }
}

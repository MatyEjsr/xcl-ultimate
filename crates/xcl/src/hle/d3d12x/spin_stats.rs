//! `XCL_SPIN_STATS` (`1`; `2` pixel shaders too; off by default): what the direct DXIL programs counted
//! on the GPU in their io block's trap-temp words (`recomp::IO_STATS`, `recomp::emit::spin_stats_wanted`),
//! read back once the GPU is done with the block and listed after the GPU-times table, a line for
//! each of its top programs.
//!
//! The io blocks are in the recording's unified memory, which the CPU reads as the GPU wrote it
//! (unless the GPU works on a copy: a sparse window, a shadowed one – those are not noted). A
//! recording notes each io block it binds for a compute dispatch or a two-pass stage
//! (`note_io`), under its PC allocator; when that allocator is reset (`console_list::allocator_reset`,
//! before the blocks are freed) the GPU is done with them and their words are added to their
//! program's totals (`fold_allocator`). An io block of a recording submitted twice counts twice.
//! Only the direct translator's programs count; an HLSL-path program reports nothing.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::gpu::recomp::{IO_MESH_STATS_EXTRA, IO_STATS};

/// Which io block of a call: what its words mean.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) enum Pass {
    /// a compute dispatch's
    Compute,
    /// a two-pass draw's compute pass (the console mesh or geometry program)
    MeshCompute,
    /// a two-pass draw's mesh pass (XCL's record reader and the pixel shader)
    MeshPass,
}

/// io blocks noted and not yet read, at most (past it, new ones are not noted and counted)
const NOTES_MOST: usize = 1 << 16;

#[derive(Default)]
struct State {
    /// allocator → (io block, program key, pass)
    pending: HashMap<usize, Vec<(usize, u64, Pass)>>,
    noted: usize,
    /// io blocks not noted (`NOTES_MOST`)
    dropped: u64,
    totals: HashMap<(u64, Pass), Totals>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// A program's counts over its calls read back.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Totals {
    pub calls: u64,
    /// compute block: exchange waits to the bound, barrier waits to the bound, desyncs, loop-entry
    /// caps, lane budgets. Mesh-pass block: the five words as they are (triangles dropped as
    /// invalid, records marked bad (a dead pair, a desync, a barrier wait run out), headers over the
    /// maximum, PS waves out of their loop budget (`XCL_SPIN_STATS=2`), triangles kept).
    pub sums: [u64; 5],
    /// compute block: the first exchange-bound site and the first desync seen (0: none)
    pub sites: [u32; 2],
    /// mesh-pass block (`IO_MESH_STATS_EXTRA`): triangles kept that are huge on screen (every
    /// corner in front, more than half a screen of area) and that cross w = 0
    pub huge: u64,
    pub straddle: u64,
    /// mesh-pass block: the most triangles one call kept, and the most huge ones of one call
    /// (a few calls that cost far more than the others: is it their triangles?)
    pub most_kept: u32,
    pub most_huge: u32,
}

impl Totals {
    /// Adds one call's five io words of a `pass` block.
    pub(super) fn add(&mut self, pass: Pass, w: [u32; 5]) {
        self.calls += 1;
        let add: [u64; 5] = match pass {
            Pass::MeshPass => w.map(u64::from),
            Pass::Compute | Pass::MeshCompute => [w[0] as u64, (w[1] & 0xFFFF) as u64, (w[1] >> 16) as u64, (w[2] & 0xFFFF) as u64, (w[2] >> 16) as u64],
        };
        for (s, a) in self.sums.iter_mut().zip(add) {
            *s += a;
        }
        if pass != Pass::MeshPass {
            for (site, v) in self.sites.iter_mut().zip([w[3], w[4]]) {
                if *site == 0 {
                    *site = v;
                }
            }
        } else {
            self.most_kept = self.most_kept.max(w[4]);
        }
    }

    /// Adds one mesh-pass call's two extra words (`IO_MESH_STATS_EXTRA`: huge, crossing w = 0).
    pub(super) fn add_mesh_extra(&mut self, x: [u32; 2]) {
        self.huge += u64::from(x[0]);
        self.straddle += u64::from(x[1]);
        self.most_huge = self.most_huge.max(x[0]);
    }
}

/// The program key of pipeline `pso` as the GPU-times table names programs: its console CS / MS
/// (or VS) dump hash when known, the pipeline otherwise.
fn key_of(pso: usize) -> u64 {
    match super::real::pso_shaders(super::pso_async::resolve(pso)) {
        Some((a, _)) if a != 0 => a,
        _ => pso as u64,
    }
}

/// A recording on PC allocator `allocator` bound the io block at `io` for a `pass` of pipeline
/// `pso` (the title's, as the GPU-times hooks get it).
pub(super) fn note_io(allocator: usize, io: usize, pso: usize, pass: Pass) {
    if allocator == 0 || io == 0 || !crate::gpu::recomp::emit::spin_stats_wanted() {
        return;
    }
    // (the GPU writes a copy of a sparse or shadowed window: nothing to read here)
    if crate::gpu::uma::get().is_some_and(|u| u.is_gpu_copy(io)) {
        return;
    }
    let key = key_of(pso);
    let mut g = STATE.lock().unwrap();
    let st = g.get_or_insert_with(State::default);
    if st.noted >= NOTES_MOST {
        st.dropped += 1;
        return;
    }
    st.noted += 1;
    st.pending.entry(allocator).or_default().push((io, key, pass));
}

/// The GPU is done with what recordings on `allocator` put in unified memory (it is about to be
/// freed): their io blocks' stats words go into their programs' totals.
pub fn fold_allocator(allocator: usize) {
    fold_with(allocator, &|io| {
        let p = io as *const u32;
        // SAFETY: the block is the recording's, still held until the reset that calls this
        let w = |k: usize| unsafe { std::ptr::read_volatile(p.add(k)) };
        (IO_STATS.map(w), IO_MESH_STATS_EXTRA.map(w))
    });
}

/// `read`: an io block's five stats words and its two mesh-pass words (`IO_MESH_STATS_EXTRA`,
/// another value in a compute block: read only for a mesh pass).
fn fold_with(allocator: usize, read: &dyn Fn(usize) -> ([u32; 5], [u32; 2])) {
    let mut g = STATE.lock().unwrap();
    let Some(st) = g.as_mut() else { return };
    let Some(notes) = st.pending.remove(&allocator) else { return };
    st.noted -= notes.len();
    for (io, key, pass) in notes {
        let (w, x) = read(io);
        let t = st.totals.entry((key, pass)).or_default();
        t.add(pass, w);
        if pass == Pass::MeshPass {
            t.add_mesh_extra(x);
        }
    }
}

/// The totals of the program with key `key` (`key_of`) in `pass`, if any call of it was read.
pub(super) fn of(key: u64, pass: Pass) -> Option<Totals> {
    STATE.lock().unwrap().as_ref()?.totals.get(&(key, pass)).copied()
}

/// io blocks that were not noted (`NOTES_MOST`)
pub(super) fn dropped() -> u64 {
    STATE.lock().unwrap().as_ref().map_or(0, |s| s.dropped)
}

/// Starts the totals afresh (after a report).
pub(super) fn reset_totals() {
    if let Some(st) = STATE.lock().unwrap().as_mut() {
        st.totals.clear();
        st.dropped = 0;
    }
}

/// A packed site of the compute block (`recomp::IO_STATS` word 3): the instruction and the
/// meeting number.
fn site_text(w: u32) -> Option<String> {
    (w & 0x8000_0000 != 0).then(|| format!("pc {:#x}, meeting {}", ((w >> 12) & 0x7_FFFF) << 2, w & 0xFFF))
}

/// A packed desync (word 4): the two halves' instructions.
fn desync_text(w: u32) -> Option<String> {
    (w != 0).then(|| format!("pc {:#x} met {:#x}", (w >> 16) << 2, (w & 0xFFFF) << 2))
}

/// What `t` says of a `pass` block, in words.
pub(super) fn text(pass: Pass, t: &Totals) -> String {
    let [a, b, c, d, e] = t.sums;
    match pass {
        Pass::MeshPass => format!(
            "{} calls; triangles kept {e} (most in one call {}), dropped as invalid {a}; of those kept, huge on screen {} (most in one call {}), crossing w = 0 {}; records marked bad {b}; headers over the maximum {c}; PS waves out of their loop budget {d} (XCL_SPIN_STATS=2 only)",
            t.calls, t.most_kept, t.huge, t.most_huge, t.straddle
        ),
        Pass::Compute | Pass::MeshCompute => {
            let site = site_text(t.sites[0]).map_or(String::new(), |s| format!(" (first at {s})"));
            let desync = desync_text(t.sites[1]).map_or(String::new(), |s| format!(" ({s})"));
            format!("{} calls; exchange waits to the bound {a}{site}; desynced meetings {c}{desync}; barrier waits to the bound {b}; loop entries out of passes {d}, lanes out of budget {e}", t.calls)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The compute block's words: counts split in halves, the first sites kept; the mesh pass's
    /// as they are.
    #[test]
    fn packed_words_decode() {
        let mut t = Totals::default();
        let site = 0x8000_0000 | ((0x1a4 >> 2) << 12) | 7;
        let desync = ((0x1a4u32 >> 2) << 16) | (0x1c0 >> 2);
        t.add(Pass::MeshCompute, [2, (3 << 16) | 1, (5 << 16) | 4, site, desync]);
        t.add(Pass::MeshCompute, [1, 0, 0, 0x8000_0001, 0x10001]);
        assert_eq!(t.calls, 2);
        assert_eq!(t.sums, [3, 1, 3, 4, 5]);
        assert_eq!(t.sites, [site, desync]);
        let s = text(Pass::MeshCompute, &t);
        assert!(s.contains("exchange waits to the bound 3 (first at pc 0x1a4, meeting 7)"), "{s}");
        assert!(s.contains("desynced meetings 3 (pc 0x1a4 met 0x1c0)"), "{s}");
        assert!(s.contains("barrier waits to the bound 1") && s.contains("loop entries out of passes 4, lanes out of budget 5"), "{s}");
        let mut none = Totals::default();
        none.add(Pass::Compute, [0; 5]);
        let s = text(Pass::Compute, &none);
        assert!(!s.contains("first at") && !s.contains(" met "), "{s}");
        let mut m = Totals::default();
        m.add(Pass::MeshPass, [1, 2, 3, 4, 70_000]);
        assert_eq!(m.sums, [1, 2, 3, 4, 70_000]);
        assert!(text(Pass::MeshPass, &m).contains("triangles kept 70000 (most in one call 70000), dropped as invalid 1"));
    }

    /// A mesh pass's extra words: huge and w-crossing triangles summed, the most of one call kept
    /// (kept and huge), and named in the line.
    #[test]
    fn mesh_pass_extra_words_and_maxima() {
        let mut m = Totals::default();
        m.add(Pass::MeshPass, [0, 0, 0, 0, 40]);
        m.add_mesh_extra([3, 1]);
        m.add(Pass::MeshPass, [0, 0, 0, 0, 900]);
        m.add_mesh_extra([1, 5]);
        assert_eq!((m.huge, m.straddle, m.most_kept, m.most_huge), (4, 6, 900, 3));
        let s = text(Pass::MeshPass, &m);
        assert!(s.contains("triangles kept 940 (most in one call 900)"), "{s}");
        assert!(s.contains("huge on screen 4 (most in one call 3), crossing w = 0 6"), "{s}");
    }

    /// An allocator's reset reads the io blocks noted under it, and only those.
    #[test]
    fn fold_reads_the_blocks_of_its_allocator() {
        let blocks: Vec<Vec<u32>> = (0..3).map(|i| {
            let mut v = vec![0u32; 128];
            v[IO_STATS[0]] = i + 1;
            v[IO_STATS[4]] = 10 * (i + 1);
            v[IO_MESH_STATS_EXTRA[0]] = i + 2;
            v
        }).collect();
        let at = |i: usize| blocks[i].as_ptr() as usize;
        let read = |io: usize| {
            let p = io as *const u32;
            (IO_STATS.map(|k| unsafe { *p.add(k) }), IO_MESH_STATS_EXTRA.map(|k| unsafe { *p.add(k) }))
        };
        // (keys of this test's own: the state is the process's)
        let (key, other) = (0x5717_0000_0000_0001u64, 0x5717_0000_0000_0002u64);
        {
            let mut g = STATE.lock().unwrap();
            let st = g.get_or_insert_with(State::default);
            st.noted += 3;
            st.pending.entry(0x5717_a).or_default().extend([(at(0), key, Pass::MeshPass), (at(1), key, Pass::MeshPass)]);
            st.pending.entry(0x5717_b).or_default().push((at(2), other, Pass::Compute));
        }
        fold_with(0x5717_a, &read);
        let t = of(key, Pass::MeshPass).expect("folded");
        assert_eq!((t.calls, t.sums[0], t.sums[4]), (2, 3, 30));
        assert_eq!((t.huge, t.most_huge, t.most_kept), (5, 3, 20));
        assert!(of(other, Pass::Compute).is_none(), "another allocator's block is read at its own reset");
        fold_with(0x5717_b, &read);
        assert_eq!(of(other, Pass::Compute).map(|t| (t.sums[0], t.huge)), Some((3, 0)), "a compute block's thread-limit slots are not mesh-pass words");
        fold_with(0x5717_b, &read);
        assert_eq!(of(other, Pass::Compute).map(|t| t.calls), Some(1), "read once");
    }
}

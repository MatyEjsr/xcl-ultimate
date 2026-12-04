//! Diagnostic: how often XCL leaves the GPU reading zeros where the title has data, or drops what
//! the GPU writes, by path. One relaxed add where it happens; a line every 10 s, from a thread of
//! its own started at the first count, and only when a count moved since the last line.

use std::sync::atomic::{AtomicU64, Ordering};

/// The paths counted (`NAMES`: what the line calls each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Zero {
    /// sparse-window tiles with no video memory (`XCL_SPARSE_LAZY`) whose CPU bytes were not
    /// sent at a submit for want of video memory: the GPU reads zeros there until there is some
    LazyStarved,
    /// sparse-window tiles still to map when `ensure_mapped` found no video memory and stopped
    MapStopped,
    /// GPU-view tiles left without video memory (`XCL_MIRROR_MB`, or none to be had)
    ViewRefused,
    /// sparse-window tiles the title's lists write on the GPU that got no video memory
    /// (`XCL_SPARSE_LAZY`): what the GPU writes there goes nowhere
    LazyWrites,
    /// groups of texture levels (`XCL_TEXTURE_LEVEL_PAGES`) that got no pages with their texels
    LevelsUnmapped,
    /// GPU-owned textures placed neither on the title's pages nor in an arena: a resource of their
    /// own, which textures over the same title memory do not see
    PlaceFallback,
    /// own tiles listed late over committed pages (`sparse::committed_home`, a placed buffer over
    /// an unlisted tile) still without video memory at a submit: the GPU reads zeros where the
    /// CPU has bytes until they get some
    HomeOwed,
    /// own tiles given up under a texture (`XCL_SPARSE_TEXTURE_DEDUP`) whose texture went: until
    /// the next submit gives them video memory and their bytes, the GPU reads zeros there
    TextureGone,
}

const PATHS: usize = 8;
const NAMES: [&str; PATHS] = [
    "lazy tiles starved",
    "tiles left unmapped",
    "GPU-view tiles refused",
    "GPU writes to tiles without memory",
    "level groups without pages",
    "GPU-owned textures off the title's pages",
    "tiles listed late still owed their bytes",
    "tiles under a texture that went",
];

static COUNTS: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];

/// `n` more of `path` (nothing for 0).
pub(super) fn note(path: Zero, n: u64) {
    if n == 0 {
        return;
    }
    COUNTS[path as usize].fetch_add(n, Ordering::Relaxed);
    start();
}

fn counts() -> [u64; PATHS] {
    std::array::from_fn(|k| COUNTS[k].load(Ordering::Relaxed))
}

/// The line between two `counts` (None: none moved): each path that moved with how many in the
/// last 10 s, then the totals so far.
fn line(now: &[u64; PATHS], before: &[u64; PATHS]) -> Option<String> {
    let moved: Vec<String> = (0..PATHS)
        .filter(|&k| now[k] > before[k])
        .map(|k| format!("{} {}", now[k] - before[k], NAMES[k]))
        .collect();
    if moved.is_empty() {
        return None;
    }
    let totals: Vec<String> = (0..PATHS).filter(|&k| now[k] > 0).map(|k| format!("{} {}", now[k], NAMES[k])).collect();
    Some(format!("D3D12.X: the GPU reads zeros (10 s): {}; so far {}", moved.join(", "), totals.join(", ")))
}

/// `line` every 10 s on a thread of its own (once).
fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("xcl-zero-paths".into()).spawn(|| {
            let mut before = [0u64; PATHS];
            loop {
                std::thread::sleep(std::time::Duration::from_secs(10));
                let now = counts();
                if let Some(l) = line(&now, &before) {
                    crate::xlog_warn!("{l}");
                }
                before = now;
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_only_when_a_count_moved() {
        let before = [0, 3, 0, 0, 0, 1, 0, 0];
        assert_eq!(line(&before, &before), None);
        let now = [2, 3, 0, 0, 0, 1, 0, 0];
        let l = line(&now, &before).unwrap();
        assert!(l.contains(": 2 lazy tiles starved; so far "), "{l}");
        assert!(l.ends_with("so far 2 lazy tiles starved, 3 tiles left unmapped, 1 GPU-owned textures off the title's pages"), "{l}");
    }

    #[test]
    fn every_path_has_its_name() {
        assert_eq!(Zero::TextureGone as usize + 1, PATHS);
        assert_eq!(NAMES.len(), PATHS);
    }
}

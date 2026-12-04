//! `XCL_HANG_FALLBACK`: the console shaders that were in flight when the GPU hung take the
//! HLSL path in the next runs instead of the direct DXIL translator.
//!
//! When the device is removed (hung, reset, removed, a driver error) XCL ends the title
//! (`real::stop_if_device_removed`). Before that it writes the console shaders of the draws and
//! dispatches it recorded last (`watch::remember_hang`: those of its last frames that took a
//! direct DXIL path, at most `MAX_PER_HANG`) to `hang-fallback.txt` in the title's cache folder
//! (beside the shared translation cache when there is no title). At its start a run reads the
//! file once (`listed`), logs a line for each shader in it, and translates those compute,
//! vertex and pixel shaders through the HLSL path: a direct DXIL translation XCL gets wrong in a
//! way that hangs the GPU then cannot hang it again, at the price of the HLSL path's slower
//! compile. Their translations are kept under an identity of their own (`identity`), so a
//! direct DXIL entry of the same bytes in the translation cache is not taken for them.
//!
//! The file is text: a line `<kind> <hash>` per shader, the kind `cs`, `vs` or `ps` (optional)
//! and the hash the 16 hex digits of the shader's dump name; `#` starts a comment. Lines of
//! another form are left out, as is everything past its first `MAX_FILE_BYTES`; it keeps the
//! last `MAX_ENTRIES` shaders. Deleting it (or a line of it) gives the shaders back to the
//! direct translator. It is used only with `XCL_HANG_FALLBACK=1`; otherwise it is neither read nor
//! written.
//!
//! `XCL_HANG_FALLBACK_KEEP` (on; `=0` off): a listed shader that was running again at a later
//! hang is kept. Its line's comment counts the hangs it was running at (`# hangs=<n>`, which an
//! older build reads as a comment); it moves to the end of the file, and when the file is full
//! the shaders of one hang go first, those of more than one (at most `MAX_PINNED`) last. Off, a
//! listed shader is not written again and the oldest lines go first.

use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::Stage;

pub const FILE_NAME: &str = "hang-fallback.txt";
/// shaders the file keeps (the most recent ones)
pub const MAX_ENTRIES: usize = 256;
/// bytes of the file read: a file grown past it (by hand) is read up to here
pub const MAX_FILE_BYTES: usize = 64 << 10;
/// shaders one hang adds at most, from the ring's newest frames (`watch::remember_hang`)
pub const MAX_PER_HANG: usize = 32;
/// shaders one hang adds at most, from what the GPU was running
pub const MAX_PER_HANG_GPU: usize = 64;
/// shaders of more than one hang kept before those of one when the file is full, at most
pub const MAX_PINNED: usize = 128;

/// A shader of the file: its kind (`cs`, `vs`, `ps`, or empty) and the hash of its bytes
/// (`shader::fnv64`, the dump name's).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub kind: &'static str,
    pub hash: u64,
}

/// Whether the file is read and written: only with `XCL_HANG_FALLBACK=1` since own15 (the
/// world hang of a retail title came back with its shaders on the HLSL path too, so the list
/// only cost start-up compiles). Read once.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = opted_in(std::env::var("XCL_HANG_FALLBACK").ok().as_deref());
        crate::xlog_info!(
            "XCL_HANG_FALLBACK {}: {}",
            if on { "on" } else { "off" },
            if on { "the shaders running at a hang take the HLSL path in later runs" } else { "hang-fallback.txt is neither read nor written (=1: on)" }
        );
        on
    })
}

/// `XCL_HANG_FALLBACK`'s value: on only for `1`.
fn opted_in(v: Option<&str>) -> bool {
    v.is_some_and(|v| v.trim() == "1")
}

fn enabled_by(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

/// Whether a listed shader running again at a hang is kept (`XCL_HANG_FALLBACK_KEEP=0`: no).
/// Read once.
pub fn keep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled_by(std::env::var("XCL_HANG_FALLBACK_KEEP").ok().as_deref());
        crate::xlog_info!(
            "XCL_HANG_FALLBACK_KEEP {}: {}",
            if on { "on" } else { "off" },
            if on { "a listed shader running again at a hang is kept, with the hangs it was running at" } else { "a listed shader is not written again" }
        );
        on
    })
}

/// The title's file: in its cache folder (each title has its own), else beside the translation
/// cache.
pub fn path() -> PathBuf {
    match crate::state::boot() {
        Some(boot) => boot.cache_dir().join(FILE_NAME),
        None => super::dxc::cache_dir().join(FILE_NAME),
    }
}

fn kind_of(word: &str) -> Option<&'static str> {
    match word {
        "cs" => Some("cs"),
        "vs" => Some("vs"),
        "ps" => Some("ps"),
        _ => None,
    }
}

/// A hash as the file has it: exactly 16 hex digits.
fn hash_of(word: &str) -> Option<u64> {
    (word.len() == 16 && word.bytes().all(|b| b.is_ascii_hexdigit())).then(|| u64::from_str_radix(word, 16).ok()).flatten()
}

/// The shaders of the file's text, oldest first, each once (at its last line), at most the last
/// `MAX_ENTRIES`; lines of another form are left out. (The tests: `parse_counts` without the
/// counts, as an older build reads the file.)
#[cfg(test)]
pub fn parse(text: &str) -> Vec<Entry> {
    parse_counts(text).into_iter().map(|(e, _)| e).collect()
}

/// `parse` with the hangs each shader was running at (its line's `# hangs=<n>`; 1 without one).
pub fn parse_counts(text: &str) -> Vec<(Entry, u32)> {
    let mut out: Vec<(Entry, u32)> = Vec::new();
    for line in text.lines() {
        let (line, comment) = line.split_once('#').unwrap_or((line, ""));
        let words: Vec<&str> = line.split_whitespace().collect();
        let entry = match words[..] {
            [h] => hash_of(h).map(|hash| Entry { kind: "", hash }),
            [k, h] => kind_of(k).zip(hash_of(h)).map(|(kind, hash)| Entry { kind, hash }),
            _ => None,
        };
        if let Some(e) = entry {
            let hangs = comment.split_whitespace().find_map(|w| w.strip_prefix("hangs=")).and_then(|n| n.parse::<u32>().ok()).filter(|&n| n >= 1).unwrap_or(1);
            out.retain(|o| o.0.hash != e.hash);
            out.push((e, hangs));
        }
    }
    let cut = out.len().saturating_sub(MAX_ENTRIES);
    out.drain(..cut);
    out
}

/// `old` with the shaders of a hang added: `new` after it with one hang (a shader already in
/// `old` moves to its place, a hang more), and with `keep` each of `seen_again` (listed ones that
/// were running again) moved to the end with a hang more. At most `MAX_ENTRIES`: past them the
/// oldest of one hang go first, then the oldest of all (with `keep`, those of more hangs past
/// `MAX_PINNED` of them; without, the oldest).
pub fn merge(mut old: Vec<(Entry, u32)>, new: &[Entry], seen_again: &[Entry], keep: bool) -> Vec<(Entry, u32)> {
    let again: &[Entry] = if keep { seen_again } else { &[] };
    for e in again.iter().chain(new) {
        let hangs = old.iter().position(|o| o.0.hash == e.hash).map_or(0, |k| old.remove(k).1);
        old.push((e.clone(), hangs + 1));
    }
    while old.len() > MAX_ENTRIES {
        let pinned = old.iter().filter(|o| o.1 >= 2).count();
        let k = if !keep || pinned > MAX_PINNED { 0 } else { old.iter().position(|o| o.1 < 2).unwrap_or(0) };
        old.remove(k);
    }
    old
}

/// The file's text for `entries` (with the hangs each was running at).
pub fn format(entries: &[(Entry, u32)]) -> String {
    let mut s = String::from(
        "# XCL_HANG_FALLBACK: console shaders the GPU was running when it hung. They take the HLSL\n\
         # path instead of direct DXIL; delete a line (or the file) to give one back to it.\n",
    );
    for (e, hangs) in entries {
        if e.kind.is_empty() {
            s.push_str(&format!("{:016x}  # hangs={hangs}\n", e.hash));
        } else {
            s.push_str(&format!("{} {:016x}  # hangs={hangs}\n", e.kind, e.hash));
        }
    }
    s
}

/// The shaders of the file at `path` (none when there is none): its first `MAX_FILE_BYTES`.
pub fn read(path: &Path) -> Vec<Entry> {
    read_counts(path).into_iter().map(|(e, _)| e).collect()
}

/// `read` with the hangs each shader was running at.
pub fn read_counts(path: &Path) -> Vec<(Entry, u32)> {
    let Ok(f) = std::fs::File::open(path) else { return Vec::new() };
    let mut bytes = Vec::new();
    if f.take(MAX_FILE_BYTES as u64).read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    parse_counts(&String::from_utf8_lossy(&bytes))
}

/// The hashes the file listed at this run's start (read once; empty with `XCL_HANG_FALLBACK=0`),
/// with a line in the log for each.
fn listed() -> &'static HashSet<u64> {
    static LISTED: OnceLock<HashSet<u64>> = OnceLock::new();
    LISTED.get_or_init(|| {
        if !enabled() {
            return HashSet::new();
        }
        let path = path();
        let entries = read(&path);
        for e in &entries {
            crate::xlog_info!(
                "[SHADER] XCL_HANG_FALLBACK: {}{:016x} takes the HLSL path, not direct DXIL (in flight when the GPU hung; {})",
                if e.kind.is_empty() { String::new() } else { format!("{} ", e.kind) },
                e.hash,
                path.display()
            );
        }
        entries.into_iter().map(|e| e.hash).collect()
    })
}

/// Whether `hash` of a shader for `stage` is in `set`: only compute, vertex and pixel shaders
/// change paths.
fn takes_hlsl_in(set: &HashSet<u64>, hash: u64, stage: Stage) -> bool {
    matches!(stage, Stage::Compute | Stage::Vertex | Stage::Pixel) && set.contains(&hash)
}

/// Whether the shader of dump hash `hash` was listed in the file at this run's start (it takes
/// the HLSL path; an enormous compute program stays direct DXIL).
pub fn is_listed(hash: u64) -> bool {
    enabled() && listed().contains(&hash)
}

/// Whether the console shader `blob` for `stage` takes the HLSL path because it was in flight
/// at an earlier GPU hang.
pub fn takes_hlsl(blob: &[u8], stage: Stage) -> bool {
    let set = listed();
    !set.is_empty() && takes_hlsl_in(set, crate::gpu::shader::fnv64(blob), stage)
}

/// The translated cache's identity for a shader that `takes_hlsl`: not `ident`, whose entry
/// may hold its direct DXIL (0 stays 0: no cache).
pub fn identity(ident: u64) -> u64 {
    if ident == 0 {
        return 0;
    }
    super::translated::identity_for(&format!("{ident:016x}"), "xcl-hang-fallback-hlsl")
}

/// Adds the shaders running at a hang to the title's file, once a process: `new` (at most
/// `MAX_PER_HANG_GPU`; the caller caps them as their source wants) and, with `keep`, the listed
/// ones of `seen_again` (`merge`). Returns the file, how many shaders it holds now, and the hangs
/// of each of `seen_again` there; nothing with `XCL_HANG_FALLBACK=0` or nothing to write.
pub fn remember(new: &[Entry], seen_again: &[Entry]) -> Result<Option<(PathBuf, usize, Vec<u32>)>, String> {
    static DONE: AtomicBool = AtomicBool::new(false);
    let keep = keep();
    if !enabled() || (new.is_empty() && (seen_again.is_empty() || !keep)) || DONE.swap(true, Ordering::AcqRel) {
        return Ok(None);
    }
    let path = path();
    let all = remember_in(&path, &new[..new.len().min(MAX_PER_HANG_GPU)], seen_again, keep)?;
    let hangs = seen_again.iter().map(|e| all.iter().find(|o| o.0.hash == e.hash).map_or(0, |o| o.1)).collect();
    Ok(Some((path, all.len(), hangs)))
}

fn remember_in(path: &Path, new: &[Entry], seen_again: &[Entry], keep: bool) -> Result<Vec<(Entry, u32)>, String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let all = merge(read_counts(path), new, seen_again, keep);
    // a whole file or none: written beside it, then put in its place
    let tmp = path.with_extension("txt.tmp");
    std::fs::write(&tmp, format(&all)).map_err(|e| format!("{}: {e}", tmp.display()))?;
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("{}: {e}", path.display()));
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: u64 = 0x0f7a_b643_0000_0001;
    const B: u64 = 0x1a83_16c9_0000_0002;

    #[test]
    fn the_file_lists_shaders_and_leaves_junk_out() {
        let text = "# a comment\n\
                    cs 0f7ab64300000001\r\n\
                    1a8316c900000002   # a hash alone\n\
                    cs 0f7ab643\n\
                    xs 3f530f5b00000003\n\
                    cs 3f530f5b0000000g\n\
                    ps 3f530f5b00000003 extra\n\
                    cs 3f530f5b000000030\n\
                    \n\
                    vs  64021c4c00000004\n";
        assert_eq!(
            parse(text),
            vec![Entry { kind: "cs", hash: A }, Entry { kind: "", hash: B }, Entry { kind: "vs", hash: 0x6402_1c4c_0000_0004 }]
        );
        assert_eq!(parse(""), vec![]);
        assert_eq!(parse("\u{0}\u{1}garbage\n\u{fffd}"), vec![]);
    }

    #[test]
    fn a_shader_is_listed_once_at_its_last_line_and_the_file_keeps_the_last_ones() {
        let text = format!("cs {A:016x}\nps {B:016x}\ncs {A:016x}\n");
        assert_eq!(parse(&text), vec![Entry { kind: "ps", hash: B }, Entry { kind: "cs", hash: A }]);
        let many: String = (0..MAX_ENTRIES as u64 + 10).map(|h| format!("cs {h:016x}\n")).collect();
        let kept = parse(&many);
        assert_eq!(kept.len(), MAX_ENTRIES);
        assert_eq!(kept.first().map(|e| e.hash), Some(10));
        assert_eq!(kept.last().map(|e| e.hash), Some(MAX_ENTRIES as u64 + 9));
    }

    fn cs(hash: u64) -> Entry {
        Entry { kind: "cs", hash }
    }

    #[test]
    fn merging_adds_new_shaders_at_the_end_once() {
        let old = vec![(cs(A), 1), (cs(B), 1)];
        let merged = merge(old, &[cs(A), Entry { kind: "ps", hash: 7 }], &[], true);
        assert_eq!(merged, vec![(cs(B), 1), (cs(A), 2), (Entry { kind: "ps", hash: 7 }, 1)]);
        let full: Vec<(Entry, u32)> = (0..MAX_ENTRIES as u64).map(|hash| (cs(hash), 1)).collect();
        let merged = merge(full, &[cs(u64::MAX)], &[], true);
        assert_eq!(merged.len(), MAX_ENTRIES);
        assert_eq!((merged[0].0.hash, merged[MAX_ENTRIES - 1].0.hash), (1, u64::MAX));
    }

    #[test]
    fn the_hangs_a_shader_ran_at_are_kept_in_a_comment_older_builds_skip() {
        let text = format(&[(cs(A), 3), (Entry { kind: "", hash: B }, 1)]);
        assert_eq!(parse_counts(&text), vec![(cs(A), 3), (Entry { kind: "", hash: B }, 1)]);
        assert_eq!(parse(&text), vec![cs(A), Entry { kind: "", hash: B }], "the count is a comment");
        assert_eq!(parse_counts("cs 0f7ab64300000001\ncs 1a8316c900000002 # hangs=0\n"), vec![(cs(A), 1), (cs(B), 1)], "no count or a bad one: 1");
    }

    #[test]
    fn a_shader_running_again_is_kept_past_shaders_of_one_hang() {
        let old: Vec<(Entry, u32)> = (0..MAX_ENTRIES as u64).map(|hash| (cs(hash), 1)).collect();
        // the oldest was running again: it goes to the end with a hang more, outside `new`'s cap
        let mut all = merge(old, &[], &[cs(0)], true);
        assert_eq!(all.last(), Some(&(cs(0), 2)));
        for k in 0..300u64 {
            all = merge(all, &[cs(1000 + k)], &[], true);
        }
        assert_eq!(all.len(), MAX_ENTRIES);
        assert_eq!(all[0], (cs(0), 2), "kept past 300 shaders of one hang");
        // without XCL_HANG_FALLBACK_KEEP a listed shader is not counted and the oldest go first
        let old: Vec<(Entry, u32)> = (0..MAX_ENTRIES as u64).map(|hash| (cs(hash), if hash == 0 { 2 } else { 1 })).collect();
        let all = merge(old, &[cs(9999)], &[cs(5)], false);
        assert_eq!((all.len(), all[0].0.hash, all.last().cloned()), (MAX_ENTRIES, 1, Some((cs(9999), 1))));
        assert_eq!(all.iter().find(|o| o.0.hash == 5).map(|o| o.1), Some(1));
    }

    #[test]
    fn shaders_of_more_hangs_are_kept_up_to_their_bound() {
        let old: Vec<(Entry, u32)> = (0..MAX_ENTRIES as u64).map(|hash| (cs(hash), 2)).collect();
        let all = merge(old, &[cs(9999)], &[], true);
        assert_eq!(all.len(), MAX_ENTRIES);
        assert_eq!(all[0].0.hash, 1, "past MAX_PINNED the oldest go");
        assert_eq!(all.last(), Some(&(cs(9999), 1)));
        let pinned: Vec<(Entry, u32)> = (0..MAX_PINNED as u64).map(|hash| (cs(hash), 2)).chain((MAX_PINNED as u64..MAX_ENTRIES as u64).map(|hash| (cs(hash), 1))).collect();
        let all = merge(pinned, &[cs(9999)], &[], true);
        assert_eq!(all[0], (cs(0), 2), "up to MAX_PINNED are kept");
        assert!(!all.iter().any(|o| o.0.hash == MAX_PINNED as u64), "the oldest of one hang went");
    }

    #[test]
    fn the_written_file_reads_back_and_is_bounded() {
        let dir = std::env::temp_dir().join(format!("xcl-hang-fallback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(FILE_NAME);
        assert_eq!(read(&path), vec![], "no file");
        assert_eq!(remember_in(&path, &[Entry { kind: "cs", hash: A }], &[], true).unwrap().len(), 1);
        assert_eq!(remember_in(&path, &[Entry { kind: "ps", hash: B }], &[Entry { kind: "cs", hash: A }], true).unwrap().len(), 2);
        assert_eq!(read(&path), vec![Entry { kind: "cs", hash: A }, Entry { kind: "ps", hash: B }]);
        assert_eq!(read_counts(&path), vec![(Entry { kind: "cs", hash: A }, 2), (Entry { kind: "ps", hash: B }, 1)]);
        assert!(!path.with_extension("txt.tmp").exists(), "no temporary file left");
        // a file grown past its bound is read up to it
        let big: String = format!("cs {A:016x}\n") + &"#".repeat(MAX_FILE_BYTES) + &format!("\ncs {B:016x}\n");
        std::fs::write(&path, big).unwrap();
        assert_eq!(read(&path), vec![Entry { kind: "cs", hash: A }]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn listed_compute_vertex_and_pixel_shaders_take_the_hlsl_path() {
        let set: HashSet<u64> = [A].into_iter().collect();
        for stage in [Stage::Compute, Stage::Vertex, Stage::Pixel] {
            assert!(takes_hlsl_in(&set, A, stage), "{stage:?}");
            assert!(!takes_hlsl_in(&set, B, stage), "{stage:?}: not listed");
        }
        for stage in [Stage::Mesh, Stage::Geometry] {
            assert!(!takes_hlsl_in(&set, A, stage), "{stage:?} has no other path");
        }
        assert!(enabled_by(None) && enabled_by(Some("1")) && !enabled_by(Some("0")) && !enabled_by(Some(" 0 ")));
        assert!(!opted_in(None) && opted_in(Some("1")) && opted_in(Some(" 1 ")) && !opted_in(Some("0")));
    }

    #[test]
    fn a_listed_shader_has_its_own_translated_cache_identity() {
        assert_eq!(identity(0), 0, "no cache stays no cache");
        for ident in [1u64, 42, u64::MAX] {
            assert_ne!(identity(ident), ident);
            assert_ne!(identity(ident), 0);
            assert_eq!(identity(ident), identity(ident));
        }
        assert_ne!(identity(42), identity(43));
    }
}

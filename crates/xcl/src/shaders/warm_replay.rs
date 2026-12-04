//! A recipe can be left on disk only after a successful replay identified every
//! native blob it used. The render device still creates the live PSO on first use.
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::windows::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Interrupted writes or a damaged index fall back to ordinary preparation.
pub(crate) fn read_receipt<T: serde::de::DeserializeOwned>(path: &Path) -> Option<T> {
    let bytes = std::fs::read(path).ok()?;
    let (checksum, payload) = bytes.split_at_checked(8)?;
    if checksum != crate::gpu::shader::fnv64(payload).to_le_bytes() { return None; }
    serde_json::from_slice(payload).ok()
}

pub(crate) fn write_receipt<T: Serialize>(path: &Path, receipt: &T) -> bool {
    let Some(bytes) = receipt_bytes(receipt) else { return false };
    crate::hle::d3d12x::real::driver_cache::write(path, &bytes)
}

pub(crate) fn receipt_bytes<T: Serialize>(receipt: &T) -> Option<Vec<u8>> {
    let mut bytes = vec![0; 8];
    if serde_json::to_writer(&mut bytes, receipt).is_err() { return None; }
    let checksum = crate::gpu::shader::fnv64(&bytes[8..]).to_le_bytes();
    bytes[..8].copy_from_slice(&checksum);
    Some(bytes)
}

pub(crate) type Stamp = [u64; 3];
pub(crate) type Inventory = HashMap<String, Stamp>;

fn stamp(m: &std::fs::Metadata) -> Option<Stamp> {
    (m.is_file() && m.len() != 0 && m.file_attributes() & 0x400 == 0).then(|| [m.len(), m.creation_time(), m.last_write_time()])
}

pub(crate) fn driver_files(dir: &Path) -> Option<Inventory> {
    let mut files = Inventory::new();
    for e in std::fs::read_dir(dir).ok()? {
        let e = e.ok()?;
        let m = e.metadata().ok()?;
        if m.file_attributes() & 0x400 != 0 { continue; }
        let Some(stamp) = stamp(&m) else { continue };
        if let Ok(name) = e.file_name().into_string() {
            if name.ends_with(".pso") { files.insert(name, stamp); }
        }
    }
    Some(files)
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct File { name: String, stamp: Stamp }
type Recipes = HashMap<u64, Vec<File>>;

thread_local! { static CAPTURE: RefCell<Option<Vec<File>>> = const { RefCell::new(None) }; }

pub(super) fn capture(f: impl FnOnce() -> bool) -> (bool, Vec<File>) {
    CAPTURE.with(|slot| { *slot.borrow_mut() = Some(Vec::new()); });
    let success = f();
    let files = CAPTURE.with(|slot| slot.take().unwrap_or_default());
    (success, files)
}

/// Record only bytes accepted by the native driver that still occupy this cache file.
pub(crate) fn accepted(path: Option<&Path>, bytes: &[u8]) {
    CAPTURE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(files) = slot.as_mut() else { return };
        let verified = || {
            let path = path?;
            let before = stamp(&path.metadata().ok()?)?;
            if before[0] != bytes.len() as u64 || std::fs::read(path).ok()?.as_slice() != bytes { return None; }
            if stamp(&path.metadata().ok()?)? != before { return None; }
            Some(File { name: path.file_name()?.to_str()?.to_owned(), stamp: before })
        };
        if let Some(file) = verified() { files.push(file); }
    });
}

pub(super) struct Index {
    path: PathBuf,
    entries: Recipes,
    new: Mutex<Recipes>,
    /// a worker's shard of a v3 index (`open_shard`): only its new receipts are written, the
    /// parent merges them (`merge_shards`)
    shard: bool,
}

/// The v3 index of the verified recipes of a driver and translation (`native_key`) and memory
/// windows: by recipe (`gfx_records::payload_key`), whichever worker of whichever split built
/// it. (v2 was keyed by a digest of each worker's own recipe list too, so a history that grew
/// moved every recipe to another file and every receipt was missed.)
fn v3_name(native: u64, windows: u32) -> String {
    format!("warm-recipes-v3-{native:016x}-{windows:02x}.bin")
}

/// The prefix of the shards of `v3_name` (`…-{pid}.bin`).
fn v3_shard_prefix(native: u64, windows: u32) -> String {
    format!("warm-recipes-v3-{native:016x}-{windows:02x}-")
}

fn still_on_disk(entries: &mut Recipes, known: &Inventory) {
    entries.retain(|_, files| !files.is_empty() && files.iter().all(|f| known.get(&f.name) == Some(&f.stamp)));
}

/// The parent's side of the v3 index in `dir`: the worker shards of earlier passes are merged
/// into it and removed, receipts whose driver files changed or are gone are dropped, and the
/// recipes still verified come back (they need no worker). The index is rewritten only when it
/// changed.
pub(super) fn merge_shards(dir: &Path, known: &Inventory, native: u64, windows: u32) -> std::collections::HashSet<u64> {
    let path = dir.join(v3_name(native, windows));
    let mut entries: Recipes = read_receipt(&path).unwrap_or_default();
    let before = entries.len();
    let prefix = v3_shard_prefix(native, windows);
    let mut shards = Vec::new();
    let mut stale = 0;
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(name) = e.file_name().into_string() else { continue };
        if name.starts_with(&prefix) && name.ends_with(".bin") { shards.push(e.path()); }
        // (a shard of another driver, translation or windows no parent merges: gone after a day)
        else if is_v3_shard(&name) && e.metadata().and_then(|m| m.modified()).ok()
            .and_then(|t| t.elapsed().ok()).is_some_and(|age| age >= STALE_SHARD) && std::fs::remove_file(e.path()).is_ok() {
            stale += 1;
        }
    }
    if stale != 0 {
        crate::xlog_info!("PSO preparation: removed {stale} preload receipt shards older than a day of another driver, translation or memory windows");
    }
    let mut merged = false;
    for shard in &shards {
        // (a damaged or half-written shard gives nothing; its pipelines are built again)
        if let Some(part) = read_receipt::<Recipes>(shard) { entries.extend(part); merged = true; }
    }
    still_on_disk(&mut entries, known);
    if (merged || entries.len() != before) && !write_receipt(&path, &entries) {
        crate::xlog_warn!("PSO preparation: could not save the verified recipe index");
        return entries.into_keys().collect();
    }
    for shard in shards { let _ = std::fs::remove_file(shard); }
    entries.into_keys().collect()
}

/// How old a v3 shard of another key (`is_v3_shard`) may get before `merge_shards` removes it.
const STALE_SHARD: std::time::Duration = std::time::Duration::from_secs(24 * 3600);

/// A worker's shard of some v3 index (`warm-recipes-v3-{native}-{windows}-{pid}.bin`), not an
/// index (`v3_name`).
fn is_v3_shard(name: &str) -> bool {
    name.strip_prefix("warm-recipes-v3-").and_then(|rest| rest.strip_suffix(".bin")).is_some_and(|rest| rest.split('-').count() == 3)
}

/// Whether a graphics worker whose driver and translation give `key` writes a v3 shard: only when
/// it is the key its parent merges (`XCL_PRELOAD_RECEIPT_KEY`, `none` when the parent has none);
/// a shard under another key would never be merged. Without the variable (a worker started by
/// hand), as before.
pub(super) fn shard_key_matches(parent: Option<&str>, key: u64) -> bool {
    parent.is_none_or(|v| u64::from_str_radix(v.trim(), 16).ok() == Some(key))
}

/// The v2 indexes in `dir`, which no preparation reads once v3 is on.
pub(super) fn remove_v2(dir: &Path) -> usize {
    let mut n = 0;
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let Ok(name) = e.file_name().into_string() else { continue };
        if name.starts_with("warm-recipes-v2-") && name.ends_with(".bin") && std::fs::remove_file(e.path()).is_ok() { n += 1; }
    }
    n
}

impl Index {
    pub(super) fn open(dir: &Path, known: &Inventory, key: u64, windows: u32) -> Option<Self> {
        let path = dir.join(format!("warm-recipes-v2-{key:016x}-{windows:02x}.bin"));
        let mut entries: Recipes = read_receipt(&path).unwrap_or_default();
        still_on_disk(&mut entries, known);
        Some(Self { path, entries, new: Default::default(), shard: false })
    }

    /// A worker's view of the v3 index of `native` and `windows` (`v3_name`), whose new receipts
    /// go to a shard of its own (`…-{pid}.bin`) for the parent to merge: workers never write
    /// one file at once.
    pub(super) fn open_shard(dir: &Path, known: &Inventory, native: u64, windows: u32) -> Option<Self> {
        let mut entries: Recipes = read_receipt(&dir.join(v3_name(native, windows))).unwrap_or_default();
        still_on_disk(&mut entries, known);
        let path = dir.join(format!("{}{}.bin", v3_shard_prefix(native, windows), std::process::id()));
        Some(Self { path, entries, new: Default::default(), shard: true })
    }
    pub(super) fn can_defer(&self, hash: u64) -> bool { self.entries.contains_key(&hash) }
    pub(super) fn add(&self, hash: u64, files: Vec<File>, mesh: bool) {
        let complete = if mesh {
            let is_gfx = |name: &str| name.starts_with("gfx-") || name.starts_with("tp-ms-");
            files.len() == 2
                && files.iter().any(|f| is_gfx(&f.name))
                && files.iter().any(|f| !is_gfx(&f.name) && f.name.ends_with(".pso"))
        } else {
            files.len() == 1 && files[0].name.starts_with("gfx-")
        };
        if complete { self.new.lock().unwrap().insert(hash, files); }
    }
    pub(super) fn save(mut self) {
        let new = self.new.into_inner().unwrap();
        if new.is_empty() { return; }
        if self.shard { self.entries = new; } else { self.entries.extend(new); }
        if !write_receipt(&self.path, &self.entries) {
            crate::xlog_warn!("PSO preparation: could not save the verified recipe index");
        }
    }
}

pub(super) fn native_key(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) -> Option<u64> {
    native_key_of(crate::hle::d3d12x::real::preparation_driver_identity(dev)?)
}

/// `native_key` without a device, for the parent of the preparation workers: the adapter they
/// take (`XCL_ADAPTER`, else `adapter`), the same driver identity. The parent takes no adapter
/// itself (`note_vendor`): whether the driver-blob disk cache is on is asked for the workers'
/// vendor, so on AMD (off unless `XCL_PSO_DISK_CACHE=1`) no receipt of a run with it on counts.
pub(super) fn native_key_for_adapter(adapter: &str) -> Option<u64> {
    let (gpu, vendor) = crate::hle::d3d12x::real::preparation_driver_identity_and_vendor_for_adapter(adapter)?;
    if !crate::hle::d3d12x::real::driver_cache::enabled_for_vendor(vendor) { return None; }
    native_key_of(gpu)
}

fn native_key_of(gpu: u64) -> Option<u64> {
    let translation = crate::gpu::recomp::pso::translation_cache_identity();
    if translation == 0 || !crate::hle::d3d12x::real::driver_cache::enabled() { return None; }
    let cache = std::path::absolute(crate::gpu::recomp::dxc::cache_dir()).ok()?;
    Some(super::warm_blobs::digest(&(env!("XCL_NATIVE_PREPARATION_ID"), gpu, translation, cache, super::warm_settings_key())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_mesh_needs_both_unchanged_driver_files() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-mesh-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graphics = dir.join("tp-ms-test.pso");
        let compute = dir.join("tp-cs-test.pso");
        std::fs::write(&graphics, b"graphics").unwrap();
        std::fs::write(&compute, b"compute").unwrap();
        let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4).unwrap();
        let capture_passes = |compute_bytes: &[u8]| capture(|| {
            accepted(Some(&graphics), b"graphics");
            accepted(Some(&compute), compute_bytes);
            true
        }).1;
        let book = open();
        book.add(1, capture_passes(b"wrong"), true);
        book.add(2, capture_passes(b"compute"), true);
        book.save();
        assert!(!open().can_defer(1));
        assert!(open().can_defer(2));
        std::fs::remove_file(&compute).unwrap();
        assert!(!open().can_defer(2));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Workers write shards keyed by recipe only; the parent merges them whatever split made
    /// them, drops receipts whose files changed, and removes the shards.
    #[test]
    fn shards_merge_by_recipe_and_stale_receipts_drop() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-v3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (a, b) = (dir.join("gfx-a-1.pso"), dir.join("gfx-b-1.pso"));
        std::fs::write(&a, b"a").unwrap();
        std::fs::write(&b, b"b").unwrap();
        let known = driver_files(&dir).unwrap();
        assert!(merge_shards(&dir, &known, 7, 4).is_empty(), "no index yet");
        let built = |path: &Path, bytes: &'static [u8]| capture(|| { accepted(Some(path), bytes); true }).1;
        // (two workers of one split; the shard name carries the process id, so write them as two)
        let one = Index::open_shard(&dir, &known, 7, 4).unwrap();
        one.add(1, built(&a, b"a"), false);
        one.save();
        let first = dir.join(format!("{}{}.bin", v3_shard_prefix(7, 4), std::process::id()));
        std::fs::rename(&first, dir.join(format!("{}1.bin", v3_shard_prefix(7, 4)))).unwrap();
        let two = Index::open_shard(&dir, &known, 7, 4).unwrap();
        two.add(2, built(&b, b"b"), false);
        two.save();
        let verified = merge_shards(&dir, &known, 7, 4);
        assert_eq!(verified, [1, 2].into_iter().collect());
        assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(&v3_shard_prefix(7, 4))), "shards removed");
        assert!(Index::open_shard(&dir, &known, 7, 4).unwrap().can_defer(1), "a worker sees the merged index");
        assert!(merge_shards(&dir, &known, 8, 4).is_empty(), "another driver or translation");
        assert!(merge_shards(&dir, &known, 7, 1).is_empty(), "other windows");
        // a driver file that changed drops its receipt
        std::fs::write(&b, b"bb").unwrap();
        let known = driver_files(&dir).unwrap();
        assert_eq!(merge_shards(&dir, &known, 7, 4), [1].into_iter().collect());
        assert_eq!(merge_shards(&dir, &known, 7, 4), [1].into_iter().collect());
        std::fs::write(dir.join("warm-recipes-v2-0000000000000001-04.bin"), b"old").unwrap();
        assert_eq!(remove_v2(&dir), 1);
        // a shard of another key goes after a day; a young one, and another key's index, stay
        let other = |name: &str| dir.join(format!("{}{name}", v3_shard_prefix(9, 4)));
        std::fs::write(other("11.bin"), b"x").unwrap();
        std::fs::write(other("12.bin"), b"x").unwrap();
        std::fs::write(dir.join(v3_name(9, 4)), b"x").unwrap();
        let old = std::time::SystemTime::now() - STALE_SHARD - std::time::Duration::from_secs(60);
        std::fs::File::options().write(true).open(other("11.bin")).unwrap().set_modified(old).unwrap();
        std::fs::File::options().write(true).open(dir.join(v3_name(9, 4))).unwrap().set_modified(old).unwrap();
        merge_shards(&dir, &known, 7, 4);
        assert!(!other("11.bin").exists());
        assert!(other("12.bin").exists());
        assert!(dir.join(v3_name(9, 4)).exists(), "an index is not a shard");
        assert!(is_v3_shard("warm-recipes-v3-0000000000000007-04-123.bin"));
        assert!(!is_v3_shard(&v3_name(7, 4)));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A graphics worker keeps receipts only under its parent's key, or as before when started
    /// by hand.
    #[test]
    fn a_worker_writes_a_shard_only_under_its_parents_key() {
        assert!(shard_key_matches(None, 7));
        assert!(shard_key_matches(Some("0000000000000007"), 7));
        assert!(!shard_key_matches(Some("0000000000000008"), 7));
        assert!(!shard_key_matches(Some("none"), 7));
    }

    #[test]
    fn verified_mesh_accepts_driver_cache_gfx_and_compute_names() {
        let dir = std::env::temp_dir().join(format!("xcl-warm-mesh-real-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let graphics = dir.join("gfx-9b08d56cb6957a44-7984.pso");
        let compute = dir.join("56be0fb0629df03a-440f8-0-0b5a42b25d50e0ab-1.pso");
        std::fs::write(&graphics, b"graphics").unwrap();
        std::fs::write(&compute, b"compute").unwrap();
        let open = || Index::open(&dir, &driver_files(&dir).unwrap(), 1, 4).unwrap();
        let (_, files) = capture(|| {
            accepted(Some(&graphics), b"graphics");
            accepted(Some(&compute), b"compute");
            true
        });
        let book = open();
        book.add(7, files, true);
        book.save();
        assert!(open().can_defer(7));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

//! The title's native pipeline libraries: one folder per memory layout, kept across changes.
//!
//! `<title>/.xcl/pipeline-libraries/<windows>/` holds `graphics.plib` and `compute.plib` (built
//! from the staged corpus), `runtime.plib` (every pipeline the title built while it ran,
//! `pipeline_library`) and `receipt.json`. A pipeline's name in a library is the hash of its
//! translated DXIL and state (`driver_cache::graphics_name`, `name_for_root_node`), so an entry is
//! only ever found by the exact pipeline it was built from: a translator, setting or corpus change
//! makes some names miss, never a wrong hit. Nothing here is discarded for such a change. The
//! receipt records what the libraries were last prepared from, and a change makes them stale:
//! the next preparation builds only the pipelines whose names are not in the previous library
//! (`pipeline_library::begin` imports the rest). Only another driver, whose libraries D3D12 refuses
//! to open, leaves them unusable; the next preparation rebuilds them.

use super::{pipeline_library::NativeLibrary, pso_corpus::Corpus};
#[cfg(test)]
use super::Pipelines;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const VERSION: u32 = 3;
const RECEIPT: &str = "receipt.json";
const GRAPHICS: &str = "graphics.plib";
const COMPUTE: &str = "compute.plib";
pub(crate) const RUNTIME: &str = "runtime.plib";

/// What the prepared libraries were built from. A difference makes them stale, not invalid.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Prepared {
    corpus: [u8; 32],
    layout: u64,
    translation: u64,
    settings: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Receipt {
    version: u32,
    driver: u64,
    windows: u32,
    prepared: Prepared,
    graphics: Option<u64>,
    compute: Option<u64>,
}

pub(crate) struct Ready {
    pub(crate) graphics: Option<Arc<[u8]>>,
    pub(crate) compute: Option<Arc<[u8]>>,
    pub(crate) runtime: Option<Arc<[u8]>>,
    pub(crate) runtime_path: PathBuf,
    pub(crate) driver: u64,
}

/// The state of the prepared libraries at launch.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Library {
    /// Prepared from the current corpus, translation and settings.
    Current,
    /// Usable, but prepared from something else (the reason): preparation builds what changed.
    Stale(String),
    /// None for this driver and memory layout (the reason): preparation builds them.
    Absent(String),
}

static READY: Mutex<Option<Ready>> = Mutex::new(None);

pub(crate) fn take_ready() -> Option<Ready> { READY.lock().unwrap().take() }

/// The title's memory windows as the caches encode them (`HEAP_WINDOWS` for heap windows).
pub(crate) fn runtime_windows() -> u32 {
    let mut windows = crate::gpu::uma::configured_runtime_windows() as u32;
    if windows > 1 && crate::gpu::recomp::pso::heap_windows() { windows |= crate::gpu::recomp::HEAP_WINDOWS; }
    windows
}

/// `<title>/.xcl/pipeline-libraries/<windows>`: `4`, `8`, `16-heap`, … (4 and 16 windows coexist).
pub(crate) fn directory(root: &Path, windows: u32) -> PathBuf {
    let count = windows & !crate::gpu::recomp::HEAP_WINDOWS;
    let heap = if windows & crate::gpu::recomp::HEAP_WINDOWS != 0 { "-heap" } else { "" };
    root.join(".xcl").join("pipeline-libraries").join(format!("{count}{heap}"))
}

fn prepared(corpus: Option<&Corpus>) -> Prepared {
    Prepared {
        corpus: corpus.and_then(Corpus::identity).unwrap_or_default(),
        layout: u64::from_str_radix(env!("XCL_PIPELINE_LAYOUT_ID"), 16).expect("pipeline layout id"),
        translation: crate::gpu::recomp::pso::translation_cache_identity(),
        settings: super::warm_settings_key(),
    }
}

fn changes(saved: &Prepared, current: &Prepared) -> Vec<&'static str> {
    let mut changed = Vec::new();
    if saved.corpus != current.corpus { changed.push("corpus"); }
    if saved.layout != current.layout { changed.push("pipeline layout"); }
    if saved.translation != current.translation { changed.push("translation"); }
    if saved.settings != current.settings { changed.push("settings"); }
    changed
}

fn read(dir: &Path) -> Option<Receipt> {
    super::warm_replay::read_receipt::<Receipt>(&dir.join(RECEIPT)).filter(|r| r.version == VERSION)
}

fn validate(path: &Path, expected: u64) -> Option<Arc<[u8]>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() as u64 != expected { return None }
    Some(bytes.into())
}

fn runtime_bytes(dir: &Path) -> Option<Arc<[u8]>> {
    std::fs::read(dir.join(RUNTIME)).ok().filter(|b| !b.is_empty()).map(Into::into)
}

fn inspect(root: &Path, corpus: Option<&Corpus>, driver: u64) -> (Library, Ready) {
    let dir = directory(root, runtime_windows());
    let mut ready = Ready {
        graphics: None,
        compute: None,
        runtime: runtime_bytes(&dir),
        runtime_path: dir.join(RUNTIME),
        driver,
    };
    let Some(receipt) = read(&dir) else { return (Library::Absent("no prepared libraries".into()), ready) };
    if receipt.driver != driver {
        return (Library::Absent(format!("prepared for driver {:016x}, this one is {driver:016x}", receipt.driver)), ready);
    }
    let files = (|| Some((
        match receipt.graphics { Some(n) => Some(validate(&dir.join(GRAPHICS), n)?), None => None },
        match receipt.compute { Some(n) => Some(validate(&dir.join(COMPUTE), n)?), None => None },
    )))();
    let Some((graphics, compute)) = files else {
        return (Library::Absent("a prepared library is missing or has another size than its receipt".into()), ready);
    };
    (ready.graphics, ready.compute) = (graphics, compute);
    let changed = changes(&receipt.prepared, &prepared(corpus));
    let state = if changed.is_empty() { Library::Current } else { Library::Stale(format!("{} changed", changed.join(", "))) };
    (state, ready)
}

/// The libraries for this adapter and memory layout, kept for `pipeline_library::activate`
/// whatever their state (a stale library still serves every pipeline that did not change).
pub(crate) fn reuse(root: &Path, corpus: Option<&Corpus>, adapter: &str) -> Library {
    let Some(driver) = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter(adapter) else {
        return Library::Absent("the adapter has no driver identity".into());
    };
    let (state, ready) = inspect(root, corpus, driver);
    *READY.lock().unwrap() = Some(ready);
    state
}

pub(crate) fn status(root: &Path, corpus: Option<&Corpus>, adapter: &str) -> Result<Vec<String>, String> {
    let driver = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter(adapter).ok_or("the adapter has no driver identity")?;
    let windows = runtime_windows();
    let dir = directory(root, windows);
    let (state, ready) = inspect(root, corpus, driver);
    let size = |b: &Option<Arc<[u8]>>| b.as_ref().map_or("none".to_owned(), |b| format!("{} bytes", b.len()));
    Ok(vec![
        format!("pipeline libraries: {}", dir.display()),
        format!("state: {}", match state {
            Library::Current => "current".to_owned(),
            Library::Stale(why) => format!("stale ({why}): the next preparation builds only what changed"),
            Library::Absent(why) => format!("absent ({why}): the next preparation builds them"),
        }),
        format!("graphics library: {}", size(&ready.graphics)),
        format!("compute library: {}", size(&ready.compute)),
        format!("runtime library: {}", size(&ready.runtime)),
    ])
}

fn pending(path: &Path) -> PathBuf { path.with_extension("plib.pending") }

/// Publishes the libraries `Corpus::prepare` built in `<directory>/*.plib.pending`.
pub(crate) fn publish(root: &Path, corpus: &Corpus, device: &ID3D12Device) -> Result<(), String> {
    let Some(driver) = crate::hle::d3d12x::real::preparation_driver_identity(device) else { return Ok(()) };
    if !NativeLibrary::supported(device) { return Ok(()) }
    let windows = runtime_windows();
    let dir = directory(root, windows);
    let (graphics, compute) = (dir.join(GRAPHICS), dir.join(COMPUTE));
    let counts = corpus.counts();
    let graphics_pending = pending(&graphics);
    let compute_pending = pending(&compute);
    let graphics_ready: Option<Arc<[u8]>> = (counts.0 != 0).then(|| std::fs::read(&graphics_pending)).transpose()
        .map_err(|e| format!("Reading prepared graphics library: {e}"))?.map(Into::into);
    let compute_ready: Option<Arc<[u8]>> = (counts.1 != 0).then(|| std::fs::read(&compute_pending)).transpose()
        .map_err(|e| format!("Reading prepared compute library: {e}"))?.map(Into::into);
    let open = |bytes: &Arc<[u8]>| NativeLibrary::open_shared(device, bytes.clone());
    graphics_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared graphics library: {e}"))?;
    compute_ready.as_ref().map(open).transpose()
        .map_err(|e| format!("Validating prepared compute library: {e}"))?;
    if let Some(bytes) = &graphics_ready {
        super::pipeline_library::write_atomic(&graphics, bytes).map_err(|e| e.to_string())?;
    }
    if let Some(bytes) = &compute_ready {
        super::pipeline_library::write_atomic(&compute, bytes).map_err(|e| e.to_string())?;
    }
    let receipt = Receipt {
        version: VERSION,
        driver,
        windows,
        prepared: prepared(Some(corpus)),
        graphics: graphics_ready.as_ref().map(|b| b.len() as u64),
        compute: compute_ready.as_ref().map(|b| b.len() as u64),
    };
    let encoded = super::warm_replay::receipt_bytes(&receipt).ok_or("Encoding pipeline library receipt")?;
    super::pipeline_library::write_atomic(&dir.join(RECEIPT), &encoded).map_err(|e| e.to_string())?;
    if graphics_ready.is_some() { let _ = std::fs::remove_file(graphics_pending); }
    if compute_ready.is_some() { let _ = std::fs::remove_file(compute_pending); }
    *READY.lock().unwrap() = Some(Ready {
        graphics: graphics_ready,
        compute: compute_ready,
        runtime: runtime_bytes(&dir),
        runtime_path: dir.join(RUNTIME),
        driver,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::recomp;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::*;

    #[test]
    fn each_preparation_input_is_named_when_it_changes() {
        let base = prepared(None);
        assert!(changes(&base, &base).is_empty());
        let mut changed = base.clone();
        changed.corpus[0] ^= 1;
        changed.layout ^= 1;
        changed.translation ^= 1;
        changed.settings ^= 1;
        assert_eq!(changes(&base, &changed), ["corpus", "pipeline layout", "translation", "settings"]);
    }

    #[test]
    fn each_memory_layout_has_its_own_folder() {
        let root = Path::new("title");
        let heap = recomp::HEAP_WINDOWS;
        assert_eq!(directory(root, 4), root.join(".xcl/pipeline-libraries/4"));
        assert_eq!(directory(root, 16 | heap), root.join(".xcl/pipeline-libraries/16-heap"));
        assert_ne!(directory(root, 8), directory(root, 8 | heap));
    }

    #[test]
    fn corrupt_and_older_receipts_do_not_parse() {
        let dir = std::env::temp_dir().join(format!("xcl-library-receipt-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join(RECEIPT), b"{").unwrap();
        assert!(read(&dir).is_none());
        let mut receipt = Receipt { version: VERSION - 1, driver: 1, windows: 4, prepared: prepared(None), graphics: None, compute: Some(1) };
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&receipt).unwrap()).unwrap();
        assert!(read(&dir).is_none());
        receipt.version = VERSION;
        std::fs::write(dir.join(RECEIPT), super::super::warm_replay::receipt_bytes(&receipt).unwrap()).unwrap();
        assert_eq!(read(&dir), Some(receipt));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn adapter_identity_matches_the_device_identity() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        let from_device = crate::hle::d3d12x::real::preparation_driver_identity(&pipelines.dev);
        let from_adapter = crate::hle::d3d12x::real::preparation_driver_identity_for_adapter("auto");
        assert!(from_device.is_some());
        assert_eq!(from_device, from_adapter);
    }

    #[test]
    fn incomplete_preparation_never_publishes_a_receipt() {
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-incomplete-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
        assert!(publish(&root, &corpus, &pipelines.dev).is_err());
        assert!(!directory(&root, runtime_windows()).join(RECEIPT).exists());
    }

    #[test]
    fn a_changed_corpus_keeps_its_library_and_only_marks_it_stale() {
        if let Err(reason) = recomp::dxc::location() {
            recomp::runner::skip_test(&format!("no DXC: {reason}"));
            return;
        }
        let pipelines = match Pipelines::new() {
            Ok(pipelines) => pipelines,
            Err(reason) => { recomp::runner::skip_test(&reason); return; }
        };
        if !NativeLibrary::supported(&pipelines.dev) {
            recomp::runner::skip_test("adapter does not support pipeline libraries");
            return;
        }
        let root = std::env::temp_dir().join(format!("xcl-warm-library-{}", std::process::id()));
        struct Cleanup(PathBuf);
        impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
        let _cleanup = Cleanup(root.clone());
        let dir = root.join(".xcl/pso-corpus");
        std::fs::create_dir_all(dir.join("compute")).unwrap();
        std::fs::write(dir.join("complete"), "0 1\n").unwrap();
        std::fs::write(dir.join("windows"), "1\n").unwrap();
        std::fs::write(dir.join("identity"), "01".repeat(32)).unwrap();
        std::fs::write(dir.join("compute/0000000000000001.dxbc"), b"fixture").unwrap();
        let corpus = super::super::pso_corpus::discover(&root).unwrap().unwrap();
        let libraries = directory(&root, runtime_windows());

        let source = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b:register(u0);\n[RootSignature(RS)][numthreads(1,1,1)] void main(){b.Store(0,1);}";
        let dxil = recomp::dxc::compile(source, "main", "cs_6_6", &[]).unwrap();
        let signature: ID3D12RootSignature = unsafe { pipelines.dev.CreateRootSignature(0, &dxil) }.unwrap();
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: ManuallyDrop::new(Some(signature)),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: dxil.as_ptr().cast(), BytecodeLength: dxil.len() },
            ..Default::default()
        };
        let pso = unsafe { pipelines.dev.CreateComputePipelineState::<ID3D12PipelineState>(&desc) }.unwrap();
        let _serial = super::super::pipeline_library::BUILD_TEST.lock().unwrap_or_else(|e| e.into_inner());
        super::super::pipeline_library::abort();
        assert!(super::super::pipeline_library::begin(&pipelines.dev, None).unwrap());
        super::super::pipeline_library::store("fixture.pso".into(), &pso).unwrap();
        super::super::pipeline_library::finish(&libraries.join("compute.plib.pending")).unwrap();
        publish(&root, &corpus, &pipelines.dev).unwrap();
        assert!(libraries.join(RECEIPT).is_file() && libraries.join(COMPUTE).is_file());
        assert!(!libraries.join("compute.plib.pending").exists());
        assert!(take_ready().unwrap().compute.is_some());
        assert_eq!(reuse(&root, Some(&corpus), "auto"), Library::Current);
        assert!(take_ready().unwrap().compute.is_some());

        // a corpus restaged with more recipes: the library stays and serves what it has
        std::fs::write(dir.join("identity"), "02".repeat(32)).unwrap();
        let changed = super::super::pso_corpus::summary(&root).unwrap().unwrap();
        assert_eq!(reuse(&root, Some(&changed), "auto"), Library::Stale("corpus changed".into()));
        let ready = take_ready().unwrap();
        let library = NativeLibrary::open_shared(&pipelines.dev, ready.compute.unwrap()).unwrap();
        assert!(library.load_compute("fixture.pso", &desc).is_ok());

        // a damaged library is not used, and says why
        let final_path = libraries.join(COMPUTE);
        std::fs::write(&final_path, b"corrupt").unwrap();
        assert!(matches!(reuse(&root, Some(&changed), "auto"), Library::Absent(_)));
        assert!(take_ready().unwrap().compute.is_none());
        drop(ManuallyDrop::into_inner(desc.pRootSignature));
    }
}

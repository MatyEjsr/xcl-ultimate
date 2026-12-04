//! The graphics pipelines a title used, as it described them, kept for the shader preparation of
//! its next run (`shaders::prepare_for_launch`): it builds them before the title starts, the way
//! the title does (`real::prepare_graphics`), so the title finds their translations and the
//! driver's blobs on disk. `used-pipelines.txt` holds only the keys of the shader sets and the
//! driver cache only blobs named after the translated DXIL: neither is enough to make one again.
//!
//! `used-graphics-pipelines.bin` in the title's cache (older runs used the shared DXIL cache):
//!
//! ```text
//! file     = "XCLGFXP\0", version u32, entry*
//! entry    = length u32, check u32 (the low half of fnv64 of the payload), payload
//! payload  = 1 key u64 shaders [u64; 5] state input*      a pipeline
//!          | 2 key u64 bytes                              a shader (preparation job files only)
//!          | 3 key u64 shaders [u64; 2] layout state     a mesh pipeline stream
//!          | 4 key u64 shaders [u64; 5] state input*     a pipeline with depth bounds enabled
//! key      = `real::shaders_key` of the set, in mesh then PS order for mesh; in a shader entry,
//!            `real::shader_key` of it
//! shaders  = `real::shader_key` of VS, PS, DS, HS, GS, or mesh, PS (0: none)
//! layout   = subobject count (u8), then subobject types in stream order (u8 each)
//! state    = every field of the description but its pointers, in `state`'s order (varints)
//! input    = count, then each element's semantic name (length, bytes), index, format, slot,
//!            offset, class, step rate (varints)
//! ```
//!
//! Integers little-endian, varints LEB128. A pipeline entry holds no shader code: the preparation
//! takes the shaders from the title's shader files by key, as it does those of `used-shaders.txt`
//! (~200 bytes a pipeline). A file of another version is read as none and started again; an entry
//! cut short or damaged ends the file there (the writer cuts it off before it appends). The title
//! side: a pipeline's description is noted at its first use in a run (`note`, from
//! `pso_async::on_first_use`), each once, written by a thread of its own, the file at most
//! `XCL_GFX_RECORDS_MB` (64). Every description the title makes, used or not, goes to a file of
//! its own in the same format (`made-graphics-pipelines.bin`, `note_made`), which no preparation
//! reads yet.

use std::collections::HashSet;
use std::ffi::CString;
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use windows::Win32::Graphics::Direct3D12::*;

const MAGIC: &[u8; 8] = b"XCLGFXP\0";
/// The file format and existing entry layouts. Optional new tags keep earlier entries readable.
const VERSION: u32 = 1;
const HEADER: usize = 12;
const PIPELINE: u8 = 1;
const SHADER: u8 = 2;
const MESH_PIPELINE: u8 = 3;
const DEPTH_BOUNDS_PIPELINE: u8 = 4;
const MAX_MESH_LAYOUT: usize = 19; // includes four inactive shader slots and an empty input layout

/// Stable identity of one exact serialized graphics or mesh recipe.
pub(crate) fn payload_key(payload: &[u8]) -> u64 {
    crate::gpu::shader::fnv64(payload)
}

/// New records belong to the active title. A shared translation cache can serve unrelated titles.
pub(crate) fn path() -> PathBuf {
    let name = history_file_name();
    if let Some(boot) = crate::state::boot() { return boot.cache_dir().join(name); }
    shared_history_path()
}

/// `used-graphics-pipelines.bin`, or its Series S (`lockhart`) name.
fn history_file_name() -> String {
    super::pso_async::used_file_name("used-graphics-pipelines", "bin", super::pso_async::profile_is_series_s())
}

pub(crate) fn shared_history_path() -> PathBuf {
    crate::gpu::recomp::dxc::cache_dir().join(history_file_name())
}

/// `made-graphics-pipelines.bin`, or its Series S (`lockhart`) name: every graphics pipeline
/// description a title made, used or not (`note_made`), in this file's format and version, each
/// once, for a later offline preload of more than the used ones. Apart from the history of
/// used pipelines (`path`), which defines what a preparation builds: neither reads the other.
fn made_file_name(series_s: bool) -> String {
    super::pso_async::used_file_name("made-graphics-pipelines", "bin", series_s)
}

pub(crate) fn made_path() -> PathBuf {
    let name = made_file_name(super::pso_async::profile_is_series_s());
    if let Some(boot) = crate::state::boot() { return boot.cache_dir().join(name); }
    crate::gpu::recomp::dxc::cache_dir().join(name)
}

/// A graphics pipeline the title made (`encode` / `encode_mesh`, at its creation, used or not):
/// to `made_path` on a thread of its own, each once (the writer knows the file's entries), up to
/// `XCL_GFX_RECORDS_MB`. `XCL_GFX_RECORDS_ALL=0`: not recorded.
pub(crate) fn note_made(payload: &[u8]) {
    use std::sync::{mpsc, Mutex, OnceLock};
    // (a test does not write the user's file)
    if cfg!(test) {
        return;
    }
    static TX: OnceLock<Option<Mutex<mpsc::Sender<Vec<u8>>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        if std::env::var("XCL_GFX_RECORDS_ALL").is_ok_and(|v| v.trim() == "0") {
            crate::xlog_info!("D3D12.X: the graphics pipelines the title makes are not recorded (XCL_GFX_RECORDS_ALL=0)");
            return None;
        }
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let _ = std::thread::Builder::new().name("xcl-gfx-made".into()).spawn(move || {
            let (path, cap) = (made_path(), cap_bytes());
            let mut w = match Writer::open(&path, cap) {
                Ok(w) => w,
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: {}: {e} – the graphics pipelines made in this run are not recorded", path.display());
                    return;
                }
            };
            crate::xlog_info!("D3D12.X: every graphics pipeline the title makes is recorded in {} for a later offline preload ({} from earlier runs; XCL_GFX_RECORDS_ALL=0: off)", path.display(), w.count());
            for payload in rx.iter() {
                match w.add(&payload) {
                    Ok(Added::Full) => {
                        crate::xlog_warn!("D3D12.X: the made graphics pipeline records are at their cap of {} MB (XCL_GFX_RECORDS_MB): no more are recorded", cap >> 20);
                        for _ in rx.iter() {}
                        return;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        crate::xlog_warn!("D3D12.X: {}: {e} – no more made graphics pipelines are recorded in this run", path.display());
                        return;
                    }
                }
            }
        });
        Some(Mutex::new(tx))
    });
    if let Some(tx) = tx {
        let _ = tx.lock().unwrap().send(payload.to_vec());
    }
}

/// `wanted-shader-bytes.txt`, or its Series S (`lockhart`) name, in the title's cache: the keys
/// (`real::shader_key`) of the shaders earlier runs used that the last preparation did not find
/// in the title's shader files (a pipeline of them was deferred, or a compute program came from
/// elsewhere), a key a line. The title writes the bytes of each at its next use into the history
/// (`note_wanted`, as shader entries) and the next preparation takes them from there.
pub(crate) fn wanted_path() -> PathBuf {
    let name = super::pso_async::used_file_name("wanted-shader-bytes", "txt", super::pso_async::profile_is_series_s());
    if let Some(boot) = crate::state::boot() { return boot.cache_dir().join(name); }
    crate::gpu::recomp::dxc::cache_dir().join(name)
}

/// `XCL_GFX_RECORDS_WANTED=0`: the shaders the preparation could not find are neither listed
/// (`write_wanted`) nor recorded (`note_wanted`).
pub(crate) fn wanted_enabled() -> bool {
    !std::env::var("XCL_GFX_RECORDS_WANTED").is_ok_and(|v| v.trim() == "0")
}

/// Write the list of `wanted_path` (sorted; no keys: no file).
pub(crate) fn write_wanted(path: &Path, keys: &HashSet<u64>) -> std::io::Result<()> {
    if keys.is_empty() {
        return match std::fs::remove_file(path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        };
    }
    let mut sorted: Vec<_> = keys.iter().copied().collect();
    sorted.sort_unstable();
    let text: String = sorted.iter().map(|k| format!("{k:016x}\n")).collect();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(path, text)
}

fn parse_wanted(text: &str) -> HashSet<u64> {
    text.lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).filter(|&k| k != 0).collect()
}

/// The most one wanted shader may take in the history, and all of them in a run (a quarter of
/// `XCL_GFX_RECORDS_MB`): the pipelines' own entries keep their room.
const MAX_WANTED_SHADER: usize = 4 << 20;

/// Which of the shaders `keys` (with their bytes `blobs`) to record now: each wanted one once,
/// within `MAX_WANTED_SHADER` and the run's `budget` of bytes (`used`, updated).
fn take_wanted<'a, T: AsRef<[u8]>>(wanted: &mut HashSet<u64>, used: &mut u64, budget: u64, keys: &[u64], blobs: &'a [T]) -> Vec<(u64, &'a [u8])> {
    let mut out = Vec::new();
    for (&key, blob) in keys.iter().zip(blobs) {
        let blob = blob.as_ref();
        if blob.len() > MAX_WANTED_SHADER || *used + blob.len() as u64 > budget || !wanted.remove(&key) {
            continue;
        }
        *used += blob.len() as u64;
        out.push((key, blob));
    }
    out
}

/// A pipeline made with the shaders `blobs` (keys `keys`, `real::shader_key`): the bytes of any
/// the last preparation wanted (`wanted_path`) go to the history as shader entries, each once.
pub(crate) fn note_wanted<T: AsRef<[u8]>>(keys: &[u64], blobs: &[T]) {
    use std::sync::{Mutex, OnceLock};
    static WANTED: OnceLock<Option<Mutex<(HashSet<u64>, u64)>>> = OnceLock::new();
    let wanted = WANTED.get_or_init(|| {
        // (a test reads none of the user's files)
        if cfg!(test) || !wanted_enabled() {
            return None;
        }
        let wanted = parse_wanted(&std::fs::read_to_string(wanted_path()).unwrap_or_default());
        if wanted.is_empty() {
            return None;
        }
        crate::xlog_info!("D3D12.X: the bytes of {} shaders the last preparation did not find in the title's files are recorded at their use for the next (XCL_GFX_RECORDS_WANTED=0: off)", wanted.len());
        Some(Mutex::new((wanted, 0)))
    });
    let Some(wanted) = wanted else { return };
    // (the entries are made with the lock let go: `note` takes its own)
    let entries: Vec<Vec<u8>> = {
        let mut guard = wanted.lock().unwrap();
        let (set, used) = &mut *guard;
        if set.is_empty() {
            return;
        }
        take_wanted(set, used, cap_bytes() / 4, keys, blobs).into_iter().map(|(k, b)| shader_entry(k, b)).collect()
    };
    for entry in entries {
        note(entry);
    }
}

/// `XCL_GFX_RECORDS_MB`: the most the records may take on disk (64 MB: ~300 000 pipelines).
fn cap_bytes() -> u64 {
    cap_of(std::env::var("XCL_GFX_RECORDS_MB").ok().as_deref())
}

fn cap_of(v: Option<&str>) -> u64 {
    v.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) << 20
}

fn put_var(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn var(&mut self) -> Option<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first()?;
            self.0 = rest;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn u32var(&mut self) -> Option<u32> {
        self.var().and_then(|v| u32::try_from(v).ok())
    }
    fn bounded_var(&mut self, max: u32) -> Option<u32> {
        let before = self.0.len();
        let v = self.u32var()?;
        let bits = (u32::BITS - v.leading_zeros()).max(1);
        (before - self.0.len() == bits.div_ceil(7) as usize && v <= max).then_some(v)
    }
    fn u64(&mut self) -> Option<u64> {
        let (b, rest) = self.0.split_at_checked(8)?;
        self.0 = rest;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }
    fn bytes(&mut self, n: usize) -> Option<&[u8]> {
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }
}

/// Every field of `d` but its pointers (shaders, root signature, input layout, stream output,
/// cached blob), each as a u32 handed to `f`, which may change it: one order for writing and
/// reading. What the title's translated pipeline is made of beside its shaders
/// (`real::graphics_blob_key` hashes the same).
fn state(d: &mut D3D12_GRAPHICS_PIPELINE_STATE_DESC, f: &mut dyn FnMut(&mut u32, u32)) {
    macro_rules! int {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u32::MAX);
            $x = v as i32;
        }};
    }
    macro_rules! byte {
        ($x:expr) => {{
            let mut v = $x as u32;
            f(&mut v, u8::MAX.into());
            $x = v as u8;
        }};
    }
    macro_rules! float {
        ($x:expr) => {{
            let mut v = $x.to_bits();
            f(&mut v, u32::MAX);
            $x = f32::from_bits(v);
        }};
    }
    let b = &mut d.BlendState;
    int!(b.AlphaToCoverageEnable.0);
    int!(b.IndependentBlendEnable.0);
    for rt in &mut b.RenderTarget {
        int!(rt.BlendEnable.0);
        int!(rt.LogicOpEnable.0);
        int!(rt.SrcBlend.0);
        int!(rt.DestBlend.0);
        int!(rt.BlendOp.0);
        int!(rt.SrcBlendAlpha.0);
        int!(rt.DestBlendAlpha.0);
        int!(rt.BlendOpAlpha.0);
        int!(rt.LogicOp.0);
        byte!(rt.RenderTargetWriteMask);
    }
    f(&mut d.SampleMask, u32::MAX);
    let r = &mut d.RasterizerState;
    int!(r.FillMode.0);
    int!(r.CullMode.0);
    int!(r.FrontCounterClockwise.0);
    int!(r.DepthBias);
    float!(r.DepthBiasClamp);
    float!(r.SlopeScaledDepthBias);
    int!(r.DepthClipEnable.0);
    int!(r.MultisampleEnable.0);
    int!(r.AntialiasedLineEnable.0);
    f(&mut r.ForcedSampleCount, u32::MAX);
    int!(r.ConservativeRaster.0);
    let z = &mut d.DepthStencilState;
    int!(z.DepthEnable.0);
    int!(z.DepthWriteMask.0);
    int!(z.DepthFunc.0);
    int!(z.StencilEnable.0);
    byte!(z.StencilReadMask);
    byte!(z.StencilWriteMask);
    for face in [&mut z.FrontFace, &mut z.BackFace] {
        int!(face.StencilFailOp.0);
        int!(face.StencilDepthFailOp.0);
        int!(face.StencilPassOp.0);
        int!(face.StencilFunc.0);
    }
    int!(d.IBStripCutValue.0);
    int!(d.PrimitiveTopologyType.0);
    f(&mut d.NumRenderTargets, 8);
    for format in &mut d.RTVFormats {
        int!(format.0);
    }
    int!(d.DSVFormat.0);
    f(&mut d.SampleDesc.Count, u32::MAX);
    f(&mut d.SampleDesc.Quality, u32::MAX);
    f(&mut d.NodeMask, u32::MAX);
    int!(d.Flags.0);
}

/// The pipeline entry of `d` (a title's description, its input layout readable), of the shader
/// set `key` whose shaders are `shaders` (`Record::shaders`).
pub(crate) unsafe fn encode(key: u64, shaders: [u64; 5], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.push(PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for s in shaders {
        out.extend_from_slice(&s.to_le_bytes());
    }
    // (a copy for `state`, which takes the fields by `&mut`; its pointers are not used)
    let mut copy: D3D12_GRAPHICS_PIPELINE_STATE_DESC = std::ptr::read(d);
    state(&mut copy, &mut |v, _| put_var(&mut out, *v as u64));
    let il = &d.InputLayout;
    let elems = if il.NumElements > 0 && !il.pInputElementDescs.is_null() { std::slice::from_raw_parts(il.pInputElementDescs, il.NumElements as usize) } else { &[] };
    put_var(&mut out, elems.len() as u64);
    for e in elems {
        let name = if e.SemanticName.0.is_null() { &[][..] } else { std::ffi::CStr::from_ptr(e.SemanticName.0 as *const std::ffi::c_char).to_bytes() };
        put_var(&mut out, name.len() as u64);
        out.extend_from_slice(name);
        for v in [e.SemanticIndex, e.Format.0 as u32, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0 as u32, e.InstanceDataStepRate] {
            put_var(&mut out, v as u64);
        }
    }
    out
}

fn valid_mesh_layout(shaders: [u64; 2], layout: &[u32]) -> bool {
    if shaders[0] == 0 || layout.len() > MAX_MESH_LAYOUT {
        return false;
    }
    let mut seen = 0u32;
    for &id in layout {
        match D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(id as i32) {
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
            | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {}
            _ => return false,
        }
        let bit = 1 << id;
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
    }
    let has = |kind: D3D12_PIPELINE_STATE_SUBOBJECT_TYPE| seen & (1 << kind.0) != 0;
    (has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS) != has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS))
        && (shaders[1] == 0 || has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS))
        && !(has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL) && has(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1))
}

/// A mesh stream entry with shader keys in mesh, PS order and subobjects in their original order.
pub(crate) fn encode_mesh(key: u64, shaders: [u64; 2], layout: &[u32], d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, depth_bounds: bool) -> Option<Vec<u8>> {
    if key == 0 || !valid_mesh_layout(shaders, layout) || d.NumRenderTargets > 8 {
        return None;
    }
    let depth1 = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32));
    if depth_bounds && !depth1 { return None; }
    let mut values = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        BlendState: d.BlendState,
        SampleMask: d.SampleMask,
        RasterizerState: d.RasterizerState,
        DepthStencilState: d.DepthStencilState,
        IBStripCutValue: d.IBStripCutValue,
        PrimitiveTopologyType: d.PrimitiveTopologyType,
        NumRenderTargets: d.NumRenderTargets,
        RTVFormats: d.RTVFormats,
        DSVFormat: d.DSVFormat,
        SampleDesc: d.SampleDesc,
        NodeMask: d.NodeMask,
        Flags: d.Flags,
        ..Default::default()
    };
    let mut out = Vec::with_capacity(256);
    out.push(MESH_PIPELINE);
    out.extend_from_slice(&key.to_le_bytes());
    for shader in shaders {
        out.extend_from_slice(&shader.to_le_bytes());
    }
    out.push(layout.len() as u8);
    out.extend(layout.iter().map(|&id| id as u8));
    state(&mut values, &mut |v, _| put_var(&mut out, (*v).into()));
    if depth1 { put_var(&mut out, u64::from(depth_bounds)); }
    Some(out)
}

/// A shader entry (the preparation's job files): `bytes`, of `real::shader_key` `key`.
pub(crate) fn shader_entry(key: u64, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(9 + bytes.len());
    out.push(SHADER);
    out.extend_from_slice(&key.to_le_bytes());
    out.extend_from_slice(bytes);
    out
}

/// A pipeline as a title described it, but its shaders and root signature (`desc` puts them in).
pub(crate) struct Record {
    pub key: u64,
    pub depth_bounds: bool,
    /// `real::shader_key` of the VS, PS, DS, HS, GS (0: none)
    pub shaders: [u64; 5],
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    _names: Vec<CString>,
}

// (only read once made; the names the inputs point at live as long)
unsafe impl Send for Record {}
unsafe impl Sync for Record {}

impl Record {
    /// The description with the shaders `code` (VS, PS, DS, HS, GS), pointing into `self` and
    /// `code`, with no root signature (a translated pipeline gets XCL's).
    pub(crate) fn desc(&self, code: [Option<&[u8]>; 5]) -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        // (no root signature in it: nothing is released twice)
        let mut d: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::ptr::read(&*self.desc) };
        let bytecode = |c: Option<&[u8]>| c.map_or_else(D3D12_SHADER_BYTECODE::default, |c| D3D12_SHADER_BYTECODE { pShaderBytecode: c.as_ptr().cast(), BytecodeLength: c.len() });
        let [vs, ps, ds, hs, gs] = code;
        (d.VS, d.PS, d.DS, d.HS, d.GS) = (bytecode(vs), bytecode(ps), bytecode(ds), bytecode(hs), bytecode(gs));
        if !self.inputs.is_empty() {
            d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: self.inputs.as_ptr(), NumElements: self.inputs.len() as u32 };
        }
        d
    }
}

pub(crate) struct MeshRecord {
    pub key: u64,
    pub shaders: [u64; 2],
    pub layout: Vec<u32>,
    pub depth_bounds: bool,
    desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC>,
}

pub(crate) fn depth_stencil1(d: &D3D12_DEPTH_STENCIL_DESC, bounds: bool) -> D3D12_DEPTH_STENCIL_DESC1 {
    D3D12_DEPTH_STENCIL_DESC1 {
        DepthEnable: d.DepthEnable, DepthWriteMask: d.DepthWriteMask, DepthFunc: d.DepthFunc,
        StencilEnable: d.StencilEnable, StencilReadMask: d.StencilReadMask, StencilWriteMask: d.StencilWriteMask,
        FrontFace: d.FrontFace, BackFace: d.BackFace, DepthBoundsTestEnable: bounds.into(),
    }
}

// The decoder starts with null pointers and only fills scalar fields. The descriptor is immutable.
unsafe impl Send for MeshRecord {}
unsafe impl Sync for MeshRecord {}

impl MeshRecord {
    pub(crate) fn state(&self) -> &D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        &self.desc
    }
}

pub(crate) enum Entry {
    Pipeline(Record),
    MeshPipeline(MeshRecord),
    Shader(u64, Vec<u8>),
}

fn decode_mesh(key: u64, mut r: Reader<'_>) -> Option<MeshRecord> {
    let shaders = [r.u64()?, r.u64()?];
    let n = *r.bytes(1)?.first()? as usize;
    if key == 0 || n > MAX_MESH_LAYOUT {
        return None;
    }
    let layout: Vec<u32> = r.bytes(n)?.iter().map(|&id| id.into()).collect();
    if !valid_mesh_layout(shaders, &layout) {
        return None;
    }
    let mut desc = Box::<D3D12_GRAPHICS_PIPELINE_STATE_DESC>::default();
    let mut valid = true;
    state(&mut desc, &mut |v, max| match r.bounded_var(max) {
        Some(x) => *v = x,
        None => valid = false,
    });
    let depth_bounds = layout.contains(&(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1.0 as u32)) && r.bounded_var(1)? != 0;
    (valid && r.0.is_empty()).then_some(MeshRecord { key, shaders, layout, desc, depth_bounds })
}

/// The entry of `payload` (None: not one this version writes).
pub(crate) fn decode(payload: &[u8]) -> Option<Entry> {
    let (&tag, rest) = payload.split_first()?;
    let mut r = Reader(rest);
    let key = r.u64()?;
    if tag == SHADER {
        return Some(Entry::Shader(key, r.0.to_vec()));
    }
    if tag == MESH_PIPELINE {
        return decode_mesh(key, r).map(Entry::MeshPipeline);
    }
    if !matches!(tag, PIPELINE | DEPTH_BOUNDS_PIPELINE) {
        return None;
    }
    let mut shaders = [0u64; 5];
    for s in &mut shaders {
        *s = r.u64()?;
    }
    let mut desc: Box<D3D12_GRAPHICS_PIPELINE_STATE_DESC> = Box::new(unsafe { std::mem::zeroed() });
    let mut short = false;
    state(&mut desc, &mut |v, _| match r.u32var() {
        Some(x) => *v = x,
        None => short = true,
    });
    if short {
        return None;
    }
    let n = r.var()? as usize;
    let mut names = Vec::new();
    let mut fields = Vec::new();
    for _ in 0..n.min(64) {
        let len = r.var()? as usize;
        names.push(CString::new(r.bytes(len)?).ok()?);
        let mut f = [0u32; 6];
        for v in &mut f {
            *v = r.u32var()?;
        }
        fields.push(f);
    }
    if n > 64 || !r.0.is_empty() {
        return None;
    }
    let inputs = names
        .iter()
        .zip(&fields)
        .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
            SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
            SemanticIndex: f[0],
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f[1] as i32),
            InputSlot: f[2],
            AlignedByteOffset: f[3],
            InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
            InstanceDataStepRate: f[5],
        })
        .collect();
    Some(Entry::Pipeline(Record { key, shaders, depth_bounds: tag == DEPTH_BOUNDS_PIPELINE, desc, inputs, _names: names }))
}

fn header() -> [u8; HEADER] {
    let mut h = [0u8; HEADER];
    h[..8].copy_from_slice(MAGIC);
    h[8..].copy_from_slice(&VERSION.to_le_bytes());
    h
}

fn check(payload: &[u8]) -> u32 {
    crate::gpu::shader::fnv64(payload) as u32
}

/// The payloads of a file's whole entries and where the last of them ends. None: no file of this
/// version (another one, or not one at all).
fn payloads(file: &[u8]) -> Option<(Vec<&[u8]>, usize)> {
    if file.len() < HEADER || file[..HEADER] != header() {
        return None;
    }
    let (mut list, mut at) = (Vec::new(), HEADER);
    while let Some(head) = file.get(at..at + 8) {
        let len = u32::from_le_bytes(head[..4].try_into().unwrap()) as usize;
        let Some(payload) = file.get(at + 8..at + 8 + len) else { break };
        if check(payload) != u32::from_le_bytes(head[4..].try_into().unwrap()) {
            break;
        }
        list.push(payload);
        at += 8 + len;
    }
    Some((list, at))
}

/// The entries of the file at `path` (none: no file, or one of another version).
pub(crate) fn read(path: &Path) -> Vec<Vec<u8>> {
    let file = std::fs::read(path).unwrap_or_default();
    payloads(&file).map_or_else(Vec::new, |(list, _)| list.into_iter().map(<[u8]>::to_vec).collect())
}

/// A completed worker job must contain only whole, supported records. A title history
/// may end inside an append after the previous run stopped.
fn visit_payloads_with_tail(path: &Path, allow_incomplete_tail: bool, mut visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    use std::io::{BufReader, Read};
    let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    let mut reader = BufReader::new(file);
    let mut magic = [0; HEADER];
    if reader.read_exact(&mut magic).is_err() || magic != header() {
        return Err("unrecognized graphics job header".into());
    }
    let mut offset = HEADER as u64;
    let mut payload = Vec::new();
    while offset < size {
        let damaged = || format!("damaged graphics job at byte {offset}");
        let mut frame = [0; 8];
        if size - offset < 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        reader.read_exact(&mut frame).map_err(|_| damaged())?;
        let len = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        if len as u64 > size - offset - 8 {
            if allow_incomplete_tail { break; }
            return Err(damaged());
        }
        payload.resize(len, 0);
        reader.read_exact(&mut payload).map_err(|_| damaged())?;
        if check(&payload) != u32::from_le_bytes(frame[4..].try_into().unwrap()) { return Err(damaged()); }
        visit(&payload)?;
        offset += 8 + len as u64;
    }
    Ok(())
}

pub(crate) fn visit_payloads(path: &Path, visit: impl FnMut(&[u8]) -> Result<(), String>) -> Result<(), String> {
    visit_payloads_with_tail(path, false, visit)
}

pub(crate) fn shader_payload(payload: &[u8]) -> Option<(u64, &[u8])> {
    let (&tag, rest) = payload.split_first()?;
    if tag != SHADER { return None; }
    let mut r = Reader(rest);
    Some((r.u64()?, r.0))
}

fn read_complete<T>(path: &Path, allow_incomplete_tail: bool, mut take: impl FnMut(&[u8], Entry) -> T) -> Result<Vec<T>, String> {
    let mut entries = Vec::new();
    visit_payloads_with_tail(path, allow_incomplete_tail, |bytes| {
        // A newer recorder can add a tag without changing the frame format.
        if allow_incomplete_tail && bytes.first().is_some_and(|tag| !matches!(*tag, PIPELINE | SHADER | MESH_PIPELINE | DEPTH_BOUNDS_PIPELINE)) {
            return Ok(());
        }
        let entry = decode(bytes).ok_or_else(|| format!("invalid graphics job entry {}", entries.len() + 1))?;
        entries.push(take(bytes, entry));
        Ok(())
    })?;
    Ok(entries)
}

pub(crate) fn read_history_payloads(path: &Path) -> Result<Vec<Vec<u8>>, String> {
    read_complete(path, true, |bytes, _| bytes.to_vec())
}

pub(crate) fn read_job(path: &Path) -> Result<Vec<(u64, Entry)>, String> {
    read_complete(path, false, |bytes, entry| {
        let recipe = if matches!(entry, Entry::Shader(_, _)) { 0 } else { crate::gpu::shader::fnv64(bytes) };
        (recipe, entry)
    })
}

/// What became of an entry handed to `Writer::add`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Added {
    New,
    /// in the file already
    Known,
    /// not written: the file is at its cap
    Full,
}

/// Appends entries to a file of records, each once, up to `cap` bytes.
pub(crate) struct Writer {
    file: std::fs::File,
    len: u64,
    cap: u64,
    seen: HashSet<u64>,
    full: bool,
    /// the bytes of the shader entries in the file (`note_wanted`): at most a quarter of `cap`
    shader_bytes: u64,
}

fn is_shader(payload: &[u8]) -> bool {
    payload.first() == Some(&SHADER)
}

impl Writer {
    /// The file at `path` for appending: its whole entries are kept (a cut-short tail is cut off),
    /// one of another version is started again.
    pub(crate) fn open(path: &Path, cap: u64) -> std::io::Result<Writer> {
        let old = std::fs::read(path).unwrap_or_default();
        let (seen, end, shader_bytes) = match payloads(&old) {
            Some((list, end)) => (
                list.iter().map(|p| crate::gpu::shader::fnv64(p)).collect(),
                end,
                list.iter().filter(|p| is_shader(p)).map(|p| 8 + p.len() as u64).sum(),
            ),
            None => (HashSet::new(), 0, 0),
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut file = std::fs::OpenOptions::new().write(true).create(true).truncate(false).open(path)?;
        let len = if end == 0 {
            file.set_len(0)?;
            file.write_all(&header())?;
            HEADER as u64
        } else {
            file.set_len(end as u64)?;
            end as u64
        };
        file.seek(std::io::SeekFrom::Start(len))?;
        Ok(Writer { file, len, cap, seen, full: false, shader_bytes })
    }

    /// Entries in the file.
    pub(crate) fn count(&self) -> usize {
        self.seen.len()
    }

    pub(crate) fn add(&mut self, payload: &[u8]) -> std::io::Result<Added> {
        let id = payload_key(payload);
        if self.seen.contains(&id) {
            return Ok(Added::Known);
        }
        let n = 8 + payload.len() as u64;
        // (a shader entry that does not fit, in the file or in the shaders' quarter of it, leaves
        // the room of the pipelines' small entries to them: the file is not full for those)
        if is_shader(payload) && !self.full && (self.len + n > self.cap || self.shader_bytes + n > self.cap / 4) {
            return Ok(Added::Full);
        }
        if self.full || self.len + n > self.cap {
            self.full = true;
            return Ok(Added::Full);
        }
        let mut entry = Vec::with_capacity(n as usize);
        entry.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        entry.extend_from_slice(&check(payload).to_le_bytes());
        entry.extend_from_slice(payload);
        self.file.write_all(&entry)?;
        self.len += n;
        if is_shader(payload) {
            self.shader_bytes += n;
        }
        self.seen.insert(id);
        Ok(Added::New)
    }
}

/// A graphics pipeline's first use in this run: its entry (`encode`) goes to the file on a thread
/// of its own, not the title's.
pub(crate) fn note(payload: Vec<u8>) {
    use std::sync::{mpsc, Mutex, OnceLock};
    // (a test does not write the user's file)
    if cfg!(test) {
        return;
    }
    static TX: OnceLock<Mutex<mpsc::Sender<Vec<u8>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Vec<u8>>();
        let _ = std::thread::Builder::new().name("xcl-gfx-records".into()).spawn(move || {
            let (path, cap) = (path(), cap_bytes());
            let mut w = match Writer::open(&path, cap) {
                Ok(w) => w,
                Err(e) => {
                    crate::xlog_warn!("D3D12.X: {}: {e} â€“ the graphics pipelines of this run are not prepared before the next", path.display());
                    return;
                }
            };
            crate::xlog_info!("D3D12.X: graphics pipelines are recorded at their first use for the next run's preparation ({} from earlier runs)", w.count());
            let mut shaders_refused = false;
            for payload in rx.iter() {
                match w.add(&payload) {
                    // (a wanted shader's bytes over their quarter of the cap: the pipelines go on)
                    Ok(Added::Full) if is_shader(&payload) => {
                        if !std::mem::replace(&mut shaders_refused, true) {
                            crate::xlog_warn!("D3D12.X: the shader bytes in the graphics pipeline records are at their quarter of {} MB (XCL_GFX_RECORDS_MB): wanted shaders from here on are not recorded; pipelines still are", cap >> 20);
                        }
                    }
                    Ok(Added::Full) => {
                        crate::xlog_warn!("D3D12.X: the graphics pipeline records are at their cap of {} MB (XCL_GFX_RECORDS_MB): pipelines first used from here on are not prepared before the next run", cap >> 20);
                        // (the rest are dropped unread)
                        for _ in rx.iter() {}
                        return;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        crate::xlog_warn!("D3D12.X: {}: {e} â€“ no more graphics pipelines are recorded in this run", path.display());
                        return;
                    }
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap().send(payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn directory(name: &str) -> Directory {
        let dir = std::env::temp_dir().join(format!("xcl-gfx-records-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Directory(dir)
    }

    /// A description with every field set to a value of its own (none its default), written out
    /// field by field here: a field `state` leaves out does not come back.
    fn described() -> D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        let mut d = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut n = 0x10;
        let mut next = || {
            n += 3;
            n
        };
        let b = &mut d.BlendState;
        b.AlphaToCoverageEnable.0 = 1;
        b.IndependentBlendEnable.0 = 1;
        for rt in &mut b.RenderTarget {
            rt.BlendEnable.0 = 1;
            rt.LogicOpEnable.0 = 1;
            rt.SrcBlend.0 = next();
            rt.DestBlend.0 = next();
            rt.BlendOp.0 = next();
            rt.SrcBlendAlpha.0 = next();
            rt.DestBlendAlpha.0 = next();
            rt.BlendOpAlpha.0 = next();
            rt.LogicOp.0 = next();
            rt.RenderTargetWriteMask = next() as u8;
        }
        d.SampleMask = 0xfedc_ba98;
        let r = &mut d.RasterizerState;
        r.FillMode.0 = next();
        r.CullMode.0 = next();
        r.FrontCounterClockwise.0 = 1;
        r.DepthBias = -1234;
        r.DepthBiasClamp = -0.25;
        r.SlopeScaledDepthBias = 3.5;
        r.DepthClipEnable.0 = 1;
        r.MultisampleEnable.0 = 1;
        r.AntialiasedLineEnable.0 = 1;
        r.ForcedSampleCount = 8;
        r.ConservativeRaster.0 = 1;
        let z = &mut d.DepthStencilState;
        z.DepthEnable.0 = 1;
        z.DepthWriteMask.0 = 1;
        z.DepthFunc.0 = next();
        z.StencilEnable.0 = 1;
        z.StencilReadMask = 0x3c;
        z.StencilWriteMask = 0xc3;
        for face in [&mut z.FrontFace, &mut z.BackFace] {
            face.StencilFailOp.0 = next();
            face.StencilDepthFailOp.0 = next();
            face.StencilPassOp.0 = next();
            face.StencilFunc.0 = next();
        }
        d.IBStripCutValue.0 = 2;
        d.PrimitiveTopologyType.0 = 3;
        d.NumRenderTargets = 7;
        for f in &mut d.RTVFormats {
            *f = DXGI_FORMAT(next());
        }
        d.DSVFormat = DXGI_FORMAT(next());
        d.SampleDesc.Count = 4;
        d.SampleDesc.Quality = 9;
        d.NodeMask = 0x5;
        d.Flags.0 = 1;
        d
    }

    fn pipeline(payload: &[u8]) -> Record {
        match decode(payload) {
            Some(Entry::Pipeline(r)) => r,
            _ => panic!("not a pipeline entry"),
        }
    }

    #[test]
    fn classic_depth_bounds_record_keeps_version_one_state() {
        let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
        let mut bytes = unsafe { encode(7, [9, 0, 0, 0, 0], &desc) };
        assert!(!pipeline(&bytes).depth_bounds);
        bytes[0] = DEPTH_BOUNDS_PIPELINE;
        let record = pipeline(&bytes);
        assert!(record.depth_bounds);
        assert_eq!(record.shaders, [9, 0, 0, 0, 0]);
        assert_eq!(record.key, 7);
        bytes.pop();
        assert!(decode(&bytes).is_none());
    }

    /// A description comes back with every field (as the key of its translated pipeline's driver
    /// blob sees them), its input layout and its shaders' keys.
    #[test]
    fn a_description_comes_back_as_it_was_written() {
        let names = [CString::new("POSITION").unwrap(), CString::new("TEXCOORD").unwrap()];
        let elems = [
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[0].as_ptr().cast()), SemanticIndex: 0, Format: DXGI_FORMAT(6), InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D12_INPUT_CLASSIFICATION(0), InstanceDataStepRate: 0 },
            D3D12_INPUT_ELEMENT_DESC { SemanticName: windows::core::PCSTR(names[1].as_ptr().cast()), SemanticIndex: 3, Format: DXGI_FORMAT(16), InputSlot: 2, AlignedByteOffset: u32::MAX, InputSlotClass: D3D12_INPUT_CLASSIFICATION(1), InstanceDataStepRate: 7 },
        ];
        let mut d = described();
        d.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elems.as_ptr(), NumElements: 2 };
        let shaders = [11, 22, 0, 0, 55];
        let payload = unsafe { encode(0xabcd_ef01, shaders, &d) };
        assert!(payload.len() < 400, "{} bytes", payload.len());
        let r = pipeline(&payload);
        assert_eq!((r.key, r.shaders), (0xabcd_ef01, shaders));
        let (vs, ps, gs) = (b"vs".as_slice(), b"pixel".as_slice(), b"g".as_slice());
        let back = r.desc([Some(vs), Some(ps), None, None, Some(gs)]);
        let key = |d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC| unsafe { super::super::real::graphics_blob_key(d, b"dxil", None, None, &[]) };
        assert_eq!(key(&back), key(&d), "the state and the input layout");
        assert_ne!(key(&back), key(&described()), "(the input layout is in the key)");
        assert_eq!(unsafe { encode(0xabcd_ef01, shaders, &back) }, payload);
        assert_eq!((back.VS.BytecodeLength, back.PS.BytecodeLength, back.DS.BytecodeLength, back.GS.BytecodeLength), (2, 5, 0, 1));
        assert!(back.pRootSignature.is_none());
        // a description without an input layout
        let plain = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let back = pipeline(&plain).desc([None; 5]);
        assert_eq!((back.InputLayout.NumElements, back.InputLayout.pInputElementDescs.is_null()), (0, true));
        assert_eq!(key(&back), key(&described()));
    }

    #[test]
    fn a_shader_entry_and_a_damaged_payload() {
        match decode(&shader_entry(0x77, b"code")) {
            Some(Entry::Shader(k, b)) => assert_eq!((k, b.as_slice()), (0x77, b"code".as_slice())),
            _ => panic!("not a shader entry"),
        }
        let payload = unsafe { encode(9, [9, 0, 0, 0, 0], &described()) };
        assert!(decode(&payload[..payload.len() - 1]).is_none(), "cut short");
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none(), "a byte too many");
        assert!(decode(&[u8::MAX, 0, 0, 0, 0, 0, 0, 0, 0]).is_none(), "another kind of entry");
    }

    #[test]
    fn a_mesh_entry_preserves_moved_shader_slot_order_and_state() {
        let layout = [
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS,
        ].map(|kind| kind.0 as u32);
        let shaders = [0x13, 0x27];
        let mut desc = described();
        let ps = b"pixel";
        desc.PS = D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() };
        let payload = encode_mesh(0x1234, shaders, &layout, &desc, false).unwrap();
        let Some(Entry::MeshPipeline(record)) = decode(&payload) else { panic!("expected a mesh entry") };
        assert_eq!((record.key, record.shaders), (0x1234, shaders));
        assert_eq!(record.layout, layout);
        assert_eq!(record.state().RasterizerState.DepthBias, desc.RasterizerState.DepthBias);
        assert_eq!(record.state().RTVFormats, desc.RTVFormats);
        assert!(record.state().PS.pShaderBytecode.is_null());
        assert_eq!(encode_mesh(record.key, record.shaders, &record.layout, record.state(), record.depth_bounds).unwrap(), payload);
    }

    #[test]
    fn mesh_entries_require_supported_unique_layout_and_exact_payload() {
        let ms = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32;
        let moved = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS.0 as u32;
        let ps = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS.0 as u32;
        let input = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT.0 as u32;
        let d = described();
        let stream_output = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT.0 as u32;
        for layout in [vec![], vec![ms, moved], vec![ms, ms], vec![ms, ps, ps], vec![ms, stream_output], vec![ms, 11, 21]] {
            assert!(encode_mesh(1, [1, 0], &layout, &d, false).is_none(), "unsupported layout {layout:?}");
        }
        assert!(encode_mesh(1, [1, 2], &[ms], &d, false).is_none());
        assert!(encode_mesh(1, [0, 0], &[ms], &d, false).is_none());
        let payload = encode_mesh(1, [1, 0], &[ms], &d, false).unwrap();
        assert!(decode(&payload[..payload.len() - 1]).is_none());
        assert!(decode(&[payload.as_slice(), &[0]].concat()).is_none());

        let count_at = 1 + 3 * std::mem::size_of::<u64>();
        let mut invalid = payload.clone();
        invalid[count_at] = MAX_MESH_LAYOUT as u8 + 1;
        assert!(decode(&invalid).is_none());
        invalid[count_at] = 1;
        invalid[count_at + 1] = input as u8;
        assert!(decode(&invalid).is_none());
        let state_at = count_at + 2;
        let overlong = [&payload[..state_at], &[0x81, 0], &payload[state_at + 1..]].concat();
        assert!(decode(&overlong).is_none());
    }

    #[test]
    fn mesh_bounds_and_empty_subobjects_survive_the_worker_job() {
        let layout = [0, 25, 2, 3, 4, 5, 8, 9, 10, 21, 17, 12, 14, 15, 16];
        let desc = described();
        for bounds in [false, true] {
            let job = encode_mesh(1, [1, 0], &layout, &desc, bounds).unwrap();
            let Some(Entry::MeshPipeline(record)) = decode(&job) else { panic!("mesh record missing") };
            assert_eq!(record.layout, layout);
            assert_eq!(record.depth_bounds, bounds);
            assert_eq!(record.shaders, [1, 0]);
            let state = depth_stencil1(&record.state().DepthStencilState, record.depth_bounds);
            assert_eq!(state.BackFace, desc.DepthStencilState.BackFace);
            assert_eq!(state.DepthBoundsTestEnable.as_bool(), bounds);
            assert!(decode(&job[..job.len() - 1]).is_none());
            let mut bad = job; *bad.last_mut().unwrap() = 2;
            assert!(decode(&bad).is_none());
        }
        assert!(encode_mesh(1, [1, 0], &[25, 11], &desc, true).is_none());
    }

    #[test]
    fn complete_jobs_reject_damaged_or_unknown_entries() {
        let dir = directory("complete-job");
        let path = dir.0.join("job.bin");
        assert!(read_job(&path).is_err());
        {
            let mut writer = Writer::open(&path, u64::MAX).unwrap();
            writer.add(&shader_entry(5, b"shader")).unwrap();
        }
        assert_eq!(read_job(&path).unwrap().len(), 1);
        let original = std::fs::read(&path).unwrap();
        std::fs::write(&path, [&original[..], &[1, 2]].concat()).unwrap();
        assert!(read_job(&path).is_err());
        assert_eq!(read(&path).len(), 1);
        std::fs::write(&path, original).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert!(read_job(&path).is_err());
    }

    #[test]
    fn history_reader_keeps_verified_entries_after_an_incomplete_final_append() {
        let dir = directory("history-tail");
        let path = dir.0.join("history.bin");
        let first = shader_entry(5, b"shader");
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&first).unwrap();
        drop(writer);
        let original = std::fs::read(&path).unwrap();
        let mut writer = Writer::open(&path, u64::MAX).unwrap();
        writer.add(&shader_entry(6, b"next")).unwrap();
        drop(writer);
        let complete = std::fs::read(&path).unwrap();
        let second = &complete[original.len()..];
        for tail in [&second[..3], &second[..second.len() - 2]] {
            std::fs::write(&path, [original.as_slice(), tail].concat()).unwrap();
            assert_eq!(read_history_payloads(&path).unwrap(), vec![first.clone()]);
            assert!(read_job(&path).is_err(), "worker jobs still require whole frames");
        }
        let mut corrupt = original;
        corrupt[HEADER + 8] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert!(read_history_payloads(&path).is_err(), "a complete but corrupt frame is not a torn append");
        std::fs::write(&path, &complete).unwrap();
        Writer::open(&path, u64::MAX).unwrap().add(&[0xff]).unwrap();
        assert_eq!(read_history_payloads(&path).unwrap(), vec![first, shader_entry(6, b"next")]);
        assert!(read_job(&path).is_err(), "an unsupported worker entry remains an error");
    }

    #[test]
    fn legacy_pipeline_and_mesh_entries_share_version_one_history() {
        let dir = directory("mesh-version-one");
        let path = dir.0.join("records.bin");
        let legacy = unsafe { encode(3, [3, 0, 0, 0, 0], &described()) };
        let shader = shader_entry(5, b"mesh");
        let mesh = encode_mesh(5, [5, 0], &[D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS.0 as u32], &described(), false).unwrap();
        let mut writer = Writer::open(&path, 1 << 20).unwrap();
        writer.add(&legacy).unwrap();
        writer.add(&mesh).unwrap();
        writer.add(&shader).unwrap();
        drop(writer);
        assert_eq!(&std::fs::read(&path).unwrap()[8..HEADER], &1u32.to_le_bytes());
        assert_eq!(read(&path), vec![legacy.clone(), mesh.clone(), shader.clone()]);
        assert_eq!(pipeline(&legacy).key, 3);
        assert!(matches!(decode(&mesh), Some(Entry::MeshPipeline(_))));
        assert!(matches!(decode(&shader), Some(Entry::Shader(5, _))));
    }

    /// Written, read back in order, each entry once; a file cut short in its last entry keeps the
    /// ones before it and the writer goes on after them.
    #[test]
    fn entries_are_written_once_and_read_back() {
        let dir = directory("round");
        let p = dir.0.join("cache").join("records.bin");
        let a = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let b = shader_entry(2, b"shader");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::New);
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&b).unwrap()), (2, Added::Known), "known from the file");
        drop(w);
        // a run cut short in its third entry
        let whole = std::fs::read(&p).unwrap();
        std::fs::write(&p, [whole.as_slice(), &[40, 0, 0, 0, 1, 2]].concat()).unwrap();
        assert_eq!(read(&p), vec![a.clone(), b.clone()]);
        let c = shader_entry(3, b"another");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!(w.add(&c).unwrap(), Added::New);
        drop(w);
        assert_eq!(read(&p), vec![a.clone(), b.clone(), c.clone()]);
        // a damaged entry ends the file there
        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&p, &bytes).unwrap();
        assert_eq!(read(&p), vec![a, b]);
    }

    /// A file of another version (or no file of records at all) is read as none, and the writer
    /// starts it again.
    #[test]
    fn a_file_of_another_version_is_passed_over() {
        let dir = directory("version");
        let p = dir.0.join("records.bin");
        let a = shader_entry(5, b"five");
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        w.add(&a).unwrap();
        drop(w);
        let mut bytes = std::fs::read(&p).unwrap();
        bytes[8..12].copy_from_slice(&(VERSION + 1).to_le_bytes());
        std::fs::write(&p, &bytes).unwrap();
        assert!(read(&p).is_empty());
        let mut w = Writer::open(&p, 1 << 20).unwrap();
        assert_eq!((w.count(), w.add(&a).unwrap()), (0, Added::New));
        drop(w);
        assert_eq!(read(&p), vec![a.clone()]);
        assert_eq!(&std::fs::read(&p).unwrap()[8..12], &VERSION.to_le_bytes());
        std::fs::write(&p, b"not records").unwrap();
        assert!(read(&p).is_empty());
        assert!(read(&dir.0.join("none.bin")).is_empty());
    }

    /// An entry that would take the file past its cap is not written, nor any after it.
    #[test]
    fn the_file_stops_at_its_cap() {
        assert_eq!(cap_of(None), 64 << 20);
        assert_eq!(cap_of(Some(" 2 ")), 2 << 20);
        assert_eq!(cap_of(Some("lots")), 64 << 20);
        let dir = directory("cap");
        let p = dir.0.join("records.bin");
        // (pipeline entries: a shader entry that does not fit is refused without ending the file,
        // `a_shader_that_does_not_fit_leaves_room_for_pipelines`)
        let (a, b) = unsafe { (encode(1, [1, 0, 0, 0, 0], &described()), encode(2, [2, 0, 0, 0, 0], &described())) };
        let small = unsafe { encode(3, [3, 0, 0, 0, 0], &D3D12_GRAPHICS_PIPELINE_STATE_DESC::default()) };
        assert!(small.len() < a.len() && a.len() == b.len());
        // (room for `small` after `a`, not for `b`)
        let cap = (HEADER + 8 + a.len() + 8 + small.len()) as u64;
        let mut w = Writer::open(&p, cap).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::Full);
        assert_eq!(w.add(&small).unwrap(), Added::Full, "nothing after the cap was hit");
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        drop(w);
        assert_eq!(read(&p), vec![a]);
        assert!(std::fs::metadata(&p).unwrap().len() <= cap);
    }

    /// Every made description goes to a file of its own, in the same version-1 format: each
    /// once, up to the cap, and the history of used pipelines is not touched.
    #[test]
    fn made_pipelines_have_a_file_of_their_own_in_version_one() {
        assert_eq!(made_file_name(false), "made-graphics-pipelines.bin");
        assert_eq!(made_file_name(true), "made-graphics-pipelines-lockhart.bin");
        assert_ne!(made_file_name(false), super::super::pso_async::used_file_name("used-graphics-pipelines", "bin", false));
        let dir = directory("made");
        let made = dir.0.join(made_file_name(false));
        let used = dir.0.join("used-graphics-pipelines.bin");
        let a = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let b = unsafe { encode(2, [2, 0, 0, 0, 0], &described()) };
        let mut w = Writer::open(&used, 1 << 20).unwrap();
        w.add(&a).unwrap();
        drop(w);
        let used_before = std::fs::read(&used).unwrap();
        let cap = (HEADER + 8 + a.len()) as u64;
        let mut w = Writer::open(&made, cap).unwrap();
        assert_eq!(w.add(&a).unwrap(), Added::New);
        assert_eq!(w.add(&a).unwrap(), Added::Known);
        assert_eq!(w.add(&b).unwrap(), Added::Full);
        drop(w);
        assert_eq!(&std::fs::read(&made).unwrap()[8..12], &1u32.to_le_bytes());
        assert_eq!(VERSION, 1);
        assert_eq!(read_history_payloads(&made).unwrap(), vec![a.clone()]);
        assert_eq!(std::fs::read(&used).unwrap(), used_before);
        assert_eq!(read_history_payloads(&used).unwrap(), vec![a]);
    }

    /// Shader entries take at most a quarter of the cap, counted with those already in the file,
    /// and one that does not fit leaves the file open to the pipelines' entries.
    #[test]
    fn a_shader_that_does_not_fit_leaves_room_for_pipelines() {
        let dir = directory("shader-quarter");
        let p = dir.0.join("records.bin");
        let a = unsafe { encode(1, [1, 0, 0, 0, 0], &described()) };
        let b = unsafe { encode(2, [2, 0, 0, 0, 0], &described()) };
        let small = shader_entry(5, &[1; 100]);
        let cap = 4 * (8 + small.len() as u64) + 4 * (8 + a.len() as u64) + HEADER as u64;
        let mut w = Writer::open(&p, cap).unwrap();
        assert_eq!(w.add(&small).unwrap(), Added::New);
        assert_eq!(w.add(&shader_entry(6, &vec![2; cap as usize])).unwrap(), Added::Full, "over the cap");
        assert_eq!(w.add(&shader_entry(7, &vec![3; (cap / 4) as usize])).unwrap(), Added::Full, "over the quarter");
        assert_eq!(w.add(&a).unwrap(), Added::New, "the pipelines go on");
        drop(w);
        // (the quarter counts the shader entries of earlier runs)
        let mut w = Writer::open(&p, cap).unwrap();
        let room = cap / 4 - (8 + small.len() as u64);
        assert_eq!(w.add(&shader_entry(8, &vec![4; room as usize - 8 + 1])).unwrap(), Added::Full);
        assert_eq!(w.add(&shader_entry(9, &vec![5; room as usize - 8 - 9])).unwrap(), Added::New);
        assert_eq!(w.add(&b).unwrap(), Added::New);
        drop(w);
        assert_eq!(read(&p).len(), 4);
    }

    /// The wanted list round-trips sorted, an empty one leaves no file, and each wanted shader is
    /// taken once within the size limits.
    #[test]
    fn wanted_shaders_are_listed_and_taken_once_within_their_budget() {
        let dir = directory("wanted");
        let p = dir.0.join("cache").join("wanted-shader-bytes.txt");
        let keys: HashSet<u64> = [3, 1, 2].into_iter().collect();
        write_wanted(&p, &keys).unwrap();
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "0000000000000001\n0000000000000002\n0000000000000003\n");
        assert_eq!(parse_wanted(&std::fs::read_to_string(&p).unwrap()), keys);
        write_wanted(&p, &HashSet::new()).unwrap();
        assert!(!p.exists());
        write_wanted(&p, &HashSet::new()).unwrap();
        let mut wanted = keys.clone();
        let mut used = 0;
        let blobs: [&[u8]; 3] = [b"one", b"two!", b"x"];
        let taken = take_wanted(&mut wanted, &mut used, 5, &[1, 2, 9], &blobs[..]);
        assert_eq!(taken, vec![(1, &b"one"[..])], "9 is not wanted, 2 is over the budget");
        assert_eq!((used, wanted.len()), (3, 2));
        let again: [&[u8]; 2] = [b"one", b"x"];
        let taken = take_wanted(&mut wanted, &mut used, 5, &[1, 3], &again[..]);
        assert_eq!(taken, vec![(3, &b"x"[..])], "1 is taken once");
        let big = vec![0u8; MAX_WANTED_SHADER + 1];
        assert!(take_wanted(&mut wanted, &mut 0, u64::MAX, &[2], &[big]).is_empty());
        assert!(wanted.contains(&2));
        assert_eq!(super::super::pso_async::used_file_name("wanted-shader-bytes", "txt", true), "wanted-shader-bytes-lockhart.txt");
    }

    #[test]
    fn varints_round_trip() {
        for v in [0u64, 1, 0x7f, 0x80, 0x3fff, 0x4000, u32::MAX as u64, u64::MAX] {
            let mut out = Vec::new();
            put_var(&mut out, v);
            let mut r = Reader(&out);
            assert_eq!(r.var(), Some(v));
            assert!(r.0.is_empty());
        }
        assert_eq!(Reader(&[0x80]).var(), None, "cut short");
    }
}

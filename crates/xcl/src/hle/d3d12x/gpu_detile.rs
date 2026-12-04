//! GPU compute detiling of swizzled 2D console textures.
//!
//! Instead of detiling tiled levels element-by-element on CPU workers, a `cs_5_0` compute shader
//! detiles them using the GF(2) offset tables (`ox`, `oy`, `hx`, `hy` from `gpu::tiling`) into a
//! 256-byte-pitched linear DEFAULT-heap scratch buffer right before `CopyTextureRegion`.
//!
//! When a piece's tiled blocks lie in a committed UMA window opened by the same device (host
//! memory, as an upload buffer is), the compute pass reads the title's blocks straight from that
//! UMA window without copying or hashing them on the CPU, including mip-tail levels. Otherwise,
//! pieces of at least `XCL_GPU_DETILE_MIN_BYTES` have their raw tiled blocks copied sequentially
//! into the upload buffer and detiled on the GPU.
//!
//! Env vars:
//! - `XCL_GPU_DETILE=0` disables GPU compute detiling (default: on).
//! - `XCL_GPU_DETILE_MIN_BYTES=<bytes>` sets the minimum raw-block byte size of a non-direct piece
//!   to run on the GPU (default: 256 KiB = 4 × 64 KiB tiles).
//! - `XCL_GPU_DETILE_DIRECT=0`: always copy the raw blocks into the upload buffer instead of
//!   reading straight from the committed UMA window.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::transmute_copy;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

use crate::gpu::tiling::{Chain, Rect};

/// Minimum raw tiled bytes of one non-direct piece to detile on the GPU by default (4 × 64 KiB).
pub(super) const DEFAULT_MIN_BYTES: u64 = 256 << 10;

/// Number of 32-bit root constants passed per detile dispatch.
const ROOT_DWORDS: usize = 18;

/// Threads in x of a dispatch of `width` elements of `elem_bytes`: one element each, or one
/// dword of `4 / elem_bytes` elements for smaller ones.
fn threads_x(width: u32, elem_bytes: u32) -> u32 {
    if elem_bytes >= 4 {
        width
    } else {
        (width * elem_bytes).div_ceil(4)
    }
}

fn hlsl(elem_bytes: u32) -> String {
    let copy = match elem_bytes {
        16 => "dst.Store4(d, src.Load4(s));",
        8 => "dst.Store2(d, src.Load2(s));",
        4 => "dst.Store(d, src.Load(s));",
        1 | 2 => return hlsl_packed(elem_bytes),
        _ => unreachable!("unsupported GPU detile element size {elem_bytes}"),
    };
    format!(
        r#"
cbuffer Params : register(b0) {{
    uint width;
    uint height;
    uint x0;
    uint y0;
    uint bx0;
    uint by0;
    uint cols;
    uint log2_bw;
    uint log2_bh;
    uint log2_blk;
    uint hx_mask;
    uint hy_mask;
    uint ox_off;
    uint oy_off;
    uint hx_off;
    uint hy_off;
    uint dst_pitch;
    uint fixed_xor;
}};
ByteAddressBuffer tables : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    if (id.x >= width || id.y >= height) return;
    uint gx = x0 + id.x;
    uint gy = y0 + id.y;
    uint bx = gx >> log2_bw;
    uint by = gy >> log2_bh;
    uint xi = gx & ((1u << log2_bw) - 1u);
    uint yi = gy & ((1u << log2_bh) - 1u);
    uint inblk = tables.Load(ox_off + (xi << 2))
               ^ tables.Load(oy_off + (yi << 2))
               ^ tables.Load(hx_off + ((bx & hx_mask) << 2))
               ^ tables.Load(hy_off + ((by & hy_mask) << 2))
               ^ fixed_xor;
    uint s = (((by - by0) * cols + (bx - bx0)) << log2_blk) + inblk;
    uint d = id.y * dst_pitch + id.x * {elem_bytes}u;
    {copy}
}}
"#
    )
}

/// 1- and 2-byte elements: a thread gathers the `4 / E` elements of one dword of a linear row
/// (byte-address loads are of whole dwords) and stores it; rows are 256-byte pitched, so the
/// dword past a row's last element stays inside its pitch.
fn hlsl_packed(elem_bytes: u32) -> String {
    let (n, mask) = (4 / elem_bytes, if elem_bytes == 1 { "0xFFu" } else { "0xFFFFu" });
    format!(
        r#"
cbuffer Params : register(b0) {{
    uint width;
    uint height;
    uint x0;
    uint y0;
    uint bx0;
    uint by0;
    uint cols;
    uint log2_bw;
    uint log2_bh;
    uint log2_blk;
    uint hx_mask;
    uint hy_mask;
    uint ox_off;
    uint oy_off;
    uint hx_off;
    uint hy_off;
    uint dst_pitch;
    uint fixed_xor;
}};
ByteAddressBuffer tables : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint first = id.x * {n}u;
    if (first >= width || id.y >= height) return;
    uint gy = y0 + id.y;
    uint by = gy >> log2_bh;
    uint row_xor = tables.Load(oy_off + ((gy & ((1u << log2_bh) - 1u)) << 2))
                 ^ tables.Load(hy_off + ((by & hy_mask) << 2))
                 ^ fixed_xor;
    uint row = (by - by0) * cols;
    uint v = 0u;
    [unroll] for (uint j = 0u; j < {n}u; j++) {{
        uint x = first + j;
        if (x < width) {{
            uint gx = x0 + x;
            uint bx = gx >> log2_bw;
            uint inblk = tables.Load(ox_off + ((gx & ((1u << log2_bw) - 1u)) << 2))
                       ^ tables.Load(hx_off + ((bx & hx_mask) << 2))
                       ^ row_xor;
            uint s = ((row + (bx - bx0)) << log2_blk) + inblk;
            v |= ((src.Load(s & ~3u) >> ((s & 3u) * 8u)) & {mask}) << (j * {elem_bytes}u * 8u);
        }}
    }}
    dst.Store(id.y * dst_pitch + id.x * 4u, v);
}}
"#
    )
}

pub(super) fn parse_enabled(v: Option<&str>) -> bool {
    v.map_or(true, |v| v.trim() != "0")
}

pub(super) fn parse_min_bytes(v: Option<&str>) -> u64 {
    v.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_MIN_BYTES)
}

/// `XCL_GPU_DETILE=0`: detile every texture on the CPU.
pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("XCL_GPU_DETILE").ok().as_deref()))
}

/// `XCL_GPU_DETILE_MIN_BYTES`: smallest non-direct piece (raw tiled bytes) sent to the GPU detile pass.
pub(super) fn min_bytes() -> u64 {
    static MIN: OnceLock<u64> = OnceLock::new();
    *MIN.get_or_init(|| parse_min_bytes(std::env::var("XCL_GPU_DETILE_MIN_BYTES").ok().as_deref()))
}

/// `XCL_GPU_DETILE_DIRECT=0`: copy the raw blocks of every GPU-detiled piece into the upload buffer.
pub(super) fn direct_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_enabled(std::env::var("XCL_GPU_DETILE_DIRECT").ok().as_deref()))
}

/// The GPU address of `len` bytes of the title's memory at `p` when the GPU reads that memory
/// itself: a committed coherent UMA window `dev` opened as a heap (not a copy of it in video
/// memory; another device has no address for it).
pub(super) fn direct_va(dev: &ID3D12Device, p: usize, len: usize) -> Option<u64> {
    let u = crate::gpu::uma::existing()?;
    if !direct_enabled() || !u.in_committed_window(p, len) || u.is_gpu_copy(p) || super::real::uma_device() != dev.as_raw() as usize {
        return None;
    }
    super::real::uma_va_of(p).filter(|va| va % 4 == 0)
}

pub(super) static DISPATCHES: AtomicU64 = AtomicU64::new(0);
pub(super) static DETILED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether one 2D piece can be detiled by the compute pass (`tail`: a level in the mip tail too,
/// read where it lies in the tail block).
pub(super) fn eligible(c: &Chain, level: usize, rect: Rect, raw_bytes: u64, linear_bytes: u64, min_bytes: u64, tail: bool) -> bool {
    let (t, l) = (&c.layout, &c.levels[level]);
    let e = 1usize << t.elem_log2;
    if raw_bytes < min_bytes || raw_bytes == 0 || raw_bytes > u32::MAX as u64 || linear_bytes == 0 || linear_bytes > u32::MAX as u64 {
        return false;
    }
    if t.mode == 0 || t.block_d != 1 || (!tail && (l.tail.is_some() || l.origin != (0, 0))) {
        return false;
    }
    if !matches!(e, 1 | 2 | 4 | 8 | 16) || (t.base_xor & (e - 1)) != 0 {
        return false;
    }
    if !t.block_w.is_power_of_two() || !t.block_h.is_power_of_two() || !t.block_bytes.is_power_of_two() {
        return false;
    }
    let (_, _, hx, hy, _) = t.gpu_detile_tables(0);
    hx.len().is_power_of_two() && hy.len().is_power_of_two() && rect.x1 > rect.x0 && rect.y1 > rect.y0
}

/// Packed GF(2) lookup tables (`ox`, `oy`, `hx`, `hy`) deduplicated across one upload batch.
#[derive(Default)]
pub(super) struct TablePack {
    words: Vec<u32>,
    seen: HashMap<(usize, usize, usize, usize), (u32, u32, u32, u32)>,
}

impl TablePack {
    pub(super) fn add(&mut self, ox: &'static [u32], oy: &'static [u32], hx: &'static [u32], hy: &'static [u32]) -> (u32, u32, u32, u32) {
        let key = (ox.as_ptr() as usize, oy.as_ptr() as usize, hx.as_ptr() as usize, hy.as_ptr() as usize);
        if let Some(&offs) = self.seen.get(&key) {
            return offs;
        }
        let mut push = |v: &[u32]| {
            let at = (self.words.len() * 4) as u32;
            self.words.extend_from_slice(v);
            at
        };
        let offs = (push(ox), push(oy), push(hx), push(hy));
        self.seen.insert(key, offs);
        offs
    }

    pub(super) fn bytes(&self) -> u64 {
        (self.words.len() * 4) as u64
    }

    pub(super) fn words(&self) -> &[u32] {
        &self.words
    }
}

/// Parameters for one compute detile dispatch.
#[derive(Clone, Copy)]
pub(super) struct Dispatch {
    pub elem_bytes: u32,
    pub params: [u32; ROOT_DWORDS],
    pub raw_at: u64,
    /// GPU address of the piece's first block where the GPU reads the title's memory itself
    /// (blocks `cols` to a row as laid out there), 0: raw blocks packed at `raw_at`
    pub src_va: u64,
    pub dst_at: u64,
    pub linear_bytes: u64,
    pub groups: [u32; 2],
}

impl Dispatch {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        c: &Chain,
        level: usize,
        slice: usize,
        rect: Rect,
        bx0: usize,
        by0: usize,
        cols: usize,
        raw_at: u64,
        dst_at: u64,
        dst_pitch: u32,
        linear_bytes: u64,
        tables: &mut TablePack,
    ) -> Self {
        let t = &c.layout;
        let elem_bytes = 1u32 << t.elem_log2;
        let (ox, oy, hx, hy, fixed_xor) = t.gpu_detile_tables(slice);
        let (ox_off, oy_off, hx_off, hy_off) = tables.add(ox, oy, hx, hy);
        let width = (rect.x1 - rect.x0) as u32;
        let height = (rect.y1 - rect.y0) as u32;
        // (in the coordinates of the blocks: a level in the mip tail lies inside its block)
        let origin = c.levels[level].origin;
        let params = [
            width,
            height,
            (rect.x0 + origin.0) as u32,
            (rect.y0 + origin.1) as u32,
            bx0 as u32,
            by0 as u32,
            cols as u32,
            t.block_w.trailing_zeros(),
            t.block_h.trailing_zeros(),
            t.block_bytes.trailing_zeros(),
            hx.len() as u32 - 1,
            hy.len() as u32 - 1,
            ox_off,
            oy_off,
            hx_off,
            hy_off,
            dst_pitch,
            fixed_xor,
        ];
        Dispatch { elem_bytes, params, raw_at, src_va: 0, dst_at, linear_bytes, groups: [threads_x(width, elem_bytes).div_ceil(16), height.div_ceil(16)] }
    }
}

pub(super) struct GpuDetile {
    rs: ID3D12RootSignature,
    pso_1: ID3D12PipelineState,
    pso_2: ID3D12PipelineState,
    pso_4: ID3D12PipelineState,
    pso_8: ID3D12PipelineState,
    pso_16: ID3D12PipelineState,
}

// SAFETY: D3D12 root signatures and pipeline states are immutable and free-threaded.
unsafe impl Send for GpuDetile {}
unsafe impl Sync for GpuDetile {}

/// The compute detile pass on `dev`, cached per device (None: unavailable on this device).
pub(super) unsafe fn of(dev: &ID3D12Device) -> Option<Arc<GpuDetile>> {
    static MADE: Mutex<Vec<(usize, Option<Arc<GpuDetile>>)>> = Mutex::new(Vec::new());
    let key = dev.as_raw() as usize;
    {
        let g = MADE.lock().unwrap();
        if let Some((_, d)) = g.iter().find(|(k, _)| *k == key) {
            return d.clone();
        }
    }
    let made = match super::title_textures::own_work(|| GpuDetile::new(dev)) {
        Ok(d) => Some(Arc::new(d)),
        Err(e) => {
            crate::xlog_warn!("texture upload: GPU compute detiling unavailable, falling back to CPU ({e})");
            None
        }
    };
    let mut g = MADE.lock().unwrap();
    if let Some((_, d)) = g.iter().find(|(k, _)| *k == key) {
        return d.clone();
    }
    if g.len() >= 8 {
        g.remove(0);
    }
    g.push((key, made.clone()));
    made
}

impl GpuDetile {
    unsafe fn new(dev: &ID3D12Device) -> Result<Self, String> {
        let root = |ty, anonymous| D3D12_ROOT_PARAMETER { ParameterType: ty, Anonymous: anonymous, ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL };
        let view = |ty, k| root(ty, D3D12_ROOT_PARAMETER_0 { Descriptor: D3D12_ROOT_DESCRIPTOR { ShaderRegister: k, RegisterSpace: 0 } });
        let params = [
            root(
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                D3D12_ROOT_PARAMETER_0 { Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: ROOT_DWORDS as u32 } },
            ),
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            view(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
            view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC { NumParameters: params.len() as u32, pParameters: params.as_ptr(), ..Default::default() };
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None).map_err(|e| format!("root signature: {e}"))?;
        let blob = blob.ok_or("root signature")?;
        let rs: ID3D12RootSignature = dev
            .CreateRootSignature(0, std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize()))
            .map_err(|e| format!("CreateRootSignature: {e}"))?;
        let make_pso = |e: u32| -> Result<ID3D12PipelineState, String> {
            let cs = super::real::compile(&hlsl(e), "cs_5_0");
            if cs.is_empty() {
                return Err(format!("GPU detile cs_5_0 shader (E={e}) failed to compile"));
            }
            let code = D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr() as *const c_void, BytecodeLength: cs.len() };
            dev.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC { pRootSignature: transmute_copy(&rs), CS: code, ..Default::default() })
                .map_err(|err| format!("CreateComputePipelineState (E={e}): {err}"))
        };
        Ok(GpuDetile { pso_1: make_pso(1)?, pso_2: make_pso(2)?, pso_4: make_pso(4)?, pso_8: make_pso(8)?, pso_16: make_pso(16)?, rs })
    }

    fn pso(&self, elem_bytes: u32) -> &ID3D12PipelineState {
        match elem_bytes {
            1 => &self.pso_1,
            2 => &self.pso_2,
            4 => &self.pso_4,
            8 => &self.pso_8,
            16 => &self.pso_16,
            _ => unreachable!("unsupported GPU detile element size {elem_bytes}"),
        }
    }

    /// Record all GPU compute detile dispatches from `job_va` (tables at offset 0, raw blocks at
    /// `d.raw_at` or direct UMA `d.src_va`) into `detile_va` (linear rows at `d.dst_at`). Caller
    /// handles buffer barriers.
    pub(super) unsafe fn record(&self, list: &ID3D12GraphicsCommandList, job_va: u64, detile_va: u64, dispatches: &[Dispatch]) {
        if dispatches.is_empty() {
            return;
        }
        list.SetComputeRootSignature(&self.rs);
        list.SetComputeRootShaderResourceView(1, job_va);
        let mut bound_elem = 0u32;
        let mut total_bytes = 0u64;
        for d in dispatches {
            if d.elem_bytes != bound_elem {
                list.SetPipelineState(self.pso(d.elem_bytes));
                bound_elem = d.elem_bytes;
            }
            list.SetComputeRoot32BitConstants(0, ROOT_DWORDS as u32, d.params.as_ptr() as *const c_void, 0);
            list.SetComputeRootShaderResourceView(2, if d.src_va != 0 { d.src_va } else { job_va + d.raw_at });
            list.SetComputeRootUnorderedAccessView(3, detile_va + d.dst_at);
            list.Dispatch(d.groups[0], d.groups[1], 1);
            total_bytes += d.linear_bytes;
        }
        DISPATCHES.fetch_add(dispatches.len() as u64, Ordering::Relaxed);
        DETILED_BYTES.fetch_add(total_bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_parsing_defaults_and_overrides() {
        assert!(parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        assert!(parse_enabled(Some("true")));
        assert!(!parse_enabled(Some("0")));
        assert!(!parse_enabled(Some(" 0 ")));
        assert_eq!(parse_min_bytes(None), DEFAULT_MIN_BYTES);
        assert_eq!(parse_min_bytes(Some("0")), 0);
        assert_eq!(parse_min_bytes(Some("65536")), 65536);
        assert_eq!(parse_min_bytes(Some("invalid")), DEFAULT_MIN_BYTES);
    }

    #[test]
    fn table_pack_deduplicates_identical_layouts() {
        let l1 = crate::gpu::tiling::Layout::new(25, 2, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let l2 = crate::gpu::tiling::Layout::new(25, 2, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let l3 = crate::gpu::tiling::Layout::new(27, 4, crate::gpu::texture::CONSOLE_PIPES).unwrap();
        let mut pack = TablePack::default();
        let (ox1, oy1, hx1, hy1, _) = l1.gpu_detile_tables(0);
        let (ox2, oy2, hx2, hy2, _) = l2.gpu_detile_tables(1);
        let (ox3, oy3, hx3, hy3, _) = l3.gpu_detile_tables(0);
        let a = pack.add(ox1, oy1, hx1, hy1);
        let b = pack.add(ox2, oy2, hx2, hy2);
        assert_eq!(a, b, "same layout shares one table copy");
        let after_first = pack.bytes();
        let c = pack.add(ox3, oy3, hx3, hy3);
        assert_ne!(a, c);
        assert!(pack.bytes() > after_first);
    }

    #[test]
    fn eligible_checks_modes_element_sizes_and_tails() {
        use crate::gpu::texture::CONSOLE_PIPES;
        use crate::gpu::tiling::Layout;
        let full = |c: &Chain, level: usize| Rect { x0: 0, y0: 0, x1: c.levels[level].width, y1: c.levels[level].height };
        for e in 0..=4 {
            let c = Chain::new(Layout::new(9, e, CONSOLE_PIPES).unwrap(), 512, 512, 1, 10);
            assert!(eligible(&c, 0, full(&c, 0), 65536, 65536, 0, false), "E={} mip 0 eligible", 1 << e);
            let tail_level = c.levels.iter().position(|l| l.tail.is_some()).unwrap();
            assert!(!eligible(&c, tail_level, full(&c, tail_level), 65536, 256, 0, false), "tail rejected when tail=false");
            assert!(eligible(&c, tail_level, full(&c, tail_level), 65536, 256, 0, true), "tail accepted when tail=true");
        }
        // Linear mode rejected
        let lin = Chain::new(Layout::new(0, 2, CONSOLE_PIPES).unwrap(), 512, 512, 1, 1);
        assert!(!eligible(&lin, 0, full(&lin, 0), 1 << 20, 1 << 20, 0, true));
        // Thick 3D mode (block_d > 1) rejected
        let thick = Chain::new_3d(Layout::new(5, 2, CONSOLE_PIPES).unwrap(), 64, 64, 16, 1, 1);
        if thick.layout.block_d > 1 {
            assert!(!eligible(&thick, 0, full(&thick, 0), 65536, 65536, 0, true));
        }
    }
}

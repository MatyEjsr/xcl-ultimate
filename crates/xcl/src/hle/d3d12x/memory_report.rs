//! Process and adapter memory against their budgets, split into XCL-owned parts (#2697).

pub fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("XCL_ACTIVITY").is_some())
}

/// `XCL_VRAM_ATTRIBUTION` (on; `=0` off): the memory line names more owners of the video memory
/// (the title's DEFAULT heaps and committed resources, small-texture heaps, heaps held for late
/// release or retiring, XCL's own buffers, the view heaps, the swap chain, UMA shadows) and the
/// pipelines built and reserved textures, and the title's heaps and committed resources are
/// counted without `XCL_MEM_TRACE`. Logging only.
pub fn attribution() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_ATTRIBUTION").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_ATTRIBUTION={} - {}",
            on as u8,
            if on { "the memory line names the title's DEFAULT heaps and committed resources, small-texture heaps, held and retiring heaps, XCL's buffers (named and unnamed), view heaps, swap chain, UMA shadows, depth UAV twins, two-pass buffers let go but not destroyed yet and query heaps" } else { "the memory line names XCL's parts only, as before" }
        );
        on
    })
}

/// What a ledger (`Ledger`) counts its object in: an index into `LEDGER_BYTES` / `LEDGER_COUNT`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Ledgered {
    /// XCL's own committed DEFAULT buffers that a site names (`note_xcl_buffer`): "XCL buffers"
    XclBuffers = 0,
    /// the two-pass buffers (`bind::TwoPassBuf`) in local video memory for as long as D3D12 has
    /// them: alive less what `bind` counts alive there is what was let go and is not destroyed yet
    /// (held for late release)
    TwoPass = 1,
    /// the depth UAV twins and the buffers their stencil planes are copied through (`depth_uav`)
    DepthTwins = 2,
    /// committed DEFAULT buffers XCL made through the device's hooks that no site names (the
    /// census in `real`'s creators): "XCL buffers unnamed"
    XclUnnamed = 3,
    /// DEFAULT heaps XCL made through the device's hooks (the census; its parts are named)
    XclHeaps = 4,
    /// query heaps of the title and XCL, at their queries' result bytes (an estimate)
    QueryHeaps = 5,
    /// command allocators alive (a count)
    Allocators = 6,
    /// command lists alive (a count)
    Lists = 7,
    /// `TwoPass` of those in system memory (`XCL_TWO_PASS_L0`): up to 82f631d4 they were in
    /// `TwoPass`, so the video memory part "two-pass buffers let go, not destroyed yet" (alive less
    /// those alive in video memory) held every one alive in system memory too – 581-609 MB of it
    /// while 233-609 MB were alive there
    TwoPassSystem = 8,
}

const LEDGERS: usize = 9;

/// bytes and count of the objects alive with a ledger of each kind (`Ledgered`)
static LEDGER_BYTES: [std::sync::atomic::AtomicU64; LEDGERS] = [const { std::sync::atomic::AtomicU64::new(0) }; LEDGERS];
static LEDGER_COUNT: [std::sync::atomic::AtomicU64; LEDGERS] = [const { std::sync::atomic::AtomicU64::new(0) }; LEDGERS];

/// The private data put on an object of D3D12's (`ledger_on`, `name_ledgered`): a COM object
/// whose last release, when D3D12 lets the object go, takes its bytes and itself off its kind.
#[repr(C)]
struct Ledger {
    vtbl: &'static LedgerVtbl,
    refs: std::sync::atomic::AtomicU32,
    bytes: u64,
    /// its `Ledgered` (a named buffer of the census moves from `XclUnnamed` to its name)
    what: std::sync::atomic::AtomicUsize,
}

#[repr(C)]
struct LedgerVtbl {
    query_interface: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

static LEDGER_VTBL: LedgerVtbl = LedgerVtbl { query_interface: ledger_query, add_ref: ledger_add_ref, release: ledger_release };

/// the private data's GUID (XCL's own)
const LEDGER_GUID: windows::core::GUID = windows::core::GUID::from_u128(0x7c1e_5a0b_3d2f_4e8a_9b61_0c4d_2a7f_e913);

unsafe extern "system" fn ledger_query(this: *mut std::ffi::c_void, riid: *const windows::core::GUID, ppv: *mut *mut std::ffi::c_void) -> windows::core::HRESULT {
    if ppv.is_null() {
        return windows::Win32::Foundation::E_POINTER;
    }
    if !riid.is_null() && *riid == <windows::core::IUnknown as windows::core::Interface>::IID {
        ledger_add_ref(this);
        *ppv = this;
        return windows::Win32::Foundation::S_OK;
    }
    *ppv = std::ptr::null_mut();
    windows::Win32::Foundation::E_NOINTERFACE
}

unsafe extern "system" fn ledger_add_ref(this: *mut std::ffi::c_void) -> u32 {
    (*(this as *const Ledger)).refs.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// `bytes` and one object off (`on` false) or onto `LEDGER_*[what]`, not below 0.
fn ledger_count(what: usize, bytes: u64, on: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if on {
        LEDGER_BYTES[what].fetch_add(bytes, Relaxed);
        LEDGER_COUNT[what].fetch_add(1, Relaxed);
    } else {
        let _ = LEDGER_BYTES[what].fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(bytes)));
        let _ = LEDGER_COUNT[what].fetch_update(Relaxed, Relaxed, |v| Some(v.saturating_sub(1)));
    }
}

unsafe extern "system" fn ledger_release(this: *mut std::ffi::c_void) -> u32 {
    let left = (*(this as *const Ledger)).refs.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
    if left == 0 {
        let l = Box::from_raw(this as *mut Ledger);
        ledger_count(l.what.load(std::sync::atomic::Ordering::Relaxed), l.bytes, false);
    }
    left
}

/// A new ledger of `bytes` in `what` on `obj` (any D3D12 object: an `ID3D12Object`), counted
/// until D3D12 lets `obj` go. Replaces a ledger it had (whose release takes its own bytes off).
/// Not with `XCL_VRAM_ATTRIBUTION=0`.
pub(super) unsafe fn ledger_on(obj: *mut std::ffi::c_void, what: Ledgered, bytes: u64) {
    use windows::Win32::Graphics::Direct3D12::ID3D12Object;
    if obj.is_null() || !attribution() {
        return;
    }
    let Some(o) = <ID3D12Object as windows::core::Interface>::from_raw_borrowed(&obj) else { return };
    let raw = Box::into_raw(Box::new(Ledger { vtbl: &LEDGER_VTBL, refs: std::sync::atomic::AtomicU32::new(1), bytes, what: std::sync::atomic::AtomicUsize::new(what as usize) })) as *mut std::ffi::c_void;
    ledger_count(what as usize, bytes, true);
    // (ours: one reference, dropped at the end; D3D12 takes its own)
    let unk = <windows::core::IUnknown as windows::core::Interface>::from_raw(raw);
    let _ = o.SetPrivateDataInterface(&LEDGER_GUID, &unk);
}

/// `obj`'s ledger now counts in `what`: the census's (`XclUnnamed`, made by `real`'s creators)
/// moves there with its bytes, else a new one of `bytes` is put on it (`ledger_on`).
unsafe fn name_ledgered(obj: *mut std::ffi::c_void, what: Ledgered, bytes: u64) {
    use windows::Win32::Graphics::Direct3D12::ID3D12Object;
    if obj.is_null() || !attribution() {
        return;
    }
    let Some(o) = <ID3D12Object as windows::core::Interface>::from_raw_borrowed(&obj) else { return };
    let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
    let mut size = std::mem::size_of::<*mut std::ffi::c_void>() as u32;
    // (data set by SetPrivateDataInterface comes back as the interface, with a reference of ours)
    if o.GetPrivateData(&LEDGER_GUID, &mut size, Some(&mut p as *mut _ as *mut std::ffi::c_void)).is_ok()
        && size as usize == std::mem::size_of::<*mut std::ffi::c_void>()
        && !p.is_null()
    {
        let unk = <windows::core::IUnknown as windows::core::Interface>::from_raw(p);
        let l = p as *const Ledger;
        if std::ptr::eq((*l).vtbl, &LEDGER_VTBL) {
            let was = (*l).what.swap(what as usize, std::sync::atomic::Ordering::Relaxed);
            if was != what as usize {
                ledger_count(was, (*l).bytes, false);
                ledger_count(what as usize, (*l).bytes, true);
            }
            drop(unk);
            return;
        }
        drop(unk);
    }
    ledger_on(obj, what, bytes);
}

/// XCL made `buffer`, a committed DEFAULT buffer of `width` bytes, for its own use: counted in
/// "XCL buffers" until D3D12 lets it go (its private data's release; not with
/// `XCL_VRAM_ATTRIBUTION=0`). A committed resource takes whole 64 KiB pages.
pub(super) fn note_xcl_buffer(buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, width: u64) {
    note_buffer(buffer, Ledgered::XclBuffers, width);
}

/// `res`, a committed DEFAULT resource of XCL's of `bytes` (rounded up to whole 64 KiB pages),
/// is counted in `what` until D3D12 lets it go (`note_xcl_buffer`).
pub(super) fn note_buffer(res: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, what: Ledgered, bytes: u64) {
    unsafe { name_ledgered(windows::core::Interface::as_raw(res), what, bytes.max(1).next_multiple_of(64 << 10)) }
}

/// (bytes, count) of the objects alive with a ledger in `what`.
pub(super) fn ledgered(what: Ledgered) -> (u64, u64) {
    let k = what as usize;
    (LEDGER_BYTES[k].load(std::sync::atomic::Ordering::Relaxed), LEDGER_COUNT[k].load(std::sync::atomic::Ordering::Relaxed))
}

/// The bytes of XCL's own committed DEFAULT buffers alive (`note_xcl_buffer`).
pub(super) fn xcl_buffer_bytes() -> u64 {
    ledgered(Ledgered::XclBuffers).0
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Video,
    NonLocal,
    Commit,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub owner: &'static str,
    pub kind: Kind,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Segment {
    pub usage: u64,
    pub budget: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub commit: Option<u64>,
    pub local: Option<Segment>,
    pub non_local: Option<Segment>,
    pub parts: Vec<Part>,
    /// counts at the line's end (`XCL_VRAM_ATTRIBUTION`): what the driver's share grows with
    pub counts: Vec<(&'static str, u64)>,
    /// what lies inside the parts (no part of their own: each byte counts once), and the facts
    /// to read the line by, appended to it
    pub notes: Vec<String>,
}

impl Snapshot {
    pub fn counted(&self, kind: Kind) -> u64 {
        self.parts.iter().filter(|p| p.kind == kind).fold(0, |bytes, p| bytes.saturating_add(p.bytes))
    }

    /// A negative remainder exposes aliasing, a stale sample, or a part charged to the wrong side.
    pub fn other(&self, kind: Kind) -> Option<i64> {
        let total = match kind {
            Kind::Video => self.local?.usage,
            Kind::NonLocal => self.non_local?.usage,
            Kind::Commit => self.commit?,
        };
        let difference = i128::from(total) - i128::from(self.counted(kind));
        Some(difference.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
    }

    pub fn line(&self) -> String {
        let mb = |b: u64| b >> 20;
        let smb = |b: i64| b / (1 << 20);
        let parts = |kind: Kind| {
            let mut out: Vec<String> = self.parts.iter().filter(|p| p.kind == kind)
                .map(|p| format!("{} {}", p.owner, mb(p.bytes))).collect();
            if let Some(other) = self.other(kind) {
                out.push(format!("other {}", smb(other)));
            }
            out.join(", ")
        };
        let segment = |name: &str, value: Option<Segment>, kind: Kind| match value {
            Some(s) => format!("{name} {} of a {} budget ({})", mb(s.usage), mb(s.budget), parts(kind)),
            None => format!("{name} unknown ({})", parts(kind)),
        };
        let commit = match self.commit {
            Some(bytes) => format!("commit {} ({})", mb(bytes), parts(Kind::Commit)),
            None => format!("commit unknown ({})", parts(Kind::Commit)),
        };
        let counts: Vec<String> = self.counts.iter().map(|(name, n)| format!("{name} {n}")).collect();
        let mut line = format!("memory by owner (MB): {commit}; {}; {}{}{}",
            segment("video memory", self.local, Kind::Video),
            segment("non-local", self.non_local, Kind::NonLocal),
            if counts.is_empty() { "" } else { "; " },
            counts.join(", "));
        for note in &self.notes {
            line += "; ";
            line += note;
        }
        line
    }
}

/// What `XCL_VRAM_ATTRIBUTION` adds to the video memory's owners, each byte in one part only.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Attributed {
    small_textures: u64,
    /// the title's DEFAULT committed resources alive (`late_release`'s held ones among them)
    title_committed: u64,
    /// of them those `late_release` holds
    title_committed_held: u64,
    /// of them those `title_textures` tracks ("tracked committed sampled textures", its own part)
    committed_tracked: u64,
    title_heaps: u64,
    /// XCL's heaps `late_release` holds (`HELD_HEAP_BYTES`)
    held_heaps: u64,
    retiring: u64,
    xcl_buffers: u64,
    view_heaps: u64,
    swap_chain: u64,
    uma_shadow: u64,
    /// the depth UAV twins and their copy buffers (`depth_uav`, `Ledgered::DepthTwins`)
    depth_twins: u64,
    /// two-pass buffers `bind` let go that D3D12 still has (held for late release, `Ledgered::TwoPass`)
    two_pass_gone: u64,
    /// committed DEFAULT buffers XCL made that no site names (`Ledgered::XclUnnamed`)
    xcl_unnamed: u64,
    /// query heaps, at their results' bytes (an estimate, `Ledgered::QueryHeaps`)
    query_heaps: u64,
}

impl Attributed {
    /// The parts: the title's committed resources less the held ones (in "late-release held")
    /// and the tracked sampled textures (their own part).
    fn parts(&self) -> Vec<Part> {
        let video = |owner: &'static str, bytes: u64| Part { owner, kind: Kind::Video, bytes };
        let live = self.title_committed.saturating_sub(self.title_committed_held);
        vec![
            video("small texture heaps", self.small_textures),
            video("title committed DEFAULT", live.saturating_sub(self.committed_tracked)),
            video("title heaps DEFAULT", self.title_heaps),
            video("late-release held", self.held_heaps.saturating_add(self.title_committed_held)),
            video("retiring pool heaps", self.retiring),
            video("XCL buffers", self.xcl_buffers),
            video("view heaps", self.view_heaps),
            video("swap chain", self.swap_chain),
            video("UMA shadow", self.uma_shadow),
            video("depth UAV twins", self.depth_twins),
            video("two-pass buffers let go, not destroyed yet", self.two_pass_gone),
            video("XCL buffers unnamed", self.xcl_unnamed),
            video("query heaps (est.)", self.query_heaps),
        ]
    }
}

/// The `tick`th activity sample's lines on what the target pages and the sparse tiles are: every
/// 5th (10 s), and with the largest owners of the target pages every 30th (60 s). Each walks
/// every texture or tile once, on the activity thread.
pub fn split_lines(tick: u64) -> Vec<String> {
    if tick % 5 != 0 {
        return Vec::new();
    }
    let mut out = super::vram::page_split(if tick % 30 == 0 { 5 } else { 0 });
    out.push(super::sparse::tile_split_line(super::title_textures::cpu_sampled_ranges(), super::placements::target_ranges()));
    out.extend(super::real::title_memory_line());
    out.extend(super::late_release::held_line());
    out.retain(|line| !line.is_empty());
    out
}

/// Whether a count that grows by one at a time has just reached a size worth a log line: a
/// power of two from 256 on (a few lines however far it grows).
pub fn grew_to(n: usize) -> bool {
    n >= 256 && n.is_power_of_two()
}

pub(super) fn process_commit() -> Option<u64> {
    unsafe {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        let mut c: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        (K32GetProcessMemoryInfo(windows_sys::Win32::System::Threading::GetCurrentProcess(), &mut c as *mut _ as *mut _, c.cb) != 0)
            .then(|| u64::try_from(c.PrivateUsage).unwrap_or(u64::MAX))
    }
}

fn video_memory(raw: *mut std::ffi::c_void) -> (Option<Segment>, Option<Segment>) {
    use windows::core::Interface;
    use windows::Win32::Graphics::Direct3D12::ID3D12Device;
    use windows::Win32::Graphics::Dxgi::*;
    let Some(dev) = (unsafe { ID3D12Device::from_raw_borrowed(&raw) }) else { return (None, None) };
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() else { return (None, None) };
        let Ok(adapter) = factory.EnumAdapterByLuid::<IDXGIAdapter3>(dev.GetAdapterLuid()) else { return (None, None) };
        let query = |group| {
            let mut i = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            adapter.QueryVideoMemoryInfo(0, group, &mut i).ok()
                .map(|_| Segment { usage: i.CurrentUsage, budget: i.Budget })
        };
        (query(DXGI_MEMORY_SEGMENT_GROUP_LOCAL), query(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL))
    }
}

/// Adapter-local usage for the pressure sampler, without collecting owner diagnostics.
pub fn local_segment() -> Option<Segment> {
    video_memory(super::real::device_raw()).0
}

/// (local, non-local) usage and budget for the governor (`vram_budget`), without collecting owner
/// diagnostics.
pub fn segments() -> (Option<Segment>, Option<Segment>) {
    video_memory(super::real::device_raw())
}

/// Once, at the first snapshot with a device (`XCL_ACTIVITY`): whether Windows charges the
/// process commit for adapter-local video memory, by the commit before and after a 256 MiB
/// DEFAULT heap of XCL's own (ram-heaps.11; `XCL_MEMORY_COMMIT_CHECK=0`: not made). The `"D3D12 heaps"` part counts both DXGI segments
/// as commit; where local memory is not charged, the commit's `other` comes out short by it.
fn commit_check_once(raw: *mut std::ffi::c_void) {
    use windows::Win32::Graphics::Direct3D12::*;
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if raw.is_null() || !enabled() || DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if std::env::var("XCL_MEMORY_COMMIT_CHECK").is_ok_and(|v| v.trim() == "0") {
        return crate::xlog_info!("D3D12.X: memory: the check whether local video memory is charged to the commit is off (XCL_MEMORY_COMMIT_CHECK=0)");
    }
    let Some(dev) = (unsafe { <ID3D12Device as windows::core::Interface>::from_raw_borrowed(&raw) }) else { return };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: COMMIT_CHECK_BYTES,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let before = process_commit();
    let mut heap: Option<ID3D12Heap> = None;
    let made = super::title_textures::own_work(|| unsafe { dev.CreateHeap(&desc, &mut heap) });
    let after = process_commit();
    drop(heap);
    match (made, before, after) {
        (Ok(()), Some(b), Some(a)) => {
            let verdict = commit_verdict(b, a, COMMIT_CHECK_BYTES);
            let _ = COMMIT_VERDICT.set(verdict);
            crate::xlog_info!(
                "D3D12.X: memory: a {} MiB DEFAULT heap took {} MiB of the process commit: local video memory is {verdict}",
                COMMIT_CHECK_BYTES >> 20,
                a.saturating_sub(b) >> 20
            )
        }
        (made, ..) => crate::xlog_info!("D3D12.X: memory: whether local video memory is charged to the commit is unknown ({made:?})"),
    }
}

/// `XCL_VRAM_RESERVED_PROBE` (on; `=0` off): once, on the new device before the title has it,
/// how much local video memory the driver keeps for a reserved texture beyond its tiles: local
/// usage around `PROBE_SMALL` reserved textures of one 64 KiB tile (made; one tile of each mapped
/// onto one tile of a heap) and `PROBE_LARGE` of 256 tiles (every tile mapped onto that one
/// tile), and after all of them are let go. The textures on the target pages are reserved ones
/// (own13 logs: up to 154,000 alive; "other" grew 5-19 KB with each): what the driver keeps for
/// them is in no owner. Measured, logged, let go; a few MB for a moment.
pub(super) fn reserved_probe(dev: &windows::Win32::Graphics::Direct3D12::ID3D12Device) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    if std::env::var("XCL_VRAM_RESERVED_PROBE").is_ok_and(|v| v.trim() == "0") {
        return crate::xlog_info!("D3D12.X: XCL_VRAM_RESERVED_PROBE=0 - the driver's local video memory per reserved texture is not measured");
    }
    let raw = windows::core::Interface::as_raw(dev);
    let usage = || video_memory(raw).0.map(|s| s.usage as i64);
    let run = || -> Result<[i64; 5], String> {
        unsafe {
            let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).map_err(|e| format!("queue: {e}"))?;
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|e| format!("fence: {e}"))?;
            let mut v = 0u64;
            let mut wait = || -> Result<(), String> {
                v += 1;
                queue.Signal(&fence, v).map_err(|e| format!("signal: {e}"))?;
                // (no event: waits until the fence is reached)
                fence.SetEventOnCompletion(v, windows::Win32::Foundation::HANDLE::default()).map_err(|e| format!("wait: {e}"))
            };
            let mut heap: Option<ID3D12Heap> = None;
            let hd = D3D12_HEAP_DESC {
                SizeInBytes: 64 << 10,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
            };
            dev.CreateHeap(&hd, &mut heap).map_err(|e| format!("heap: {e}"))?;
            let heap = heap.ok_or("heap")?;
            let make = |side: u64, n: usize| -> Result<Vec<ID3D12Resource>, String> {
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: side,
                    Height: side as u32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                    ..Default::default()
                };
                (0..n)
                    .map(|_| {
                        let mut r: Option<ID3D12Resource> = None;
                        dev.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).map_err(|e| format!("reserved texture: {e}"))?;
                        r.ok_or_else(|| "reserved texture".to_string())
                    })
                    .collect()
            };
            // every tile of each of `textures` (`tiles` each) onto the heap's one tile
            let map = |textures: &[ID3D12Resource], tiles: u32| {
                let coord = D3D12_TILED_RESOURCE_COORDINATE::default();
                let size = D3D12_TILE_REGION_SIZE { NumTiles: tiles, ..Default::default() };
                let flag = if tiles > 1 { D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE } else { D3D12_TILE_RANGE_FLAG_NONE };
                for t in textures {
                    queue.UpdateTileMappings(t, 1, Some(&coord), Some(&size), &heap, 1, Some(&flag), Some(&0), Some(&tiles), D3D12_TILE_MAPPING_FLAG_NONE);
                }
            };
            wait()?;
            let u0 = usage().ok_or("no local usage")?;
            let small = make(128, PROBE_SMALL)?;
            let u1 = usage().ok_or("no local usage")?;
            map(&small, 1);
            wait()?;
            let u2 = usage().ok_or("no local usage")?;
            let large = make(2048, PROBE_LARGE)?;
            map(&large, 256);
            wait()?;
            let u3 = usage().ok_or("no local usage")?;
            drop((small, large));
            wait()?;
            let u4 = usage().ok_or("no local usage")?;
            Ok([u0, u1, u2, u3, u4])
        }
    };
    match run() {
        Ok(u) => {
            let kb_each = |d: i64, n: usize| d / 1024 / n as i64;
            crate::xlog_info!(
                "D3D12.X: XCL_VRAM_RESERVED_PROBE=1 - local video memory the driver keeps per reserved texture: {} of one 64 KiB tile: {} KB each when made, {} KB more each with its tile mapped; {} of 256 tiles (16 MiB), every tile mapped onto one: {} KB each; all let go: {} KB of {} KB back (=0: not measured)",
                PROBE_SMALL,
                kb_each(u[1] - u[0], PROBE_SMALL),
                kb_each(u[2] - u[1], PROBE_SMALL),
                PROBE_LARGE,
                kb_each(u[3] - u[2], PROBE_LARGE),
                (u[3] - u[4]) / 1024,
                (u[3] - u[0]) / 1024
            )
        }
        Err(e) => crate::xlog_info!("D3D12.X: XCL_VRAM_RESERVED_PROBE=1 - the driver's local video memory per reserved texture is unknown ({e})"),
    }
}

/// the reserved textures of one tile and of 256 tiles `reserved_probe` makes
const PROBE_SMALL: usize = 1024;
const PROBE_LARGE: usize = 64;

/// the heap of `commit_check_once`
const COMMIT_CHECK_BYTES: u64 = 256 << 20;
/// what `commit_check_once` found, for the owner line (unset: not checked, or unknown)
static COMMIT_VERDICT: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

/// What a commit of `before` then `after` around a heap of `heap` bytes says (other threads commit
/// and free meanwhile: a quarter of it either way is noise).
fn commit_verdict(before: u64, after: u64, heap: u64) -> &'static str {
    let took = after.saturating_sub(before);
    if took >= heap - heap / 4 {
        "charged to the process commit"
    } else if took <= heap / 4 {
        "not charged to the process commit"
    } else {
        "partly charged to the process commit (or another thread moved it)"
    }
}

/// The commit Windows charges for the process's D3D12 heaps: both DXGI segments less the coherent
/// UMA windows that DXGI already counts alongside `"UMA window"` on `Kind::Commit`; 0 when either
/// DXGI segment is unknown.
fn heap_charge(local: Option<Segment>, non_local: Option<Segment>, uma_dxgi_shared: u64) -> u64 {
    match (local, non_local) {
        (Some(l), Some(n)) => l.usage.saturating_add(n.usage).saturating_sub(uma_dxgi_shared),
        _ => 0,
    }
}

/// Where DXGI counts coherent system-memory UMA windows: non-local on a discrete GPU, or local on
/// a single-segment adapter (no non-local budget: an integrated GPU).
fn uma_segment(non_local: Option<Segment>) -> Kind {
    if non_local.is_some_and(|n| n.budget > 0) {
        Kind::NonLocal
    } else {
        Kind::Video
    }
}

pub fn snapshot() -> Snapshot {
    let raw = super::real::device_raw();
    let device = raw as usize;
    let (pages, page_pools) = super::vram::page_bytes_for(device);
    let arenas = super::vram::arena_bytes_for(device);
    // (the homes before the sparse state's lock: `kernelx` takes its own)
    let mut homes = crate::hle::kernelx::physical_homes();
    homes.sort_unstable();
    let ((pools, mapped, retired, sparse_commit), home_commit) = super::sparse::memory_bytes_for(device, &homes);
    let (_, committed_textures) = super::title_textures::committed_bytes_for(device);
    let (staging, staging_free) = super::texture_upload::staging_bytes();
    let (lazy_mapped, texture_memory) = crate::hle::kernelx::lazy::committed_bytes();
    let (_, views_map) = super::real::views_by_address();
    let (local, non_local) = video_memory(raw);
    let uma = crate::gpu::uma::existing().map_or(0, |u| u64::try_from(u.size()).unwrap_or(u64::MAX));
    let (uma_non_local, uma_local) = super::real::uma_dxgi_bytes_for(device);
    // (those in system memory, `XCL_TWO_PASS_L0`, apart: counted non-local)
    let [(two_pass, two_pass_kept), (two_pass_system, _)] = super::bind::two_pass_bytes_by_place();
    commit_check_once(raw);
    let uma_dxgi_shared = uma_non_local.saturating_add(uma_local);
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let xcl_heap = crate::alloc_count::live();
    let (_, xmem) = crate::hle::kernelx::xmem_heap_bytes();
    let live_pages = b(crate::hle::kernelx::physical_pages().0).saturating_mul(b(crate::hle::kernelx::PHYS_PAGE_SIZE));
    let system_memory = uma_segment(non_local);
    let (readback, _) = super::sparse::readback_buffer_bytes();
    let mut parts = vec![
        Part { owner: "UMA window", kind: Kind::Commit, bytes: uma },
        Part { owner: "sparse CPU copy", kind: Kind::Commit, bytes: b(sparse_commit) },
        // (the D3D12 heaps less the upload staging buffers, which are D3D12 upload heaps
        // shown on their own below: each byte is charged once)
        Part { owner: "D3D12 heaps", kind: Kind::Commit, bytes: heap_charge(local, non_local, uma_dxgi_shared).saturating_sub(staging) },
        // (upload heaps: system memory the driver commits for the process)
        Part { owner: "upload staging in use", kind: Kind::Commit, bytes: staging.saturating_sub(staging_free) },
        Part { owner: "upload staging free", kind: Kind::Commit, bytes: staging_free },
        Part { owner: "lazy mapped pages", kind: Kind::Commit, bytes: lazy_mapped },
        Part { owner: "texture memory by address", kind: Kind::Commit, bytes: texture_memory },
        // (committed plain memory, write-watched: `kernelx::coherent_fallback`)
        Part { owner: "title GPU heaps in plain memory", kind: Kind::Commit, bytes: b(crate::hle::kernelx::plain_gpu_heap_bytes()) },
        // (an estimate: the title's live physical pages less those committed on first touch and
        // the homes' pages in the sparse CPU copy – pages mapped at title addresses with their
        // bytes, homes committed for the CPU only, homes in plain memory)
        Part { owner: "title physical pages committed elsewhere", kind: Kind::Commit, bytes: live_pages.saturating_sub(lazy_mapped).saturating_sub(b(home_commit)) },
        Part { owner: "target pages", kind: Kind::Video, bytes: b(pages) },
        Part { owner: "target pools free", kind: Kind::Video, bytes: b(page_pools.saturating_sub(pages)) },
        Part { owner: "arenas", kind: Kind::Video, bytes: b(arenas) },
        Part { owner: "sparse tiles", kind: Kind::Video, bytes: b(mapped) },
        Part { owner: "sparse pools free", kind: Kind::Video, bytes: b(pools.saturating_sub(mapped)) },
        Part { owner: "sparse pools retired", kind: Kind::Video, bytes: b(retired) },
        Part { owner: "tracked committed sampled textures", kind: Kind::Video, bytes: committed_textures },
        // (committed buffers of XCL's own in a DEFAULT heap: in no other part)
        Part { owner: "two-pass buffers in use", kind: Kind::Video, bytes: two_pass.saturating_sub(two_pass_kept) },
        Part { owner: "two-pass buffers kept", kind: Kind::Video, bytes: two_pass_kept },
        Part { owner: "UMA window", kind: system_memory, bytes: uma_non_local },
        // (CUSTOM heaps in `MEMORY_POOL_L0`: `XCL_TWO_PASS_L0`)
        Part { owner: "two-pass buffers in system memory", kind: system_memory, bytes: two_pass_system },
        // (those of them let go that D3D12 still has: held for late release)
        Part { owner: "two-pass buffers in system memory let go, not destroyed yet", kind: system_memory, bytes: ledgered(Ledgered::TwoPassSystem).0.saturating_sub(two_pass_system) },
        // (XCL's upload and readback heaps, system memory on a discrete GPU)
        Part { owner: "upload staging", kind: system_memory, bytes: staging },
        Part { owner: "sparse readback buffers", kind: system_memory, bytes: readback },
        Part { owner: "sparse staging", kind: system_memory, bytes: super::sparse::staging_buffer_bytes() },
        // (the heap type the title asked for: a CUSTOM one in video memory is counted here too)
        Part { owner: "title UPLOAD, READBACK and CUSTOM heaps", kind: system_memory, bytes: super::real::title_system_memory_bytes() },
    ];
    if uma_local > 0 {
        parts.push(Part { owner: "UMA window (local)", kind: Kind::Video, bytes: uma_local });
    }
    let mut counts = Vec::new();
    if attribution() {
        let (title_heaps, title_committed, title_committed_n, title_committed_held) = super::real::title_default_bytes();
        parts.extend(Attributed {
            small_textures: super::small_tex::heap_bytes(),
            title_committed,
            title_committed_held,
            committed_tracked: committed_textures,
            title_heaps,
            held_heaps: super::late_release::held_heap_bytes(),
            retiring: super::vram::retiring_bytes(),
            xcl_buffers: xcl_buffer_bytes(),
            view_heaps: super::console_heap::view_heap_bytes(),
            swap_chain: super::present::swap_chain_bytes(),
            uma_shadow: super::real::uma_shadow_bytes(),
            ..ledgered_parts(two_pass)
        }.parts());
        counts.push(("title committed DEFAULT resources", title_committed_n));
        counts.push(("pipelines built", b(super::pso_async::lazy_built())));
        counts.push(("reserved textures", b(super::vram::reserved_textures_for(device))));
    }
    parts.extend(heap_parts(&super::mem_trace::recent_heaps(), &crate::gpu::recomp::dxc::heaps(), xcl_heap.map(|l| l.bytes), xmem));
    let mb = |b: u64| b >> 20;
    let mut notes = vec![format!(
        "in process heaps: XCL: pipeline shader copies {}, views by address map {}, title read buffers spare {}{}",
        mb(super::real::owned_blob_bytes()),
        mb(views_map),
        mb(super::title_textures::read_buffers::stats().0),
        xcl_heap.map_or(" (XCL_ALLOC_COUNT=0: XCL not counted)".to_string(), |l| format!(", {} blocks by size: {}", l.blocks, crate::alloc_count::classes_text(&l)))
    )];
    let driver_heaps = super::uma_driver::heap_bytes();
    if driver_heaps > 0 {
        notes.push(format!("coherent window driver heaps {} (in UMA window)", mb(driver_heaps)));
    }
    notes.push(match COMMIT_VERDICT.get() {
        Some(verdict) => format!("local video memory is {verdict}"),
        None => "whether local video memory is charged to the commit is not known".to_string(),
    });
    let (system, limit) = crate::host::system_commit();
    if limit != 0 {
        notes.push(format!("system commit {} of {} MB", mb(system), mb(limit)));
    }
    Snapshot { commit: process_commit(), local, non_local, parts, counts, notes }
}

/// The governor's 10 s line on what "other" may be (`XCL_VRAM_ATTRIBUTION`; None with it off),
/// with each count's change since the line before: the reserved textures on the target pages (the
/// driver keeps data of its own for each), the pipelines built, the command allocators and lists
/// alive, the query heaps, the depth UAV twins, XCL's unnamed buffers, and the census of XCL's
/// DEFAULT heaps beside the heap parts named (target pools, arenas, sparse pools, small-texture,
/// retiring and held heaps: a census above them is a heap no part names). Takes each owner's
/// lock one after another (the governor's thread holds none).
pub(super) fn suspects_line() -> Option<String> {
    if !attribution() {
        return None;
    }
    static LAST: std::sync::Mutex<Option<[u64; 4]>> = std::sync::Mutex::new(None);
    let device = super::real::device_raw() as usize;
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let now = [
        b(super::vram::reserved_textures_for(device)),
        b(super::pso_async::lazy_built()),
        ledgered(Ledgered::Allocators).1,
        ledgered(Ledgered::Lists).1,
    ];
    let was = LAST.lock().unwrap().replace(now);
    let with = |k: usize| match was {
        Some(w) => format!("{} ({:+})", now[k], now[k] as i64 - w[k] as i64),
        None => now[k].to_string(),
    };
    let (_, page_pools) = super::vram::page_bytes_for(device);
    let ((pools, _, retired, _), _) = super::sparse::memory_bytes_for(device, &[]);
    let named_heaps = b(page_pools)
        .saturating_add(super::vram::arena_bytes_for(device) as u64)
        .saturating_add(b(pools))
        .saturating_add(b(retired))
        .saturating_add(super::small_tex::heap_bytes())
        .saturating_add(super::vram::retiring_bytes())
        .saturating_add(super::late_release::held_heap_bytes());
    let mb = |x: u64| x >> 20;
    let (q, twins, unnamed, heaps) = (ledgered(Ledgered::QueryHeaps), ledgered(Ledgered::DepthTwins), ledgered(Ledgered::XclUnnamed), ledgered(Ledgered::XclHeaps));
    Some(format!(
        "vram governor (10 s): other's suspects (change in 10 s): reserved textures {}, pipelines built {}, command allocators alive {}, command lists alive {}, query heaps {} ({} MB est.), depth UAV twins and copy buffers {} ({} MB), XCL buffers unnamed {} ({} MB); XCL DEFAULT heaps alive {} MB ({}), heap parts named {} MB",
        with(0),
        with(1),
        with(2),
        with(3),
        q.1,
        mb(q.0),
        twins.1,
        mb(twins.0),
        unnamed.1,
        mb(unnamed.0),
        mb(heaps.0),
        heaps.1,
        mb(named_heaps)
    ))
}

/// The parts of `Attributed` counted by ledgers (`Ledgered`): the depth UAV twins, the two-pass
/// buffers D3D12 still has beyond the `two_pass` bytes `bind` counts alive, XCL's unnamed
/// buffers and the query heaps.
fn ledgered_parts(two_pass: u64) -> Attributed {
    Attributed {
        depth_twins: ledgered(Ledgered::DepthTwins).0,
        two_pass_gone: ledgered(Ledgered::TwoPass).0.saturating_sub(two_pass),
        xcl_unnamed: ledgered(Ledgered::XclUnnamed).0,
        query_heaps: ledgered(Ledgered::QueryHeaps).0,
        ..Default::default()
    }
}

/// The owners of local video memory alone, as `snapshot` names them (without the commit, the
/// process's heaps or the notes), for the governor's 10 s line (`vram_budget`: its thread, holding
/// no lock; each taken with its own lock, one after another). The sparse tiles are split by
/// `split` (`sparse::video_split`; None: in one): the windows' own, the GPU views', and the rest
/// (decommitted still mapped, cooling, quarantined).
pub(super) fn video_owners(split: Option<&super::sparse::VideoSplit>) -> Vec<(&'static str, u64)> {
    let device = super::real::device_raw() as usize;
    let b = |n: usize| u64::try_from(n).unwrap_or(u64::MAX);
    let (pages, page_pools) = super::vram::page_bytes_for(device);
    let arenas = super::vram::arena_bytes_for(device);
    let ((pools, mapped, retired, _), _) = super::sparse::memory_bytes_for(device, &[]);
    let (_, committed_textures) = super::title_textures::committed_bytes_for(device);
    let (_, uma_local) = super::real::uma_dxgi_bytes_for(device);
    // (local video memory alone: those in system memory, `XCL_TWO_PASS_L0`, are non-local)
    let [(two_pass, two_pass_kept), _] = super::bind::two_pass_bytes_by_place();
    let mut out = vec![("target pages", b(pages)), ("target pools free", b(page_pools.saturating_sub(pages))), ("arenas", b(arenas))];
    match split {
        Some(v) => {
            let (own, mirror) = (super::sparse::VideoSplit::bytes(v.own), super::sparse::VideoSplit::bytes(v.mirror));
            out.push(("sparse own tiles", own));
            out.push(("sparse GPU-view tiles", mirror));
            out.push(("sparse tiles parked, cooling or quarantined", b(mapped).saturating_sub(own).saturating_sub(mirror)));
        }
        None => out.push(("sparse tiles", b(mapped))),
    }
    out.extend([
        ("sparse pools free", b(pools.saturating_sub(mapped))),
        ("sparse pools retired", b(retired)),
        ("tracked committed sampled textures", committed_textures),
        ("two-pass buffers in use", two_pass.saturating_sub(two_pass_kept)),
        ("two-pass buffers kept", two_pass_kept),
    ]);
    if uma_local > 0 {
        out.push(("UMA window (local)", uma_local));
    }
    if attribution() {
        let (title_heaps, title_committed, _, title_committed_held) = super::real::title_default_bytes();
        out.extend(Attributed {
            small_textures: super::small_tex::heap_bytes(),
            title_committed,
            title_committed_held,
            committed_tracked: committed_textures,
            title_heaps,
            held_heaps: super::late_release::held_heap_bytes(),
            retiring: super::vram::retiring_bytes(),
            xcl_buffers: xcl_buffer_bytes(),
            view_heaps: super::console_heap::view_heap_bytes(),
            swap_chain: super::present::swap_chain_bytes(),
            uma_shadow: super::real::uma_shadow_bytes(),
            ..ledgered_parts(two_pass)
        }.parts().into_iter().map(|p| (p.owner, p.bytes)));
    }
    out
}

/// The process's heaps (`heaps`: handle, allocated, committed) as commit parts, each committed
/// byte once: the DXC compilers' heaps (`dxc`) whole; of the others, the free pages they keep,
/// XCL's live blocks (`xcl`, None: not counted), the title's XMemAlloc memory of type 0 (`xmem`)
/// and the rest (the title's C runtime, the D3D12 runtime, the driver).
fn heap_parts(heaps: &[(usize, u64, u64)], dxc: &[usize], xcl: Option<u64>, xmem: u64) -> Vec<Part> {
    let (mut dxc_committed, mut allocated, mut committed) = (0u64, 0u64, 0u64);
    for &(h, a, c) in heaps {
        if dxc.contains(&h) {
            dxc_committed = dxc_committed.saturating_add(c);
        } else {
            allocated = allocated.saturating_add(a);
            committed = committed.saturating_add(c);
        }
    }
    // (counts taken at different moments: none is more than what is left of the heaps)
    let allocated = allocated.min(committed);
    let xcl_bytes = xcl.unwrap_or(0).min(allocated);
    let xmem = xmem.min(allocated - xcl_bytes);
    let rest = allocated - xcl_bytes - xmem;
    let mut parts = Vec::with_capacity(5);
    if xcl.is_some() {
        parts.push(Part { owner: "process heaps: XCL", kind: Kind::Commit, bytes: xcl_bytes });
    }
    parts.extend([
        Part { owner: "process heaps: title XMemAlloc", kind: Kind::Commit, bytes: xmem },
        Part { owner: if xcl.is_some() { "process heaps: title CRT, runtime and driver" } else { "process heaps: XCL, title CRT, runtime and driver" }, kind: Kind::Commit, bytes: rest },
        Part { owner: "process heaps: free", kind: Kind::Commit, bytes: committed - allocated },
        Part { owner: "DXC heaps", kind: Kind::Commit, bytes: dxc_committed },
    ]);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remainder_and_partial_query_failure_are_explicit() {
        const M: u64 = 1 << 20;
        let s = Snapshot {
            commit: Some(10_000 * M),
            local: Some(Segment { usage: 9_000 * M, budget: 11_000 * M }),
            non_local: None,
            parts: vec![
                Part { owner: "UMA window", kind: Kind::Commit, bytes: 4_096 * M },
                Part { owner: "target pages", kind: Kind::Video, bytes: 5_000 * M },
                Part { owner: "upload staging", kind: Kind::NonLocal, bytes: 400 * M },
            ],
            counts: Vec::new(),
            notes: Vec::new(),
        };
        assert_eq!(s.other(Kind::Video), Some(4_000 * M as i64));
        assert_eq!(s.other(Kind::NonLocal), None);
        assert_eq!(s.line(), "memory by owner (MB): commit 10000 (UMA window 4096, other 5904); video memory 9000 of a 11000 budget (target pages 5000, other 4000); non-local unknown (upload staging 400)");
        let over = Snapshot { non_local: Some(Segment { usage: 300 * M, budget: 16_000 * M }), ..s };
        assert_eq!(over.other(Kind::NonLocal), Some(-(100 * M as i64)));
        let unknown = Snapshot { commit: None, ..over };
        assert!(unknown.line().contains("commit unknown (UMA window 4096)"));

        let reverse = Snapshot {
            local: None,
            non_local: Some(Segment { usage: 700 * M, budget: 2_000 * M }),
            ..unknown
        };
        let line = reverse.line();
        assert!(line.contains("video memory unknown (target pages 5000)"), "{line}");
        assert!(line.contains("non-local 700 of a 2000 budget (upload staging 400, other 300)"), "{line}");
    }

    /// The attributed parts count each byte once: the held committed resources only in
    /// "late-release held", the tracked sampled textures only in their own part; the counts end
    /// the line.
    #[test]
    fn attributed_parts_count_each_byte_once() {
        const M: u64 = 1 << 20;
        let a = Attributed {
            small_textures: 184 * M,
            title_committed: 702 * M,
            title_committed_held: 100 * M,
            committed_tracked: 504 * M,
            title_heaps: 300 * M,
            held_heaps: 64 * M,
            retiring: 32 * M,
            xcl_buffers: 80 * M,
            view_heaps: 32 * M,
            swap_chain: 95 * M,
            uma_shadow: 0,
            ..Default::default()
        };
        let parts = a.parts();
        let of = |owner: &str| parts.iter().find(|p| p.owner == owner).unwrap().bytes;
        assert_eq!(of("title committed DEFAULT"), 98 * M, "702 less 100 held less 504 tracked");
        assert_eq!(of("late-release held"), 164 * M, "XCL's held heaps and the title's held resources");
        assert!(parts.iter().all(|p| p.kind == Kind::Video));
        let total: u64 = parts.iter().map(|p| p.bytes).sum();
        assert_eq!(total, 184 * M + 98 * M + 300 * M + 164 * M + 32 * M + 80 * M + 32 * M + 95 * M);
        assert_eq!(Attributed { title_committed: 10 * M, committed_tracked: 50 * M, ..Default::default() }.parts()[1].bytes, 0, "never below 0");
        let s = Snapshot {
            local: Some(Segment { usage: 2_000 * M, budget: 8_000 * M }),
            parts,
            counts: vec![("pipelines built", 1_871), ("reserved textures", 72_000)],
            ..Default::default()
        };
        assert_eq!(s.other(Kind::Video), Some((2_000 * M - total) as i64));
        assert!(s.line().ends_with("; pipelines built 1871, reserved textures 72000"), "{}", s.line());
    }

    #[test]
    fn signed_remainders_truncate_and_saturate() {
        let tiny = Snapshot {
            local: Some(Segment { usage: (1 << 20) - 1, budget: 1 << 20 }),
            parts: vec![Part { owner: "one MiB", kind: Kind::Video, bytes: 1 << 20 }],
            ..Default::default()
        };
        assert_eq!(tiny.other(Kind::Video), Some(-1));
        assert!(tiny.line().contains("other 0"), "{}", tiny.line());

        let large = Snapshot {
            commit: Some(0),
            parts: vec![
                Part { owner: "large", kind: Kind::Commit, bytes: u64::MAX },
                Part { owner: "saturated", kind: Kind::Commit, bytes: 1 },
            ],
            ..Default::default()
        };
        assert_eq!(large.counted(Kind::Commit), u64::MAX);
        assert_eq!(large.other(Kind::Commit), Some(i64::MIN));
    }

    #[test]
    fn commit_check_tells_charged_from_not() {
        const M: u64 = 1 << 20;
        assert_eq!(commit_verdict(1_000 * M, 1_256 * M, 256 * M), "charged to the process commit");
        assert_eq!(commit_verdict(1_000 * M, 1_200 * M, 256 * M), "charged to the process commit");
        assert_eq!(commit_verdict(1_000 * M, 1_002 * M, 256 * M), "not charged to the process commit");
        assert_eq!(commit_verdict(1_000 * M, 900 * M, 256 * M), "not charged to the process commit");
        assert!(commit_verdict(1_000 * M, 1_128 * M, 256 * M).starts_with("partly"));
    }

    #[test]
    fn growth_is_logged_at_powers_of_two_from_256() {
        let logged: Vec<usize> = (0..5000).filter(|&n| grew_to(n)).collect();
        assert_eq!(logged, [256, 512, 1024, 2048, 4096]);
    }

    #[test]
    fn heap_charge_and_uma_segment_avoid_double_counting() {
        const M: u64 = 1 << 20;
        let local = Some(Segment { usage: 6_000 * M, budget: 7_200 * M });
        let non_local = Some(Segment { usage: 4_500 * M, budget: 16_000 * M });
        // Discrete GPU: coherent UMA window lives in non-local, and is subtracted once from D3D12 heaps commit.
        assert_eq!(uma_segment(non_local), Kind::NonLocal);
        assert_eq!(heap_charge(local, non_local, 4_096 * M), 6_404 * M);
        // Mixed UMA window (e.g. 512 MiB GPU_UPLOAD + 3584 MiB CUSTOM L0): total shared = 4096 MiB subtracted once.
        assert_eq!(heap_charge(local, non_local, 512 * M + 3_584 * M), 6_404 * M);
        // Shadowed or unimported window (shared = 0): full local + non-local charged to D3D12 heaps.
        assert_eq!(heap_charge(local, non_local, 0), 10_500 * M);
        // Never underflows when shared exceeds stale/smaller DXGI totals, and 0 when either segment is unknown.
        assert_eq!(heap_charge(Some(Segment { usage: 100 * M, budget: 1 }), non_local, 8_000 * M), 0);
        assert_eq!(heap_charge(local, None, 4_096 * M), 0);
        assert_eq!(heap_charge(None, non_local, 4_096 * M), 0);
        // Single-segment adapter (integrated GPU, non-local budget 0) or unknown non-local: UMA lives on local.
        assert_eq!(uma_segment(Some(Segment { usage: 0, budget: 0 })), Kind::Video);
        assert_eq!(uma_segment(None), Kind::Video);
    }

    #[test]
    fn snapshot_does_not_initialize_uma() {
        const CHILD: &str = "XCL_TEST_MEMORY_SNAPSHOT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hle::d3d12x::memory_report::tests::snapshot_does_not_initialize_uma", "--nocapture"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert!(crate::gpu::uma::existing().is_none());
        let s = snapshot();
        assert!(crate::gpu::uma::existing().is_none(), "a memory snapshot allocated the UMA window");
        assert_eq!(s.parts.iter().find(|p| p.kind == Kind::Commit && p.owner == "UMA window").unwrap().bytes, 0);
    }

    #[test]
    fn device_snapshot_has_budget_and_all_owners() {
        if super::super::backend() != super::super::Backend::Real {
            return crate::gpu::recomp::runner::skip_test("no GPU");
        }
        let s = snapshot();
        assert!(s.local.expect("local video memory").budget > 0, "{}", s.line());
        assert!(s.commit.is_some());
        for owner in ["UMA window", "sparse CPU copy", "D3D12 heaps", "upload staging in use", "upload staging free", "lazy mapped pages", "texture memory by address", "title GPU heaps in plain memory", "title physical pages committed elsewhere", "target pages", "target pools free", "arenas", "sparse tiles", "sparse pools free", "sparse pools retired", "tracked committed sampled textures", "two-pass buffers in use", "two-pass buffers kept", "upload staging", "sparse readback buffers", "sparse staging", "title UPLOAD, READBACK and CUSTOM heaps", "process heaps: title XMemAlloc", "process heaps: free", "DXC heaps"] {
            assert!(s.parts.iter().any(|p| p.owner == owner), "{owner} missing: {}", s.line());
        }
        if attribution() {
            for owner in ["small texture heaps", "title committed DEFAULT", "title heaps DEFAULT", "late-release held", "retiring pool heaps", "XCL buffers", "view heaps", "swap chain", "UMA shadow", "depth UAV twins", "two-pass buffers let go, not destroyed yet", "XCL buffers unnamed", "query heaps (est.)"] {
                assert!(s.parts.iter().any(|p| p.owner == owner), "{owner} missing: {}", s.line());
            }
            for count in ["title committed DEFAULT resources", "pipelines built", "reserved textures"] {
                assert!(s.counts.iter().any(|c| c.0 == count), "{count} missing: {}", s.line());
            }
        }
        let dxgi_uma_kind = uma_segment(s.non_local);
        assert!(s.parts.iter().any(|p| p.kind == dxgi_uma_kind && p.owner == "UMA window"), "DXGI UMA window missing: {}", s.line());
        assert!(s.parts.iter().any(|p| p.owner.starts_with("process heaps: XCL")), "XCL's heap part missing: {}", s.line());
        for moved in ["pipeline shader copies", "views by address map"] {
            assert!(!s.parts.iter().any(|p| p.owner == moved), "{moved} is inside the XCL heap part, not a part: {}", s.line());
            assert!(s.line().contains(moved), "{moved} named in the notes: {}", s.line());
        }
    }

    #[test]
    fn heap_parts_count_each_committed_byte_once() {
        const M: u64 = 1 << 20;
        // the process heap, the title's XMemAlloc heap, two DXC heaps
        let heaps = [(0x10, 1_939 * M, 2_207 * M), (0x20, 101 * M, 110 * M), (0x30, 40 * M, 64 * M), (0x40, 8 * M, 9 * M)];
        let all: u64 = heaps.iter().map(|h| h.2).sum();
        let parts = heap_parts(&heaps, &[0x30, 0x40], Some(700 * M), 101 * M);
        let sum = |parts: &[Part]| parts.iter().map(|p| p.bytes).sum::<u64>();
        assert_eq!(sum(&parts), all, "{parts:?}");
        let by = |owner: &str| parts.iter().find(|p| p.owner == owner).unwrap().bytes;
        assert_eq!(by("process heaps: XCL"), 700 * M);
        assert_eq!(by("process heaps: title XMemAlloc"), 101 * M);
        assert_eq!(by("process heaps: title CRT, runtime and driver"), (1_939 + 101 - 700 - 101) * M);
        assert_eq!(by("process heaps: free"), (2_207 + 110 - 1_939 - 101) * M);
        assert_eq!(by("DXC heaps"), 73 * M);
        // XCL not counted: lumped with the rest, still each byte once
        let off = heap_parts(&heaps, &[0x30, 0x40], None, 101 * M);
        assert_eq!(sum(&off), all);
        assert!(off.iter().any(|p| p.owner == "process heaps: XCL, title CRT, runtime and driver"));
        // counts taken at another moment than the heaps: clamped, never more than the heaps hold
        let over = heap_parts(&heaps[..1], &[], Some(5_000 * M), 900 * M);
        assert_eq!(sum(&over), 2_207 * M);

        // a snapshot with the heap parts: the commit's parts are no more than the commit
        let mut parts = vec![
            Part { owner: "UMA window", kind: Kind::Commit, bytes: 512 * M },
            Part { owner: "D3D12 heaps", kind: Kind::Commit, bytes: 12_172 * M },
        ];
        parts.extend(heap_parts(&heaps, &[0x30, 0x40], Some(700 * M), 101 * M));
        let s = Snapshot { commit: Some(26_760 * M), parts, notes: vec!["in process heaps: XCL: pipeline shader copies 188".into()], ..Default::default() };
        assert!(s.counted(Kind::Commit) <= s.commit.unwrap());
        assert!(s.line().ends_with("; in process heaps: XCL: pipeline shader copies 188"), "{}", s.line());
    }
}

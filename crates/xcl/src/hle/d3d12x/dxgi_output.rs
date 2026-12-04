//! The console's display output as the title sees it through the device's adapter
//! (`dxgi_device`: device → IDXGIDevice → GetAdapter / GetParent → EnumOutputs). On the PC that is
//! the PC's monitor: a Series S title on a 4K monitor is shown a 4K display, which a Series S
//! never has (it renders at most 1440p and its display hardware scales the image to the TV).
//!
//! `XCL_OUTPUT_RES` (`parse_output_res`): `auto` (the default) on a Series S reports an output
//! larger than 2560x1440 as at most that, in each dimension, and never more than the PC's: a
//! monitor at or under 1440p is the real objects unchanged. On a Series X `auto` is the real
//! objects. `1080p` / `1440p` / `2160p` / `4k` / `WxH` report that size on either console; `0` /
//! `off` the real objects, as before.
//!
//! When an output is reported smaller, the title gets small wrappers: the adapter (IDXGIAdapter
//! up to 4, 19 slots) with EnumOutputs giving wrapped outputs, and each output (IDXGIOutput up to
//! 6, 29 slots) answering GetDesc / GetDesc1 (DesktopCoordinates 0,0,W,H), GetDisplayModeList /
//! GetDisplayModeList1 (one mode W x H at the monitor's refresh rate) and FindClosestMatchingMode /
//! FindClosestMatchingMode1 (the real answer at W x H), and GetParent with the wrapped adapter (no
//! way back to the real outputs). Every other slot goes to the real object through a 13-byte
//! thunk that swaps `this` for the real pointer and jumps to the real method, all arguments and
//! the result untouched. Console code only: XCL's own DXGI use is not wrapped.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

use windows::core::{Interface, GUID};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

use crate::util::{HRESULT, S_OK};

const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
const DXGI_ERROR_INVALID_CALL: HRESULT = 0x887A_0001u32 as i32;
const DXGI_ERROR_MORE_DATA: HRESULT = 0x887A_0003u32 as i32;

/// The Series S output a title is shown at most (`auto`).
const SERIES_S_CAP: (u32, u32) = (2560, 1440);
/// The smallest size a forced mode is taken at.
const MIN_FORCED: (u32, u32) = (640, 360);

/// What the console's output is reported as (`XCL_OUTPUT_RES`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputRes {
    /// the PC's outputs as they are
    Real,
    /// at most (w, h) in each dimension, never more than the PC's
    Cap(u32, u32),
    /// (w, h) whatever the PC's
    Force(u32, u32),
}

/// `XCL_OUTPUT_RES` (`raw`) on a Series S (`series_s`) or X; the bool is false for a value that
/// could not be read (then `auto`).
pub fn parse_output_res(raw: Option<&str>, series_s: bool) -> (OutputRes, bool) {
    let auto = if series_s { OutputRes::Cap(SERIES_S_CAP.0, SERIES_S_CAP.1) } else { OutputRes::Real };
    let v = raw.map(|v| v.trim().to_ascii_lowercase()).unwrap_or_default();
    let force = |w: u32, h: u32| OutputRes::Force(w.max(MIN_FORCED.0), h.max(MIN_FORCED.1));
    match v.as_str() {
        "" | "auto" => (auto, true),
        "0" | "off" => (OutputRes::Real, true),
        "1080p" => (force(1920, 1080), true),
        "1440p" => (force(2560, 1440), true),
        "2160p" | "4k" => (force(3840, 2160), true),
        other => match other.split_once('x').and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))) {
            Some((w, h)) => (force(w, h), true),
            None => (auto, false),
        },
    }
}

/// The size an output of `real` (w, h) is reported at under `r`; None = the real one.
pub fn reported(real: (u32, u32), r: OutputRes) -> Option<(u32, u32)> {
    match r {
        OutputRes::Real => None,
        OutputRes::Cap(w, h) => (real.0 > w || real.1 > h).then_some((real.0.min(w), real.1.min(h))),
        OutputRes::Force(w, h) => Some((w, h)),
    }
}

fn mode_name(r: OutputRes) -> String {
    match r {
        OutputRes::Real => "the PC's outputs".to_string(),
        OutputRes::Cap(w, h) => format!("at most {w}x{h}"),
        OutputRes::Force(w, h) => format!("{w}x{h}"),
    }
}

/// `XCL_OUTPUT_RES` for this run (read once).
fn mode() -> OutputRes {
    static M: OnceLock<OutputRes> = OnceLock::new();
    *M.get_or_init(|| {
        let raw = std::env::var("XCL_OUTPUT_RES").ok();
        let (m, ok) = parse_output_res(raw.as_deref(), crate::state::config().is_series_s());
        if !ok {
            crate::xlog_warn!("DXGI: XCL_OUTPUT_RES={:?} is not auto, 0, off, 1080p, 1440p, 2160p, 4k or WxH – auto", raw.unwrap_or_default());
        }
        m
    })
}

fn size_of_rect(r: &RECT) -> (u32, u32) {
    ((r.right - r.left).max(0) as u32, (r.bottom - r.top).max(0) as u32)
}

/// The adapter for the title (one reference, the caller's): `real`, or its wrapper when one of
/// its outputs is reported at another size (logged the first time).
pub(super) unsafe fn adapter_for_title(real: IDXGIAdapter) -> *mut c_void {
    let m = mode();
    let mut sizes = Vec::new();
    if m != OutputRes::Real {
        let mut i = 0;
        while let Ok(o) = real.EnumOutputs(i) {
            if let Ok(d) = o.GetDesc() {
                sizes.push(size_of_rect(&d.DesktopCoordinates));
            }
            i += 1;
        }
    }
    let shown: Vec<(u32, u32)> = sizes.iter().filter_map(|&s| reported(s, m)).collect();
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        let raw = std::env::var("XCL_OUTPUT_RES").unwrap_or_else(|_| "auto".into());
        let monitor = crate::hle::d3d12x::frame::display_mode_text(super::frame::pc_display_mode());
        let series = if crate::state::config().is_series_s() { "Series S" } else { "Series X" };
        let pc: Vec<String> = sizes.iter().map(|(w, h)| format!("{w}x{h}")).collect();
        let pc = if pc.is_empty() { monitor } else { pc.join(", ") };
        match (m, shown.first()) {
            (OutputRes::Real, _) => crate::xlog_info!("DXGI: the console's output is the PC's ({series}; XCL_OUTPUT_RES={raw}: auto reports a Series S's at most 2560x1440, 0: off)"),
            (_, Some((w, h))) => crate::xlog_info!("DXGI: the console's output is reported as {w}x{h} ({series}; XCL_OUTPUT_RES={raw}, {}; PC monitor {pc} not shown to the title; 0: the PC's)", mode_name(m)),
            (_, None) => crate::xlog_info!("DXGI: PC monitor {pc} is within the {series} output ({}) – the title sees it unchanged (XCL_OUTPUT_RES={raw})", mode_name(m)),
        }
    }
    if let Some(&(w, h)) = shown.first() {
        crate::hle::console_asked::output_reported(w, h);
        return wrap(adapter_vtbl(), real.into_raw(), std::ptr::null_mut(), m, None);
    }
    real.into_raw()
}

/// A wrapped adapter or output.
#[repr(C)]
struct Wrap {
    vtbl: *const usize,
    /// the real object (one reference held); at +8, where the forwarding thunks read it
    real: *mut c_void,
    refs: AtomicU32,
    /// an output's adapter wrapper (one reference held), null for an adapter
    parent: *mut c_void,
    /// an adapter's: what its outputs report
    mode: OutputRes,
    /// an output's: the size reported, None = the real one
    report: Option<(u32, u32)>,
}

const ADAPTER_SLOTS: usize = 19;
const OUTPUT_SLOTS: usize = 29;

unsafe fn wrap(vtbl: *const usize, real: *mut c_void, parent: *mut c_void, mode: OutputRes, report: Option<(u32, u32)>) -> *mut c_void {
    Box::into_raw(Box::new(Wrap { vtbl, real, refs: AtomicU32::new(1), parent, mode, report })) as *mut c_void
}

unsafe fn this<'a>(p: *mut c_void) -> &'a Wrap {
    &*(p as *const Wrap)
}

/// One thunk per slot: `this` becomes the real object (`Wrap::real` at +8) and the real method
/// at `slot` runs, with every argument register, the stack and the result as the caller's.
///
/// ```text
/// mov rcx, [rcx+8] ; mov rax, [rcx] ; jmp [rax + slot*8]
/// ```
/// (a leaf that touches no stack: no unwind data needed)
fn forward(slot: usize) -> usize {
    static THUNKS: OnceLock<Vec<usize>> = OnceLock::new();
    THUNKS.get_or_init(|| {
        (0..OUTPUT_SLOTS.max(ADAPTER_SLOTS))
            .map(|slot| {
                let mut code = vec![0x48, 0x8B, 0x49, 0x08, 0x48, 0x8B, 0x01, 0xFF, 0xA0];
                code.extend_from_slice(&((slot * 8) as u32).to_le_bytes());
                let p = crate::stubs::alloc_code(code.len());
                // SAFETY: `p` is fresh executable memory of at least `code.len()` bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
                    windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
                        windows_sys::Win32::System::Threading::GetCurrentProcess(),
                        p as *const _,
                        code.len(),
                    );
                }
                p as usize
            })
            .collect()
    })[slot]
}

fn adapter_vtbl() -> *const usize {
    static V: OnceLock<[usize; ADAPTER_SLOTS]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v: [usize; ADAPTER_SLOTS] = std::array::from_fn(forward);
        v[0] = adapter_qi as usize;
        v[1] = add_ref as usize;
        v[2] = release as usize;
        v[7] = enum_outputs as usize;
        v
    })
    .as_ptr()
}

fn output_vtbl() -> *const usize {
    static V: OnceLock<[usize; OUTPUT_SLOTS]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v: [usize; OUTPUT_SLOTS] = std::array::from_fn(forward);
        v[0] = output_qi as usize;
        v[1] = add_ref as usize;
        v[2] = release as usize;
        v[6] = output_get_parent as usize;
        v[7] = get_desc as usize;
        v[8] = get_display_mode_list as usize;
        v[9] = find_closest_matching_mode as usize;
        v[19] = get_display_mode_list1 as usize;
        v[20] = find_closest_matching_mode1 as usize;
        v[27] = get_desc1 as usize;
        v
    })
    .as_ptr()
}

/// QueryInterface of a wrapper: `own` IIDs (IUnknown first) are the wrapper when the real object
/// has them too; any other goes to the real object (logged once: the title then holds a real one).
unsafe fn qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void, own: &[GUID]) -> HRESULT {
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let real = windows::core::IUnknown::from_raw_borrowed(&this(p).real).unwrap();
    if own.contains(&*riid) {
        let mut r = std::ptr::null_mut();
        if real.query(&*riid, &mut r).is_err() || r.is_null() {
            return E_NOINTERFACE;
        }
        drop(windows::core::IUnknown::from_raw(r));
        add_ref(p);
        *out = p;
        return S_OK;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        crate::xlog_info!("DXGI: the title asked the console's {} for {:?} – the real object answers", if this(p).parent.is_null() { "adapter" } else { "output" }, *riid);
    }
    real.query(&*riid, out).0
}

unsafe extern "system" fn adapter_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let own = [windows::core::IUnknown::IID, IDXGIObject::IID, IDXGIAdapter::IID, IDXGIAdapter1::IID, IDXGIAdapter2::IID, IDXGIAdapter3::IID, IDXGIAdapter4::IID];
    qi(p, riid, out, &own)
}

unsafe extern "system" fn output_qi(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    let own = [
        windows::core::IUnknown::IID,
        IDXGIObject::IID,
        IDXGIOutput::IID,
        IDXGIOutput1::IID,
        IDXGIOutput2::IID,
        IDXGIOutput3::IID,
        IDXGIOutput4::IID,
        IDXGIOutput5::IID,
        IDXGIOutput6::IID,
    ];
    qi(p, riid, out, &own)
}

unsafe extern "system" fn add_ref(p: *mut c_void) -> u32 {
    this(p).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(p: *mut c_void) -> u32 {
    let n = this(p).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let w = Box::from_raw(p as *mut Wrap);
        drop(windows::core::IUnknown::from_raw(w.real));
        if !w.parent.is_null() {
            release(w.parent);
        }
    }
    n
}

unsafe extern "system" fn enum_outputs(p: *mut c_void, i: u32, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let a = IDXGIAdapter::from_raw_borrowed(&this(p).real).unwrap();
    match a.EnumOutputs(i) {
        Ok(o) => {
            let report = o.GetDesc().ok().and_then(|d| reported(size_of_rect(&d.DesktopCoordinates), this(p).mode));
            add_ref(p); // the output's reference on its adapter
            *out = wrap(output_vtbl(), o.into_raw(), p, OutputRes::Real, report);
            S_OK
        }
        Err(e) => e.code().0,
    }
}

unsafe extern "system" fn output_get_parent(p: *mut c_void, riid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    adapter_qi(this(p).parent, riid, out)
}

unsafe fn real_output<'a>(p: *mut c_void) -> &'a IDXGIOutput {
    IDXGIOutput::from_raw_borrowed(&this(p).real).unwrap()
}

/// the reported size as the output's desktop rectangle
fn desktop(report: Option<(u32, u32)>, real: RECT) -> RECT {
    report.map_or(real, |(w, h)| RECT { left: 0, top: 0, right: w as i32, bottom: h as i32 })
}

unsafe extern "system" fn get_desc(p: *mut c_void, desc: *mut DXGI_OUTPUT_DESC) -> HRESULT {
    crate::hle::console_asked::output_desc();
    let o = real_output(p);
    let hr = (o.vtable().GetDesc)(o.as_raw(), desc).0;
    if hr >= 0 && !desc.is_null() {
        (*desc).DesktopCoordinates = desktop(this(p).report, (*desc).DesktopCoordinates);
    }
    hr
}

unsafe extern "system" fn get_desc1(p: *mut c_void, desc: *mut DXGI_OUTPUT_DESC1) -> HRESULT {
    crate::hle::console_asked::output_desc();
    // (the title reached slot 27 through IDXGIOutput6, which `output_qi` gave only when the real
    // output has it: the same object, one vtable)
    let o = IDXGIOutput6::from_raw_borrowed(&this(p).real).unwrap();
    let hr = (o.vtable().GetDesc1)(o.as_raw(), desc).0;
    if hr >= 0 && !desc.is_null() {
        (*desc).DesktopCoordinates = desktop(this(p).report, (*desc).DesktopCoordinates);
    }
    hr
}

/// GetDisplayModeList's answer of `mode` (None: no mode in that format): the count alone for a
/// null `out`, DXGI_ERROR_MORE_DATA for a list too short.
unsafe fn fill_modes<T: Copy>(mode: Option<T>, count: *mut u32, out: *mut T) -> HRESULT {
    if count.is_null() {
        return DXGI_ERROR_INVALID_CALL;
    }
    let n = u32::from(mode.is_some());
    if out.is_null() {
        *count = n;
        return S_OK;
    }
    if *count < n {
        return DXGI_ERROR_MORE_DATA;
    }
    if let Some(m) = mode {
        *out = m;
    }
    *count = n;
    S_OK
}

/// The one mode of a reported output: its size at the monitor's refresh rate, in `format`.
fn one_mode((w, h): (u32, u32), format: DXGI_FORMAT) -> DXGI_MODE_DESC {
    let hz = super::frame::pc_display_mode().map_or(60, |m| m.2.max(1));
    DXGI_MODE_DESC {
        Width: w,
        Height: h,
        RefreshRate: DXGI_RATIONAL { Numerator: hz, Denominator: 1 },
        Format: format,
        ScanlineOrdering: DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE,
        Scaling: DXGI_MODE_SCALING_UNSPECIFIED,
    }
}

unsafe extern "system" fn get_display_mode_list(p: *mut c_void, format: DXGI_FORMAT, flags: DXGI_ENUM_MODES, count: *mut u32, out: *mut DXGI_MODE_DESC) -> HRESULT {
    crate::hle::console_asked::output_modes();
    let o = real_output(p);
    let f = o.vtable().GetDisplayModeList;
    let Some(size) = this(p).report else { return f(o.as_raw(), format, flags, count, out).0 };
    // (whether the monitor has modes in that format at all)
    let mut n = 0u32;
    let hr = f(o.as_raw(), format, flags, &mut n, std::ptr::null_mut()).0;
    if hr < 0 {
        return hr;
    }
    fill_modes((n != 0).then(|| one_mode(size, format)), count, out)
}

unsafe extern "system" fn get_display_mode_list1(p: *mut c_void, format: DXGI_FORMAT, flags: DXGI_ENUM_MODES, count: *mut u32, out: *mut DXGI_MODE_DESC1) -> HRESULT {
    crate::hle::console_asked::output_modes();
    let o = IDXGIOutput1::from_raw_borrowed(&this(p).real).unwrap();
    let f = o.vtable().GetDisplayModeList1;
    let Some(size) = this(p).report else { return f(o.as_raw(), format, flags, count, out).0 };
    let mut n = 0u32;
    let hr = f(o.as_raw(), format, flags, &mut n, std::ptr::null_mut()).0;
    if hr < 0 {
        return hr;
    }
    let m = one_mode(size, format);
    let m1 = DXGI_MODE_DESC1 {
        Width: m.Width,
        Height: m.Height,
        RefreshRate: m.RefreshRate,
        Format: m.Format,
        ScanlineOrdering: m.ScanlineOrdering,
        Scaling: m.Scaling,
        Stereo: false.into(),
    };
    fill_modes((n != 0).then_some(m1), count, out)
}

unsafe extern "system" fn find_closest_matching_mode(p: *mut c_void, want: *const DXGI_MODE_DESC, closest: *mut DXGI_MODE_DESC, device: *mut c_void) -> HRESULT {
    crate::hle::console_asked::output_modes();
    let o = real_output(p);
    let hr = (o.vtable().FindClosestMatchingMode)(o.as_raw(), want, closest, device).0;
    if let (Some((w, h)), true) = (this(p).report, hr >= 0 && !closest.is_null()) {
        (*closest).Width = w;
        (*closest).Height = h;
    }
    hr
}

unsafe extern "system" fn find_closest_matching_mode1(p: *mut c_void, want: *const DXGI_MODE_DESC1, closest: *mut DXGI_MODE_DESC1, device: *mut c_void) -> HRESULT {
    crate::hle::console_asked::output_modes();
    let o = IDXGIOutput1::from_raw_borrowed(&this(p).real).unwrap();
    let hr = (o.vtable().FindClosestMatchingMode1)(o.as_raw(), want, closest, device).0;
    if let (Some((w, h)), true) = (this(p).report, hr >= 0 && !closest.is_null()) {
        (*closest).Width = w;
        (*closest).Height = h;
    }
    hr
}

/// The first adapter with an output and that adapter wrapped with `mode` (tests: no monitor →
/// None).
#[cfg(test)]
pub(super) unsafe fn wrapped_test_adapter(mode: OutputRes) -> Option<*mut c_void> {
    let f: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
    let mut i = 0;
    while let Ok(a) = f.EnumAdapters1(i) {
        if a.EnumOutputs(0).is_ok() {
            let a: IDXGIAdapter = a.cast().ok()?;
            return Some(wrap(adapter_vtbl(), a.into_raw(), std::ptr::null_mut(), mode, None));
        }
        i += 1;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_res_parse() {
        let s = OutputRes::Cap(2560, 1440);
        assert_eq!(parse_output_res(None, true), (s, true));
        assert_eq!(parse_output_res(Some("auto"), true), (s, true));
        assert_eq!(parse_output_res(Some(" AUTO "), false), (OutputRes::Real, true));
        assert_eq!(parse_output_res(None, false), (OutputRes::Real, true));
        assert_eq!(parse_output_res(Some(""), true), (s, true));
        assert_eq!(parse_output_res(Some("1080p"), false), (OutputRes::Force(1920, 1080), true));
        assert_eq!(parse_output_res(Some("1440P"), false), (OutputRes::Force(2560, 1440), true));
        assert_eq!(parse_output_res(Some("4k"), true), (OutputRes::Force(3840, 2160), true));
        assert_eq!(parse_output_res(Some("2160p"), true), (OutputRes::Force(3840, 2160), true));
        assert_eq!(parse_output_res(Some("1920x1080"), true), (OutputRes::Force(1920, 1080), true));
        assert_eq!(parse_output_res(Some("1600 X 900"), true), (OutputRes::Force(1600, 900), true));
        assert_eq!(parse_output_res(Some("0"), true), (OutputRes::Real, true));
        assert_eq!(parse_output_res(Some("off"), true), (OutputRes::Real, true));
        assert_eq!(parse_output_res(Some("junk"), true), (s, false));
        assert_eq!(parse_output_res(Some("12x"), false), (OutputRes::Real, false));
        assert_eq!(parse_output_res(Some("10x10"), true), (OutputRes::Force(640, 360), true), "tiny values are clamped");
    }

    #[test]
    fn output_res_auto_never_raises() {
        let s = parse_output_res(None, true).0;
        assert_eq!(reported((1920, 1080), s), None);
        assert_eq!(reported((2560, 1440), s), None);
        assert_eq!(reported((3840, 2160), s), Some((2560, 1440)));
        assert_eq!(reported((3440, 1440), s), Some((2560, 1440)));
        assert_eq!(reported((1920, 1200), s), None);
        assert_eq!(reported((3840, 2160), OutputRes::Real), None);
        assert_eq!(reported((1280, 720), OutputRes::Force(1920, 1080)), Some((1920, 1080)), "a forced mode is the user's choice");
    }

    #[test]
    fn mode_list_count_and_more_data() {
        unsafe {
            let m = one_mode((2560, 1440), DXGI_FORMAT_R8G8B8A8_UNORM);
            assert_eq!(fill_modes(Some(m), std::ptr::null_mut(), std::ptr::null_mut()), DXGI_ERROR_INVALID_CALL);
            let mut n = 7u32;
            assert_eq!(fill_modes(Some(m), &mut n, std::ptr::null_mut()), S_OK);
            assert_eq!(n, 1);
            let mut list = [DXGI_MODE_DESC::default(); 2];
            let mut n = 0u32;
            assert_eq!(fill_modes(Some(m), &mut n, list.as_mut_ptr()), DXGI_ERROR_MORE_DATA);
            assert_eq!(list[0].Width, 0);
            let mut n = 2u32;
            assert_eq!(fill_modes(Some(m), &mut n, list.as_mut_ptr()), S_OK);
            assert_eq!((n, list[0].Width, list[0].Height, list[0].Format), (1, 2560, 1440, DXGI_FORMAT_R8G8B8A8_UNORM));
            assert_eq!(list[0].ScanlineOrdering, DXGI_MODE_SCANLINE_ORDER_PROGRESSIVE);
            let mut n = 2u32;
            assert_eq!(fill_modes(None::<DXGI_MODE_DESC>, &mut n, list.as_mut_ptr()), S_OK);
            assert_eq!(n, 0, "no mode in a format the monitor does not have");

            // through the vtable, on this machine's first output (a forced mode: any monitor)
            let Some(a) = wrapped_test_adapter(OutputRes::Force(1280, 720)) else {
                return crate::gpu::recomp::runner::skip_test("no display output");
            };
            let a = IDXGIAdapter::from_raw(a);
            let o = a.EnumOutputs(0).expect("EnumOutputs through the wrapper");
            let mut n = 0u32;
            o.GetDisplayModeList(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_ENUM_MODES(0), &mut n, None).unwrap();
            assert_eq!(n, 1);
            let mut list = [DXGI_MODE_DESC::default(); 1];
            let mut n = 1u32;
            o.GetDisplayModeList(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_ENUM_MODES(0), &mut n, Some(list.as_mut_ptr())).unwrap();
            assert_eq!((list[0].Width, list[0].Height), (1280, 720));
            let o1: IDXGIOutput1 = o.cast().expect("IDXGIOutput1");
            let mut list1 = [DXGI_MODE_DESC1::default(); 1];
            let mut n = 0u32;
            let hr = (o1.vtable().GetDisplayModeList1)(o1.as_raw(), DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_ENUM_MODES(0), &mut n, list1.as_mut_ptr()).0;
            assert_eq!(hr, DXGI_ERROR_MORE_DATA);
            let mut closest = DXGI_MODE_DESC::default();
            let want = DXGI_MODE_DESC { Width: 3840, Height: 2160, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..Default::default() };
            o.FindClosestMatchingMode(&want, &mut closest, None).unwrap();
            assert_eq!((closest.Width, closest.Height), (1280, 720));
        }
    }

    #[test]
    fn output_wrapper_answers_desc_qi_and_parent() {
        unsafe {
            let Some(a) = wrapped_test_adapter(OutputRes::Force(1280, 720)) else {
                return crate::gpu::recomp::runner::skip_test("no display output");
            };
            let a = IDXGIAdapter::from_raw(a);
            assert_eq!(a.vtable() as *const _ as *const usize, adapter_vtbl());
            let a4: IDXGIAdapter4 = a.cast().expect("IDXGIAdapter4");
            assert_eq!(a4.as_raw(), a.as_raw(), "the adapter's interfaces are the wrapper");
            let unknown: windows::core::IUnknown = a.cast().unwrap();
            assert_eq!(unknown.as_raw(), a.as_raw());
            a4.GetDesc3().expect("a forwarded slot: GetDesc3"); // slot 18 through the thunk
            let o = a.EnumOutputs(0).unwrap();
            let d = o.GetDesc().unwrap();
            assert_eq!((d.DesktopCoordinates.left, d.DesktopCoordinates.top, d.DesktopCoordinates.right, d.DesktopCoordinates.bottom), (0, 0, 1280, 720));
            if let Ok(o6) = o.cast::<IDXGIOutput6>() {
                assert_eq!(o6.as_raw(), o.as_raw());
                let d1 = o6.GetDesc1().unwrap();
                assert_eq!((d1.DesktopCoordinates.right, d1.DesktopCoordinates.bottom), (1280, 720));
                o6.CheckHardwareCompositionSupport().expect("a forwarded slot: CheckHardwareCompositionSupport");
            }
            // GetParent: the wrapped adapter, never the real one
            let parent: IDXGIAdapter1 = o.GetParent().expect("GetParent");
            assert_eq!(parent.as_raw(), a.as_raw());
            // an IID the wrapper does not have: E_NOINTERFACE, or the real object
            let mut out = std::ptr::null_mut();
            let hr = o.query(&IDXGIDevice::IID, &mut out);
            assert!(hr.is_err() && out.is_null());
            // the counts: an output keeps its adapter alive
            drop(parent);
            drop(a4);
            drop(unknown);
            drop(a);
            let d = o.GetDesc().unwrap();
            assert_eq!(d.DesktopCoordinates.right, 1280);
            let _ = o.WaitForVBlank(); // a forwarded slot with no arguments
            drop(o);
        }
    }
}

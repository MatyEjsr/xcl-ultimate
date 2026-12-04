//! The size of the XCL window's swap chain (`XCL_SWAP_RES`).
//!
//! The swap chain used to be the size of the title's largest plane: GTA VI presents a 1920x1080
//! plane and a 3840x2160 one, so three 3840x2160 buffers (95 MB of video memory) were made to show
//! the game on 1920x1080 monitors – the image was then scaled down by DWM to the window anyway.
//! `auto` (the default) fits the swap chain inside the largest monitor's current mode (physical
//! pixels; width and height each the largest of any monitor, so the window shows no fewer pixels
//! on whatever monitor it is moved or maximised to), keeping the planes' aspect ratio and never
//! larger than the largest plane. The planes are then drawn into it by the compositor (bilinear:
//! a 2:1 reduction averages each 2x2 block). The title's planes, its targets and how it renders are
//! untouched: only XCL's own buffers shrink. `0` / `off`: the largest plane's size, as before;
//! `WxH`: fit inside that size instead of the monitor.

/// What `XCL_SWAP_RES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwapRes {
    /// the largest plane's size (as before)
    Plane,
    /// fitted inside the largest monitor's mode
    Display,
    /// fitted inside (w, h)
    Within(u32, u32),
}

/// `XCL_SWAP_RES` (`raw`); the bool is false for a value that could not be read (then `auto`).
pub(crate) fn parse_swap_res(raw: Option<&str>) -> (SwapRes, bool) {
    let v = raw.map(|v| v.trim().to_ascii_lowercase()).unwrap_or_default();
    match v.as_str() {
        "" | "auto" | "1" | "on" => (SwapRes::Display, true),
        "0" | "off" | "plane" => (SwapRes::Plane, true),
        other => match other.split_once('x').and_then(|(w, h)| Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))) {
            // (at least 640x360, the smallest plane XCL shows)
            Some((w, h)) => (SwapRes::Within(w.max(640), h.max(360)), true),
            None => (SwapRes::Display, false),
        },
    }
}

/// `full` (the largest plane, w x h) fitted inside `bound` keeping its aspect ratio, never larger
/// than `full` and at least 1x1 (`full` itself when it fits or a side is 0).
pub(crate) fn fit_inside(full: (u32, u32), bound: (u32, u32)) -> (u32, u32) {
    let (fw, fh) = (full.0 as u64, full.1 as u64);
    let (bw, bh) = (bound.0 as u64, bound.1 as u64);
    if fw == 0 || fh == 0 || bw == 0 || bh == 0 || (fw <= bw && fh <= bh) {
        return full;
    }
    // width-limited when bw / fw <= bh / fh
    let (w, h) = if bw * fh <= bh * fw { (bw, (fh * bw + fw / 2) / fw) } else { ((fw * bh + fh / 2) / fh, bh) };
    (w.clamp(1, fw) as u32, h.clamp(1, fh) as u32)
}

/// The bound the swap chain is fitted inside under `res` with `display` the largest monitor's
/// mode; None: the largest plane's size.
pub(crate) fn bound_of(res: SwapRes, display: Option<(u32, u32)>) -> Option<(u32, u32)> {
    match res {
        SwapRes::Plane => None,
        SwapRes::Display => display.filter(|d| d.0 >= 640 && d.1 >= 360),
        SwapRes::Within(w, h) => Some((w, h)),
    }
}

/// The video memory three buffers of `size` at `texel` bytes take (MB), for the log.
pub(crate) fn buffers_mb(size: (u32, u32), texel: u64, buffers: u32) -> u64 {
    (size.0 as u64 * size.1 as u64 * texel * buffers as u64) >> 20
}

#[cfg(windows)]
mod display {
    use std::sync::OnceLock;

    use windows::core::PCWSTR;
    use windows::Win32::Graphics::Gdi::{EnumDisplayDevicesW, EnumDisplaySettingsW, DEVMODEW, DISPLAY_DEVICEW, ENUM_CURRENT_SETTINGS};

    /// DISPLAY_DEVICE_ATTACHED_TO_DESKTOP
    const ATTACHED: u32 = 0x1;

    /// The largest current mode of the monitors on the desktop, width and height each the largest
    /// of any (physical pixels, whatever the DPI scale); read once. None when Windows names none.
    pub(crate) fn largest_display() -> Option<(u32, u32)> {
        static D: OnceLock<Option<(u32, u32)>> = OnceLock::new();
        *D.get_or_init(|| unsafe {
            let mut best: Option<(u32, u32)> = None;
            for i in 0..32u32 {
                let mut dd = DISPLAY_DEVICEW { cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32, ..Default::default() };
                if !EnumDisplayDevicesW(PCWSTR::null(), i, &mut dd, 0).as_bool() {
                    break;
                }
                if dd.StateFlags.0 & ATTACHED == 0 {
                    continue;
                }
                let mut dm = DEVMODEW { dmSize: std::mem::size_of::<DEVMODEW>() as u16, ..Default::default() };
                if EnumDisplaySettingsW(PCWSTR(dd.DeviceName.as_ptr()), ENUM_CURRENT_SETTINGS, &mut dm).as_bool() && dm.dmPelsWidth > 0 && dm.dmPelsHeight > 0 {
                    let (w, h) = (dm.dmPelsWidth, dm.dmPelsHeight);
                    best = Some(best.map_or((w, h), |b| (b.0.max(w), b.1.max(h))));
                }
            }
            // (no device listed: the primary display's mode)
            best.or_else(|| crate::hle::d3d12x::frame::pc_display_mode().map(|m| (m.0, m.1)))
        })
    }
}

#[cfg(windows)]
pub(crate) use display::largest_display;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swap_res_parse() {
        assert_eq!(parse_swap_res(None), (SwapRes::Display, true));
        assert_eq!(parse_swap_res(Some(" Auto ")), (SwapRes::Display, true));
        assert_eq!(parse_swap_res(Some("0")), (SwapRes::Plane, true));
        assert_eq!(parse_swap_res(Some("off")), (SwapRes::Plane, true));
        assert_eq!(parse_swap_res(Some("2560x1440")), (SwapRes::Within(2560, 1440), true));
        assert_eq!(parse_swap_res(Some("10x10")), (SwapRes::Within(640, 360), true));
        assert_eq!(parse_swap_res(Some("junk")), (SwapRes::Display, false));
    }

    #[test]
    fn fit_keeps_aspect_and_never_grows() {
        assert_eq!(fit_inside((3840, 2160), (1920, 1080)), (1920, 1080));
        assert_eq!(fit_inside((3840, 2160), (2560, 1440)), (2560, 1440));
        assert_eq!(fit_inside((1920, 1080), (3840, 2160)), (1920, 1080), "never larger than the plane");
        assert_eq!(fit_inside((3840, 2160), (3840, 2160)), (3840, 2160));
        // a 16:10 monitor: width-limited
        assert_eq!(fit_inside((3840, 2160), (1920, 1200)), (1920, 1080));
        // an ultrawide: height-limited
        assert_eq!(fit_inside((3840, 2160), (3440, 1440)), (2560, 1440));
        // a portrait monitor beside a landscape one (largest of each side)
        assert_eq!(fit_inside((3840, 2160), (1920, 1920)), (1920, 1080));
        assert_eq!(fit_inside((0, 2160), (1920, 1080)), (0, 2160));
        assert_eq!(fit_inside((3840, 2160), (0, 0)), (3840, 2160));
    }

    #[test]
    fn bound_follows_the_switch() {
        assert_eq!(bound_of(SwapRes::Plane, Some((1920, 1080))), None);
        assert_eq!(bound_of(SwapRes::Display, Some((1920, 1080))), Some((1920, 1080)));
        assert_eq!(bound_of(SwapRes::Display, None), None);
        assert_eq!(bound_of(SwapRes::Display, Some((320, 200))), None, "a tiny mode is not trusted");
        assert_eq!(bound_of(SwapRes::Within(2560, 1440), None), Some((2560, 1440)));
        assert_eq!(buffers_mb((3840, 2160), 4, 3), 94);
        assert_eq!(buffers_mb((1920, 1080), 4, 3), 23);
    }
}

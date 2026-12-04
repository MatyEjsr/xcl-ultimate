//! What the title asked about the console it runs on, for the log: each channel a title can size
//! its output from (the registry's ConsoleMode, XSystemGetDeviceType, GetConsoleType, the DXGI
//! adapter and output, the device's console extensions XCL only stubs), counted where XCL answers
//! it. A lockhart run still made 3840x2160 targets; this line says which channel the title read.
//!
//! Counters only (relaxed atomics, no lock on the title's threads); the first call of each kind
//! is logged, and `summary` gathers them at the first PresentX and every 300 frames after.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

static CONSOLE_MODE_READS: AtomicU32 = AtomicU32::new(0);
static DEVICE_TYPE_CALLS: AtomicU32 = AtomicU32::new(0);
static ANALYTICS_CALLS: AtomicU32 = AtomicU32::new(0);
static CONSOLE_TYPE_CALLS: AtomicU32 = AtomicU32::new(0);
static GET_ADAPTER_CALLS: AtomicU32 = AtomicU32::new(0);
static GET_PARENT_CALLS: AtomicU32 = AtomicU32::new(0);
static OUTPUT_DESC_CALLS: AtomicU32 = AtomicU32::new(0);
static OUTPUT_MODE_CALLS: AtomicU32 = AtomicU32::new(0);
/// the size the console's output is reported at (`w << 32 | h`); 0 = the PC's outputs as they are
static OUTPUT_REPORTED: AtomicU64 = AtomicU64::new(0);

fn first(flag: &AtomicBool) -> bool {
    !flag.swap(true, Ordering::Relaxed)
}

fn series(series_s: bool) -> &'static str {
    if series_s { "Series S" } else { "Series X" }
}

/// The title read ConsoleMode (`value`) through `via`.
pub fn console_mode_read(via: &str, value: u32) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    CONSOLE_MODE_READS.fetch_add(1, Ordering::Relaxed);
    if first(&ONCE) {
        crate::xlog_info!("registry: the title read ConsoleMode → {value:#x} ({}) through {via}", series(value == 0x60));
    }
}

pub fn device_type(value: u32) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    DEVICE_TYPE_CALLS.fetch_add(1, Ordering::Relaxed);
    if first(&ONCE) {
        crate::xlog_info!("XSystem: XSystemGetDeviceType → {value:#04x} ({})", if value == 0x06 { "Lockhart" } else { "Anaconda" });
    }
}

pub fn analytics(form: &str) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    ANALYTICS_CALLS.fetch_add(1, Ordering::Relaxed);
    if first(&ONCE) {
        crate::xlog_info!("XSystem: XSystemGetAnalyticsInfo → form \"{form}\"");
    }
}

pub fn console_type(value: u32) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    CONSOLE_TYPE_CALLS.fetch_add(1, Ordering::Relaxed);
    if first(&ONCE) {
        crate::xlog_info!("kernelx: the title called GetConsoleType → {value}");
    }
}

/// The title asked the console device (as an IDXGIDevice) for its adapter: `via` is GetAdapter
/// or GetParent.
pub fn dxgi_adapter(via: &str) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    let n = if via == "GetParent" { &GET_PARENT_CALLS } else { &GET_ADAPTER_CALLS };
    n.fetch_add(1, Ordering::Relaxed);
    if first(&ONCE) {
        crate::xlog_info!("DXGI: the title asked the console device for its adapter ({via})");
    }
}

/// The title asked the console's output (XCL's, `dxgi_output`) for its description.
pub fn output_desc() {
    OUTPUT_DESC_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// The title asked the console's output (XCL's) for its modes, or the closest one.
pub fn output_modes() {
    OUTPUT_MODE_CALLS.fetch_add(1, Ordering::Relaxed);
}

/// The console's output is reported at `w` x `h` (`dxgi_output`).
pub fn output_reported(w: u32, h: u32) {
    OUTPUT_REPORTED.store((w as u64) << 32 | h as u64, Ordering::Relaxed);
}

/// The counters at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub console_mode: u32,
    pub device_type: u32,
    pub analytics: u32,
    pub console_type: u32,
    /// what GetConsoleType returns
    pub console_type_value: u32,
    pub get_adapter: u32,
    pub get_parent: u32,
    pub output_desc: u32,
    pub output_modes: u32,
    /// (w, h) the output is reported at; None = the PC's
    pub output: Option<(u32, u32)>,
}

fn counts() -> Counts {
    let o = OUTPUT_REPORTED.load(Ordering::Relaxed);
    Counts {
        console_mode: CONSOLE_MODE_READS.load(Ordering::Relaxed),
        device_type: DEVICE_TYPE_CALLS.load(Ordering::Relaxed),
        analytics: ANALYTICS_CALLS.load(Ordering::Relaxed),
        console_type: CONSOLE_TYPE_CALLS.load(Ordering::Relaxed),
        console_type_value: crate::hle::kernelx::console_type(crate::state::config()),
        get_adapter: GET_ADAPTER_CALLS.load(Ordering::Relaxed),
        get_parent: GET_PARENT_CALLS.load(Ordering::Relaxed),
        output_desc: OUTPUT_DESC_CALLS.load(Ordering::Relaxed),
        output_modes: OUTPUT_MODE_CALLS.load(Ordering::Relaxed),
        output: (o != 0).then_some(((o >> 32) as u32, o as u32)),
    }
}

/// A device console-extension or internal slot the title called: (slot as named, e.g.
/// "#83" or "#110 (not on PC)", calls, first caller).
pub type StubCall = (String, u64, String);

/// The device's console-extension and internal-slot stubs the title called (`real`'s names
/// "ID3D12DeviceN::#i (console extension)" / "(not on PC)"), by slot. Takes the stub list's lock:
/// not per frame.
fn device_stub_calls() -> Vec<StubCall> {
    let mut v: Vec<(usize, StubCall)> = crate::stubs::all_stubs()
        .into_iter()
        .filter_map(|s| {
            let calls = s.calls.load(Ordering::Relaxed);
            let (iface, rest) = s.name.split_once("::")?;
            if calls == 0 || !iface.starts_with("ID3D12Device") || iface.starts_with("ID3D12DeviceChild") {
                return None;
            }
            let slot = if let Some(n) = rest.strip_suffix(" (console extension)") {
                n.to_string()
            } else if rest.ends_with(" (not on PC)") {
                rest.to_string()
            } else {
                return None;
            };
            let order = slot.trim_start_matches('#').split(' ').next().and_then(|n| n.parse().ok()).unwrap_or(usize::MAX);
            let caller = crate::modules::describe_address(s.first_caller.load(Ordering::Relaxed));
            Some((order, (slot, calls, caller)))
        })
        .collect();
    v.sort_by_key(|e| e.0);
    v.into_iter().map(|e| e.1).collect()
}

/// The summary line (pure: `summary` gathers its parts).
pub fn summary_line(c: &Counts, stubs: &[StubCall], planes: &[(u64, u32)]) -> String {
    const MAX_STUBS: usize = 12;
    let output = c.output.map_or_else(|| "the PC's".to_string(), |(w, h)| format!("{w}x{h}"));
    let mut called: Vec<String> = stubs.iter().take(MAX_STUBS).map(|(slot, n, caller)| format!("{slot} ×{n} from {caller}")).collect();
    if stubs.len() > MAX_STUBS {
        called.push(format!("{} more", stubs.len() - MAX_STUBS));
    }
    let planes: Vec<String> = planes.iter().map(|(w, h)| format!("{w}x{h}")).collect();
    format!(
        "D3D12.X: console as the title asked it: ConsoleMode reads {}, XSystemGetDeviceType {}, XSystemGetAnalyticsInfo {}, GetConsoleType {} → {}, DXGI GetAdapter {} / GetParent {}, output GetDesc {} / GetDisplayModeList {} → {output}; device extension stubs called: {}; planes {}",
        c.console_mode, c.device_type, c.analytics, c.console_type, c.console_type_value, c.get_adapter, c.get_parent, c.output_desc, c.output_modes,
        if called.is_empty() { "none".to_string() } else { called.join(", ") },
        if planes.is_empty() { "none".to_string() } else { planes.join(", ") }
    )
}

/// What a summary is logged again for: a count reaching the next power of two, another output
/// size, a stub called for the first time or a power of two more, other planes – not every call
/// of something the title asks each frame.
pub fn fingerprint(c: &Counts, stubs: &[StubCall], planes: &[(u64, u32)]) -> u64 {
    use std::hash::{Hash, Hasher};
    let scale = |n: u64| 64 - n.leading_zeros();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for n in [c.console_mode, c.device_type, c.analytics, c.console_type, c.get_adapter, c.get_parent, c.output_desc, c.output_modes] {
        scale(n as u64).hash(&mut h);
    }
    (c.console_type_value, c.output).hash(&mut h);
    for (slot, n, _) in stubs {
        (slot, scale(*n)).hash(&mut h);
    }
    planes.hash(&mut h);
    h.finish()
}

/// The summary line at the first PresentX (`first`), and at a later one when what the title
/// asked has changed (`fingerprint`); None otherwise. `planes`: the sizes of the frame's planes.
/// Not per frame: the caller's every-300-frames branch.
pub fn summary(first: bool, planes: &[(u64, u32)]) -> Option<String> {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let c = counts();
    let stubs = device_stub_calls();
    let f = fingerprint(&c, &stubs, planes);
    (LAST.swap(f, Ordering::Relaxed) != f || first).then(|| summary_line(&c, &stubs, planes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_names_every_channel_and_the_called_stubs() {
        let c = Counts { console_mode: 2, device_type: 1, console_type: 3, console_type_value: 5, get_adapter: 1, output: Some((2560, 1440)), ..Counts::default() };
        let stubs = vec![("#83".to_string(), 4, "GTA.exe+0x1234".to_string()), ("#110 (not on PC)".to_string(), 1, "GTA.exe+0x99".to_string())];
        let line = summary_line(&c, &stubs, &[(3840, 2160), (1920, 1080)]);
        assert!(line.contains("ConsoleMode reads 2, XSystemGetDeviceType 1, XSystemGetAnalyticsInfo 0, GetConsoleType 3 → 5"), "{line}");
        assert!(line.contains("DXGI GetAdapter 1 / GetParent 0, output GetDesc 0 / GetDisplayModeList 0 → 2560x1440"), "{line}");
        assert!(line.contains("stubs called: #83 ×4 from GTA.exe+0x1234, #110 (not on PC) ×1 from GTA.exe+0x99; planes 3840x2160, 1920x1080"), "{line}");
        let none = summary_line(&Counts::default(), &[], &[]);
        assert!(none.contains("→ the PC's; device extension stubs called: none; planes none"), "{none}");
    }

    #[test]
    fn fingerprint_changes_on_new_things_not_on_every_call() {
        let c = Counts { console_mode: 5, ..Counts::default() };
        let f = fingerprint(&c, &[], &[]);
        assert_eq!(f, fingerprint(&Counts { console_mode: 6, ..c }, &[], &[]), "5 and 6 are on the same power of two");
        assert_ne!(f, fingerprint(&Counts { console_mode: 8, ..c }, &[], &[]));
        assert_ne!(f, fingerprint(&Counts { output: Some((2560, 1440)), ..c }, &[], &[]));
        assert_ne!(f, fingerprint(&c, &[("#83".into(), 1, String::new())], &[]));
        assert_ne!(f, fingerprint(&c, &[], &[(1920, 1080)]));
    }
}

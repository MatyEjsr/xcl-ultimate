//! A budget for the RAM the process holds (`XCL_RAM_MB`).
//!
//! A console title's GPU memory is its only copy of what is in it. Here the title's pages are
//! RAM, and what the GPU reads of them is copied to video memory: a retail title's world held
//! 5 GB of RAM in pages whose copy was on the card (3.1 GB of streamed physical pages, 1.6 GB
//! of GPU heaps, the coherent window), of 13.8 GB in all, and most of those pages are not
//! touched again once they are uploaded. Windows only takes such pages out of a process when
//! RAM is short for the whole system – on a 32 GB PC with 15 GB in use by other programs that
//! was at under 4 GB free, where a guard had ended the run.
//!
//! With a budget Windows takes the pages the process used least out of its working set. They stay
//! in RAM (the standby and modified lists) while nothing else needs it, and a page touched again
//! comes back with a soft fault; what the system then needs is written to the page file. The
//! process's commit is as before.
//!
//! `XCL_RAM_MB=<MB>`: a hard maximum of the working set. `XCL_RAM_MB=auto` (the default, also
//! unset): a second at a time, while less than `XCL_RAM_FREE_MB` (6144 unless given) and a step
//! are available, the working set is trimmed by what is missing (a step, 512 MB, at most) with a
//! soft maximum: the title's threads fault their pages back in at once and the working set grows
//! past it again, Windows only trims down to it while RAM is short. Never under half the working
//! set it had when RAM first got short, nor under 4 GB. A hard maximum that followed the RAM
//! available (`XCL_RAM_MB=auto-hard`, what `auto` was) could shrink to 4 GB under a title whose
//! threads touch more than that, every fault past it taking another of its pages out (thrash).
//! `XCL_RAM_MB=0`: no budget.

use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows_sys::Win32::System::Memory::SetProcessWorkingSetSizeEx;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const QUOTA_LIMITS_HARDWS_MIN_DISABLE: u32 = 0x2;
const QUOTA_LIMITS_HARDWS_MAX_ENABLE: u32 = 0x4;
const QUOTA_LIMITS_HARDWS_MAX_DISABLE: u32 = 0x8;

const MB: u64 = 1 << 20;
/// no budget under this: the title's own threads' pages alone are more
const LEAST: u64 = 4096 * MB;
/// the most an automatic budget moves in one step (a second): pages taken out are available
/// only once they are written to the page file, and the next step would take them out again
const STEP: u64 = 512 * MB;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Setting {
    Fixed(u64),
    /// keep this many bytes available, with a hard maximum that follows them (`auto-hard`)
    Auto(u64),
    /// keep this many bytes available, by soft trims (`auto`, the default)
    Soft(u64),
}

fn setting_of(ram: Option<&str>, free: Option<&str>) -> Option<Setting> {
    // (unset or empty: `auto`)
    let ram = ram.map(str::trim).filter(|v| !v.is_empty()).unwrap_or("auto");
    // (a number of MB too large for bytes: the default)
    let keep = || free.and_then(|v| v.trim().parse::<u64>().ok()).and_then(|mb| mb.checked_mul(MB)).unwrap_or(6144 * MB);
    if ram.eq_ignore_ascii_case("auto") {
        return Some(Setting::Soft(keep()));
    }
    if ram.eq_ignore_ascii_case("auto-hard") {
        return Some(Setting::Auto(keep()));
    }
    ram.parse::<u64>().ok().filter(|&mb| mb > 0).and_then(|mb| mb.checked_mul(MB)).map(|bytes| Setting::Fixed(bytes.max(LEAST)))
}

/// The next maximum of an automatic budget: the working set `ws` may grow by what is available
/// beyond `keep`, and has to shrink by what is missing; `before` (None: no maximum yet) moves
/// by `STEP` at most. None: no maximum is needed (more than `STEP` to spare), also when one was
/// set before (RAM came back).
fn next_max(before: Option<u64>, ws: u64, available: u64, keep: u64) -> Option<u64> {
    if available.saturating_sub(keep) > STEP {
        return None;
    }
    let want = ws.saturating_add(available).saturating_sub(keep).max(LEAST);
    match before {
        None => Some(want.max(ws.saturating_sub(STEP))),
        Some(b) => Some(want.clamp(b.saturating_sub(STEP), b.saturating_add(STEP)).max(LEAST)),
    }
}

/// The next soft maximum of the default budget for the working set `ws`: what is available beyond
/// `keep` added to it (less what is missing), at most a `STEP` from `ws` either way and never under
/// `least`. None: no maximum (more than `STEP` to spare). Unlike `next_max` it moves from the
/// working set as it is now, not from the last maximum: the pages the title touches again come back
/// and do not count against the next step.
fn next_soft(ws: u64, available: u64, keep: u64, least: u64) -> Option<u64> {
    if available.saturating_sub(keep) > STEP {
        return None;
    }
    let want = ws.saturating_add(available).saturating_sub(keep);
    Some(want.clamp(ws.saturating_sub(STEP), ws.saturating_add(STEP)).max(least))
}

/// The least a soft maximum goes to: half the working set `ws` had when RAM first got short, and
/// never under `LEAST`.
fn soft_least(ws: u64) -> u64 {
    (ws / 2).max(LEAST)
}

/// The floor of a new shortage of RAM with the working set `ws`, after one with the floor `before`
/// (0: the first): never under it. The budget's own trims put pages on the standby list, which
/// counts as available and ends a shortage; a floor taken from the working set they left would
/// fall towards `LEAST` over a few shortages, and the title's hot pages would churn.
fn episode_least(before: u64, ws: u64) -> u64 {
    soft_least(ws).max(before)
}

fn working_set() -> u64 {
    unsafe {
        let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        c.cb = std::mem::size_of_val(&c) as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
        c.WorkingSetSize as u64
    }
}

/// The RAM the system has available now, in bytes.
pub(crate) fn available() -> u64 {
    unsafe {
        let mut m: MEMORYSTATUSEX = std::mem::zeroed();
        m.dwLength = std::mem::size_of_val(&m) as u32;
        GlobalMemoryStatusEx(&mut m);
        m.ullAvailPhys
    }
}

/// The maximum of the working set is `max` (None: none), a hard one with `hard`: Windows takes a
/// page out for each one past it. A soft one (not `hard`) is trimmed to when it is set and by
/// Windows while RAM is short; the working set grows past it on its own. False if Windows refuses.
fn set_max(max: Option<u64>, hard: bool) -> bool {
    let (bytes, flags) = match max {
        Some(m) if hard => (m as usize, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_ENABLE),
        Some(m) => (m as usize, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE),
        None => (usize::MAX >> 1, QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE),
    };
    // (the minimum is not a hard one: a number below the maximum)
    unsafe { SetProcessWorkingSetSizeEx(GetCurrentProcess(), 64 << 20, bytes.max(128 << 20), flags) != 0 }
}

/// Start the budget `XCL_RAM_MB` asks for (`auto` unless set; nothing with `0`).
pub fn start() {
    let Some(setting) = setting_of(std::env::var("XCL_RAM_MB").ok().as_deref(), std::env::var("XCL_RAM_FREE_MB").ok().as_deref()) else {
        crate::xlog_info!("RAM budget: XCL_RAM_MB=0 – none");
        return;
    };
    match setting {
        Setting::Fixed(max) => {
            let ok = set_max(Some(max), true);
            crate::xlog_info!("RAM budget: XCL_RAM_MB – the process's working set is kept under {} MB{}", max / MB, if ok { "" } else { " (Windows refused)" });
        }
        Setting::Auto(keep) => {
            crate::xlog_info!("RAM budget: XCL_RAM_MB=auto – the process's working set is kept so that {} MB of RAM stay available", keep / MB);
            let _ = std::thread::Builder::new().name("xcl-ram-budget".into()).spawn(move || {
                let mut max: Option<u64> = None;
                let mut ticks = 0u32;
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let (ws, avail) = (working_set(), available());
                    let next = next_max(max, ws, avail, keep);
                    if next != max {
                        if !set_max(next, true) {
                            crate::xlog_warn!("RAM budget: Windows refused a working set maximum of {:?} MB", next.map(|m| m / MB));
                            return;
                        }
                        if max.is_none() || next.is_none() {
                            crate::xlog_info!(
                                "RAM budget: {} MB of RAM available with a working set of {} MB: {}",
                                avail / MB,
                                ws / MB,
                                next.map_or("no maximum".to_string(), |m| format!("a maximum of {} MB from here on", m / MB))
                            );
                        }
                        max = next;
                    }
                    ticks += 1;
                    if ticks % 20 == 0 {
                        if let Some(m) = max {
                            crate::xlog_info!("RAM budget: working set {} MB under a maximum of {} MB, {} MB of RAM available", ws / MB, m / MB, avail / MB);
                        }
                    }
                }
            });
        }
        Setting::Soft(keep) => {
            crate::xlog_info!(
                "RAM budget: XCL_RAM_MB=auto (default; 0: off, auto-hard: a hard maximum) – while less than {} MB of RAM are available the process's working set is trimmed by what is missing, with a soft maximum it may grow past",
                keep / MB
            );
            let _ = std::thread::Builder::new().name("xcl-ram-budget".into()).spawn(move || {
                // (the floor of the shortage going on, None between them; that of the last one)
                let (mut max, mut least, mut last_least): (Option<u64>, Option<u64>, u64) = (None, None, 0);
                let (mut ticks, mut trims, mut last_logged) = (0u32, 0u64, 0u64);
                loop {
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let (ws, avail) = (working_set(), available());
                    let floor = *least.get_or_insert_with(|| episode_least(last_least, ws));
                    let next = next_soft(ws, avail, keep, floor);
                    if next.is_none() {
                        last_least = floor;
                        least = None;
                    }
                    // (the same soft maximum again trims nothing new: Windows keeps to it while RAM is short)
                    if next != max {
                        if !set_max(next, false) {
                            crate::xlog_warn!("RAM budget: Windows refused a soft working set maximum of {:?} MB", next.map(|m| m / MB));
                            return;
                        }
                        if next.is_some_and(|m| m < ws) {
                            trims += 1;
                        }
                        if max.is_none() || next.is_none() {
                            crate::xlog_info!(
                                "RAM budget: {} MB of RAM available with a working set of {} MB: {}",
                                avail / MB,
                                ws / MB,
                                next.map_or("no maximum".to_string(), |m| format!("trimmed to a soft maximum of {} MB (not under {} MB)", m / MB, floor / MB))
                            );
                        }
                        max = next;
                    }
                    ticks += 1;
                    if ticks % 20 == 0 && trims != last_logged {
                        last_logged = trims;
                        if let Some(m) = max {
                            crate::xlog_info!("RAM budget: working set {} MB, soft maximum {} MB, {} MB of RAM available, {} trims so far", ws / MB, m / MB, avail / MB, trims);
                        }
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// (Unset was no budget before own11; it is the soft `auto` now, and `auto` was the hard
    /// maximum that is `auto-hard` now.)
    #[test]
    fn the_setting_is_a_number_of_megabytes_or_auto() {
        assert_eq!(setting_of(None, None), Some(Setting::Soft(6144 * MB)), "auto unless set");
        assert_eq!(setting_of(Some(" "), None), Some(Setting::Soft(6144 * MB)));
        assert_eq!(setting_of(Some("0"), None), None);
        assert_eq!(setting_of(Some("lots"), None), None);
        assert_eq!(setting_of(Some(" 10000 "), None), Some(Setting::Fixed(10000 * MB)));
        assert_eq!(setting_of(Some("100"), None), Some(Setting::Fixed(LEAST)), "not under the least");
        assert_eq!(setting_of(Some("auto"), None), Some(Setting::Soft(6144 * MB)));
        assert_eq!(setting_of(Some("AUTO"), Some("8000")), Some(Setting::Soft(8000 * MB)));
        assert_eq!(setting_of(None, Some("8000")), Some(Setting::Soft(8000 * MB)));
        assert_eq!(setting_of(Some("auto-hard"), None), Some(Setting::Auto(6144 * MB)));
        assert_eq!(setting_of(Some("Auto-Hard"), Some("8000")), Some(Setting::Auto(8000 * MB)));
    }

    #[test]
    fn a_soft_maximum_trims_from_the_working_set_as_it_is() {
        let keep = 6144 * MB;
        let least = soft_least(12000 * MB);
        assert_eq!(least, 6000 * MB);
        assert_eq!(soft_least(5000 * MB), LEAST, "never under the least");
        // plenty available: no maximum
        assert_eq!(next_soft(12000 * MB, 12000 * MB, keep, least), None);
        // a little short: trimmed by what is missing
        assert_eq!(next_soft(12000 * MB, 5944 * MB, keep, least), Some(11800 * MB));
        // very short: a step at most, from the working set as it is now
        assert_eq!(next_soft(12000 * MB, 1000 * MB, keep, least), Some(12000 * MB - STEP));
        // the title touched its pages again (the working set grew back past the last maximum):
        // the next step starts from there, not from the last maximum
        assert_eq!(next_soft(12200 * MB, 1000 * MB, keep, least), Some(12200 * MB - STEP));
        // never under the floor, however short RAM stays
        assert_eq!(next_soft(6100 * MB, 0, keep, least), Some(least));
        assert_eq!(next_soft(4000 * MB, 0, keep, least), Some(least), "the floor even over a smaller working set");
        // some to spare, less than a step: room to grow by it
        assert_eq!(next_soft(10000 * MB, 6400 * MB, keep, least), Some(10256 * MB));
        assert_eq!(next_soft(10000 * MB, 6144 * MB + STEP, keep, least), Some(10000 * MB + STEP));
        // no overflow
        assert_eq!(next_soft(u64::MAX, u64::MAX - 1, u64::MAX, LEAST), Some(u64::MAX - STEP));
        assert_eq!(next_soft(0, 0, u64::MAX, LEAST), Some(LEAST));
    }

    /// A later shortage keeps the floor of the one before: the working set the budget's own trims
    /// left does not lower it.
    #[test]
    fn the_floor_never_falls_between_shortages() {
        assert_eq!(episode_least(0, 12000 * MB), 6000 * MB, "the first: half the working set");
        assert_eq!(episode_least(6000 * MB, 6500 * MB), 6000 * MB, "trimmed to it: not half of that");
        assert_eq!(episode_least(6000 * MB, 16000 * MB), 8000 * MB, "a larger working set raises it");
        assert_eq!(episode_least(0, 5000 * MB), LEAST);
    }

    #[test]
    fn an_automatic_maximum_follows_the_ram_available() {
        let keep = 6144 * MB;
        // plenty available: no maximum
        assert_eq!(next_max(None, 5000 * MB, 12000 * MB, keep), None);
        // what is available comes near what is kept: the working set may grow by the difference
        assert_eq!(next_max(None, 9000 * MB, 6500 * MB, keep), Some(9356 * MB));
        // less available than kept: the working set has to shrink by what is missing, a step at most
        assert_eq!(next_max(Some(12000 * MB), 12000 * MB, 5944 * MB, keep), Some(11800 * MB));
        assert_eq!(next_max(Some(12000 * MB), 12000 * MB, 4000 * MB, keep), Some(12000 * MB - STEP));
        assert_eq!(next_max(None, 12000 * MB, 4000 * MB, keep), Some(12000 * MB - STEP));
        // RAM comes back: the maximum goes up again, a step at a time
        assert_eq!(next_max(Some(10000 * MB), 10000 * MB, 6400 * MB, keep), Some(10256 * MB));
        assert_eq!(next_max(Some(8000 * MB), 10000 * MB, 6600 * MB, keep), Some(8000 * MB + STEP));
        // and more than a step to spare again: no maximum
        assert_eq!(next_max(Some(10000 * MB), 10000 * MB, 9000 * MB, keep), None);
        assert_eq!(next_max(Some(LEAST), LEAST, 16_384 * MB, keep), None);
        // never under the least
        assert_eq!(next_max(Some(LEAST), 4096 * MB, 1000 * MB, keep), Some(LEAST));
    }

    /// A number of MB too large for bytes is no setting (`XCL_RAM_MB`) or the default reserve
    /// (`XCL_RAM_FREE_MB`), and a reserve as large as can be does not overflow.
    #[test]
    fn oversized_megabyte_settings_do_not_overflow() {
        assert_eq!(setting_of(Some("17592186044416"), None), None);
        assert_eq!(setting_of(Some("auto"), Some("17592186044416")), Some(Setting::Soft(6144 * MB)));
        assert_eq!(setting_of(Some("auto-hard"), Some("17592186044416")), Some(Setting::Auto(6144 * MB)));
        let largest = (u64::MAX / MB) * MB;
        assert_eq!(next_max(None, LEAST, 0, largest), Some(LEAST));
        assert_eq!(next_max(Some(u64::MAX), u64::MAX, 0, 0), Some(u64::MAX));
    }

    /// Windows takes a hard maximum for this process's working set, and lifts it again.
    #[test]
    fn windows_takes_a_working_set_maximum_and_lifts_it() {
        assert!(set_max(Some(working_set() + 4096 * MB), true));
        assert!(set_max(None, true));
        assert!(set_max(Some(working_set() + 4096 * MB), false), "and a soft one");
        assert!(set_max(None, false));
    }
}

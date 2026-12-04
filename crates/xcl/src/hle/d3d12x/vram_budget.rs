//! The video memory governor (`XCL_VRAM_GOVERNOR=0`: off). XCL's own allocators do not read the
//! budget: past it the driver puts new heaps in system memory (non-local), and the commit charge
//! grows until the job's limit (or the system's, without one), where runs hang. A thread looks
//! once a second at the adapter's local video memory against its budget and at the process's
//! commit against its job's limit; at or over the budget, or within 2 GB of the limit, XCL trims
//! its own slack until it has not been for 10 s:
//! - no spare empty target-page pool is kept, and empty pools go at the next submit (`vram`);
//! - retired sparse pools go as soon as their fence has passed, not 2 s later (`sparse`);
//! - the upload caps are tightened and idle upload buffers go now (`texture_upload`);
//! - parked sparse tiles are unmapped now, and spare copy-back buffers go (`sparse`).
//!
//! It frees only memory that is empty and whose fence has passed, and it never refuses a tile (a
//! refused sparse or GPU-view tile reads zeros): streaming gets slower, nothing is lost.
//!
//! `XCL_VRAM_HARD_BUDGET` (on; `=0` off, as above): memory is short from 384 MB under the budget
//! (Windows demotes heaps to system memory past it, sampled ones first, and the GPU work using
//! them slows; a retail title was 2.7 GB over for most of a run), and also when the system's
//! available physical memory is under 1.5 GB (the commit gate counts the page file). While local
//! video memory is over that line (`over_budget`), each look also acts on live memory, in order,
//! each step only while those before freed less than the excess: idle pages only sampled textures
//! used go to the pools at once and withdrawn targets' after 2 s (`vram::sweep_pressed`), then the
//! two-pass buffers kept for reuse that no recording took again in half a second
//! (`bind::drain_free_for_pressure`). A line each pass while over (once a second at most) says
//! what each step let go, the net change of local video memory since the pass before (what the
//! steps freed less what the title and XCL made meanwhile: summed step bytes counted churn as
//! progress), the two-pass buffers made since, the parked sparse tiles unmapped and the pool
//! heaps reclaimed.
//!
//! `XCL_VRAM_GOVERNOR_LINE` (on; `=0` off): every 10 s, short or not, a line says local video
//! memory against the budget and the line, its owners with what each gained or lost in the 10 s
//! (`memory_report::video_owners`; the sparse tiles split by what gave them video memory,
//! `sparse::video_split`), and what was given back in the 10 s by source (`Gave`).
//!
//! `XCL_VRAM_HEADROOM_MB` (512; `=0` off): from that far under the line on, each second, what is
//! empty or idle goes before the line is reached (`headroom`): parked sparse tiles, empty pool and
//! small-texture heaps, idle pages of sampled textures, textures with no view.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::memory_report::Segment;

/// memory is short (`pressed`)
static PRESSURE: AtomicBool = AtomicBool::new(false);
/// empty target-page pools are to be reclaimed at the next submit (`vram::before_execute`)
static RECLAIM_NOW: AtomicBool = AtomicBool::new(false);
/// bytes of video memory given back while memory was short, since the last log line
static TRIMMED: AtomicU64 = AtomicU64::new(0);
/// bytes of system memory (upload and copy-back buffers) given back while memory was short, since the last line
static TRIMMED_NON_LOCAL: AtomicU64 = AtomicU64::new(0);
/// bytes of local video memory over the governor's line (`budget - early()`); 0: not over
static OVER: AtomicU64 = AtomicU64::new(0);
/// bytes the live-memory steps freed since the last log line: [idle pages, two-pass buffers,
/// textures with no view withdrawn, textures no bind read for long withdrawn]
static STEPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// bytes of video memory given back while memory was short, since the governor's last pass
/// (`TRIMMED` is since the 10 s line)
static PASS_TRIMMED: AtomicU64 = AtomicU64::new(0);
/// target-page pool heaps reclaimed while memory was short since the governor's last pass:
/// [heaps, bytes] (`note_reclaimed`)
static RECLAIMED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// what gave memory back since the governor's last 10 s line, by `Gave` (`note_gave`)
static GAVE: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// What gave video memory (`NonLocal`: system memory) back, for the governor's 10 s line: counted
/// where it happens, whether memory is short or not (`note_gave`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Gave {
    /// sparse pool heaps released (`sparse`, once all of their tiles cooled)
    SparsePools,
    /// empty target-page pool heaps released (`vram`)
    TargetPools,
    /// parked sparse tiles the governor unmapped (their heaps go as they empty: `SparsePools`)
    ParkedTiles,
    /// small-texture heaps no texture is on
    SmallTextures,
    /// idle target pages of sampled textures moved to cooling (their heaps go as they empty:
    /// `TargetPools`)
    IdlePages,
    /// textures with no view taken off the shared pages (`vram_evict`)
    Viewless,
    /// textures no bind read for long taken off the shared pages (`XCL_VRAM_COLD_EVICT=1`)
    Cold,
    /// upload and copy-back buffers: system memory
    NonLocal,
}

/// `Gave`'s words in the 10 s line, in its order
const GAVE_NAMES: [&str; 8] = [
    "sparse pool heaps",
    "target pool heaps",
    "parked sparse tiles unmapped",
    "small-texture heaps",
    "idle target pages to cooling",
    "textures with no view withdrawn",
    "cold textures withdrawn",
    "upload and copy-back buffers (system memory)",
];

/// `bytes` were given back by `what` (the governor's 10 s line).
pub(super) fn note_gave(what: Gave, bytes: u64) {
    if bytes > 0 {
        GAVE[what as usize].fetch_add(bytes, Ordering::Relaxed);
    }
}

/// commit left under the limit at which memory is short
const HEADROOM: u64 = 2 << 30;
/// the least time between two log lines while memory stays short
const LOG_EVERY: std::time::Duration = std::time::Duration::from_secs(10);
/// how long memory counts as short after it was last found short
const HOLD: std::time::Duration = std::time::Duration::from_secs(10);
/// with `hard_budget`: local video memory is short this far under its budget (`early`'s default)
const EARLY: u64 = 384 << 20;
/// with `hard_budget`: memory is short when the system's available physical memory is under this
const LOW_PHYSICAL: u64 = 1536 << 20;

/// `XCL_VRAM_LINE_MB` (384, `EARLY`): how far under the budget the governor's line is
/// (`line_of`). Everything that reads the line follows it: the steps while over, the early line
/// (`XCL_VRAM_HEADROOM_MB` further under), the two-pass placement, the async gate, the upload caps
/// and the GPU-view tiles' ages. A game title's world ran local video memory 1-58 MB over the
/// 384 MB line every second, the driver's creates taking 50-300 ms, until the device was removed;
/// a run with far less video memory in use did not end so. Read once.
fn early() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| {
        let b = super::texture_upload::env_mb("XCL_VRAM_LINE_MB", EARLY >> 20);
        crate::xlog_info!("D3D12.X: XCL_VRAM_LINE_MB={} - the video memory governor's line is that far under the budget", b >> 20);
        b
    })
}

/// `XCL_VRAM_LINE_HOLD` (off; `=1` on): local video memory counts as over the line
/// (`over_latched`) for `HOLD` after the governor last found it over, not only in the second it
/// was. Usage that sits at the line goes over and under it every second; new two-pass buffers then
/// went to video memory and to system memory in turns (`bind::system_placement_now`), committed
/// DEFAULT UAV buffers made right after a second of heap releases at the budget's edge – the kind
/// of create in flight at a removal. Read once.
fn line_hold() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_LINE_HOLD").is_ok_and(|v| v.trim() == "1");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_LINE_HOLD={} - {}",
            on as u8,
            if on { "local video memory counts as over the governor's line for 10 s after it last was: new two-pass buffers stay in system memory meanwhile" } else { "over the governor's line only in the seconds it is (as before)" }
        );
        on
    })
}

fn enabled() -> bool {
    std::env::var("XCL_VRAM_GOVERNOR").map_or(true, |v| v.trim() != "0")
}

/// `XCL_VRAM_HARD_BUDGET` (on; `=0` off): memory is short from `early` under the budget or with
/// under `LOW_PHYSICAL` of physical memory available, and the live-memory steps run while over
/// (see the module's words). Read once.
fn hard_budget() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_HARD_BUDGET").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_HARD_BUDGET={} - {}",
            on as u8,
            if on {
                format!("the video memory governor starts {} MB under the budget or under 1.5 GB of available physical memory, and frees idle pages and kept two-pass buffers while over", early() >> 20)
            } else {
                "the video memory governor starts at the budget and trims only empty slack, as before".to_string()
            }
        );
        on
    })
}

/// `XCL_VRAM_GOVERNOR_LINE` (on; `=0` off): the governor's line every 10 s on local video memory,
/// its owners and what was given back (see the module's words). Read once.
fn ten_s_line() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_GOVERNOR_LINE").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_GOVERNOR_LINE={} - {}",
            on as u8,
            if on { "every 10 s the video memory governor logs local video memory against the budget, its owners with their change, and what was given back by source" } else { "no 10 s video memory line" }
        );
        on
    })
}

/// `XCL_TWO_PASS_DRAIN_LAST` (on; `=0` off, as before): while over the line, the steps that give
/// back other idle memory (idle pages, textures with no view, cold textures) go before the drain
/// of the kept two-pass buffers, each counted against the excess, and the drain lets go only what
/// is left of it, oldest first, keeping the buffers handed back in the last
/// `XCL_TWO_PASS_KEEP_FRAMES` frames (`bind::drain_free_for_pressure`). In a9734e4e's world the
/// drain, second of the steps, let go 231-449 MB per 10 s that the recordings made again
/// (189-878 MB made): churn, not memory given back. Off: the drain is the second step and lets go
/// all kept buffers idle for two frames.
fn drain_last() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_TWO_PASS_DRAIN_LAST").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_TWO_PASS_DRAIN_LAST={} - {}",
            on as u8,
            if on {
                "over the line, idle pages and withdrawn textures count first; the two-pass drain lets go only what is left of the excess, and not the last frames' buffers"
            } else {
                "over the line, the two-pass drain lets go every kept buffer idle for two frames, second of the steps (as before)"
            }
        );
        on
    })
}

/// `XCL_VRAM_TEXTURES_LAST` (on; `=0` off: own19's order, `XCL_TWO_PASS_DRAIN_LAST`): while over
/// the line, XCL's own slack goes before any texture the title placed, in this order: the pool
/// compaction (`vram::compact_pressed`, its emptied heaps counted as freed), idle pages to cooling
/// (not counted as freed: they leave video memory only as a whole heap empties), the kept two-pass
/// buffers with what is left of the excess (oldest first, the last `XCL_TWO_PASS_KEEP_FRAMES`
/// frames' kept), and only then – with excess still left and nothing emptied by the compaction this
/// pass – textures no view names (`XCL_VRAM_WITHDRAW_VIEWLESS`), then cold ones
/// (`XCL_VRAM_COLD_EVICT=1`). own19 withdrew 4,688 textures with no view while 1,233 MB sat free in
/// XCL's own pools, and counted idle pages moved to cooling as freed. Read once.
fn textures_last() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VRAM_TEXTURES_LAST").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_TEXTURES_LAST={} - {}",
            on as u8,
            if on {
                "over the line: pool compaction, idle pages, kept two-pass buffers, and textures with no view only when that is not enough"
            } else {
                "over the line: the steps run in own19's order (XCL_TWO_PASS_DRAIN_LAST)"
            }
        );
        on
    })
}

/// `XCL_VRAM_TEXTURES_LAST`'s steps with `over` left after the compaction freed `compacted`:
/// `sweep` (not counted as freed), then `drain` with the excess as its budget, then `textures` in
/// order while excess is left, only when `compacted` is 0. Returns what each let go – [idle pages,
/// two-pass buffers, textures with no view, cold textures] as `Pass::steps` – and the drain's
/// budget.
fn run_steps_textures_last(over: u64, compacted: u64, sweep: &mut dyn FnMut() -> u64, drain: &mut dyn FnMut(u64) -> u64, textures: [&mut dyn FnMut() -> u64; 2]) -> ([u64; 4], u64) {
    let mut out = [0u64; 4];
    if over == 0 {
        return (out, 0);
    }
    out[0] = sweep();
    out[1] = drain(over);
    let left = over.saturating_sub(out[1]);
    if left > 0 && compacted == 0 {
        let [viewless, cold] = textures;
        let r = run_steps(left, [(true, viewless), (true, cold)]);
        out[2] = r[0];
        out[3] = r[1];
    }
    (out, over)
}

/// `XCL_VRAM_HEADROOM_MB` (512; `=0` off; with `XCL_VRAM_HARD_BUDGET` only): from this far under
/// the governor's line on (the early line), each second the governor gives back what is empty or
/// idle before the line is reached: the parked sparse tiles are unmapped and their empty pools
/// retired, empty target-page pool heaps go at the next submit, empty small-texture heaps go, and
/// while under the line the two live steps that free nothing the GPU uses run against the excess
/// over the early line (idle pages of sampled textures to cooling, textures with no view off the
/// shared pages). The upload caps, the GPU-view tiles' ages and the two-pass buffers kept are
/// left as they are until the line. Read once.
fn headroom() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let mb = *MB.get_or_init(|| {
        let mb = std::env::var("XCL_VRAM_HEADROOM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512);
        crate::xlog_info!(
            "D3D12.X: XCL_VRAM_HEADROOM_MB={mb} - {}",
            if mb == 0 {
                "the video memory governor gives nothing back before its line, as before".to_string()
            } else {
                format!("from {mb} MB under its line ({} MB under the budget) the video memory governor unmaps parked sparse tiles, gives back empty pool and small-texture heaps, and moves idle sampled pages and textures with no view off the shared pages", mb + (early() >> 20))
            }
        );
        mb
    });
    mb << 20
}

/// Bytes of local video memory over the early line (`headroom` under the governor's line); 0: not
/// over, no budget, or no headroom.
fn early_by(local: Option<Segment>, headroom: u64) -> u64 {
    if headroom == 0 {
        return 0;
    }
    local.filter(|s| s.budget > 0).map_or(0, |s| s.usage.saturating_sub(line_of(s.budget).saturating_sub(headroom)))
}

/// The early trims' line (`XCL_VRAM_HEADROOM_MB`), at most every 10 s while local video memory is
/// over the early line and under the line: what they gave back since the line before
/// (`gave`: [parked sparse tiles, small-texture heaps, idle pages, textures with no view]).
fn early_line(early_over: u64, local: Option<Segment>, headroom: u64, gave: &[u64; 4]) -> String {
    let mb = |b: u64| b >> 20;
    let (usage, budget) = local.map_or((0, 0), |s| (s.usage, s.budget));
    format!(
        "vram governor: early trims: local video memory {} of {} MB, {} MB over the early line {} MB under the budget (XCL_VRAM_HEADROOM_MB={}); since the last such line: parked sparse tiles unmapped {} MB, small-texture heaps {} MB, idle target pages to cooling {} MB, textures with no view withdrawn {} MB",
        mb(usage), mb(budget), mb(early_over), mb(headroom + early()), mb(headroom), mb(gave[0]), mb(gave[1]), mb(gave[2]), mb(gave[3])
    )
}

/// What the governor's 10 s line says (`tick_line`).
#[derive(Clone, Debug, Default)]
struct Tick {
    local: Option<Segment>,
    non_local: Option<Segment>,
    hard: bool,
    headroom: u64,
    /// the owners of local video memory now (`memory_report::video_owners`)
    owners: Vec<(&'static str, u64)>,
    /// local video memory and its owners at the line before
    was: Option<(u64, Vec<(&'static str, u64)>)>,
    /// given back in the 10 s, by `Gave`
    gave: [u64; 8],
    /// two-pass buffers' bytes made and let go in the 10 s
    two_pass: (u64, u64),
    /// bytes of GPU-view tiles that gave their video memory back for want of asks in the 10 s
    mirror_aged: u64,
    /// the sparse windows' words (`sparse::VideoSplit::text`)
    sparse: Option<String>,
    /// XCL's two-pass buffers in system memory (`XCL_TWO_PASS_L0`): non-local, not an owner of
    /// local video memory
    two_pass_system: u64,
}

/// The owners' "other": local video memory less the owners named (negative: counted twice).
fn other_of(usage: u64, owners: &[(&'static str, u64)]) -> i64 {
    usage as i64 - owners.iter().map(|&(_, b)| b as i64).sum::<i64>()
}

fn tick_line(t: &Tick) -> String {
    let mb = |b: u64| b >> 20;
    let smb = |b: i64| b / (1 << 20);
    let signed = |d: i64| if d >= 0 { format!("+{}", smb(d)) } else { smb(d).to_string() };
    let Some(local) = t.local.filter(|s| s.budget > 0) else {
        return "vram governor (10 s): local video memory not known".to_string();
    };
    let line = if t.hard { line_of(local.budget) } else { local.budget };
    let early = line.saturating_sub(t.headroom);
    let change = t.was.as_ref().map_or("not known".to_string(), |(u, _)| format!("{} MB", signed(local.usage as i64 - *u as i64)));
    let state = if local.usage >= line {
        format!("over the line by {} MB", mb(local.usage - line))
    } else if t.headroom > 0 && local.usage >= early {
        format!("early trims on, {} MB under the line", mb(line - local.usage))
    } else {
        format!("{} MB under the {}", mb(early - local.usage), if t.headroom > 0 { "early line" } else { "line" })
    };
    let was_of = |name: &str| t.was.as_ref().and_then(|(_, w)| w.iter().find(|(n, _)| *n == name).map(|&(_, b)| b));
    let mut changes: Vec<(&str, i64)> = Vec::new();
    let mut owners: Vec<String> = t
        .owners
        .iter()
        .map(|&(name, bytes)| match was_of(name) {
            Some(w) => {
                changes.push((name, bytes as i64 - w as i64));
                format!("{name} {} ({})", mb(bytes), signed(bytes as i64 - w as i64))
            }
            None => format!("{name} {}", mb(bytes)),
        })
        .collect();
    let other = other_of(local.usage, &t.owners);
    match &t.was {
        Some((u, w)) => {
            let d = other - other_of(*u, w);
            changes.push(("other", d));
            owners.push(format!("other {} ({})", smb(other), signed(d)));
        }
        None => owners.push(format!("other {}", smb(other))),
    }
    changes.sort_by_key(|&(_, d)| std::cmp::Reverse(d));
    let grew: Vec<String> = changes.iter().filter(|&&(_, d)| d >= 1 << 20).take(3).map(|&(n, d)| format!("{n} {}", signed(d))).collect();
    let gave: Vec<String> = GAVE_NAMES.iter().zip(t.gave).map(|(name, b)| format!("{name} {}", mb(b))).collect();
    let mut non_local = t.non_local.map_or("not known".to_string(), |s| format!("{} of {} MB", mb(s.usage), mb(s.budget)));
    if t.two_pass_system > 0 {
        non_local += &format!(" (of it two-pass buffers {} MB, XCL_TWO_PASS_L0)", mb(t.two_pass_system));
    }
    let mut out = format!(
        "vram governor (10 s): local video memory {} of {} MB ({change} in 10 s), line {} MB, early line {} MB (XCL_VRAM_HARD_BUDGET={}, XCL_VRAM_HEADROOM_MB={}): {state}; non-local {non_local}; owners MB (change in 10 s): {}; grew most: {}; given back in 10 s MB: {}, GPU-view tiles aged {}, two-pass buffers let go {} (made {})",
        mb(local.usage),
        mb(local.budget),
        mb(line),
        mb(early),
        t.hard as u8,
        mb(t.headroom),
        owners.join(", "),
        if grew.is_empty() { "nothing".to_string() } else { grew.join(", ") },
        gave.join(", "),
        mb(t.mirror_aged),
        mb(t.two_pass.1),
        mb(t.two_pass.0),
    );
    if let Some(sparse) = &t.sparse {
        out += "; ";
        out += sparse;
    }
    out
}

/// What the governor's 10 s residency line says (`residency_line`): the sampled textures' texels
/// on video memory, the textures withdrawn now and in the 10 s, what came back, the pool heaps
/// given back, and local video memory by owner.
#[derive(Clone, Debug, Default)]
struct ResidencyTick {
    texels: super::vram::TexelStats,
    /// withdrawn now by why, (textures, bytes): `placements::withdrawn_split`
    withdrawn_now: [(usize, usize); 3],
    /// since the start now, and at the line before
    totals: super::placements::WithdrawTotals,
    was: super::placements::WithdrawTotals,
    /// (back, average ms, most ms) in the 10 s (`placements::take_back_after`)
    back_after: (u64, u64, u64),
    /// target-page pool heaps given back since the start (heaps, bytes), now and at the line before
    reclaimed: (u64, u64),
    reclaimed_was: (u64, u64),
    /// `XCL_VRAM_POOL_COMPACT`'s since the start (`vram::compact_totals`), now and at the line before
    compact: [u64; 5],
    compact_was: [u64; 5],
    /// the compaction's vetoed passes and textures refused by reason (`vram::compact_veto_totals`),
    /// now and at the line before
    compact_veto: [u64; super::vram::COMPACT_VETO_LEN],
    compact_veto_was: [u64; super::vram::COMPACT_VETO_LEN],
    local: Option<Segment>,
    hard: bool,
    owners: Vec<(&'static str, u64)>,
    /// textures `XCL_RESTORE_FIRST` put first in the 10 s (`title_textures::restored_first`)
    restored_first: u64,
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        "-".to_string()
    } else {
        format!("{:.1}", part as f64 * 100.0 / whole as f64)
    }
}

fn residency_line(t: &ResidencyTick) -> String {
    let mb = |b: u64| b >> 20;
    let m = |texels: u64| texels / 1_000_000;
    let d = |now: u64, was: u64| now.saturating_sub(was);
    let (w, was) = (&t.totals, &t.was);
    let withdrawn: u64 = (0..4).map(|k| d(w.withdrawn[k], was.withdrawn[k])).sum();
    let returned: u64 = (0..4).map(|k| d(w.returned[k], was.returned[k])).sum();
    let now_n: usize = t.withdrawn_now.iter().map(|x| x.0).sum();
    let now_b: usize = t.withdrawn_now.iter().map(|x| x.1).sum();
    let (usage, budget, over) = t.local.filter(|s| s.budget > 0).map_or((0, 0, 0), |s| {
        let line = if t.hard { line_of(s.budget) } else { s.budget };
        (s.usage, s.budget, s.usage.saturating_sub(line))
    });
    let owners: Vec<String> = t.owners.iter().filter(|&&(_, b)| b >= 1 << 20).map(|&(n, b)| format!("{n} {}", mb(b))).collect();
    let refused: Vec<u64> = (1..t.compact_veto.len()).map(|k| d(t.compact_veto[k], t.compact_veto_was[k])).collect();
    format!(
        "vram residency (10 s): resident {}% of placed sampled texels ({}/{} M), SRV views cover {} M; withdrawn now {now_n} ({} MB) [title-unmapped targets {}, title-unmapped sampled {}, governor (no view/cold) {}]; in 10 s withdrawn +{withdrawn} [targets {}, sampled {}, no view {}, cold {}], returned +{returned} (map {}, use {}, view {}, upload {}; under 2 s {}; off the pages avg {} ms, most {} ms; went up first {}), used while withdrawn +{}; pool heaps given back +{} ({} MB); compaction (XCL_VRAM_POOL_COMPACT) passes +{}, moved {} MB, heaps emptied +{}, aborted +{}, no plan +{}, vetoed +{} (textures refused: {}); VRAM MB {} of {} (over the line {}): {}",
        percent(t.texels.resident_texels, t.texels.total_texels),
        m(t.texels.resident_texels),
        m(t.texels.total_texels),
        m(t.texels.srv_sampled_texels),
        mb(now_b as u64),
        t.withdrawn_now[0].0,
        t.withdrawn_now[1].0,
        t.withdrawn_now[2].0,
        d(w.withdrawn[0], was.withdrawn[0]),
        d(w.withdrawn[1], was.withdrawn[1]),
        d(w.withdrawn[2], was.withdrawn[2]),
        d(w.withdrawn[3], was.withdrawn[3]),
        d(w.returned[0], was.returned[0]),
        d(w.returned[1], was.returned[1]),
        d(w.returned[2], was.returned[2]),
        d(w.returned[3], was.returned[3]),
        d(w.returned[4], was.returned[4]),
        t.back_after.1,
        t.back_after.2,
        t.restored_first,
        d(w.used_while_withdrawn, was.used_while_withdrawn),
        d(t.reclaimed.0, t.reclaimed_was.0),
        mb(d(t.reclaimed.1, t.reclaimed_was.1)),
        d(t.compact[0], t.compact_was[0]),
        mb(d(t.compact[1], t.compact_was[1])),
        d(t.compact[2], t.compact_was[2]),
        d(t.compact[3], t.compact_was[3]),
        d(t.compact[4], t.compact_was[4]),
        d(t.compact_veto[0], t.compact_veto_was[0]),
        super::vram::veto_words(&refused),
        mb(usage),
        mb(budget),
        mb(over),
        if owners.is_empty() { "not known".to_string() } else { owners.join(", ") },
    )
}

/// Whether memory is short: XCL trims its slack (always false with `XCL_VRAM_GOVERNOR=0`).
pub(super) fn under_pressure() -> bool {
    PRESSURE.load(Ordering::Relaxed)
}

/// Whether empty target-page pools are to be reclaimed now (once per time memory was found short).
pub(super) fn take_reclaim_now() -> bool {
    RECLAIM_NOW.load(Ordering::Relaxed) && RECLAIM_NOW.swap(false, Ordering::Relaxed)
}

/// Empty target-page pools are to be reclaimed at the next submit (`vram::compact_pressed`, whose
/// heaps go once their tiles cooled).
pub(super) fn request_reclaim() {
    RECLAIM_NOW.store(true, Ordering::Relaxed);
}

/// `bytes` of video memory were given back while memory was short (for the log line).
pub(super) fn note_trimmed(bytes: u64) {
    if bytes > 0 {
        TRIMMED.fetch_add(bytes, Ordering::Relaxed);
        PASS_TRIMMED.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// `heaps` target-page pool heaps of `bytes` were reclaimed while memory was short (`vram`; also
/// counted in `note_trimmed`).
pub(super) fn note_reclaimed(heaps: u64, bytes: u64) {
    RECLAIMED[0].fetch_add(heaps, Ordering::Relaxed);
    RECLAIMED[1].fetch_add(bytes, Ordering::Relaxed);
}

/// The governor's line for one pass while over (`pass_line`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pass {
    over: u64,
    /// local video memory now less at the pass before (None: no pass before)
    net: Option<i64>,
    /// what each step let go: [idle pages, two-pass buffers, textures with no view withdrawn,
    /// textures no bind read for long withdrawn]
    steps: [u64; 4],
    /// two-pass buffers made since the pass before
    two_pass_made: u64,
    /// parked sparse tiles unmapped (they free video memory as their pools retire)
    sparse_tiles: u64,
    /// video memory given back since the pass before that was not a pool heap reclaimed nor a
    /// small-texture heap: sparse pools retired
    sparse_retired: u64,
    small_textures: u64,
    reclaimed: [u64; 2],
    /// with `XCL_TWO_PASS_DRAIN_LAST`: the excess left for the two-pass drain after the other steps
    drain_budget: Option<u64>,
    /// the pool heaps the compaction emptied (`vram::compact_pressed`, `XCL_VRAM_POOL_COMPACT`):
    /// they go back once their tiles cooled
    compacted: u64,
}

fn pass_line(p: &Pass) -> String {
    let mb = |b: u64| b >> 20;
    let net = p.net.map_or("not known".to_string(), |d| format!("{} MB", d / (1 << 20)));
    let drain = p.drain_budget.map_or(String::new(), |b| format!("; drained last, budget {} MB", mb(b)));
    format!(
        "vram governor: over {} MB (net change since last pass {net}); by step: pool heaps emptied by compaction {} MB, idle pages {} MB (to cooling), two-pass freed {} MB (created {} MB{drain}), viewless withdrawn {} MB, cold withdrawn {} MB; sparse parked tiles unmapped {} MB, sparse pools retired {} MB, small-texture heaps {} MB; pool heaps reclaimed {} ({} MB)",
        mb(p.over), mb(p.compacted), mb(p.steps[0]), mb(p.steps[1]), mb(p.two_pass_made), mb(p.steps[2]), mb(p.steps[3]), mb(p.sparse_tiles), mb(p.sparse_retired), mb(p.small_textures), p.reclaimed[0], mb(p.reclaimed[1])
    )
}

/// `bytes` of system memory (upload and copy-back buffers) were given back while memory was short.
fn note_trimmed_non_local(bytes: u64) {
    if bytes > 0 {
        TRIMMED_NON_LOCAL.fetch_add(bytes, Ordering::Relaxed);
        note_gave(Gave::NonLocal, bytes);
    }
}

/// Bytes of local video memory over the governor's line (`budget - early()`) at its last look; 0:
/// not over, not known, or `XCL_VRAM_HARD_BUDGET=0`.
pub(super) fn over_budget() -> u64 {
    OVER.load(Ordering::Relaxed)
}

/// `XCL_CREATE_SERIAL`: how XCL lets heap and committed or reserved resource creations into the
/// driver (`create_serial_now`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Serial {
    /// `=0`: as many at once as threads make them (as before)
    Off,
    /// the default: one at a time while memory is short or over the line (`over_latched`)
    Pressed,
    /// `=always`: one at a time always
    Always,
}

fn serial_mode() -> Serial {
    static MODE: std::sync::OnceLock<Serial> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("XCL_CREATE_SERIAL").as_deref().map(str::trim) {
            Ok("0") | Ok("off") => Serial::Off,
            Ok("always") | Ok("2") => Serial::Always,
            _ => Serial::Pressed,
        };
        crate::xlog_info!(
            "D3D12.X: XCL_CREATE_SERIAL={} - {}",
            match mode { Serial::Off => "0", Serial::Pressed => "1", Serial::Always => "always" },
            match mode {
                Serial::Off => "heap and resource creations go to the driver as they come (as before)",
                Serial::Pressed => "while video memory is short, heaps and committed and reserved resources are made one at a time (a wait over 250 ms goes on anyway)",
                Serial::Always => "heaps and committed and reserved resources are made one at a time (a wait over 250 ms goes on anyway)",
            }
        );
        mode
    })
}

/// the longest a creation waits for its turn (`CreateGate`); then it goes on anyway
const SERIAL_WAIT: std::time::Duration = std::time::Duration::from_millis(250);

/// Whether a creation through `method` waits for its turn now: a heap, or a committed or reserved
/// resource (each asks the driver for memory or for page tables), with `XCL_CREATE_SERIAL` on and,
/// by default, memory short or over the line. Placed resources (thousands of a title's textures)
/// take no memory of their own and are not held up.
pub(super) fn create_serial_now(method: &str) -> bool {
    let kind = method.starts_with("CreateHeap") || method.starts_with("CreateCommittedResource") || method.starts_with("CreateReservedResource");
    kind && match serial_mode() {
        Serial::Off => false,
        Serial::Always => true,
        Serial::Pressed => under_pressure() || over_latched(),
    }
}

/// One creation at a time into the driver. In a game title's world video memory sat at the
/// governor's line, the driver's creates took 50-300 ms, and two or three threads made committed
/// DEFAULT UAV buffers at once while other threads released heaps; the device was removed right
/// after one of them, with no hang and no page fault. The wait is bounded (`SERIAL_WAIT`): a
/// creation may come under a lock of XCL's (`PAGES`) that the turn's holder could need.
struct CreateGate {
    busy: std::sync::Mutex<bool>,
    freed: std::sync::Condvar,
}

/// Holds `CreateGate`'s turn until dropped.
pub(super) struct CreateTurn(&'static CreateGate);

impl Drop for CreateTurn {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.0.freed.notify_one();
    }
}

impl CreateGate {
    const fn new() -> Self {
        Self { busy: std::sync::Mutex::new(false), freed: std::sync::Condvar::new() }
    }

    /// The turn (None: not had within `wait`, the caller goes on without it), and how long it
    /// waited.
    fn enter(&'static self, wait: std::time::Duration) -> (Option<CreateTurn>, std::time::Duration) {
        let start = std::time::Instant::now();
        let busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let (mut busy, timeout) = self.freed.wait_timeout_while(busy, wait, |b| *b).unwrap_or_else(|e| e.into_inner());
        if timeout.timed_out() && *busy {
            return (None, start.elapsed());
        }
        *busy = true;
        (Some(CreateTurn(self)), start.elapsed())
    }
}

static CREATE_GATE: CreateGate = CreateGate::new();
/// creations that waited for their turn, ms waited, and creations that went on without it, since
/// the governor's last 10 s line
static SERIAL_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The creation turn for `create_serial_now`'s creations (None: went on without it after
/// `SERIAL_WAIT`). Counted for the governor's 10 s line.
pub(super) fn create_turn() -> Option<CreateTurn> {
    let (turn, waited) = CREATE_GATE.enter(SERIAL_WAIT);
    if waited >= std::time::Duration::from_millis(1) {
        SERIAL_STATS[0].fetch_add(1, Ordering::Relaxed);
        SERIAL_STATS[1].fetch_add(waited.as_millis() as u64, Ordering::Relaxed);
    }
    if turn.is_none() {
        SERIAL_STATS[2].fetch_add(1, Ordering::Relaxed);
    }
    turn
}

/// The line at a device removal: local and non-local video memory against their budgets (asked
/// now, not the governor's last look), the process's commit, and the governor's state then.
pub(super) fn removal_text() -> String {
    let (local, non_local) = super::memory_report::segments();
    removal_words(local, non_local, super::memory_report::process_commit(), over_budget(), under_pressure(), early())
}

fn removal_words(local: Option<Segment>, non_local: Option<Segment>, commit: Option<u64>, over: u64, short: bool, early: u64) -> String {
    let mb = |b: u64| b >> 20;
    let seg = |s: Option<Segment>| s.map_or("not known".to_string(), |s| format!("{} of {} MB", mb(s.usage), mb(s.budget)));
    format!(
        "video memory at the removal: local {}, non-local {}; process commit {}; governor line {} MB under the budget, {} MB over it at its last look, memory {}",
        seg(local),
        seg(non_local),
        commit.map_or("not known".to_string(), |c| format!("{} MB", mb(c))),
        mb(early),
        mb(over),
        if short { "short" } else { "not short" }
    )
}

/// when the governor last found local video memory over its line, in ms from `epoch_ms`'s start
/// (0: never)
static OVER_AT_MS: AtomicU64 = AtomicU64::new(0);

/// ms since the first call (1 at the least: 0 is "never").
fn epoch_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    (START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64).max(1)
}

/// Whether a line last found over at `over_at_ms` (0: never) still counts as over at `now_ms`.
fn latched(now_ms: u64, over_at_ms: u64, hold: std::time::Duration) -> bool {
    over_at_ms != 0 && now_ms.saturating_sub(over_at_ms) < hold.as_millis() as u64
}

/// `over_budget() > 0`, and with `XCL_VRAM_LINE_HOLD=1` also for `HOLD` after the governor last
/// found local video memory over its line: where a new two-pass buffer goes.
pub(super) fn over_latched() -> bool {
    over_budget() > 0 || line_hold() && latched(epoch_ms(), OVER_AT_MS.load(Ordering::Relaxed), HOLD)
}

/// Whether memory is short: local video memory at or over its budget, or `(commit, limit)` within
/// `HEADROOM` of the limit. What is not known does not count.
fn pressed(local: Option<Segment>, commit: Option<(u64, u64)>) -> bool {
    let over = local.is_some_and(|s| s.budget > 0 && s.usage >= s.budget);
    let near = commit.is_some_and(|(c, l)| l > 0 && l.saturating_sub(c) < HEADROOM);
    over || near
}

/// `pressed` with the line `early` under the budget (`hard_budget`), or the system's available
/// physical memory (`physical`, None: not known) under `LOW_PHYSICAL`.
fn pressed_hard(local: Option<Segment>, commit: Option<(u64, u64)>, physical: Option<u64>) -> bool {
    let early = local.map(|s| Segment { usage: s.usage, budget: line_of(s.budget) });
    pressed(early, commit) || physical.is_some_and(|p| p < LOW_PHYSICAL)
}

/// The governor's line for a budget of `budget`: `early` under it (`line_of_with`).
fn line_of(budget: u64) -> u64 {
    line_of_with(budget, early())
}

/// The line `early` under `budget` (a budget not over `early`: the budget itself).
fn line_of_with(budget: u64, early: u64) -> u64 {
    if budget > early { budget - early } else { budget }
}

/// Bytes of local video memory over the governor's line (`line_of`; 0: not over or not known).
fn over_by(local: Option<Segment>) -> u64 {
    local.filter(|s| s.budget > 0).map_or(0, |s| s.usage.saturating_sub(line_of(s.budget)))
}

/// Runs `steps` in order while what those before freed is under `over`: each returns the bytes it
/// let go, and counts them as freed against `over` only when its flag says they are (a heap given
/// back; not pages moved to the pools' cooling, which leave the video memory only once a whole
/// heap is empty). Returns what each let go (0: not run).
fn run_steps<const N: usize>(over: u64, steps: [(bool, &mut dyn FnMut() -> u64); N]) -> [u64; N] {
    let mut out = [0; N];
    let mut freed = 0u64;
    for (k, (frees, step)) in steps.into_iter().enumerate() {
        if freed >= over {
            break;
        }
        out[k] = step();
        if frees {
            freed = freed.saturating_add(out[k]);
        }
    }
    out
}

/// `run_steps` with `XCL_TWO_PASS_DRAIN_LAST`: `others` in order, each counted as freed against
/// `over`, while what those before let go is under it; then `drain` with what is left of `over`
/// as its budget (not run when nothing is left). Returns what each of `others` let go, what the
/// drain let go and its budget.
fn run_steps_drain_last<const N: usize>(over: u64, others: [&mut dyn FnMut() -> u64; N], drain: &mut dyn FnMut(u64) -> u64) -> ([u64; N], u64, u64) {
    let out = run_steps(over, others.map(|step| (true, step)));
    let left = over.saturating_sub(out.iter().fold(0u64, |a, &b| a.saturating_add(b)));
    let drained = if left > 0 { drain(left) } else { 0 };
    (out, drained, left)
}

/// Whether memory counts as short at `now`: it was found short (`pressed_now`, else at `last`) within
/// `HOLD`. A usage that stays at the budget goes a little over and under it from one look to the
/// next; without the hold the trims (and the log line) would go on and off every second.
fn held(pressed_now: bool, last: &mut Option<std::time::Instant>, now: std::time::Instant) -> bool {
    if pressed_now {
        *last = Some(now);
    }
    last.is_some_and(|at| now.saturating_duration_since(at) < HOLD)
}

/// The commit limit of a process in a job with `flags` and these limits: the lower of the
/// process's and the job's when set (None: neither is).
fn job_limit_of(flags: u32, process: u64, job: u64) -> Option<u64> {
    use windows_sys::Win32::System::JobObjects::{JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY};
    let p = (flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY != 0 && process > 0).then_some(process);
    let j = (flags & JOB_OBJECT_LIMIT_JOB_MEMORY != 0 && job > 0).then_some(job);
    match (p, j) {
        (Some(p), Some(j)) => Some(p.min(j)),
        (p, j) => p.or(j),
    }
}

/// The commit limit of the job this process is in (None: no job, or one without a limit).
fn job_limit() -> Option<u64> {
    use windows_sys::Win32::System::JobObjects::{JobObjectExtendedLimitInformation, QueryInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION};
    unsafe {
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        let size = std::mem::size_of_val(&info) as u32;
        // (no handle: the job this process is in)
        if QueryInformationJobObject(std::ptr::null_mut(), JobObjectExtendedLimitInformation, &mut info as *mut _ as *mut _, size, std::ptr::null_mut()) == 0 {
            return None;
        }
        job_limit_of(info.BasicLimitInformation.LimitFlags, info.ProcessMemoryLimit as u64, info.JobMemoryLimit as u64)
    }
}

/// (commit, limit, which limit): the process's commit against its job's limit, else the system's
/// commit against the system's limit.
fn commit_against_limit() -> Option<(u64, u64, &'static str)> {
    if let Some(limit) = job_limit() {
        return super::memory_report::process_commit().map(|c| (c, limit, "job"));
    }
    let (c, l) = crate::host::system_commit();
    (l > 0).then_some((c, l, "system"))
}

/// Start the governor's thread (not with `XCL_VRAM_GOVERNOR=0`).
pub fn start() {
    if !enabled() {
        return;
    }
    let hard = hard_budget();
    let line_on = ten_s_line();
    // (`XCL_VRAM_HEADROOM_MB`: only with the hard budget's line)
    let headroom = if hard { headroom() } else { 0 };
    let drain_last = drain_last();
    let textures_last = textures_last();
    let _ = std::thread::Builder::new().name("xcl-vram-governor".into()).spawn(move || {
        let mut logged: Option<std::time::Instant> = None;
        // (the 10 s line's last: when, local video memory and its owners, the two-pass buffers
        // made and alive, the GPU-view tiles aged so far)
        let mut ticked: Option<std::time::Instant> = None;
        let mut tick_was: Option<(u64, Vec<(&'static str, u64)>)> = None;
        let mut tick_two_pass = (super::bind::two_pass_made_bytes(), super::bind::two_pass_bytes().0);
        let mut tick_aged = 0u64;
        // (the residency line's totals at the line before)
        let mut res_was = (super::placements::withdraw_totals(), super::vram::reclaim_totals(), super::vram::compact_totals(), super::vram::compact_veto_totals());
        let mut first_was = super::title_textures::restored_first();
        // (the early trims' last line, and what they gave back since: [parked sparse tiles,
        // small-texture heaps, idle pages, textures with no view])
        let mut early_logged: Option<std::time::Instant> = None;
        let mut early_gave = [0u64; 4];
        let mut last_short: Option<std::time::Instant> = None;
        // (local video memory and the two-pass buffers made at the pass before)
        let mut last_usage: Option<u64> = None;
        let mut last_made = super::bind::two_pass_made_bytes();
        // (the census of the textures on the target pages, every 10 s: `vram_evict`)
        let mut evict = super::vram_evict::Governor::default();
        let (mut tick, mut presents) = (std::time::Instant::now(), super::present::presents());
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            // (the frames shown since the last look: kept two-pass buffers stay two of them)
            let (was_tick, was_presents) = (tick, presents);
            (tick, presents) = (std::time::Instant::now(), super::present::presents());
            let frame_idle = super::bind::pressed_free_idle(presents.saturating_sub(was_presents), tick.saturating_duration_since(was_tick));
            let (local, non_local) = super::memory_report::segments();
            let commit = commit_against_limit();
            let physical = Some(crate::ram_budget::available()).filter(|&p| hard && p > 0);
            let pressed_now = if hard { pressed_hard(local, commit.map(|(c, l, _)| (c, l)), physical) } else { pressed(local, commit.map(|(c, l, _)| (c, l))) };
            let short = held(pressed_now, &mut last_short, std::time::Instant::now());
            let over = if hard { over_by(local) } else { 0 };
            OVER.store(over, Ordering::Relaxed);
            if over > 0 {
                OVER_AT_MS.store(epoch_ms(), Ordering::Relaxed);
            }
            let was = PRESSURE.swap(short, Ordering::Relaxed);
            let (mut sparse_tiles, mut small_textures) = (0, 0);
            if short {
                RECLAIM_NOW.store(true, Ordering::Relaxed);
                note_trimmed_non_local(super::texture_upload::trim_free());
                note_trimmed_non_local(super::title_textures::reclaim_finished_uploads());
                // (parked sparse tiles and spare copy-back buffers; 0 with XCL_SPARSE_PRESSURE_RELEASE=0:
                // the buffers are host memory, and the tiles' heaps are counted as they retire)
                let released = super::sparse::release_under_pressure();
                sparse_tiles = released.tiles;
                let (local, non_local) = released.trimmed();
                note_trimmed(local);
                note_trimmed_non_local(non_local);
                // (small-texture heaps no texture is on: `XCL_SMALL_TEXTURES_RECLAIM`)
                small_textures = super::small_tex::release_empty();
                note_trimmed(small_textures);
            }
            // (`XCL_VRAM_HEADROOM_MB`: from the early line on, what is empty goes before the line;
            // what the trims while short do besides – the upload caps, the GPU-view tiles' ages,
            // the idle upload buffers, no spare pool kept – waits for the line)
            let early_over = early_by(local, headroom);
            if !short && early_over > 0 {
                RECLAIM_NOW.store(true, Ordering::Relaxed);
                let released = super::sparse::release_under_pressure();
                sparse_tiles = released.tiles;
                note_gave(Gave::NonLocal, released.copy_back);
                small_textures = super::small_tex::release_empty();
                early_gave[0] += sparse_tiles;
                early_gave[1] += small_textures;
            }
            note_gave(Gave::ParkedTiles, sparse_tiles);
            note_gave(Gave::SmallTextures, small_textures);
            // (`PAGES` a chunk at a time, then `TEXTURES` and the view names each alone)
            if super::console_heap::use_stamps() || super::placements::withdraw_viewless() {
                evict.pass(presents as u32, tick);
            }
            let usage_now = local.map(|s| s.usage);
            let made_now = super::bind::two_pass_made_bytes();
            let trimmed_pass = PASS_TRIMMED.swap(0, Ordering::Relaxed);
            let reclaimed: [u64; 2] = std::array::from_fn(|k| RECLAIMED[k].swap(0, Ordering::Relaxed));
            if over > 0 {
                // (each takes its own lock alone, on this thread: `PAGES`, then `FREE_RES`)
                // (idle pages go to cooling, which frees no video memory until a heap empties: the
                // kept two-pass buffers are looked at too)
                // (then textures with no view off the shared pages: their pages go to cooling, as
                // idle ones, once the queues are past the work before: `vram_evict`)
                // (two steps share the governor's state, one after the other)
                // (`XCL_VRAM_POOL_COMPACT`: XCL's own free pool space first – the thin pool heaps
                // emptied into the fuller ones go back – before anything the title uses; `PAGES`,
                // then `TEXTURES` alone, then `PAGES`)
                let compacted = super::vram::compact_pressed();
                let left = over.saturating_sub(compacted);
                let shared = std::cell::RefCell::new(&mut evict);
                let mut drain_budget = None;
                let freed = if textures_last {
                    // (`XCL_VRAM_TEXTURES_LAST`: XCL's own slack first, textures last and only when
                    // the compaction gave nothing back)
                    let (out, budget) = run_steps_textures_last(
                        left,
                        compacted,
                        &mut || super::vram::sweep_pressed(),
                        &mut |budget| super::bind::drain_free_for_pressure(frame_idle, Some(budget)),
                        [
                            &mut || shared.borrow_mut().withdraw_viewless(),
                            // (`XCL_VRAM_COLD_EVICT=1` only: textures with views no bind read for long)
                            &mut || shared.borrow_mut().withdraw_cold(presents as u32, tick),
                        ],
                    );
                    drain_budget = Some(budget);
                    out
                } else if drain_last {
                    // (`XCL_TWO_PASS_DRAIN_LAST`: the other idle memory first, the two-pass
                    // buffers last and only for what is left of the excess)
                    let (others, drained, budget) = run_steps_drain_last(
                        left,
                        [
                            &mut || super::vram::sweep_pressed(),
                            &mut || shared.borrow_mut().withdraw_viewless(),
                            // (`XCL_VRAM_COLD_EVICT=1` only: textures with views no bind read for long)
                            &mut || shared.borrow_mut().withdraw_cold(presents as u32, tick),
                        ],
                        &mut |budget| super::bind::drain_free_for_pressure(frame_idle, Some(budget)),
                    );
                    drain_budget = Some(budget);
                    [others[0], drained, others[1], others[2]]
                } else {
                    run_steps(left, [
                        (false, &mut || super::vram::sweep_pressed()),
                        (true, &mut || super::bind::drain_free_for_pressure(frame_idle, None)),
                        (false, &mut || shared.borrow_mut().withdraw_viewless()),
                        // (`XCL_VRAM_COLD_EVICT=1` only: textures with views no bind read for long)
                        (false, &mut || shared.borrow_mut().withdraw_cold(presents as u32, tick)),
                    ])
                };
                for (k, &bytes) in freed.iter().enumerate() {
                    STEPPED[k].fetch_add(bytes, Ordering::Relaxed);
                }
                note_gave(Gave::IdlePages, freed[0]);
                note_gave(Gave::Viewless, freed[2]);
                note_gave(Gave::Cold, freed[3]);
                let pass = Pass {
                    over,
                    net: usage_now.zip(last_usage).map(|(now, was)| now as i64 - was as i64),
                    steps: freed,
                    two_pass_made: made_now.saturating_sub(last_made),
                    sparse_tiles,
                    sparse_retired: trimmed_pass.saturating_sub(reclaimed[1]).saturating_sub(small_textures),
                    small_textures,
                    reclaimed,
                    drain_budget,
                    compacted,
                };
                crate::xlog_info!("{}", pass_line(&pass));
            } else if early_over > 0 {
                // (under the line, over the early one: the steps that free nothing the GPU uses,
                // against the excess over the early line; `PAGES` then the registry, each alone,
                // on this thread. Withdrawn targets' idle pages keep their 10 s, and the two-pass
                // buffers kept stay until the line: the recordings would make them again)
                let freed = run_steps(early_over, [
                    (false, &mut || super::vram::sweep_early()),
                    (false, &mut || evict.withdraw_viewless()),
                ]);
                note_gave(Gave::IdlePages, freed[0]);
                note_gave(Gave::Viewless, freed[1]);
                early_gave[2] += freed[0];
                early_gave[3] += freed[1];
            }
            if early_over > 0 && over == 0 && early_logged.is_none_or(|at| at.elapsed() >= LOG_EVERY) {
                early_logged = Some(std::time::Instant::now());
                crate::xlog_info!("{}", early_line(early_over, local, headroom, &std::mem::take(&mut early_gave)));
            }
            last_usage = usage_now;
            last_made = made_now;
            // (`XCL_VRAM_GOVERNOR_LINE`: every 10 s, short or not; each owner with its own lock,
            // one after another, on this thread)
            if line_on && ticked.is_none_or(|at| at.elapsed() >= LOG_EVERY) {
                ticked = Some(std::time::Instant::now());
                let split = super::sparse::video_split();
                let owners = super::memory_report::video_owners(split.as_ref());
                let two_pass = (super::bind::two_pass_made_bytes(), super::bind::two_pass_bytes().0);
                let made = two_pass.0.saturating_sub(tick_two_pass.0);
                // (let go: made less what more is alive)
                let let_go = (made as i64 - (two_pass.1 as i64 - tick_two_pass.1 as i64)).max(0) as u64;
                let aged = split.map_or(tick_aged, |v| v.mirror_aged);
                let t = Tick {
                    local,
                    non_local,
                    hard,
                    headroom,
                    owners: owners.clone(),
                    was: tick_was.take(),
                    gave: std::array::from_fn(|k| GAVE[k].swap(0, Ordering::Relaxed)),
                    two_pass: (made, let_go),
                    mirror_aged: super::sparse::VideoSplit::bytes(aged.saturating_sub(tick_aged)),
                    sparse: split.map(|v| v.text()),
                    two_pass_system: super::bind::two_pass_bytes_by_place()[1].0,
                };
                crate::xlog_info!("{}", tick_line(&t));
                // (texture residency, what was withdrawn and came back, the pool heaps given back:
                // the registry alone, then atomics)
                let r = ResidencyTick {
                    texels: super::vram::texel_stats(),
                    withdrawn_now: super::placements::withdrawn_split(),
                    totals: super::placements::withdraw_totals(),
                    was: res_was.0,
                    back_after: super::placements::take_back_after(),
                    reclaimed: super::vram::reclaim_totals(),
                    reclaimed_was: res_was.1,
                    compact: super::vram::compact_totals(),
                    compact_was: res_was.2,
                    compact_veto: super::vram::compact_veto_totals(),
                    compact_veto_was: res_was.3,
                    local,
                    hard,
                    owners: owners.clone(),
                    restored_first: super::title_textures::restored_first().saturating_sub(first_was),
                };
                first_was += r.restored_first;
                crate::xlog_info!("{}", residency_line(&r));
                res_was = (r.totals, r.reclaimed, r.compact, r.compact_veto);
                // (what keeps the target pages' pool heaps: one `PAGES` lock, alone)
                crate::xlog_info!("vram governor (10 s): {}", super::vram::pool_hold_text());
                // (`XCL_HEAP_RELEASE_GATE`: atomics of the last reclaim look)
                if let Some(l) = super::vram::release_gate_line() {
                    crate::xlog_info!("vram governor (10 s): {l}");
                }
                // (the two-pass buffers' own: made by kind, let go by why, where the alive ones are)
                crate::xlog_info!("{}", super::bind::churn_line());
                // (`XCL_CREATE_SERIAL`: creations that waited for their turn in the 10 s)
                let serial: [u64; 3] = std::array::from_fn(|k| SERIAL_STATS[k].swap(0, Ordering::Relaxed));
                if serial != [0; 3] {
                    crate::xlog_info!("vram governor (10 s): creations made one at a time: {} waited for their turn ({} ms in all), {} went on after {} ms without it", serial[0], serial[1], serial[2], SERIAL_WAIT.as_millis());
                }
                // (`XCL_SPARSE_TEXTURE_SPARE=1` only)
                if let Some(l) = super::sparse::spare_line() {
                    crate::xlog_info!("vram governor (10 s): {l}");
                }
                // (counts that may explain "other", `XCL_VRAM_ATTRIBUTION`)
                if let Some(line) = super::memory_report::suspects_line() {
                    crate::xlog_info!("{line}");
                }
                // (the GPU-owned textures: aliasing kept, extra tiles, arenas over the same addresses)
                crate::xlog_info!("{}", super::vram::targets_line(super::real::device_raw() as usize));
                tick_was = local.map(|s| (s.usage, owners));
                (tick_two_pass, tick_aged) = (two_pass, aged);
            }
            let due = logged.is_none_or(|at| at.elapsed() >= LOG_EVERY);
            if !(short && (!was || due) || was && !short) {
                continue;
            }
            logged = Some(std::time::Instant::now());
            let trimmed = TRIMMED.swap(0, Ordering::Relaxed);
            let trimmed_non_local = TRIMMED_NON_LOCAL.swap(0, Ordering::Relaxed);
            let stepped: [u64; 4] = std::array::from_fn(|k| STEPPED[k].swap(0, Ordering::Relaxed));
            let (usage, budget) = local.map_or((0, 0), |s| (s.usage >> 20, s.budget >> 20));
            let (nl_usage, nl_budget) = non_local.map_or((0, 0), |s| (s.usage >> 20, s.budget >> 20));
            let (c, l, of) = commit.map_or((0, 0, "no"), |(c, l, of)| (c >> 20, l >> 20, of));
            let physical = physical.map_or("not looked at".to_string(), |p| format!("{} MB", p >> 20));
            let state = match (was, short) {
                (false, true) => "memory is short, trimming XCL's slack",
                (true, true) => "memory is still short",
                _ => "memory is no longer short",
            };
            // (one short `PAGES` lock, at most once every `LOG_EVERY`, on this thread)
            let (pages, pools, free, cooling) = super::vram::page_pool_bytes();
            // (the registry alone, after `PAGES`)
            let (withdrawn, withdrawn_bytes) = super::placements::withdrawn_now();
            crate::xlog_info!(
                "vram governor: {state}: local video memory {usage} of {budget} MB ({} MB over the line {} MB under the budget, XCL_VRAM_HARD_BUDGET={}), non-local {nl_usage} of {nl_budget} MB, commit {c} of {l} MB ({of} limit), physical memory available {physical}; trimmed {} MB of video memory (spare pools, fenced sparse pools) and {} MB of upload and copy-back buffers; while over {} MB of idle pages moved to cooling (freed as their heaps empty), {} MB of kept two-pass buffers freed; target pages {} MB in pools {} MB (free {}, cooling {}); {withdrawn} textures over unmapped title pages off the shared pages ({} MB)",
                over >> 20, if hard { early() >> 20 } else { 0 }, hard as u8, trimmed >> 20, trimmed_non_local >> 20, stepped[0] >> 20, stepped[1] >> 20,
                pages >> 20, pools >> 20, free >> 20, cooling >> 20, withdrawn_bytes >> 20
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_is_short_at_the_budget_or_near_the_commit_limit() {
        let gb = 1u64 << 30;
        let seg = |usage, budget| Some(Segment { usage, budget });
        assert!(!pressed(None, None), "nothing known: not short");
        assert!(!pressed(seg(7 * gb, 8 * gb), Some((20 * gb, 30 * gb))));
        assert!(pressed(seg(8 * gb, 8 * gb), Some((20 * gb, 30 * gb))), "at the budget");
        assert!(pressed(seg(7 * gb, 8 * gb), Some((29 * gb, 30 * gb))), "within 2 GB of the limit");
        assert!(pressed(None, Some((31 * gb, 30 * gb))), "past the limit");
        assert!(!pressed(seg(7 * gb, 0), Some((1, 0))), "no budget or limit: not short");
    }

    #[test]
    fn with_the_hard_budget_memory_is_short_384_mb_early_or_low_on_physical_memory() {
        let mb = 1u64 << 20;
        let gb = 1u64 << 30;
        let seg = |usage, budget| Some(Segment { usage, budget });
        let commit = Some((20 * gb, 30 * gb));
        assert!(!pressed_hard(seg(7 * gb - 385 * mb, 7 * gb), commit, Some(8 * gb)));
        assert!(pressed_hard(seg(7 * gb - 384 * mb, 7 * gb), commit, Some(8 * gb)), "at the line");
        assert!(!pressed(seg(7 * gb - 384 * mb, 7 * gb), commit), "not short at the line without it");
        assert!(pressed_hard(seg(gb, 7 * gb), commit, Some(1535 * mb)), "under 1.5 GB of physical memory");
        assert!(!pressed_hard(seg(gb, 7 * gb), commit, Some(1536 * mb)));
        assert!(!pressed_hard(seg(gb, 7 * gb), commit, None), "physical memory not known: not short");
        assert!(pressed_hard(seg(gb, 7 * gb), Some((29 * gb, 30 * gb)), None), "near the commit limit still counts");
        assert!(!pressed_hard(seg(gb, 0), None, None), "no budget: not short");
        assert!(pressed_hard(seg(300 * mb, 300 * mb), None, None), "a budget under the margin: at the budget");
    }

    #[test]
    fn the_line_moves_with_its_margin_and_a_latched_over_holds_10_s() {
        let mb = 1u64 << 20;
        assert_eq!(line_of_with(7_088 * mb, EARLY), 6_704 * mb, "the default: 384 MB under");
        assert_eq!(line_of_with(7_088 * mb, 1_024 * mb), 6_064 * mb, "XCL_VRAM_LINE_MB=1024");
        assert_eq!(line_of_with(900 * mb, 1_024 * mb), 900 * mb, "a budget under the margin: the budget");
        assert!(!latched(5_000, 0, HOLD), "never over");
        assert!(latched(5_000, 5_000, HOLD) && latched(14_999, 5_000, HOLD));
        assert!(!latched(15_000, 5_000, HOLD), "10 s after the last time over");
        assert!(latched(4_000, 5_000, HOLD), "a look from before the store still counts");
    }

    #[test]
    fn the_removal_line_says_both_segments_the_commit_and_the_governor() {
        let mb = 1u64 << 20;
        let local = Some(Segment { usage: 6_493 * mb, budget: 7_088 * mb });
        assert_eq!(
            removal_words(local, None, Some(14_000 * mb), 0, true, EARLY),
            "video memory at the removal: local 6493 of 7088 MB, non-local not known; process commit 14000 MB; governor line 384 MB under the budget, 0 MB over it at its last look, memory short"
        );
    }

    #[test]
    fn creations_take_turns_and_a_long_wait_goes_on_without_one() {
        static GATE: CreateGate = CreateGate::new();
        let wait = std::time::Duration::from_millis(50);
        let (first, _) = GATE.enter(wait);
        assert!(first.is_some(), "a free gate: the turn at once");
        let (second, waited) = GATE.enter(wait);
        assert!(second.is_none() && waited >= wait, "held: goes on without it after the wait");
        let t = std::thread::spawn(move || GATE.enter(std::time::Duration::from_secs(10)).0.is_some());
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(first);
        assert!(t.join().unwrap(), "a turn let go wakes the next");
        assert!(GATE.enter(wait).0.is_some(), "and is free again after it");
        assert!(!create_serial_now("CreatePlacedResource") && !create_serial_now("CreateCommandList"));
    }

    #[test]
    fn the_excess_is_measured_from_the_line() {
        let mb = 1u64 << 20;
        let seg = |usage, budget| Some(Segment { usage, budget });
        assert_eq!(over_by(seg(9_800 * mb, 7_100 * mb)), (9_800 - 7_100 + 384) * mb, "own10's end: 3 GB over the line");
        assert_eq!(over_by(seg(6_716 * mb, 7_100 * mb)), 0, "at the line");
        assert_eq!(over_by(seg(6_717 * mb, 7_100 * mb)), mb);
        assert_eq!(over_by(seg(5_000 * mb, 0)), 0, "no budget");
        assert_eq!(over_by(None), 0);
    }

    #[test]
    fn live_steps_run_in_order_until_the_excess_is_freed() {
        let (mut a, mut b) = (|| 7, || 9);
        assert_eq!(run_steps(0, [(true, &mut a), (true, &mut b)]), [0, 0], "not over: nothing runs");
        let mut second_ran = false;
        let (mut c, mut d) = (|| 100, || { second_ran = true; 50 });
        assert_eq!(run_steps(80, [(true, &mut c), (true, &mut d)]), [100, 0], "the first freed enough");
        assert!(!second_ran);
        let (mut e, mut f) = (|| 30, || 50);
        assert_eq!(run_steps(80, [(true, &mut e), (true, &mut f)]), [30, 50], "the second runs for the rest");
        let (mut g, mut h) = (|| 100, || 50);
        assert_eq!(run_steps(80, [(false, &mut g), (true, &mut h)]), [100, 50], "pages to cooling free nothing yet: the next runs");
    }

    #[test]
    fn five_steps_run_in_order_and_steps_that_free_nothing_yet_do_not_stop_them() {
        let mut ran = Vec::new();
        {
            let log = std::cell::RefCell::new(&mut ran);
            let (mut a, mut b, mut c, mut d, mut e) = (
                || { log.borrow_mut().push(0); 500 },
                || { log.borrow_mut().push(1); 10 },
                || { log.borrow_mut().push(2); 400 },
                || { log.borrow_mut().push(3); 300 },
                || { log.borrow_mut().push(4); 7 },
            );
            let out = run_steps(100, [(false, &mut a), (true, &mut b), (false, &mut c), (false, &mut d), (false, &mut e)]);
            assert_eq!(out, [500, 10, 400, 300, 7], "only 10 counted as freed: all five run");
        }
        assert_eq!(ran, [0, 1, 2, 3, 4], "in order");
        let (mut a, mut b, mut c, mut d, mut e) = (|| 1, || 100, || 2, || 3, || 4);
        assert_eq!(run_steps(100, [(false, &mut a), (true, &mut b), (false, &mut c), (false, &mut d), (false, &mut e)]), [1, 100, 0, 0, 0], "the two-pass buffers freed the excess");
    }

    #[test]
    fn with_the_drain_last_the_other_steps_count_first_and_the_drain_gets_what_is_left() {
        let mut drained_with = Vec::new();
        {
            let (mut a, mut b, mut c) = (|| 30, || 20, || 0);
            let mut d = |budget: u64| {
                drained_with.push(budget);
                budget.min(500)
            };
            assert_eq!(run_steps_drain_last(100, [&mut a, &mut b, &mut c], &mut d), ([30, 20, 0], 50, 50));
            let (mut a, mut b, mut c) = (|| 80, || 30, || 5);
            assert_eq!(run_steps_drain_last(100, [&mut a, &mut b, &mut c], &mut d), ([80, 30, 0], 0, 0), "the others gave enough: no drain, the last not run");
            let (mut a, mut b, mut c) = (|| 1, || 2, || 3);
            assert_eq!(run_steps_drain_last(0, [&mut a, &mut b, &mut c], &mut d), ([0, 0, 0], 0, 0), "not over: nothing runs");
        }
        assert_eq!(drained_with, [50]);
    }

    #[test]
    fn the_pass_line_says_the_net_change_and_what_was_made_again() {
        let mb = 1u64 << 20;
        let p = Pass { over: 3_000 * mb, net: Some(-(120 * mb as i64)), steps: [6 * mb, 200 * mb, 0, 8 * mb], two_pass_made: 180 * mb, sparse_tiles: 64 * mb, sparse_retired: 32 * mb, small_textures: 4 * mb, reclaimed: [2, 32 * mb], drain_budget: None, compacted: 48 * mb };
        let line = pass_line(&p);
        assert!(line.contains("by step: pool heaps emptied by compaction 48 MB, idle pages 6 MB"), "{line}");
        assert!(line.starts_with("vram governor: over 3000 MB (net change since last pass -120 MB)"), "{line}");
        assert!(line.contains("two-pass freed 200 MB (created 180 MB)"), "{line}");
        assert!(line.contains("pool heaps reclaimed 2 (32 MB)"), "{line}");
        assert!(line.contains("viewless withdrawn 0 MB, cold withdrawn 8 MB"), "{line}");
        assert!(pass_line(&Pass::default()).contains("net change since last pass not known"));
        let line = pass_line(&Pass { drain_budget: Some(1_100 * mb), ..p });
        assert!(line.contains("two-pass freed 200 MB (created 180 MB; drained last, budget 1100 MB)"), "{line}");
    }

    #[test]
    fn memory_stays_short_for_the_hold_after_it_was_last_found_short() {
        let t0 = std::time::Instant::now();
        let s = std::time::Duration::from_secs;
        let mut last = None;
        assert!(!held(false, &mut last, t0), "never found short");
        assert!(held(true, &mut last, t0));
        assert!(held(false, &mut last, t0 + s(5)), "under the budget for a moment: still short");
        assert!(held(true, &mut last, t0 + s(8)));
        assert!(held(false, &mut last, t0 + s(17)));
        assert!(!held(false, &mut last, t0 + s(18)), "10 s since it was last found short");
    }

    #[test]
    fn the_lower_job_limit_counts() {
        use windows_sys::Win32::System::JobObjects::{JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY};
        let gb = 1u64 << 30;
        assert_eq!(job_limit_of(0, 8 * gb, 30 * gb), None, "limits not set are not limits");
        assert_eq!(job_limit_of(JOB_OBJECT_LIMIT_PROCESS_MEMORY, 8 * gb, 30 * gb), Some(8 * gb));
        assert_eq!(job_limit_of(JOB_OBJECT_LIMIT_JOB_MEMORY, 8 * gb, 30 * gb), Some(30 * gb));
        assert_eq!(job_limit_of(JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY, 40 * gb, 30 * gb), Some(30 * gb));
        assert_eq!(job_limit_of(JOB_OBJECT_LIMIT_JOB_MEMORY, 0, 0), None);
    }

    #[test]
    fn the_10_s_line_says_owners_with_their_change_and_what_was_given_back() {
        let mb = 1u64 << 20;
        let local = Some(Segment { usage: 7_432 * mb, budget: 7_037 * mb });
        let t = Tick {
            local,
            non_local: Some(Segment { usage: 1_267 * mb, budget: 16_000 * mb }),
            hard: true,
            headroom: 0,
            owners: vec![("target pages", 3_000 * mb), ("sparse own tiles", 2_000 * mb), ("two-pass buffers kept", 100 * mb)],
            was: Some((6_000 * mb, vec![("target pages", 2_500 * mb), ("sparse own tiles", 1_900 * mb), ("two-pass buffers kept", 150 * mb)])),
            gave: [64 * mb, 32 * mb, 0, 0, 4 * mb, 0, 0, 16 * mb],
            two_pass: (300 * mb, 350 * mb),
            mirror_aged: 12 * mb,
            sparse: Some("sparse: own tiles 2000 MB".to_string()),
            two_pass_system: 0,
        };
        let line = tick_line(&t);
        assert!(line.starts_with("vram governor (10 s): local video memory 7432 of 7037 MB (+1432 MB in 10 s), line 6653 MB, early line 6653 MB (XCL_VRAM_HARD_BUDGET=1, XCL_VRAM_HEADROOM_MB=0): over the line by 779 MB; non-local 1267 of 16000 MB;"), "{line}");
        assert!(line.contains("owners MB (change in 10 s): target pages 3000 (+500), sparse own tiles 2000 (+100), two-pass buffers kept 100 (-50), other 2332 (+882)"), "{line}");
        assert!(line.contains("grew most: other +882, target pages +500, sparse own tiles +100;"), "{line}");
        assert!(line.contains("given back in 10 s MB: sparse pool heaps 64, target pool heaps 32, parked sparse tiles unmapped 0, small-texture heaps 0, idle target pages to cooling 4, textures with no view withdrawn 0, cold textures withdrawn 0, upload and copy-back buffers (system memory) 16, GPU-view tiles aged 12, two-pass buffers let go 350 (made 300); sparse: own tiles 2000 MB"), "{line}");
        let first = tick_line(&Tick { was: None, sparse: None, ..t.clone() });
        assert!(first.contains("(not known in 10 s)") && first.contains("target pages 3000, sparse own tiles 2000") && first.contains("grew most: nothing"), "{first}");
        let early = tick_line(&Tick { local: Some(Segment { usage: 6_400 * mb, budget: 7_037 * mb }), headroom: 512 * mb, ..t.clone() });
        assert!(early.contains("line 6653 MB, early line 6141 MB") && early.contains("early trims on, 253 MB under the line"), "{early}");
        let under = tick_line(&Tick { local: Some(Segment { usage: 3_700 * mb, budget: 7_256 * mb }), headroom: 512 * mb, ..t.clone() });
        assert!(under.contains(": 2660 MB under the early line;"), "{under}");
        let system = tick_line(&Tick { two_pass_system: 300 * mb, ..t.clone() });
        assert!(system.contains("; non-local 1267 of 16000 MB (of it two-pass buffers 300 MB, XCL_TWO_PASS_L0);"), "{system}");
        assert_eq!(tick_line(&Tick::default()), "vram governor (10 s): local video memory not known");
        assert_eq!(other_of(10 * mb, &[("a", 4 * mb), ("b", 8 * mb)]), -2 * mb as i64, "counted twice: negative");
    }

    #[test]
    fn the_early_trims_start_the_headroom_under_the_line() {
        let mb = 1u64 << 20;
        let seg = |usage, budget| Some(Segment { usage, budget });
        // (own14's world: budget 7,037 MB, line 6,653 MB, early line 6,141 MB)
        assert_eq!(early_by(seg(6_141 * mb, 7_037 * mb), 512 * mb), 0, "at the early line");
        assert_eq!(early_by(seg(6_142 * mb, 7_037 * mb), 512 * mb), mb);
        assert_eq!(early_by(seg(7_432 * mb, 7_037 * mb), 512 * mb), (7_432 - 6_141) * mb, "over the line too");
        assert_eq!(early_by(seg(7_432 * mb, 7_037 * mb), 0), 0, "XCL_VRAM_HEADROOM_MB=0: never");
        assert_eq!(early_by(seg(5_000 * mb, 0), 512 * mb), 0, "no budget");
        assert_eq!(early_by(None, 512 * mb), 0);
        assert_eq!(early_by(seg(mb, 600 * mb), 512 * mb), mb, "a line under the headroom: from 0");
        let line = early_line(300 * mb, seg(6_441 * mb, 7_037 * mb), 512 * mb, &[64 * mb, 0, 8 * mb, 32 * mb]);
        assert_eq!(line, "vram governor: early trims: local video memory 6441 of 7037 MB, 300 MB over the early line 896 MB under the budget (XCL_VRAM_HEADROOM_MB=512); since the last such line: parked sparse tiles unmapped 64 MB, small-texture heaps 0 MB, idle target pages to cooling 8 MB, textures with no view withdrawn 32 MB");
    }

    /// The 10 s residency line: texel residency, withdrawals and returns in the 10 s by kind, the
    /// pool heaps given back and compaction as changes, VRAM by owner.
    #[test]
    fn the_residency_line_says_texels_withdrawals_returns_and_owners() {
        let mb = 1u64 << 20;
        let mut was = super::super::placements::WithdrawTotals::default();
        was.withdrawn[1] = 10;
        let mut totals = was;
        totals.withdrawn = [2, 13, 5, 0];
        totals.returned = [1, 2, 3, 4, 6];
        totals.used_while_withdrawn = 7;
        let t = ResidencyTick {
            texels: super::super::vram::TexelStats { total_texels: 32_000_000_000, resident_texels: 640_000_000, srv_sampled_texels: 2_000_000_000, ..Default::default() },
            withdrawn_now: [(1, 2 * mb as usize), (3, 4 * mb as usize), (5, 6 * mb as usize)],
            totals,
            was,
            back_after: (10, 1500, 9000),
            reclaimed: (12, 200 * mb),
            reclaimed_was: (2, 40 * mb),
            compact: [3, 96 * mb, 9, 1, 0],
            compact_was: [1, 32 * mb, 2, 0, 0],
            compact_veto: [5, 3, 0, 0, 0, 0, 12, 0],
            compact_veto_was: [1, 1, 0, 0, 0, 0, 2, 0],
            local: Some(Segment { usage: 7_800 * mb, budget: 7_100 * mb }),
            hard: true,
            owners: vec![("target pages", 2_859 * mb), ("target pools free", 716 * mb), ("arenas", 0)],
            restored_first: 4,
        };
        let line = residency_line(&t);
        assert!(line.contains("resident 2.0% of placed sampled texels (640/32000 M), SRV views cover 2000 M"), "{line}");
        assert!(line.contains("withdrawn now 9 (12 MB) [title-unmapped targets 1, title-unmapped sampled 3, governor (no view/cold) 5]"), "{line}");
        assert!(line.contains("in 10 s withdrawn +10 [targets 2, sampled 3, no view 5, cold 0], returned +10 (map 1, use 2, view 3, upload 4; under 2 s 6; off the pages avg 1500 ms, most 9000 ms; went up first 4), used while withdrawn +7"), "{line}");
        assert!(line.contains("pool heaps given back +10 (160 MB); compaction (XCL_VRAM_POOL_COMPACT) passes +2, moved 64 MB, heaps emptied +7, aborted +1, no plan +0, vetoed +4 (textures refused: not listed (released or shadowed) 2, pending 10)"), "{line}");
        assert!(line.contains("VRAM MB 7800 of 7100 (over the line 1084): target pages 2859, target pools free 716"), "{line}");
        assert!(!line.contains("arenas"), "owners under 1 MB are left out: {line}");
        assert_eq!(percent(1, 0), "-");
    }

    /// `XCL_VRAM_TEXTURES_LAST`: idle pages (not counted as freed), the two-pass drain with the
    /// whole excess, and textures only with excess left and nothing emptied by the compaction.
    #[test]
    fn with_textures_last_the_slack_goes_first_and_textures_only_when_needed() {
        let order = std::cell::RefCell::new(Vec::new());
        let run = |over: u64, compacted: u64, drained: u64| {
            order.borrow_mut().clear();
            let r = run_steps_textures_last(
                over,
                compacted,
                &mut || {
                    order.borrow_mut().push("sweep");
                    500
                },
                &mut |budget| {
                    order.borrow_mut().push("drain");
                    drained.min(budget)
                },
                [
                    &mut || {
                        order.borrow_mut().push("viewless");
                        30
                    },
                    &mut || {
                        order.borrow_mut().push("cold");
                        5
                    },
                ],
            );
            (r, order.borrow().clone())
        };
        assert_eq!(run(100, 0, 40), (([500, 40, 30, 5], 100), vec!["sweep", "drain", "viewless", "cold"]), "idle pages count as nothing freed");
        assert_eq!(run(100, 0, 100), (([500, 100, 0, 0], 100), vec!["sweep", "drain"]), "the drain covered it: no texture goes");
        assert_eq!(run(100, 64, 40), (([500, 40, 0, 0], 100), vec!["sweep", "drain"]), "the compaction gave heaps back this pass: no texture goes");
        assert_eq!(run(100, 0, 75), (([500, 75, 30, 0], 100), vec!["sweep", "drain", "viewless"]), "cold only while excess is left");
        assert_eq!(run(0, 200, 40), (([0, 0, 0, 0], 0), vec![]), "the compaction covered the excess");
    }

    #[test]
    fn a_reclaim_is_taken_once() {
        RECLAIM_NOW.store(true, Ordering::Relaxed);
        assert!(take_reclaim_now());
        assert!(!take_reclaim_now());
    }
}

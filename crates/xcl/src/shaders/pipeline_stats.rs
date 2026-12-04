//! Where the pipelines a title asked for came from while it ran: a prepared library, the
//! runtime library, a driver blob, or a build in the driver. A line every 30 s
//! (`pipeline_library::activate`) when it changed, and the refusals of driver blobs with their
//! HRESULT as they happen.
//!
//! `XCL_PIPELINE_MEASURE=1`: a run is a measurement only when the title built nothing in the
//! driver. Its first build logs that the run is not one (the run goes on), and the line says so.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind { Graphics, Stream, Compute }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Source {
    /// The prepared graphics or compute library.
    Prepared,
    /// `runtime.plib`.
    Runtime,
    /// A driver blob the driver took.
    Blob,
    /// Built in the driver with no blob.
    Built,
    /// A driver blob the driver refused, built again.
    Refused,
}

const KINDS: usize = 3;
const SOURCES: usize = 5;
static COUNTS: [[AtomicU64; SOURCES]; KINDS] = [const { [const { AtomicU64::new(0) }; SOURCES] }; KINDS];
static ARMED: AtomicBool = AtomicBool::new(false);
static INVALID: AtomicBool = AtomicBool::new(false);
static LAST: std::sync::Mutex<Option<[[u64; SOURCES]; KINDS]>> = std::sync::Mutex::new(None);

/// The driver compile's label (`real::driver_compile_identified`) as a kind.
pub(crate) fn kind_of(label: &str) -> Kind {
    if label.starts_with("compute") { Kind::Compute } else if label.starts_with("graphics") { Kind::Graphics } else { Kind::Stream }
}

fn count(kind: Kind, source: Source) {
    COUNTS[kind as usize][source as usize].fetch_add(1, Ordering::Relaxed);
}

/// The title's device has its libraries: the counts start now (preparation before is not counted).
pub(crate) fn arm() {
    for kind in &COUNTS { for n in kind { n.store(0, Ordering::Relaxed); } }
    ARMED.store(true, Ordering::Release);
}

pub(crate) fn library(kind: Kind, source: Source) {
    if ARMED.load(Ordering::Acquire) { count(kind, source); }
}

/// A finished driver call: `blob` when a driver blob was supplied, `failed` its error.
pub(crate) fn built(label: &str, bytes: usize, blob: bool, failed: Option<i32>, took: std::time::Duration) {
    if !ARMED.load(Ordering::Acquire) { return }
    let kind = kind_of(label);
    let source = match (blob, failed) {
        (true, None) => Source::Blob,
        (true, Some(hr)) => {
            crate::xlog_info!("D3D12.X: the driver refused the blob of a {label} pipeline ({hr:#010x}, {bytes} B DXIL, {} ms); built again",
                took.as_millis());
            return;
        }
        (false, _) if label.ends_with("retry") => Source::Refused,
        (false, _) => Source::Built,
    };
    count(kind, source);
    if matches!(source, Source::Built | Source::Refused) && measuring() && !INVALID.swap(true, Ordering::AcqRel) {
        crate::xlog_warn!("Pipeline measurement invalid: the title built a {label} pipeline in the driver ({bytes} B DXIL, {} ms); the run goes on",
            took.as_millis());
    }
}

fn measuring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_PIPELINE_MEASURE").is_ok_and(|v| v.trim() == "1"))
}

fn snapshot() -> [[u64; SOURCES]; KINDS] {
    std::array::from_fn(|k| std::array::from_fn(|s| COUNTS[k][s].load(Ordering::Relaxed)))
}

fn line(counts: &[[u64; SOURCES]; KINDS], measure: bool) -> String {
    let built: u64 = counts.iter().map(|k| k[Source::Built as usize] + k[Source::Refused as usize]).sum();
    let kind = |k: Kind| {
        let n = &counts[k as usize];
        format!("{} prepared / {} runtime library / {} blob / {} built / {} built after a refused blob",
            n[0], n[1], n[2], n[3], n[4])
    };
    let verdict = if !measure { String::new() } else if built == 0 { "; measurement: valid".into() } else { format!("; measurement: invalid ({built} built)") };
    format!("Pipelines: graphics {}; mesh and streams {}; compute {}{verdict}", kind(Kind::Graphics), kind(Kind::Stream), kind(Kind::Compute))
}

/// The line, when the counts changed since the last one.
pub(crate) fn summary() -> Option<String> {
    let now = snapshot();
    let mut last = LAST.lock().unwrap();
    if *last == Some(now) { return None }
    *last = Some(now);
    Some(line(&now, measuring()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_name_their_kind() {
        assert_eq!(kind_of("compute retry"), Kind::Compute);
        assert_eq!(kind_of("compute pass"), Kind::Compute);
        assert_eq!(kind_of("graphics retry"), Kind::Graphics);
        assert_eq!(kind_of("mesh pass retry"), Kind::Stream);
    }

    #[test]
    fn a_run_with_a_build_is_not_a_measurement() {
        let mut counts = [[0; SOURCES]; KINDS];
        counts[Kind::Graphics as usize][Source::Prepared as usize] = 7;
        counts[Kind::Compute as usize][Source::Runtime as usize] = 2;
        assert!(line(&counts, true).ends_with("measurement: valid"));
        assert!(!line(&counts, false).contains("measurement"));
        counts[Kind::Stream as usize][Source::Refused as usize] = 1;
        let text = line(&counts, true);
        assert!(text.ends_with("measurement: invalid (1 built)"), "{text}");
        assert!(text.contains("graphics 7 prepared / 0 runtime library"), "{text}");
    }
}

//! Sizes the title renders at, for the log: its render targets and depth buffers on the target
//! pages by size (`vram::page_split`), and its viewports (`list_x::rs_set_viewports_x`). A lockhart
//! run had many 3840x2160 targets; these say which sizes hold the memory and whether the title
//! draws the whole of them (a smaller viewport: it renders a smaller area or upscales, and a
//! smaller output saves less GPU time).

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

/// Render targets and depth buffers grouped by (width, height): count and pages, the most pages
/// first; with up to four formats seen at each size. `items`: (width, height, format, pages) of
/// each texture.
pub(super) fn size_census(items: &[(u64, u32, i32, usize)]) -> Vec<((u64, u32), usize, usize, Vec<i32>)> {
    let mut by: Vec<((u64, u32), usize, usize, Vec<i32>)> = Vec::new();
    for &(w, h, f, n) in items {
        let e = match by.iter_mut().position(|e| e.0 == (w, h)) {
            Some(i) => &mut by[i],
            None => {
                by.push(((w, h), 0, 0, Vec::new()));
                by.last_mut().unwrap()
            }
        };
        e.1 += 1;
        e.2 += n;
        if !e.3.contains(&f) && e.3.len() < 4 {
            e.3.push(f);
        }
    }
    by.sort_by(|a, b| b.2.cmp(&a.2).then(b.1.cmp(&a.1)).then(a.0.cmp(&b.0)));
    by
}

/// The census's log line, the `top` sizes holding the most (`page`: bytes per page).
pub(super) fn size_census_line(items: &[(u64, u32, i32, usize)], page: usize, top: usize) -> Option<String> {
    let by = size_census(items);
    if by.is_empty() {
        return None;
    }
    let list: Vec<String> = by
        .iter()
        .take(top)
        .map(|((w, h), n, pages, f)| {
            let f: Vec<String> = f.iter().map(|f| f.to_string()).collect();
            format!("{w}x{h} ×{n} {} MB (fmt {})", pages * page >> 20, f.join("/"))
        })
        .collect();
    Some(format!("render target sizes (RT/UAV + depth on the target pages, by MB): {} (top {top} of {} sizes)", list.join(", "), by.len()))
}

const SLOTS: usize = 16;

/// The sizes of the title's viewport 0 (at least 640 wide), lock-free: 16 sizes (`w << 16 | h`,
/// the first 16 seen keep their slots) and their counts since the last `take`; a 17th size counts
/// as "other".
pub(super) struct ViewportCensus {
    keys: [AtomicU32; SLOTS],
    counts: [AtomicU32; SLOTS],
    other: AtomicU32,
}

impl ViewportCensus {
    pub(super) const fn new() -> ViewportCensus {
        ViewportCensus { keys: [const { AtomicU32::new(0) }; SLOTS], counts: [const { AtomicU32::new(0) }; SLOTS], other: AtomicU32::new(0) }
    }

    /// One viewport of `w` x `h` (rounded); narrower than 640 is not counted.
    pub(super) fn note(&self, w: f32, h: f32) {
        if !(w >= 640.0) || !(h >= 1.0) {
            return;
        }
        let key = (w.round().min(65535.0) as u32) << 16 | h.round().min(65535.0) as u32;
        for i in 0..SLOTS {
            let k = self.keys[i].load(Ordering::Relaxed);
            if k == key {
                self.counts[i].fetch_add(1, Ordering::Relaxed);
                return;
            }
            if k == 0 {
                match self.keys[i].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        self.counts[i].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    // another thread took the slot: for this size too?
                    Err(k) if k == key => {
                        self.counts[i].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Err(_) => {}
                }
            }
        }
        self.other.fetch_add(1, Ordering::Relaxed);
    }

    /// The sizes counted since the last call (most first) and the "other" count; the counts start
    /// again.
    pub(super) fn take(&self) -> (Vec<((u32, u32), u32)>, u32) {
        let mut v: Vec<((u32, u32), u32)> = (0..SLOTS)
            .filter_map(|i| {
                let k = self.keys[i].load(Ordering::Relaxed);
                let n = self.counts[i].swap(0, Ordering::Relaxed);
                (k != 0 && n != 0).then_some(((k >> 16, k & 0xFFFF), n))
            })
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        (v, self.other.swap(0, Ordering::Relaxed))
    }
}

static VIEWPORTS: ViewportCensus = ViewportCensus::new();

/// `XCL_VIEWPORT_CENSUS=0`: the title's viewports are not counted. Otherwise (the default) each
/// RSSetViewports's viewport 0 costs one or two atomics on the title's command-list threads.
fn viewport_census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_VIEWPORT_CENSUS").map_or(true, |v| v.trim() != "0");
        crate::xlog_info!(
            "D3D12.X: XCL_VIEWPORT_CENSUS={} – {}",
            u8::from(on),
            if on { "the title's viewport sizes (viewport 0, at least 640 wide) are counted and logged every 300 frames (0: off)" } else { "viewports are not counted" }
        );
        on
    })
}

/// RSSetViewports from the title: viewport 0 counted.
pub(super) fn note_viewport(w: f32, h: f32) {
    if viewport_census_on() {
        VIEWPORTS.note(w, h);
    }
}

/// The viewports line (every 300 frames), None when none were counted.
pub(super) fn viewport_line() -> Option<String> {
    let (v, other) = VIEWPORTS.take();
    if v.is_empty() && other == 0 {
        return None;
    }
    let mut list: Vec<String> = v.iter().map(|((w, h), n)| format!("{w}x{h} ×{n}")).collect();
    if other != 0 {
        list.push(format!("other ×{other}"));
    }
    Some(format!("D3D12.X: viewports (title, ≥640 wide, last 300 frames): {}", list.join(", ")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_census_groups_and_orders_by_bytes() {
        let items = [(3840, 2160, 87, 500), (2048, 2048, 10, 512), (3840, 2160, 24, 500), (1920, 1080, 87, 128), (3840, 2160, 87, 500), (1920, 1080, 87, 128)];
        let by = size_census(&items);
        assert_eq!(by[0], ((3840, 2160), 3, 1500, vec![87, 24]));
        assert_eq!(by[1], ((2048, 2048), 1, 512, vec![10]));
        assert_eq!(by[2], ((1920, 1080), 2, 256, vec![87]));
        let line = size_census_line(&items, 65536, 2).unwrap();
        assert!(line.contains("3840x2160 ×3 93 MB (fmt 87/24), 2048x2048 ×1 32 MB (fmt 10) (top 2 of 3 sizes)"), "{line}");
        assert!(size_census_line(&[], 65536, 6).is_none());
    }

    #[test]
    fn viewport_census_counts_and_overflows() {
        let c = ViewportCensus::new();
        c.note(1920.0, 1080.0);
        c.note(1920.0, 1080.0);
        c.note(3840.0, 2160.0);
        c.note(320.0, 180.0); // too narrow
        c.note(f32::NAN, 1080.0);
        let (v, other) = c.take();
        assert_eq!(v, vec![((1920, 1080), 2), ((3840, 2160), 1)]);
        assert_eq!(other, 0);
        assert_eq!(c.take(), (vec![], 0), "the counts start again");
        // 16 sizes fill the table (two are there already): the 17th is "other"
        for i in 0..14u32 {
            c.note(700.0 + i as f32, 400.0);
        }
        c.note(5000.0, 400.0);
        c.note(1920.0, 1080.0);
        let (v, other) = c.take();
        assert_eq!(v.len(), 15);
        assert!(v.contains(&((1920, 1080), 1)) && !v.iter().any(|e| e.0 .0 == 5000), "{v:?}");
        assert_eq!(other, 1);
    }
}

//! CPU-visible title fence completion follows the writes performed by sparse readbacks.
//!
//! Based on the opt-in copy-back ordering in Jockerino/xcl-fork e0ae1e18a. The
//! dependencies here survive detaching a ready job from the readback queue until
//! its CPU writes finish. Internal D3D12 fence reads and waits still use native values.

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = std::env::var("XCL_GATE_SIGNALS_ON_COPIES").is_ok_and(|v| v.trim() == "1");
        if on {
            crate::xlog_info!("D3D12.X: XCL_GATE_SIGNALS_ON_COPIES=1 - title fence completion waits for sparse copy-back publication");
        }
        on
    })
}

/// The queue publishes one ticket for each batch. Every job completes its own
/// share after its CPU writes, never merely on native GPU completion.
pub(super) type Batch = Arc<AtomicUsize>;

#[derive(Default)]
struct Gate {
    last_safe: u64,
    signals: Vec<Signal>,
}

struct Signal {
    id: u64,
    value: u64,
    submitted: bool,
    dependencies: Vec<Batch>,
}

impl Signal {
    fn ready(&self) -> bool {
        self.submitted && self.dependencies.iter().all(landed)
    }
}

impl Gate {
    fn already_held(&self, value: u64, dependencies: &[Batch]) -> bool {
        self.signals.iter().any(|s| {
            s.submitted && s.value <= value && s.dependencies.len() == dependencies.len()
                && s.dependencies.iter().zip(dependencies).all(|(a, b)| Arc::ptr_eq(a, b))
        })
    }

    fn visible(&mut self, raw: u64) -> u64 {
        // UINT64_MAX is D3D12's device-removal sentinel, not a completed write.
        if raw == u64::MAX {
            return raw;
        }
        let held = self.signals.iter().filter(|s| s.value <= raw && !s.ready()).map(|s| s.value).min();
        if let Some(held) = held {
            let earlier = self.signals.iter()
                .filter(|s| s.value < held && s.ready())
                .map(|s| s.value).max().unwrap_or(0);
            // D3D12 also permits deliberate fence rewinds. Bound the last safe
            // observation by the current native read, rather than clearing live
            // dependencies or inventing an intermediate fence value.
            let prior = if self.last_safe < held { self.last_safe } else { 0 };
            self.last_safe = prior.max(earlier);
        } else {
            self.last_safe = raw;
        }
        let safe = self.last_safe;
        self.signals.retain(|s| s.value > safe || !s.ready());
        safe
    }
}

#[derive(Default)]
struct State {
    queues: HashMap<usize, Vec<Batch>>,
    fences: HashMap<usize, Gate>,
    next_signal: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn state() -> &'static Mutex<State> {
    STATE.get_or_init(|| Mutex::new(State::default()))
}

fn landed(batch: &Batch) -> bool {
    batch.load(Ordering::Acquire) == 0
}

pub(super) fn publish(queue: usize, jobs: usize) -> Option<Batch> {
    if jobs == 0 || !enabled() {
        return None;
    }
    let batch = Arc::new(AtomicUsize::new(jobs));
    let mut state = state().lock().unwrap();
    let pending = state.queues.entry(queue).or_default();
    pending.retain(|batch| !landed(batch));
    pending.push(batch.clone());
    Some(batch)
}

pub(super) fn forget_queue(queue: usize) {
    if let Some(state) = STATE.get() {
        state.lock().unwrap().queues.remove(&queue);
    }
}

/// Register before submitting the native signal; a fast native completion
/// cannot race past the dependency. The title's fences are retained by XCL for
/// the process lifetime (see real::dev_create_fence).
pub(super) unsafe fn before_signal(queue: usize, fence: *mut c_void, value: u64) -> Option<u64> {
    if !enabled() || value == 0 || value == u64::MAX {
        return None;
    }
    let state = STATE.get()?;
    let dependencies = {
        let mut state = state.lock().unwrap();
        let pending = state.queues.get_mut(&queue)?;
        pending.retain(|batch| !landed(batch));
        if pending.is_empty() {
            state.queues.remove(&queue);
            return None;
        }
        pending.clone()
    };
    let native = ID3D12Fence::from_raw_borrowed(&fence).map(|fence| super::real::fence_completed(fence))?;
    let mut state = state.lock().unwrap();
    let key = fence as usize;
    if state.fences.get(&key).is_some_and(|gate| gate.already_held(value, &dependencies)) {
        return None;
    }
    state.next_signal += 1;
    let id = state.next_signal;
    state.fences.entry(key).or_insert_with(|| Gate {
        last_safe: if native == u64::MAX { 0 } else { native },
        ..Gate::default()
    }).signals.push(Signal {
        id, value, submitted: false, dependencies,
    });
    // A rewind or reused signal can fall at or below an existing Xbox mirror.
    // Retract that cached value before submitting the new native signal.
    super::fence_x::hold_copyback_cell(key, value);
    Some(id)
}

pub(super) fn after_signal(fence: usize, id: Option<u64>, accepted: bool) {
    let Some(id) = id else { return };
    let mut state = state().lock().unwrap();
    let Some(gate) = state.fences.get_mut(&fence) else { return };
    if let Some(index) = gate.signals.iter().position(|signal| signal.id == id) {
        if accepted {
            gate.signals[index].submitted = true;
        } else {
            gate.signals.remove(index);
            drop(state);
            // Refresh any cell retracted before the rejected signal.
            unsafe { windows_sys::Win32::System::Threading::SetEvent(super::fence_x::wake_event().0) };
        }
    }
}

fn with_visible<T>(fence: usize, raw: u64, publish: impl FnOnce(u64) -> T) -> T {
    if !enabled() {
        return publish(raw);
    }
    let mut state = state().lock().unwrap();
    let safe = state.fences.get_mut(&fence).map_or(raw, |gate| gate.visible(raw));
    // Hold the gate across a shared cell write so a refresh that calculated
    // the old value cannot restore it after a new dependency retracts it.
    publish(safe)
}

pub(super) fn visible(fence: usize, raw: u64) -> u64 {
    with_visible(fence, raw, std::convert::identity)
}

pub(super) fn publish_cell(fence: usize, raw: u64, cell: &AtomicU64) -> bool {
    with_visible(fence, raw, |safe| {
        cell.store(safe, Ordering::Release);
        safe < raw
    })
}

struct DeferredEvent {
    fence: ID3D12Fence,
    value: u64,
    event: OwnedHandle,
}

static EVENTS: Mutex<Vec<DeferredEvent>> = Mutex::new(Vec::new());

/// Own the event registration through deferred publication. The caller can
/// close its handle while it waits, so a raw handle could be recycled.
pub(super) unsafe fn duplicate_event(event: *mut c_void) -> Option<OwnedHandle> {
    use windows_sys::Win32::Foundation::{DuplicateHandle, DUPLICATE_SAME_ACCESS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let process = GetCurrentProcess();
    let mut duplicate = std::ptr::null_mut();
    if DuplicateHandle(process, event, process, &mut duplicate, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
        return None;
    }
    Some(OwnedHandle::from_raw_handle(duplicate))
}

pub(super) fn signal_event(event: &OwnedHandle) {
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event.as_raw_handle()) };
}

pub(super) fn defer_event(fence: ID3D12Fence, value: u64, event: OwnedHandle) {
    EVENTS.lock().unwrap().push(DeferredEvent { fence, value, event });
    // Its native event already fired. The mirror thread will keep polling until
    // the CPU copies land. No time limit can synthesize a successful event.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(super::fence_x::wake_event().0) };
}

/// True while the mirror thread should poll again without waiting for another
/// native signal. Do not hold the event lock while querying/completing work.
pub(super) fn poll_events() -> bool {
    let events = std::mem::take(&mut *EVENTS.lock().unwrap());
    let mut pending = Vec::new();
    for e in events {
        let raw = unsafe { super::real::fence_completed(&e.fence) };
        if raw == u64::MAX {
            // A removed device cannot establish successful publication.
            continue;
        }
        if event_visible(&e.fence, raw, e.value) {
            signal_event(&e.event);
        } else {
            pending.push(e);
        }
    }
    let mut events = EVENTS.lock().unwrap();
    events.extend(pending);
    !events.is_empty()
}

/// The native wait has already fired for `target`. The fence may have been
/// rewound since then, but a device removal must never masquerade as success.
pub(super) fn event_visible(fence: &ID3D12Fence, raw: u64, target: u64) -> bool {
    let key = fence.as_raw() as usize;
    raw != u64::MAX && visible(key, super::title_textures::safe_fence_value(key, raw.max(target))) >= target
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(id: u64, value: u64, batch: &Batch) -> Signal {
        Signal { id, value, submitted: true, dependencies: vec![batch.clone()] }
    }

    #[test]
    fn pending_copyback_never_invents_intermediate_fence_values() {
        let mut gate = Gate::default();
        assert_eq!(gate.visible(100), 100);
        let pending = Arc::new(AtomicUsize::new(2));
        gate.signals.push(signal(1, 200, &pending));
        assert_eq!(gate.visible(200), 100);
        pending.fetch_sub(1, Ordering::Release);
        assert_eq!(gate.visible(200), 100);
        pending.fetch_sub(1, Ordering::Release);
        assert_eq!(gate.visible(200), 200);
    }

    #[test]
    fn copyback_gate_keeps_dependencies_through_rewind_and_device_removal() {
        let earlier = Arc::new(AtomicUsize::new(1));
        let later = Arc::new(AtomicUsize::new(1));
        let mut gate = Gate { last_safe: 10, signals: vec![signal(1, 20, &earlier), signal(2, 30, &later)] };
        assert_eq!(gate.visible(15), 15);
        assert_eq!(gate.visible(5), 5);
        assert_eq!(gate.visible(u64::MAX), u64::MAX);
        assert_eq!(gate.visible(30), 5);
        earlier.store(0, Ordering::Release);
        assert_eq!(gate.visible(30), 20);
        later.store(0, Ordering::Release);
        assert_eq!(gate.visible(30), 30);
    }

    #[test]
    fn copyback_gate_keeps_dependencies_before_native_signal_returns() {
        let done = Arc::new(AtomicUsize::new(0));
        let mut gate = Gate { last_safe: 10, signals: vec![signal(1, 20, &done)] };
        gate.signals[0].submitted = false;
        assert_eq!(gate.visible(20), 10);
        gate.signals[0].submitted = true;
        assert_eq!(gate.visible(20), 20);
    }

    #[test]
    fn copyback_gate_never_publishes_a_reused_fence_value_early() {
        let pending = Arc::new(AtomicUsize::new(1));
        let mut gate = Gate { last_safe: 100, signals: vec![signal(1, 100, &pending)] };
        assert_eq!(gate.visible(100), 0);
        pending.store(0, Ordering::Release);
        assert_eq!(gate.visible(100), 100);
    }

    #[test]
    fn copyback_gate_coalesces_only_equal_dependencies_on_later_signals() {
        let batch = Arc::new(AtomicUsize::new(1));
        let other = Arc::new(AtomicUsize::new(1));
        let gate = Gate { last_safe: 1, signals: vec![signal(1, 20, &batch)] };
        assert!(gate.already_held(30, &[batch.clone()]));
        assert!(!gate.already_held(10, &[batch]));
        assert!(!gate.already_held(30, &[other]));
    }
}

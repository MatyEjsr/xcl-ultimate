use super::super::*;
use super::*;
use std::io::Write;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{FromRawHandle, OwnedHandle};
use std::panic::{self, AssertUnwindSafe};
use std::path::PathBuf;
use std::ptr::null_mut;
use std::thread;
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::WaitForSingleObject;

const TIMEOUT: Duration = Duration::from_secs(5);
const TEST_BUDGET: usize = 1024 * 1024;

fn with_deadline(test: impl FnOnce() + Send + 'static) {
    // Leave a deadlocked fixture's resources alive so a failing test cannot free
    // a destination still owned by a worker or hang libtest while closing it.
    let (done, result) = mpsc::sync_channel(1);
    let thread = thread::spawn(move || {
        let _ = done.send(panic::catch_unwind(AssertUnwindSafe(test)));
    });
    let result = result
        .recv_timeout(TIMEOUT * 3)
        .expect("DirectStorage fixture did not quiesce");
    thread.join().unwrap();
    if let Err(error) = result {
        panic::resume_unwind(error);
    }
}

struct TestFile {
    raw: *mut c_void,
    path: PathBuf,
    chunks: Vec<(u64, u32, u32)>,
}

impl TestFile {
    fn new(chunks: impl IntoIterator<Item = (Vec<u8>, usize)>) -> Self {
        Self::build(chunks, true)
    }

    /// Chunks of any size (plain bytes, BCPack streams): no check that each grows when decoded.
    fn plain(chunks: impl IntoIterator<Item = (Vec<u8>, usize)>) -> Self {
        Self::build(chunks, false)
    }

    fn build(chunks: impl IntoIterator<Item = (Vec<u8>, usize)>, compressed: bool) -> Self {
        static NEXT_FILE: AtomicU32 = AtomicU32::new(0);
        let path = std::env::temp_dir().join(format!(
            "xcl-dstorage-parallel-{}-{}.zlib",
            std::process::id(),
            NEXT_FILE.fetch_add(1, Ordering::Relaxed)
        ));
        let mut test_file = Self {
            raw: null_mut(),
            path,
            chunks: Vec::new(),
        };
        let mut file = std::fs::File::create(&test_file.path).unwrap();
        let mut offset = 0;
        for (bytes, decoded) in chunks {
            assert!(!compressed || bytes.len() < decoded);
            file.write_all(&bytes).unwrap();
            test_file
                .chunks
                .push((offset, bytes.len() as u32, decoded as u32));
            offset += bytes.len() as u64;
        }
        drop(file);
        let path: Vec<_> = test_file
            .path
            .as_os_str()
            .encode_wide()
            .chain([0])
            .collect();
        assert_eq!(
            unsafe { factory_open_file(null_mut(), path.as_ptr(), &IID_FILE, &mut test_file.raw) },
            S_OK
        );
        test_file
    }

    fn compressed(payloads: &[&[u8]]) -> Self {
        Self::new(payloads.iter().map(|bytes| {
            (
                miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6),
                bytes.len(),
            )
        }))
    }

    fn request(&self, chunk: usize, destination: usize, tag: u64) -> [u8; REQUEST_BYTES] {
        let (offset, compressed, size) = self.chunks[chunk];
        let mut bytes = [0; REQUEST_BYTES];
        bytes[0..8].copy_from_slice(&ZLIB_BIT.to_le_bytes());
        bytes[8..16].copy_from_slice(&(destination as u64).to_le_bytes());
        bytes[0x18..0x1c].copy_from_slice(&size.to_le_bytes());
        bytes[0x20..0x28].copy_from_slice(&(self.raw as u64).to_le_bytes());
        bytes[0x28..0x30].copy_from_slice(&offset.to_le_bytes());
        bytes[0x30..0x34].copy_from_slice(&compressed.to_le_bytes());
        bytes[0x38..0x40].copy_from_slice(&tag.to_le_bytes());
        bytes
    }

    /// `request` with other options (the plain copy, BCPack, physical pages).
    fn request_with(&self, chunk: usize, destination: usize, tag: u64, options: u64) -> [u8; REQUEST_BYTES] {
        let mut bytes = self.request(chunk, destination, tag);
        bytes[0..8].copy_from_slice(&options.to_le_bytes());
        bytes
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                file_close(self.raw);
                file_release(self.raw);
            }
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

struct TestQueue(*mut c_void);

impl TestQueue {
    fn new(pool: Option<Arc<DecompressPool>>, hook: Option<TestHook>) -> Self {
        Self::with_desc(64, &IID_QUEUE, pool, hook)
    }

    fn with_desc(capacity: u16, iid: &GUID, pool: Option<Arc<DecompressPool>>, hook: Option<TestHook>) -> Self {
        let mut desc = [0; 0x18];
        desc[8..10].copy_from_slice(&capacity.to_le_bytes());
        let mut raw = null_mut();
        assert_eq!(
            unsafe { factory_create_queue(null_mut(), desc.as_ptr(), iid, &mut raw) },
            S_OK
        );
        let queue = Self(raw);
        assert!(queue.inner().pool_override.set(pool).is_ok());
        if let Some(hook) = hook {
            assert!(queue.inner().test_hook.set(hook).is_ok());
        }
        queue
    }

    fn inner(&self) -> &Arc<QueueInner> {
        unsafe { queue(self.0) }
    }

    /// The destination must remain live until the request retires or the queue closes.
    unsafe fn enqueue(&self, request: &[u8; REQUEST_BYTES]) {
        unsafe { queue_enqueue_request(self.0, request.as_ptr()) };
    }

    fn status(&self, status: &TestStatus, slot: u32) {
        unsafe { queue_enqueue_status(self.0, status.0, slot) };
    }

    fn enqueue_set_event(&self, event: &OwnedHandle) {
        unsafe {
            let vtable = *(self.0 as *const *const usize);
            let enqueue: unsafe extern "system" fn(*mut c_void, HANDLE) = std::mem::transmute(*vtable.add(12));
            enqueue(self.0, event.as_raw_handle());
        }
    }

    fn submit(&self) {
        unsafe { queue_submit(self.0) };
    }

    fn cancel(&self, tag: u64) {
        unsafe { queue_cancel(self.0, u64::MAX, tag) };
    }
}

impl Drop for TestQueue {
    fn drop(&mut self) {
        unsafe {
            queue_close(self.0);
            queue_release(self.0);
        }
    }
}

struct TestStatus(*mut c_void);

impl TestStatus {
    fn new(slots: u32) -> Self {
        let mut raw = null_mut();
        assert_eq!(
            unsafe {
                factory_create_status_array(
                    null_mut(),
                    slots,
                    std::ptr::null(),
                    &IID_STATUS_ARRAY,
                    &mut raw,
                )
            },
            S_OK
        );
        Self(raw)
    }

    fn result(&self, slot: u32) -> HRESULT {
        unsafe { status_get_hresult(self.0, slot) }
    }

    fn wait(&self, slot: u32) -> HRESULT {
        wait_until(|| unsafe { status_is_complete(self.0, slot) });
        self.result(slot)
    }
}

impl Drop for TestStatus {
    fn drop(&mut self) {
        unsafe { status_release(self.0) };
    }
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + TIMEOUT;
    while !condition() {
        assert!(
            Instant::now() < deadline,
            "DirectStorage milestone timed out"
        );
        thread::sleep(Duration::from_millis(1));
    }
}

fn test_pool(workers: usize, budget: usize) -> Arc<DecompressPool> {
    test_pool_with(workers, budget, true)
}

/// A pool with or without `XCL_DS_POOL_ALL`'s look-ahead and request kinds.
fn test_pool_with(workers: usize, budget: usize, all: bool) -> Arc<DecompressPool> {
    DecompressPool::new(workers, budget, all, false).expect("test decompression workers failed to start")
}

fn receive<T>(channel: &mpsc::Receiver<T>) -> T {
    channel
        .recv_timeout(TIMEOUT)
        .expect("DirectStorage event timed out")
}

fn next_event(
    events: &mpsc::Receiver<TestEvent>,
    mut wanted: impl FnMut(&TestEvent) -> bool,
) -> TestEvent {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let event = events
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("expected DirectStorage event did not arrive");
        if wanted(&event) {
            return event;
        }
    }
}

fn event_hook() -> (TestHook, mpsc::Receiver<TestEvent>) {
    let (tx, rx) = mpsc::channel();
    (
        Arc::new(move |event| {
            let _ = tx.send(event);
        }),
        rx,
    )
}

fn gated_hook(milestone: TestEvent) -> (TestHook, mpsc::Receiver<TestEvent>, mpsc::Sender<()>) {
    let (tx, rx) = mpsc::channel();
    let (release, blocked) = mpsc::channel();
    let blocked = Mutex::new(blocked);
    let hook = Arc::new(move |event| {
        let _ = tx.send(event);
        if event == milestone {
            let _ = blocked.lock().unwrap().recv_timeout(TIMEOUT);
        }
    });
    (hook, rx, release)
}

fn await_later_preparation(events: &mpsc::Receiver<TestEvent>) {
    loop {
        match receive(events) {
            TestEvent::Prepared(2) => return,
            TestEvent::BeforeRetire(_) | TestEvent::Retired(_) => {
                panic!("a request retired while the FIFO head was still blocked");
            }
            _ => {}
        }
    }
}

fn completion_event() -> OwnedHandle {
    let event = unsafe { CreateEventW(null_mut(), 1, 0, null_mut()) };
    assert!(!event.is_null());
    unsafe { OwnedHandle::from_raw_handle(event) }
}

#[test]
fn parallel_decompression_is_on_unless_turned_off() {
    assert!(parallel_enabled(None));
    assert!(parallel_enabled(Some("1")));
    assert!(parallel_enabled(Some("true")));
    assert!(!parallel_enabled(Some("0")));
    assert!(!parallel_enabled(Some("FALSE")));
}

#[test]
fn a_worker_reads_a_file_on_a_handle_of_its_own() {
    let path = std::env::temp_dir().join(format!("xcl-ds-own-handle-{}", std::process::id()));
    std::fs::write(&path, b"0123456789").unwrap();
    let handle = Arc::new(std::fs::File::open(&path).unwrap());
    let read_bytes = Arc::new(AtomicU64::new(0));
    let file = Arc::new(FileInner {
        id: 0x7E57_0001,
        path: path.to_string_lossy().encode_utf16().collect(),
        file: Mutex::new(Some(handle.clone())),
        read_bytes: Some(read_bytes.clone()),
    });
    thread::spawn(move || {
        let mut bytes = [0u8; 4];
        read_source(&Source { file: file.clone(), handle: handle.clone(), offset: 3 }, &mut bytes).unwrap();
        assert_eq!(&bytes, b"3456");
        let own = OWN.with(|own| own.borrow().get(&file.id).cloned().flatten());
        let own = own.expect("the worker opened the file again");
        assert!(!Arc::ptr_eq(&own, &handle), "not the title's handle");
        // a path that no longer opens: the request's own handle
        let gone = Arc::new(FileInner {
            id: 0x7E57_0002,
            path: "Z:\\no\\such\\file".encode_utf16().collect(),
            file: Mutex::new(Some(handle.clone())),
            read_bytes: Some(read_bytes.clone()),
        });
        read_source(&Source { file: gone, handle: handle.clone(), offset: 8 }, &mut bytes[..2]).unwrap();
        assert_eq!(&bytes[..2], b"89");
        let mut past = [0u8; 4];
        assert_eq!(read_source(&Source { file, handle, offset: 9 }, &mut past), Err(E_END_OF_FILE));
        assert_eq!(read_bytes.load(Ordering::Relaxed), 7);
    })
    .join()
    .unwrap();
    let _ = std::fs::remove_file(&path);
}

#[test]
fn completion_event_auto_submits_a_half_full_sequential_queue() {
    with_deadline(|| {
        let payload = vec![0x7b; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0x5d; payload.len()];
        let queue = TestQueue::with_desc(6, &IID_QUEUE_X1, None, None);
        let status = TestStatus::new(1);
        let event = completion_event();
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 0) }, WAIT_TIMEOUT);
        queue.enqueue_set_event(&event);

        assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 2_000) }, WAIT_OBJECT_0);
        assert_eq!(status.result(0), S_OK);
        assert_eq!(output, payload);
    });
}

#[test]
fn completion_event_waits_for_parallel_retirement_and_keeps_its_handle() {
    with_deadline(|| {
        let payload = vec![0x4d; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let mut failed = vec![0x72; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (gate, milestones, release) = gated_hook(TestEvent::BeforeDecode(1));
        let last_retired = Arc::new(AtomicU64::new(0));
        let retired = Arc::clone(&last_retired);
        let hook = Arc::new(move |event| {
            if let TestEvent::Retired(seq) = event {
                retired.store(seq, Ordering::Release);
            }
            gate(event);
        });
        let queue = TestQueue::with_desc(64, &IID_QUEUE_X1, Some(pool), Some(hook));
        let status = TestStatus::new(1);
        let event = completion_event();
        let observer = event.try_clone().unwrap();

        let mut short = file.request(0, failed.as_mut_ptr() as usize, 2);
        short[0x30..0x34].copy_from_slice(&(file.chunks[0].1 + 1).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1));
            queue.enqueue(&short);
        }
        queue.enqueue_set_event(&event);
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(receive(&milestones), TestEvent::BeforeDecode(1));
        let early_wait = unsafe { WaitForSingleObject(observer.as_raw_handle(), 0) };
        drop(event);
        release.send(()).unwrap();
        assert_eq!(early_wait, WAIT_TIMEOUT);
        assert_eq!(unsafe { WaitForSingleObject(observer.as_raw_handle(), 2_000) }, WAIT_OBJECT_0);
        assert_eq!(last_retired.load(Ordering::Acquire), 2);
        assert_eq!(status.wait(0), E_END_OF_FILE);
        assert_eq!(output, payload);
        assert!(failed.iter().all(|&byte| byte == 0x72));
    });
}

#[test]
fn a_range_past_the_end_of_its_file_fails_before_a_worker_takes_it() {
    with_deadline(|| {
        let payload = vec![0x2e; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut failed = vec![0x72; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool), Some(hook));
        let status = TestStatus::new(1);
        let mut short = file.request(0, failed.as_mut_ptr() as usize, 1);
        short[0x30..0x34].copy_from_slice(&(file.chunks[0].1 + 1).to_le_bytes());
        unsafe { queue.enqueue(&short) };
        queue.status(&status, 0);
        queue.submit();

        assert_eq!(status.wait(0), E_END_OF_FILE);
        // (close waits for the queue thread, so every event it sends has arrived)
        drop(queue);
        let events: Vec<_> = events.try_iter().collect();
        assert!(!events.contains(&TestEvent::Prepared(1)), "a worker took the request: {events:?}");
        assert!(events.contains(&TestEvent::Retired(1)));
        assert!(failed.iter().all(|&byte| byte == 0x72));
    });
}

#[test]
fn completion_event_close_discards_the_pending_marker() {
    let queue = TestQueue::with_desc(64, &IID_QUEUE_X1, None, None);
    let event = completion_event();
    queue.enqueue_set_event(&event);
    assert_eq!(queue.inner().pending.lock().unwrap().entries.len(), 1);
    unsafe { queue_close(queue.0) };

    assert!(queue.inner().pending.lock().unwrap().entries.is_empty());
    assert_eq!(unsafe { WaitForSingleObject(event.as_raw_handle(), 0) }, WAIT_TIMEOUT);
}

#[test]
fn parallel_out_of_order_completion_retires_fifo() {
    with_deadline(|| {
        let first = vec![0x15; 48 * 1024];
        let second = vec![0x67; 48 * 1024];
        let file = TestFile::compressed(&[&first, &second]);
        let (mut out_first, mut out_second) = (vec![0; first.len()], vec![0; second.len()]);
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            queue.enqueue(&file.request(0, out_first.as_mut_ptr() as usize, 7));
            queue.enqueue(&file.request(1, out_second.as_mut_ptr() as usize, 8));
        }
        queue.status(&status, 0);
        queue.submit();

        await_later_preparation(&events);
        assert_eq!(status.result(0), E_PENDING);
        release.send(()).unwrap();
        for seq in 1..=2 {
            assert_eq!(
                next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
                TestEvent::Retired(seq)
            );
        }
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(out_first, first);
        assert_eq!(out_second, second);
        let metrics = pool.metrics();
        assert_eq!((metrics.jobs_started, metrics.jobs_completed), (2, 2));
        assert_eq!(metrics.current_staging_bytes, 0);
    });
}

#[test]
fn submitted_batch_retires_without_notifications_or_followup_submits() {
    with_deadline(|| {
        let payload = vec![0x81; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 9)) };
        queue.submit();

        assert_eq!(
            next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
            TestEvent::Retired(1)
        );
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_completed, 1);
    });
}

#[test]
fn budget_retires_ready_error_and_payload_without_worker_notification() {
    with_deadline(|| {
        let cap = 96 * 1024;
        let payload = vec![0x2a; cap];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; cap];
        let pool = test_pool(2, cap);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let mut pipeline = Pipeline::new(queue.inner(), pool.clone());
        let request = Request::parse(&file.request(0, output.as_mut_ptr() as usize, 1));
        let reservation = pool.shared.budget.try_reserve(cap, cap).unwrap();
        let mut staged = StagingBuffer::new(reservation).unwrap();
        staged.bytes.copy_from_slice(&payload);
        pipeline.in_flight.extend([0, 1].map(|seq| {
            Slot::Pooled(InFlightTask { seq, req: request, file: None, dest_pages: None, dest_on_stack: false, recheck: false })
        }));
        pipeline.completed.insert(0, Err(E_FILE_HANDLE));
        pipeline.completed.insert(1, Ok(staged));
        assert_eq!(pipeline.outstanding_workers, 0);
        assert_eq!(pool.metrics().current_staging_bytes, cap);

        let mut first_error = S_OK;
        let next_reservation = pipeline.reserve(cap, &mut first_error).unwrap();
        assert_eq!(first_error, E_FILE_HANDLE);
        assert!(pipeline.in_flight.is_empty());
        assert!(pipeline.completed.is_empty());
        assert_eq!(pool.metrics().current_staging_bytes, 0);
        for seq in 0..2 {
            assert_eq!(
                next_event(&events, |e| matches!(e, TestEvent::Retired(_))),
                TestEvent::Retired(seq)
            );
        }
        assert_eq!(output, payload);
        drop(next_reservation);
        assert_eq!(pool.metrics().peak_staging_bytes, cap);
    });
}

#[test]
fn tight_budget_makes_progress_after_immediate_file_failure() {
    with_deadline(|| {
        let payload = vec![0x37; 96 * 1024];
        let broken = TestFile::compressed(&[&payload]);
        let available = TestFile::compressed(&[&payload]);
        let (mut discarded, mut output) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(2, 144 * 1024);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            file_close(broken.raw);
            queue.enqueue(&broken.request(0, discarded.as_mut_ptr() as usize, 22));
            queue.enqueue(&available.request(0, output.as_mut_ptr() as usize, 23));
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_FILE_HANDLE);
        assert_eq!(
            next_event(&events, |e| matches!(e, TestEvent::BeforeDecode(_))),
            TestEvent::BeforeDecode(2)
        );
        assert!(discarded.iter().all(|b| *b == 0));
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_started, 1);
    });
}

#[test]
fn cancellation_of_started_or_prepared_work_keeps_existing_results() {
    with_deadline(|| {
        let payload = vec![0x52; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut first, mut second, mut later) = (
            vec![0; payload.len()],
            vec![0; payload.len()],
            vec![0; payload.len()],
        );
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(2);
        let tag = 0x42;
        unsafe {
            queue.enqueue(&file.request(0, first.as_mut_ptr() as usize, tag));
            queue.enqueue(&file.request(0, second.as_mut_ptr() as usize, tag));
        }
        queue.status(&status, 0);
        queue.submit();
        await_later_preparation(&events);
        queue.cancel(tag);
        assert_eq!(status.result(0), E_PENDING);
        unsafe { queue.enqueue(&file.request(0, later.as_mut_ptr() as usize, tag)) };
        queue.status(&status, 1);
        queue.submit();

        release.send(()).unwrap();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(status.wait(1), S_OK);
        assert_eq!(first, payload);
        assert_eq!(second, payload);
        assert_eq!(later, payload);
        assert_eq!(pool.metrics().jobs_completed, 3);
    });
}

#[test]
fn staging_stays_charged_until_the_other_queue_finishes_retirement() {
    with_deadline(|| {
        let payload = vec![0x91; 96 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut first, mut second) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(2, 144 * 1024);
        let (hook1, events1, release) = gated_hook(TestEvent::BeforeRetire(1));
        let (hook2, events2) = event_hook();
        let q1 = TestQueue::new(Some(pool.clone()), Some(hook1));
        let q2 = TestQueue::new(Some(pool.clone()), Some(hook2));
        let status = TestStatus::new(2);
        unsafe { q1.enqueue(&file.request(0, first.as_mut_ptr() as usize, 1)) };
        q1.status(&status, 0);
        q1.submit();
        next_event(&events1, |e| *e == TestEvent::BeforeRetire(1));
        assert_eq!(pool.metrics().current_staging_bytes, payload.len());
        unsafe { q2.enqueue(&file.request(0, second.as_mut_ptr() as usize, 2)) };
        q2.status(&status, 1);
        q2.submit();
        assert_eq!(receive(&events2), TestEvent::BudgetWait);
        assert_eq!((status.result(0), status.result(1)), (E_PENDING, E_PENDING));

        release.send(()).unwrap();
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        assert_eq!(first, payload);
        assert_eq!(second, payload);
        let stats = pool.metrics();
        assert_eq!(stats.current_staging_bytes, 0);
        assert!(stats.peak_staging_bytes <= stats.budget_bytes);
        assert!(stats.budget_waits > 0);
    });
}

#[test]
fn failed_worker_task_reports_error_and_preserves_the_next_result() {
    with_deadline(|| {
        let payload = vec![0x46; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut discarded, mut output) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(1, TEST_BUDGET);
        let hook = Arc::new(|event| {
            if event == TestEvent::BeforeDecode(1) {
                panic!("test decoder task failure");
            }
        });
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(1);
        unsafe {
            queue.enqueue(&file.request(0, discarded.as_mut_ptr() as usize, 1));
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 2));
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_ABORT);
        assert!(discarded.iter().all(|b| *b == 0));
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

#[test]
fn parallel_decode_reports_corruption_and_zero_pads_the_next_request() {
    with_deadline(|| {
        let payload = vec![0x2b; 48 * 1024];
        let file = TestFile::new([
            (vec![0; 64], payload.len()),
            (
                miniz_oxide::deflate::compress_to_vec_zlib(&payload, 6),
                payload.len(),
            ),
        ]);
        let mut failed = vec![0x1d; payload.len()];
        let mut padded = vec![0x1d; payload.len() + 4096];
        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);
        let mut request = file.request(1, padded.as_mut_ptr() as usize, 2);
        request[0x18..0x1c].copy_from_slice(&(padded.len() as u32).to_le_bytes());
        request[0x34..0x38].copy_from_slice(&(payload.len() as u32).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, failed.as_mut_ptr() as usize, 1));
            queue.enqueue(&request);
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), E_ZLIB_DATA);
        assert!(failed.iter().all(|byte| *byte == 0x1d));
        assert_eq!(&padded[..payload.len()], payload);
        assert!(padded[payload.len()..].iter().all(|byte| *byte == 0));
        assert_eq!(pool.metrics().jobs_completed, 2);
    });
}

#[test]
fn sequential_file_input_reuses_its_high_water_allocation() {
    const SMALL_PAYLOAD: [u8; 4096] = [0x41; 4096];
    const LARGE_PAYLOAD: [u8; 16 * 1024] = [0x12; 16 * 1024];
    let file = TestFile::compressed(&[&SMALL_PAYLOAD, &LARGE_PAYLOAD]);
    let file_inner = unsafe { inner::<FileInner>(file.raw) };
    let mut output = vec![0u8; LARGE_PAYLOAD.len()];
    let dest = output.as_mut_ptr() as usize;
    let large_request = Request::parse(&file.request(1, dest, 1));
    let small_request = Request::parse(&file.request(0, dest, 2));
    assert!(large_request.source_size > small_request.source_size);
    let mut scratch = Vec::new();

    let result = unsafe { execute(&large_request, Some(file_inner), None, false, None, Some(&mut scratch)) };
    assert_eq!(result, Ok(()));
    assert_eq!(output, LARGE_PAYLOAD);
    assert!(scratch.len() >= large_request.source_size as usize);
    let high_water = (scratch.as_ptr(), scratch.len(), scratch.capacity());

    for (request, payload) in [(&small_request, SMALL_PAYLOAD.as_slice()), (&large_request, LARGE_PAYLOAD.as_slice())] {
        output.fill(0x5a);
        let result = unsafe { execute(request, Some(file_inner), None, false, None, Some(&mut scratch)) };
        assert_eq!(result, Ok(()));
        assert_eq!(&output[..payload.len()], payload);
        assert!(output[payload.len()..].iter().all(|&byte| byte == 0x5a));
        assert_eq!((scratch.as_ptr(), scratch.len(), scratch.capacity()), high_water);
    }
}

#[test]
fn an_oversized_sequential_file_input_does_not_grow_the_cache() {
    let payload = vec![0x8a; MAX_CACHED_FILE_INPUT + 1];
    let file = TestFile::new([(payload.clone(), payload.len() + 1)]);
    let file_inner = unsafe { inner::<FileInner>(file.raw) };
    let mut output = vec![0u8; payload.len()];
    let mut request = Request::parse(&file.request(0, output.as_mut_ptr() as usize, 1));
    request.options = 0;
    request.destination_size = request.source_size;
    let mut cached = vec![0u8; MAX_CACHED_FILE_INPUT];
    let capacity = cached.capacity();

    let result = unsafe { execute(&request, Some(file_inner), None, false, None, Some(&mut cached)) };
    assert_eq!(result, Ok(()));
    assert_eq!(output, payload);
    assert_eq!(cached.capacity(), capacity);
    assert!(cached.iter().all(|&byte| byte == 0));
}

#[test]
fn sequential_short_read_preserves_destination_and_the_next_request_completes() {
    with_deadline(|| {
        let payload = vec![0x47; 4096];
        let file = TestFile::compressed(&[&payload]);
        let mut warm = vec![0x3b; payload.len()];
        let mut output = vec![0x1d; payload.len()];
        let mut failed = vec![0x5a; payload.len()];
        let queue = TestQueue::new(None, None);
        let status = TestStatus::new(3);

        let warm_request = file.request(0, warm.as_mut_ptr() as usize, 1);
        let valid = file.request(0, output.as_mut_ptr() as usize, 3);
        let mut short = file.request(0, failed.as_mut_ptr() as usize, 2);
        short[0x30..0x34].copy_from_slice(&(file.chunks[0].1 + 1).to_le_bytes());
        unsafe { queue.enqueue(&warm_request) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&short) };
        queue.status(&status, 1);
        unsafe { queue.enqueue(&valid) };
        queue.status(&status, 2);
        queue.submit();

        assert_eq!(status.wait(0), S_OK);
        assert_eq!(status.wait(1), E_END_OF_FILE);
        assert_eq!(status.wait(2), S_OK);
        assert!(failed.iter().all(|&byte| byte == 0x5a));
        assert_eq!(warm, payload);
        assert_eq!(output, payload);
    });
}

#[test]
fn request_larger_than_staging_budget_uses_sequential_fallback() {
    with_deadline(|| {
        let payload = vec![0x54; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, 1024);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_started, 0);
        assert_eq!(pool.metrics().peak_staging_bytes, 0);
    });
}

#[test]
fn queue_close_waits_for_started_preparation() {
    with_deadline(|| {
        let payload = vec![0x3a; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        unsafe { queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 13)) };
        queue.submit();
        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));

        let raw_queue = queue.0 as usize;
        thread::scope(|scope| {
            let (send_closed, closed) = mpsc::channel();
            let close_worker = scope.spawn(move || {
                unsafe { queue_close(raw_queue as *mut c_void) };
                send_closed.send(()).unwrap();
            });
            wait_until(|| queue.inner().closed.load(Ordering::Acquire));
            assert!(matches!(closed.try_recv(), Err(mpsc::TryRecvError::Empty)));
            release.send(()).unwrap();
            receive(&closed);
            close_worker.join().unwrap();
        });

        assert!(events
            .try_iter()
            .all(|e| !matches!(e, TestEvent::Retired(_))));
        assert!(output.iter().all(|b| *b == 0));
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

#[test]
fn a_cancelled_refusal_after_parallel_work_keeps_status_successful() {
    with_deadline(|| {
        let payload = vec![0x36; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let mut output = vec![0; payload.len()];
        let mut refused_output = vec![0xCD; payload.len()];
        let status = TestStatus::new(1);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(test_pool(2, TEST_BUDGET)), Some(hook));
        let mut refused = file.request(0, refused_output.as_mut_ptr() as usize, 2);
        // BC2 is refused by the upstream decoder.
        refused[..8].copy_from_slice(&(2_u64 << BCPACK_SHIFT).to_le_bytes());
        unsafe {
            queue.enqueue(&file.request(0, output.as_mut_ptr() as usize, 1));
            queue.enqueue(&refused);
        }
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(receive(&events), TestEvent::BeforeDecode(1));
        queue.cancel(2);
        release.send(()).unwrap();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(queue.inner().errors.lock().unwrap().0, 0);
        assert_eq!(output, payload);
        assert!(refused_output.iter().all(|&byte| byte == 0xCD));
    });
}

#[test]
fn a_destination_decommitted_during_decode_fails_in_fifo_order() {
    use windows_sys::Win32::System::Memory::{
        VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE,
    };

    with_deadline(|| {
        let payload = vec![0x51; 64 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let destination = unsafe {
            VirtualAlloc(std::ptr::null(), payload.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        };
        assert!(!destination.is_null());
        let mut next = vec![0; payload.len()];
        let status = TestStatus::new(2);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(test_pool(2, TEST_BUDGET)), Some(hook));
        unsafe { queue.enqueue(&file.request(0, destination as usize, 1)) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&file.request(0, next.as_mut_ptr() as usize, 2)) };
        queue.status(&status, 1);
        queue.submit();
        // (the second request is started ahead of the status: its worker may get there first)
        next_event(&events, |e| *e == TestEvent::BeforeDecode(1));
        let decommitted = unsafe { VirtualFree(destination, payload.len(), MEM_DECOMMIT) };
        release.send(()).unwrap();
        assert_ne!(decommitted, 0);
        assert_eq!(status.wait(0), E_ACCESS_VIOLATION);
        assert_eq!(status.wait(1), S_OK);
        assert_eq!(next, payload);
        assert_ne!(unsafe { VirtualFree(destination, 0, MEM_RELEASE) }, 0);
    });
}

#[test]
fn the_pool_takes_every_file_request_it_can_hold_only_with_all() {
    let request = |options: u64, src: u32, dst: u32, intermediate: u32| Request {
        options,
        destination: 0x1000,
        destination_size: dst,
        source: 0x2000,
        source_size: src,
        intermediate_size: intermediate,
        ..Request::default()
    };
    let bc1 = 1u64 << BCPACK_SHIFT;
    let budget = 1 << 20;
    let zlib = request(ZLIB_BIT, 100, 400, 0);
    let zlib_pages = request(ZLIB_BIT | DEST_PHYS_PAGES_BIT, 100, 400, 0);
    let copy = request(0, 4096, 4096, 0);
    let packed = request(bc1, 64, 128, 0);
    let both = request(ZLIB_BIT | bc1, 40, 128, 64);
    // as the pool was: zlib into virtual memory, nothing else
    assert_eq!(plan(&zlib, false, budget).map(|p| (p.kind, p.stage1_len, p.cost)), Some((Kind::Zlib, 400, 100 + 400 + CODEC_STATE_BYTES)));
    for r in [&zlib_pages, &copy, &packed, &both] {
        assert_eq!(plan(r, false, budget), None, "{r:?}");
    }
    // with all: every kind, physical pages too, each charged what it holds at once
    assert_eq!(plan(&zlib_pages, true, budget).map(|p| p.kind), Some(Kind::Zlib));
    assert_eq!(plan(&copy, true, budget), Some(Plan { kind: Kind::Copy, stage1_len: 4096, cost: 4096 }));
    assert_eq!(plan(&packed, true, budget), Some(Plan { kind: Kind::Bcpack { zlib: false }, stage1_len: 128, cost: 64 + 128 }));
    assert_eq!(plan(&both, true, budget), Some(Plan { kind: Kind::Bcpack { zlib: true }, stage1_len: 64, cost: 40 + 64 + CODEC_STATE_BYTES + 128 }));
    // never: memory sources, the swizzle, BCPack without a decoder, more than the budget
    assert_eq!(plan(&request(SOURCE_MEMORY_BIT | ZLIB_BIT, 100, 400, 0), true, budget), None);
    assert_eq!(plan(&request(ZLIB_BIT | 1 << SWIZZLE_SHIFT, 100, 400, 0), true, budget), None);
    assert_eq!(plan(&request(2 << BCPACK_SHIFT, 64, 128, 0), true, budget), None);
    assert_eq!(plan(&copy, true, 4095), None);
    assert!(pool_all_enabled(None) && pool_all_enabled(Some("1")));
    assert!(!pool_all_enabled(Some("0")) && !pool_all_enabled(Some(" false ")));
    assert_eq!(pool_defaults(true, 12), (6, 128));
    assert_eq!(pool_defaults(true, 4), (4, 128));
    assert_eq!(pool_defaults(true, 64), (8, 128));
    assert_eq!(pool_defaults(false, 64), (4, 32));
}

#[test]
fn a_plain_read_goes_through_the_pool() {
    with_deadline(|| {
        let payload: Vec<u8> = (0..40 * 1024u32).map(|i| (i * 7 + 3) as u8).collect();
        let file = TestFile::plain([(payload.clone(), payload.len())]);
        let mut output = vec![0u8; payload.len()];
        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(1);
        unsafe { queue.enqueue(&file.request_with(0, output.as_mut_ptr() as usize, 1, 0)) };
        queue.status(&status, 0);
        queue.submit();
        assert_eq!(status.wait(0), S_OK);
        assert_eq!(output, payload);
        assert_eq!(pool.metrics().jobs_completed, 1);
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

/// BCPack alone and after zlib through the pool: the same answer as the queue thread's `execute`
/// and the decoder give, written only when it unpacks (a fixture of `tests/data/bcpack` when it is
/// there, and bytes that are not a stream). With no IntermediateSize the inflated stream may be no
/// larger than the destination, so a stream longer than its blocks fails after zlib (E_ZLIB_DATA).
#[test]
fn bcpack_requests_through_the_pool_match_the_decoder() {
    with_deadline(|| {
        let fixture = std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/data/bcpack/bc1-16-1.bin")).ok();
        let junk: Vec<u8> = (0..194u8).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
        let mut streams: Vec<(Vec<u8>, usize)> = vec![(junk, 136)];
        if let Some(f) = fixture {
            streams.push((f, 16 * 8));
        }
        let bc1 = 1u64 << BCPACK_SHIFT;
        // (options, file bytes, destination size, the blocks or the request's error)
        let mut cases = Vec::new();
        for (stream, n) in &streams {
            let want = crate::hle::bcpack::decode(1, stream, *n).map_err(|_| E_DECOMPRESSION);
            let after_zlib = if stream.len() > *n { Err(E_ZLIB_DATA) } else { want.clone() };
            cases.push((bc1, stream.clone(), *n, want));
            cases.push((bc1 | ZLIB_BIT, miniz_oxide::deflate::compress_to_vec_zlib(stream, 6), *n, after_zlib));
        }
        let file = TestFile::plain(cases.iter().map(|c| (c.1.clone(), c.2)));
        // the same requests through the pool and on a queue thread of its own
        let run = |pool: Option<Arc<DecompressPool>>| {
            let queue = TestQueue::new(pool, None);
            let status = TestStatus::new(cases.len() as u32);
            let mut outputs: Vec<Vec<u8>> = cases.iter().map(|c| vec![0xCD; c.2 + 64]).collect();
            for (k, (c, out)) in cases.iter().zip(outputs.iter_mut()).enumerate() {
                let mut r = file.request_with(k, out.as_mut_ptr() as usize, k as u64, c.0);
                r[0x18..0x1c].copy_from_slice(&(c.2 as u32).to_le_bytes());
                unsafe { queue.enqueue(&r) };
                queue.status(&status, k as u32);
            }
            queue.submit();
            let results: Vec<HRESULT> = (0..cases.len() as u32).map(|k| status.wait(k)).collect();
            drop(queue);
            (results, outputs)
        };
        let pool = test_pool(2, TEST_BUDGET);
        let (results, outputs) = run(Some(pool.clone()));
        for (k, ((c, out), hr)) in cases.iter().zip(&outputs).zip(&results).enumerate() {
            match &c.3 {
                Ok(blocks) => {
                    assert_eq!(*hr, S_OK, "case {k}");
                    assert_eq!(&out[..c.2], &blocks[..], "case {k}");
                }
                Err(e) => {
                    assert_eq!(*hr, *e, "case {k}");
                    assert!(out[..c.2].iter().all(|&b| b == 0xCD), "case {k}: a failed request writes nothing");
                }
            }
            assert!(out[c.2..].iter().all(|&b| b == 0xCD), "case {k}: nothing past the destination");
        }
        assert_eq!(pool.metrics().jobs_completed, cases.len());
        assert_eq!(pool.metrics().current_staging_bytes, 0);
        assert_eq!(run(None), (results, outputs), "the queue thread answers as the pool");
    });
}

/// A status between two requests: the second is read and decoded while the first still decodes
/// (with the look-ahead), and both retire and the statuses complete in queue order.
#[test]
fn a_status_between_requests_does_not_hold_back_the_next_request() {
    with_deadline(|| {
        let first = vec![0x11; 48 * 1024];
        let second = vec![0x22; 48 * 1024];
        let file = TestFile::compressed(&[&first, &second]);
        let (mut out_first, mut out_second) = (vec![0; first.len()], vec![0; second.len()]);
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(2);
        unsafe { queue.enqueue(&file.request(0, out_first.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&file.request(1, out_second.as_mut_ptr() as usize, 2)) };
        queue.status(&status, 1);
        queue.submit();

        await_later_preparation(&events);
        assert_eq!((status.result(0), status.result(1)), (E_PENDING, E_PENDING));
        assert!(out_second.iter().all(|&b| b == 0), "nothing is written before its turn");
        release.send(()).unwrap();
        for seq in 1..=2 {
            assert_eq!(next_event(&events, |e| matches!(e, TestEvent::Retired(_))), TestEvent::Retired(seq));
        }
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        assert_eq!(out_first, first);
        assert_eq!(out_second, second);
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

/// Without `XCL_DS_POOL_ALL` a status still waits for every request before it, and the request
/// after it starts only then (the pool as it was).
#[test]
fn without_all_a_status_drains_the_pool_first() {
    with_deadline(|| {
        let first = vec![0x31; 48 * 1024];
        let second = vec![0x42; 48 * 1024];
        let file = TestFile::compressed(&[&first, &second]);
        let (mut out_first, mut out_second) = (vec![0; first.len()], vec![0; second.len()]);
        let pool = test_pool_with(2, TEST_BUDGET, false);
        let (hook, events) = event_hook();
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(2);
        unsafe { queue.enqueue(&file.request(0, out_first.as_mut_ptr() as usize, 1)) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&file.request(1, out_second.as_mut_ptr() as usize, 2)) };
        queue.status(&status, 1);
        queue.submit();
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        drop(queue);
        let events: Vec<_> = events.try_iter().collect();
        let at = |e: TestEvent| events.iter().position(|x| *x == e).unwrap();
        assert!(at(TestEvent::Retired(1)) < at(TestEvent::BeforeDecode(2)), "{events:?}");
        assert_eq!(out_first, first);
        assert_eq!(out_second, second);
    });
}

/// A request started ahead of a status that is still to complete is dropped, without an error,
/// when the title cancels it before its turn; one started with nothing before it is not.
#[test]
fn a_request_started_ahead_is_dropped_when_cancelled_before_its_turn() {
    with_deadline(|| {
        let payload = vec![0x5c; 48 * 1024];
        let file = TestFile::compressed(&[&payload]);
        let (mut first, mut ahead) = (vec![0; payload.len()], vec![0; payload.len()]);
        let pool = test_pool(2, TEST_BUDGET);
        let (hook, events, release) = gated_hook(TestEvent::BeforeDecode(1));
        let queue = TestQueue::new(Some(pool.clone()), Some(hook));
        let status = TestStatus::new(2);
        unsafe { queue.enqueue(&file.request(0, first.as_mut_ptr() as usize, 0x10)) };
        queue.status(&status, 0);
        unsafe { queue.enqueue(&file.request(0, ahead.as_mut_ptr() as usize, 0x20)) };
        queue.status(&status, 1);
        queue.submit();
        await_later_preparation(&events);
        queue.cancel(0x20);
        queue.cancel(0x10);
        release.send(()).unwrap();
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        assert_eq!(first, payload, "started with nothing before it: kept");
        assert!(ahead.iter().all(|&b| b == 0), "started ahead and cancelled before its turn: dropped");
        assert_eq!(queue.inner().errors.lock().unwrap().0, 0);
        assert_eq!(pool.metrics().current_staging_bytes, 0);
    });
}

/// Plain and zlib requests into physical pages through the pool, the page list read when they
/// retire.
#[test]
fn requests_into_physical_pages_go_through_the_pool() {
    use crate::hle::kernelx::{AllocateTitlePhysicalPages, FreeTitlePhysicalPages, MapTitlePhysicalPages, PHYS_PAGE_SIZE};
    if crate::gpu::uma::get().is_none() {
        return;
    }
    with_deadline(|| unsafe {
        let mut count = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(AllocateTitlePhysicalPages(null_mut(), 0, &mut count, pages.as_mut_ptr()), 1);
        let reserved = windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            2 * PHYS_PAGE_SIZE,
            windows_sys::Win32::System::Memory::MEM_RESERVE,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        );
        assert!(!reserved.is_null());
        assert_eq!(MapTitlePhysicalPages(reserved, 2, 0, 4, pages.as_mut_ptr()), reserved);

        let plain: Vec<u8> = (0..0x1800u32).map(|i| (i * 13 + 5) as u8).collect();
        let packed = vec![0x6e; 0x3000];
        let file = TestFile::plain([(plain.clone(), plain.len()), (miniz_oxide::deflate::compress_to_vec_zlib(&packed, 6), packed.len())]);
        let pool = test_pool(2, TEST_BUDGET);
        let queue = TestQueue::new(Some(pool.clone()), None);
        let status = TestStatus::new(2);
        // the plain bytes across the end of the first page, the zlib ones at the second's start
        let page_off = (PHYS_PAGE_SIZE - 0x800) as u16;
        let first = Box::new([pages[0], pages[1]]);
        let second = Box::new([pages[1]]);
        let mut r = file.request_with(0, first.as_ptr() as usize, 1, DEST_PHYS_PAGES_BIT);
        r[0x10..0x12].copy_from_slice(&page_off.to_le_bytes());
        queue.enqueue(&r);
        queue.status(&status, 0);
        let mut r = file.request_with(1, second.as_ptr() as usize, 2, DEST_PHYS_PAGES_BIT | ZLIB_BIT);
        r[0x10..0x12].copy_from_slice(&0x1000u16.to_le_bytes());
        queue.enqueue(&r);
        queue.status(&status, 1);
        queue.submit();
        assert_eq!((status.wait(0), status.wait(1)), (S_OK, S_OK));
        let at = |off: usize, len: usize| std::slice::from_raw_parts((reserved as *const u8).add(off), len);
        assert_eq!(at(page_off as usize, plain.len()), &plain[..]);
        assert_eq!(at(PHYS_PAGE_SIZE + 0x1000, packed.len()), &packed[..]);
        assert_eq!(pool.metrics().jobs_completed, 2);

        drop(queue);
        MapTitlePhysicalPages(reserved, 2, 0, 4, null_mut());
        windows_sys::Win32::System::Memory::VirtualFree(reserved, 0, windows_sys::Win32::System::Memory::MEM_RELEASE);
        assert_eq!(FreeTitlePhysicalPages(null_mut(), 2, pages.as_mut_ptr()), 1);
    });
}

#[test]
fn the_pool_line_counts_what_changed() {
    let before = [0u64; STATS];
    assert_eq!(line(&before, &before), None);
    let mut now = before;
    now[Stat::Copy as usize] = 3;
    now[Stat::Bcpack as usize] = 2;
    now[Stat::Pages as usize] = 4;
    now[Stat::Inline as usize] = 1;
    now[Stat::WaitUs as usize] = 2500;
    let l = line(&now, &before).unwrap();
    assert!(l.starts_with("5 requests prepared by the workers (3 plain, 0 zlib, 2 BCPack; 4 into physical pages, 0 ahead of a status, signal or event still to run, 0 from high"), "{l}");
    assert!(l.contains("1 run on the queue thread") && l.contains("waited 2.5 ms for workers;"), "{l}");
    let mut checks = before;
    checks[Stat::WsChecks as usize] = 7;
    checks[Stat::QueryChecks as usize] = 2;
    checks[Stat::QueryUs as usize] = 40_000;
    let l = line(&checks, &before).unwrap();
    assert!(l.ends_with("destinations checked 7 times in the working set, 2 by VirtualQuery (40.0 ms)"), "{l}");
}

#[test]
fn work_goes_by_lane_highest_first_and_in_order_within_one() {
    assert_eq!((lane(-1, true), lane(0, true), lane(1, true), lane(2, true)), (0, 1, 2, 3));
    assert_eq!((lane(2, false), lane(-1, false)), (0, 0), "one FIFO without XCL_DS_PRIORITY");
    let mut lanes = Lanes::new();
    assert!(lanes.is_empty());
    for (l, item) in [(1, 'a'), (0, 'b'), (3, 'c'), (1, 'd'), (2, 'e'), (3, 'f')] {
        lanes.push(l, item);
    }
    let order: Vec<_> = std::iter::from_fn(|| lanes.pop()).collect();
    assert_eq!(order, vec![(3, 'c'), (3, 'f'), (2, 'e'), (1, 'a'), (1, 'd'), (0, 'b')]);
    assert!(lanes.is_empty());
    // one lane: first in, first out
    let mut one = Lanes::new();
    (0..5).for_each(|k| one.push(lane(k % 3, false), k));
    assert_eq!(std::iter::from_fn(|| one.pop()).map(|(_, k)| k).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
}

#[test]
fn low_and_normal_queues_leave_a_quarter_of_the_staging_to_high_ones() {
    assert_eq!((budget_limit(1000, -1, true), budget_limit(1000, 0, true)), (750, 750));
    assert_eq!((budget_limit(1000, 1, true), budget_limit(1000, 2, true)), (1000, 1000));
    assert_eq!(budget_limit(1000, 0, false), 1000);
    assert!(priority_enabled(None) && !priority_enabled(Some("0")));
    let pool = DecompressPool::new(1, 1000, true, true).unwrap();
    let budget = &pool.shared.budget;
    let normal = budget.try_reserve(700, 750).unwrap();
    assert!(budget.try_reserve(100, 750).is_none(), "a normal queue stops at three quarters");
    let high = budget.try_reserve(300, 1000).unwrap();
    assert!(budget.try_reserve(1, 1000).is_none(), "nobody goes past the budget");
    drop((normal, high));
    assert_eq!(*budget.used.lock().unwrap(), 0);
}

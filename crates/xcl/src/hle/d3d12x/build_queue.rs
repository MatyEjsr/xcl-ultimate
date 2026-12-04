//! Priority queue shared by pipeline-preparation workers.
//!
//! PSO preparation uses worker bands so background preloads cannot occupy the workers reserved
//! for builds that the title will need soon.

#![allow(dead_code)] // Some operations are seams for the following preparation changes.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};

pub(super) type Work = Box<dyn FnOnce() + Send + 'static>;

/// A queued `Foreground` job's rank among the ones a worker picks from (`Inner::scan`; higher
/// goes first), asked under the queue's lock: it may take no lock.
pub(super) type Score = Box<dyn Fn() -> u64 + Send + 'static>;

/// A place at the compile gate for a job a gated worker is about to take (`Worker::gate`,
/// `compile_gate::reserve_place`): None while the gate has no room for it.
pub(super) type Reserve = fn(crate::compile_gate::Class) -> Option<crate::compile_gate::Ticket>;

/// How long a gated worker idle with a job it could not take a place for waits before it looks
/// again, if no place that goes back wakes it first (`compile_gate::on_release`).
const GATE_LOOK: std::time::Duration = std::time::Duration::from_millis(50);

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub(super) enum Priority {
    Speculative,
    Preload,
    BoundSoon,
    Foreground,
}

impl Priority {
    const COUNT: usize = 4;

    fn index(self) -> usize {
        self as usize
    }
}

/// Jobs of the `Speculative` and `Preload` bands are taken only while the compile gate has room
/// for a background build (`compile_gate::throttles`): a preload worker that took one with RAM
/// short only waited at the gate holding it. `BoundSoon` and `Foreground` are never held here.
fn background_bands_open() -> bool {
    !crate::compile_gate::throttles() || crate::compile_gate::background_open()
}

fn queue_stall_kind(priority: Priority) -> crate::stall::StallKind {
    match priority {
        Priority::Speculative | Priority::Preload => crate::stall::StallKind::PipelineQueueSpeculative,
        Priority::BoundSoon | Priority::Foreground => crate::stall::StallKind::PipelineQueueDemand,
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct JobId(u64);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum JobStatus {
    Queued,
    Running,
    Complete,
    Cancelled,
    Panicked,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) struct RankedPreloadSnapshot {
    pub(super) submissions: u64,
    pub(super) started: u64,
    pub(super) promoted: u64,
}

struct RankedPreloadCounters {
    submissions: AtomicU64,
    started: AtomicU64,
    promoted: AtomicU64,
}

impl RankedPreloadCounters {
    const fn new() -> Self {
        Self {
            submissions: AtomicU64::new(0),
            started: AtomicU64::new(0),
            promoted: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> RankedPreloadSnapshot {
        RankedPreloadSnapshot {
            submissions: self.submissions.load(Ordering::Relaxed),
            started: self.started.load(Ordering::Relaxed),
            promoted: self.promoted.load(Ordering::Relaxed),
        }
    }
}

impl JobStatus {
    fn terminal(self) -> bool {
        matches!(self, Self::Complete | Self::Cancelled | Self::Panicked)
    }
}

struct Completion {
    status: Mutex<JobStatus>,
    changed: Condvar,
}

impl Completion {
    fn new() -> Self {
        Self { status: Mutex::new(JobStatus::Queued), changed: Condvar::new() }
    }

    fn set(&self, status: JobStatus) {
        *self.status.lock().unwrap_or_else(|e| e.into_inner()) = status;
        self.changed.notify_all();
    }

    fn get(&self) -> JobStatus {
        *self.status.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait(&self) -> JobStatus {
        let mut status = self.status.lock().unwrap_or_else(|e| e.into_inner());
        while !status.terminal() {
            status = self.changed.wait(status).unwrap_or_else(|e| e.into_inner());
        }
        *status
    }
}

#[derive(Clone)]
pub(super) struct JobHandle {
    id: JobId,
    queue: Weak<Inner>,
    completion: Arc<Completion>,
}

impl JobHandle {
    pub(super) fn id(&self) -> JobId {
        self.id
    }

    pub(super) fn status(&self) -> JobStatus {
        self.completion.get()
    }

    pub(super) fn wait(&self) -> JobStatus {
        self.completion.wait()
    }

    /// Raise this queued job to `priority`. Running and completed jobs cannot be promoted.
    pub(super) fn promote(&self, priority: Priority) -> bool {
        self.queue.upgrade().is_some_and(|q| q.promote(self.id, priority))
    }

    /// Put this queued job at the head of the `Foreground` band, after the other jobs a title
    /// thread waits for (`waited`), or take it back out to the head of the rest of the band.
    /// Running and completed jobs cannot be moved.
    pub(super) fn set_waited(&self, waited: bool) -> bool {
        self.queue.upgrade().is_some_and(|q| q.set_waited(self.id, waited))
    }

    /// This queued job's band and the jobs queued before it (None: not queued): those of higher
    /// bands and the ones a worker takes before it in its band (in the Preload band, the older
    /// ones: approximately).
    pub(super) fn place(&self) -> Option<(Priority, usize)> {
        let q = self.queue.upgrade()?;
        let state = q.state.lock().unwrap_or_else(|e| e.into_inner());
        let band = state.jobs.get(&self.id)?.priority;
        let higher = state.jobs.values().filter(|job| job.priority > band).count();
        let same = match band {
            Priority::Preload => state.jobs.iter().filter(|(id, job)| job.priority == band && **id < self.id).count(),
            Priority::Foreground => match state.before(&state.waited, band, self.id) {
                (n, true) => n,
                (n, false) => n + state.before(&state.ready[band.index()], band, self.id).0,
            },
            _ => state.before(&state.ready[band.index()], band, self.id).0,
        };
        Some((band, higher + same))
    }

    /// Put this queued `Foreground` job nobody waits for at the head of the rest of its band,
    /// after the others touched in the same `frame` (in the order they were): it was used in
    /// `frame` (`pso_async::Build::touch`), so its build goes before those of pipelines used
    /// longer ago. False: not queued, waited for (already ahead), or of another band.
    pub(super) fn touch(&self, frame: u64) -> bool {
        self.queue.upgrade().is_some_and(|q| q.touch(self.id, frame))
    }

    /// Cancel this job only if no worker has started it.
    pub(super) fn cancel(&self) -> bool {
        self.queue.upgrade().is_some_and(|q| q.cancel(self.id))
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Ticket {
    id: JobId,
    generation: u64,
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct PreloadTicket {
    unranked: bool,
    rank: usize,
    sequence: u64,
    ticket: Ticket,
}

struct Job {
    priority: Priority,
    /// in `State::waited`: a title thread waits for it
    waited: bool,
    preload_rank: Option<usize>,
    generation: u64,
    previous_queue_wait: Option<crate::stall::DeferredDuration>,
    queue_wait: Option<crate::stall::DeferredSpan>,
    /// its rank (`Score`; None: 0)
    score: Option<Score>,
    work: Work,
    completion: Arc<Completion>,
}

struct ReadyJob {
    priority: Priority,
    previous_queue_wait: Option<crate::stall::DeferredDuration>,
    queue_wait: Option<crate::stall::DeferredDuration>,
    work: Work,
    completion: Arc<Completion>,
}

impl ReadyJob {
    fn publish_queue_wait(self) -> (Work, Arc<Completion>) {
        if let Some(wait) = self.previous_queue_wait {
            wait.finish(crate::stall::StallKind::PipelineQueueSpeculative);
        }
        if let Some(wait) = self.queue_wait {
            wait.finish(queue_stall_kind(self.priority));
        }
        (self.work, self.completion)
    }
}

struct State {
    next_id: u64,
    next_sequence: u64,
    stopped: bool,
    jobs: HashMap<JobId, Job>,
    ready: [VecDeque<Ticket>; Priority::COUNT],
    preload_ready: BinaryHeap<Reverse<PreloadTicket>>,
    /// the `Foreground` jobs a title thread waits for, taken before the rest of that band
    waited: VecDeque<Ticket>,
    /// (`Inner::touch`) the frame of the last touch and the tickets put at the head of the
    /// `Foreground` lane in it: the next one of that frame goes after them
    touched: (u64, usize),
    /// jobs of the `BoundSoon` and `Foreground` bands in `jobs` (`Inner::used_queued`)
    used_jobs: usize,
}

impl State {
    fn push(&mut self, priority: Priority, ticket: Ticket, preload_rank: Option<usize>) {
        if priority == Priority::Preload {
            self.next_sequence = self.next_sequence.checked_add(1).expect("build queue sequence overflow");
            self.preload_ready.push(Reverse(PreloadTicket {
                unranked: preload_rank.is_none(),
                rank: preload_rank.unwrap_or(0),
                sequence: self.next_sequence,
                ticket,
            }));
        } else {
            self.ready[priority.index()].push_back(ticket);
        }
    }

    fn pop(&mut self, priority: Priority) -> Option<Ticket> {
        if priority == Priority::Preload {
            self.preload_ready.pop().map(|ticket| ticket.0.ticket)
        } else if priority == Priority::Foreground {
            self.waited.pop_front().or_else(|| {
                // (the tickets touched in this frame begin one place nearer the head)
                self.touched.1 = self.touched.1.saturating_sub(1);
                self.ready[priority.index()].pop_front()
            })
        } else {
            self.ready[priority.index()].pop_front()
        }
    }

    /// Whether `ticket` is its job's current one in `band`'s lane (not stale).
    fn live(&self, ticket: &Ticket, band: Priority) -> bool {
        self.jobs.get(&ticket.id).is_some_and(|job| job.priority == band && job.generation == ticket.generation)
    }

    /// Where in `band`'s lane (not `Preload`'s) the ticket a worker takes next is, stale tickets
    /// ahead of it dropped: the head, or with `scan` (`Inner::scan`) the highest scored of the
    /// first `scan` live tickets, the first of equal ones (None: no live ticket).
    fn pick(&mut self, band: Priority, scan: usize) -> Option<usize> {
        while let Some(ticket) = self.ready[band.index()].front().copied() {
            if self.live(&ticket, band) {
                break;
            }
            self.remove_at(band, 0);
        }
        if self.ready[band.index()].is_empty() {
            return None;
        }
        if scan <= 1 {
            return Some(0);
        }
        let mut best: Option<(usize, u64)> = None;
        let mut seen = 0;
        for (at, ticket) in self.ready[band.index()].iter().enumerate() {
            if seen == scan {
                break;
            }
            let Some(job) = self.jobs.get(&ticket.id).filter(|job| job.priority == band && job.generation == ticket.generation) else { continue };
            seen += 1;
            let score = job.score.as_ref().map_or(0, |score| score());
            if best.is_none_or(|(_, top)| score > top) {
                best = Some((at, score));
            }
        }
        best.map(|(at, _)| at)
    }

    /// Takes the ticket at `at` out of `band`'s lane (not `Preload`'s), keeping the tickets
    /// touched in this frame counted (`touched`).
    fn remove_at(&mut self, band: Priority, at: usize) -> Option<Ticket> {
        if band == Priority::Foreground && at < self.touched.1 {
            self.touched.1 -= 1;
        }
        self.ready[band.index()].remove(at)
    }

    /// A job of `priority` went into or out of `jobs` (`used_jobs`).
    fn count_used(&mut self, priority: Priority, added: bool) {
        if priority >= Priority::BoundSoon {
            self.used_jobs = if added { self.used_jobs + 1 } else { self.used_jobs.saturating_sub(1) };
        }
    }

    /// The live tickets of `band` in `lane` before job `id`'s, and whether its ticket is there.
    fn before(&self, lane: &VecDeque<Ticket>, band: Priority, id: JobId) -> (usize, bool) {
        let mut n = 0;
        for ticket in lane {
            let job = self.jobs.get(&ticket.id).filter(|job| job.priority == band && job.generation == ticket.generation);
            if job.is_some() {
                if ticket.id == id {
                    return (n, true);
                }
                n += 1;
            }
        }
        (n, false)
    }
}

struct Inner {
    state: Mutex<State>,
    ranked_preloads: RankedPreloadCounters,
    preload_changed: Condvar,
    foreground_changed: Condvar,
    all_changed: Condvar,
    /// (`BuildQueue::waited_worker`) a job went to the waited lane; only the waited-lane workers
    /// wait on it, so a `notify_one` meant for a band's worker is never taken by one of them
    waited_changed: Condvar,
    /// waited-lane workers idle now (`BuildQueue::waited_idle`)
    waited_idle: AtomicUsize,
    /// where the queue keeps its count of `BoundSoon` and `Foreground` jobs (`State::used_jobs`,
    /// `compile_gate::USED_QUEUED`; None: kept nowhere)
    used_queued: Option<&'static AtomicUsize>,
    /// a worker takes the `Foreground` job (after the waited lane) of the highest `Score` among
    /// the first `scan` (`State::pick`; 0: the head, in touch order)
    scan: usize,
}

/// What `Inner::take_ready` found.
enum Take {
    /// a job, and its place at the compile gate when taken by a gated worker
    Job(ReadyJob, Option<crate::compile_gate::Ticket>),
    /// none to take
    Empty,
    /// a job a gated worker had no place at the compile gate for, left queued
    Held,
}

impl Inner {
    /// The count of `BoundSoon` and `Foreground` jobs changed (under the queue's lock).
    fn publish_used(&self, state: &State) {
        if let Some(count) = self.used_queued {
            count.store(state.used_jobs, Ordering::Release);
        }
    }

    fn changed(&self, low: Priority, high: Priority) -> &Condvar {
        if high <= Priority::Preload {
            &self.preload_changed
        } else if low >= Priority::BoundSoon {
            &self.foreground_changed
        } else {
            &self.all_changed
        }
    }

    fn wake(&self, priority: Priority) {
        if priority <= Priority::Preload {
            self.preload_changed.notify_one();
        } else {
            self.foreground_changed.notify_one();
        }
        self.all_changed.notify_one();
    }

    fn promote(&self, id: JobId, priority: Priority) -> bool {
        // Stop admission at the authoritative transition, then wake the accepted work before
        // publishing timing. Reporting must never delay a worker that can now take the job.
        let admission = crate::stall::deferred_span();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = state.jobs.get_mut(&id) else {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return false;
        };
        if priority <= job.priority {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return true;
        }
        let ranked_preload = job.priority == Priority::Preload && job.preload_rank.is_some();
        let cross_band = queue_stall_kind(job.priority) != queue_stall_kind(priority);
        let was = job.priority;
        job.priority = priority;
        job.generation += 1;
        let ticket = Ticket { id, generation: job.generation };
        let preload_rank = job.preload_rank;
        state.push(priority, ticket, preload_rank);
        if was < Priority::BoundSoon {
            state.count_used(priority, true);
            self.publish_used(&state);
        }
        if ranked_preload {
            self.ranked_preloads.promoted.fetch_add(1, Ordering::Relaxed);
        }
        if cross_band {
            let job = state.jobs.get_mut(&id).unwrap();
            // Admission legitimately overlaps the old band's residence until this promotion is
            // accepted. The new band's residence starts only after admission itself has stopped.
            job.previous_queue_wait = job.queue_wait.take().map(crate::stall::DeferredSpan::stop);
        }
        let admission = admission.map(crate::stall::DeferredSpan::stop);
        if cross_band {
            state.jobs.get_mut(&id).unwrap().queue_wait = crate::stall::deferred_span();
        }
        drop(state);
        self.wake(priority);
        if let Some(admission) = admission {
            admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
        }
        true
    }

    /// (`JobHandle::set_waited`) A job taken out keeps its band at its head: it was wanted last.
    fn set_waited(&self, id: JobId, waited: bool) -> bool {
        if waited && !self.promote(id, Priority::Foreground) {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = state.jobs.get_mut(&id) else { return false };
        if job.waited == waited || job.priority != Priority::Foreground {
            return true;
        }
        job.waited = waited;
        job.generation += 1;
        let ticket = Ticket { id, generation: job.generation };
        if waited {
            state.waited.push_back(ticket);
        } else {
            state.ready[Priority::Foreground.index()].push_front(ticket);
            // (the tickets touched in this frame begin one place further from the head)
            if state.touched.1 > 0 {
                state.touched.1 += 1;
            }
        }
        drop(state);
        if waited {
            // (all: a woken helper may retire without taking it, and the job must not wait for
            // the next submit)
            self.foreground_changed.notify_all();
            self.all_changed.notify_one();
            self.waited_changed.notify_one();
        }
        true
    }

    /// (`JobHandle::touch`) A new ticket at the head of the `Foreground` lane; its old one goes
    /// stale (the generation), and stale tickets are dropped once they outnumber the jobs.
    fn touch(&self, id: JobId, frame: u64) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = state.jobs.get_mut(&id) else { return false };
        if job.priority != Priority::Foreground || job.waited {
            return false;
        }
        job.generation += 1;
        let ticket = Ticket { id, generation: job.generation };
        let lane = Priority::Foreground.index();
        if state.touched.0 != frame {
            state.touched = (frame, 0);
        }
        let at = state.touched.1.min(state.ready[lane].len());
        state.ready[lane].insert(at, ticket);
        state.touched.1 = at + 1;
        if state.ready[lane].len() > 2 * state.jobs.len() + 64 {
            let State { ready, jobs, touched, .. } = &mut *state;
            let (front, mut at, mut kept) = (touched.1, 0, 0);
            ready[lane].retain(|t| {
                let keep = jobs.get(&t.id).is_some_and(|job| {
                    job.priority == Priority::Foreground && !job.waited && job.generation == t.generation
                });
                if keep && at < front {
                    kept += 1;
                }
                at += 1;
                keep
            });
            touched.1 = kept;
        }
        true
    }

    fn cancel(&self, id: JobId) -> bool {
        let job = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let job = state.jobs.remove(&id);
            if let Some(job) = &job {
                state.count_used(job.priority, false);
                self.publish_used(&state);
            }
            job
        };
        if let Some(job) = job {
            job.completion.set(JobStatus::Cancelled);
            true
        } else {
            false
        }
    }

    /// The next job of the bands `low` through `high`; a gated worker's (`gate`) only with a place
    /// at the compile gate for it, taken under this lock (`take_reserved`).
    fn take_ready(&self, state: &mut State, low: Priority, high: Priority, gate: Option<Reserve>) -> Take {
        // (asked once a background band is reached: `background_bands_open`)
        let mut background_open = None;
        for priority in (low.index()..=high.index()).rev() {
            let priority = match priority {
                0 => Priority::Speculative,
                1 => Priority::Preload,
                2 => Priority::BoundSoon,
                _ => Priority::Foreground,
            };
            if priority <= Priority::Preload && !*background_open.get_or_insert_with(background_bands_open) {
                break;
            }
            if let Some(reserve) = gate.filter(|_| priority >= Priority::BoundSoon) {
                match self.take_reserved(state, priority, reserve) {
                    Take::Empty => continue,
                    taken => return taken,
                }
            }
            if priority == Priority::Foreground && self.scan > 1 {
                while let Some(ticket) = state.waited.pop_front() {
                    if let Some(job) = self.accept(state, ticket, priority) {
                        return Take::Job(job, None);
                    }
                }
                if let Some(at) = state.pick(priority, self.scan) {
                    let ticket = state.remove_at(priority, at).expect("a picked ticket is there");
                    if let Some(job) = self.accept(state, ticket, priority) {
                        return Take::Job(job, None);
                    }
                }
                continue;
            }
            while let Some(ticket) = state.pop(priority) {
                if let Some(job) = self.accept(state, ticket, priority) {
                    return Take::Job(job, None);
                }
            }
        }
        Take::Empty
    }

    /// (`XCL_PSO_TAKE_AT_GATE`) The next job of `band` (`BoundSoon` or `Foreground`), taken only
    /// with a place at the compile gate (`reserve_place`): a job a title thread waits for (the waited
    /// lane) as a wanted build, which always has one; the others as used builds, left queued
    /// (`Take::Held`) while the gate has no room. Stale tickets ahead of it are dropped; nothing
    /// is reserved when there is no job (a place reserved and not used would wake another idle
    /// worker when it goes back, and that one the next: `compile_gate::Ticket::unused`).
    fn take_reserved(&self, state: &mut State, band: Priority, reserve: Reserve) -> Take {
        use crate::compile_gate::Class;
        if band == Priority::Foreground {
            while let Some(ticket) = state.waited.front().copied() {
                if !state.live(&ticket, band) {
                    state.waited.pop_front();
                    continue;
                }
                let Some(place) = reserve(Class::Wanted) else { return Take::Held };
                state.waited.pop_front();
                return self.accept_reserved(state, ticket, band, place);
            }
        }
        // (in the `Foreground` band the highest scored of the first `scan`: `State::pick`)
        let scan = if band == Priority::Foreground { self.scan } else { 0 };
        let Some(at) = state.pick(band, scan) else { return Take::Empty };
        let Some(place) = reserve(Class::Used) else { return Take::Held };
        let ticket = state.remove_at(band, at).expect("a picked ticket is there");
        self.accept_reserved(state, ticket, band, place)
    }

    /// `accept` of a live ticket with its place at the compile gate.
    fn accept_reserved(&self, state: &mut State, ticket: Ticket, band: Priority, place: crate::compile_gate::Ticket) -> Take {
        match self.accept(state, ticket, band) {
            Some(job) => Take::Job(job, Some(place)),
            None => {
                // (not reached: the ticket was live under this lock)
                place.unused();
                Take::Empty
            }
        }
    }

    /// The job of `ticket`, taken from `priority`'s lane, unless the ticket went stale.
    fn accept(&self, state: &mut State, ticket: Ticket, priority: Priority) -> Option<ReadyJob> {
        let current = state.jobs.get(&ticket.id).is_some_and(|job| {
            job.priority == priority && job.generation == ticket.generation
        });
        if !current {
            return None;
        }
        let mut job = state.jobs.remove(&ticket.id).unwrap();
        state.count_used(job.priority, false);
        self.publish_used(state);
        if priority == Priority::Preload && job.preload_rank.is_some() {
            self.ranked_preloads.started.fetch_add(1, Ordering::Relaxed);
        }
        // Dequeue acceptance is the end of priority-band residence. Stop the clock
        // while the queue state is authoritative, but publish only after unlocking.
        let queue_wait = job.queue_wait.take().map(crate::stall::DeferredSpan::stop);
        job.completion.set(JobStatus::Running);
        Some(ReadyJob {
            priority,
            previous_queue_wait: job.previous_queue_wait.take(),
            queue_wait,
            work: job.work,
            completion: job.completion,
        })
    }

    /// (`Worker::waited_only`) The next job a title thread waits for, from the waited lane only;
    /// idle until there is one, checking `keep_running` meanwhile as `take_while` does (told
    /// whether the lane holds tickets: it runs under the queue's lock and must not take it).
    fn take_waited_while(&self, keep_running: &mut impl FnMut(bool) -> bool) -> Option<(Work, Arc<Completion>)> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.stopped {
                return None;
            }
            if !keep_running(!state.waited.is_empty()) {
                // (pass on a wake meant for another waited-lane worker, as `take_while`)
                self.waited_changed.notify_one();
                return None;
            }
            while let Some(ticket) = state.waited.pop_front() {
                if let Some(job) = self.accept(&mut state, ticket, Priority::Foreground) {
                    drop(state);
                    return Some(job.publish_queue_wait());
                }
            }
            self.waited_idle.fetch_add(1, Ordering::AcqRel);
            state = self.waited_changed.wait_timeout(state, std::time::Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0;
            self.waited_idle.fetch_sub(1, Ordering::AcqRel);
        }
    }

    fn take(&self, wait: bool, low: Priority, high: Priority, gate: Option<Reserve>) -> Option<Taken> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = self.changed(low, high);
        loop {
            let held = match self.take_ready(&mut state, low, high, gate) {
                Take::Job(job, place) => {
                    drop(state);
                    return Some((job.publish_queue_wait(), place));
                }
                Take::Held => true,
                Take::Empty => false,
            };
            if state.stopped || !wait {
                return None;
            }
            state = if held {
                // (a place that goes back wakes it sooner: `BuildQueue::nudge`)
                changed.wait_timeout(state, GATE_LOOK).unwrap_or_else(|e| e.into_inner()).0
            } else if low <= Priority::Preload && crate::compile_gate::throttles() {
                // (held background bands are looked at again: `background_bands_open`)
                changed.wait_timeout(state, std::time::Duration::from_millis(250)).unwrap_or_else(|e| e.into_inner()).0
            } else {
                changed.wait(state).unwrap_or_else(|e| e.into_inner())
            };
        }
    }

    fn take_while(&self, low: Priority, high: Priority, gate: Option<Reserve>, keep_running: &mut impl FnMut() -> bool) -> Option<Taken> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = self.changed(low, high);
        loop {
            if state.stopped {
                return None;
            }
            if !keep_running() {
                // (a retiring helper may have been woken by a `notify_one` meant for a worker
                // that takes the job: pass it on, or the job waits for the next submit while the
                // normal workers, which wait without a timeout, sleep)
                changed.notify_one();
                return None;
            }
            let look = match self.take_ready(&mut state, low, high, gate) {
                Take::Job(job, place) => {
                    drop(state);
                    return Some((job.publish_queue_wait(), place));
                }
                Take::Held => GATE_LOOK,
                Take::Empty => std::time::Duration::from_millis(250),
            };
            state = changed.wait_timeout(state, look).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn shutdown(&self) {
        let jobs = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.stopped {
                return;
            }
            state.stopped = true;
            for ready in &mut state.ready {
                ready.clear();
            }
            state.preload_ready.clear();
            state.waited.clear();
            state.used_jobs = 0;
            self.publish_used(&state);
            std::mem::take(&mut state.jobs)
        };
        for (_, job) in jobs {
            job.completion.set(JobStatus::Cancelled);
        }
        self.preload_changed.notify_all();
        self.foreground_changed.notify_all();
        self.all_changed.notify_all();
        self.waited_changed.notify_all();
    }
}

pub(super) struct BuildQueue {
    inner: Arc<Inner>,
}

/// A job taken (`Inner::take`), with its place at the compile gate when a gated worker took it:
/// dropped once it ran.
type Taken = ((Work, Arc<Completion>), Option<crate::compile_gate::Ticket>);

impl BuildQueue {
    pub(super) fn new() -> Self {
        Self::with(None, 0)
    }

    /// A queue that keeps its count of `BoundSoon` and `Foreground` jobs in `count`
    /// (`compile_gate::USED_QUEUED`) and whose workers take the highest scored of the first
    /// `scan` `Foreground` jobs (`Inner::scan`; 0: the head).
    pub(super) fn with_used_count(count: &'static AtomicUsize, scan: usize) -> Self {
        Self::with(Some(count), scan)
    }

    fn with(used_queued: Option<&'static AtomicUsize>, scan: usize) -> Self {
        Self {
            inner: Arc::new(Inner {
                state: Mutex::new(State {
                    next_id: 0,
                    next_sequence: 0,
                    stopped: false,
                    jobs: HashMap::new(),
                    ready: std::array::from_fn(|_| VecDeque::new()),
                    preload_ready: BinaryHeap::new(),
                    waited: VecDeque::new(),
                    touched: (0, 0),
                    used_jobs: 0,
                }),
                ranked_preloads: RankedPreloadCounters::new(),
                preload_changed: Condvar::new(),
                foreground_changed: Condvar::new(),
                all_changed: Condvar::new(),
                waited_changed: Condvar::new(),
                waited_idle: AtomicUsize::new(0),
                used_queued,
                scan,
            }),
        }
    }

    /// Add work to the queue. A stopped queue refuses it without running it.
    pub(super) fn submit(&self, priority: Priority, work: Work) -> Option<JobHandle> {
        self.submit_ranked(priority, None, work)
    }

    /// Add work, optionally ordered by an earlier-run rank within the Preload band only.
    ///
    /// Queue latency measures accepted priority-band residence: it starts at the handoff after
    /// queue insertion, immediately before the state mutex is released, so admission is excluded.
    /// A cross-band promotion ends the old interval when that promotion is accepted while holding
    /// the same mutex and starts the new interval after promotion admission stops.
    pub(super) fn submit_ranked(&self, priority: Priority, preload_rank: Option<usize>, work: Work) -> Option<JobHandle> {
        self.submit_scored(priority, preload_rank, None, work)
    }

    /// `submit_ranked` with the job's `Score` among the `Foreground` jobs (`Inner::scan`).
    pub(super) fn submit_scored(&self, priority: Priority, preload_rank: Option<usize>, score: Option<Score>, work: Work) -> Option<JobHandle> {
        let completion = Arc::new(Completion::new());
        // Accepted queue residence deliberately excludes admission synchronization. Stop that
        // interval at the handoff, start residence, unlock, wake, then publish admission timing.
        let admission = crate::stall::deferred_span();
        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.stopped {
            let admission = admission.map(crate::stall::DeferredSpan::stop);
            drop(state);
            if let Some(admission) = admission {
                admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
            }
            return None;
        }
        state.next_id = state.next_id.checked_add(1).expect("build queue job ID overflow");
        let id = JobId(state.next_id);
        let generation = 0;
        let preload_rank = if priority == Priority::Preload { preload_rank } else { None };
        state.jobs.insert(id, Job {
            priority,
            waited: false,
            preload_rank,
            generation,
            previous_queue_wait: None,
            queue_wait: None,
            score,
            work,
            completion: completion.clone(),
        });
        state.push(priority, Ticket { id, generation }, preload_rank);
        state.count_used(priority, true);
        self.inner.publish_used(&state);
        if preload_rank.is_some() {
            self.inner.ranked_preloads.submissions.fetch_add(1, Ordering::Relaxed);
        }
        let admission = admission.map(crate::stall::DeferredSpan::stop);
        state.jobs.get_mut(&id).unwrap().queue_wait = crate::stall::deferred_span();
        drop(state);
        self.inner.wake(priority);
        if let Some(admission) = admission {
            admission.finish(crate::stall::StallKind::PipelineQueueAdmission);
        }
        Some(JobHandle { id, queue: Arc::downgrade(&self.inner), completion })
    }

    pub(super) fn worker(&self) -> Worker {
        self.worker_between(Priority::Speculative, Priority::Foreground)
    }

    pub(super) fn ranked_preload_stats(&self) -> RankedPreloadSnapshot {
        self.inner.ranked_preloads.snapshot()
    }

    /// Whether a proven earlier-use pipeline is still waiting in the preload band. Running jobs
    /// have already left `jobs`; stale tickets from cancellation or promotion do not count.
    pub(super) fn has_ranked_preloads_queued(&self) -> bool {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).jobs.values().any(|job| {
            job.priority == Priority::Preload && job.preload_rank.is_some()
        })
    }

    pub(super) fn worker_between(&self, low: Priority, high: Priority) -> Worker {
        Worker { inner: self.inner.clone(), low, high, waited_only: false, gate: None }
    }

    /// `worker_between` for a gated compile thread (`compile_gate::gated_thread`): with
    /// `XCL_PSO_TAKE_AT_GATE` it takes a `BoundSoon` or `Foreground` job only with a place at the
    /// compile gate for it (`compile_gate::reserve_place`), so it never waits at the gate holding one.
    pub(super) fn worker_between_gated(&self, low: Priority, high: Priority) -> Worker {
        let gate = crate::compile_gate::take_at_gate().then_some(crate::compile_gate::reserve_place as Reserve);
        Worker { inner: self.inner.clone(), low, high, waited_only: false, gate }
    }

    /// A place at the compile gate went back (`compile_gate::on_release`): a gated worker idle
    /// with a job it had no place for looks again now. Takes no lock.
    pub(super) fn nudge(&self) {
        self.inner.foreground_changed.notify_one();
    }

    /// A worker that takes only the jobs a title thread waits for (the waited lane of the
    /// `Foreground` band, `JobHandle::set_waited`): capacity kept for them, so a wanted build
    /// does not wait for one of the band's multi-second builds to end.
    pub(super) fn waited_worker(&self) -> Worker {
        Worker { inner: self.inner.clone(), low: Priority::Foreground, high: Priority::Foreground, waited_only: true, gate: None }
    }

    /// Whether the waited lane holds tickets (some may be stale), and how many waited-lane
    /// workers are idle now.
    pub(super) fn waited_lane(&self) -> (bool, usize) {
        let queued = !self.inner.state.lock().unwrap_or_else(|e| e.into_inner()).waited.is_empty();
        (queued, self.inner.waited_idle.load(Ordering::Acquire))
    }

    /// Run one ready job on this thread, for callers that help drain a batch.
    pub(super) fn try_run_one(&self) -> bool {
        self.try_run_one_between(Priority::Speculative, Priority::Foreground)
    }

    pub(super) fn try_run_one_between(&self, low: Priority, high: Priority) -> bool {
        self.inner.take(false, low, high, None).is_some_and(|(job, place)| {
            run(job);
            drop(place);
            true
        })
    }

    pub(super) fn shutdown(&self) {
        self.inner.shutdown();
    }
}

impl Drop for BuildQueue {
    fn drop(&mut self) {
        self.inner.shutdown();
    }
}

pub(super) struct Worker {
    inner: Arc<Inner>,
    low: Priority,
    high: Priority,
    /// takes only the waited lane (`BuildQueue::waited_worker`)
    waited_only: bool,
    /// takes a `BoundSoon` or `Foreground` job only with a place at the compile gate
    /// (`BuildQueue::worker_between_gated`)
    gate: Option<Reserve>,
}

impl Worker {
    pub(super) fn run(self) {
        if self.waited_only {
            return self.run_waited_while(|_| true);
        }
        // (its place at the compile gate goes back once the job ran)
        while let Some((job, place)) = self.inner.take(true, self.low, self.high, self.gate) {
            run(job);
            drop(place);
        }
    }

    /// Run until `keep_running` closes, checking it while idle without stopping the queue.
    pub(super) fn run_while(self, mut keep_running: impl FnMut() -> bool) {
        if self.waited_only {
            return self.run_waited_while(|_| keep_running());
        }
        while let Some((job, place)) = self.inner.take_while(self.low, self.high, self.gate, &mut keep_running) {
            run(job);
            drop(place);
        }
    }

    /// `run_while` of a waited-lane worker (`BuildQueue::waited_worker`): `keep_running` is told
    /// whether the waited lane holds tickets, and is called under the queue's lock.
    pub(super) fn run_waited_while(self, mut keep_running: impl FnMut(bool) -> bool) {
        debug_assert!(self.waited_only);
        while let Some(job) = self.inner.take_waited_while(&mut keep_running) {
            run(job);
        }
    }
}

fn run((work, completion): (Work, Arc<Completion>)) {
    let status = if catch_unwind(AssertUnwindSafe(work)).is_ok() { JobStatus::Complete } else { JobStatus::Panicked };
    completion.set(status);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn record(out: &Arc<Mutex<Vec<u32>>>, value: u32) -> Work {
        let out = out.clone();
        Box::new(move || out.lock().unwrap().push(value))
    }

    #[test]
    fn queue_latency_bands_match_worker_priorities() {
        assert_eq!(queue_stall_kind(Priority::Speculative), crate::stall::StallKind::PipelineQueueSpeculative);
        assert_eq!(queue_stall_kind(Priority::Preload), crate::stall::StallKind::PipelineQueueSpeculative);
        assert_eq!(queue_stall_kind(Priority::BoundSoon), crate::stall::StallKind::PipelineQueueDemand);
        assert_eq!(queue_stall_kind(Priority::Foreground), crate::stall::StallKind::PipelineQueueDemand);
    }

    #[test]
    fn highest_priority_runs_first_and_each_priority_is_fifo() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit(Priority::Speculative, record(&out, 1)).unwrap();
        q.submit(Priority::BoundSoon, record(&out, 2)).unwrap();
        q.submit(Priority::BoundSoon, record(&out, 3)).unwrap();
        q.submit(Priority::Foreground, record(&out, 4)).unwrap();
        q.submit(Priority::Preload, record(&out, 5)).unwrap();
        while q.try_run_one() {}
        assert_eq!(*out.lock().unwrap(), [4, 2, 3, 5, 1]);
    }

    /// A touched job goes to the head of the jobs of its band nobody waits for (behind the
    /// waited ones); a waited, running or other-band job is not moved; the lane stays bounded.
    #[test]
    fn a_touched_foreground_job_goes_before_the_older_ones() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        let _a = q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let b = q.submit(Priority::Foreground, record(&out, 2)).unwrap();
        let c = q.submit(Priority::Foreground, record(&out, 3)).unwrap();
        let waited = q.submit(Priority::Foreground, record(&out, 4)).unwrap();
        let soon = q.submit(Priority::BoundSoon, record(&out, 5)).unwrap();
        assert!(waited.set_waited(true));
        assert!(!waited.touch(1), "a waited job is ahead already");
        assert!(!soon.touch(1), "only the Foreground band is reordered");
        assert!(c.touch(1));
        assert!(b.touch(1), "after the one touched before it in the same frame");
        assert_eq!(c.place(), Some((Priority::Foreground, 1)), "behind the waited job only");
        assert_eq!(b.place(), Some((Priority::Foreground, 2)));
        // a newer frame's use goes first; many touches: stale tickets are dropped, the order holds
        for frame in 2..1002 {
            assert!(b.touch(frame));
        }
        {
            let state = q.inner.state.lock().unwrap();
            assert!(state.ready[Priority::Foreground.index()].len() <= 2 * state.jobs.len() + 65);
        }
        while q.try_run_one() {}
        assert_eq!(*out.lock().unwrap(), [4, 2, 3, 1, 5]);
        assert!(!b.touch(2000), "no longer queued");
    }

    /// Workers taking the head of the lane do not push the next touch of that frame behind older
    /// jobs.
    #[test]
    fn touches_of_one_frame_stay_ahead_of_older_jobs_while_workers_take_some() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        let old = q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let x = q.submit(Priority::Foreground, record(&out, 2)).unwrap();
        let y = q.submit(Priority::Foreground, record(&out, 3)).unwrap();
        let z = q.submit(Priority::Foreground, record(&out, 4)).unwrap();
        assert!(x.touch(7) && y.touch(7));
        assert!(q.try_run_one() && q.try_run_one(), "x and y taken");
        assert!(z.touch(7));
        assert_eq!(z.place(), Some((Priority::Foreground, 0)), "ahead of the job not used in frame 7");
        while q.try_run_one() {}
        assert_eq!(*out.lock().unwrap(), [2, 3, 4, 1]);
        drop(old);
    }

    #[test]
    fn preload_jobs_run_in_earlier_first_use_order() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit_ranked(Priority::Preload, None, record(&out, 1)).unwrap();
        q.submit_ranked(Priority::Preload, Some(20), record(&out, 2)).unwrap();
        q.submit_ranked(Priority::Preload, Some(3), record(&out, 3)).unwrap();
        while q.try_run_one_between(Priority::Preload, Priority::Preload) {}
        assert_eq!(*out.lock().unwrap(), [3, 2, 1]);
    }

    #[test]
    fn preload_rank_ties_and_unranked_jobs_are_fifo() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit_ranked(Priority::Preload, None, record(&out, 1)).unwrap();
        q.submit_ranked(Priority::Preload, Some(4), record(&out, 2)).unwrap();
        q.submit_ranked(Priority::Preload, Some(4), record(&out, 3)).unwrap();
        q.submit_ranked(Priority::Preload, None, record(&out, 4)).unwrap();
        while q.try_run_one_between(Priority::Preload, Priority::Preload) {}
        assert_eq!(*out.lock().unwrap(), [2, 3, 1, 4]);
        assert_eq!(
            q.ranked_preload_stats(),
            RankedPreloadSnapshot { submissions: 2, started: 2, promoted: 0 },
        );
    }

    #[test]
    fn only_queued_ranked_preloads_are_reported() {
        let q = BuildQueue::new();
        let unranked = q.submit_ranked(Priority::Preload, None, Box::new(|| {})).unwrap();
        assert!(!q.has_ranked_preloads_queued());

        let promoted = q.submit_ranked(Priority::Preload, Some(1), Box::new(|| {})).unwrap();
        assert!(q.has_ranked_preloads_queued());
        assert!(promoted.promote(Priority::Foreground));
        assert!(!q.has_ranked_preloads_queued(), "a promoted job left the preload band");

        let cancelled = q.submit_ranked(Priority::Preload, Some(2), Box::new(|| {})).unwrap();
        assert!(q.has_ranked_preloads_queued());
        assert!(cancelled.cancel());
        assert!(!q.has_ranked_preloads_queued(), "a cancelled job left the authoritative queue");

        q.submit_ranked(Priority::Preload, Some(3), Box::new(|| {})).unwrap();
        assert!(q.try_run_one_between(Priority::Preload, Priority::Preload));
        assert!(!q.has_ranked_preloads_queued(), "a dequeued job is already running, not queued");
        assert_eq!(unranked.status(), JobStatus::Queued, "the ranked job ran before unranked work");
    }

    #[test]
    fn promoted_and_cancelled_ranked_tickets_go_stale() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        let promoted = q.submit_ranked(Priority::Preload, Some(0), record(&out, 1)).unwrap();
        let cancelled = q.submit_ranked(Priority::Preload, Some(1), record(&out, 2)).unwrap();
        q.submit_ranked(Priority::Preload, Some(2), record(&out, 3)).unwrap();
        assert!(promoted.promote(Priority::Foreground));
        assert!(cancelled.cancel());
        assert!(q.try_run_one_between(Priority::Preload, Priority::Preload));
        assert!(!q.try_run_one_between(Priority::Preload, Priority::Preload));
        assert!(q.try_run_one_between(Priority::Foreground, Priority::Foreground));
        assert_eq!(*out.lock().unwrap(), [3, 1]);
        assert_eq!(
            q.ranked_preload_stats(),
            RankedPreloadSnapshot { submissions: 3, started: 1, promoted: 1 },
        );
    }

    #[test]
    fn promoted_timing_is_abandoned_for_cancel_shutdown_and_refusal() {
        let q = BuildQueue::new();
        let cancelled = q.submit(Priority::Speculative, Box::new(|| panic!("must not run"))).unwrap();
        assert!(cancelled.promote(Priority::Foreground));
        assert_eq!(cancelled.status(), JobStatus::Queued);
        assert!(cancelled.cancel());
        assert_eq!(cancelled.wait(), JobStatus::Cancelled);

        let shutdown = q.submit(Priority::Preload, Box::new(|| panic!("must not run"))).unwrap();
        assert!(shutdown.promote(Priority::BoundSoon));
        assert_eq!(shutdown.status(), JobStatus::Queued);
        q.shutdown();
        assert_eq!(shutdown.wait(), JobStatus::Cancelled);
        assert!(q.submit(Priority::Foreground, Box::new(|| {})).is_none());
    }

    #[test]
    fn promotion_is_monotonic_and_joins_the_new_priority_fifo() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let promoted = q.submit(Priority::Speculative, record(&out, 2)).unwrap();
        assert!(promoted.promote(Priority::Foreground));
        assert!(promoted.promote(Priority::Preload), "a lower request leaves it promoted");
        while q.try_run_one() {}
        assert_eq!(*out.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn foreground_worker_band_is_not_trapped_by_preload_work() {
        let q = BuildQueue::new();
        let normal = q.worker_between(Priority::BoundSoon, Priority::Foreground);
        let preload = q.worker_between(Priority::Speculative, Priority::Preload);
        let normal_thread = std::thread::Builder::new().name("normal-band".into()).spawn(move || normal.run()).unwrap();
        let preload_thread = std::thread::Builder::new().name("preload-band".into()).spawn(move || preload.run()).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        for (priority, label) in [(Priority::Preload, "preload"), (Priority::Foreground, "foreground")] {
            let tx = tx.clone();
            q.submit(priority, Box::new(move || {
                tx.send((label, std::thread::current().name().unwrap().to_string())).unwrap();
            })).unwrap();
        }
        let mut ran = vec![
            rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
            rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap(),
        ];
        ran.sort_unstable();
        assert_eq!(ran, [("foreground", "normal-band".into()), ("preload", "preload-band".into())]);
        q.shutdown();
        normal_thread.join().unwrap();
        preload_thread.join().unwrap();
    }

    #[test]
    fn conditional_foreground_worker_retires_without_stopping_the_queue() {
        let q = BuildQueue::new();
        let keep = Arc::new(AtomicBool::new(true));
        let worker = q.worker_between(Priority::BoundSoon, Priority::Foreground);
        let worker_keep = keep.clone();
        let thread = std::thread::spawn(move || worker.run_while(|| worker_keep.load(Ordering::Acquire)));
        let preload = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        q.submit(Priority::Foreground, Box::new(move || tx.send(()).unwrap())).unwrap();
        rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap();
        assert_eq!(preload.status(), JobStatus::Queued, "the replacement stays in its priority band");
        keep.store(false, Ordering::Release);
        thread.join().unwrap();
        assert!(q.try_run_one_between(Priority::Preload, Priority::Preload), "retirement leaves the queue usable");
    }

    #[test]
    fn promoted_preload_moves_to_the_foreground_worker_band() {
        let q = BuildQueue::new();
        let ran = Arc::new(AtomicBool::new(false));
        let mark = ran.clone();
        let job = q.submit(Priority::Preload, Box::new(move || mark.store(true, Ordering::Release))).unwrap();
        assert!(job.promote(Priority::Foreground));
        assert!(!q.try_run_one_between(Priority::Speculative, Priority::Preload));
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        assert!(ran.load(Ordering::Acquire));
    }

    /// A ranked preload queued long before the title bound it joined the back of the Foreground
    /// FIFO at its bind, behind every pipeline bound but not waited for, and an indirect dispatch
    /// that waited for it gave up after 2 s with the job still queued. A waited job goes first.
    #[test]
    fn a_waited_job_is_taken_before_the_rest_of_its_band() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        let waited = q.submit_ranked(Priority::Preload, Some(9), record(&out, 1)).unwrap();
        let bound = q.submit(Priority::Speculative, record(&out, 2)).unwrap();
        assert!(bound.promote(Priority::Foreground));
        q.submit(Priority::Foreground, record(&out, 3)).unwrap();
        q.submit(Priority::BoundSoon, record(&out, 4)).unwrap();
        assert!(waited.promote(Priority::Foreground), "a bind promotes it to the back of the band");
        let second = q.submit(Priority::Foreground, record(&out, 5)).unwrap();
        assert_eq!(waited.place(), Some((Priority::Foreground, 2)), "the place counts the jobs promoted ahead of it");
        assert!(waited.set_waited(true));
        assert!(second.set_waited(true));
        assert!(waited.set_waited(true), "waiting again keeps its place");
        assert_eq!(waited.place(), Some((Priority::Foreground, 0)));
        assert_eq!(second.place(), Some((Priority::Foreground, 1)));
        assert_eq!(bound.place(), Some((Priority::Foreground, 2)));
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        assert_eq!(*out.lock().unwrap(), [1]);
        assert!(second.set_waited(false), "nobody waits any more: the head of the rest of the band");
        assert_eq!(second.place(), Some((Priority::Foreground, 0)));
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [1, 5, 2, 3, 4]);
        assert!(!waited.set_waited(true), "a job that ran cannot be moved");
    }

    /// A waited-lane worker takes only the jobs a title thread waits for, as soon as one is
    /// waited for, and leaves the rest of the band to the band's workers.
    #[test]
    fn a_waited_worker_takes_only_waited_jobs() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let waited = q.submit(Priority::BoundSoon, record(&out, 2)).unwrap();
        let worker = q.waited_worker();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = stop.clone();
        let thread = std::thread::spawn(move || worker.run_while(|| !stop_worker.load(Ordering::Acquire)));
        let start = std::time::Instant::now();
        while q.waited_lane().1 == 0 && start.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert_eq!(q.waited_lane(), (false, 1), "idle with nothing waited for");
        assert!(out.lock().unwrap().is_empty(), "the band's other jobs are not its");
        assert!(waited.set_waited(true));
        assert_eq!(waited.wait(), JobStatus::Complete, "a waited job is taken at once");
        assert_eq!(*out.lock().unwrap(), [2]);
        stop.store(true, Ordering::Release);
        thread.join().unwrap();
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        assert_eq!(*out.lock().unwrap(), [2, 1]);
    }

    use crate::compile_gate::{Class, Ticket as Place};

    thread_local! {
        /// (`fake_gate`) whether it has room for used builds, and the classes asked for
        static GATE_OPEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static ASKED: std::cell::RefCell<Vec<Class>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// A compile gate on the calling thread (`Reserve`): a wanted build always has a place, a used
    /// one while `GATE_OPEN`.
    fn fake_gate(class: Class) -> Option<Place> {
        ASKED.with(|a| a.borrow_mut().push(class));
        (class == Class::Wanted || GATE_OPEN.get()).then(Place::through)
    }

    fn asked() -> Vec<Class> {
        ASKED.with(|a| std::mem::take(&mut *a.borrow_mut()))
    }

    /// Takes and runs one job as a gated normal worker would (`Worker::gate`), on this thread.
    fn run_gated(q: &BuildQueue) -> bool {
        q.inner.take(false, Priority::BoundSoon, Priority::Foreground, Some(fake_gate)).is_some_and(|(job, place)| {
            run(job);
            drop(place);
            true
        })
    }

    static TEST_USED: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn a_gated_worker_leaves_demand_jobs_queued_while_the_gate_is_closed() {
        let q = BuildQueue::with_used_count(&TEST_USED, 0);
        let out = Arc::new(Mutex::new(Vec::new()));
        let fg = q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let soon = q.submit(Priority::BoundSoon, record(&out, 2)).unwrap();
        GATE_OPEN.set(false);
        asked();
        assert!(!run_gated(&q));
        assert_eq!(asked(), [Class::Used], "asked once, for the head job");
        assert_eq!((fg.status(), soon.status()), (JobStatus::Queued, JobStatus::Queued));
        assert_eq!(fg.place(), Some((Priority::Foreground, 0)), "still queued where it was");
        assert_eq!(TEST_USED.load(Ordering::Acquire), 2);
        // (a worker without the gate takes as before)
        GATE_OPEN.set(true);
        assert!(run_gated(&q) && run_gated(&q));
        assert_eq!(*out.lock().unwrap(), [1, 2]);
        assert_eq!(TEST_USED.load(Ordering::Acquire), 0, "taken jobs leave the count");
        // (a promoted preload joins the count, a cancelled job leaves it)
        let pre = q.submit(Priority::Preload, record(&out, 3)).unwrap();
        assert_eq!(TEST_USED.load(Ordering::Acquire), 0);
        assert!(pre.promote(Priority::Foreground));
        assert_eq!(TEST_USED.load(Ordering::Acquire), 1);
        assert!(pre.cancel());
        assert_eq!(TEST_USED.load(Ordering::Acquire), 0);
        q.submit(Priority::BoundSoon, record(&out, 4)).unwrap();
        q.shutdown();
        assert_eq!(TEST_USED.load(Ordering::Acquire), 0, "shutdown clears it");
    }

    #[test]
    fn a_waited_job_is_taken_with_a_wanted_ticket_when_the_gate_is_closed() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let waited = q.submit(Priority::Foreground, record(&out, 2)).unwrap();
        assert!(waited.set_waited(true));
        GATE_OPEN.set(false);
        asked();
        assert!(run_gated(&q));
        assert_eq!(*out.lock().unwrap(), [2]);
        assert_eq!(asked(), [Class::Wanted]);
        assert!(!run_gated(&q), "the rest waits for room");
        assert_eq!(asked(), [Class::Used]);
    }

    #[test]
    fn an_empty_queue_takes_no_reservation_and_wakes_nobody() {
        let q = BuildQueue::new();
        GATE_OPEN.set(true);
        asked();
        assert!(!run_gated(&q));
        // (stale tickets only: none either)
        let cancelled = q.submit(Priority::Foreground, Box::new(|| panic!("must not run"))).unwrap();
        let touched = q.submit(Priority::BoundSoon, Box::new(|| panic!("must not run"))).unwrap();
        assert!(touched.promote(Priority::Foreground) && touched.set_waited(true) && touched.set_waited(false));
        assert!(cancelled.cancel() && touched.cancel());
        assert!(!run_gated(&q));
        assert!(asked().is_empty(), "no place reserved for no job: its release would wake another idle worker, and so on");
    }

    #[test]
    fn taking_with_a_reservation_keeps_the_touched_count() {
        let q = BuildQueue::new();
        let out = Arc::new(Mutex::new(Vec::new()));
        let old = q.submit(Priority::Foreground, record(&out, 1)).unwrap();
        let x = q.submit(Priority::Foreground, record(&out, 2)).unwrap();
        let y = q.submit(Priority::Foreground, record(&out, 3)).unwrap();
        let z = q.submit(Priority::Foreground, record(&out, 4)).unwrap();
        assert!(x.touch(7) && y.touch(7));
        GATE_OPEN.set(true);
        assert!(run_gated(&q) && run_gated(&q), "x and y taken");
        assert!(z.touch(7));
        assert_eq!(z.place(), Some((Priority::Foreground, 0)), "ahead of the job not used in frame 7");
        while run_gated(&q) {}
        assert_eq!(*out.lock().unwrap(), [2, 3, 4, 1]);
        drop(old);
    }

    /// A job whose score is `score` now.
    fn scored(q: &BuildQueue, out: &Arc<Mutex<Vec<u32>>>, value: u32, score: &Arc<AtomicU64>) -> JobHandle {
        let score = score.clone();
        q.submit_scored(Priority::Foreground, None, Some(Box::new(move || score.load(Ordering::Relaxed))), record(out, value)).unwrap()
    }

    fn scores(values: &[u64]) -> Vec<Arc<AtomicU64>> {
        values.iter().map(|&v| Arc::new(AtomicU64::new(v))).collect()
    }

    const DRAWN: u64 = 1 << 32;
    const OLD: u64 = 1 << 40;

    #[test]
    fn the_oldest_still_drawn_job_goes_first_past_the_age() {
        let q = BuildQueue::with(None, 64);
        let out = Arc::new(Mutex::new(Vec::new()));
        let s = scores(&[DRAWN | 300, OLD | 6_000, OLD | 9_000, 0]);
        for (k, score) in s.iter().enumerate() {
            scored(&q, &out, k as u32 + 1, score);
        }
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [3, 2, 1, 4], "past the age the oldest first, whatever the counts");
    }

    #[test]
    fn the_most_skipped_drawn_job_goes_first_within_the_window() {
        let q = BuildQueue::with(None, 64);
        let out = Arc::new(Mutex::new(Vec::new()));
        let s = scores(&[0, DRAWN | 1, DRAWN | 300]);
        for (k, score) in s.iter().enumerate() {
            scored(&q, &out, k as u32 + 1, score);
        }
        // (a waited job still goes before all of them)
        let waited = q.submit(Priority::Foreground, record(&out, 9)).unwrap();
        assert!(waited.set_waited(true));
        // (and with a place at the gate, as a gated worker takes it)
        GATE_OPEN.set(true);
        assert!(run_gated(&q) && run_gated(&q));
        assert_eq!(*out.lock().unwrap(), [9, 3]);
        // the scores are asked at the take: one drawn more now goes next
        s[0].store(DRAWN | 1000, Ordering::Relaxed);
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [9, 3, 1, 2]);
    }

    #[test]
    fn jobs_past_the_window_and_ties_keep_touch_order() {
        let q = BuildQueue::with(None, 2);
        let out = Arc::new(Mutex::new(Vec::new()));
        let s = scores(&[DRAWN | 5, DRAWN | 5, OLD | 1]);
        for (k, score) in s.iter().enumerate() {
            scored(&q, &out, k as u32 + 1, score);
        }
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        assert_eq!(*out.lock().unwrap(), [1], "the third is past the window of 2; of the two equal ones the first");
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [1, 3, 2]);
        // off (a scan of 0): the head, whatever the scores
        let q = BuildQueue::new();
        out.lock().unwrap().clear();
        let s = scores(&[0, OLD | 1]);
        for (k, score) in s.iter().enumerate() {
            scored(&q, &out, k as u32 + 1, score);
        }
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn taking_from_the_middle_keeps_the_touched_count() {
        let q = BuildQueue::with(None, 64);
        let out = Arc::new(Mutex::new(Vec::new()));
        let s = scores(&[0, 0, DRAWN | 7, 0]);
        let old = scored(&q, &out, 1, &s[0]);
        let x = scored(&q, &out, 2, &s[1]);
        let y = scored(&q, &out, 3, &s[2]);
        let z = scored(&q, &out, 4, &s[3]);
        // the lane: x, y (touched in frame 7), old, z
        assert!(x.touch(7) && y.touch(7));
        assert!(q.try_run_one_between(Priority::BoundSoon, Priority::Foreground));
        assert_eq!(*out.lock().unwrap(), [3], "y, from behind x");
        assert!(z.touch(7));
        assert_eq!(z.place(), Some((Priority::Foreground, 1)), "after x, the other one touched in frame 7, and ahead of old");
        while q.try_run_one_between(Priority::BoundSoon, Priority::Foreground) {}
        assert_eq!(*out.lock().unwrap(), [3, 2, 4, 1]);
        drop(old);
    }

    #[test]
    fn job_ids_are_stable_and_not_reused() {
        let q = BuildQueue::new();
        let a = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
        let b = q.submit(Priority::Preload, Box::new(|| {})).unwrap();
        assert_ne!(a.id(), b.id());
        let id = a.id();
        assert!(a.cancel());
        assert_eq!(a.id(), id);
    }

    #[test]
    fn only_a_queued_job_can_be_cancelled() {
        let q = BuildQueue::new();
        let cancelled = q.submit(Priority::Preload, Box::new(|| panic!("must not run"))).unwrap();
        assert!(cancelled.cancel());
        assert_eq!(cancelled.wait(), JobStatus::Cancelled);

        let running = Arc::new(AtomicBool::new(false));
        let finish = Arc::new((Mutex::new(false), Condvar::new()));
        let (seen, gate) = (running.clone(), finish.clone());
        let handle = q.submit(Priority::Foreground, Box::new(move || {
            seen.store(true, Ordering::Release);
            let mut open = gate.0.lock().unwrap();
            while !*open {
                open = gate.1.wait(open).unwrap();
            }
        })).unwrap();
        let worker = q.worker();
        let thread = std::thread::spawn(move || worker.run());
        while !running.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        assert_eq!(handle.status(), JobStatus::Running);
        assert!(!handle.cancel());
        *finish.0.lock().unwrap() = true;
        finish.1.notify_all();
        assert_eq!(handle.wait(), JobStatus::Complete);
        q.shutdown();
        thread.join().unwrap();
    }

    #[test]
    fn a_panicking_job_completes_and_the_worker_continues() {
        let q = BuildQueue::new();
        let panicked = q.submit(Priority::Foreground, Box::new(|| panic!("expected"))).unwrap();
        let ran = Arc::new(AtomicBool::new(false));
        let mark = ran.clone();
        let after = q.submit(Priority::BoundSoon, Box::new(move || mark.store(true, Ordering::Release))).unwrap();
        assert!(q.try_run_one());
        assert_eq!(panicked.wait(), JobStatus::Panicked);
        assert!(q.try_run_one());
        assert_eq!(after.wait(), JobStatus::Complete);
        assert!(ran.load(Ordering::Acquire));
    }

    #[test]
    fn shutdown_cancels_queued_work_and_wakes_workers() {
        let q = BuildQueue::new();
        let a = q.submit(Priority::Foreground, Box::new(|| panic!("must not run"))).unwrap();
        let b = q.submit(Priority::Speculative, Box::new(|| panic!("must not run"))).unwrap();
        let worker = q.worker();
        q.shutdown();
        let thread = std::thread::spawn(move || worker.run());
        assert_eq!(a.wait(), JobStatus::Cancelled);
        assert_eq!(b.wait(), JobStatus::Cancelled);
        assert!(q.submit(Priority::Foreground, Box::new(|| {})).is_none());
        thread.join().unwrap();
    }
}

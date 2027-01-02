//! Aggregate publication, bounded owner history and consistent snapshots.
//! Only completed requests enter this lock. No numerical callback runs under it.
pub use super::record::Record;
pub use super::report::{Report, ReportFilter, ReportOrder, ReportRows, SummaryRow};
use super::{
    Collection, ObjectId, RuntimeConfig,
    record::Event,
    resources::{AllocationEvent, AllocationSummary},
    tracking::{Path, Sample},
};
use crate::{Category, Error, Reason, Result};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

type Key = (Option<ObjectId>, &'static str, &'static str);
/// A read-only observation independent of later work.
#[derive(Clone, Debug)]
pub struct Statistics {
    // Identifies one observer without retaining its runtime or resource grant.
    source: Arc<()>,
    sequence: u64,
    start: u64,
    gaps: u64,
    config: RuntimeConfig,
    totals: BTreeMap<Key, Record>,
    folded: u64,
    trace: VecDeque<Event>,
    allocations: AllocationSummary,
    adjustments: VecDeque<AllocationEvent>,
    dropped: u64,
}
impl Statistics {
    /// Changes to CPU capacity are counted separately from mathematical operations.
    pub fn allocations(&self) -> AllocationSummary {
        self.allocations
    }
    /// Retained CPU changes in completion order within this observation window.
    pub fn allocation_events(&self) -> impl Iterator<Item = &AllocationEvent> {
        self.adjustments.iter()
    }
    /// Settings at the observation point.
    pub fn config(&self) -> RuntimeConfig {
        self.config
    }
    /// True when some operations might have gone unobserved.
    pub fn incomplete(&self) -> bool {
        self.gaps > 0 || self.config.restricted()
    }
    /// Number of trace records evicted from this interval.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
    /// Retained events in completion order.
    pub fn events(&self) -> impl Iterator<Item = &Event> {
        self.trace.iter()
    }
    /// Number of completed owner profiles folded into process totals.
    pub fn folded(&self) -> u64 {
        self.folded
    }
    /// Per-owner aggregates. A missing owner denotes scalar and process operations
    /// or earlier completed owners whose detail was folded into process totals.
    pub fn operations(
        &self,
    ) -> impl Iterator<Item = (Option<ObjectId>, &'static str, &'static str, &Record)> {
        self.totals
            .iter()
            .map(|(&(id, op, dt), record)| (id, op, dt, record))
    }
    /// Subtract a cumulative snapshot of the same runtime or task grant.
    pub fn since(&self, earlier: &Self) -> Result<Self> {
        if !Arc::ptr_eq(&self.source, &earlier.source) {
            return Err(Error::new(
                "since",
                Category::Statistics,
                Reason::Mismatch,
                "expected snapshots from the same runtime or task grant",
            ));
        }
        if self.sequence < earlier.sequence || self.start != 0 || earlier.start != 0 {
            return Err(Error::new(
                "since",
                Category::Statistics,
                Reason::Reversed,
                "expected ordered cumulative samples",
            ));
        }
        let mut result = self.clone();
        result.start = earlier.sequence;
        result.gaps -= earlier.gaps;
        if earlier.config.restricted() {
            result.gaps += 1;
        }
        result.trace.retain(|e| e.sequence > earlier.sequence);
        result.dropped =
            (self.dropped - earlier.dropped).saturating_sub(earlier.trace.len() as u64);
        result.allocations.changes -= earlier.allocations.changes;
        result.allocations.failures -= earlier.allocations.failures;
        result.allocations.dropped = (self.allocations.dropped - earlier.allocations.dropped)
            .saturating_sub(earlier.adjustments.len() as u64);
        result.adjustments.retain(|e| e.sequence > earlier.sequence);
        result.folded -= earlier.folded;
        // An owner can retire between samples. Its old contribution then belongs
        // to the process bucket in the later sample. Identities are never reused.
        for (&key, old) in &earlier.totals {
            let target = if result.totals.contains_key(&key) {
                key
            } else {
                (None, key.1, key.2)
            };
            result
                .totals
                .get_mut(&target)
                .expect("cumulative record")
                .subtract(old);
        }
        result.totals.retain(|_, v| v.calls != 0);
        Ok(result)
    }
    fn trim(&mut self) {
        while self.adjustments.len() > self.config.trace_capacity {
            self.adjustments.pop_front();
            self.allocations.dropped += 1;
        }
        while self.trace.len() > self.config.trace_capacity {
            self.trace.pop_front();
            self.dropped += 1;
        }
    }
}

/// Keep the live lookup small when a calculation repeatedly creates
/// short-lived outputs. Completed identities never re-enter the live set.
#[derive(Debug)]
struct Collector {
    live: Statistics,
    completed: VecDeque<Vec<(Key, Record)>>,
}
impl Collector {
    fn retire(&mut self, id: ObjectId) {
        const RECENT: usize = 256;
        let start = (Some(id), "", "");
        let next = |map: &BTreeMap<Key, Record>| {
            map.range(start..)
                .next()
                .map(|(&key, _)| key)
                .filter(|key| key.0 == Some(id))
        };
        let Some(first) = next(&self.live.totals) else {
            return;
        };
        let mut rows = if self.completed.len() == RECENT {
            let mut recycled = self.completed.pop_front().unwrap();
            for ((_, op, dtype), record) in recycled.drain(..) {
                self.live
                    .totals
                    .entry((None, op, dtype))
                    .or_default()
                    .accumulate(&record);
            }
            self.live.folded += 1;
            self.live.sequence += 1;
            recycled
        } else {
            Vec::with_capacity(1)
        };
        let mut key = first;
        loop {
            rows.push((key, self.live.totals.remove(&key).unwrap()));
            let Some(following) = next(&self.live.totals) else {
                break;
            };
            key = following;
        }
        self.completed.push_back(rows);
    }
    fn snapshot(&self) -> Statistics {
        let mut stats = self.live.clone();
        stats
            .totals
            .extend(self.completed.iter().flatten().cloned());
        stats
    }
}

/// Keep one observation history across changes in the active policy.
#[derive(Debug)]
pub(super) struct Observer {
    origin: Instant,
    history: Mutex<Collector>,
    // Owners have monotone IDs. An owner above this bound never published
    // any record and cannot need retirement, even after a policy change.
    highest_recorded: AtomicU64,
}
impl Observer {
    pub(super) fn new(config: RuntimeConfig) -> Self {
        Self {
            origin: Instant::now(),
            highest_recorded: AtomicU64::new(0),
            history: Mutex::new(Collector {
                completed: VecDeque::new(),
                live: Statistics {
                    source: Arc::new(()),
                    sequence: 1,
                    start: 0,
                    gaps: u64::from(config.restricted()),
                    config,
                    trace: VecDeque::new(),
                    allocations: AllocationSummary::default(),
                    adjustments: VecDeque::new(),
                    totals: BTreeMap::new(),
                    folded: 0,
                    dropped: 0,
                },
            }),
        }
    }
    pub(super) fn allocation(
        &self,
        mode: Collection,
        started: Instant,
        mut event: AllocationEvent,
    ) {
        let s = &mut self.history.lock().unwrap().live;
        s.sequence += 1;
        if event.failure.is_some() {
            s.allocations.failures += 1;
        } else {
            s.allocations.changes += 1;
        }
        if mode == Collection::TRACE {
            event.sequence = s.sequence;
            event.requested_at = started.duration_since(self.origin);
            event.completed_at = self.origin.elapsed();
            s.adjustments.push_back(event);
            s.trim();
        }
    }
    pub(super) fn configure(&self, config: RuntimeConfig) {
        let s = &mut self.history.lock().unwrap().live;
        s.sequence += 1;
        s.gaps += u64::from(config.restricted());
        s.config = config;
        s.trim();
    }
    pub(super) fn snapshot(&self) -> Statistics {
        self.history.lock().unwrap().snapshot()
    }
    pub(super) fn retire(&self, id: ObjectId) {
        if id.0 <= self.highest_recorded.load(Relaxed)
            && let Ok(mut state) = self.history.lock()
        {
            state.retire(id);
        }
    }
    pub(super) fn complete(
        &self,
        (object, operation, dtype): Key,
        entries: usize,
        collection: Collection,
        sample: Sample,
        severity: super::Severity,
        failure: Option<Reason>,
    ) {
        let Sample {
            path,
            layouts,
            started,
            elapsed,
            memory_wait,
            reserved,
        } = sample;
        let layouts = layouts.filter(|_| failure.is_none());
        let s = &mut self.history.lock().unwrap().live;
        s.sequence += 1;
        if let Some(id) = object
            && id.0 > self.highest_recorded.load(Relaxed)
        {
            // All publishers hold the history lock. A later final drop of
            // this owner is synchronized by its Arc lifetime.
            self.highest_recorded.store(id.0, Relaxed);
        }
        let totals = s.totals.entry((object, operation, dtype)).or_default();
        let Path {
            trials,
            trial_cost,
            emulated,
            workers,
            simd,
            device,
            faer,
            blas,
            upload_bytes,
            download_bytes,
        } = path;
        totals.gpu += u64::from(device.is_some());
        totals.faer += u64::from(faer);
        totals.blas += u64::from(blas);
        totals.upload_bytes += upload_bytes;
        totals.download_bytes += download_bytes;
        let parallel = workers != 0;
        totals.parallel += u64::from(parallel);
        totals.simd += u64::from(simd);
        totals.emulated += u64::from(emulated);
        totals.calls += 1;
        totals.trials += trials;
        totals.trial_cost += trial_cost;
        totals.important += u64::from(severity == super::IMPORTANT);
        totals.failures += u64::from(failure.is_some());
        totals.entries += entries as u128;
        totals.elapsed += elapsed;
        totals.memory_wait += memory_wait;
        totals.reserved_bytes += reserved;
        if let Some(changes) = layouts {
            totals.layout_changes += changes.count;
            totals.fused_changes += changes.fused;
            totals.layout_output_bytes += changes.output_bytes;
            totals.layout_elapsed += changes.elapsed;
        }
        if collection == Collection::TRACE {
            let sequence = s.sequence;
            s.trace.push_back(Event {
                severity,
                trials,
                trial_cost,
                object,
                operation,
                dtype,
                entries,
                start: started.duration_since(self.origin),
                elapsed,
                memory_wait,
                emulated,
                parallel,
                workers: workers.max(1),
                simd,
                device,
                faer,
                blas,
                upload_bytes,
                download_bytes,
                layouts,
                reserved_bytes: reserved,
                failure,
                sequence,
            });
            s.trim();
        }
    }
}

//! Shared policy and observation. Numerical work never holds the observation lock.
use crate::{Category, Error, Layout, Reason, Result, StorageInfo};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex, MutexGuard, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Identity within this process. Layout changes do not allocate a new identity.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct ObjectId(pub(crate) u64);
impl ObjectId {
    pub(crate) fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

// Only live objects (including candidates for SAME_OBJ) keep this token alive.
// A public ObjectId or a statistics snapshot never extends the owner's lifetime.
#[derive(Debug, Clone)]
pub(crate) struct Owner(Arc<Lifetime>);
#[derive(Debug)]
struct Lifetime {
    id: ObjectId,
    observed: AtomicBool,
    plans: OnceLock<Box<super::exploration::Profiles>>,
}
impl Owner {
    pub(crate) fn profiles(&self) -> &super::exploration::Profiles {
        self.0.plans.get_or_init(Default::default)
    }
    pub(crate) fn fresh() -> Self {
        Self(Arc::new(Lifetime {
            id: ObjectId::fresh(),
            observed: AtomicBool::new(false),
            plans: OnceLock::new(),
        }))
    }
    pub(crate) fn id(&self) -> ObjectId {
        self.0.id
    }
    pub(crate) fn observe(&self) -> ObjectId {
        if !self.0.observed.load(Ordering::Relaxed) {
            self.0.observed.store(true, Ordering::Relaxed);
        }
        self.0.id
    }
}
impl Drop for Lifetime {
    fn drop(&mut self) {
        if *self.observed.get_mut()
            && let Some(rt) = PROCESS.get()
            && let Ok(mut state) = rt.observations.lock()
        {
            state.retire(self.id);
        }
    }
}

/// Amount of execution detail to retain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Collection {
    /// No observations.
    DISABLED,
    /// Aggregate counts and elapsed time.
    #[default]
    SUMMARY,
    /// Include a bounded history of individual operations.
    TRACE,
}

/// Process-wide settings. Changes apply to subsequent requests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Default numerical placement.
    pub execution: crate::Execution,
    /// Hard resource ceilings set at process initialization.
    pub limits: crate::Limits,
    /// Level of observation.
    pub collection: Collection,
    /// Maximum number of retained trace events.
    pub trace_capacity: usize,
    /// Budget for numerical buffers in bytes.
    pub memory_budget: usize,
    /// Require thread-independent result bits on this build and hardware.
    pub bitwise: bool,
}
impl Default for RuntimeConfig {
    fn default() -> Self {
        Runtime::DEFAULT
    }
}
impl RuntimeConfig {
    fn validate(self, op: &'static str) -> Result<()> {
        if self.memory_budget == 0
            || (self.collection == Collection::TRACE && self.trace_capacity == 0)
        {
            return Err(Error::new(
                op,
                Category::Configuration,
                Reason::InvalidPolicy,
                "zero memory budget or trace capacity",
            ));
        }
        Ok(())
    }
}

/// Representation changes committed by one request. For a sequence of changes,
/// `from` and `to` identify the first and final representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutChanges {
    /// Initial layout.
    pub from: Layout,
    /// Final layout.
    pub to: Layout,
    /// Number of actual representation changes.
    pub count: u64,
    /// Changes made while computing an arithmetic result, with no distinct conversion pass.
    pub fused: u64,
    /// Sum of resulting payload sizes, including sparse positions.
    pub output_bytes: u128,
    /// Time spent on separate conversions, already included in operation time.
    pub elapsed: Duration,
}

/// Cumulative totals for one operation, object and dtype.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Record {
    /// Requests assigned to an alternative schedule for measurement.
    pub trials: u64,
    /// Measured excess over the baseline, included in elapsed time.
    pub trial_cost: Duration,
    /// Number of requests, including failures.
    pub calls: u64,
    /// Requests using a software arithmetic kernel for the requested encoding.
    pub emulated: u64,
    /// Requests that dispatched independent blocks to Rayon.
    pub parallel: u64,
    /// Requests that executed at least one complete SIMD vector.
    pub simd: u64,
    /// Requests completed by an accelerator.
    pub gpu: u64,
    /// Requests using faer for CPU matrix products.
    pub faer: u64,
    /// Requests using cuBLAS or cuSPARSE under the current numerical policy.
    pub blas: u64,
    /// Bytes of numerical data and index tables sent from the host.
    pub upload_bytes: u128,
    /// Numerical payload returned to the host.
    pub download_bytes: u128,
    /// Requests that returned errors.
    pub failures: u64,
    /// Logical elements presented to the operation.
    pub entries: u128,
    /// Total time spent inside the operation.
    pub elapsed: Duration,
    /// Time inside capacity waits for independent workspace.
    pub memory_wait: Duration,
    /// Total numerical payload bytes reserved by these calls.
    pub reserved_bytes: u128,
    /// Committed changes of physical representation.
    pub layout_changes: u64,
    /// Changes fused with arithmetic, included in the change count.
    pub fused_changes: u64,
    /// Sum of destination payload sizes for representation changes.
    pub layout_output_bytes: u128,
    /// Time spent on separate layout changes, already included in elapsed.
    pub layout_elapsed: Duration,
}
impl Record {
    pub(super) fn accumulate(&mut self, other: &Self) {
        self.calls += other.calls;
        self.trials += other.trials;
        self.trial_cost += other.trial_cost;
        self.emulated += other.emulated;
        self.parallel += other.parallel;
        self.simd += other.simd;
        self.gpu += other.gpu;
        self.faer += other.faer;
        self.blas += other.blas;
        self.upload_bytes += other.upload_bytes;
        self.download_bytes += other.download_bytes;
        self.failures += other.failures;
        self.entries += other.entries;
        self.elapsed += other.elapsed;
        self.memory_wait += other.memory_wait;
        self.reserved_bytes += other.reserved_bytes;
        self.layout_changes += other.layout_changes;
        self.fused_changes += other.fused_changes;
        self.layout_output_bytes += other.layout_output_bytes;
        self.layout_elapsed += other.layout_elapsed;
    }
    fn subtract(&mut self, other: &Self) {
        self.calls -= other.calls;
        self.trials -= other.trials;
        self.trial_cost -= other.trial_cost;
        self.emulated -= other.emulated;
        self.parallel -= other.parallel;
        self.simd -= other.simd;
        self.gpu -= other.gpu;
        self.faer -= other.faer;
        self.blas -= other.blas;
        self.upload_bytes -= other.upload_bytes;
        self.download_bytes -= other.download_bytes;
        self.failures -= other.failures;
        self.entries -= other.entries;
        self.elapsed -= other.elapsed;
        self.memory_wait -= other.memory_wait;
        self.reserved_bytes -= other.reserved_bytes;
        self.layout_changes -= other.layout_changes;
        self.fused_changes -= other.fused_changes;
        self.layout_output_bytes -= other.layout_output_bytes;
        self.layout_elapsed -= other.layout_elapsed;
    }
}
/// One completed request. Timestamps are relative to runtime setup.
#[derive(Debug, Clone)]
pub struct Event {
    /// Requests assigned to an alternative schedule for measurement.
    pub trials: u64,
    /// Measured excess over the baseline, included in elapsed time.
    pub trial_cost: Duration,
    /// Logical owner for collection operations.
    pub object: Option<ObjectId>,
    /// Public operation.
    pub operation: &'static str,
    /// Requested component encoding.
    pub dtype: &'static str,
    /// Number of logical entries.
    pub entries: usize,
    /// Time of admission.
    pub start: Duration,
    /// Elapsed request time.
    pub elapsed: Duration,
    /// Time included in elapsed time while waiting for memory.
    pub memory_wait: Duration,
    /// A software arithmetic kernel served this operation.
    pub emulated: bool,
    /// Independent blocks were submitted to Rayon.
    pub parallel: bool,
    /// The largest number of distinct workers observed in one dispatch.
    pub workers: usize,
    /// At least one full SIMD vector was evaluated.
    pub simd: bool,
    /// The accelerator used by this operation, when applicable.
    pub device: Option<crate::Device>,
    /// Whether faer executed a CPU matrix product.
    pub faer: bool,
    /// Whether cuBLAS or cuSPARSE executed the product.
    pub blas: bool,
    /// Numerical payload sent to the device.
    pub upload_bytes: u128,
    /// Numerical payload returned from the device.
    pub download_bytes: u128,
    /// Changes committed by this operation, if any.
    pub layouts: Option<LayoutChanges>,
    /// Bytes reserved for numerical payloads during this request.
    pub reserved_bytes: u128,
    /// Checked failure when applicable.
    pub failure: Option<Reason>,
    sequence: u64,
}
type Key = (Option<ObjectId>, &'static str, &'static str);
/// A read-only observation independent of later work.
#[derive(Clone, Debug)]
pub struct Statistics {
    sequence: u64,
    start: u64,
    gaps: u64,
    config: RuntimeConfig,
    totals: BTreeMap<Key, Record>,
    folded: u64,
    trace: VecDeque<Event>,
    dropped: u64,
}
impl Statistics {
    /// Settings at the observation point.
    pub fn config(&self) -> RuntimeConfig {
        self.config
    }
    /// True when some operations might have gone unobserved.
    pub fn incomplete(&self) -> bool {
        self.gaps > 0 || self.config.collection == Collection::DISABLED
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
    /// Subtract a previous cumulative snapshot without resetting shared counters.
    pub fn since(&self, earlier: &Self) -> Result<Self> {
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
        if earlier.config.collection == Collection::DISABLED {
            result.gaps += 1;
        }
        result.trace.retain(|e| e.sequence > earlier.sequence);
        result.dropped =
            (self.dropped - earlier.dropped).saturating_sub(earlier.trace.len() as u64);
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

/// Process singleton. Handles borrow the same state for the life of the process.
#[derive(Debug)]
pub struct Runtime {
    #[cfg(feature = "cuda")]
    pub(crate) gpus: OnceLock<Result<crate::accelerator::Fleet>>,
    #[cfg(feature = "cuda")]
    pub(crate) ceilings: crate::Limits,
    pub(crate) workers: Option<crate::workers::Workers>,
    origin: Instant,
    pub(crate) budget: crate::memory::Budget,
    revision: AtomicU64,
    observations: Mutex<Collector>,
}
static PROCESS: OnceLock<Runtime> = OnceLock::new();

impl Runtime {
    /// Atomically install one validated policy. Invalid setup can be retried.
    pub fn setup(config: RuntimeConfig) -> Result<&'static Self> {
        let duplicate = || {
            Error::new(
                "setup",
                Category::Configuration,
                Reason::AlreadyInitialized,
                "one runtime per process",
            )
        };
        // Serialize construction as well as publication. A losing caller
        // must never acquire a second worker pool or a device partition.
        static STARTUP: Mutex<()> = Mutex::new(());
        let _startup = STARTUP.lock().unwrap_or_else(|e| e.into_inner());
        if PROCESS.get().is_some() {
            return Err(duplicate());
        }
        let config = config.resolved()?;
        config.validate("setup")?;
        #[cfg(not(feature = "cuda"))]
        crate::accelerator::validate(config.limits, config.execution)?;
        #[cfg(feature = "cuda")]
        let gpus = if config.execution.required() || config.limits.gpu_requested() {
            OnceLock::from(Ok(crate::accelerator::Fleet::new(
                config.limits,
                config.execution,
            )?))
        } else {
            OnceLock::new()
        };
        let workers = config
            .limits
            .cpu
            .map(crate::workers::Workers::new)
            .transpose()?;
        PROCESS
            .set(Self {
                workers,
                #[cfg(feature = "cuda")]
                gpus,
                #[cfg(feature = "cuda")]
                ceilings: config.limits,
                origin: Instant::now(),
                budget: crate::memory::Budget::new(config.memory_budget),
                revision: AtomicU64::new(1),
                observations: Mutex::new(Collector {
                    completed: VecDeque::new(),
                    live: Statistics {
                        sequence: 1,
                        start: 0,
                        gaps: u64::from(config.collection == Collection::DISABLED),
                        config,
                        trace: VecDeque::new(),
                        totals: BTreeMap::new(),
                        folded: 0,
                        dropped: 0,
                    },
                }),
            })
            .map_err(|_| duplicate())?;
        Self::current()
    }
    /// Borrow the runtime without implicit initialization.
    pub fn current() -> Result<&'static Self> {
        PROCESS.get().ok_or_else(|| {
            Error::new(
                "current",
                Category::Configuration,
                Reason::NotInitialized,
                "call Runtime::setup once",
            )
        })
    }
    // The process has one runtime. Refill the thread's policy only after
    // configuration changes. Never retain a reference across a callback.
    #[inline]
    fn policy(&self) -> RuntimeConfig {
        thread_local! {
            static POLICY: std::cell::Cell<(u64, RuntimeConfig)> =
                const {std::cell::Cell::new((0, Runtime::DEFAULT))};
        }
        let revision = self.revision.load(Ordering::Acquire);
        let (cached, config) = POLICY.get();
        if cached == revision {
            return config;
        }
        let state = &self.state().live;
        POLICY.set((self.revision.load(Ordering::Relaxed), state.config));
        state.config
    }
    pub(crate) fn bitwise_policy(&self) -> bool {
        self.policy().bitwise
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn execution(&self) -> crate::Execution {
        self.policy().execution
    }
    fn state(&self) -> MutexGuard<'_, Collector> {
        self.observations
            .lock()
            .expect("private statistics lock poisoned")
    }
    /// Replace policy as one operation without discarding accumulated totals.
    pub fn configure(&self, config: RuntimeConfig) -> Result<()> {
        let config = config.resolved()?;
        config.validate("configure")?;
        #[cfg(not(feature = "cuda"))]
        crate::accelerator::validate(config.limits, config.execution)?;
        #[cfg(feature = "cuda")]
        self.check_selection(config.execution)?;
        let s = &mut self.state().live;
        if config.limits != s.config.limits {
            return Err(
                crate::policy::invalid("processor and VRAM ceilings are fixed at startup")
                    .during("configure"),
            );
        }
        self.budget.configure(config.memory_budget)?;
        s.sequence += 1;
        s.gaps += u64::from(config.collection == Collection::DISABLED);
        s.config = config;
        s.trim();
        self.revision.fetch_add(1, Ordering::Release);
        Ok(())
    }
    /// Currently reserved and peak numerical payload bytes, counting shared allocations once.
    pub fn memory_usage(&self) -> (usize, usize) {
        self.budget.usage()
    }
    /// Take a consistent snapshot without observing this query.
    pub fn statistics(&self) -> Statistics {
        self.state().snapshot()
    }
    pub(crate) fn check_size<T>(&self, operation: &'static str, len: usize) -> Result<()> {
        let size = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity(operation))?;
        if size > self.policy().memory_budget || size > isize::MAX as usize {
            Err(Error::capacity(operation))
        } else {
            Ok(())
        }
    }
}

// Record actual kernel use rather than predicting it from a request name. No locks or
// timing calls occur inside the component loop. Nested observations restore the outer flag.
#[derive(Default, Clone, Copy)]
pub(crate) struct Execution {
    trials: u64,
    trial_cost: Duration,
    pub(crate) emulated: bool,
    pub(crate) simd: bool,
    pub(crate) workers: usize,
    device: Option<crate::Device>,
    faer: bool,
    blas: bool,
    upload_bytes: u128,
    download_bytes: u128,
}
thread_local! {
    static PATH: std::cell::Cell<Execution> = const {std::cell::Cell::new(Execution {trials:0,trial_cost:Duration::ZERO,emulated:false,simd:false,workers:0,device:None,faer:false,blas:false,upload_bytes:0,download_bytes:0})};
}
#[cfg(feature = "cuda")]
pub(crate) fn used_gpu(device: crate::Device, blas: bool, upload: usize, download: usize) {
    let mut p = PATH.get();
    p.device = Some(device);
    p.blas |= blas;
    p.upload_bytes += upload as u128;
    p.download_bytes += download as u128;
    PATH.set(p);
}
pub(crate) fn used_faer() {
    PATH.set(Execution {
        faer: true,
        ..PATH.get()
    })
}
pub(crate) fn used_emulation() {
    PATH.set(Execution {
        emulated: true,
        ..PATH.get()
    })
}
pub(super) fn trial(extra: Duration) {
    let mut p = PATH.get();
    p.trials += 1;
    p.trial_cost += extra;
    PATH.set(p)
}
pub(crate) fn used_simd() {
    PATH.set(Execution {
        simd: true,
        ..PATH.get()
    })
}
/// Isolate this block from any request suspended on the worker.
pub(crate) fn observe_block<R>(f: impl FnOnce() -> R) -> (R, Execution) {
    let previous = PATH.take();
    let value = f();
    (value, PATH.replace(previous))
}
pub(crate) fn parallel_path(workers: usize, emulated: bool, simd: bool) {
    let path = PATH.get();
    PATH.set(Execution {
        workers: workers.max(path.workers),
        emulated: emulated || path.emulated,
        simd: simd || path.simd,
        ..path
    });
}
pub(crate) fn observing() -> bool {
    OBSERVING.get()
}
// A request collects layout changes locally. No timer or lock is needed for an
// ordinary component write. Only committed requests contribute to the profile.
thread_local! {
    static LAYOUTS: std::cell::Cell<Option<LayoutChanges>> = const { std::cell::Cell::new(None) };
    static OBSERVING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
pub(crate) fn layout_start() -> Option<Instant> {
    OBSERVING.get().then(Instant::now)
}
pub(crate) fn layout_changed(from: Layout, info: StorageInfo, started: Option<Instant>) {
    if from == info.layout || !OBSERVING.get() {
        return;
    }
    let elapsed = started.map(|start| start.elapsed()).unwrap_or_default();
    let mut changes = LAYOUTS.get().unwrap_or(LayoutChanges {
        from,
        to: from,
        count: 0,
        fused: 0,
        output_bytes: 0,
        elapsed: Duration::ZERO,
    });
    changes.count += 1;
    changes.to = info.layout;
    changes.fused += u64::from(started.is_none());
    changes.output_bytes += info.bytes as u128;
    changes.elapsed += elapsed;
    LAYOUTS.set(Some(changes));
}
/// Observe a complete operation exactly once. No per-entry dispatch or timing.
pub(crate) fn run<T>(
    operation: &'static str,
    object: Option<ObjectId>,
    dtype: &'static str,
    entries: usize,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    // Audit inside the real branch, preserving admission, observation
    // and placement. Only the path accumulator is isolated for the log.
    #[cfg(wishbone_measure)]
    let work = || {
        if !crate::measurement::active() {
            return work();
        }
        crate::measurement::record(|| format!("{operation}/{dtype}/{entries}"));
        let previous = PATH.take();
        let result = work();
        let path = PATH.replace(previous);
        crate::measurement::workers(path.workers.max(1));
        crate::measurement::kernel(|| {
            format!(
                "{operation}/simd={}/emulated={}/faer={}/blas={}/device={:?}/tx={}/rx={}",
                path.simd,
                path.emulated,
                path.faer,
                path.blas,
                path.device,
                path.upload_bytes,
                path.download_bytes
            )
        });
        result
    };
    #[cfg(wishbone_measure)]
    if crate::measurement::bypass() {
        return work().map_err(|e| e.during(operation));
    }
    let rt = Runtime::current().map_err(|e| e.during(operation))?;
    let _admission = rt.workers.as_ref().and_then(crate::workers::Workers::enter);
    let collection = rt.policy().collection;
    if collection == Collection::DISABLED {
        return work().map_err(|e| e.during(operation));
    }
    let (wait_before, reserved_before) = crate::memory::counters();
    let previous = PATH.take();
    let outer = LAYOUTS.take();
    let observing = OBSERVING.replace(true);
    let started = Instant::now();
    let result = work().map_err(|e| e.during(operation));
    let elapsed = started.elapsed();
    OBSERVING.set(observing);
    let layouts = LAYOUTS.replace(outer).filter(|_| result.is_ok());
    let (wait_after, reserved_after) = crate::memory::counters();
    let memory_wait = wait_after - wait_before;
    let s = &mut rt.state().live;
    s.sequence += 1;
    let totals = s.totals.entry((object, operation, dtype)).or_default();
    let Execution {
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
    } = PATH.replace(previous);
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
    totals.failures += u64::from(result.is_err());
    totals.entries += entries as u128;
    totals.elapsed += elapsed;
    totals.memory_wait += memory_wait;
    totals.reserved_bytes += reserved_after - reserved_before;
    if let Some(changes) = layouts {
        totals.layout_changes += changes.count;
        totals.fused_changes += changes.fused;
        totals.layout_output_bytes += changes.output_bytes;
        totals.layout_elapsed += changes.elapsed;
    }
    if collection == Collection::TRACE {
        let sequence = s.sequence;
        s.trace.push_back(Event {
            trials,
            trial_cost,
            object,
            operation,
            dtype,
            entries,
            start: started.duration_since(rt.origin),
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
            reserved_bytes: reserved_after - reserved_before,
            failure: result.as_ref().err().map(|e| e.reason),
            sequence,
        });
        s.trim();
    }
    result
}

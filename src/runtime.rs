//! Shared policy and observation. Numerical work never holds the observation lock.
use crate::{Category, Error, Reason, Result};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Mutex, MutexGuard, OnceLock,
        atomic::{AtomicU64, Ordering},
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
        Self {
            collection: Collection::SUMMARY,
            trace_capacity: 1024,
            memory_budget: usize::MAX,
            bitwise: false,
        }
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

/// Cumulative totals for one operation, object and dtype.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Record {
    /// Number of requests, including failures.
    pub calls: u64,
    /// Requests using a software arithmetic kernel for the requested encoding.
    pub emulated: u64,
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
}
/// One completed request. Timestamps are relative to runtime setup.
#[derive(Debug, Clone)]
pub struct Event {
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
    /// Per-owner aggregates. A missing owner denotes a scalar or process operation.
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
        result.totals.retain(|k, v| {
            if let Some(old) = earlier.totals.get(k) {
                v.calls -= old.calls;
                v.failures -= old.failures;
                v.emulated -= old.emulated;
                v.entries -= old.entries;
                v.elapsed -= old.elapsed;
                v.memory_wait -= old.memory_wait;
                v.reserved_bytes -= old.reserved_bytes;
            }
            v.calls != 0
        });
        Ok(result)
    }
    fn trim(&mut self) {
        while self.trace.len() > self.config.trace_capacity {
            self.trace.pop_front();
            self.dropped += 1;
        }
    }
}

/// Process singleton. Handles borrow the same state for the life of the process.
#[derive(Debug)]
pub struct Runtime {
    origin: Instant,
    pub(crate) budget: crate::memory::Budget,
    observations: Mutex<Statistics>,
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
        if PROCESS.get().is_some() {
            return Err(duplicate());
        }
        config.validate("setup")?;
        PROCESS
            .set(Self {
                origin: Instant::now(),
                budget: crate::memory::Budget::new(config.memory_budget),
                observations: Mutex::new(Statistics {
                    sequence: 1,
                    start: 0,
                    gaps: u64::from(config.collection == Collection::DISABLED),
                    config,
                    trace: VecDeque::new(),
                    totals: BTreeMap::new(),
                    dropped: 0,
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
    fn state(&self) -> MutexGuard<'_, Statistics> {
        self.observations
            .lock()
            .expect("private statistics lock poisoned")
    }
    /// Replace policy as one operation without discarding accumulated totals.
    pub fn configure(&self, config: RuntimeConfig) -> Result<()> {
        config.validate("configure")?;
        let mut s = self.state();
        self.budget.configure(config.memory_budget)?;
        s.sequence += 1;
        s.gaps += u64::from(config.collection == Collection::DISABLED);
        s.config = config;
        s.trim();
        Ok(())
    }
    /// Currently reserved and peak numerical payload bytes, counting shared allocations once.
    pub fn memory_usage(&self) -> (usize, usize) {
        self.budget.usage()
    }
    /// Take a consistent snapshot without observing this query.
    pub fn statistics(&self) -> Statistics {
        self.state().clone()
    }
    pub(crate) fn check_size<T>(&self, operation: &'static str, len: usize) -> Result<()> {
        let size = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity(operation))?;
        if size > self.state().config.memory_budget || size > isize::MAX as usize {
            Err(Error::capacity(operation))
        } else {
            Ok(())
        }
    }
}

// Record actual kernel use rather than predicting it from a request name. No locks or
// timing calls occur inside the component loop. Nested observations restore the outer flag.
thread_local! {static EMULATED:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}
pub(crate) fn used_emulation() {
    EMULATED.set(true)
}
/// Observe a complete operation exactly once. No per-entry dispatch or timing.
pub(crate) fn run<T>(
    operation: &'static str,
    object: Option<ObjectId>,
    dtype: &'static str,
    entries: usize,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let rt = Runtime::current().map_err(|e| e.during(operation))?;
    let collection = rt.state().config.collection;
    if collection == Collection::DISABLED {
        return work().map_err(|e| e.during(operation));
    }
    let (wait_before, reserved_before) = crate::memory::counters();
    let previous = EMULATED.replace(false);
    let started = Instant::now();
    let result = work().map_err(|e| e.during(operation));
    let elapsed = started.elapsed();
    let (wait_after, reserved_after) = crate::memory::counters();
    let memory_wait = wait_after - wait_before;
    let mut s = rt.state();
    s.sequence += 1;
    let totals = s.totals.entry((object, operation, dtype)).or_default();
    let emulated = EMULATED.replace(previous);
    totals.emulated += u64::from(emulated);
    totals.calls += 1;
    totals.failures += u64::from(result.is_err());
    totals.entries += entries as u128;
    totals.elapsed += elapsed;
    totals.memory_wait += memory_wait;
    totals.reserved_bytes += reserved_after - reserved_before;
    if collection == Collection::TRACE {
        let sequence = s.sequence;
        s.trace.push_back(Event {
            object,
            operation,
            dtype,
            entries,
            start: started.duration_since(rt.origin),
            elapsed,
            memory_wait,
            emulated,
            failure: result.as_ref().err().map(|e| e.reason),
            sequence,
        });
        s.trim();
    }
    result
}

//! Authority to adjust CPU participation and observe allocation history.
use super::{
    Collection, Runtime, RuntimeConfig, RuntimeOwner, Severity, scope::Reservation,
    statistics::Observer,
};
use crate::{Error, Reason, Result, policy::invalid};
use std::{
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

pub use super::scope::ExecutionScope;
pub use crate::policy::{
    Bytes, CPU, Cpu, Device, Devices, GPU, Gpu, Limit, Limits, PerDevice, Percent, RAM, Ram,
    Threads, Units, VRAM, Vram, bytes, devices, gib, mib, per_device, percent, threads, units,
};

/// Owner of an allocation decision. The containing history identifies the exact grant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Initiator {
    /// The standalone application's resource owner.
    Application,
    /// The scheduler responsible for this task.
    Scheduler,
}

/// A completed request to change the CPU allocation. Times share the observer's origin.
#[derive(Debug, Clone, Copy)]
pub struct AllocationEvent {
    /// Monotone order in this observation history.
    pub sequence: u64,
    /// Application or managed task scheduler.
    pub initiator: Initiator,
    /// Limit in CPU threads before admission.
    pub previous: usize,
    /// Requested worker limit in CPU threads.
    pub requested: usize,
    /// Resulting limit after completion or rejection.
    pub resulting: usize,
    /// Time at which the request arrived.
    pub requested_at: Duration,
    /// Time at which old work had drained or the request was refused.
    pub completed_at: Duration,
    /// Failure reason. Successful changes have no error.
    pub failure: Option<Reason>,
    /// Logging level selected for this outcome.
    pub severity: Severity,
}

/// Allocation counts for one snapshot or measurement interval.
#[derive(Debug, Default, Clone, Copy)]
pub struct AllocationSummary {
    /// Successful changes to the worker budget.
    pub changes: u64,
    /// Rejected changes.
    pub failures: u64,
    /// Allocation events evicted from this bounded trace.
    pub dropped: u64,
}

/// Read-only CPU allocation in threads. Active work can briefly exceed a new lower limit.
#[derive(Debug, Clone, Copy)]
pub struct Resources {
    /// Maximum this owner can request.
    pub ceiling: usize,
    /// Currently permitted workers for new work.
    pub limit: usize,
}

/// Control of one process or grant. Only the installer can obtain this handle.
pub struct ResourceControl<'a>(&'a Runtime);

/// Completion of a CPU allocation change. Dropping this handle never cancels the change.
#[derive(Debug, Clone)]
pub struct Adjustment(Arc<(Mutex<bool>, Condvar)>);
impl Adjustment {
    /// Whether the owner can now reassign all released capacity.
    pub fn is_complete(&self) -> bool {
        *self.0.0.lock().unwrap()
    }
    /// Wait for pre-existing work to drain. An admitted job cannot wait for itself.
    pub fn wait(&self) -> Result<()> {
        let (lock, signal) = &*self.0;
        let mut done = lock.lock().unwrap();
        if !*done && crate::workers::admitted() {
            return Err(invalid("cannot wait for a resize from admitted work"));
        }
        while !*done {
            done = signal.wait(done).unwrap();
        }
        Ok(())
    }
}

impl RuntimeOwner {
    /// Adjust the process worker allocation. A managed host adjusts individual grants.
    pub fn resources(&self) -> ResourceControl<'_> {
        ResourceControl(self)
    }

    /// Control this managed task's workers within its original authorization.
    pub fn allocation<'a>(&self, scope: &'a ExecutionScope) -> ResourceControl<'a> {
        ResourceControl(&scope.0)
    }
}
impl Runtime {
    /// Read the active limit and the original authorization, independent of logging.
    pub fn resources(&self) -> Resources {
        self.workers.as_ref().map_or_else(
            || Resources {
                ceiling: self.cpu_threads(),
                limit: self.cpu_threads(),
            },
            |pool| Resources {
                ceiling: pool.capacity(),
                limit: pool.limit(),
            },
        )
    }
}

impl ResourceControl<'_> {
    /// Request a new CPU limit. A reduction takes effect for admission immediately.
    /// Await completion before reusing the released capacity in another grant.
    pub fn resize(&self, _: Cpu, requested: Threads) -> Result<Adjustment> {
        let result = Adjustment(Arc::default());
        let rt = self.0;
        let change = PendingResize {
            handle: result.clone(),
            started: Instant::now(),
            requested: requested.0,
            previous: 0,
            observer: rt.observations.clone(),
            policy: rt.policy(),
            grant: rt.grant.clone(),
            managed: rt.host.is_some() || rt.grant.is_some(),
        };
        let Some(workers) = &rt.workers else {
            return Err(change.reject(
                rt.cpu_threads(),
                invalid("resize the allocation of a managed task"),
            ));
        };
        workers.adjust(change)?;
        Ok(result)
    }
}

/// Held independently of the initiating thread until outstanding work is within budget.
#[derive(Debug)]
pub(crate) struct PendingResize {
    handle: Adjustment,
    started: Instant,
    requested: usize,
    previous: usize,
    observer: Arc<Observer>,
    policy: RuntimeConfig,
    grant: Option<Arc<Reservation>>,
    managed: bool,
}

impl PendingResize {
    pub(crate) fn requested(&self) -> usize {
        self.requested
    }
    pub(crate) fn begin(&mut self, previous: usize) -> Result<()> {
        self.previous = previous;
        if self.requested > previous
            && let Some(g) = &self.grant
        {
            g.reassign(self.requested)?;
        }
        Ok(())
    }
    fn record(&self, failure: Option<Reason>) {
        let severity = if failure.is_some() {
            Severity::Critical
        } else {
            Severity::Important
        };
        if self.policy.collection == Collection::DISABLED
            || severity < self.policy.minimum_severity
            || (self.requested == self.previous && failure.is_none())
        {
            return;
        }
        self.observer.allocation(
            self.policy.collection,
            self.started,
            AllocationEvent {
                initiator: if self.managed {
                    Initiator::Scheduler
                } else {
                    Initiator::Application
                },
                sequence: 0,
                previous: self.previous,
                requested: self.requested,
                resulting: if failure.is_some() {
                    self.previous
                } else {
                    self.requested
                },
                requested_at: Duration::ZERO,
                completed_at: Duration::ZERO,
                failure,
                severity,
            },
        );
    }
    pub(crate) fn reject(mut self, previous: usize, error: Error) -> Error {
        self.previous = previous;
        self.record(Some(error.reason));
        error.during("resize")
    }
    pub(crate) fn complete(self) {
        if self.requested < self.previous
            && let Some(g) = &self.grant
        {
            g.reassign(self.requested).expect("reductions always fit");
        }
        self.record(None);
        let (lock, signal) = &*self.handle.0;
        *lock.lock().unwrap() = true;
        signal.notify_all();
    }
}

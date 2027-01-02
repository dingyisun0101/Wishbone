//! Process admission, immutable resource ceilings and versioned policy.
//! Configuration can publish a new observation policy. Observation never
//! needs the settings lock, even when an owner retires during a request.
use super::{Statistics, statistics::Observer};
use crate::{Category, Error, Reason, Result};
use std::sync::{
    Arc, Mutex, OnceLock,
    atomic::{AtomicU64, Ordering},
};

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
    /// Minimum severity included in aggregate and individual observations.
    pub minimum_severity: super::Severity,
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
    pub(super) fn validate(self, op: &'static str) -> Result<()> {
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

/// Process singleton. Handles borrow the same state for the life of the process.
#[derive(Debug)]
pub struct Runtime {
    #[cfg(feature = "cuda")]
    pub(crate) gpus: OnceLock<Result<crate::accelerator::Fleet>>,
    #[cfg(feature = "cuda")]
    pub(crate) ceilings: crate::Limits,
    pub(crate) workers: Option<crate::workers::Workers>,
    pub(super) settings: Mutex<RuntimeConfig>,
    pub(crate) budget: Arc<crate::memory::Budget>,
    pub(crate) host: Option<super::scope::Host>,
    pub(crate) grant: Option<Arc<super::scope::Reservation>>,
    pub(super) revision: AtomicU64,
    pub(super) observations: Arc<Observer>,
}
pub(super) static PROCESS: OnceLock<RuntimeOwner> = OnceLock::new();

/// Administrative authority returned only to the successful installer.
/// Pass a shared Runtime or ExecutionScope to libraries that only execute work.
#[derive(Debug)]
pub struct RuntimeOwner(Runtime);
impl std::ops::Deref for RuntimeOwner {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        &self.0
    }
}

/// Read access to the current process or managed task, without configuration authority.
#[derive(Debug)]
pub struct RuntimeView(super::scope::Active);
impl std::ops::Deref for RuntimeView {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        &self.0
    }
}

impl Runtime {
    pub(crate) fn install(config: RuntimeConfig, managed: bool) -> Result<&'static RuntimeOwner> {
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
        let host = managed
            .then(|| super::scope::Host::new(config))
            .transpose()?;
        let workers = if managed {
            None
        } else {
            Some(match config.limits.cpu {
                Some(quota) => crate::workers::Workers::new(quota)?,
                None => crate::workers::Workers::automatic()?,
            })
        };
        PROCESS
            .set(RuntimeOwner(Self {
                workers,
                #[cfg(feature = "cuda")]
                gpus,
                #[cfg(feature = "cuda")]
                ceilings: config.limits,
                settings: Mutex::new(config),
                budget: Arc::new(crate::memory::Budget::new(config.memory_budget)),
                host,
                grant: None,
                revision: AtomicU64::new(1),
                observations: Arc::new(Observer::new(config)),
            }))
            .map_err(|_| duplicate())?;
        Ok(PROCESS.get().expect("installed runtime"))
    }

    /// Inspect the active allocation. A managed process requires an entered scope.
    /// ```compile_fail
    /// use wishbone::prelude::*;
    /// Runtime::current().unwrap().configure(Runtime::DEFAULT).unwrap();
    /// ```
    pub fn current() -> Result<RuntimeView> {
        Self::active().map(RuntimeView)
    }
    pub(crate) fn process() -> Result<&'static Self> {
        PROCESS.get().map(|owner| &owner.0).ok_or_else(|| {
            Error::new(
                "current",
                Category::Configuration,
                Reason::NotInitialized,
                "start the runtime once with Runtime::DEFAULT.start() or a configured policy",
            )
        })
    }
    // The process has one runtime. Refill the thread's policy only after
    // configuration changes. Never retain a reference across a callback.
    #[inline]
    pub(super) fn policy(&self) -> RuntimeConfig {
        if self.grant.is_some() {
            return *self.settings.lock().unwrap();
        }
        thread_local! {
            static POLICY: std::cell::Cell<(u64, RuntimeConfig)> =
                const {std::cell::Cell::new((0, Runtime::DEFAULT))};
        }
        let revision = self.revision.load(Ordering::Acquire);
        let (cached, config) = POLICY.get();
        if cached == revision {
            return config;
        }
        let policy = self.settings.lock().unwrap();
        POLICY.set((self.revision.load(Ordering::Relaxed), *policy));
        *policy
    }
    pub(crate) fn bitwise_policy(&self) -> bool {
        self.policy().bitwise
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn execution(&self) -> crate::Execution {
        self.policy().execution
    }
}
impl RuntimeOwner {
    /// Replace policy as one operation without discarding accumulated totals.
    pub fn configure(&self, config: RuntimeConfig) -> Result<()> {
        if self.host.is_some() || self.grant.is_some() {
            return Err(crate::policy::invalid(
                "managed budgets and policies are fixed",
            ));
        }
        let config = config.resolved()?;
        config.validate("configure")?;
        #[cfg(not(feature = "cuda"))]
        crate::accelerator::validate(config.limits, config.execution)?;
        #[cfg(feature = "cuda")]
        self.check_selection(config.execution)?;
        let mut policy = self.settings.lock().unwrap();
        if config.limits != policy.limits {
            return Err(
                crate::policy::invalid("processor and VRAM ceilings are fixed at startup")
                    .during("configure"),
            );
        }
        self.budget.configure(config.memory_budget)?;
        *policy = config;
        self.observations.configure(config);
        self.revision.fetch_add(1, Ordering::Release);
        Ok(())
    }
}
impl Runtime {
    /// Currently reserved and peak numerical payload bytes, counting shared allocations once.
    pub fn memory_usage(&self) -> (usize, usize) {
        self.budget.usage()
    }
    /// Take a consistent snapshot without observing this query.
    pub fn statistics(&self) -> Statistics {
        self.observations.snapshot()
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

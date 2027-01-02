//! Managed execution, independent of the scheduler and its task types.
use super::{Runtime, RuntimeConfig, Statistics, statistics::Observer};
use crate::{
    Device, Error, Execution, Result,
    policy::{Quota, invalid},
};
use std::{
    cell::RefCell,
    ops::Deref,
    sync::{Arc, Mutex, OnceLock, Weak, atomic::AtomicU64},
};

#[derive(Default, Debug)]
struct Occupied {
    threads: usize,
    bytes: usize,
    devices: Vec<Device>,
}

#[derive(Debug)]
pub(crate) struct Host {
    pub(crate) capacity: usize,
    bytes: usize,
    occupied: Mutex<Occupied>,
}
impl Host {
    pub(super) fn new(config: RuntimeConfig) -> Result<Self> {
        let visible = std::thread::available_parallelism()
            .map_err(|_| Error::capacity("threads"))?
            .get();
        let capacity = config
            .limits
            .cpu
            .map_or(Ok(visible), |q| q.resolve(visible))?;
        Ok(Self {
            capacity,
            bytes: config.memory_budget,
            occupied: Mutex::default(),
        })
    }
}

/// The host guard must outlive workers, payloads and pinned buffer loans.
pub(crate) struct Reservation {
    host: &'static Host,
    pub(super) threads: std::sync::atomic::AtomicUsize,
    bytes: usize,
    pub(crate) device: Option<Device>,
    _guard: Box<dyn Send + Sync>,
}
impl std::fmt::Debug for Reservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reservation")
            .field("threads", &self.threads)
            .field("bytes", &self.bytes)
            .field("device", &self.device)
            .finish_non_exhaustive()
    }
}
impl Reservation {
    // The host lock also serializes allocations by competing task owners.
    pub(super) fn reassign(&self, target: usize) -> Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let mut occupied = self.host.occupied.lock().unwrap();
        let others = occupied.threads - self.threads.load(Relaxed);
        if target > self.host.capacity - others {
            return Err(Error::new(
                "resize",
                crate::Category::Resources,
                crate::Reason::Capacity,
                "other grants retain the requested workers",
            ));
        }
        occupied.threads = others + target;
        self.threads.store(target, Relaxed);
        Ok(())
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        let mut s = self.host.occupied.lock().unwrap();
        s.threads -= *self.threads.get_mut();
        s.bytes -= self.bytes;
        if let Some(d) = self.device {
            s.devices.retain(|v| *v != d);
        }
    }
}

/// A task's shared execution context. Cloning the context never duplicates capacity.
#[derive(Clone, Debug)]
pub struct ExecutionScope(pub(super) Arc<Runtime>);
pub(crate) type Binding = Arc<OnceLock<Weak<Runtime>>>;
thread_local! {
 static TASK:RefCell<Option<Arc<Runtime>>>=const{RefCell::new(None)};
 static WORKER:RefCell<Option<Binding>>=const{RefCell::new(None)};
}
pub(crate) fn bind_worker(binding: Binding) {
    WORKER.with(|w| w.replace(Some(binding)));
}
pub(crate) fn task() -> Option<Arc<Runtime>> {
    TASK.with(|t| t.borrow().clone())
        .or_else(|| WORKER.with(|w| w.borrow().as_ref()?.get()?.upgrade()))
}
#[derive(Debug)]
pub(crate) enum Active {
    Process(&'static Runtime),
    Task(Arc<Runtime>),
}
impl Deref for Active {
    type Target = Runtime;
    fn deref(&self) -> &Runtime {
        match self {
            Self::Process(v) => v,
            Self::Task(v) => v,
        }
    }
}
impl RuntimeConfig {
    /// Start a process whose numerical work always runs under explicit task grants.
    pub fn start_managed(self) -> Result<&'static super::RuntimeOwner> {
        Runtime::install(self, true)
    }
}
impl Runtime {
    #[inline]
    pub(crate) fn active() -> Result<Active> {
        let rt = Self::process()?;
        if rt.host.is_none() {
            return Ok(Active::Process(rt));
        }
        task()
            .map(Active::Task)
            .ok_or_else(|| invalid("managed numerical work requires an execution scope"))
    }
}
impl super::RuntimeOwner {
    /// Reserve a task's share of CPU, RAM and optionally one exclusive GPU partition.
    /// Pass the scheduler's ownership token, or `()` when no external owner exists.
    /// Set `limit(GPU, devices(1))` for an automatic GPU or select a device explicitly.
    pub fn grant(
        &'static self,
        mut config: RuntimeConfig,
        guard: impl Send + Sync + 'static,
    ) -> Result<ExecutionScope> {
        let host = self
            .host
            .as_ref()
            .ok_or_else(|| invalid("start a managed runtime before requesting grants"))?;
        let parent = self.policy();
        let threads = config
            .limits
            .cpu
            .unwrap_or(Quota::Count(1))
            .resolve(host.capacity)?;
        if let Some(q) = config.limits.ram.take() {
            config.memory_budget = q.resolve(host.bytes)?;
        }
        if config.memory_budget == usize::MAX {
            config.memory_budget = host.bytes;
        }
        config.limits.cpu = Some(Quota::Count(threads));
        config.bitwise |= parent.bitwise;
        config.validate("grant")?;
        if config.limits.gpu.is_some_and(|n| n != 1)
            || config.limits.units.is_some()
            || config.limits.vram.is_some()
        {
            return Err(invalid(
                "a grant leases one whole device partition configured at startup",
            ));
        }
        let needs_gpu = config.execution.required() || config.limits.gpu_requested();
        if needs_gpu && !(parent.limits.gpu_requested() || parent.execution.required()) {
            return Err(invalid("no device partition admitted by host"));
        }
        let available = if needs_gpu {
            self.gpu_usage()?
        } else {
            Vec::new()
        };
        let mut s = host.occupied.lock().unwrap();
        if threads > host.capacity - s.threads || config.memory_budget > host.bytes - s.bytes {
            return Err(Error::capacity("grant"));
        }
        let device = if needs_gpu {
            let chosen = available
                .into_iter()
                .map(|v| v.device)
                .find(|d| {
                    !s.devices.contains(d)
                        && !matches!(config.execution,Execution::Device(wanted) if wanted!=*d)
                })
                .ok_or_else(|| Error::capacity("grant"))?;
            s.devices.push(chosen);
            config.limits.gpu = Some(1);
            Some(chosen)
        } else {
            None
        };
        s.threads += threads;
        s.bytes += config.memory_budget;
        drop(s);
        let guard = Arc::new(Reservation {
            host,
            threads: threads.into(),
            bytes: config.memory_budget,
            device,
            _guard: Box::new(guard),
        });
        let binding = Binding::default();
        let workers =
            crate::workers::Workers::with_binding(Quota::Count(threads), Some(binding.clone()))?;
        let mut budget = crate::memory::Budget::new(config.memory_budget);
        budget.reservation = Some(guard.clone());
        let rt = Arc::new(Runtime {
            workers: Some(workers),
            #[cfg(feature = "cuda")]
            gpus: OnceLock::new(),
            #[cfg(feature = "cuda")]
            ceilings: config.limits,
            settings: Mutex::new(config),
            budget: Arc::new(budget),
            host: None,
            grant: Some(guard),
            revision: AtomicU64::new(1),
            observations: Arc::new(Observer::new(config)),
        });
        binding.set(Arc::downgrade(&rt)).unwrap();
        Ok(ExecutionScope(rt))
    }
}
impl ExecutionScope {
    /// Execute immediately. Concurrent callers share permits. A nested call may only reuse the same grant.
    pub fn run<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(old) = task() {
            return if Arc::ptr_eq(&old, &self.0) {
                work()
            } else {
                Err(invalid("cannot change grant inside a running task"))
            };
        }
        struct Clear;
        impl Drop for Clear {
            fn drop(&mut self) {
                TASK.with(|t| t.take());
            }
        }
        TASK.with(|t| t.replace(Some(self.0.clone())));
        let _clear = Clear;
        work()
    }
    /// Statistics for this grant only, including the effective configuration.
    pub fn statistics(&self) -> Statistics {
        self.0.statistics()
    }
    /// Currently retained and peak host payload bytes for this grant.
    pub fn memory_usage(&self) -> (usize, usize) {
        self.0.memory_usage()
    }
    /// Device exclusively leased to this grant, if any.
    pub fn device(&self) -> Option<Device> {
        self.0.grant.as_ref().and_then(|g| g.device)
    }
}

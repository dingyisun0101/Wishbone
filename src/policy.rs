//! Configuration belongs to the application. Placement travels with a calculation.
use crate::{Category, Collection, Error, Reason, Result, Runtime, RuntimeConfig};
use std::cell::Cell;

/// A visible accelerator. Handles are valid only in the current process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Device {
    pub(crate) ordinal: usize,
    pub(crate) memory: usize,
    pub(crate) units: usize,
    #[cfg(feature = "cuda")]
    pub(crate) fp32_to_fp64: u32,
}
impl Device {
    /// Driver enumeration order, starting at zero.
    pub fn ordinal(self) -> usize {
        self.ordinal
    }
    /// Total physical bytes exposed by the device.
    pub fn memory(self) -> usize {
        self.memory
    }
    /// Streaming multiprocessors reported by the driver.
    pub fn units(self) -> usize {
        self.units
    }
}

/// Required placement of numerical kernels. Metadata stays on the host.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Execution {
    /// Permit any eligible implementation.
    #[default]
    Automatic,
    /// Use CPU workers only.
    Cpu,
    /// Require an eligible accelerator.
    Gpu,
    /// Require this process-visible accelerator.
    Device(Device),
}
impl Execution {
    /// Select a specific accelerator discovered by the runtime.
    pub const fn device(device: Device) -> Self {
        Self::Device(device)
    }
    pub(crate) fn required(self) -> bool {
        matches!(self, Self::Gpu | Self::Device(_))
    }
}
/// Let Wishbone choose an eligible execution path.
pub const AUTOMATIC: Execution = Execution::Automatic;
/// No statistics.
pub const DISABLED: Collection = Collection::DISABLED;
/// Aggregate operation statistics.
pub const SUMMARY: Collection = Collection::SUMMARY;
/// Aggregate statistics and bounded events.
pub const TRACE: Collection = Collection::TRACE;

macro_rules! resource {
    ($kind:ident,$key:ident,$doc:literal) => {
        #[doc=$doc]
        #[derive(Debug, Clone, Copy)]
        pub struct $kind;
        #[doc=$doc]
        pub const $key: $kind = $kind;
    };
}
resource!(Cpu, CPU, "Host numerical workers.");
resource!(Gpu, GPU, "GPU execution resources.");
resource!(Ram, RAM, "Shared host numerical memory.");
resource!(Vram, VRAM, "Numerical memory per GPU.");
impl From<Cpu> for Execution {
    fn from(_: Cpu) -> Self {
        Self::Cpu
    }
}
impl From<Gpu> for Execution {
    fn from(_: Gpu) -> Self {
        Self::Gpu
    }
}

/// A typed resource limit. Resource and quantity must match.
pub trait Limit<R> {
    #[doc(hidden)]
    fn apply(self, settings: &mut RuntimeConfig);
}
macro_rules! quantity {
    ($kind:ident,$ctor:ident,$doc:literal) => {
        #[doc=$doc]
        #[derive(Clone, Copy, Debug)]
        pub struct $kind(pub(crate) usize);
        #[doc=$doc]
        pub const fn $ctor(n: usize) -> $kind {
            $kind(n)
        }
    };
}
quantity!(
    Threads,
    threads,
    "Maximum simultaneous CPU workers, including serial numerical requests."
);
quantity!(
    Devices,
    devices,
    "Maximum number of GPUs admitted to the process."
);
quantity!(
    Percent,
    percent,
    "Integer percentage of available capacity, rounded down."
);
quantity!(Bytes, bytes, "Memory limit in bytes.");
quantity!(
    Units,
    units,
    "Maximum number of active streaming multiprocessors per GPU."
);
/// Memory limit in binary mebibytes.
pub const fn mib(n: usize) -> Bytes {
    Bytes(match n.checked_mul(1 << 20) {
        Some(v) => v,
        None => 0,
    })
}
/// Memory limit in binary gibibytes.
pub const fn gib(n: usize) -> Bytes {
    Bytes(match n.checked_mul(1 << 30) {
        Some(v) => v,
        None => 0,
    })
}
/// Explicit per-device scope for a memory limit.
pub struct PerDevice<T>(T);
/// Apply a memory limit separately to each admitted GPU.
pub const fn per_device<T>(v: T) -> PerDevice<T> {
    PerDevice(v)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Quota {
    Count(usize),
    Fraction(usize),
}
impl Quota {
    pub(crate) fn resolve(self, total: usize) -> Result<usize> {
        let n = match self {
            Self::Count(v) => v,
            Self::Fraction(v @ 1..=100) => total / 100 * v + (total % 100) * v / 100,
            Self::Fraction(_) => 0,
        };
        if n == 0 || n > total {
            Err(invalid(
                "quantity is zero, excessive or outside 1..=100 percent",
            ))
        } else {
            Ok(n)
        }
    }
}
/// Startup resource ceilings, independent of the current placement.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub(crate) cpu: Option<Quota>,
    pub(crate) gpu: Option<usize>,
    pub(crate) ram: Option<Quota>,
    pub(crate) vram: Option<Quota>,
    pub(crate) units: Option<Quota>,
}
impl Limits {
    pub(crate) const EMPTY: Self = Self {
        cpu: None,
        gpu: None,
        ram: None,
        vram: None,
        units: None,
    };
    pub(crate) fn gpu_requested(self) -> bool {
        self.gpu.is_some() || self.vram.is_some() || self.units.is_some()
    }
}
macro_rules! ceiling {
    ($resource:ty, $quantity:ty,$field:ident,$fn:expr) => {
        impl Limit<$resource> for $quantity {
            fn apply(self, settings: &mut RuntimeConfig) {
                settings.limits.$field = Some(($fn)(self.0));
            }
        }
    };
}
ceiling!(Cpu, Threads, cpu, Quota::Count);
ceiling!(Cpu, Percent, cpu, Quota::Fraction);
ceiling!(Gpu, Devices, gpu, std::convert::identity);
ceiling!(Gpu, Units, units, Quota::Count);
ceiling!(Gpu, Percent, units, Quota::Fraction);
ceiling!(Ram, Percent, ram, Quota::Fraction);
ceiling!(Vram, Percent, vram, Quota::Fraction);
ceiling!(Vram, PerDevice<Bytes>, vram, |v: Bytes| Quota::Count(v.0));
impl Limit<Ram> for Bytes {
    fn apply(self, cfg: &mut RuntimeConfig) {
        cfg.memory_budget = self.0;
        cfg.limits.ram = None
    }
}
pub(crate) fn invalid(msg: &str) -> Error {
    Error::new("setup", Category::Configuration, Reason::InvalidPolicy, msg)
}
pub(crate) fn unsupported(msg: &str) -> Error {
    Error::new("execute_on", Category::Unsupported, Reason::NoKernel, msg)
}

impl RuntimeConfig {
    /// Override placement for all subsequent calculations without a local selection.
    pub fn execute_on(mut self, target: impl Into<Execution>) -> Self {
        self.execution = target.into();
        self
    }
    /// Choose operation statistics.
    pub const fn collect(mut self, level: Collection) -> Self {
        self.collection = level;
        self
    }
    /// Require thread-independent component bits.
    pub const fn bitwise(mut self, value: bool) -> Self {
        self.bitwise = value;
        self
    }
    /// Set the maximum retained trace length.
    pub const fn trace_capacity(mut self, n: usize) -> Self {
        self.trace_capacity = n;
        self
    }
    /// Set a hard resource ceiling. A later setting for the same quantity replaces it.
    /// ```compile_fail
    /// use wishbone::{prelude::*,runtime::*};
    /// let _ = Runtime::DEFAULT.limit(RAM, threads(4));
    /// ```
    pub fn limit<R>(mut self, _: R, value: impl Limit<R>) -> Self {
        value.apply(&mut self);
        self
    }
    /// Validate and install this policy exactly once. On failure setup is retryable.
    pub fn start(self) -> Result<&'static crate::runtime::RuntimeOwner> {
        Runtime::install(self, false)
    }
    pub(crate) fn resolved(mut self) -> Result<Self> {
        if let Some(limit) = self.limits.ram {
            let mem = std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|s| {
                    s.lines().find_map(|l| {
                        l.strip_prefix("MemTotal:")?
                            .split_whitespace()
                            .next()?
                            .parse::<usize>()
                            .ok()
                    })
                })
                .and_then(|n| n.checked_mul(1024))
                .ok_or_else(|| unsupported("physical RAM size unavailable"))?;
            self.memory_budget = limit.resolve(mem)?;
            self.limits.ram = None;
        }
        Ok(self)
    }
}
impl Runtime {
    /// Uninstalled policy with automatic placement and critical-only summaries.
    pub const DEFAULT: RuntimeConfig = RuntimeConfig {
        collection: SUMMARY,
        minimum_severity: crate::runtime::CRITICAL,
        trace_capacity: 1024,
        memory_budget: usize::MAX,
        bitwise: false,
        execution: AUTOMATIC,
        limits: Limits::EMPTY,
    };
    /// Discover visible accelerators without installing a process runtime.
    pub fn devices() -> Result<Vec<Device>> {
        crate::accelerator::devices()
    }
    /// Maximum worker count for the active pool.
    pub fn cpu_threads(&self) -> usize {
        if let Some(host) = &self.host {
            return host.capacity;
        }
        self.workers
            .as_ref()
            .map_or_else(rayon::current_num_threads, |p| p.count())
    }
}

thread_local! {
    static OVERRIDE:Cell<Option<Execution>>=const{Cell::new(None)};
}
pub(crate) fn selection() -> Option<Execution> {
    OVERRIDE.get()
}
/// Dynamic scope only covers immediate work for one calculation step. No state
/// survives its return, even when an error or panic unwinds the operation.
pub(crate) struct Scope {
    previous: Option<Execution>,
    #[cfg(feature = "cuda")]
    _lease: Option<crate::accelerator::Lease<'static>>,
}
impl Scope {
    pub(crate) fn enter(value: Option<Execution>) -> Self {
        Self {
            previous: OVERRIDE.replace(value),
            #[cfg(feature = "cuda")]
            _lease: None,
        }
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn assigned(device: Device, lease: crate::accelerator::Lease<'static>) -> Self {
        Self {
            previous: OVERRIDE.replace(Some(Execution::device(device))),
            _lease: Some(lease),
        }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        OVERRIDE.set(self.previous);
    }
}

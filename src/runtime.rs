//! Process configuration, resource limits and aggregate measurements.
pub mod calibration;
mod execution;
pub(crate) mod exploration;
mod identity;
mod logging;
mod management;
pub mod parallel;
pub(crate) mod planning;
mod record;
mod report;
pub mod resources;
pub(crate) mod scope;
pub mod statistics;
mod tracking;
/// Process setup, placement and observation policy.
pub mod configuration {
    pub use super::logging::{CRITICAL, IMPORTANT, NORMAL, Severity};
    pub use super::management::{Collection, RuntimeConfig};
    pub use crate::policy::{AUTOMATIC, DISABLED, Execution, SUMMARY, TRACE};
}
pub use configuration::{
    AUTOMATIC, CRITICAL, Collection, DISABLED, Execution, IMPORTANT, NORMAL, RuntimeConfig,
    SUMMARY, Severity, TRACE,
};
pub(crate) use execution::{run, run_scalar};
pub use identity::ObjectId;
pub(crate) use identity::Owner;
pub use management::{Runtime, RuntimeOwner, RuntimeView};
pub use resources::{
    Bytes, CPU, Cpu, Device, Devices, ExecutionScope, GPU, Gpu, Limit, Limits, PerDevice, Percent,
    RAM, Ram, Threads, Units, VRAM, Vram, bytes, devices, gib, mib, per_device, percent, threads,
    units,
};
use statistics::{Record, Statistics};
use tracking::trial;
#[cfg(feature = "cuda")]
pub(crate) use tracking::used_gpu;
pub(crate) use tracking::{
    layout_changed, layout_start, observe_block, observing, parallel_path, used_emulation,
    used_faer, used_simd,
};

/// Per-event, layout and accelerator resource details.
pub mod diagnostics {
    pub use super::record::{Event, LayoutChanges};
    pub use crate::accelerator::GpuUsage;
}

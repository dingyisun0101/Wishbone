//! Process configuration, resource limits and aggregate measurements.
mod calibration;
pub use calibration::{Alternative, Calibration, Cost, SweepChoice};
mod execution;
pub(crate) mod exploration;
mod identity;
mod logging;
mod management;
pub(crate) mod planning;
mod record;
mod report;
pub(crate) mod scope;
mod statistics;
pub use scope::ExecutionScope;
mod tracking;
pub use crate::policy::{
    AUTOMATIC, Bytes, CPU, Cpu, DISABLED, Device, Devices, Execution, GPU, Gpu, Limit, Limits,
    PerDevice, Percent, RAM, Ram, SUMMARY, TRACE, Threads, Units, VRAM, Vram, bytes, devices, gib,
    mib, per_device, percent, threads, units,
};
pub(crate) use execution::{run, run_scalar};
pub use identity::ObjectId;
pub(crate) use identity::Owner;
pub use logging::{CRITICAL, IMPORTANT, NORMAL, Severity};
pub use management::{Collection, Runtime, RuntimeConfig};
pub use record::Record;
pub use report::{Report, ReportFilter, ReportOrder, ReportRows, SummaryRow};
pub use statistics::Statistics;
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

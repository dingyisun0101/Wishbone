//! Process configuration, resource limits and aggregate measurements.
mod engine;
pub(crate) mod exploration;
mod report;
pub use crate::policy::{
    AUTOMATIC, Bytes, CPU, Cpu, DISABLED, Device, Devices, Execution, GPU, Gpu, Limit, Limits,
    PerDevice, Percent, RAM, Ram, SUMMARY, TRACE, Threads, Units, VRAM, Vram, bytes, devices, gib,
    mib, per_device, percent, threads, units,
};
pub(crate) use engine::*;
pub use engine::{Collection, ObjectId, Record, Runtime, RuntimeConfig, Statistics};
pub use report::{Report, ReportFilter, ReportOrder, ReportRows, SummaryRow};

/// Per-event, layout and accelerator resource details.
pub mod diagnostics {
    pub use super::engine::{Event, LayoutChanges};
    pub use crate::accelerator::GpuUsage;
}

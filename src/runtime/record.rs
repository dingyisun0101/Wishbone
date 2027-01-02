//! Immutable diagnostic events and the additive counters used by reports.
use super::ObjectId;
use crate::{Layout, Reason};
use std::time::Duration;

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
    /// Requests with a recorded accelerator, including any that failed.
    pub gpu: u64,
    /// Requests using faer for CPU matrix products.
    pub faer: u64,
    /// Requests using cuBLAS or cuSPARSE under the current numerical policy.
    pub blas: u64,
    /// Bytes of numerical data and index tables sent from the host.
    pub upload_bytes: u128,
    /// Numerical payload returned to the host.
    pub download_bytes: u128,
    /// Successful requests classified as important, counted once per request.
    pub important: u64,
    /// Critical requests. Normal requests equal calls minus important and failures.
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
        self.important += other.important;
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
    pub(super) fn subtract(&mut self, other: &Self) {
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
        self.important -= other.important;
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
    /// Severity assigned at completion, before applying the log threshold.
    pub severity: super::Severity,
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
    pub(super) sequence: u64,
}

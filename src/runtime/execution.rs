//! The numerical request boundary. Admission is independent of collection.
//! Kernel errors keep their identity in all modes, including direct controls.
use super::{Collection, ObjectId, Runtime, tracking};
use crate::Result;
use crate::accelerator::Route;

/// Only unplaced scalar work can run directly before process setup. Test the
/// installation itself, so a missing task grant can never select this path.
/// Explicit placements require a runtime even if they request the CPU.
pub(crate) fn run_scalar<T>(
    placement: Option<crate::Execution>,
    route: Route,
    dtype: &'static str,
    work: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let operation = route.label();
    if placement.is_none() && super::management::PROCESS.get().is_none() {
        return work().map_err(|e| e.during(operation));
    }
    if placement.is_some() {
        Runtime::active().map_err(|e| e.during(operation))?;
    }
    let _scope = crate::accelerator::enter(placement, route).map_err(|e| e.during(operation))?;
    run(operation, None, dtype, 1, work)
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
        let (result, path) = tracking::observe_block(work);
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
    let rt = Runtime::active().map_err(|e| e.during(operation))?;
    let _admission = rt.workers.as_ref().and_then(crate::workers::Workers::enter);
    let policy = rt.policy();
    let collection = policy.collection;
    if collection == Collection::DISABLED {
        return work().map_err(|e| e.during(operation));
    }
    let scope = tracking::Scope::start();
    let result = work().map_err(|e| e.during(operation));
    // A successful default request never needs a closing clock read,
    // an aggregate lookup, or the history lock. Scope still restores the
    // parent and planning can learn independently of the log threshold.
    if result.is_err() || policy.minimum_severity != super::CRITICAL {
        let sample = scope.finish();
        let severity = sample.severity(result.is_err());
        if severity >= policy.minimum_severity {
            rt.observations.complete(
                (object, operation, dtype),
                entries,
                collection,
                sample,
                severity,
                result.as_ref().err().map(|e| e.reason),
            );
        }
    }
    result
}

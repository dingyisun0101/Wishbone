//! Accelerator admission is independent of host worker scheduling.
use crate::{Device, Execution, Limits, Result, Runtime, policy::unsupported};

/// An admitted device with the actual resource ceilings from its driver.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct GpuUsage {
    /// Physical device behind this allocation.
    pub device: Device,
    /// Streaming multiprocessors available to numerical kernels.
    pub units: usize,
    /// Numerical bytes permitted on this device.
    pub capacity: usize,
    /// Currently retained device storage, including workspace.
    pub allocated: usize,
}

impl Runtime {
    /// Inspect the admitted devices and their effective resource allocations.
    pub fn gpu_usage(&self) -> Result<Vec<GpuUsage>> {
        #[cfg(feature = "cuda")]
        {
            self.fleet()?.usage()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Ok(Vec::new())
        }
    }
}
#[cfg(not(feature = "cuda"))]
pub(crate) fn devices() -> Result<Vec<Device>> {
    Ok(Vec::new())
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn validate(limits: Limits, target: Execution) -> Result<()> {
    if target.required() || limits.gpu_requested() {
        Err(unsupported("CUDA feature is disabled"))
    } else {
        Ok(())
    }
}
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub(crate) use cuda::*;

pub(crate) fn enter(
    placement: Option<Execution>,
    operation: &'static str,
) -> Result<crate::policy::Scope> {
    #[cfg(feature = "cuda")]
    let placement = Some(match placement {
        Some(target) => target,
        None => Runtime::current()?.execution(),
    });
    if let Some(target) = placement
        && target.required()
    {
        #[cfg(feature = "cuda")]
        if matches!(
            operation,
            "entrywise"
                | "convert"
                | "copy"
                | "select"
                | "permute"
                | "reshape"
                | "flatten"
                | "broadcast"
                | "unary"
                | "multiply"
                | "trace"
                | "determinant"
                | "apply_matrix"
                | "transpose"
                | "inner_product"
                | "outer_product"
                | "cross_product"
                | "diagonal"
                | "contract"
                | "tensor_product"
                | "norm"
                | "normalize"
                | "step"
                | "paired"
                | "reduce"
                | "update"
        ) {
            Runtime::current()?.check_selection(target)?;
            return Ok(crate::policy::Scope::enter(placement));
        }
        return Err(unsupported("no eligible GPU kernel").during(operation));
    }
    Ok(crate::policy::Scope::enter(placement))
}

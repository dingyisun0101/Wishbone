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
            if let Some(grant) = &self.grant {
                let Some(device) = grant.device else {
                    return Ok(Vec::new());
                };
                return Ok(self
                    .fleet()?
                    .usage()?
                    .into_iter()
                    .filter(|g| g.device == device)
                    .collect());
            }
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

/// The caller chooses the implementation family at its typed dispatch site.
/// The label is exclusively for reporting. Domain, dtype, shape and device
/// checks belong to the selected kernel and precede execution.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Route {
    Host(&'static str),
    Pointwise(&'static str),
    Structural(&'static str),
    Algebra(&'static str),
    Reduction(&'static str),
    Sampling(&'static str),
    #[cfg(feature = "realtime")]
    Prepared(&'static str),
}
impl Route {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Host(s)
            | Self::Pointwise(s)
            | Self::Structural(s)
            | Self::Algebra(s)
            | Self::Reduction(s)
            | Self::Sampling(s) => s,
            #[cfg(feature = "realtime")]
            Self::Prepared(s) => s,
        }
    }
    fn device(self) -> bool {
        cfg!(feature = "cuda") && !matches!(self, Self::Host(_))
    }
}

pub(crate) fn enter(
    placement: Option<Execution>,
    operation: Route,
) -> Result<crate::policy::Scope> {
    #[cfg(wishbone_measure)]
    if crate::measurement::bypass() && matches!(placement, None | Some(Execution::Cpu)) {
        return Ok(crate::policy::Scope::enter(Some(Execution::Cpu)));
    }
    #[cfg(feature = "cuda")]
    let placement = Some(match placement {
        Some(target) => target,
        None => Runtime::active()?.execution(),
    });
    if let Some(target) = placement
        && target.required()
    {
        if operation.device() {
            #[cfg(feature = "cuda")]
            return Runtime::active()?.gpu_scope(target);
        }
        return Err(unsupported("no eligible GPU kernel").during(operation.label()));
    }
    Ok(crate::policy::Scope::enter(placement))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn admission_depends_on_implementation_and_not_label() {
        assert!(!Route::Host("copy").device());
        assert_eq!(Route::Structural("other").device(), cfg!(feature = "cuda"));
    }
}

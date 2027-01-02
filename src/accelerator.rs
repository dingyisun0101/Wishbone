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
        #[cfg(all(feature = "cuda", feature = "realtime"))]
        if operation == "prepare_realtime" {
            return Runtime::active()?.gpu_scope(target);
        }
        #[cfg(feature = "cuda")]
        if matches!(
            operation,
            "scalar_addition"
                | "square_root"
                | "magnitude"
                | "squared_magnitude"
                | "hypotenuse"
                | "minimum"
                | "maximum"
                | "clamp"
                | "floor"
                | "ceiling"
                | "round"
                | "next_up"
                | "next_down"
                | "exponential"
                | "natural_logarithm"
                | "sine"
                | "cosine"
                | "power"
                | "scalar_subtraction"
                | "scalar_multiplication"
                | "scalar_division"
                | "componentwise_addition"
                | "componentwise_subtraction"
                | "componentwise_multiplication"
                | "componentwise_division"
                | "additive_inverse"
                | "complex_conjugate"
                | "convert"
                | "copy"
                | "extract_slice"
                | "permute"
                | "reshape"
                | "flatten"
                | "broadcast"
                | "matrix_multiplication"
                | "trace"
                | "determinant"
                | "matrix_vector_product"
                | "transpose"
                | "inner_product"
                | "outer_product"
                | "cross_product"
                | "diagonal"
                | "tensor_contraction"
                | "tensor_product"
                | "euclidean_norm"
                | "euclidean_normalization"
                | "frobenius_norm"
                | "frobenius_normalization"
                | "memberwise_l2_norm"
                | "memberwise_l2_normalization"
                | "pair_geometry"
                | "fourier_transform"
                | "sample_from"
                | "map"
                | "stencil"
                | "convolution"
                | "reduce"
        ) {
            return Runtime::active()?.gpu_scope(target);
        }
        return Err(unsupported("no eligible GPU kernel").during(operation));
    }
    Ok(crate::policy::Scope::enter(placement))
}

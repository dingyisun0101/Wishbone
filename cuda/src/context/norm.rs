//! The number of partials is independent of the active CUDA partition.
//! A constrained device can always reduce one member per block in place.
use super::*;

pub(super) struct Norm {
    groups: u32,
    width: u32,
    tiles: u32,
    unit: u32,
    pub(super) scratch: usize,
}

impl Norm {
    /// The caller has already validated the plan's entry counts and dtype.
    pub(super) fn prepare(plan: Plan, available: usize) -> Option<Self> {
        if !matches!(plan.op, Op::Norm | Op::Normalize) || plan.inner < 256 {
            return None;
        }
        let groups = plan.rows * plan.batches;
        let unit = usize::from(plan.op == Op::Normalize);
        let tiles = if groups <= 128 {
            plan.inner.div_ceil(2048).min(512)
        } else {
            1
        };
        let storage = groups
            .checked_mul(tiles * 2 + unit)
            .and_then(|n| n.checked_mul(plan.format.component.bytes()))
            .and_then(|bytes| bytes.checked_add(8));
        let (tiles, scratch) = match storage {
            Some(bytes) if tiles > 1 && bytes <= available => (tiles, bytes),
            _ => (1, 8),
        };
        Some(Self {
            groups: groups as u32,
            width: plan.inner as u32,
            tiles: tiles as u32,
            unit: unit as u32,
            scratch,
        })
    }

    /// # Safety
    /// Inputs, output and scratch must match the checked plan, be disjoint
    /// and remain live on the bound engine's stream through synchronization.
    pub(super) unsafe fn launch(
        self,
        engine: &mut Engine,
        fmt: Format,
        x: dr::CUdeviceptr,
        z: dr::CUdeviceptr,
        status: dr::CUdeviceptr,
    ) -> Result<()> {
        engine.kernel(Some(fmt))?;
        let module = engine.modules.get(&Some(fmt)).ok_or(Failure::Invalid)?.0;
        let mut kernel = null_mut();
        // SAFETY: the engine owns the loaded module, and the name and
        // argument types correspond to the lengths entry point in norm.cu.
        unsafe {
            check(dr::cuModuleGetFunction(
                &mut kernel,
                module,
                c"lengths".as_ptr(),
            ))?;
        }
        let launch = |phase: u32, blocks: u32| {
            macro_rules! arg {
                ($v:expr) => {
                    std::ptr::from_ref(&$v).cast_mut().cast()
                };
            }
            let mut args = [
                arg!(x),
                arg!(z),
                arg!(status),
                arg!(self.groups),
                arg!(self.width),
                arg!(self.tiles),
                arg!(self.unit),
                arg!(phase),
            ];
            // SAFETY: either the kernel uses one block per group, or the
            // first launch fills the reserved pairs of scale and sum. Phase
            // one reads those pairs. Phase two consumes the finished norms.
            unsafe {
                check(dr::cuLaunchKernel(
                    kernel,
                    blocks,
                    1,
                    1,
                    256,
                    1,
                    1,
                    0,
                    engine.stream,
                    args.as_mut_ptr(),
                    null_mut(),
                ))
            }
        };
        launch(0, self.groups * self.tiles)?;
        if self.tiles > 1 {
            launch(1, self.groups)?;
            if self.unit != 0 {
                launch(2, (self.groups * self.width).div_ceil(256))?;
            }
        }
        Ok(())
    }
}

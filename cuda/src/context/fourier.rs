//! One unscaled complex transform per launch. Keep the most recent plan
//! on its owning context. The data buffers and cuFFT work area share the
//! engine allocation, so selection cannot bypass the numerical VRAM cap.
use super::*;
use cudarc::cufft::sys as fft;
fn checked(code: fft::cufftResult) -> Result<()> {
    match code {
        fft::cufftResult::CUFFT_SUCCESS => Ok(()),
        fft::cufftResult::CUFFT_ALLOC_FAILED => Err(Failure::Capacity),
        _ => Err(Failure::Driver(format!("cuFFT {code:?}"))),
    }
}

pub(super) struct Transform {
    length: usize,
    double: bool,
    handle: fft::cufftHandle,
    pub(super) bytes: usize,
}
impl Transform {
    /// Only called during a submission or destruction under the owning context.
    pub(super) fn destroy(self) {
        // SAFETY: the handle has one owner and its stream is drained.
        unsafe {
            fft::cufftDestroy(self.handle);
        }
    }
    pub(super) fn prepare(engine: &mut Engine, plan: Plan) -> Result<usize> {
        static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: this probes for the optional dynamic library without calling through a null handle.
        if !plan.library || !*PRESENT.get_or_init(|| unsafe { fft::is_culib_present() }) {
            return Err(Failure::Unavailable(
                "cuFFT unavailable under this execution policy".into(),
            ));
        }
        let length = plan.rows;
        let double = plan.format.component == Precision::F64;
        if let Some(old) = &engine.transform
            && old.length == length
            && old.double == double
        {
            return Ok(old.bytes);
        }
        if let Some(old) = engine.transform.take() {
            old.destroy();
        }
        let mut handle = 0;
        let mut bytes = 0;
        let kind = if double {
            fft::cufftType::CUFFT_Z2Z
        } else {
            fft::cufftType::CUFFT_C2C
        };
        // SAFETY: the engine context is current. The validated length fits i32.
        // Disable automatic allocation before planning. Only the returned size
        // is used here, and the stream belongs to this context.
        unsafe {
            checked(fft::cufftCreate(&mut handle))?;
            let setup = checked(fft::cufftSetAutoAllocation(handle, 0))
                .and_then(|_| {
                    checked(fft::cufftMakePlan1d(
                        handle,
                        length as i32,
                        kind,
                        1,
                        &mut bytes,
                    ))
                })
                .and_then(|_| checked(fft::cufftSetStream(handle, engine.stream.cast())));
            if let Err(e) = setup {
                fft::cufftDestroy(handle);
                return Err(e);
            }
        }
        engine.transform = Some(Self {
            length,
            double,
            handle,
            bytes,
        });
        Ok(bytes)
    }
    /// The three disjoint device ranges must match the validated plan and
    /// remain live until the exclusive stream drains.
    pub(super) unsafe fn execute(
        &self,
        input: u64,
        output: u64,
        scratch: u64,
        inverse: bool,
    ) -> Result<()> {
        let sign = if inverse { 1 } else { -1 };
        unsafe {
            checked(fft::cufftSetWorkArea(self.handle, scratch as *mut _))?;
            checked(if self.double {
                fft::cufftExecZ2Z(self.handle, input as *mut _, output as *mut _, sign)
            } else {
                fft::cufftExecC2C(self.handle, input as *mut _, output as *mut _, sign)
            })
        }
    }
}

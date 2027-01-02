//! Reusable one-dimensional transforms for complex wave amplitudes and real data.
//! Shared FFT kernels borrow scratch independently for each concurrent call.
use realfft::num_traits::Float;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
pub use rustfft::{FftNum, num_complex::Complex};
use std::sync::Arc;

/// All forward transforms use the unscaled, negative-exponent convention.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Normalization {
    /// Scale the inverse by 1/N for unit round-trip gain.
    Inverse,
    /// Leave both transforms unscaled. The round-trip gain is N.
    Unnormalized,
}
/// Wrong data shape, unsupported length or invalid real spectrum.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FourierError(pub &'static str);
impl core::fmt::Display for FourierError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for FourierError {}

/// A single preallocated buffer covers serial work. Concurrent callers use
/// independent temporary storage charged to their own active grant.
struct Scratch<F: FftNum> {
    len: usize,
    primary: std::sync::Mutex<Vec<Complex<F>>>,
}
impl<F: FftNum> Scratch<F> {
    fn new(buffer: Vec<Complex<F>>) -> Self {
        Self {
            len: buffer.len(),
            primary: buffer.into(),
        }
    }
    fn with<A>(&self, f: impl FnOnce(&mut [Complex<F>]) -> A) -> crate::Result<A> {
        if let Ok(mut buf) = self.primary.try_lock() {
            return Ok(f(&mut buf));
        }
        let _memory = super::space::<Complex<F>>(self.len, 1)?;
        let mut buffer = crate::storage::buffer(self.len)?;
        buffer.resize(self.len, Complex::new(F::zero(), F::zero()));
        Ok(f(&mut buffer))
    }
}

/// An in-place complex plan with a fixed length and scaling convention.
pub struct FourierPlan<F: FftNum> {
    forward: Arc<dyn Fft<F>>,
    inverse: Arc<dyn Fft<F>>,
    scratch: Scratch<F>,
    pub(super) scale: Option<F>,
}
fn scale<F: FftNum>(n: usize, normalization: Normalization) -> Result<Option<F>, FourierError> {
    if n == 0 || n > isize::MAX as usize / size_of::<Complex<F>>() {
        return Err(FourierError("invalid transform length"));
    }
    Ok(match normalization {
        Normalization::Inverse => {
            Some(F::one() / F::from_usize(n).ok_or(FourierError("invalid transform length"))?)
        }
        Normalization::Unnormalized => None,
    })
}
impl<F: FftNum + Float> FourierPlan<F> {
    /// Prepare both directions once. Execution performs no workspace allocation.
    pub fn resolve(n: usize, normalization: Normalization) -> Result<Self, FourierError> {
        let scale = scale(n, normalization)?;
        let mut planner = FftPlanner::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch = vec![
            Complex::new(F::zero(), F::zero());
            forward
                .get_inplace_scratch_len()
                .max(inverse.get_inplace_scratch_len())
        ];
        Ok(Self {
            forward,
            inverse,
            scratch: Scratch::new(scratch),
            scale,
        })
    }
    /// Replace one signal by its complex spectrum.
    pub fn forward(&self, values: &mut [Complex<F>]) -> crate::Result<()> {
        if values.len() != self.forward.len() {
            return Err(super::invalid("complex length mismatch"));
        }
        self.scratch
            .with(|scratch| self.forward.process_with_scratch(values, scratch))?;
        check_spectrum(values).map_err(super::invalid)
    }
    /// Replace one spectrum by the corresponding time-domain values.
    pub fn inverse(&self, values: &mut [Complex<F>]) -> crate::Result<()> {
        if values.len() != self.inverse.len() {
            return Err(super::invalid("complex length mismatch"));
        }
        self.scratch
            .with(|scratch| self.inverse.process_with_scratch(values, scratch))?;
        if let Some(f) = self.scale {
            for z in values.iter_mut() {
                *z = *z * f;
            }
        }
        check_spectrum(values).map_err(super::invalid)
    }
}

/// Real-to-Hermitian transforms. Both directions may use the input as scratch.
pub struct RealFourierPlan<F: FftNum> {
    forward: Arc<dyn RealToComplex<F>>,
    inverse: Arc<dyn ComplexToReal<F>>,
    scratch: Scratch<F>,
    pub(super) scale: Option<F>,
}
impl<F: FftNum + Float> RealFourierPlan<F> {
    /// Prepare a fixed real length. Odd and even inputs are supported.
    pub fn resolve(n: usize, normalization: Normalization) -> Result<Self, FourierError> {
        let scale = scale(n, normalization)?;
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(n);
        let inverse = planner.plan_fft_inverse(n);
        let scratch = vec![
            Complex::new(F::zero(), F::zero());
            forward.get_scratch_len().max(inverse.get_scratch_len())
        ];
        Ok(Self {
            forward,
            inverse,
            scratch: Scratch::new(scratch),
            scale,
        })
    }
    /// Allocate a reusable nonnegative-frequency buffer of floor(N/2)+1 bins.
    pub fn spectrum(&self) -> Vec<Complex<F>> {
        self.forward.make_output_vec()
    }
    /// Transform a real signal, overwriting the input workspace.
    pub fn forward(&self, input: &mut [F], out: &mut [Complex<F>]) -> crate::Result<()> {
        self.scratch
            .with(|scratch| self.forward.process_with_scratch(input, out, scratch))?
            .map_err(|_| super::invalid("real forward length mismatch"))?;
        check_spectrum(out).map_err(super::invalid)
    }
    /// Transform a half-spectrum with real DC and, for even N, real Nyquist.
    /// Discard both buffers if the spectrum or lengths are invalid.
    pub fn inverse(&self, input: &mut [Complex<F>], out: &mut [F]) -> crate::Result<()> {
        self.scratch
            .with(|scratch| self.inverse.process_with_scratch(input, out, scratch))?
            .map_err(|_| super::invalid("invalid real inverse input or length"))?;
        if let Some(f) = self.scale {
            for x in out.iter_mut() {
                *x = *x * f;
            }
        }
        if out.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err(super::invalid("nonfinite inverse result"))
        }
    }
}

fn check_spectrum<F: Float>(values: &[Complex<F>]) -> Result<(), FourierError> {
    if values.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        Ok(())
    } else {
        Err(FourierError("nonfinite transform result"))
    }
}

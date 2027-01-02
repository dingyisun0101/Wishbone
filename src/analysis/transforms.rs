use super::*;
use crate::accelerator::Route;
use fourier::{Complex as C, FourierPlan, RealFourierPlan};
type Wave<T> = Vector<Complex, T>;

/// Sign of the complex exponential.
pub enum Direction {
    /// Negative exponent, time to frequency.
    Forward,
    /// Positive exponent, frequency to time.
    Inverse,
}
/// Reusable complex and real FFT plans. The positional axis enumerates
/// samples or frequency bins. DC is always the first bin.
pub struct Fourier<T: Precision> {
    samples: Axis,
    bins: Axis,
    full: FourierPlan<T::Word>,
    half: RealFourierPlan<T::Word>,
    _memory: Claim,
}
impl<T: Precision> Fourier<T> {
    /// Prepare both directions for the stated sample axis.
    pub fn new(samples: &Axis, normalization: Normalization) -> Result<Self> {
        let n = samples.len;
        cpu::<T, _>("fourier.new", n, || {
            check(
                n > 0 && samples.set_id().is_none(),
                "expected a nonempty positional axis",
            )?;
            let _memory = space::<C<T::Word>>(n, 24)?;
            let half = RealFourierPlan::resolve(n, normalization).map_err(invalid)?;
            let full = FourierPlan::resolve(n, normalization).map_err(invalid)?;
            Ok(Self {
                samples: samples.clone(),
                bins: Axis::new(n / 2 + 1, None),
                full,
                half,
                _memory,
            })
        })
    }
    /// Angular wave numbers in FFT order. The even Nyquist bin has positive sign.
    pub fn wave_numbers(&self, spacing: R<T>) -> Result<V<T>> {
        let n = self.samples.len;
        cpu::<T, _>("wave_numbers", n, || {
            let length = count::<T::Word>(n)? * spacing.parts[0];
            check(
                length.is_finite() && length > T::Word::zero(),
                "invalid sample spacing",
            )?;
            let tau: T::Word = NumCast::from(std::f64::consts::TAU).unwrap();
            let mut k = crate::storage::buffer(n)?;
            for i in 0..n {
                let m: T::Word = if i <= n / 2 {
                    count(i)?
                } else {
                    -count::<T::Word>(n - i)?
                };
                k.push(tau * m / length)
            }
            vector(&self.samples, k)
        })
    }
}
fn components<T: Precision>(v: &Wave<T>) -> Vec<C<T::Word>> {
    (0..axis(v).len)
        .map(|i| {
            let [re, im] = v.data.storage.get(i).parts;
            C::new(re, im)
        })
        .collect()
}
fn wave<T: Precision>(a: &Axis, spectrum: Vec<C<T::Word>>) -> Result<Wave<T>> {
    Vector::new(
        a.clone(),
        Values(
            spectrum
                .into_iter()
                .map(|v| Scalar::<Complex, T> {
                    parts: [v.re, v.im],
                })
                .collect::<Vec<_>>(),
        ),
    )
}
impl<T: Precision, S: Slot<Wave<T>>> Calculation<Vector<Complex, T>, S> {
    /// Execute a full complex Fourier transform, committing only finite results.
    /// Explicit GPU placement uses cuFFT and requires ordinary arithmetic mode.
    /// Normalized inverse output is scaled on the host in the original precision.
    pub fn fourier_transform(
        self,
        plan: &mut Fourier<T>,
        direction: Direction,
    ) -> Result<Next<Complex, T, S>> {
        self.step(Route::Algebra("fourier_transform"), |x| {
            x.data.observed("fourier_transform", || {
                check(axis(x) == &plan.samples, "complex sample axis mismatch")?;
                let _scratch = space::<C<T::Word>>(axis(x).len, 2)?;
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    use wishbone_cuda::Op;
                    let n = axis(x).len;
                    let mut input = crate::storage::buffer(n)?;
                    for i in 0..n {
                        let value = x.data.storage.get(i);
                        check(value.is_finite(), "nonfinite Fourier input")?;
                        input.push(value);
                    }
                    let inverse = matches!(direction, Direction::Inverse);
                    let op = if inverse {
                        Op::FourierInverse
                    } else {
                        Op::FourierForward
                    };
                    let mut out = crate::accelerator::dispatch::<Complex, T, Complex>(
                        op,
                        [n, 1, 1, 1],
                        &input,
                        &[],
                        n,
                    )?;
                    for value in &mut out {
                        if inverse && let Some(scale) = plan.full.scale {
                            value.parts[0] *= scale;
                            value.parts[1] *= scale;
                        }
                        check(value.is_finite(), "nonfinite Fourier result")?;
                    }
                    return retain::<_, _, S>(x, Vector::new(plan.samples.clone(), Values(out))?);
                }
                let mut z = components(x);
                match direction {
                    Direction::Forward => plan.full.forward(&mut z),
                    Direction::Inverse => plan.full.inverse(&mut z),
                }
                .map_err(invalid)?;
                retain::<_, _, S>(x, wave(&plan.samples, z)?)
            })
        })
    }
}
impl<T: Precision, S: Independent<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Transform a real signal to the Hermitian half-spectrum.
    pub fn real_fourier_transform(self, plan: &mut Fourier<T>) -> Result<Output<Wave<T>>> {
        let _place = self.enter(Route::Host("real_fourier_transform"))?;
        let x = self.slot.get();
        x.data.observed("real_fourier_transform", || {
            check(axis(x) == &plan.samples, "sample axis mismatch")?;
            let _scratch = space::<C<T::Word>>(axis(x).len, 2)?;
            let mut z = plan.half.spectrum();
            plan.half.forward(&mut real(x), &mut z).map_err(invalid)?;
            Ok(Output::ready(wave(&plan.bins, z)?))
        })
    }
}
impl<T: Precision, S: Independent<Wave<T>>> Calculation<Vector<Complex, T>, S> {
    /// Reconstruct a real signal. DC and an even-length Nyquist bin must be real.
    pub fn inverse_real_fourier_transform(self, plan: &mut Fourier<T>) -> Result<Output<V<T>>> {
        let _place = self.enter(Route::Host("inverse_real_fourier_transform"))?;
        let z = self.slot.get();
        z.data.observed("inverse_real_fourier_transform", || {
            check(axis(z) == &plan.bins, "half-spectrum axis mismatch")?;
            let _scratch = space::<C<T::Word>>(plan.samples.len, 2)?;
            let mut x = vec![T::Word::zero(); plan.samples.len];
            plan.half
                .inverse(&mut components(z), &mut x)
                .map_err(invalid)?;
            Ok(Output::ready(vector(&plan.samples, x)?))
        })
    }
}

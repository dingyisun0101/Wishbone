//! Immediate analysis in the input precision. Full complex Fourier transforms
//! also support explicit CUDA placement. Ordered observations require
//! identical axes, including the order of any labels.
use crate::accelerator::Route;
mod exact;
mod fourier;
pub use exact::{Rational, RationalOperation};
mod grid;
mod iterative;
mod linear;
mod statistics;
mod systems;
mod transforms;
use crate::{
    destination::{Independent, Output, Slot},
    memory::Claim,
    *,
};
pub use fourier::Normalization;
pub use grid::{Grid, Nodes};
use num_traits::{Float, NumCast, One, Zero};
pub use statistics::Variance;
use std::iter::Sum;
pub use systems::{Convergence, Eigenpair, Tridiagonal};
pub use transforms::{Direction, Fourier};

/// Binary32 and binary64 component encodings supported by the analysis kernels.
pub trait Precision:
    DType<Word: crate::spatial::Coordinate + Sum + num_traits::NumAssign + rustfft::FftNum>
{
}
impl Precision for F32 {}
impl Precision for F64 {}

type R<T> = Scalar<Real, T>;
type V<T> = Vector<Real, T>;
type Next<D, T, S> = Calculation<Vector<D, T>, <S as Slot<Vector<D, T>>>::Next>;
pub(crate) fn r<T: DType>(x: T::Word) -> R<T> {
    Scalar { parts: [x] }
}
pub(crate) fn invalid(detail: impl ToString) -> Error {
    Error::new(
        "analysis",
        Category::Constraint,
        Reason::OutOfRange,
        detail.to_string(),
    )
}
pub(crate) fn check(ok: bool, why: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid(why)) }
}
pub(crate) fn space<W>(n: usize, copies: usize) -> Result<Claim> {
    let bytes = n
        .checked_mul(copies)
        .and_then(|n| n.checked_mul(size_of::<W>()))
        .ok_or_else(|| Error::capacity("analysis"))?;
    Runtime::active()?.budget.claim(bytes, false)
}
pub(crate) fn cpu<T: DType, A>(
    name: &'static str,
    n: usize,
    f: impl FnOnce() -> Result<A>,
) -> Result<A> {
    crate::runtime::run(name, None, T::NAME, n, || {
        let _placement = crate::accelerator::enter(None, Route::Host(name))?;
        f().map_err(|e| e.during(name))
    })
}
fn axis<D: Domain, T: DType>(v: &Vector<D, T>) -> &Axis {
    &v.data.axes[0]
}
fn real<T: DType>(v: &V<T>) -> Vec<T::Word> {
    (0..axis(v).len)
        .map(|i| v.data.storage.get(i).parts[0])
        .collect()
}
fn vector<T: Precision>(a: &Axis, x: Vec<T::Word>) -> Result<V<T>> {
    check(x.iter().all(|v| v.is_finite()), "nonfinite vector")?;
    Vector::new(
        a.clone(),
        Values(x.into_iter().map(r::<T>).collect::<Vec<_>>()),
    )
}
fn count<W: Float>(n: usize) -> Result<W> {
    NumCast::from(n).ok_or_else(|| invalid("unrepresentable count"))
}
fn retain<D: Domain, T: DType, S: Slot<Vector<D, T>>>(
    v: &Vector<D, T>,
    mut out: Vector<D, T>,
) -> Result<Vector<D, T>> {
    if S::SAME {
        check(axis(v) == axis(&out), "in-place axis change")?;
        out.data.storage.id = v.data.storage.id.clone();
        out.data.lineage = v.data.lineage.clone();
    }
    Ok(out)
}

/// Statistical functional of an ordered series.
pub enum Estimate<T: DType> {
    /// Fixed 256-way tree sum, zero-padded with strides from 128 down to one.
    TreeSum,
    /// Arithmetic mean.
    Mean,
    /// Centered second moment with explicit divisor.
    Variance(Variance),
    /// Standard error of the mean for independent measurements.
    StandardError,
    /// Standard error from complete leave-one-out estimates.
    JackknifeError,
    /// Integrated correlation time with exclusive maximum lag and self-consistent window multiplier.
    CorrelationTime(usize, R<T>),
}
/// Reduction over paired (abscissa, ordinate) observations.
pub enum Integral<T: DType> {
    /// Sum of trapezoidal areas in sample order.
    Trapezoid,
    /// Mean time between consecutive downward crossings of a level.
    CrossingPeriod(R<T>),
}
/// Coordinates used for a least-squares fit.
pub enum Regression {
    /// Ordinary linear coordinates.
    Linear,
    /// Natural logarithms of both variables.
    Power,
}
/// Least-squares result. Power fits report intercept and residual in log space.
#[derive(Debug)]
pub struct Fit<T: DType> {
    /// Number of pairs used.
    pub count: usize,
    /// Coefficient of the predictor.
    pub slope: R<T>,
    /// Constant term.
    pub intercept: R<T>,
    /// Root mean squared residual.
    pub rms: R<T>,
    /// Observed predictor range before taking logarithms.
    pub range: (R<T>, R<T>),
}
fn paired<T: Precision, A>(
    x: &V<T>,
    y: &V<T>,
    f: impl FnOnce(&[(T::Word, T::Word)]) -> Result<A>,
) -> Result<A> {
    check(axis(x) == axis(y), "different observation axes")?;
    let n = axis(x).len;
    let _claim = space::<T::Word>(n, 6)?;
    let xy: Vec<_> = (0..n)
        .map(|i| {
            (
                x.data.storage.get(i).parts[0],
                y.data.storage.get(i).parts[0],
            )
        })
        .collect();
    f(&xy)
}
impl<T: Precision, S: Independent<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Evaluate a single estimator, rejecting insufficient or nonfinite samples.
    pub fn estimate(self, statistic: Estimate<T>) -> Result<Output<R<T>>> {
        let _place = self.enter(Route::Host("estimate"))?;
        let x = self.slot.get();
        x.data.observed("estimate", || {
            let _claim = space::<T::Word>(axis(x).len, 1)?;
            let v = real(x);
            use statistics::*;
            let y = match statistic {
                Estimate::TreeSum => {
                    let sum = statistics::tree_sum(&v);
                    sum.is_finite().then_some(sum)
                }
                Estimate::Mean => mean(&v),
                Estimate::Variance(c) => variance(&v, c),
                Estimate::StandardError => standard_error(&v),
                Estimate::JackknifeError => jackknife_error(&v),
                Estimate::CorrelationTime(n, w) => correlation_time(&v, n, w.parts[0]),
            }
            .ok_or_else(|| invalid("undefined estimator"))?;
            Ok(Output::ready(r(y)))
        })
    }
    /// Reduce ordinates using the given abscissas in their original order.
    pub fn trajectory_integral(self, abscissas: &V<T>, rule: Integral<T>) -> Result<Output<R<T>>> {
        let _place = self.enter(Route::Host("trajectory_integral"))?;
        let y = self.slot.get();
        y.data.observed("trajectory_integral", || {
            paired(abscissas, y, |xy| {
                let value = match rule {
                    Integral::Trapezoid => statistics::trapezoid(xy),
                    Integral::CrossingPeriod(level) => {
                        statistics::crossing_period(xy, level.parts[0])
                    }
                }
                .map_err(invalid)?;
                Ok(Output::ready(r(value)))
            })
        })
    }
    /// Fit these responses to the supplied predictor without dropping any pairs.
    pub fn least_squares_fit(self, predictor: &V<T>, form: Regression) -> Result<Output<Fit<T>>> {
        let _place = self.enter(Route::Host("least_squares_fit"))?;
        let y = self.slot.get();
        y.data.observed("least_squares_fit", || {
            paired(predictor, y, |xy| {
                let fit = match form {
                    Regression::Linear => statistics::linear_fit(xy),
                    Regression::Power => statistics::power_fit(xy.iter().copied()),
                }
                .map_err(invalid)?;
                Ok(Output::ready(Fit {
                    count: fit.count,
                    slope: r(fit.slope),
                    intercept: r(fit.intercept),
                    rms: r(fit.rms),
                    range: (r(fit.range.0), r(fit.range.1)),
                }))
            })
        })
    }
}

impl<T: DType> Scalar<Real, T> {
    /// Mathematical order, with an explicit error for unordered operands.
    pub fn numeric_order(&self, rhs: &Self) -> Result<std::cmp::Ordering> {
        self.compare(rhs)
    }
}
impl<T: Precision> Scalar<Real, T> {
    /// Bounded absolute or symmetric relative error. Tolerances must be finite and nonnegative.
    pub fn within_tolerance(&self, rhs: &Self, absolute: Self, relative: Self) -> Result<bool> {
        let [a, b, abs, rel] = [*self, *rhs, absolute, relative].map(|s| s.parts[0]);
        let z = T::Word::zero();
        check(
            abs.is_finite() && rel.is_finite() && abs >= z && rel >= z,
            "invalid tolerance",
        )?;
        let scale = a.abs().max(b.abs());
        Ok(a.is_finite()
            && b.is_finite()
            && ((a - b).abs() <= abs || (scale > z && (a / scale - b / scale).abs() <= rel)))
    }
}
impl<T: Precision, S: Slot<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Classical fourth-order Runge–Kutta step. All stages must preserve the sample axis.
    pub fn runge_kutta_step(
        self,
        time: R<T>,
        step: R<T>,
        mut derivative: impl FnMut(R<T>, &V<T>) -> Result<V<T>>,
    ) -> Result<Next<Real, T, S>> {
        self.step(Route::Host("runge_kutta_step"), |v| {
            v.data.observed("runge_kutta_step", || {
                let a = axis(v);
                let t = time.parts[0];
                let h = step.parts[0];
                let two = T::Word::one() + T::Word::one();
                let half = h / two;
                check(
                    t.is_finite() && h.is_finite() && (t + h).is_finite(),
                    "invalid timestep",
                )?;
                let _memory = space::<T::Word>(a.len, 7)?;
                let mut eval = |at, x: &V<T>| {
                    let out = derivative(r(at), x)?;
                    check(axis(&out) == a, "derivative changed its axis")?;
                    let k = real(&out);
                    check(k.iter().all(|v| v.is_finite()), "nonfinite derivative")?;
                    Ok::<_, Error>(k)
                };
                let y = real(v);
                let advance = |k: &[T::Word], dt: T::Word| {
                    vector(a, y.iter().zip(k).map(|(&y, &d)| y + dt * d).collect())
                };
                let k1 = eval(t, v)?;
                let k2 = eval(t + half, &advance(&k1, half)?)?;
                let k3 = eval(t + half, &advance(&k2, half)?)?;
                let k4 = eval(t + h, &advance(&k3, h)?)?;
                let sixth = h / count::<T::Word>(6)?;
                let next = (0..a.len)
                    .map(|i| y[i] + sixth * (k1[i] + two * k2[i] + two * k3[i] + k4[i]))
                    .collect();
                retain::<_, _, S>(v, vector(a, next)?)
            })
        })
    }
}

impl Scalar<Real, U64> {
    /// Test a coefficient of the binary expansion. Exponent zero is the units digit.
    pub fn binary_digit(&self, exponent: u32) -> Result<bool> {
        check(exponent < 64, "binary digit exponent exceeds U64")?;
        Ok(self.parts[0] & (1u64 << exponent) != 0)
    }
}

//! Estimators on ordered samples. Fit selection, domain restrictions and
//! independence of replicates are explicit choices of the investigation.
use super::iterative::SolveError;
use num_traits::Float;
use std::iter::Sum;

/// Population or unbiased sample convention.
#[derive(Clone, Copy, Debug)]
pub enum Variance {
    /// Divide by n.
    Population,
    /// Divide by n-1.
    Sample,
}
/// Unweighted arithmetic mean of finite observations.
pub fn mean<R: Float + Sum>(x: &[R]) -> Option<R> {
    if x.is_empty() {
        return None;
    }
    let m = x.iter().copied().sum::<R>() / R::from(x.len())?;
    m.is_finite().then_some(m)
}
/// Centered second moment, missing when degrees of freedom are insufficient.
pub fn variance<R: Float + Sum>(x: &[R], convention: Variance) -> Option<R> {
    let m = mean(x)?;
    let n = x.len() - usize::from(matches!(convention, Variance::Sample));
    if n == 0 {
        return None;
    }
    let v = x.iter().map(|&v| (v - m).powi(2)).sum::<R>() / R::from(n)?;
    v.is_finite().then_some(v)
}
/// Uncertainty of the arithmetic mean for independent realizations.
pub fn standard_error<R: Float + Sum>(x: &[R]) -> Option<R> {
    Some((variance(x, Variance::Sample)? / R::from(x.len())?).sqrt())
}
/// Delete-one jackknife error of complete leave-one-group estimates.
pub fn jackknife_error<R: Float + Sum>(leave: &[R]) -> Option<R> {
    let m = mean(leave)?;
    let n = R::from(leave.len())?;
    let se = ((n - R::one()) / n * leave.iter().map(|&x| (x - m).powi(2)).sum::<R>()).sqrt();
    (leave.len() > 1 && se.is_finite()).then_some(se)
}
/// Unweighted fit y = intercept + slope x. The residual uses n observations.
#[derive(Clone, Copy, Debug)]
pub struct Fit<R> {
    /// Number of included pairs.
    pub count: usize,
    /// Coefficient of the predictor.
    pub slope: R,
    /// Value at x = 0.
    pub intercept: R,
    /// Root mean square vertical residual.
    pub rms: R,
    /// Smallest and largest included predictor.
    pub range: (R, R),
}
/// Centered least squares. Reject constant support *before* rounding the mean.
/// Distinct experimental settings must additionally be established by the study.
pub fn linear_fit<R: Float + Sum>(data: &[(R, R)]) -> Result<Fit<R>, SolveError> {
    let Some(&(first, _)) = data.first() else {
        return Err(SolveError("no observations"));
    };
    let (mut lo, mut hi) = (first, first);
    for &(x, y) in data {
        if !x.is_finite() || !y.is_finite() {
            return Err(SolveError("nonfinite observation"));
        }
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if lo == hi {
        return Err(SolveError("constant predictor"));
    }
    let n = R::from(data.len()).ok_or(SolveError("invalid sample size"))?;
    let x = data.iter().map(|p| p.0).sum::<R>() / n;
    let y = data.iter().map(|p| p.1).sum::<R>() / n;
    let xx = data.iter().map(|p| (p.0 - x).powi(2)).sum::<R>();
    if xx <= R::zero() || !xx.is_finite() {
        return Err(SolveError("unresolved design"));
    }
    let slope = data.iter().map(|p| (p.0 - x) * (p.1 - y)).sum::<R>() / xx;
    let intercept = y - slope * x;
    let rms = (data
        .iter()
        .map(|p| (p.1 - intercept - slope * p.0).powi(2))
        .sum::<R>()
        / n)
        .sqrt();
    if !slope.is_finite() || !intercept.is_finite() || !rms.is_finite() {
        return Err(SolveError("nonfinite regression"));
    }
    Ok(Fit {
        count: data.len(),
        slope,
        intercept,
        rms,
        range: (lo, hi),
    })
}
/// Log-log regression. The returned range is in the original x units.
/// The intercept and residuals use natural logarithms. No points are dropped.
pub fn power_fit<R: Float + Sum>(
    points: impl IntoIterator<Item = (R, R)>,
) -> Result<Fit<R>, SolveError> {
    let mut logs = Vec::new();
    let (mut lo, mut hi) = (R::infinity(), R::neg_infinity());
    for (x, y) in points {
        if x <= R::zero() || y <= R::zero() {
            return Err(SolveError("positive scale and response required"));
        }
        logs.push((x.ln(), y.ln()));
        lo = lo.min(x);
        hi = hi.max(x)
    }
    Ok(Fit {
        range: (lo, hi),
        ..linear_fit(&logs)?
    })
}
/// Integrate consecutive samples at strictly increasing coordinates.
pub fn trapezoid<R: Float>(points: &[(R, R)]) -> Result<R, SolveError> {
    if points.len() < 2 {
        return Err(SolveError("insufficient quadrature support"));
    }
    let mut area = R::zero();
    for w in points.windows(2) {
        let step = w[1].0 - w[0].0;
        if step <= R::zero() {
            return Err(SolveError("non-increasing coordinates"));
        }
        area = area + step * (w[0].1 + w[1].1) / (R::one() + R::one());
    }
    area.is_finite()
        .then_some(area)
        .ok_or(SolveError("nonfinite integral"))
}
/// Mean spacing of consecutive downward crossings using linear interpolation.
pub fn crossing_period<R: Float>(points: &[(R, R)], level: R) -> Result<R, SolveError> {
    let mut times = Vec::new();
    for w in points.windows(2) {
        let ((x, y), (u, v)) = (w[0], w[1]);
        if !x.is_finite() || !y.is_finite() || !u.is_finite() || !v.is_finite() || u <= x {
            return Err(SolveError("invalid trajectory"));
        }
        if y > level && v <= level {
            times.push(x + (u - x) * (y - level) / (y - v))
        }
    }
    if times.len() < 2 {
        return Err(SolveError("insufficient complete cycles"));
    }
    let period = (*times.last().unwrap() - times[0]) / R::from(times.len() - 1).unwrap();
    (period.is_finite() && period > R::zero())
        .then_some(period)
        .ok_or(SolveError("invalid period"))
}
/// Integrated autocorrelation in sample intervals. Lag zero contributes 1/2.
/// Include positive lags up to the caller's cutoffs, using the full centered
/// sum of squares for normalization. Constant data have undefined correlation.
pub fn correlation_time<R: Float + Sum>(v: &[R], until: usize, window: R) -> Option<R> {
    let first = *v.first()?;
    if v.iter().all(|&x| x == first) || window <= R::zero() || !window.is_finite() || until <= 1 {
        return None;
    }
    let avg = mean(v)?;
    let var = v.iter().map(|x| (*x - avg).powi(2)).sum::<R>();
    if var <= R::zero() || !var.is_finite() {
        return None;
    }
    let mut t = R::one() / (R::one() + R::one());
    for lag in 1..until.min(v.len()) {
        let c = v
            .iter()
            .zip(&v[lag..])
            .map(|(&x, &y)| (x - avg) * (y - avg))
            .sum::<R>()
            / var;
        if !c.is_finite() {
            return None;
        }
        if c <= R::zero() || R::from(lag)? > window * t {
            break;
        }
        t = t + c;
    }
    Some(t)
}

/// Fixed arity reduction, including the final partial group at each level.
pub(super) fn tree_sum<R: Float + std::ops::AddAssign>(x: &[R]) -> R {
    fn node<R: Float + std::ops::AddAssign>(x: &[R], stride: usize) -> R {
        let mut work = [R::zero(); 256];
        for (i, chunk) in x.chunks(stride).enumerate() {
            work[i] = if stride == 1 {
                chunk[0]
            } else {
                node(chunk, stride / 256)
            };
        }
        for width in [128, 64, 32, 16, 8, 4, 2, 1] {
            for i in 0..width {
                work[i] += work[i + width]
            }
        }
        work[0]
    }
    let mut stride = 1;
    while x.len().div_ceil(stride) > 256 {
        stride *= 256
    }
    node(x, stride)
}

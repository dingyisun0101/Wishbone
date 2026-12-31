//! Indexed scalar distributions. All parameters are validated before the first word.
use super::{
    engine::Words,
    finite::{count, integer},
    laws::Prepared,
    *,
};
use crate::{F32, F64, Format};
use rand::TryRng;
use rand_distr::Distribution;
use std::convert::Infallible;
/// The parameter is an inverse scale.
#[derive(Clone, Copy)]
pub struct Rate<S>(pub S);
/// A distribution scale parameter.
#[derive(Clone, Copy)]
pub struct Scale<S>(pub S);
/// A nonnegative expected count.
#[derive(Clone, Copy)]
pub struct Mean<S>(pub S);
/// The nonnegative tail exponent.
#[derive(Clone, Copy)]
pub struct Exponent<S>(pub S);
/// A positive waiting time with exponential survival.
pub struct Exponential<P>(pub P);
/// Positive variates with a normally distributed logarithm.
pub struct LogNormal<S, P>(pub S, pub P);
/// Shape with explicit rate or scale.
pub struct Gamma<S, P>(pub S, pub P);
/// Two positive shape parameters on the unit interval.
pub struct Beta<S>(pub S, pub S);
/// Shape and scale of a Weibull distribution.
pub struct Weibull<S>(pub S, pub Scale<S>);
/// Location and positive Cauchy scale.
pub struct Cauchy<S>(pub S, pub Scale<S>);
/// Standardized Student law with positive degrees of freedom.
pub struct StudentT<S>(pub S);
/// Chi-squared variates with positive degrees of freedom.
pub struct ChiSquared<S>(pub S);
/// Truncated power law, including the log-uniform exponent zero.
pub struct PowerLaw<S>(pub Bound<S>, pub Bound<S>, pub Exponent<S>);
/// Number of successes in independent trials.
pub struct Binomial<N, P>(pub N, pub P);
/// Count in one observation interval.
pub struct Poisson<S>(pub Mean<S>);
/// Convention for reporting a waiting time.
#[derive(Clone, Copy)]
pub enum Count {
    /// Omit all successful trials.
    FAILURES,
    /// Include all trials through the final success.
    TRIALS,
}
/// Waiting time until the first success.
pub struct Geometric<P>(pub P, pub Count);
/// Waiting time until the requested success count.
pub struct NegativeBinomial<N, P>(pub N, pub P, pub Count);
/// Population size, number of successes, and size of a sample without replacement.
pub struct Hypergeometric<N>(pub N, pub N, pub N);

struct Adapter<'a>(&'a mut Words, Option<Error>);
impl TryRng for Adapter<'_> {
    type Error = Infallible;
    fn try_next_u32(&mut self) -> std::result::Result<u32, Infallible> {
        Ok(self.0.word().unwrap_or_else(|e| {
            self.1 = Some(e);
            0x71cd15a4
        }))
    }
    fn try_next_u64(&mut self) -> std::result::Result<u64, Infallible> {
        Ok(u64::from(self.try_next_u32()?) | (u64::from(self.try_next_u32()?) << 32))
    }
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> std::result::Result<(), Infallible> {
        for chunk in dst.chunks_mut(4) {
            chunk.copy_from_slice(&self.try_next_u32()?.to_le_bytes()[..chunk.len()])
        }
        Ok(())
    }
}
fn sample<V>(d: &impl Distribution<V>, w: &mut Words) -> Result<V> {
    let mut rng = Adapter(w, None);
    let x = d.sample(&mut rng);
    rng.1.map_or(Ok(x), Err)
}
fn cpu<F>(host: F) -> Prepared<F> {
    Prepared {
        host,
        #[cfg(feature = "cuda")]
        device: None,
    }
}
fn overflow() -> Error {
    Error::new(
        "sample",
        Category::Arithmetic,
        Reason::Overflow,
        "sample exceeds finite output range",
    )
}
fn parameter<F: Into<f64> + Copy>(x: F, positive: bool) -> Result<F> {
    let v = x.into();
    if v.is_finite() && (!positive || v > 0.) {
        Ok(x)
    } else {
        Err(invalid("invalid distribution parameter"))
    }
}
macro_rules! distribution {
    ($ty:ty,$law:ty,$l:ident,$build:expr) => {
        impl Law<Real, $ty> for $law {
            fn prepare(
                self,
                _ctx: &Context<'_>,
            ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, $ty>> + Sync>> {
                let $l = self;
                let dist = $build.map_err(|_| invalid("invalid distribution parameters"))?;
                Ok(cpu(move |w: &mut Words| {
                    let v = sample(&dist, w)?;
                    let x: Scalar<Real, $ty> = Scalar { parts: [v] };
                    if !x.is_finite() {
                        return Err(overflow());
                    }
                    Ok(x)
                }))
            }
        }
    };
}
macro_rules! continuous {
    ($t:ty,$f:ty) => {
        distribution!(
            $t,
            Exponential<Rate<Scalar<Real, $t>>>,
            l,
            rand_distr::Exp::new(parameter(l.0.0.parts[0], true)?)
        );
        distribution!(
            $t,
            Exponential<Scale<Scalar<Real, $t>>>,
            l,
            rand_distr::Exp::new(parameter(1.0 / parameter(l.0.0.parts[0], true)?, true)?)
        );
        distribution!(
            $t,
            Gamma<Scalar<Real, $t>, Scale<Scalar<Real, $t>>>,
            l,
            rand_distr::Gamma::new(
                parameter(l.0.parts[0], true)?,
                parameter(l.1.0.parts[0], true)?
            )
        );
        distribution!(
            $t,
            Gamma<Scalar<Real, $t>, Rate<Scalar<Real, $t>>>,
            l,
            rand_distr::Gamma::new(
                parameter(l.0.parts[0], true)?,
                parameter(1.0 / parameter(l.1.0.parts[0], true)?, true)?
            )
        );
        distribution!(
            $t,
            Beta<Scalar<Real, $t>>,
            l,
            rand_distr::Beta::new(
                parameter(l.0.parts[0], true)?,
                parameter(l.1.parts[0], true)?
            )
        );
        distribution!(
            $t,
            Weibull<Scalar<Real, $t>>,
            l,
            rand_distr::Weibull::new(
                parameter(l.1.0.parts[0], true)?,
                parameter(l.0.parts[0], true)?
            )
        );
        distribution!(
            $t,
            Cauchy<Scalar<Real, $t>>,
            l,
            rand_distr::Cauchy::new(
                parameter(l.0.parts[0], false)?,
                parameter(l.1.0.parts[0], true)?
            )
        );
        distribution!(
            $t,
            StudentT<Scalar<Real, $t>>,
            l,
            rand_distr::StudentT::new(parameter(l.0.parts[0], true)?)
        );
        distribution!(
            $t,
            ChiSquared<Scalar<Real, $t>>,
            l,
            rand_distr::ChiSquared::new(parameter(l.0.parts[0], true)?)
        );
        impl<V> Law<Real, $t> for LogNormal<Scalar<Real, $t>, V>
        where
            Normal<Scalar<Real, $t>, V>: Law<Real, $t>,
        {
            fn prepare(
                self,
                _ctx: &Context<'_>,
            ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, $t>> + Sync>> {
                let normal = Normal(self.0, self.1).prepare(_ctx)?;
                Ok(cpu(move |w: &mut Words| {
                    let x = (normal.host)(w)?.parts[0].exp();
                    if !x.is_finite() {
                        return Err(overflow());
                    }
                    Ok(Scalar { parts: [x] })
                }))
            }
        }
        impl Law<Real, $t> for PowerLaw<Scalar<Real, $t>> {
            fn prepare(
                self,
                _ctx: &Context<'_>,
            ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, $t>> + Sync>> {
                let (Included(c), Excluded(l)) = (self.0, self.1) else {
                    return Err(invalid("power law requires [c,l)"));
                };
                let c = parameter(c.parts[0], true)?;
                let l = parameter(l.parts[0], true)?;
                let mu = parameter(self.2.0.parts[0], false)?;
                if mu < 0. || l <= c {
                    return Err(invalid("invalid power law"));
                }
                let delta = (l - c) / c;
                let span = if delta.is_finite() {
                    delta.ln_1p()
                } else {
                    l.ln() - c.ln()
                };
                Ok(cpu(move |w: &mut Words| {
                    let u = w.bits(<$f>::MANTISSA_DIGITS)? as $f
                        / (1u64 << <$f>::MANTISSA_DIGITS) as $f;
                    let log = if mu * span == 0.0 {
                        u * span
                    } else {
                        -(u * (-mu * span).exp_m1()).ln_1p() / mu
                    };
                    let mut x = c * log.exp();
                    if !x.is_finite() {
                        x = (c.ln() + log).exp()
                    }
                    if !(c..l).contains(&x) {
                        return Err(invalid("power-law sample outside interval"));
                    }
                    Ok(Scalar { parts: [x] })
                }))
            }
        }
    };
}
continuous!(F32, f32);
continuous!(F64, f64);
fn argument<T: DType>(v: Scalar<Real, T>) -> Result<f64> {
    let x = match T::NAME {
        "F32" => f64::from(f32::from_bits(T::bits(v.parts[0]) as u32)),
        "F64" => f64::from_bits(T::bits(v.parts[0]) as u64),
        _ => return Err(invalid("F32 or F64 probability or mean required")),
    };
    parameter(x, false)
}
fn trials<T: DType>(n: Scalar<Real, T>) -> Result<u64> {
    integer(n)?
        .try_into()
        .map_err(|_| invalid("trial count exceeds u64"))
}
fn check<T: DType>() -> Result<()> {
    if matches!(T::FORMAT, Format::Binary { .. }) {
        return Err(invalid("integer count dtype required"));
    }
    Ok(())
}
impl<T: DType, P: DType> Law<Real, T> for Poisson<Scalar<Real, P>> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        check::<T>()?;
        let mu = argument(self.0.0)?;
        let d = if mu == 0.0 {
            None
        } else {
            Some(
                rand_distr::Poisson::new(mu)
                    .map_err(|_| invalid("invalid or unsupported Poisson mean"))?,
            )
        };
        Ok(cpu(move |w: &mut Words| {
            let x = if let Some(d) = &d { sample(d, w)? } else { 0.0 };
            if !x.is_finite() || !(0.0..=9007199254740992.).contains(&x) {
                return Err(overflow());
            }
            count(x as u128)
        }))
    }
}
impl<T: DType, P: DType, N: DType> Law<Real, T> for Binomial<Scalar<Real, N>, Scalar<Real, P>> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        check::<T>()?;
        let d = rand_distr::Binomial::new(trials(self.0)?, argument(self.1)?)
            .map_err(|_| invalid("invalid success probability"))?;
        Ok(cpu(move |w: &mut Words| count(u128::from(sample(&d, w)?))))
    }
}
impl<T: DType, N: DType> Law<Real, T> for Hypergeometric<Scalar<Real, N>> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        check::<T>()?;
        let (n, k, m) = (trials(self.0)?, trials(self.1)?, trials(self.2)?);
        if k > n || m > n || n > i64::MAX as u64 {
            return Err(invalid("invalid or unsupported population"));
        }
        let d = if m == 0 || k == 0 {
            None
        } else {
            Some(
                rand_distr::Hypergeometric::new(n, k, m)
                    .map_err(|_| invalid("invalid population"))?,
            )
        };
        Ok(cpu(move |w: &mut Words| {
            count(if let Some(d) = &d {
                u128::from(sample(d, w)?)
            } else {
                0
            })
        }))
    }
}
type Ready<F> = Result<Prepared<F>>;
fn waiting<T: DType>(
    r: u64,
    p: f64,
    mode: Count,
) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
    check::<T>()?;
    if r == 0 || p <= 0.0 || p > 1.0 {
        return Err(invalid("invalid waiting time"));
    }
    Ok(cpu(move |w: &mut Words| {
        let mut n = if matches!(mode, Count::TRIALS) {
            u128::from(r)
        } else {
            0
        };
        if p < 1.0 {
            for _ in 0..r {
                let u = (w.bits(52)? as f64 + 0.5) / (1u64 << 52) as f64;
                let failures = (u.ln() / (-p).ln_1p()).floor();
                if failures >= 2f64.powi(128) {
                    return Err(overflow());
                }
                n = n.checked_add(failures as u128).ok_or_else(overflow)?;
            }
        }
        count(n)
    }))
}
impl<T: DType, P: DType> Law<Real, T> for Geometric<Scalar<Real, P>> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        waiting(1, argument(self.0)?, self.1)
    }
}
impl<T: DType, P: DType, N: DType> Law<Real, T>
    for NegativeBinomial<Scalar<Real, N>, Scalar<Real, P>>
{
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        waiting(trials(self.0)?, argument(self.1)?, self.2)
    }
}

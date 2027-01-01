//! Parameter validation and exact support construction run once per request.
use super::{Context, DType, Domain, Real, Result, Scalar, engine::Words, invalid};
use crate::{
    Format,
    policy::unsupported,
    value_math::{compare, component, exact},
};
use num_bigint::BigInt;
use std::cmp::Ordering;

pub(super) struct Prepared<F> {
    pub(super) host: F,
    #[cfg(feature = "cuda")]
    pub(super) device: Option<[u64; 3]>,
}

type Ready<F> = Result<Prepared<F>>;

pub(super) trait Law<D: Domain, T: DType> {
    const RAW: bool = false;
    fn raw(&self) -> bool {
        Self::RAW
    }
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>;
}

/// Inclusion of an endpoint in the sampling support.
#[derive(Debug, Clone, Copy)]
pub enum Bound<S> {
    /// Admit the endpoint.
    Included(S),
    /// Exclude even rounded results equal to the endpoint.
    Excluded(S),
}
impl<S> Bound<S> {
    fn split(self) -> (S, bool) {
        match self {
            Self::Included(v) => (v, true),
            Self::Excluded(v) => (v, false),
        }
    }
}
/// Uniform law with explicitly included or excluded bounds.
#[derive(Clone, Copy)]
pub struct Uniform<S, H = S>(pub Bound<S>, pub Bound<H>);
/// A zero or a one with the declared probability of one.
#[derive(Clone, Copy)]
pub struct Bernoulli<S>(pub S);
/// Standard deviation of a normal variate.
#[derive(Clone, Copy)]
pub struct StandardDeviation<S>(pub S);
/// Variance of a normal variate.
#[derive(Clone, Copy)]
pub struct Variance<S>(pub S);
/// Gaussian law specified by a mean and an explicitly named dispersion.
#[derive(Clone, Copy)]
pub struct Normal<S, V>(pub S, pub V);

fn real<T: DType>(x: T::Word) -> Scalar<Real, T> {
    Scalar { parts: [x] }
}

impl<T: DType, L: Field<T>, H: Field<T>> Law<Real, T> for Uniform<L, H> {
    fn prepare(
        self,
        ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        let (l, include_l) = self.0.split();
        let (h, include_h) = self.1.split();
        let l = l.bind(ctx, false)?;
        let h = h.bind(ctx, false)?;
        let mut ranges = vec![];
        let mut indices = vec![];
        let constant = if let (BoundField::Constant(a), BoundField::Constant(b)) = (&l, &h) {
            ranges.push(interval(*a, include_l, *b, include_h)?);
            true
        } else {
            let mut cache = std::collections::HashMap::new();
            for i in 0..ctx.n {
                let (a, b) = (l.get(i), h.get(i));
                let key = (T::bits(a.parts[0]), T::bits(b.parts[0]));
                let p = if let Some(&p) = cache.get(&key) {
                    p
                } else {
                    let p = ranges.len();
                    ranges.push(interval(a, include_l, b, include_h)?);
                    cache.insert(key, p);
                    p
                };
                indices.push(p)
            }
            false
        };
        Ok(Prepared {
            #[cfg(feature = "cuda")]
            device: if constant { ranges[0].device } else { None },
            host: move |w: &mut Words| {
                let i = if constant { 0 } else { indices[w.offset] };
                (ranges[i].host)(w)
            },
        })
    }
}
fn interval<T: DType>(
    a: Scalar<Real, T>,
    include_a: bool,
    b: Scalar<Real, T>,
    include_b: bool,
) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
    let (a, b) = (a.parts[0], b.parts[0]);
    let (lo, pa) = exact::<T>(a)?;
    let (hi, pb) = exact::<T>(b)?;
    let p = pa.min(pb);
    let mut lo = lo << ((pa - p) as usize);
    let mut hi = hi << ((pb - p) as usize);
    if lo > hi || lo == hi && !(include_a && include_b) {
        return Err(invalid("empty uniform support"));
    }
    let floating = matches!(T::FORMAT, Format::Binary { .. });
    if !floating {
        if !include_a {
            lo += 1;
        }
        if !include_b {
            hi -= 1;
        }
        if lo > hi {
            return Err(invalid("empty integer support"));
        }
    }
    // Validate the interval once. For integers the sampled offset
    // always lies in [0, hi - lo]. Adding it to the bit pattern of lo
    // also handles a signed interval crossing zero or spanning all i128.
    let first = T::bits(a).wrapping_add(u128::from(!include_a));
    let delta = &hi - &lo;
    let integer_width = if floating {
        0
    } else {
        u128::try_from(&delta).map_err(|_| invalid("uniform width"))?
    };
    let precision = match T::FORMAT {
        Format::Binary { fraction, .. } => fraction + 1,
        _ => 0,
    };
    let grid = 1u128 << precision;
    let base = lo << precision;
    let to_value = move |k: u128| {
        if !floating {
            return Ok(T::decode(first.wrapping_add(k)));
        }
        if k == 0 {
            return Ok(a);
        }
        if k == grid {
            return Ok(b);
        }
        // k is exactly representable at the target precision and
        // scaling by a power of two is exact on the unit grid.
        if a == T::Word::default() && b == T::ONE && T::NATIVE_FLOAT {
            return Ok(T::decode(if precision == 24 {
                u128::from(((k as f32) / (grid as f32)).to_bits())
            } else {
                u128::from(((k as f64) / (grid as f64)).to_bits())
            }));
        }
        component::<T>(&(&base + &delta * k), p - precision as i32)
    };
    // Rounding is monotone. Remove entire runs which collapse to an
    // excluded endpoint, including the midpoint ties in a narrow interval.
    let first_valid = |endpoint: T::Word, threshold: Ordering| -> Result<u128> {
        let (mut l, mut r) = (0, grid + 1);
        while l < r {
            let mid = l + (r - l) / 2;
            if compare::<T>(to_value(mid)?, endpoint)? < threshold {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        Ok(l)
    };
    let (low, high) = if floating {
        let low = if include_a {
            0
        } else {
            first_valid(a, Ordering::Greater)?
        };
        let end = if include_b {
            grid + 1
        } else {
            first_valid(b, Ordering::Equal)?
        };
        if low >= end {
            return Err(invalid("no admissible rounded coordinate"));
        }
        (low, end - 1)
    } else {
        (0, integer_width)
    };
    Ok(Prepared {
        #[cfg(feature = "cuda")]
        device: if floating && (T::bits(a) != 0 || b != T::ONE || !T::NATIVE_FLOAT) {
            None
        } else {
            Some([
                1,
                if floating { low as u64 } else { first as u64 },
                (high - low) as u64,
            ])
        },
        host: move |words: &mut Words| {
            if words.is_split() && floating && low == 0 && high == grid - 1 && T::NATIVE_FLOAT {
                return Ok(real::<T>(to_value(words.bits(64)? >> (64 - precision))?));
            }
            Ok(real::<T>(to_value(low + words.bounded(high - low)?)?))
        },
    })
}

impl<D: Domain, T: DType, P: DType> Law<D, T> for Bernoulli<Scalar<Real, P>> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync> {
        let prob = self.0.parts[0];
        if compare::<P>(prob, P::Word::default())?.is_lt() || compare::<P>(prob, P::ONE)?.is_gt() {
            return Err(invalid("probability outside [0,1]"));
        }
        let (m, p) = exact::<P>(prob)?;
        let zero = m == BigInt::ZERO;
        let one = prob == P::ONE;
        let width = (-p).max(0) as u32;
        let threshold = u128::try_from(m).map_err(|_| invalid("invalid probability"))?;
        Ok(Prepared {
            #[cfg(feature = "cuda")]
            device: if zero || one {
                Some([2, u64::from(one), 0])
            } else if width <= 64 {
                Some([2, threshold as u64, u64::from(width)])
            } else {
                None
            },
            host: move |words: &mut Words| {
                if zero {
                    return Ok(Scalar::zero());
                }
                if one {
                    return Ok(Scalar::one());
                }
                // Preserve arbitrarily small positive binary probabilities.
                let mut extra = width.saturating_sub(128);
                while extra > 0 {
                    let n = extra.min(32);
                    if words.bits(n)? != 0 {
                        return Ok(Scalar::zero());
                    }
                    extra -= n;
                }
                Ok(if words.bits(width.min(128))? < threshold {
                    Scalar::one()
                } else {
                    Scalar::zero()
                })
            },
        })
    }
}

use super::joint::{BoundField, Field};
trait Dispersion<T: DType> {
    fn bind(self, ctx: &Context<'_>) -> Result<(BoundField<T>, bool)>;
}
impl<T: DType, P: Field<T>> Dispersion<T> for StandardDeviation<P> {
    fn bind(self, ctx: &Context<'_>) -> Result<(BoundField<T>, bool)> {
        Ok((self.0.bind(ctx, true)?, false))
    }
}
impl<T: DType, P: Field<T>> Dispersion<T> for Variance<P> {
    fn bind(self, ctx: &Context<'_>) -> Result<(BoundField<T>, bool)> {
        Ok((self.0.bind(ctx, true)?, true))
    }
}
impl<T: DType, A: Field<T>, V: Dispersion<T>> Law<Real, T> for Normal<A, V> {
    fn prepare(
        self,
        _ctx: &Context<'_>,
    ) -> Ready<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync> {
        if !T::NATIVE_FLOAT {
            return Err(unsupported("normal requires F32 or F64"));
        }
        let means = self.0.bind(_ctx, false)?;
        let (spreads, variance) = self.1.bind(_ctx)?;
        Ok(Prepared {
            #[cfg(feature = "cuda")]
            device: means
                .constant()
                .zip(spreads.constant())
                .map(|(mean, spread)| {
                    let bits = T::bits(spread.parts[0]) as u64;
                    let sigma = if !variance {
                        bits
                    } else if T::NAME == "F32" {
                        u64::from(f32::from_bits(bits as u32).sqrt().to_bits())
                    } else {
                        f64::from_bits(bits).sqrt().to_bits()
                    };
                    [3, T::bits(mean.parts[0]) as u64, sigma]
                }),
            host: move |words: &mut Words| {
                let spread = spreads.get(words.offset);
                let mean = means.get(words.offset);
                if spread.is_zero_value() {
                    return Ok(mean);
                }
                // Box-Muller with private midpoint grids. No spare value crosses
                // an address boundary. Both grids are exactly representable.
                macro_rules! draw {
                    ($float:ident,$n:expr) => {{
                        let mu = $float::from_bits(T::bits(mean.parts[0]) as _);
                        let s = $float::from_bits(T::bits(spread.parts[0]) as _);
                        let sigma = if variance { s.sqrt() } else { s };
                        let grid = (1u64 << $n) as $float;
                        let (u, v) = if words.is_split() {
                            let k = $n + 1;
                            let scale = (1u64 << k) as $float;
                            (
                                if $n == 23 {
                                    ((words.bits(64)? >> 41) as $float + 0.5) / grid
                                } else {
                                    ((words.bits(64)? >> (64 - k)) as $float + 0.5) / scale
                                },
                                (words.bits(64)? >> (64 - k)) as $float / scale,
                            )
                        } else {
                            (
                                (words.bits($n)? as $float + 0.5) / grid,
                                (words.bits($n)? as $float + 0.5) / grid,
                            )
                        };
                        let z = (-2.0 * u.ln()).sqrt() * (std::$float::consts::TAU * v).cos();
                        let x = mu + sigma * z;
                        if !x.is_finite() {
                            return Err(invalid("normal sample out of range"));
                        }
                        T::decode(x.to_bits() as u128)
                    }};
                }
                Ok(real::<T>(if T::NAME == "F32" {
                    draw!(f32, 23)
                } else {
                    draw!(f64, 52)
                }))
            },
        })
    }
}

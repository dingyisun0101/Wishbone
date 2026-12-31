//! Single-output reductions. Every block sees terms in logical order
//! whether they are borrowed directly or gathered from a view.
use super::reduction::{BLOCK, partials};
use crate::{Category, DType, Domain, Error, Reason, Reduction, Result, Scalar, View};
use ndarray::ArrayView1;
use zerocopy::{FromBytes, IntoBytes};

/// Keep the stack array off the hot path for a dense vector.
#[inline(never)]
fn gather<F: bytemuck::Pod + Default, D: Domain, T: DType, const N: usize, O>(
    view: &View<'_, D, T, N>,
    range: std::ops::Range<usize>,
    operation: impl FnOnce(&[F]) -> O,
) -> O {
    let mut scratch = [F::default(); BLOCK];
    let data = &mut scratch[..range.len()];
    for (dst, i) in data.iter_mut().zip(range) {
        *dst = bytemuck::pod_read_unaligned(view.get(i).as_bytes());
    }
    operation(data)
}

// SIMD fast_min and fast_max have no portable tie or NaN rule. Detect
// unordered inputs independently. Only the sign of zero can distinguish
// equal ordered native components, so resolve that tie from the block.
macro_rules! extremes {
    ($name:ident, $f:ty, $lane:ty, $width:literal) => {
        fn $name<const MIN: bool>(x: &[$f]) -> ($f, Option<usize>) {
            let (vectors, tail) = x.as_chunks::<$width>();
            let mut bad = <$lane>::splat(0.);
            let mut best = <$lane>::splat(if MIN {
                <$f>::INFINITY
            } else {
                <$f>::NEG_INFINITY
            });
            for &chunk in vectors {
                let v = <$lane>::from_array(chunk);
                bad |= v.is_nan();
                best = if MIN {
                    best.fast_min(v)
                } else {
                    best.fast_max(v)
                };
            }
            if bad.any() || tail.iter().any(|v| v.is_nan()) {
                return (0., x.iter().position(|v| v.is_nan()));
            }
            let combine = if MIN { <$f>::min } else { <$f>::max };
            let v = best
                .to_array()
                .into_iter()
                .chain(tail.iter().copied())
                .reduce(combine)
                .unwrap();
            if v == 0. {
                return (*x.iter().find(|&&v| v == 0.).expect("input zero"), None);
            }
            (v, None)
        }
    };
}
extremes!(extreme32, f32, wide::f32x8, 8);
extremes!(extreme64, f64, wide::f64x4, 4);

/// Keep the same logical partition for both contiguous and gathered
/// operands, including under memory pressure. Each complex entry stays
/// intact so the product never treats its two components independently.
fn complex<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    entries: usize,
    reduction: Reduction,
) -> Result<Option<Scalar<D, T>>> {
    let product = match reduction {
        Reduction::SUM => false,
        Reduction::PRODUCT => true,
        _ => return Ok(None),
    };
    let count = entries.div_ceil(BLOCK);
    macro_rules! typed {
        ($z:ty) => {{
            let dense = view
                .dense()
                .map(|v| bytemuck::cast_slice::<u8, $z>(v.as_bytes()));
            let evaluate = |x: &[$z]| {
                if product {
                    ArrayView1::from(x).product()
                } else {
                    faer::ColRef::from_slice(x).sum()
                }
            };
            let make = |i: usize| {
                let start = i * BLOCK;
                let range = start..start.saturating_add(BLOCK).min(entries);
                if let Some(data) = dense {
                    evaluate(&data[range])
                } else {
                    gather(view, range, evaluate)
                }
            };
            let value = partials(count, make, |values: Option<&[$z]>| {
                let part = |i| values.map_or_else(|| make(i), |v| v[i]);
                (1..count).fold(part(0), |acc, i| {
                    if product {
                        acc * part(i)
                    } else {
                        acc + part(i)
                    }
                })
            })?;
            Scalar::read_from_bytes(bytemuck::bytes_of(&value)).expect("complex result")
        }};
    }
    let result = match T::NAME {
        "F32" => typed!(faer::c32),
        "F64" => typed!(faer::c64),
        _ => return Ok(None),
    };
    if !product {
        crate::runtime::used_faer();
    }
    Ok(Some(result))
}

pub(crate) fn single<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    entries: usize,
    reduction: Reduction,
    locate: impl Fn(Error, usize) -> Error,
) -> Result<Option<Scalar<D, T>>> {
    if entries < 256 || !T::NATIVE_FLOAT {
        return Ok(None);
    }
    if D::COUNT == 2 {
        return complex(view, entries, reduction);
    }
    if reduction == Reduction::SUM {
        return Ok(None);
    }
    let count = entries.div_ceil(BLOCK);
    macro_rules! typed {
        ($f:ty,$extreme:ident) => {{
            let dense = view
                .dense()
                .map(|v| <[$f]>::ref_from_bytes(v.as_bytes()).expect("real data"));
            let evaluate = |x: &[$f]| match reduction {
                Reduction::MINIMUM => $extreme::<true>(x),
                Reduction::MAXIMUM => $extreme::<false>(x),
                Reduction::PRODUCT => (ArrayView1::from(x).product(), None),
                Reduction::SUM => unreachable!(),
            };
            let make = |i: usize| {
                let start = i * BLOCK;
                let end = start.saturating_add(BLOCK).min(entries);
                if let Some(data) = dense {
                    evaluate(&data[start..end])
                } else {
                    gather(view, start..end, evaluate)
                }
            };
            let value = partials(
                count,
                make,
                |all: Option<&[($f, Option<usize>)]>| -> Result<$f> {
                    let mut best: $f = 1.;
                    for i in 0..count {
                        let (v, nan) = all.map_or_else(|| make(i), |a| a[i]);
                        if let Some(at) = nan {
                            let pos = (i * BLOCK + at).max(1);
                            return Err(locate(
                                Error::new(
                                    "compare",
                                    Category::Unsupported,
                                    Reason::NoKernel,
                                    "unordered components",
                                ),
                                pos,
                            ));
                        }
                        if reduction == Reduction::PRODUCT {
                            best *= v;
                        } else if i == 0
                            || (if reduction == Reduction::MINIMUM {
                                v < best
                            } else {
                                v > best
                            })
                        {
                            best = v;
                        }
                    }
                    Ok(best)
                },
            )??;
            Scalar::read_from_bytes(value.as_bytes()).expect("native real output")
        }};
    }
    let value = match T::NAME {
        "F32" => typed!(f32, extreme32),
        "F64" => typed!(f64, extreme64),
        _ => return Ok(None),
    };
    if reduction != Reduction::PRODUCT {
        crate::runtime::used_simd();
    }
    Ok(Some(value))
}

//! Native floating-point reduction blocks are a property of the logical
//! shape. Team size and workspace availability only change their scheduling.
use crate::{DType, Domain, Result, Runtime, Scalar, View, memory::Claim, tensor::Alignment};
use ndarray::ArrayView1;
use zerocopy::{FromBytes, IntoBytes};

pub(super) const BLOCK: usize = 4096;
const GROUP: usize = 4;

/// Compute partials independently if a team and workspace are available.
/// Otherwise the caller computes each identical block while combining it.
pub(super) fn partials<V: Copy + Default + Send, O>(
    count: usize,
    make: impl Fn(usize) -> V + Sync,
    finish: impl FnOnce(Option<&[V]>) -> O,
) -> Result<O> {
    let rt = Runtime::current()?;
    let threads = rt.cpu_threads();
    // Entering a private pool costs more than continuing inside the
    // application's pool. Give each admitted worker a group of blocks.
    let minimum = if rt.workers.is_some() {
        threads.clamp(2, 12) * GROUP
    } else {
        2 * GROUP
    };
    if threads > 1
        && count >= minimum
        && let Ok(_claim) = Claim::workspace::<V>(count)
    {
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| crate::Error::capacity("reduction"))?;
        values.resize(count, V::default());
        super::blocks(&mut values, GROUP, BLOCK, |start, chunk| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = make(start + i);
            }
            Ok(())
        })?;
        Ok(finish(Some(&values)))
    } else {
        Ok(finish(None))
    }
}

/// Gather only one logical block for a strided or reordered pair. Dense
/// inputs stay borrowed and use the same library kernel on matching pairs.
#[inline(never)]
fn gather_pair<F: bytemuck::Pod + Default, D: Domain, T: DType>(
    a: &View<'_, D, T, 1>,
    b: &View<'_, D, T, 1>,
    map: &Alignment<1>,
    indices: std::ops::Range<usize>,
    dot: impl Fn(&[F], &[F]) -> F,
) -> F {
    let mut x = [F::default(); BLOCK];
    let mut y = [F::default(); BLOCK];
    let n = indices.len();
    for (i, j) in indices.enumerate() {
        let k = map.offset(&a.plan.axes, &b.plan.axes, j);
        x[i] = bytemuck::pod_read_unaligned(a.get(j).as_bytes());
        y[i] = bytemuck::pod_read_unaligned(b.get(k).as_bytes());
    }
    dot(&x[..n], &y[..n])
}

fn complex_dot<D: Domain, T: DType>(
    a: &View<'_, D, T, 1>,
    b: &View<'_, D, T, 1>,
    map: &Alignment<1>,
    convention: crate::InnerProduct,
) -> Result<Option<Scalar<D, T>>> {
    use faer::{ColRef, Conj, RowRef};
    let n = a.plan.axes[0].len;
    if n < 64 || !T::NATIVE_FLOAT {
        return Ok(None);
    }
    let (left, right) = match convention {
        crate::InnerProduct::LEFT => (Conj::Yes, Conj::No),
        crate::InnerProduct::RIGHT => (Conj::No, Conj::Yes),
        crate::InnerProduct::EUCLIDEAN => return Ok(None),
    };
    macro_rules! typed {
        ($z:ty) => {{
            let dense = if map.direct {
                a.dense().zip(b.dense()).map(|(x, y)| {
                    (
                        bytemuck::cast_slice::<u8, $z>(x.as_bytes()),
                        bytemuck::cast_slice::<u8, $z>(y.as_bytes()),
                    )
                })
            } else {
                None
            };
            // The same logical block boundaries and summation order are
            // used for dense inputs, views and the low-memory route.
            let count = n.div_ceil(BLOCK);
            let dot = |x: &[$z], y: &[$z]| {
                faer::linalg::matmul::dot::inner_prod(
                    RowRef::from_slice(x),
                    left,
                    ColRef::from_slice(y),
                    right,
                )
            };
            let make = |i: usize| {
                let start = i * BLOCK;
                let range = start..start.saturating_add(BLOCK).min(n);
                if let Some((x, y)) = dense {
                    dot(&x[range.clone()], &y[range])
                } else {
                    gather_pair(a, b, map, range, dot)
                }
            };
            let value = partials(count, make, |partial: Option<&[$z]>| {
                (0..count).fold(<$z>::default(), |sum, i| {
                    sum + partial.map_or_else(|| make(i), |p| p[i])
                })
            })?;
            crate::runtime::used_faer();
            Scalar::read_from_bytes(bytemuck::bytes_of(&value)).expect("native complex result")
        }};
    }
    Ok(Some(match T::NAME {
        "F32" => typed!(faer::c32),
        "F64" => typed!(faer::c64),
        _ => return Ok(None),
    }))
}

pub(crate) fn dot<D: Domain, T: DType>(
    a: &View<'_, D, T, 1>,
    b: &View<'_, D, T, 1>,
    map: &Alignment<1>,
    convention: crate::InnerProduct,
) -> Result<Option<Scalar<D, T>>> {
    let n = a.plan.axes[0].len;
    if D::COUNT == 2 {
        return complex_dot(a, b, map, convention);
    }
    if n < BLOCK && (!map.direct || Runtime::current()?.bitwise_policy()) {
        return Ok(None);
    }
    macro_rules! typed {
        ($f:ty) => {{
            let dense = if map.direct {
                a.dense().zip(b.dense()).map(|(x, y)| {
                    (
                        <[$f]>::ref_from_bytes(x.as_bytes()).expect("native vector"),
                        <[$f]>::ref_from_bytes(y.as_bytes()).expect("native vector"),
                    )
                })
            } else {
                None
            };
            let count = n.div_ceil(BLOCK);
            let make = |i: usize| {
                let start = i * BLOCK;
                let end = start.saturating_add(BLOCK).min(n);
                if let Some((x, y)) = dense {
                    ArrayView1::from(&x[start..end]).dot(&ArrayView1::from(&y[start..end]))
                } else {
                    gather_pair(a, b, map, start..end, |x: &[$f], y| {
                        ArrayView1::from(x).dot(&ArrayView1::from(y))
                    })
                }
            };
            let value = partials(count, make, |values: Option<&[$f]>| {
                (0..count).fold(0. as $f, |sum, i| {
                    sum + values.map_or_else(|| make(i), |p| p[i])
                })
            })?;
            Scalar::read_from_bytes(value.as_bytes()).expect("native real result")
        }};
    }
    Ok(Some(match T::NAME {
        "F32" => typed!(f32),
        "F64" => typed!(f64),
        _ => return Ok(None),
    }))
}

/// Accumulate a leading-axis reduction in component order. A block always
/// ends on a row boundary so complex components remain paired.
pub(crate) fn column_sum<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    cols: usize,
    entries: usize,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    const COLUMNS: usize = 256;
    if !T::NATIVE_FLOAT || entries == 0 {
        return Ok(None);
    }
    let data = view.dense();
    let width = cols
        .checked_mul(D::COUNT)
        .ok_or_else(|| crate::Error::capacity("reduce"))?;
    let len = entries
        .checked_mul(D::COUNT)
        .ok_or_else(|| crate::Error::capacity("reduce"))?;
    if width > COLUMNS && data.is_none() {
        return Ok(None);
    }
    let mut out = crate::storage::buffer(cols)?;
    out.resize(cols, Scalar::zero());
    let tile = (BLOCK / width).max(1) * width;
    let count = len.div_ceil(tile);
    macro_rules! typed {
        ($f:ty) => {{
            let dense =
                data.map(|v| <[$f]>::ref_from_bytes(v.as_bytes()).expect("native real components"));
            let y =
                <[$f]>::mut_from_bytes(out.as_mut_slice().as_mut_bytes()).expect("native result");
            let add_rows = |x: &[$f], target: &mut [$f]| {
                if let [a, b, c] = target {
                    for &[u, v, w] in x.as_chunks::<3>().0 {
                        *a += u;
                        *b += v;
                        *c += w;
                    }
                } else {
                    for row in x.chunks_exact(target.len()) {
                        for (dst, &v) in target.iter_mut().zip(row) {
                            *dst += v;
                        }
                    }
                }
            };
            let make = |index: usize, target: &mut [$f]| {
                let start = index * tile;
                let end = start.saturating_add(tile).min(len);
                let mut scratch;
                let x = if let Some(x) = dense {
                    &x[start..end]
                } else {
                    scratch = [0. as $f; BLOCK];
                    for (i, dst) in
                        (start / D::COUNT..end / D::COUNT).zip(scratch.chunks_exact_mut(D::COUNT))
                    {
                        let value = view.get(i);
                        dst.copy_from_slice(
                            <[$f]>::ref_from_bytes(value.as_bytes()).expect("native entry"),
                        );
                    }
                    &scratch[..end - start]
                };
                if let [one] = target {
                    *one = ArrayView1::from(x).sum();
                } else {
                    add_rows(x, target);
                }
            };
            if width == 1 {
                let scalar = |i| {
                    let mut v = [0. as $f];
                    make(i, &mut v);
                    v[0]
                };
                y[0] = partials(count, scalar, |s: Option<&[$f]>| {
                    (0..count).fold(0. as $f, |v, i| v + s.map_or_else(|| scalar(i), |s| s[i]))
                })?;
            } else if width > COLUMNS {
                add_rows(dense.expect("wide contiguous reduction"), y);
            } else if count == 1 {
                make(0, y);
            } else if count >= 2 * GROUP
                && Runtime::current()?.cpu_threads() > 1
                && let Ok(_claim) = Claim::workspace::<$f>(count * width)
            {
                let mut sums = Vec::new();
                sums.try_reserve_exact(count * width)
                    .map_err(|_| crate::Error::capacity("reduce"))?;
                sums.resize(count * width, 0. as $f);
                super::stream::tiles(
                    &mut sums,
                    false,
                    width * GROUP,
                    tile / width,
                    width,
                    |start, slice| {
                        for (i, row) in slice.chunks_exact_mut(width).enumerate() {
                            make(start / width + i, row);
                        }
                    },
                )?;
                add_rows(&sums, y);
            } else {
                let mut row = [0. as $f; COLUMNS];
                for i in 0..count {
                    let row = &mut row[..width];
                    row.fill(0.);
                    make(i, row);
                    add_rows(row, y);
                }
            }
        }};
    }
    match T::NAME {
        "F32" => typed!(f32),
        "F64" => typed!(f64),
        _ => return Ok(None),
    }
    Ok(Some(out))
}

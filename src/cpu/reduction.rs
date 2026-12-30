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

/// Keep the gather allocation off the contiguous path. The same ndarray
/// inner loop sees identical pairs regardless of how they were stored.
#[inline(never)]
fn gathered<F: ndarray::LinalgScalar + FromBytes + Default, D: Domain, T: DType>(
    a: &View<'_, D, T, 1>,
    b: &View<'_, D, T, 1>,
    map: &Alignment<1>,
    start: usize,
    len: usize,
) -> F {
    let mut x = [F::default(); BLOCK];
    let mut y = [F::default(); BLOCK];
    for i in 0..len {
        let j = map.offset(&a.plan.axes, &b.plan.axes, start + i);
        x[i] = F::read_from_bytes(a.get(start + i).as_bytes()).expect("native real entry");
        y[i] = F::read_from_bytes(b.get(j).as_bytes()).expect("native real entry");
    }
    ArrayView1::from(&x[..len]).dot(&ArrayView1::from(&y[..len]))
}

pub(crate) fn dot<D: Domain, T: DType>(
    a: &View<'_, D, T, 1>,
    b: &View<'_, D, T, 1>,
    map: &Alignment<1>,
) -> Result<Option<Scalar<D, T>>> {
    let n = a.plan.axes[0].len;
    if D::COUNT != 1 || (n < BLOCK && (!map.direct || Runtime::current()?.bitwise_policy())) {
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
                    gathered::<$f, _, _>(a, b, map, start, end - start)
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
    if !T::INFALLIBLE || entries == 0 {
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
                super::blocks(&mut sums, width * GROUP, tile / width, |start, slice| {
                    for (i, row) in slice.chunks_exact_mut(width).enumerate() {
                        make(start / width + i, row);
                    }
                    Ok(())
                })?;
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

/// The remaining axes occupy a contiguous run. Flatten the leading
/// summation axes into slabs and the trailing axes into runs within a
/// slab. Every output keeps the input's canonical summation order.
pub(crate) fn span_sum<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    selected: [bool; N],
    outputs: usize,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    let Some(first) = selected.iter().position(|&s| !s) else {
        return Ok(None);
    };
    let end = selected.iter().rposition(|&s| !s).unwrap() + 1;
    if !T::INFALLIBLE || end == N || selected[first..end].contains(&true) {
        return Ok(None);
    }
    let Some(input) = view.dense() else {
        return Ok(None);
    };
    if input.is_empty() {
        return Ok(None);
    }
    let width = crate::index::length(&view.plan.axes[end..])?;
    let pitch = outputs * width;
    let terms = input.len() / outputs;
    // Keep fixed-width trailing dimensions visible to LLVM without
    // building a temporary tensor or changing the addition order.
    if width == 4 {
        let rows = input.as_chunks::<4>().0;
        let add = |mut sum: Scalar<D, T>, row: &[Scalar<D, T>; 4]| {
            for &x in row {
                sum = sum
                    .binary(crate::dtype::Op::Add, x)
                    .expect("infallible native sum");
            }
            sum
        };
        let zero = Scalar::<D, T>::zero();
        // Inline short sequences of slabs in both schedules. This also avoids
        // reading and writing the output once per slab on the serial path.
        let parallel = super::parallel(outputs, (super::GRAIN / terms).max(1), terms);
        macro_rules! slabs {
            ($count:literal) => {{
                let slices: [_; $count] = std::array::from_fn(|s| &rows[s * outputs..][..outputs]);
                let entry = |i: usize| slices.iter().fold(zero, |sum, s| add(sum, &s[i]));
                if !parallel {
                    let mut out = super::buffer(outputs)?;
                    out.extend((0..outputs).map(entry));
                    return Ok(Some(out));
                }
                return super::groups_with_cost(outputs, false, terms, |i| [entry(i)]);
            }};
        }
        match rows.len() / outputs {
            1 => slabs!(1),
            2 => slabs!(2),
            3 => slabs!(3),
            4 => slabs!(4),
            _ => {
                return super::groups_with_cost(outputs, false, terms, |i| {
                    [rows
                        .chunks_exact(outputs)
                        .fold(zero, |s, slab| add(s, &slab[i]))]
                });
            }
        }
    }
    let entry = |i: usize| {
        let mut sum = Scalar::<D, T>::zero();
        for slab in input.chunks_exact(pitch) {
            for &x in &slab[i * width..][..width] {
                sum = sum
                    .binary(crate::dtype::Op::Add, x)
                    .expect("infallible native sum");
            }
        }
        [sum]
    };
    super::groups_with_cost(outputs, false, terms, entry)
}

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

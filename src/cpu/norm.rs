//! The same component blocks and combination order apply to every worker
//! count. Noncontiguous inputs are gathered one block at a time.
use crate::{DType, Domain, Real, Result, Runtime, Scalar, View, memory::Claim, storage::buffer};
use zerocopy::{FromBytes, IntoBytes};

const BLOCK: usize = 4096;
const BLOCKS_PER_TASK: usize = 4;

/// One scalar per member. A complex value contributes its two real parts.
pub(crate) fn lengths<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    count: usize,
    width: usize,
) -> Result<Option<Vec<Scalar<Real, T>>>> {
    if count == 0 || width < 256 {
        return Ok(None);
    }
    let Some(span) = width.checked_mul(D::COUNT) else {
        return Ok(None);
    };
    count
        .checked_mul(span)
        .ok_or_else(|| crate::Error::capacity("norm"))?;
    let blocks = span.div_ceil(BLOCK);
    let Some(total) = count.checked_mul(blocks) else {
        return Ok(None);
    };
    let dense = view.dense();
    let mut out = buffer(count)?;
    macro_rules! typed {
        ($f:ty) => {{
            let data = dense
                .map(|v| <[$f]>::ref_from_bytes(v.as_bytes()).expect("native component layout"));
            let component = |i: usize| {
                if let Some(x) = data {
                    return x[i];
                }
                let x = view.get(i / D::COUNT);
                <$f>::read_from_bytes(x.parts.as_ref()[i % D::COUNT].as_bytes())
                    .expect("native component")
            };
            let partial = |index: usize| {
                let p = index / blocks * span;
                let start = p + (index % blocks) * BLOCK;
                let end = start.saturating_add(BLOCK).min(p + span);
                if let Some(x) = data {
                    return faer::ColRef::from_slice(&x[start..end]).norm_l2();
                }
                let mut scratch = [0 as $f; BLOCK];
                for (i, dst) in (start..end).zip(&mut scratch) {
                    *dst = component(i);
                }
                faer::ColRef::from_slice(&scratch[..end - start]).norm_l2()
            };
            // Scale before squaring for values at the ends of the exponent
            // range. Do this for the whole member, avoiding premature rounding
            // of subnormal partial lengths. Infinities dominate NaNs as in hypot.
            let extreme = |member: usize| {
                let range = member * span..(member + 1) * span;
                let mut largest: $f = 0.;
                let mut nan = false;
                for i in range.clone() {
                    let x = component(i);
                    nan |= x.is_nan();
                    largest = largest.max(x.abs());
                }
                if largest.is_infinite() {
                    return largest;
                }
                if nan {
                    return <$f>::NAN;
                }
                if largest == 0. {
                    return 0.;
                }
                let mut length: $f = 0.;
                for i in range {
                    length = length.hypot(component(i) / largest);
                }
                length * largest
            };
            let mut collect = |values: Option<&[$f]>| {
                for member in 0..count {
                    let first = member * blocks;
                    let get = |i| values.map_or_else(|| partial(i), |p| p[i]);
                    let mut length = get(first);
                    for i in first + 1..first + blocks {
                        length = length.hypot(get(i));
                    }
                    if !length.is_finite() || length < <$f>::MIN_POSITIVE.sqrt() {
                        length = extreme(member);
                    }
                    out.push(Scalar::read_from_bytes(length.as_bytes()).expect("real norm layout"));
                }
            };
            if total >= 8
                && Runtime::current()?.cpu_threads() > 1
                && let Ok(_claim) = Claim::workspace::<$f>(total)
            {
                let mut values = Vec::new();
                values
                    .try_reserve_exact(total)
                    .map_err(|_| crate::Error::capacity("norm"))?;
                values.resize(total, 0. as $f);
                super::blocks(&mut values, BLOCKS_PER_TASK, BLOCK, |start, chunk| {
                    for (i, v) in chunk.iter_mut().enumerate() {
                        *v = partial(start + i);
                    }
                    Ok(())
                })?;
                collect(Some(&values));
            } else {
                collect(None);
            }
        }};
    }
    match T::NAME {
        "F32" => typed!(f32),
        "F64" => typed!(f64),
        _ => return Ok(None),
    }
    crate::runtime::used_faer();
    Ok(Some(out))
}

//! Dense native precision changes. Only an explicit convert operation
//! can reach this path. Other encodings retain the component converter.
use crate::{DType, Domain, Result, Scalar};
use std::sync::Mutex;
use wide::{f32x8, f64x4};
use zerocopy::{FromBytes, IntoBytes};

#[inline(always)]
fn in_range(values: [f64; 8]) -> bool {
    // Test the exact finite range before rounding. The first out-of-range
    // F64 above F32::MAX would otherwise round back to a finite value.
    let [a, b]: [[f64; 4]; 2] = bytemuck::cast(values);
    let limit = f64x4::splat(f64::from(f32::MAX));
    let valid = f64x4::from(a).abs().simd_le(limit) & f64x4::from(b).abs().simd_le(limit);
    valid.all()
}

#[inline(always)]
fn no_nan(values: [f32; 8]) -> bool {
    // The scalar contract chooses a canonical NaN with the input sign.
    !f32x8::from(values).is_nan().any()
}

pub(crate) fn native<D: Domain, T: DType, U: DType>(
    input: &[Scalar<D, T>],
    locate: impl Fn(usize, crate::Error) -> crate::Error,
) -> Result<Option<Vec<Scalar<D, U>>>> {
    let failure = Mutex::new(None);
    macro_rules! convert {
        ($source:ty,$valid:ident,$convert:expr,$width:literal) => {{
            let data = <[$source]>::ref_from_bytes(input.as_bytes()).expect("native inputs");
            let groups = data.as_chunks::<8>().0;
            let make = |i: usize| {
                let x = &groups[i];
                if $valid(*x) {
                    return std::array::from_fn(|i| {
                        let out: [_; 8 / $width] =
                            std::array::from_fn(|j| ($convert)(x[i * (8 / $width) + j]));
                        Scalar::<D, U>::read_from_bytes(out.as_bytes()).expect("native output")
                    });
                }
                exceptional(input, i, &failure)
            };
            super::groups::<_, $width>(input.len(), true, make)?
        }};
    }
    let result = match (T::NAME, U::NAME, D::COUNT) {
        ("F64", "F32", 1) => convert!(f64, in_range, |x| x as f32, 8),
        ("F64", "F32", 2) => convert!(f64, in_range, |x| x as f32, 4),
        ("F32", "F64", 1) => convert!(f32, no_nan, f64::from, 8),
        ("F32", "F64", 2) => convert!(f32, no_nan, f64::from, 4),
        _ => return Ok(None),
    };
    if let Some((pos, error)) = failure.into_inner().unwrap() {
        return Err(locate(pos, error));
    }
    let Some(mut out) = result else {
        return Ok(None);
    };
    for (i, x) in input.iter().enumerate().skip(out.len()) {
        out.push(x.cast().map_err(|e| locate(i, e))?);
    }
    Ok(Some(out))
}

#[cold]
#[inline(never)]
fn exceptional<D: Domain, T: DType, U: DType, const W: usize>(
    input: &[Scalar<D, T>],
    group: usize,
    failure: &Mutex<Option<(usize, crate::Error)>>,
) -> [Scalar<D, U>; W] {
    // Rare groups use the exact same scalar rules as tails.
    // Keep the earliest logical failure across the Rayon team.
    let mut out = [Scalar::zero(); W];
    for (j, value) in out.iter_mut().enumerate() {
        let pos = group * W + j;
        match input[pos].cast() {
            Ok(x) => *value = x,
            Err(error) => {
                let mut first = failure.lock().unwrap();
                if first.as_ref().is_none_or(|(p, _)| pos < *p) {
                    *first = Some((pos, error));
                }
                break;
            }
        }
    }
    out
}

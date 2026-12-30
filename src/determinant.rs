//! Determinants follow the specified row and column orders, independent of axis labels.
use crate::{
    DType, Domain, Format, Result, Scalar, View, dtype::Op, index::mismatch, memory::Claim,
    storage::buffer,
};

type Entry<D, T> = Scalar<D, T>;
fn minor<D: Domain, T: DType>(
    a: Entry<D, T>,
    b: Entry<D, T>,
    c: Entry<D, T>,
    d: Entry<D, T>,
) -> Result<Entry<D, T>> {
    a.binary(Op::Multiply, d)?
        .binary(Op::Subtract, b.binary(Op::Multiply, c)?)
}

// For binary encodings the magnitude bits are monotone. Use the larger absolute
// component for complex pivots to avoid squaring, overflow or dtype conversion.
fn pivot_size<D: Domain, T: DType>(x: Entry<D, T>) -> u128 {
    let magnitude = (1u128 << (T::FORMAT.bits() - 1)) - 1;
    x.bits().map(|bits| bits & magnitude).max().unwrap_or(0)
}

pub(crate) fn determinant<D: Domain, T: DType>(matrix: &View<'_, D, T, 2>) -> Result<Entry<D, T>> {
    let [rows, cols] = &matrix.plan.axes;
    let n = rows.len;
    if n != cols.len {
        return Err(mismatch("determinant requires a square matrix"));
    }
    #[cfg(feature = "cuda")]
    if crate::accelerator::required() {
        return device(matrix, n).map(|v| v[0]);
    }
    evaluate(n, |i| matrix.get(i))
}
#[cfg(feature = "cuda")]
pub(crate) fn device<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    n: usize,
) -> Result<crate::memory::Allocation<Entry<D, T>>> {
    use crate::accelerator as gpu;
    let members = &v.plan.axes[..N - 2];
    let batch = crate::index::length(members)?;
    if n == 0 {
        let mut out = buffer(batch)?;
        out.resize(batch, Scalar::one());
        return crate::memory::Allocation::from_vec(out);
    }
    gpu::retained(
        gpu::Op::Determinant,
        [n, n, 1, batch],
        &gpu::values(v)?,
        &[],
        batch,
        [gpu::key(v), None],
    )
    .map_err(|mut e| {
        if let [index] = e.coordinate.as_slice() {
            let index = index - 1;
            let local = index % (n * n);
            let mut member = index / (n * n);
            e.coordinate = if members.is_empty() {
                if local == 0 {
                    vec![]
                } else {
                    vec![local / n + 1, local % n + 1]
                }
            } else {
                let mut result = vec![0; members.len()];
                for (pos, axis) in result.iter_mut().zip(members).rev() {
                    *pos = member % axis.len + 1;
                    member /= axis.len;
                }
                result
            };
        }
        e
    })
}

/// A strided matrix and a matrix member use identical pivot and rounding rules.
pub(crate) fn evaluate<D: Domain, T: DType>(
    n: usize,
    get: impl Fn(usize) -> Entry<D, T>,
) -> Result<Entry<D, T>> {
    match n {
        0 => return Ok(Scalar::one()),
        1 => return Ok(get(0)),
        2 => return minor(get(0), get(1), get(2), get(3)),
        _ => {}
    }
    let floating = matches!(T::FORMAT, Format::Binary { .. });
    let len = n * n;
    let _space = Claim::workspace::<Entry<D, T>>(len)?;
    let mut values = buffer(len)?;
    values.extend((0..len).map(get));
    let mut odd = false;
    let mut product = Scalar::one();
    let mut previous = Scalar::one();
    for k in 0..n - 1 {
        let mut pivot = k;
        for i in k + 1..n {
            let current = values[pivot * n + k];
            let candidate = values[i * n + k];
            if floating {
                if pivot_size(candidate) > pivot_size(current) {
                    pivot = i;
                }
            } else if current == Scalar::zero() && candidate != Scalar::zero() {
                pivot = i;
                break;
            }
        }
        let diagonal = values[pivot * n + k];
        if diagonal == Scalar::zero() {
            return Ok(Scalar::zero());
        }
        if pivot != k {
            for j in k..n {
                values.swap(k * n + j, pivot * n + j);
            }
            odd = !odd;
        }
        if floating {
            product = product.binary(Op::Multiply, diagonal)?;
        }
        for i in k + 1..n {
            let lower = values[i * n + k];
            let multiplier = if floating {
                if lower == Scalar::zero() {
                    continue;
                }
                lower.binary(Op::Divide, diagonal)?
            } else {
                lower
            };
            for j in k + 1..n {
                let cell = values[i * n + j];
                let upper = values[k * n + j];
                let update = || -> Result<Entry<D, T>> {
                    if floating {
                        cell.binary(Op::Subtract, multiplier.binary(Op::Multiply, upper)?)
                    } else {
                        // Fraction-free elimination. Each division by the preceding
                        // pivot is exact, including when the row order has changed.
                        let numerator = minor(diagonal, upper, lower, cell)?;
                        if k == 0 {
                            Ok(numerator)
                        } else {
                            numerator.binary(Op::Divide, previous)
                        }
                    }
                };
                values[i * n + j] = update().map_err(|e| e.at(vec![i + 1, j + 1]))?;
            }
        }
        previous = diagonal;
    }
    let last = values[len - 1];
    let value = if floating {
        product.binary(Op::Multiply, last)?
    } else {
        last
    };
    if odd {
        Scalar::zero().binary(Op::Subtract, value)
    } else {
        Ok(value)
    }
}

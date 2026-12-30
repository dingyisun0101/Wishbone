//! Compressed row products with canonical order within every row.
//! The caller has checked native floating-point arithmetic and finite x.
use crate::{DType, Domain, Result, Scalar, dtype::Op, storage::Rows};
use zerocopy::{FromBytes, IntoBytes};

pub(crate) fn multiply<D: Domain, T: DType>(
    rows: &Rows<Scalar<D, T>>,
    x: &[Scalar<D, T>],
) -> Result<Option<Vec<Scalar<D, T>>>> {
    let n = rows.offsets.len() - 1;
    let cost = rows.values.len().div_ceil(n).saturating_mul(2);
    let row = |r: usize| {
        let begin = rows.offsets[r] as usize;
        let end = rows.offsets[r + 1] as usize;
        let mut sum = Scalar::zero();
        for i in begin..end {
            let term = rows.values[i]
                .binary(Op::Multiply, x[rows.columns[i] as usize])
                .expect("infallible native multiplication");
            sum = sum
                .binary(Op::Add, term)
                .expect("infallible native addition");
        }
        sum
    };
    if D::COUNT == 1
        && let Some(run) = rows.stencil()
    {
        // Each SIMD lane owns a consecutive output. Explicit coefficients
        // and the positive-zero seed occur in the same order as in CSR.
        macro_rules! run {
            ($f:ty,$lanes:ty,$w:literal) => {{
                let input = <[$f]>::ref_from_bytes(x.as_bytes()).expect("matching real input");
                let weights =
                    <[$f]>::ref_from_bytes(rows.values.as_bytes()).expect("matching coefficients");
                let start = rows.offsets[run.start] as usize;
                let end = rows.offsets[run.start + 1] as usize;
                // Zipping up to three contiguous streams avoids testing the
                // pattern inside the loop. A team only pays off for larger
                // inputs or when many boundary terms still use CSR.
                let width = end - start;
                let bytes = run.len().saturating_mul(width * size_of::<$f>());
                let irregular = rows.values.len() - run.len() * width;
                if width <= 3
                    && ((bytes < 1280 * 1024 && irregular < super::GRAIN)
                        || !super::parallel(n, super::GRAIN, width))
                    && n.div_ceil($w) * size_of::<[Scalar<D, T>; $w]>()
                        <= crate::Runtime::current()?.budget.available()
                {
                    let mut out = super::buffer::<[Scalar<D, T>; $w]>(n.div_ceil($w))?;
                    let first = run.start.div_ceil($w);
                    let limit = run.end / $w;
                    let padding = |g: usize| std::array::from_fn(|j| row(g * $w + j));
                    out.extend((0..first).map(padding));
                    let stream = |j: usize| {
                        let pos = rows.columns[start + j] as usize + (first * $w - run.start);
                        let coeff = <$lanes>::splat(weights[start + j]);
                        input[pos..][..(limit - first) * $w]
                            .as_chunks::<$w>()
                            .0
                            .iter()
                            .map(move |&v| coeff * <$lanes>::from(v))
                    };
                    let cast = |v: $lanes| {
                        <[Scalar<D, T>; $w]>::read_from_bytes(v.to_array().as_bytes()).unwrap()
                    };
                    let head = stream(0).map(|a| <$lanes>::ZERO + a);
                    match width {
                        1 => out.extend(head.map(cast)),
                        2 => out.extend(head.zip(stream(1)).map(|(a, b)| cast(a + b))),
                        _ => out.extend(
                            head.zip(stream(1))
                                .zip(stream(2))
                                .map(|((a, b), c)| cast((a + b) + c)),
                        ),
                    }
                    out.extend((limit..n / $w).map(padding));
                    let mut out = out.into_flattened();
                    out.extend((out.len()..n).map(row));
                    crate::runtime::used_simd();
                    return Ok(Some(out));
                }
                // Reuse the checked shifts and broadcasts across groups.
                // Only groups wholly inside the verified interval use SIMD.
                const GROUP: usize = 32;
                const MAX: usize = Rows::<()>::MAX_WEIGHTS;
                let first = run.start.div_ceil(GROUP);
                let limit = run.end / GROUP;
                let mut terms: [(&[[$f; GROUP]], $lanes); MAX] = [(&[], <$lanes>::ZERO); MAX];
                for (term, (&col, &weight)) in terms
                    .iter_mut()
                    .zip(rows.columns[start..end].iter().zip(&weights[start..end]))
                {
                    let skip = first * GROUP - run.start;
                    let slice = &input[col as usize + skip..][..(limit - first) * GROUP];
                    *term = (slice.as_chunks().0, <$lanes>::splat(weight));
                }
                let terms = &terms[..width];
                let make = |g: usize| {
                    if g < first || g >= limit {
                        return std::array::from_fn(|j| row(g * GROUP + j));
                    }
                    let sum: [[$f; $w]; GROUP / $w] = std::array::from_fn(|lane| {
                        let add = |acc: $lanes, &(shifted, weight): &(&[[$f; GROUP]], $lanes)| {
                            let block = shifted[g - first].as_chunks::<$w>().0[lane];
                            acc + weight * <$lanes>::from(block)
                        };
                        let zero = <$lanes>::ZERO;
                        match terms {
                            [a] => add(zero, a),
                            [a, b] => add(add(zero, a), b),
                            [a, b, c] => add(add(add(zero, a), b), c),
                            _ => terms.iter().fold(zero, add),
                        }
                        .to_array()
                    });
                    <[Scalar<D, T>; GROUP]>::read_from_bytes(sum.as_bytes())
                        .expect("matching real output")
                };
                if let Some(mut result) = super::groups_with_cost::<_, GROUP>(n, true, width, make)?
                {
                    result.extend((result.len()..n).map(row));
                    return Ok(Some(result));
                }
            }};
        }
        match T::NAME {
            "F32" => run!(f32, wide::f32x8, 8),
            "F64" => run!(f64, wide::f64x4, 4),
            _ => {}
        }
    }
    super::groups_with_cost(n, false, cost, |i| [row(i)])
}

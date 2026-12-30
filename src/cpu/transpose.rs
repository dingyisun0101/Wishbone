//! Dense matrix and matrix-family transposes. Workers fill disjoint
//! runs of the output, including across member boundaries.
use crate::{DType, Domain, Format, Result, Scalar, Transpose, View, memory::Allocation};
use ndarray::{ArrayView2, ArrayViewMut2, Axis, Zip};

pub(crate) fn dense<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    mode: Transpose,
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    let Some(src) = v.dense() else {
        return Ok(None);
    };
    let conjugate = mode == Transpose::CONJUGATE && D::COUNT == 2;
    if src.is_empty() || (conjugate && !matches!(T::FORMAT, Format::Binary { .. })) {
        // A checked integer negation can fail. Leave coordinate reporting
        // and transaction boundaries to the canonical implementation.
        return Ok(None);
    }
    let rows = v.plan.axes[N - 2].len;
    let cols = v.plan.axes[N - 1].len;
    let cells = rows * cols;
    // The parallel collector can initialize the final allocation in
    // place. Decode a destination coordinate once per run of outputs.
    const RUN: usize = 16;
    if rows >= RUN
        && crate::Runtime::current()?.cpu_threads() > 2
        && super::parallel(src.len(), super::GRAIN, 1)
    {
        let change = |x: Scalar<D, T>| {
            if conjugate {
                x.conjugate().expect("binary sign change")
            } else {
                x
            }
        };
        let position = |i: usize| {
            let first = i / cells * cells;
            first + (i % rows) * cols + (i - first) / rows
        };
        let value = |i| change(src[position(i)]);
        let read = |g: usize| -> [Scalar<D, T>; RUN] {
            let start = g * RUN;
            if rows - start % rows >= RUN {
                let offset = position(start);
                std::array::from_fn(|j| change(src[offset + j * cols]))
            } else {
                std::array::from_fn(|j| value(start + j))
            }
        };
        if let Some(mut out) = super::groups(src.len(), false, read)? {
            out.extend((out.len()..src.len()).map(value));
            return Allocation::from_vec(out).map(Some);
        }
    }
    let mut out = super::buffer(src.len())?;
    if rows == 1 || cols == 1 {
        if conjugate {
            out.extend(
                src.iter()
                    .map(|x| x.conjugate().expect("binary sign change")),
            );
        } else {
            out.extend_from_slice(src);
        }
        return Allocation::from_vec(out).map(Some);
    }
    out.resize(src.len(), Scalar::zero());
    // Long columns and strides that repeatedly address the same cache
    // sets benefit from the blocked algorithm of the transpose crate.
    let stride = cols * size_of::<Scalar<D, T>>();
    if rows >= 2048 || (rows >= 512 && stride.is_multiple_of(256)) {
        super::blocks(&mut out, cells, 1, |start, dst| {
            for (x, y) in src[start..start + dst.len()]
                .chunks_exact(cells)
                .zip(dst.chunks_exact_mut(cells))
            {
                transpose::transpose(x, y, cols, rows);
                if conjugate {
                    for value in y {
                        *value = value.conjugate().expect("binary sign change");
                    }
                }
            }
            Ok(())
        })?;
        return Allocation::from_vec(out).map(Some);
    }
    let chunk = super::GRAIN.div_ceil(rows).max(8) * rows;
    super::blocks(&mut out, chunk, 1, |start, mut dst| {
        let mut i = start;
        while !dst.is_empty() {
            let first = i / cells * cells;
            let offset = i % cells;
            let count = dst.len().min(cells - offset);
            let (part, rest) = dst.split_at_mut(count);
            let read = ArrayView2::from_shape((rows, cols), &src[first..first + cells])
                .expect("checked matrix");
            let mut write =
                ArrayViewMut2::from_shape((count / rows, rows), part).expect("complete rows");
            let lo = offset / rows;
            let hi = lo + count / rows;
            Zip::from(&mut write)
                .and(read.slice_axis(Axis(1), (lo..hi).into()).t())
                .for_each(|to, &x| {
                    *to = if conjugate {
                        x.conjugate().expect("binary sign change")
                    } else {
                        x
                    };
                });
            i += count;
            dst = rest;
        }
        Ok(())
    })?;
    Allocation::from_vec(out).map(Some)
}

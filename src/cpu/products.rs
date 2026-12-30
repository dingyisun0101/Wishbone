//! Real floating-point products. Transparent scalars and checked byte views
//! let ndarray borrow both contiguous and strided backing arrays directly.
use crate::{
    DType, Domain, Result, Runtime, Scalar, View,
    storage::{Buffer, buffer},
};
use ndarray::{ArrayView1, ArrayView2, ArrayViewMut2, ShapeBuilder, linalg::general_mat_mul};
use zerocopy::{FromBytes, IntoBytes};

pub(crate) struct Matrix<'a, D: Domain, T: DType> {
    data: &'a [Scalar<D, T>],
    strides: [usize; 2],
}
impl<'a, D: Domain, T: DType> Matrix<'a, D, T> {
    pub(crate) fn rows(data: &'a [Scalar<D, T>], cols: usize) -> Self {
        Self {
            data,
            strides: [cols, 1],
        }
    }
    pub(crate) fn view<const N: usize>(v: &View<'a, D, T, N>) -> Option<Self> {
        let Buffer::Dense(data) = &v.storage.buffer else {
            return None;
        };
        let (origin, strides) = v.plan.affine()?;
        if N != 2 || strides.contains(&0) {
            return None;
        }
        Some(Self {
            data: data.get(origin..)?,
            strides: [strides[0], strides[1]],
        })
    }
    fn typed<F: FromBytes + zerocopy::Immutable>(
        &self,
        r: usize,
        c: usize,
    ) -> Option<ArrayView2<'a, F>> {
        let data = <[F]>::ref_from_bytes(self.data.as_bytes()).ok()?;
        let [rs, cs] = self.strides;
        ArrayView2::from_shape((r, c).strides((rs, cs)), data).ok()
    }
}

pub(crate) fn dot<D: Domain, T: DType>(
    a: &[Scalar<D, T>],
    b: &[Scalar<D, T>],
) -> Option<Scalar<D, T>> {
    if D::COUNT != 1 {
        return None;
    }
    let rt = Runtime::current().ok()?;
    let ordered = rt.bitwise_policy();
    macro_rules! dot {
        ($f:ty) => {{
            let x = <[$f]>::ref_from_bytes(a.as_bytes()).ok()?;
            let y = <[$f]>::ref_from_bytes(b.as_bytes()).ok()?;
            let value = if ordered {
                x.iter().zip(y).fold(0., |s, (&a, &b)| s + a * b)
            } else if x.len() >= 131072 && rt.cpu_threads() > 1 {
                const TILE: usize = 32768;
                let n = x.len().div_ceil(TILE);
                let _workspace = crate::memory::Claim::workspace::<$f>(n).ok()?;
                let mut sums = vec![0.; n];
                super::blocks(&mut sums, 1, TILE, |start, chunk| {
                    for (i, result) in chunk.iter_mut().enumerate() {
                        let a = (start + i) * TILE;
                        let b = (a + TILE).min(x.len());
                        *result = ArrayView1::from(&x[a..b]).dot(&ArrayView1::from(&y[a..b]));
                    }
                    Ok(())
                })
                .ok()?;
                sums.into_iter().sum::<$f>()
            } else {
                ArrayView1::from(x).dot(&ArrayView1::from(y))
            };
            Scalar::read_from_bytes(value.as_bytes()).ok()
        }};
    }
    match T::NAME {
        "F32" => dot!(f32),
        "F64" => dot!(f64),
        _ => None,
    }
}

/// For one output column preserve canonical order in each row. A matrix
/// product in ordered mode takes the original column-wise SIMD loop instead.
pub(crate) fn product<D: Domain, T: DType>(
    a: Matrix<'_, D, T>,
    b: Matrix<'_, D, T>,
    [rows, k, cols]: [usize; 3],
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if D::COUNT != 1 || rows == 0 || k == 0 || cols == 0 {
        return Ok(None);
    }
    let rt = Runtime::current()?;
    if cols > 1 && rt.bitwise_policy() {
        return Ok(None);
    }
    macro_rules! gemm {
        ($f:ty) => {{
            let (Some(x), Some(y)) = (a.typed::<$f>(rows, k), b.typed::<$f>(k, cols)) else {
                return Ok(None);
            };
            let mut out = buffer(rows * cols)?;
            out.resize(rows * cols, Scalar::zero());
            let dst = <[$f]>::mut_from_bytes(out.as_mut_slice().as_mut_bytes())
                .expect("matching component layout");
            if cols == 1
                && let (Some(x), Some(y)) = (x.as_slice(), y.as_slice())
            {
                // Independent rows may run in parallel without regrouping a dot.
                let grain = (super::GRAIN / k).max(1);
                super::blocks(dst, grain, k, |start, chunk| {
                    let input = &x[start * k..(start + chunk.len()) * k];
                    for (row, z) in input.chunks_exact(k).zip(chunk) {
                        *z = row.iter().zip(y).fold(0., |s, (&a, &b)| s + a * b);
                    }
                    Ok(())
                })?;
            } else {
                // Use a full-width strip per worker so each call amortizes
                // packing the right operand. ndarray itself is single threaded.
                let tiles = rt.cpu_threads().min((rows / 80).max(1));
                let h = rows.div_ceil(tiles);
                super::blocks(dst, h * cols, k, |start, chunk| {
                    let i = start / cols;
                    let count = chunk.len() / cols;
                    let mut z = ArrayViewMut2::from_shape((count, cols), chunk)
                        .expect("complete output rows");
                    let left = x.slice_axis(ndarray::Axis(0), ndarray::Slice::from(i..i + count));
                    general_mat_mul(1., &left, &y, 0., &mut z);
                    Ok(())
                })?;
            }
            Ok(Some(out))
        }};
    }
    match T::NAME {
        "F32" => gemm!(f32),
        "F64" => gemm!(f64),
        _ => Ok(None),
    }
}

/// A reduction over a leading set of contiguous dimensions leaves one
/// accumulator per trailing component. No coordinate table is required.
pub(crate) fn column_sum<D: Domain, T: DType>(
    data: &[Scalar<D, T>],
    cols: usize,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if !T::INFALLIBLE {
        return Ok(None);
    }
    let mut out = buffer(cols)?;
    out.resize(cols, Scalar::zero());
    let width = cols * D::COUNT;
    let rt = Runtime::current()?;
    macro_rules! sum {
        ($f:ty) => {{
            let x = <[$f]>::ref_from_bytes(data.as_bytes()).expect("native component array");
            let y =
                <[$f]>::mut_from_bytes(out.as_mut_slice().as_mut_bytes()).expect("native result");
            let accumulate = |values: &[$f], target: &mut [$f]| {
                if let [a, b, c] = target {
                    for &[u, v, w] in values.as_chunks::<3>().0 {
                        *a += u;
                        *b += v;
                        *c += w;
                    }
                } else {
                    for row in values.chunks_exact(width) {
                        for (t, &v) in target.iter_mut().zip(row) {
                            *t += v;
                        }
                    }
                }
            };
            let tile = (16384 / width).max(1) * width;
            let blocks = x.len().div_ceil(tile);
            if blocks > 1
                && rt.cpu_threads() > 1
                && !rt.bitwise_policy()
                && width <= 256
                && let Ok(_claim) = crate::memory::Claim::workspace::<$f>(blocks * width)
            {
                let mut scratch = vec![0.; blocks * width];
                super::blocks(&mut scratch, width, tile / width, |start, chunk| {
                    for (i, target) in chunk.chunks_exact_mut(width).enumerate() {
                        let first = (start / width + i) * tile;
                        accumulate(&x[first..(first + tile).min(x.len())], target);
                    }
                    Ok(())
                })?;
                accumulate(&scratch, y);
            } else {
                accumulate(x, y);
            }
        }};
    }
    match T::NAME {
        "F32" => sum!(f32),
        "F64" => sum!(f64),
        _ => return Ok(None),
    }
    Ok(Some(out))
}

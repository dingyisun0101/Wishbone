//! Native floating-point products. Checked views preserve row and column
//! strides when borrowing real or complex components for a library product.
use crate::{
    DType, Domain, Result, Runtime, Scalar, View,
    storage::{Buffer, buffer},
};
use faer_ext::IntoFaer;
use ndarray::{ArrayView1, ArrayView2, ShapeBuilder};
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
    fn transpose(self) -> Self {
        Self {
            data: self.data,
            strides: [self.strides[1], self.strides[0]],
        }
    }
    fn typed<F: bytemuck::Pod>(&self, r: usize, c: usize) -> Option<ArrayView2<'a, F>> {
        let data = bytemuck::try_cast_slice(self.data.as_bytes()).ok()?;
        let [rs, cs] = self.strides;
        ArrayView2::from_shape((r, c).strides((rs, cs)), data).ok()
    }
}

/// Dense component transforms have a short, fixed inner loop. Each
/// output group occupies exactly one vector in its final allocation.
fn small_apply<D: Domain, T: DType, const WIDTH: usize, const ROWS: usize>(
    vectors: &[Scalar<D, T>],
    matrices: &[Scalar<D, T>],
    shared: bool,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    macro_rules! typed {
        ($f:ty) => {{
            let inputs = <[$f]>::ref_from_bytes(vectors.as_bytes()).expect("native real data");
            let rows = <[$f]>::ref_from_bytes(matrices.as_bytes()).expect("native real matrix");
            let inputs = inputs.as_chunks::<WIDTH>().0;
            let rows = rows.as_chunks::<WIDTH>().0.as_chunks::<ROWS>().0;
            // Keep the shared coefficients visible to the optimizer across
            // consecutive vectors. An out-of-line call reloads every row.
            #[inline(always)]
            fn transform<D: Domain, T: DType, const WIDTH: usize, const ROWS: usize>(
                x: &[$f; WIDTH],
                a: &[[$f; WIDTH]; ROWS],
            ) -> [Scalar<D, T>; ROWS] {
                let output: [$f; ROWS] = std::array::from_fn(|r| {
                    let mut sum: $f = 0.;
                    for (&coefficient, &value) in a[r].iter().zip(x) {
                        sum += coefficient * value;
                    }
                    sum
                });
                <[Scalar<D, T>; ROWS]>::read_from_bytes(output.as_bytes())
                    .expect("matching vector layout")
            }
            if !super::parallel(vectors.len(), super::GRAIN, 1) {
                let mut out = buffer::<[Scalar<D, T>; ROWS]>(inputs.len())?;
                if shared {
                    let a = rows[0];
                    out.extend(inputs.iter().map(move |x| transform(x, &a)));
                } else {
                    out.extend(inputs.iter().zip(rows).map(|(x, a)| transform(x, a)));
                }
                return Ok(Some(out.into_flattened()));
            }
            super::groups::<_, ROWS>(inputs.len() * ROWS, false, |i| {
                transform(&inputs[i], &rows[if shared { 0 } else { i }])
            })
        }};
    }
    match T::NAME {
        "F32" => typed!(f32),
        "F64" => typed!(f64),
        _ => Ok(None),
    }
}

pub(crate) fn apply<D: Domain, T: DType>(
    vectors: &[Scalar<D, T>],
    matrices: &[Scalar<D, T>],
    shared: bool,
    [batch, rows, cols]: [usize; 3],
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if batch == 0 || rows == 0 || cols == 0 || !T::INFALLIBLE {
        return Ok(None);
    }
    if D::COUNT == 1 {
        match (rows, cols) {
            (2, 2) => return small_apply::<_, _, 2, 2>(vectors, matrices, shared),
            (3, 3) => return small_apply::<_, _, 3, 3>(vectors, matrices, shared),
            (4, 4) => return small_apply::<_, _, 4, 4>(vectors, matrices, shared),
            // One-row matrices represent a single dot product per member.
            (1, 2) => return small_apply::<_, _, 2, 1>(vectors, matrices, shared),
            (1, 3) => return small_apply::<_, _, 3, 1>(vectors, matrices, shared),
            (1, 4) => return small_apply::<_, _, 4, 1>(vectors, matrices, shared),
            _ => {}
        }
    }
    if !shared || Runtime::current()?.bitwise_policy() {
        return Ok(None);
    }
    product(
        Matrix::rows(vectors, cols),
        Matrix::rows(matrices, cols).transpose(),
        [batch, cols, rows],
    )
}

/// Evaluate each right-handed product once from its six inputs.
pub(crate) fn cross<D: Domain, T: DType>(
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if D::COUNT != 1 {
        return Ok(None);
    }
    macro_rules! typed {
        ($f:ty) => {{
            let x = <[$f]>::ref_from_bytes(x.as_bytes())
                .expect("native real data")
                .as_chunks::<3>()
                .0;
            let y = <[$f]>::ref_from_bytes(y.as_bytes())
                .expect("native real data")
                .as_chunks::<3>()
                .0;
            #[inline(always)]
            fn evaluate<D: Domain, T: DType>(a: &[$f; 3], b: &[$f; 3]) -> [Scalar<D, T>; 3] {
                let z = [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ];
                <[Scalar<D, T>; 3]>::read_from_bytes(z.as_bytes()).expect("matching vector layout")
            }
            if !super::parallel(3 * x.len(), super::GRAIN, 1) {
                let mut out = buffer::<[Scalar<D, T>; 3]>(x.len())?;
                out.extend(x.iter().zip(y).map(|(a, b)| evaluate(a, b)));
                return Ok(Some(out.into_flattened()));
            }
            super::groups::<_, 3>(x.len() * 3, false, |i| evaluate(&x[i], &y[i]))
        }};
    }
    match T::NAME {
        "F32" => typed!(f32),
        "F64" => typed!(f64),
        _ => Ok(None),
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

/// Use the application's pool unless the runtime allocated its own. A
/// competing serial request can hold one of the permits. In that case the
/// caller already owns one permit and runs the library sequentially.
fn library(rt: &Runtime, work: usize, mut compute: impl FnMut(faer::Par) + Send) -> Result<()> {
    let threads = rt.cpu_threads();
    let parallel = threads > 1 && work >= 1 << 19;
    if parallel {
        let mut run = || {
            compute(faer::Par::rayon(threads));
            Ok(())
        };
        let result = if let Some(pool) = &rt.workers {
            pool.parallel(run)
        } else {
            Some(run())
        };
        if let Some(done) = result {
            // The library owns its inner tasks. Only the calling worker is
            // visible to Wishbone, independent of the requested team size.
            crate::runtime::parallel_path(1, false, false);
            crate::runtime::used_faer();
            return done;
        }
    }
    compute(faer::Par::Seq);
    crate::runtime::used_faer();
    Ok(())
}

/// One contiguous real output column preserves the order of each dot. Other
/// bitwise products retain the original ordered contraction kernels.
pub(crate) fn product<D: Domain, T: DType>(
    a: Matrix<'_, D, T>,
    b: Matrix<'_, D, T>,
    [rows, k, cols]: [usize; 3],
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if rows == 0 || k == 0 || cols == 0 {
        return Ok(None);
    }
    let rt = Runtime::current()?;
    if (D::COUNT != 1 || cols > 1) && rt.bitwise_policy() {
        return Ok(None);
    }
    macro_rules! gemm {
        ($f:ty,$one:expr) => {{
            let (Some(x), Some(y)) = (a.typed::<$f>(rows, k), b.typed::<$f>(k, cols)) else {
                return Ok(None);
            };
            let mut out = buffer(rows * cols)?;
            out.resize(rows * cols, Scalar::zero());
            let dst: &mut [$f] = bytemuck::try_cast_slice_mut(out.as_mut_slice().as_mut_bytes())
                .expect("matching component layout");
            if D::COUNT == 1
                && cols == 1
                && let (Some(x), Some(y)) = (x.as_slice(), y.as_slice())
            {
                let grain = (super::GRAIN / k).max(1);
                super::blocks(dst, grain, k, |start, chunk| {
                    let input = &x[start * k..(start + chunk.len()) * k];
                    for (row, z) in input.chunks_exact(k).zip(chunk) {
                        *z = row
                            .iter()
                            .zip(y)
                            .fold(<$f>::default(), |s, (&a, &b)| s + a * b);
                    }
                    Ok(())
                })?;
            } else if rt.bitwise_policy() {
                return Ok(None);
            } else {
                let (left, right) = (x.into_faer(), y.into_faer());
                library(rt, (rows * cols).saturating_mul(k), |par| {
                    let target = faer::MatMut::from_row_major_slice_mut(dst, rows, cols);
                    faer::linalg::matmul::matmul(
                        target,
                        faer::Accum::Replace,
                        left,
                        right,
                        $one,
                        par,
                    );
                })?;
            }
            Ok(Some(out))
        }};
    }
    match (T::NAME, D::COUNT) {
        ("F32", 1) => gemm!(f32, 1.),
        ("F64", 1) => gemm!(f64, 1.),
        ("F32", 2) => gemm!(faer::c32, faer::c32::new(1., 0.)),
        ("F64", 2) => gemm!(faer::c64, faer::c64::new(1., 0.)),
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

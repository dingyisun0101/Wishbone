//! Native floating-point products. Checked views preserve row and column
//! strides when borrowing real or complex components for a library product.
use crate::{
    DType, Domain, Result, Runtime, Scalar, View,
    memory::Allocation,
    storage::{Buffer, buffer},
};
use faer_ext::IntoFaer;
use ndarray::{ArrayView2, ShapeBuilder};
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

/// Update independent matrix columns with separately rounded terms.
/// Consecutive calls process the contraction axis in its declared order.
pub(crate) fn add_scaled<D: Domain, T: DType>(
    row: &mut [Scalar<D, T>],
    factor: Scalar<D, T>,
    right: &[Scalar<D, T>],
) -> Result<bool> {
    use crate::dtype::Op;
    let done = T::vector(row, right, Op::Add, Some(factor));
    for j in done..row.len() {
        row[j] = row[j].binary(Op::Add, factor.binary(Op::Multiply, right[j])?)?;
    }
    Ok(done != 0)
}

/// Dense component transforms have a short, fixed inner loop. Each
/// output group occupies exactly one vector in its final allocation.
fn small_apply<D: Domain, T: DType, const WIDTH: usize, const ROWS: usize>(
    vectors: &[Scalar<D, T>],
    matrices: &[Scalar<D, T>],
    shared: bool,
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    macro_rules! typed {
        ($f:ty) => {{
            let inputs = bytemuck::cast_slice::<u8, $f>(vectors.as_bytes());
            let rows = bytemuck::cast_slice::<u8, $f>(matrices.as_bytes());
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
                    let mut sum: $f = Default::default();
                    for (&coefficient, &value) in a[r].iter().zip(x) {
                        sum += coefficient * value;
                    }
                    sum
                });
                <[Scalar<D, T>; ROWS]>::read_from_bytes(bytemuck::cast_slice(&output))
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
                return Allocation::from_vec(out.into_flattened()).map(Some);
            }
            super::groups::<_, ROWS>(inputs.len() * ROWS, false, |i| {
                transform(&inputs[i], &rows[if shared { 0 } else { i }])
            })?
            .map(Allocation::from_vec)
            .transpose()
        }};
    }
    match (T::NAME, D::COUNT) {
        ("F32", 1) => typed!(f32),
        ("F64", 1) => typed!(f64),
        ("F32", 2) => typed!(faer::c32),
        ("F64", 2) => typed!(faer::c64),
        _ => Ok(None),
    }
}

pub(crate) fn apply<D: Domain, T: DType>(
    vectors: &[Scalar<D, T>],
    matrices: &[Scalar<D, T>],
    shared: bool,
    [batch, rows, cols]: [usize; 3],
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    if batch == 0 || rows == 0 || cols == 0 || !T::NATIVE_FLOAT {
        return Ok(None);
    }
    if D::COUNT == 1 || !shared {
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
    if !shared {
        return super::batch::product(matrices, vectors, [batch, rows, cols, 1], |p| p);
    }
    if Runtime::active()?.bitwise_policy() {
        return Ok(None);
    }
    product(
        Matrix::rows(vectors, cols),
        Matrix::rows(matrices, cols).transpose(),
        [batch, cols, rows],
    )?
    .map(Allocation::from_vec)
    .transpose()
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

/// Use the application's pool unless the runtime allocated its own. A
/// competing serial request can hold one of the permits. In that case the
/// caller already owns one permit and runs the library sequentially.
pub(super) fn library(
    rt: &Runtime,
    work: usize,
    mut compute: impl FnMut(faer::Par) -> Result<()> + Send,
) -> Result<()> {
    let threads = rt.cpu_threads();
    let parallel = threads > 1 && work >= 1 << 19;
    if parallel {
        // A caller outside the runtime pool resumes between submissions.
        // Leave room for this handoff on wide teams doing short products.
        let lanes = if rt.workers.as_ref().is_some_and(|pool| pool.saturates_host)
            && threads >= 8
            && work < 1 << 27
        {
            threads - 1
        } else {
            threads
        };
        let mut run = || compute(faer::Par::rayon(lanes));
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
    compute(faer::Par::Seq)?;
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
    let rt = Runtime::active()?;
    if (D::COUNT != 1 || cols > 1) && rt.bitwise_policy() {
        return Ok(None);
    }
    macro_rules! gemm {
        ($f:ty,$one:expr) => {{
            let (Some(x), Some(y)) = (a.typed::<$f>(rows, k), b.typed::<$f>(k, cols)) else {
                return Ok(None);
            };
            let mut out = Vec::new();
            // Initialize a large destination on the same team that fills
            // it. Keep only the validated views across a pool handoff.
            let initialize = |out: &mut Vec<Scalar<D, T>>| -> Result<()> {
                *out = buffer(rows * cols)?;
                out.resize(rows * cols, Scalar::zero());
                Ok(())
            };
            fn components<D: Domain, T: DType>(values: &mut [Scalar<D, T>]) -> &mut [$f] {
                bytemuck::try_cast_slice_mut(values.as_mut_bytes())
                    .expect("matching component layout")
            }
            if D::COUNT == 1
                && cols == 1
                && let (Some(x), Some(y)) = (x.as_slice(), y.as_slice())
            {
                // Give LLVM constant bounds for common small vector and
                // tensor rows. Preserve the term order in every lane. The
                // indexed collector writes directly into the final buffer.
                let cost = k.div_ceil(2);
                let parallel = super::parallel(rows, (super::GRAIN / cost).max(1), cost);
                let dot = |row: &[$f]| {
                    let dot = row
                        .iter()
                        .zip(y)
                        .fold(<$f>::default(), |s, (&a, &b)| s + a * b);
                    Scalar::<D, T>::read_from_bytes(bytemuck::bytes_of(&dot))
                        .expect("matching native real component")
                };
                macro_rules! column {
                    ($width:literal) => {{
                        let rows = x.as_chunks::<$width>().0;
                        let coefficients: &[$f; $width] =
                            y.try_into().expect("validated row width");
                        let dot = |row: &[$f; $width]| {
                            let sum = row
                                .iter()
                                .zip(coefficients)
                                .fold(<$f>::default(), |s, (&a, &b)| s + a * b);
                            Scalar::<D, T>::read_from_bytes(bytemuck::bytes_of(&sum))
                                .expect("matching native real component")
                        };
                        if !parallel {
                            let mut out = buffer(rows.len())?;
                            out.extend(rows.iter().map(dot));
                            return Ok(Some(out));
                        }
                        super::groups_with_cost(rows.len(), false, cost, |i| [dot(&rows[i])])
                    }};
                }
                return match k {
                    2 => column!(2),
                    3 => column!(3),
                    4 => column!(4),
                    8 => column!(8),
                    9 => column!(9),
                    12 => column!(12),
                    16 => column!(16),
                    _ if !parallel => {
                        let mut out = buffer(rows)?;
                        out.extend(x.chunks_exact(k).map(dot));
                        Ok(Some(out))
                    }
                    _ => super::groups_with_cost(rows, false, cost, |i| [dot(&x[i * k..][..k])]),
                };
            } else if rt.bitwise_policy() {
                return Ok(None);
            } else {
                let (left, right) = (x.into_faer(), y.into_faer());
                library(&rt, (rows * cols).saturating_mul(k), |par| {
                    initialize(&mut out)?;
                    let target =
                        faer::MatMut::from_row_major_slice_mut(components(&mut out), rows, cols);
                    faer::linalg::matmul::matmul(
                        target,
                        faer::Accum::Replace,
                        left,
                        right,
                        $one,
                        par,
                    );
                    Ok(())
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

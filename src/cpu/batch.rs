//! Paired native matrix products. The family layer supplies the right
//! member index, including for shared or reordered membership axes.
use crate::{DType, Domain, Result, Runtime, Scalar, memory::Allocation};
use rayon::prelude::*;
use zerocopy::{FromBytes, IntoBytes};

/// One small transform per result group. Fixed loop bounds avoid starting
/// a library kernel for every two-, three- or four-dimensional member.
fn small<D: Domain, T: DType, F, const N: usize, const NN: usize>(
    a: &[F],
    b: &[F],
    member: &(impl Fn(usize) -> usize + Sync),
) -> Result<Option<Vec<Scalar<D, T>>>>
where
    F: bytemuck::Pod + Default + std::ops::Add<Output = F> + std::ops::Mul<Output = F> + Sync,
{
    let left = a.as_chunks::<NN>().0;
    let right = b.as_chunks::<NN>().0;
    super::groups::<_, NN>(a.len(), false, |p| {
        let x = &left[p];
        let y = &right[member(p)];
        let mut z = [F::default(); NN];
        for i in 0..N {
            for k in 0..N {
                for j in 0..N {
                    z[i * N + j] = z[i * N + j] + x[i * N + k] * y[k * N + j];
                }
            }
        }
        <[Scalar<D, T>; NN]>::read_from_bytes(bytemuck::cast_slice(&z)).expect("native matrix")
    })
}

// For a short row or a fixed-order dot product the whole input fits
// in consecutive slices. Keep term order even across worker boundaries.
fn dots<D: Domain, T: DType, F>(
    a: &[F],
    b: &[F],
    rows: usize,
    width: usize,
    member: &(impl Fn(usize) -> usize + Sync),
) -> Result<Option<Vec<Scalar<D, T>>>>
where
    F: bytemuck::Pod + Default + std::ops::Add<Output = F> + std::ops::Mul<Output = F> + Sync,
{
    let count = a.len() / width;
    super::groups_with_cost::<_, 1>(count, false, width, |i| {
        let begin = member(i / rows) * width;
        let x = &a[i * width..][..width];
        let y = &b[begin..][..width];
        let mut sum = F::default();
        for (&u, &v) in x.iter().zip(y) {
            sum = sum + u * v;
        }
        [Scalar::read_from_bytes(bytemuck::bytes_of(&sum)).expect("native scalar")]
    })
}

/// Reserve the family result once. Library kernels replace every entry,
/// so they may reuse an idle allocation without clearing it first.
pub(crate) fn product<D: Domain, T: DType>(
    left: &[Scalar<D, T>],
    right: &[Scalar<D, T>],
    [count, rows, k, cols]: [usize; 4],
    member: impl Fn(usize) -> usize + Sync,
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    if !T::NATIVE_FLOAT || count == 0 || rows == 0 || cols == 0 || k == 0 {
        return Ok(None);
    }
    let len = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(count))
        .ok_or_else(|| crate::Error::capacity("matrix_multiplication"))?;
    let rt = Runtime::active()?;
    macro_rules! multiply {
        ($f:ty,$one:expr) => {{
            let a = bytemuck::cast_slice::<u8, $f>(left.as_bytes());
            let b = bytemuck::cast_slice::<u8, $f>(right.as_bytes());
            if cols == 1 && (k <= 12 || rt.bitwise_policy()) {
                return dots(a, b, rows, k, &member)?
                    .map(Allocation::from_vec)
                    .transpose();
            }
            if rows == cols && cols == k && (2..=4).contains(&k) {
                let result = match k {
                    2 => small::<D, T, $f, 2, 4>(a, b, &member),
                    3 => small::<D, T, $f, 3, 9>(a, b, &member),
                    _ => small::<D, T, $f, 4, 16>(a, b, &member),
                }?;
                return result.map(Allocation::from_vec).transpose();
            }
            let mut out = Allocation::<Scalar<D, T>>::reusable(len)?;
            if rt.bitwise_policy() {
                // The ordered path accumulates from zero. A recycled
                // allocation may contain any valid values, including NaN.
                out.fill(Scalar::zero());
                let grain = cols * (super::GRAIN / cols / k).max(1);
                super::blocks(&mut out, grain, k, |start, chunk| {
                    let mut vectorized = false;
                    for (r, row) in chunk.chunks_exact_mut(cols).enumerate() {
                        let i = start / cols + r;
                        let offset = member(i / rows) * k * cols;
                        for j in 0..k {
                            let base = offset + j * cols;
                            vectorized |= super::products::add_scaled(
                                row,
                                left[i * k + j],
                                &right[base..base + cols],
                            )?;
                        }
                    }
                    if vectorized {
                        crate::runtime::used_simd();
                    }
                    Ok(())
                })?;
            } else {
                let shape = rows * cols;
                let compute = |p: usize, z: &mut [$f], par| {
                    let start = p * rows * k;
                    let other = member(p) * k * cols;
                    faer::linalg::matmul::matmul(
                        faer::MatMut::from_row_major_slice_mut(z, rows, cols),
                        faer::Accum::Replace,
                        faer::MatRef::from_row_major_slice(&a[start..start + rows * k], rows, k),
                        faer::MatRef::from_row_major_slice(&b[other..other + k * cols], k, cols),
                        $one,
                        par,
                    );
                };
                let dest = bytemuck::cast_slice_mut::<u8, $f>(out.as_mut_bytes());
                super::products::library(&rt, len.saturating_mul(k), |par| {
                    // Splitting a small matrix across workers would require
                    // a fresh team handoff for every member.
                    let separate = count >= rt.cpu_threads()
                        || (count > 1 && shape.saturating_mul(k) <= 1 << 21);
                    if separate && !matches!(par, faer::Par::Seq) {
                        dest.par_chunks_exact_mut(shape)
                            .enumerate()
                            .for_each(|(p, z)| compute(p, z, faer::Par::Seq));
                    } else {
                        for (p, z) in dest.chunks_exact_mut(shape).enumerate() {
                            compute(p, z, par);
                        }
                    }
                    Ok(())
                })?;
            }
            Ok(Some(out))
        }};
    }
    match (T::NAME, D::COUNT) {
        ("F32", 1) => multiply!(f32, 1.),
        ("F64", 1) => multiply!(f64, 1.),
        ("F32", 2) => multiply!(faer::c32, faer::c32::new(1., 0.)),
        ("F64", 2) => multiply!(faer::c64, faer::c64::new(1., 0.)),
        _ => Ok(None),
    }
}

//! The Rust reference owns plain row-major arrays. ndarray uses its normal
//! views and dot products. Every backend returns the complete numerical output.
use crate::runner::*;
use ndarray::{Array1, Array2, Array3, s};
use wishbone::{
    Result,
    prelude::*,
    serialization::*,
    storage::{Exceptions, Layout},
};

/// In-place F32 addition with independent lanes and an uneven final block.
pub fn add(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let input = |i| [-2_f32, -1., 0., 1., 2.][key(i)];
    // All partial sums fit the consecutive integer range of binary32.
    let expected = |step: usize| (0..n).map(move |i| input(i) + (step as f32) * input(n - 1 - i));
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || {
                Ok((
                    (0..n).map(input).collect::<Vec<_>>(),
                    (0..n).rev().map(input).collect::<Vec<_>>(),
                ))
            },
            |(x, y)| {
                for (a, b) in x.iter_mut().zip(y) {
                    *a += *b;
                }
                Ok(())
            },
            |(x, _), (), step| {
                assert!(x.iter().copied().eq(expected(step)));
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || {
                Ok((
                    Array1::from_iter((0..n).map(input)),
                    Array1::from_iter((0..n).rev().map(input)),
                ))
            },
            |(x, y)| {
                *x += &*y;
                Ok(())
            },
            |(x, _), (), step| {
                assert!(x.iter().copied().eq(expected(step)));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                let table = [
                    scalar!(Real, F32, -2.0)?,
                    scalar!(Real, F32, -1.0)?,
                    scalar!(Real, F32, 0.0)?,
                    scalar!(Real, F32, 1.0)?,
                    scalar!(Real, F32, 2.0)?,
                ];
                let values = |i| table[key(i)];
                let x = Vector::new(axis(n)?, Values((0..n).map(values).collect::<Vec<_>>()))?;
                let y = Vector::new(
                    axis(n)?,
                    Values((0..n).rev().map(values).collect::<Vec<_>>()),
                )?;
                let id = x.describe().storage.id;
                Ok((x, y, id))
            },
            |(x, y, _)| {
                (&mut *x)
                    .result_in(SAME_OBJ)
                    .componentwise_addition(y, Pairing::ALIGNED)?
                    .finish();
                Ok(())
            },
            |(x, _, id), (), step| {
                assert_eq!(x.describe().storage.id, *id);
                // The checkpoint borrows the dense payload. Inspect all values
                // without a second vector or one runtime call per entry.
                let parts = Dataset::new([("x", x)], Metadata::new())?
                    .serialize(Purpose::CHECKPOINT)?
                    .parts();
                let bytes = parts.regions["x"].bytes();
                let (words, tail) = bytes.as_chunks::<4>();
                assert!(tail.is_empty());
                assert!(
                    words
                        .iter()
                        .copied()
                        .map(f32::from_ne_bytes)
                        .eq(expected(step))
                );
                Ok(())
            },
        ),
    }
}

/// Isolate the fresh displacement allocation in the particle workload.
pub fn scale(t: &Trial) -> Result<()> {
    let n = 3 * t.extent([5, 16_387, 262_147]);
    let expected: Vec<_> = (0..n).map(|i| 0.5 * value(i)).collect();
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok((native(n), 0.5)),
            |(x, k)| Ok(x.iter().map(|a| *a * *k).collect::<Vec<_>>()),
            |_, y, _| {
                assert_eq!(y, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok((Array1::from(native(n)), 0.5)),
            |(x, k)| Ok(&*x * *k),
            |_, y, _| {
                assert_eq!(y.as_slice().unwrap(), expected);
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                Ok((
                    Tensor::new([axis(n)?], Values(numbers(n)?))?,
                    scalar!(Real, F64, 0.5)?,
                ))
            },
            |(x, k)| Ok((&*x).result_in(NEW_OBJ).scalar_multiplication(k)?.finish()),
            |_, y, _| {
                verify(y, &expected);
                Ok(())
            },
        ),
    }
}

/// All terms and partial sums are exactly representable in binary64.
pub fn sum(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let expected = (0..n).map(value).sum::<f64>();
    let check = |out| {
        assert_eq!(out, expected);
        Ok(())
    };
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok(native(n)),
            |x| Ok(x.iter().copied().sum()),
            |_, out, _| check(out),
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok(Array1::from(native(n))),
            |x| Ok(x.sum()),
            |_, out, _| check(out),
        ),
        Backend::Wishbone => t.run(
            &[n],
            || Tensor::new([axis(n)?], Values(numbers(n)?)),
            |x| {
                Ok((&*x)
                    .result_in(NEW_OBJ)
                    .reduce::<Scalar<Real, F64>>(Reduction::SUM, [1])?
                    .finish())
            },
            |_, out, _| check(real(out)),
        ),
    }
}

/// Extrema include ties. Two reciprocal powers of two and signed units
/// keep the product exact and finite under any reduction tree.
pub fn reduce(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let values = if t.case == Case::Product {
        (0..n)
            .map(|i| {
                if i == 1 {
                    2.0
                } else if i == n - 1 {
                    0.5
                } else if key(i) < 2 {
                    -1.0
                } else {
                    1.0
                }
            })
            .collect::<Vec<_>>()
    } else {
        native(n)
    };
    let (op, exact) = match t.case {
        Case::Min => (
            Reduction::MINIMUM,
            *values.iter().min_by(|x, y| x.total_cmp(y)).unwrap(),
        ),
        Case::Max => (
            Reduction::MAXIMUM,
            *values.iter().max_by(|x, y| x.total_cmp(y)).unwrap(),
        ),
        Case::Product => (
            Reduction::PRODUCT,
            if values.iter().filter(|x| **x < 0.0).count() % 2 == 1 {
                -1.
            } else {
                1.
            },
        ),
        _ => unreachable!(),
    };
    let check = |x: f64| {
        assert_eq!(x.to_bits(), exact.to_bits());
        Ok(())
    };
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok(values.clone()),
            |x| {
                Ok(match op {
                    Reduction::MINIMUM => x.iter().copied().reduce(f64::min).unwrap(),
                    Reduction::MAXIMUM => x.iter().copied().reduce(f64::max).unwrap(),
                    _ => x.iter().product(),
                })
            },
            |_, x, _| check(x),
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok(Array1::from(values.clone())),
            |x| {
                Ok(match op {
                    Reduction::MINIMUM => x.fold(f64::INFINITY, |x, &y| x.min(y)),
                    Reduction::MAXIMUM => x.fold(f64::NEG_INFINITY, |x, &y| x.max(y)),
                    _ => x.product(),
                })
            },
            |_, x, _| check(x),
        ),
        Backend::Wishbone => {
            let mut entries = numbers(n)?;
            if t.case == Case::Product {
                let unit = scalar!(Real, F64, 1.0)?;
                let negative = scalar!(Real, F64, -1.0)?;
                for (out, value) in entries.iter_mut().zip(&values) {
                    *out = if *value < 0. { negative } else { unit };
                }
                entries[1] = scalar!(Real, F64, 2.0)?;
                entries[n - 1] = scalar!(Real, F64, 0.5)?;
            }
            t.run(
                &[n],
                || Tensor::new([axis(n)?], Values(entries.clone())),
                |x| {
                    Ok((&*x)
                        .result_in(NEW_OBJ)
                        .reduce::<Scalar<Real, F64>>(op, [1])?
                        .finish())
                },
                |_, x, _| check(real(x)),
            )
        }
    }
}

/// Bounded integer inputs give an exact sum of squares for the oracle.
/// sqrt(dot) is a useful speed reference only for this bounded workload.
pub fn norm(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let length = (0..n).map(|i| value(i).powi(2)).sum::<f64>().sqrt();
    #[cfg(feature = "cuda")]
    if matches!(
        t.profile,
        Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
    ) {
        return library(t, &[n], [1, n, 1], 1, || (native(n), Vec::new()), &[length]);
    }
    let normalize = t.case == Case::Normalize;
    let check = |x: f64, target: f64| {
        let tolerance = 32. * (n as f64).sqrt() * f64::EPSILON * target.abs();
        assert!((x - target).abs() <= tolerance, "{x} differs from {target}");
    };
    let verify = |values: &[f64]| {
        assert_eq!(values.len(), n);
        for (i, &x) in values.iter().enumerate() {
            check(x, value(i) / length);
        }
    };
    if matches!(t.profile, Profile::Faer) || t.backend == Backend::Rust {
        let size = |x: &[f64]| {
            if matches!(t.profile, Profile::Faer) {
                faer::ColRef::from_slice(x).norm_l2()
            } else {
                x.iter().map(|x| x * x).sum::<f64>().sqrt()
            }
        };
        if normalize {
            return t.run(
                &[n],
                || Ok(native(n)),
                |x| {
                    let d = size(x);
                    Ok(x.iter().map(|v| v / d).collect::<Vec<_>>())
                },
                |_, y, _| {
                    verify(&y);
                    Ok(())
                },
            );
        }
        return t.run(
            &[n],
            || Ok(native(n)),
            |x| Ok(size(x)),
            |_, v, _| {
                check(v, length);
                Ok(())
            },
        );
    }
    if t.backend == Backend::Ndarray {
        let init = || Ok(Array1::from(native(n)));
        if normalize {
            return t.run(
                &[n],
                init,
                |x| Ok(&*x / x.dot(&*x).sqrt()),
                |_, y, _| {
                    verify(y.as_slice().unwrap());
                    Ok(())
                },
            );
        }
        return t.run(
            &[n],
            init,
            |x| Ok(x.dot(&*x).sqrt()),
            |_, v, _| {
                check(v, length);
                Ok(())
            },
        );
    }
    let init = || Vector::new(axis(n)?, Values(numbers(n)?));
    if normalize {
        t.run(
            &[n],
            init,
            |x| Ok((&*x).result_in(NEW_OBJ).euclidean_normalization()?.finish()),
            |_, y, _| {
                let (storage, _) = y.into_tensor().into_storage();
                assert_eq!(storage.describe().length, n);
                for (i, v) in storage.iter().enumerate() {
                    check(real(v), value(i) / length);
                }
                Ok(())
            },
        )
    } else {
        t.run(
            &[n],
            init,
            |x| Ok((&*x).result_in(NEW_OBJ).euclidean_norm()?.finish()),
            |_, v, _| {
                check(real(v), length);
                Ok(())
            },
        )
    }
}

/// A paired vector product per member. Reversing the second input
/// avoids making every cross product zero. All outputs are checked.
pub fn member_products<const W: usize>(t: &Trial) -> Result<()> {
    let n = t.extent([5, 16_387, 262_147]);
    let shape = [n, 3];
    let expected: Vec<f64> = (0..n * W)
        .map(|i| {
            let k = i / W * 3;
            let term = |j: usize, l: usize| value(k + j) * value(n * 3 - 1 - k - l);
            if W == 1 {
                (0..3).map(|j| term(j, j)).sum()
            } else {
                let (j, l) = ((i + 1) % 3, (i + 2) % 3);
                term(j, l) - term(l, j)
            }
        })
        .collect();
    let data = || {
        (
            native(n * 3),
            native(n * 3).into_iter().rev().collect::<Vec<_>>(),
        )
    };
    let cross = |a: &[f64], b: &[f64]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok(data()),
            |(x, y)| {
                let pairs = x.as_chunks::<3>().0.iter().zip(y.as_chunks::<3>().0);
                if W == 1 {
                    Ok(pairs
                        .map(|(a, b)| a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
                        .collect::<Vec<_>>())
                } else {
                    Ok(pairs
                        .map(|(a, b)| cross(a, b))
                        .collect::<Vec<_>>()
                        .into_flattened())
                }
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || {
                let (x, y) = data();
                let matrix = |v| Array2::from_shape_vec((n, 3), v).unwrap();
                Ok((matrix(x), matrix(y)))
            },
            |(x, y)| {
                let rows = ndarray::Zip::from(x.rows()).and(y.rows());
                if W == 1 {
                    Ok(rows
                        .map_collect(|a, b| a.dot(&b))
                        .into_raw_vec_and_offset()
                        .0)
                } else {
                    Ok(rows
                        .map_collect(|a, b| cross(a.as_slice().unwrap(), b.as_slice().unwrap()))
                        .into_raw_vec_and_offset()
                        .0
                        .into_flattened())
                }
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Wishbone => {
            let init = || {
                let make = |data: Vec<Number>| {
                    Family::<Vector<Real, F64>>::new(axis(n)?, axis(3)?, Values(data))
                };
                let mut y = numbers(n * 3)?;
                y.reverse();
                Ok((make(numbers(n * 3)?)?, make(y)?))
            };
            if W == 1 {
                t.run(
                    &shape,
                    init,
                    |(x, y)| {
                        Ok((&*x)
                            .result_in(NEW_OBJ)
                            .inner_product::<_, 1>(y, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
                            .finish())
                    },
                    |_, out, _| {
                        verify(out.into_tensor(), &expected);
                        Ok(())
                    },
                )
            } else {
                t.run(
                    &shape,
                    init,
                    |(x, y)| {
                        Ok((&*x)
                            .result_in(NEW_OBJ)
                            .cross_product(y, Pairing::ALIGNED)?
                            .finish())
                    },
                    |_, out, _| {
                        verify(out.into_tensor(), &expected);
                        Ok(())
                    },
                )
            }
        }
    }
}

/// Real dot product including a non-vector-width tail.
pub fn dot(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let expected = (0..n).map(|i| value(i) * value(n - 1 - i)).sum::<f64>();
    #[cfg(feature = "cuda")]
    if matches!(
        t.profile,
        Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
    ) {
        return library(
            t,
            &[n],
            [1, n, 1],
            1,
            || (native(n), native(n).into_iter().rev().collect()),
            &[expected],
        );
    }
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok((native(n), native(n).into_iter().rev().collect::<Vec<_>>())),
            |(x, y)| Ok(x.iter().zip(y).map(|(a, b)| a * *b).sum::<f64>()),
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || {
                Ok((
                    Array1::from(native(n)),
                    Array1::from_iter(native(n).into_iter().rev()),
                ))
            },
            |(x, y)| Ok(x.dot(y)),
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                Ok((
                    Vector::new(axis(n)?, Values(numbers(n)?))?,
                    Vector::new(
                        axis(n)?,
                        Values(numbers(n)?.into_iter().rev().collect::<Vec<_>>()),
                    )?,
                ))
            },
            |(x, y)| {
                Ok((&*x)
                    .result_in(NEW_OBJ)
                    .inner_product(y, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
                    .finish())
            },
            |_, out, _| {
                assert_eq!(real(out), expected);
                Ok(())
            },
        ),
    }
}

/// The strided case reads every second column without prepacking the inputs.
pub fn multiply(t: &Trial) -> Result<()> {
    let family = t.case == Case::Family;
    let m = if family {
        t.extent([5, 16_387, 262_147])
    } else {
        t.extent([5, 128, 384])
    };
    let (k, n) = if family { (3, 3) } else { (m + 1, m + 3) };
    let stride: usize = if t.case == Case::Strided { 2 } else { 1 };
    let shape = [m, k, n, stride];
    let expected: Vec<f64> = (0..m * n)
        .map(|p| {
            (0..k)
                .map(|i| value((p / n * k + i) * stride) * value((i * n + p % n) * stride))
                .sum()
        })
        .collect();
    if matches!(t.profile, Profile::Faer) {
        use faer_ext::IntoFaer;
        let workers = rayon::current_num_threads();
        let par = if workers > 1 {
            faer::Par::rayon(workers)
        } else {
            faer::Par::Seq
        };
        return t.run(
            &shape,
            || {
                Ok((
                    Array2::from_shape_vec((m, k * stride), native(m * k * stride)).unwrap(),
                    Array2::from_shape_vec((k, n * stride), native(k * n * stride)).unwrap(),
                ))
            },
            |(a, b)| {
                let s = isize::try_from(stride).unwrap();
                let mut out = vec![0.; m * n];
                faer::linalg::matmul::matmul(
                    faer::MatMut::from_row_major_slice_mut(&mut out, m, n),
                    faer::Accum::Replace,
                    a.slice(s![..,..;s]).into_faer(),
                    b.slice(s![..,..;s]).into_faer(),
                    1.,
                    par,
                );
                Ok(out)
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        );
    }
    #[cfg(feature = "cuda")]
    if matches!(
        t.profile,
        Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
    ) {
        return library(
            t,
            &shape,
            [m, k, n],
            stride,
            || (native(m * k * stride), native(k * n * stride)),
            &expected,
        );
    }
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok((native(m * k * stride), native(k * n * stride))),
            |(a, b)| {
                let mut c = vec![0.0; m * n];
                if family {
                    let table: &[f64; 9] = b.as_slice().try_into().unwrap();
                    for (x, z) in a.as_chunks::<3>().0.iter().zip(c.as_chunks_mut::<3>().0) {
                        for j in 0..3 {
                            z[j] = x[0] * table[j] + x[1] * table[3 + j] + x[2] * table[6 + j];
                        }
                    }
                    return Ok(c);
                }
                for i in 0..m {
                    for p in 0..k {
                        let x = a[(i * k + p) * stride];
                        for j in 0..n {
                            c[i * n + j] += x * b[(p * n + j) * stride];
                        }
                    }
                }
                Ok(c)
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || {
                Ok((
                    Array2::from_shape_vec((m, k * stride), native(m * k * stride)).unwrap(),
                    Array2::from_shape_vec((k, n * stride), native(k * n * stride)).unwrap(),
                ))
            },
            |(a, b)| {
                let s = isize::try_from(stride).unwrap();
                Ok(a.slice(s![..,..;s]).dot(&b.slice(s![..,..;s])))
            },
            |_, out, _| {
                assert!(out.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone if family => t.run(
            &shape,
            || {
                // A family stores vectors as rows. Applying a shared matrix
                // to each column vector corresponds to right-multiplication
                // by its transpose in each of the array references.
                let v: Family<Vector<Real, F64>> =
                    Family::new(axis(m)?, axis(k)?, Values(numbers(m * k)?))?;
                let data = numbers(k * n)?;
                let rows: Vec<_> = (0..n * k).map(|i| data[(i % k) * n + i / k]).collect();
                let matrix = Matrix::new(axis(n)?, axis(k)?, Values(rows), Property::GENERAL)?;
                Ok((v, matrix))
            },
            |(v, mat)| {
                Ok((&*v)
                    .result_in(NEW_OBJ)
                    .matrix_vector_product(mat, Pairing::ALIGNED)?
                    .finish())
            },
            |_, out, _| {
                verify(out.into_tensor(), &expected);
                Ok(())
            },
        ),
        Backend::Wishbone => {
            let matrix = |rows, cols| {
                Matrix::new(
                    axis(rows)?,
                    axis(cols * stride)?,
                    Values(numbers(rows * cols * stride)?),
                    Property::GENERAL,
                )
            };
            t.run(
                &shape,
                || Ok((matrix(m, k)?, matrix(k, n)?)),
                |(a, b)| {
                    if stride == 1 {
                        return Ok((&*a)
                            .result_in(NEW_OBJ)
                            .matrix_multiplication(b, Pairing::ALIGNED)?
                            .finish());
                    }
                    let columns =
                        |len| Selection([AxisSelection::ALL, AxisSelection::range(1, len * 2, 2)]);
                    let left = a.as_tensor();
                    let right = b.as_tensor();
                    let x = Matrix::borrow(
                        left.borrow_slice::<View<'_, _, _, 2>>(columns(k), Access::READ)?,
                        [Role::ROW, Role::COLUMN],
                        Property::GENERAL,
                    )?;
                    let y = Matrix::borrow(
                        right.borrow_slice::<View<'_, _, _, 2>>(columns(n), Access::READ)?,
                        [Role::ROW, Role::COLUMN],
                        Property::GENERAL,
                    )?;
                    Ok((&x)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(&y, Pairing::ALIGNED)?
                        .finish())
                },
                |_, out, _| {
                    verify(out.into_tensor(), &expected);
                    Ok(())
                },
            )
        }
    }
}

/// An operator with two stored coefficients per row. Return both orientations
/// in each step. The direct loop also traverses the same list of exceptions.
pub fn sparse(t: &Trial) -> Result<()> {
    let n = t.extent([11, 4096, 65_537]);
    let expected: Vec<_> = (0..n).map(|i| 2. * value(i) - value((i + 1) % n)).collect();
    let dual: Vec<_> = (0..n)
        .map(|i| 2. * value(i) - value((i + n - 1) % n))
        .collect();
    let shape = [n, n, 2 * n];
    match t.profile {
        Profile::RustStencil => return crate::operators::stencil(t, &shape, &expected, &dual),
        Profile::RustCsr => return crate::operators::csr(t, &shape, &expected, &dual),
        Profile::Faer => return crate::operators::library(t, &shape, &expected, &dual),
        #[cfg(feature = "cuda")]
        Profile::CuSparse | Profile::CuSparsePinned => {
            return crate::operators::cuda(t, &shape, &expected, &dual);
        }
        _ => {}
    }
    let positions = |i| (i * n + i, i * n + (i + 1) % n);
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || {
                let mut entries = Vec::with_capacity(2 * n);
                for i in 0..n {
                    let (p, q) = positions(i);
                    entries.extend([(p, 2.0), (q, -1.0)]);
                }
                Ok((entries, native(n)))
            },
            |(entries, x)| {
                let (mut y, mut z) = (vec![0.0; n], vec![0.0; n]);
                for &(p, a) in entries.iter() {
                    y[p / n] += a * x[p % n];
                }
                for &(p, a) in entries.iter() {
                    z[p % n] += a * x[p / n];
                }
                Ok((y, z))
            },
            |_, (y, z), _| {
                assert_eq!(y, expected);
                assert_eq!(z, dual);
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || {
                let mut entries = Vec::with_capacity(2 * n);
                let a = scalar!(Real, F64, 2.0)?;
                let b = scalar!(Real, F64, -1.0)?;
                for i in 0..n {
                    let (p, q) = positions(i);
                    entries.extend([(p + 1, a), (q + 1, b)]);
                }
                Ok((
                    Matrix::new(
                        axis(n)?,
                        axis(n)?,
                        Exceptions(scalar!(Real, F64, 0.0)?, entries),
                        Property::GENERAL,
                    )?,
                    Vector::new(axis(n)?, Values(numbers(n)?))?,
                ))
            },
            |(a, x)| {
                let transpose =
                    Matrix::borrow(a.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
                Ok((
                    (&*a)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(x, Pairing::ALIGNED)?
                        .finish(),
                    (&transpose)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(x, Pairing::ALIGNED)?
                        .finish(),
                ))
            },
            |(a, _), (y, z), _| {
                assert_eq!(a.describe().tensor.storage.layout, Layout::Sparse);
                verify(y.into_tensor(), &expected);
                verify(z.into_tensor(), &dual);
                Ok(())
            },
        ),
        Backend::Ndarray => unreachable!(),
    }
}

/// Contract the two trailing axes of A against B in reverse axis order.
pub fn contract(t: &Trial) -> Result<()> {
    let n = t.extent([7, 4099, 65_539]);
    let shape = [n, 3, 4];
    let expected: Vec<f64> = (0..n)
        .map(|i| {
            (0..12)
                .map(|j| value(i * 12 + j) * value(j % 4 * 3 + j / 4))
                .sum()
        })
        .collect();
    if matches!(t.profile, Profile::Faer) {
        let workers = rayon::current_num_threads();
        let par = if workers == 1 {
            faer::Par::Seq
        } else {
            faer::Par::rayon(workers)
        };
        return t.run(
            &shape,
            || {
                let b = native(12);
                let packed: Vec<f64> = (0..12).map(|j| b[j % 4 * 3 + j / 4]).collect();
                Ok((native(n * 12), packed))
            },
            |(a, b)| {
                let mut out = vec![0.; n];
                faer::linalg::matmul::matmul(
                    faer::MatMut::from_row_major_slice_mut(&mut out, n, 1),
                    faer::Accum::Replace,
                    faer::MatRef::from_row_major_slice(a, n, 12),
                    faer::MatRef::from_row_major_slice(b, 12, 1),
                    1.,
                    par,
                );
                Ok(out)
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        );
    }
    #[cfg(feature = "cuda")]
    if matches!(
        t.profile,
        Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
    ) {
        return library(
            t,
            &shape,
            [n, 12, 1],
            1,
            || (native(n * 12), native(12)),
            &expected,
        );
    }
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok((native(n * 12), native(12))),
            |(a, b)| {
                let y: Vec<f64> = a
                    .as_chunks::<12>()
                    .0
                    .iter()
                    .map(|x| (0..12).map(|i| x[i] * b[i % 4 * 3 + i / 4]).sum())
                    .collect();
                Ok(y)
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || {
                Ok((
                    Array3::from_shape_vec((n, 3, 4), native(n * 12)).unwrap(),
                    Array2::from_shape_vec((4, 3), native(12)).unwrap(),
                ))
            },
            |(a, b)| {
                Ok(Array1::from_iter(a.outer_iter().map(|x| {
                    x.iter().zip(b.t()).map(|(u, v)| u * v).sum::<f64>()
                })))
            },
            |_, out, _| {
                assert!(out.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || {
                Ok((
                    Tensor::new([axis(n)?, axis(3)?, axis(4)?], Values(numbers(n * 12)?))?,
                    Tensor::new([axis(4)?, axis(3)?], Values(numbers(12)?))?,
                ))
            },
            |(a, b)| {
                Ok((&*a)
                    .result_in(NEW_OBJ)
                    .tensor_contraction(b, [(2, 2), (3, 1)])?
                    .finish())
            },
            |_, out: Tensor<Real, F64, 1>, _| {
                verify(out, &expected);
                Ok(())
            },
        ),
    }
}

/// Same partition, precision and host-visible result for both references.
/// The reuse profile packs once in setup and uploads only on first use.
#[cfg(feature = "cuda")]
fn library(
    t: &Trial,
    shape: &[usize],
    [m, k, n]: [usize; 3],
    stride: usize,
    inputs: impl Fn() -> (Vec<f64>, Vec<f64>),
    expected: &[f64],
) -> Result<()> {
    use wishbone_cuda::{Engine, Format, InputId, Op, Plan, Precision, devices};
    use zerocopy::IntoBytes;
    let units = devices().unwrap()[0].units;
    let engine = std::cell::RefCell::new(Engine::new(0, units * 7 / 10, 8 << 30).unwrap());
    let plan = Plan {
        op: if t.case == Case::Norm {
            Op::Norm
        } else if t.case == Case::Dot {
            Op::Inner
        } else {
            Op::Product
        },
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        rows: m,
        inner: k,
        cols: n,
        batches: 1,
        library: true,
    };
    let pack = |v: &[f64]| v.iter().step_by(stride).copied().collect::<Vec<_>>();
    let pack_rhs = |v: &[f64]| {
        if t.case == Case::Contract {
            (0..12).map(|j| v[j % 4 * 3 + j / 4]).collect()
        } else {
            pack(v)
        }
    };
    let pack_y = stride > 1 || t.case == Case::Contract;
    let reuse = matches!(t.profile, Profile::CuBlasReuse | Profile::CuBlasPinned);
    t.run(
        shape,
        || {
            let (mut x, mut y) = inputs();
            if reuse && stride > 1 {
                x = pack(&x);
            }
            if reuse && pack_y {
                y = pack_rhs(&y);
            }
            let keys = std::array::from_fn(|_| {
                reuse.then(|| InputId {
                    generation: std::sync::Arc::new(()),
                    region: [0; 4],
                })
            });
            Ok((
                x,
                y,
                keys,
                Readback::<f64>::new(t.profile, &mut engine.borrow_mut(), m * n),
            ))
        },
        |(x, y, keys, out)| {
            let a = (!reuse && stride > 1).then(|| pack(x));
            let b = (!reuse && pack_y).then(|| pack_rhs(y));
            let mut z = Vec::new();
            let (used, _) = engine
                .borrow_mut()
                .run_cached(
                    plan,
                    a.as_deref().unwrap_or(x).as_bytes(),
                    b.as_deref().unwrap_or(y).as_bytes(),
                    out.target(&mut z),
                    keys.clone(),
                )
                .unwrap();
            assert!(used);
            Ok(z)
        },
        |(_, _, _, buffer), out, _| {
            let out = buffer.result(&out);
            if t.case == Case::Norm {
                assert_eq!(out.len(), 1);
                assert!(
                    (out[0] - expected[0]).abs()
                        <= 32. * (k as f64).sqrt() * f64::EPSILON * expected[0].abs()
                );
            } else {
                assert_eq!(out, expected);
            }
            Ok(())
        },
    )
}

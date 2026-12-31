//! Pair a family of matrices by member. Use different values per member
//! so a shared-matrix call cannot accidentally pass as a batched product.
use crate::runner::*;
use rayon::prelude::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

pub fn run(t: &Trial) -> Result<()> {
    let vector = matches!(t.case, Case::BatchMvF64 | Case::BatchMvComplexF32);
    let shape = match t.size {
        Size::Small if vector => [5, 3, 4, 1],
        Size::Medium if vector => [32_771, 3, 3, 1],
        Size::Large if vector => [513, 48, 49, 1],
        Size::Matrix(batch, n) if vector => [batch, n, n, 1],
        Size::Small => [5, 3, 4, 2],
        Size::Medium => [32_771, 3, 3, 3],
        Size::Large => [33, 96, 97, 99],
        Size::Matrix(batch, n) => [batch, n, n, n],
        _ => unreachable!(),
    };
    let [count, m, k, n] = shape;
    let complex = matches!(t.case, Case::BatchComplexF32 | Case::BatchMvComplexF32);
    let expected = crate::formats::oracle([m, k, n], complex, count);
    macro_rules! measure {
        ($domain:ident,$dtype:ident,$f:ty,$z:ty,$element:expr,$table:expr) => {{
            type Z = $z;
            let element = $element;
            let values = [
                element(-2., 1.),
                element(-1., -2.),
                element(0., 2.),
                element(1., 0.),
                element(2., -1.),
            ];
            let inputs = || {
                let input = |len| (0..len).map(|i| values[key(i)]).collect::<Vec<Z>>();
                Ok((input(count * m * k), input(count * k * n)))
            };
            let check = |data: &[Z]| {
                assert_eq!(data.len(), expected.len());
                for (v, &[a, b]) in data.iter().zip(&expected) {
                    assert_eq!(*v, element(a as $f, b as $f));
                }
            };
            #[cfg(feature = "cuda")]
            if matches!(
                t.profile,
                Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
            ) {
                return crate::formats::cuda::<$f, Z, Z>(
                    t,
                    &shape,
                    wishbone_cuda::Precision::$dtype,
                    inputs,
                    check,
                );
            }
            if t.backend != Backend::Wishbone || matches!(t.profile, Profile::Faer) {
                let zero = element(0., 0.);
                let one = element(1., 0.);
                return t.run(
                    &shape,
                    inputs,
                    |(a, b)| {
                        let mut c = vec![zero; count * m * n];
                        let worker = |p: usize, z: &mut [Z]| {
                            let x = &a[p * m * k..(p + 1) * m * k];
                            let y = &b[p * k * n..(p + 1) * k * n];
                            if matches!(t.profile, Profile::Faer) {
                                faer::linalg::matmul::matmul(
                                    faer::MatMut::from_row_major_slice_mut(z, m, n),
                                    faer::Accum::Replace,
                                    faer::MatRef::from_row_major_slice(x, m, k),
                                    faer::MatRef::from_row_major_slice(y, k, n),
                                    one,
                                    faer::Par::Seq,
                                );
                            } else if t.backend == Backend::Ndarray {
                                let left = ndarray::ArrayView2::from_shape((m, k), x).unwrap();
                                if vector {
                                    let right = ndarray::ArrayView1::from(y);
                                    let mut dest = ndarray::ArrayViewMut1::from(z);
                                    ndarray::linalg::general_mat_vec_mul(
                                        one, &left, &right, zero, &mut dest,
                                    );
                                    return;
                                }
                                let right = ndarray::ArrayView2::from_shape((k, n), y).unwrap();
                                let mut dest =
                                    ndarray::ArrayViewMut2::from_shape((m, n), z).unwrap();
                                ndarray::linalg::general_mat_mul(
                                    one, &left, &right, zero, &mut dest,
                                );
                            } else {
                                if vector {
                                    for (v, row) in z.iter_mut().zip(x.chunks_exact(k)) {
                                        for (&a, &b) in row.iter().zip(y) {
                                            *v += a * b;
                                        }
                                    }
                                    return;
                                }
                                for (row, source) in z.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
                                    for (&factor, rhs) in source.iter().zip(y.chunks_exact(n)) {
                                        for (v, &b) in row.iter_mut().zip(rhs) {
                                            *v += factor * b;
                                        }
                                    }
                                }
                            }
                        };
                        if rayon::current_num_threads() == 1 {
                            for (p, z) in c.chunks_exact_mut(m * n).enumerate() {
                                worker(p, z);
                            }
                        } else {
                            c.par_chunks_exact_mut(m * n)
                                .enumerate()
                                .for_each(|(p, z)| worker(p, z));
                        }
                        Ok(c)
                    },
                    |_, out, _| {
                        check(&out);
                        Ok(())
                    },
                );
            }
            let table: [Scalar<$domain, $dtype>; 5] = $table;
            let family = |rows, cols| -> Result<Family<Matrix<$domain, $dtype>, 3>> {
                Family::new(
                    axis(count)?,
                    [axis(rows)?, axis(cols)?],
                    Values(
                        (0..count * rows * cols)
                            .map(|i| table[key(i)])
                            .collect::<Vec<_>>(),
                    ),
                )
            };
            if vector {
                return t.run(
                    &shape,
                    || {
                        let b: Family<Vector<$domain, $dtype>> = Family::new(
                            axis(count)?,
                            axis(k)?,
                            Values((0..count * k).map(|i| table[key(i)]).collect::<Vec<_>>()),
                        )?;
                        Ok((family(m, k)?, b))
                    },
                    |(a, b)| {
                        Ok((&*a)
                            .result_in(NEW_OBJ)
                            .matrix_multiplication::<_, 2, 2>(b, Pairing::ALIGNED)?
                            .finish())
                    },
                    |_, out, _| {
                        let (storage, _) = out.into_tensor().into_storage();
                        assert_eq!(storage.describe().length, expected.len());
                        for (v, &[a, b]) in storage.iter().zip(&expected) {
                            assert_eq!(
                                bytemuck::pod_read_unaligned::<Z>(v.as_bytes()),
                                element(a as $f, b as $f)
                            );
                        }
                        Ok(())
                    },
                );
            }
            t.run(
                &shape,
                || Ok((family(m, k)?, family(k, n)?)),
                |(a, b)| {
                    Ok((&*a)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication::<_, 3, 3>(b, Pairing::ALIGNED)?
                        .finish())
                },
                |_, out, _| {
                    let (storage, _) = out.into_tensor().into_storage();
                    assert_eq!(storage.describe().length, expected.len());
                    for (v, &[a, b]) in storage.iter().zip(&expected) {
                        assert_eq!(
                            bytemuck::pod_read_unaligned::<Z>(v.as_bytes()),
                            element(a as $f, b as $f)
                        );
                    }
                    Ok(())
                },
            )
        }};
    }
    if complex {
        measure!(
            Complex,
            F32,
            f32,
            faer::c32,
            faer::c32::new,
            [
                scalar!(Complex, F32, -2.0, 1.0)?,
                scalar!(Complex, F32, -1.0, -2.0)?,
                scalar!(Complex, F32, 0.0, 2.0)?,
                scalar!(Complex, F32, 1.0, 0.0)?,
                scalar!(Complex, F32, 2.0, -1.0)?
            ]
        )
    } else {
        measure!(
            Real,
            F64,
            f64,
            f64,
            |r: f64, _: f64| r,
            [
                scalar!(Real, F64, -2.0)?,
                scalar!(Real, F64, -1.0)?,
                scalar!(Real, F64, 0.0)?,
                scalar!(Real, F64, 1.0)?,
                scalar!(Real, F64, 2.0)?
            ]
        )
    }
}

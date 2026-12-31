//! Native complex sums, products and Euclidean norms. Roots of unity
//! keep every partial product bounded and exactly representable.
use crate::runner::*;
use rayon::prelude::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

pub fn run(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let norm = matches!(t.case, Case::ComplexNormF32 | Case::ComplexNormF64);
    let product = matches!(t.case, Case::ComplexProductF32 | Case::ComplexProductF64);
    let index = |i| if i == 0 { 5 } else { key(i) };
    let components = [[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0], [1, 2]];
    let mut expected = [i64::from(product), 0i64];
    for i in 0..n {
        let [a, b] = components[index(i)];
        let [r, j] = expected;
        expected = if norm {
            [r + a * a + b * b, 0]
        } else if product {
            [r * a - j * b, r * b + j * a]
        } else {
            [r + a, j + b]
        };
    }
    macro_rules! compare {
        ($dtype:ident, $f:ty, $z:ty) => {{
            type Z = $z;
            let target = Z::new(expected[0] as $f, expected[1] as $f);
            let check = |z: Z| {
                if norm {
                    let length = target.re.sqrt();
                    assert!((z.re - length).abs() <= 32. * <$f>::EPSILON * length);
                    assert_eq!(z.im, 0.);
                } else {
                    assert_eq!(z, target);
                }
            };
            let raw = || {
                (0..n)
                    .map(|i| {
                        let [r, j] = components[index(i)];
                        Z::new(r as $f, j as $f)
                    })
                    .collect::<Vec<_>>()
            };
            #[cfg(feature = "cuda")]
            if matches!(
                t.profile,
                Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
            ) {
                assert!(norm);
                return crate::formats::cuda::<$f, Z, $f>(
                    t,
                    &[1, n, 1],
                    wishbone_cuda::Precision::$dtype,
                    || Ok((raw(), Vec::new())),
                    |out| {
                        assert_eq!(out.len(), 1);
                        check(Z::new(out[0], 0.));
                    },
                );
            }
            if matches!(t.profile, Profile::Faer) || t.backend == Backend::Rust {
                let library = matches!(t.profile, Profile::Faer);
                let reduce = |x: &[Z]| {
                    if product {
                        x.iter().copied().product()
                    } else if norm {
                        let length = if library {
                            faer::ColRef::from_slice(x).norm_l2()
                        } else {
                            x.iter().map(|v| v.norm_sqr()).sum::<$f>().sqrt()
                        };
                        Z::new(length, 0.)
                    } else if library {
                        faer::ColRef::from_slice(x).sum()
                    } else {
                        x.iter().copied().sum()
                    }
                };
                return t.run(
                    &[n],
                    || Ok(raw()),
                    |x| {
                        Ok(if rayon::current_num_threads() == 1 {
                            reduce(x)
                        } else {
                            x.par_chunks(4096)
                                .map(reduce)
                                .reduce_with(|a, b| {
                                    if norm {
                                        Z::new(a.re.hypot(b.re), 0.)
                                    } else if product {
                                        a * b
                                    } else {
                                        a + b
                                    }
                                })
                                .unwrap()
                        })
                    },
                    |_, z, _| {
                        check(z);
                        Ok(())
                    },
                );
            }
            if t.backend == Backend::Ndarray {
                return t.run(
                    &[n],
                    || Ok(ndarray::Array1::from(raw())),
                    |x| {
                        Ok(if norm {
                            let parts: &[$f] = bytemuck::cast_slice(x.as_slice().unwrap());
                            let v = ndarray::ArrayView1::from(parts);
                            Z::new(v.dot(&v).sqrt(), 0.)
                        } else if product {
                            x.product()
                        } else {
                            x.sum()
                        })
                    },
                    |_, z, _| {
                        check(z);
                        Ok(())
                    },
                );
            }
            let table = [
                scalar!(Complex, $dtype, 1.0, 0.0)?,
                scalar!(Complex, $dtype, 0.0, 1.0)?,
                scalar!(Complex, $dtype, -1.0, 0.0)?,
                scalar!(Complex, $dtype, 0.0, -1.0)?,
                scalar!(Complex, $dtype, 1.0, 0.0)?,
                scalar!(Complex, $dtype, 1.0, 2.0)?,
            ];
            let init = || {
                Vector::new(
                    axis(n)?,
                    Values((0..n).map(|i| table[index(i)]).collect::<Vec<_>>()),
                )
            };
            if norm {
                t.run(
                    &[n],
                    init,
                    |x| Ok((&*x).result_in(NEW_OBJ).euclidean_norm()?.finish()),
                    |_, v, _| {
                        check(Z::new(bytemuck::pod_read_unaligned(v.as_bytes()), 0.));
                        Ok(())
                    },
                )
            } else {
                let op = if product {
                    Reduction::PRODUCT
                } else {
                    Reduction::SUM
                };
                t.run(
                    &[n],
                    || Ok(init()?.into_tensor()),
                    |x| {
                        Ok((&*x)
                            .result_in(NEW_OBJ)
                            .reduce::<Scalar<_, _>>(op, [1])?
                            .finish())
                    },
                    |_, v, _| {
                        check(bytemuck::pod_read_unaligned(v.as_bytes()));
                        Ok(())
                    },
                )
            }
        }};
    }
    if matches!(
        t.case,
        Case::ComplexSumF32 | Case::ComplexProductF32 | Case::ComplexNormF32
    ) {
        compare!(F32, f32, faer::c32)
    } else {
        compare!(F64, f64, faer::c64)
    }
}

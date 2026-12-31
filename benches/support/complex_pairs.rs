//! Complex entrywise updates. Compare one in-place addition and two
//! transformations that each produce a fresh dense tensor.
use crate::runner::*;
use rayon::prelude::*;
use wishbone::{Result, prelude::*, serialization::*};
use zerocopy::IntoBytes;

pub fn run(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    let add = matches!(t.case, Case::ComplexAddF32 | Case::ComplexAddF64);
    let scale = matches!(t.case, Case::ComplexScaleF32 | Case::ComplexScaleF64);
    let size = if scale { 1 } else { n };
    let pairs = [[-2i64, 1], [-1, -2], [0, 2], [1, 0], [2, -1]];
    let index = |rhs: bool, i: usize| if rhs { key(i * 7 + 3) } else { key(i) };
    macro_rules! run {
        ($dtype:ident,$f:ty,$z:ty) => {{
            type Z = $z;
            let expected = |step: usize, i: usize| {
                let [a, b] = pairs[index(false, i)];
                let [c, d] = pairs[index(true, if scale { 0 } else { i })];
                let (r, j) = if add {
                    (a + c * step as i64, b + d * step as i64)
                } else {
                    (a * c - b * d, a * d + b * c)
                };
                Z::new(r as $f, j as $f)
            };
            let check = |out: &[Z], step| {
                assert_eq!(out.len(), n);
                for (i, &z) in out.iter().enumerate() {
                    assert_eq!(z, expected(step, i));
                }
            };
            let native = |rhs| {
                (0..if rhs { size } else { n })
                    .map(|i| {
                        let [r, j] = pairs[index(rhs, i)];
                        Z::new(r as $f, j as $f)
                    })
                    .collect::<Vec<_>>()
            };
            if t.backend == Backend::Rust {
                let init = || Ok((native(false), native(true)));
                if add {
                    return t.run(
                        &[n],
                        init,
                        |(x, y)| {
                            if rayon::current_num_threads() == 1 {
                                for (a, &b) in x.iter_mut().zip(&*y) {
                                    *a += b;
                                }
                            } else {
                                x.par_chunks_mut(4096).zip(y.par_chunks(4096)).for_each(
                                    |(a, b)| {
                                        for (a, &b) in a.iter_mut().zip(b) {
                                            *a += b;
                                        }
                                    },
                                );
                            }
                            Ok(())
                        },
                        |(x, _), (), step| {
                            check(x, step);
                            Ok(())
                        },
                    );
                }
                return t.run(
                    &[n],
                    init,
                    |(x, y)| {
                        let out: Vec<_> = if rayon::current_num_threads() == 1 {
                            if scale {
                                x.iter().map(|&v| v * y[0]).collect()
                            } else {
                                x.iter().zip(&*y).map(|(&a, &b)| a * b).collect()
                            }
                        } else if scale {
                            x.par_iter().with_min_len(4096).map(|&a| a * y[0]).collect()
                        } else {
                            x.par_iter()
                                .zip(y.par_iter())
                                .with_min_len(4096)
                                .map(|(&a, &b)| a * b)
                                .collect()
                        };
                        Ok(out)
                    },
                    |_, out, step| {
                        check(&out, step);
                        Ok(())
                    },
                );
            }
            if t.backend == Backend::Ndarray {
                let init = || {
                    Ok((
                        ndarray::Array1::from(native(false)),
                        ndarray::Array1::from(native(true)),
                    ))
                };
                if add {
                    return t.run(
                        &[n],
                        init,
                        |(x, y)| {
                            *x += &*y;
                            Ok(())
                        },
                        |(x, _), (), step| {
                            check(x.as_slice().unwrap(), step);
                            Ok(())
                        },
                    );
                }
                return t.run(
                    &[n],
                    init,
                    |(x, y)| {
                        Ok(if scale {
                            x.mapv(|a| a * y[0])
                        } else {
                            ndarray::Zip::from(&*x).and(&*y).map_collect(|&a, &b| a * b)
                        })
                    },
                    |_, out, step| {
                        check(out.as_slice().unwrap(), step);
                        Ok(())
                    },
                );
            }
            let table = [
                scalar!(Complex, $dtype, -2.0, 1.0)?,
                scalar!(Complex, $dtype, -1.0, -2.0)?,
                scalar!(Complex, $dtype, 0.0, 2.0)?,
                scalar!(Complex, $dtype, 1.0, 0.0)?,
                scalar!(Complex, $dtype, 2.0, -1.0)?,
            ];
            let tensor = |rhs| {
                Tensor::new(
                    [axis(n)?],
                    Values((0..n).map(|i| table[index(rhs, i)]).collect::<Vec<_>>()),
                )
            };
            if add {
                return t.run(
                    &[n],
                    || Ok((tensor(false)?, tensor(true)?)),
                    |(x, y)| {
                        (&mut *x)
                            .result_in(SAME_OBJ)
                            .componentwise_addition(y, Pairing::ALIGNED)?
                            .finish();
                        Ok(())
                    },
                    |(x, _), (), step| {
                        let parts = Dataset::new([("x", x)], Metadata::new())?
                            .serialize(Purpose::CHECKPOINT)?
                            .parts();
                        let bytes = parts.regions["x"].bytes();
                        assert_eq!(bytes.len(), n * size_of::<Z>());
                        for (i, row) in bytes.chunks_exact(size_of::<Z>()).enumerate() {
                            assert_eq!(bytemuck::pod_read_unaligned::<Z>(row), expected(step, i));
                        }
                        Ok(())
                    },
                );
            }
            let verify = |out: Tensor<Complex, $dtype, 1>, step| {
                let (data, _) = out.into_storage();
                assert_eq!(data.describe().length, n);
                for (i, v) in data.iter().enumerate() {
                    assert_eq!(
                        bytemuck::pod_read_unaligned::<Z>(v.as_bytes()),
                        expected(step, i)
                    );
                }
                Ok(())
            };
            if scale {
                let factor = table[index(true, 0)];
                t.run(
                    &[n],
                    || tensor(false),
                    |x| {
                        Ok((&*x)
                            .result_in(NEW_OBJ)
                            .scalar_multiplication(&factor)?
                            .finish())
                    },
                    |_, out, step| verify(out, step),
                )
            } else {
                t.run(
                    &[n],
                    || Ok((tensor(false)?, tensor(true)?)),
                    |(x, y)| {
                        Ok((&*x)
                            .result_in(NEW_OBJ)
                            .componentwise_multiplication(y, Pairing::ALIGNED)?
                            .finish())
                    },
                    |_, out, step| verify(out, step),
                )
            }
        }};
    }
    if matches!(
        t.case,
        Case::ComplexAddF32 | Case::ComplexMulF32 | Case::ComplexScaleF32
    ) {
        run!(F32, f32, faer::c32)
    } else {
        run!(F64, f64, faer::c64)
    }
}

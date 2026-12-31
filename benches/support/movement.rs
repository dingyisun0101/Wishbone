//! Explicit precision changes, strided selection and interleaved reductions.
use crate::runner::*;
use ndarray::{Array1, Array2, Array3, s};
use rayon::prelude::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

pub fn convert(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65_539, 1_048_579]);
    // Include a halfway value, signed zero and inexact fractions.
    let input = [-16_777_217_f64, -0.0, 0.1, -2.5, 3.3];
    let source = || (0..n).map(|i| input[key(i)]).collect::<Vec<_>>();
    let expected: Vec<_> = (0..n).map(|i| (input[key(i)] as f32).to_bits()).collect();
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok(source()),
            |x| Ok(x.iter().map(|&v| v as f32).collect::<Vec<_>>()),
            |_, z, _| {
                assert!(z.into_iter().map(f32::to_bits).eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok(Array1::from(source())),
            |x| Ok(x.mapv(|v| v as f32)),
            |_, z, _| {
                assert!(
                    z.iter()
                        .copied()
                        .map(f32::to_bits)
                        .eq(expected.iter().copied())
                );
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                let table = [
                    scalar!(Real, F64, -16777217.0)?,
                    scalar!(Real, F64, -0.0)?,
                    scalar!(Real, F64, 0.1)?,
                    scalar!(Real, F64, -2.5)?,
                    scalar!(Real, F64, 3.3)?,
                ];
                Tensor::new(
                    [axis(n)?],
                    Values((0..n).map(|i| table[key(i)]).collect::<Vec<_>>()),
                )
            },
            |x| Ok((&*x).result_in(NEW_OBJ).convert(F32)?.finish()),
            |_, z, _| {
                let (data, _) = z.into_storage();
                assert!(
                    data.iter()
                        .map(|v| u32::from_ne_bytes(v.as_bytes().try_into().unwrap()))
                        .eq(expected.iter().copied())
                );
                Ok(())
            },
        ),
    }
}

pub fn gather(t: &Trial) -> Result<()> {
    let n = t.extent([5, 16_387, 262_147]);
    let shape = [n, 4];
    let expected: Vec<_> = (0..2 * n).map(|j| value(2 * j)).collect();
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok(native(4 * n)),
            |x| Ok(x.iter().step_by(2).copied().collect::<Vec<_>>()),
            |_, z, _| {
                assert_eq!(z, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || Ok(Array2::from_shape_vec((n, 4), native(4 * n)).unwrap()),
            |x| Ok(x.slice(s![..,..;2]).to_owned()),
            |_, z, _| {
                assert!(z.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || Tensor::new([axis(n)?, axis(4)?], Values(numbers(4 * n)?)),
            |x| {
                Ok((&*x)
                    .result_in(NEW_OBJ)
                    .extract_slice(Selection([
                        AxisSelection::ALL,
                        AxisSelection::range(1, 3, 2),
                    ]))?
                    .finish())
            },
            |_, z: Tensor<Real, F64, 2>, _| {
                verify(z, &expected);
                Ok(())
            },
        ),
    }
}

pub fn outer_axes(t: &Trial) -> Result<()> {
    let (reduction, seed) = match t.case {
        Case::AxisSum => (Reduction::SUM, 0.0),
        Case::AxisProduct => (Reduction::PRODUCT, 1.0),
        Case::AxisMin => (Reduction::MINIMUM, f64::INFINITY),
        Case::AxisMax => (Reduction::MAXIMUM, f64::NEG_INFINITY),
        _ => unreachable!(),
    };
    let combine = |a: f64, b: f64| match reduction {
        Reduction::SUM => a + b,
        Reduction::PRODUCT => a * b,
        Reduction::MINIMUM => a.min(b),
        Reduction::MAXIMUM => a.max(b),
    };
    let n = t.extent([7, 4099, 131_075]);
    let shape = [3, n, 4];
    let expected: Vec<f64> = (0..n)
        .map(|i| {
            (0..12)
                .map(|j| value(((j / 4) * n + i) * 4 + j % 4))
                .fold(seed, combine)
        })
        .collect();
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok(native(n * 12)),
            |x| {
                let (a, bc) = x.as_chunks::<4>().0.split_at(n);
                let (b, c) = bc.split_at(n);
                // Independent scalar implementation with the same ceiling.
                // For extrema a balanced comparison tree reduces dependencies.
                macro_rules! direct {
                    ($value:expr) => {{
                        if rayon::current_num_threads() == 1 {
                            (0..n).map($value).collect::<Vec<_>>()
                        } else {
                            (0..n)
                                .into_par_iter()
                                .with_min_len(512)
                                .map($value)
                                .collect()
                        }
                    }};
                }
                macro_rules! extreme {
                    ($op:tt)=>{{
                        let take=|a:f64,b:f64|if b $op a {b}else{a};
                        let row=|[a,b,c,d]:[f64;4]|take(take(a,b),take(c,d));
                        direct!(|i:usize|take(take(row(a[i]),row(b[i])),row(c[i])))
                    }}
                }
                Ok(match reduction {
                    Reduction::SUM => {
                        direct!(|i: usize| a[i].iter().chain(&b[i]).chain(&c[i]).sum::<f64>())
                    }
                    Reduction::PRODUCT => direct!(|i: usize| a[i]
                        .iter()
                        .chain(&b[i])
                        .chain(&c[i])
                        .copied()
                        .product::<f64>()),
                    Reduction::MINIMUM => extreme!(<),
                    Reduction::MAXIMUM => extreme!(>),
                })
            },
            |_, z, _| {
                assert_eq!(z, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || Ok(Array3::from_shape_vec((3, n, 4), native(n * 12)).unwrap()),
            |x| {
                use ndarray::Axis;
                let min = |a: &f64, b: &f64| a.min(*b);
                let max = |a: &f64, b: &f64| a.max(*b);
                Ok(match reduction {
                    Reduction::SUM => x.sum_axis(Axis(2)).sum_axis(Axis(0)),
                    Reduction::PRODUCT => x.product_axis(Axis(2)).product_axis(Axis(0)),
                    Reduction::MINIMUM => {
                        x.fold_axis(Axis(2), seed, min)
                            .fold_axis(Axis(0), seed, min)
                    }
                    Reduction::MAXIMUM => {
                        x.fold_axis(Axis(2), seed, max)
                            .fold_axis(Axis(0), seed, max)
                    }
                })
            },
            |_, z, _| {
                assert!(z.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || Tensor::new([axis(3)?, axis(n)?, axis(4)?], Values(numbers(n * 12)?)),
            |x| Ok((&*x).result_in(NEW_OBJ).reduce(reduction, [1, 3])?.finish()),
            |_, z: Tensor<Real, F64, 1>, _| {
                verify(z, &expected);
                Ok(())
            },
        ),
    }
}

/// Two nonadjacent retained axes. Check against an independent scan in
/// canonical order and request the three reductions in reverse axis order.
pub fn mixed_sum(t: &Trial) -> Result<()> {
    let n = t.extent([3, 41, 521]);
    let shape = [3, 16, 7, n, 8];
    let count = shape.iter().product::<usize>();
    let mut expected = vec![0.; 16 * n];
    for i in 0..count {
        expected[(i / (7 * n * 8) % 16) * n + i / 8 % n] += value(i);
    }
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok(native(count)),
            |x| {
                let mut out = vec![0.; 16 * n];
                let fill = |(i, dst): (usize, &mut [f64])| {
                    for slab in x.chunks_exact(16 * 7 * n * 8) {
                        let block = &slab[i * 7 * n * 8..][..7 * n * 8];
                        for group in block.chunks_exact(n * 8) {
                            for (result, row) in dst.iter_mut().zip(group.as_chunks::<8>().0) {
                                for &v in row {
                                    *result += v;
                                }
                            }
                        }
                    }
                };
                if rayon::current_num_threads() == 1 {
                    out.chunks_exact_mut(n).enumerate().for_each(fill);
                } else {
                    out.par_chunks_exact_mut(n).enumerate().for_each(fill);
                }
                Ok(out)
            },
            |_, z, _| {
                assert_eq!(z, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || Ok(ndarray::Array5::from_shape_vec((3, 16, 7, n, 8), native(count)).unwrap()),
            |x| {
                use ndarray::Axis;
                Ok(x.sum_axis(Axis(4)).sum_axis(Axis(2)).sum_axis(Axis(0)))
            },
            |_, z, _| {
                assert!(z.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || {
                Tensor::new(
                    [axis(3)?, axis(16)?, axis(7)?, axis(n)?, axis(8)?],
                    Values(numbers(count)?),
                )
            },
            |x| {
                Ok((&*x)
                    .result_in(NEW_OBJ)
                    .reduce(Reduction::SUM, [5, 3, 1])?
                    .finish())
            },
            |_, z: Tensor<Real, F64, 2>, _| {
                verify(z, &expected);
                Ok(())
            },
        ),
    }
}

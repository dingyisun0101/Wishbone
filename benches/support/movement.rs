//! Explicit precision changes, strided selection and interleaved reductions.
use crate::runner::*;
use ndarray::{Array1, Array2, Array3, s};
use wishbone::prelude::*;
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
                    .select(Selection([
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

pub fn axis_sum(t: &Trial) -> Result<()> {
    let n = t.extent([7, 4099, 131_075]);
    let shape = [3, n, 4];
    let expected: Vec<f64> = (0..n)
        .map(|i| (0..12).map(|j| value(((j / 4) * n + i) * 4 + j % 4)).sum())
        .collect();
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok(native(n * 12)),
            |x| {
                let (a, bc) = x.as_chunks::<4>().0.split_at(n);
                let (b, c) = bc.split_at(n);
                Ok((0..n)
                    .map(|i| a[i].iter().chain(&b[i]).chain(&c[i]).sum::<f64>())
                    .collect::<Vec<_>>())
            },
            |_, z, _| {
                assert_eq!(z, expected);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || Ok(Array3::from_shape_vec((3, n, 4), native(n * 12)).unwrap()),
            |x| Ok(x.sum_axis(ndarray::Axis(2)).sum_axis(ndarray::Axis(0))),
            |_, z, _| {
                assert!(z.iter().copied().eq(expected.iter().copied()));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || Tensor::new([axis(3)?, axis(n)?, axis(4)?], Values(numbers(n * 12)?)),
            |x| {
                Ok((&*x)
                    .result_in(NEW_OBJ)
                    .reduce(Reduction::SUM, [1, 3])?
                    .finish())
            },
            |_, z: Tensor<Real, F64, 1>, _| {
                verify(z, &expected);
                Ok(())
            },
        ),
    }
}

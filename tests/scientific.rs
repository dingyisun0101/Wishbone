//! Independent scale and translation checks through the public API.
use wishbone::{Result, analysis::*, prelude::*};

#[test]
fn invariance() -> Result<()> {
    Runtime::DEFAULT.start()?;
    boundaries_and_identity()?;
    macro_rules! check {
        ($dtype:ty, $offset:expr, $small:expr, $large:expr) => {{
            let q = |x| scalar!(Real, $dtype, x);
            let v = |x| Vector::new(Axis::new(2, None), Values(x));
            for base in [0., $offset, -$offset] {
                let x = v([q(base), q(base + 2.)])?;
                let y = v([q(0.), q(2.)])?;
                let variance = (&x)
                    .result_in(NEW_OBJ)
                    .estimate(Estimate::Variance(Variance::Population))?
                    .finish();
                assert_eq!(variance, q(1.));
                let fit = (&y)
                    .result_in(NEW_OBJ)
                    .least_squares_fit(&x, Regression::Linear)?
                    .finish();
                assert_eq!(fit.slope, q(1.));
                assert_eq!(fit.intercept, q(-base));
                assert_eq!(fit.rms, q(0.));
                let same = (&x)
                    .result_in(NEW_OBJ)
                    .least_squares_fit(&x, Regression::Linear)?
                    .finish();
                assert_eq!(same.slope, q(1.));
                assert_eq!(same.intercept, q(0.));
            }
            for b in [$small, 1., $large] {
                let rhs = v([q(b), q(0.)])?;
                let report = (&rhs)
                    .result_in(NEW_OBJ)
                    .conjugate_gradient(q(1e-6), q(0.), 2, |x| {
                        v([x.read_component(Flat(1))?, x.read_component(Flat(2))?])
                    })?
                    .finish();
                assert!(report.converged);
                assert_eq!(report.history.read_component(Flat(1))?, q(b));
                assert_eq!(report.solution.read_component(Flat(1))?, q(b));
                assert_eq!(report.residual, q(0.));
            }
        }};
    }
    check!(F32, 16_777_216_f32, 1e-30_f32, 1e30_f32);
    check!(F64, 1e16_f64, 1e-200_f64, 1e200_f64);
    Ok(())
}

fn boundaries_and_identity() -> Result<()> {
    // Fail at the last entry, including a partial SIMD group, without
    // committing the preceding entries. Compare the original bit patterns.
    macro_rules! check_boundary {
        ($dtype:ty,$max:expr) => {{
            let max = scalar!(Real, $dtype, $max);
            let one = scalar!(Real, $dtype, 1);
            for n in [1, 15, 16, 17, 4097] {
                let mut values = vec![one; n];
                values[n - 1] = max;
                let mut field = Tensor::new([Axis::new(n, None)], Values(values.clone()))?;
                let increment = Tensor::new([Axis::new(n, None)], Fill(one))?;
                assert!(
                    (&mut field)
                        .result_in(SAME_OBJ)
                        .componentwise_addition(&increment, Pairing::ALIGNED)
                        .is_err()
                );
                assert!(field.into_storage().0.iter().eq(values));
            }
        }};
    }
    check_boundary!(I8, i8::MAX);
    check_boundary!(U32, u32::MAX);
    check_boundary!(I64, i64::MAX);
    check_boundary!(U128, u128::MAX);
    // Independent permutations preserve a labeled vector's components.
    let set = IndexSet::new((0..17).map(|i| i.to_string()))?;
    let vector = |multiplier: usize, shift: usize| {
        let indices: Vec<_> = (0..17).map(|i| (i * multiplier + shift) % 17).collect();
        let axis = Axis::new((&set, indices.iter().map(|&i| &set.members()[i])), None)?;
        let values = indices
            .iter()
            .map(|&i| scalar!(Real, F64, (i + 1) as f64))
            .collect::<Vec<_>>();
        Vector::new(axis, Values(values))
    };
    let x = vector(1, 0)?;
    for i in 1..17 {
        let y = vector(i, 3)?;
        let difference = (&x)
            .result_in(NEW_OBJ)
            .componentwise_subtraction(&y, Pairing::ALIGNED)?
            .finish();
        assert_eq!(
            (&difference).result_in(NEW_OBJ).euclidean_norm()?.finish(),
            scalar!(Real, F64, 0.)
        );
    }
    Ok(())
}

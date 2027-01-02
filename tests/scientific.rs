//! Independent scale and translation checks through the public API.
use wishbone::{Result, analysis::*, prelude::*};

#[test]
fn invariance() -> Result<()> {
    Runtime::DEFAULT.start()?;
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

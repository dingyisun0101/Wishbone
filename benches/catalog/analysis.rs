use wishbone::{Result, analysis::*, prelude::*};
type S = Scalar<Real, F64>;
fn q(x: f64) -> S {
    S::__literal([x]).unwrap()
}
fn a(n: usize) -> Axis {
    Axis::new(n, None, None).unwrap()
}
fn v<const N: usize>(x: [f64; N]) -> Vector<Real, F64> {
    Vector::new(a(N), Values(x.map(q))).unwrap()
}
fn close(x: S, y: f64) {
    assert!(
        x.within_tolerance(&q(y), q(1e-12), q(1e-12)).unwrap(),
        "{x:?} != {y}"
    )
}
pub fn statistics() -> Result<()> {
    assert_eq!(S::multiplicative_identity(), q(1.));
    assert_eq!(S::additive_identity(), q(0.));
    assert!(q(1.).numeric_order(&q(2.))?.is_lt());
    assert!(q(1.).within_tolerance(&q(2.), q(-1.), q(0.)).is_err());
    let x = v([1., 2., 3., 4.]);
    let y = v([2., 4., 6., 8.]);
    for (kind, expected) in [
        (Estimate::Mean, 2.5),
        (Estimate::Variance(Variance::Population), 1.25),
        (Estimate::Variance(Variance::Sample), 5. / 3.),
        (Estimate::StandardError, (5_f64 / 12.).sqrt()),
        (Estimate::JackknifeError, 3.75_f64.sqrt()),
        (Estimate::CorrelationTime(4, q(8.)), 0.75),
    ] {
        close((&x).result_in(NEW_OBJ).estimate(kind)?.finish(), expected);
    }
    let fit = (&y)
        .result_in(NEW_OBJ)
        .least_squares_fit(&x, Regression::Linear)?
        .finish();
    close(fit.slope, 2.);
    let fit = (&y)
        .result_in(NEW_OBJ)
        .least_squares_fit(&x, Regression::Power)?
        .finish();
    close(fit.slope, 1.);
    close(fit.intercept, 2_f64.ln());
    close(
        (&y).result_in(NEW_OBJ)
            .trajectory_integral(&x, Integral::Trapezoid)?
            .finish(),
        15.,
    );
    close(
        (&v([1., -1., 1., -1.]))
            .result_in(NEW_OBJ)
            .trajectory_integral(&x, Integral::CrossingPeriod(q(0.)))?
            .finish(),
        2.,
    );
    Ok(())
}
pub fn solvers() -> Result<()> {
    let matrix = Matrix::new(
        a(2),
        a(2),
        Values([2., -1., -1., 2.].map(q)),
        Property::GENERAL,
    )?;
    let modes = (&matrix)
        .result_in(NEW_OBJ)
        .symmetric_eigenpairs()?
        .finish();
    close(modes[0].value, 1.);
    close(modes[1].value, 3.);
    let rhs = v([3., 0.]);
    let sol = (&rhs)
        .result_in(NEW_OBJ)
        .linear_system_solution(&matrix, q(0.))?
        .finish();
    close(sol.read_component(Flat(1))?, 2.);
    let grid = Grid::uniform(&a(2), q(0.), q(3.), Nodes::Interior)?;
    close(grid.spacing(), 1.);
    let nodes = grid.coordinates()?;
    close(nodes.read_component(Flat(2))?, 2.);
    close(
        (&nodes).result_in(NEW_OBJ).grid_integral(&grid)?.finish(),
        3.,
    );
    let approx = (&rhs)
        .result_in(NEW_OBJ)
        .conjugate_gradient(q(1e-9), q(0.), 4, |x| {
            let mut y = x.result_in(NEW_OBJ).grid_laplacian(&grid)?.finish();
            (&mut y)
                .result_in(SAME_OBJ)
                .scalar_multiplication(&q(-1.))?
                .finish();
            Ok(y)
        })?
        .finish();
    assert!(approx.converged);
    close(approx.residual, 0.);
    close(approx.solution.read_component(Flat(2))?, 1.);
    let factor = Tridiagonal::factor(&[q(-1.)], &v([2., 2.]), &[q(-1.)], None)?;
    let sol = (&rhs)
        .result_in(NEW_OBJ)
        .tridiagonal_solution(&factor)?
        .finish();
    close(sol.read_component(Flat(2))?, 1.);
    let mut y = v([1.]);
    let decay = Tridiagonal::factor(&[], &v([-1.]), &[], Some(q(1.)))?;
    (&mut y)
        .result_in(SAME_OBJ)
        .tridiagonal_solution(&decay)?
        .finish();
    close(y.read_component(Flat(1))?, 1. / 3.);
    let mut y = v([1.]);
    (&mut y)
        .result_in(SAME_OBJ)
        .runge_kutta_step(q(0.), q(1.), |_, x| {
            Ok(x.result_in(NEW_OBJ).copy()?.finish())
        })?
        .finish();
    close(y.read_component(Flat(1))?, 65. / 24.);
    Ok(())
}
pub fn fourier() -> Result<()> {
    for n in [3, 4, 5, 16] {
        let mut plan = Fourier::<F64>::new(&a(n), Normalization::Inverse)?;
        let k = plan.wave_numbers(q(1.))?;
        close(
            k.read_component(Flat(n))?,
            -std::f64::consts::TAU / n as f64,
        );
        let mut x = vec![q(0.); n];
        x[0] = q(1.);
        let real = Vector::new(a(n), Values(x))?;
        let half = (&real)
            .result_in(NEW_OBJ)
            .real_fourier_transform(&mut plan)?
            .finish();
        let recovered = (&half)
            .result_in(NEW_OBJ)
            .inverse_real_fourier_transform(&mut plan)?
            .finish();
        for i in 1..=n {
            close(
                recovered.read_component(Flat(i))?,
                if i == 1 { 1. } else { 0. },
            );
        }
        let mut z = Vector::new(a(n), Fill(scalar!(Complex, F64, 1., -1.)?))?;
        let id = z.describe().storage.id;
        (&mut z)
            .result_in(SAME_OBJ)
            .fourier_transform(&mut plan, Direction::Forward)?
            .fourier_transform(&mut plan, Direction::Inverse)?
            .finish();
        assert_eq!(id, z.describe().storage.id);
        let [re, im] = z.read_component(Flat(1))?.components();
        close(re, 1.);
        close(im, -1.);
    }
    Ok(())
}

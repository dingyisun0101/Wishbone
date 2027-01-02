use wishbone::{Result, analysis::*, prelude::*};
type S = Scalar<Real, F64>;
fn q(x: f64) -> S {
    scalar!(Real, F64, x)
}
fn a(n: usize) -> Axis {
    Axis::new(n, None)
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
    let mut values = [0.; 129];
    values[0] = 1e20;
    values[1] = 1.;
    values[128] = -1e20;
    close(
        (&v(values))
            .result_in(NEW_OBJ)
            .estimate(Estimate::TreeSum)?
            .finish(),
        1.,
    );
    assert!(scalar!(Real, U64, 8).binary_digit(3)?);
    assert!(scalar!(Real, U64, 0).binary_digit(64).is_err());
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
        let plan = Fourier::<F64>::new(&a(n), Normalization::Inverse)?;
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
            .real_fourier_transform(&plan)?
            .finish();
        let recovered = (&half)
            .result_in(NEW_OBJ)
            .inverse_real_fourier_transform(&plan)?
            .finish();
        for i in 1..=n {
            close(
                recovered.read_component(Flat(i))?,
                if i == 1 { 1. } else { 0. },
            );
        }
        let mut z = Vector::new(a(n), Fill(scalar!(Complex, F64, 1., -1.)))?;
        let id = z.describe().storage.id;
        (&mut z)
            .result_in(SAME_OBJ)
            .fourier_transform(&plan, Direction::Forward)?
            .fourier_transform(&plan, Direction::Inverse)?
            .finish();
        assert_eq!(id, z.describe().storage.id);
        let [re, im] = z.read_component(Flat(1))?.components();
        close(re, 1.);
        close(im, -1.);
    }
    Ok(())
}

pub fn spatial() -> Result<()> {
    use wishbone::spatial::*;
    assert_eq!(DISTANCE_VERSION, "cartesian-distance-v1");
    let cell = Cartesian::<F64, 2>::new(Some([q(10.); 2]))?;
    let x = [q(9.), q(0.)];
    let y = [q(1.), q(0.)];
    assert_eq!(cell.periods(), Some([q(10.); 2]));
    assert_eq!(cell.displacement(x, y)?, [q(2.), q(0.)]);
    close(cell.distance(x, y)?, 2.);
    let z = scalar!(Real, I64, 0);
    let o = scalar!(Real, I64, 1);
    let image = cell.nearest_image(x, y)?;
    assert_eq!(image, [o, z]);
    assert_eq!(cell.image_after_crossings(image, [o, z], [z, z])?, [z; 2]);
    assert_eq!(cell.displacement_in_image(x, y, [z; 2])?, [q(-8.), q(0.)]);
    let points = [x, y, [q(0.), q(0.)], [q(5.), q(5.)]];
    let geometry = cell.pair_geometry(
        &points,
        &[[1, 2], [2, 1]],
        wishbone::runtime::Execution::Cpu,
    )?;
    assert_eq!(geometry[0].displacement, [q(2.), q(0.)]);
    assert_eq!(geometry[1].displacement, [q(-2.), q(0.)]);
    assert!(
        cell.pair_geometry(&points, &[[0, 4]], wishbone::runtime::Execution::Cpu)
            .is_err()
    );
    let mut cells = CellList::new([q(0.); 2], [q(10.); 2], q(2.))?;
    cells.rebuild(&points)?;
    assert_eq!(cells.describe().shape, [5, 5]);
    let mut candidates = Vec::new();
    cells.visit_candidates(|pair| candidates.push(pair))?;
    assert_eq!(candidates, [[2, 3]]);
    cells.rebuild(&[])?;
    assert_eq!(cells.describe().points, 0);
    let list = |search, mode| {
        let mut out = vec![];
        cell.visit_neighbors(&points, q(2.), mode, search, |hit| {
            out.push(hit);
            Ok(())
        })?;
        Ok::<_, wishbone::Error>(out)
    };
    for mode in [PairMode::Unordered, PairMode::Directed] {
        let indexed = list(Search::Indexed, mode)?;
        assert_eq!(indexed, list(Search::Exhaustive, mode)?);
        assert_eq!(
            indexed.len(),
            if mode == PairMode::Unordered { 3 } else { 6 }
        );
    }
    assert_eq!(list(Search::Incident(1), PairMode::Unordered)?.len(), 2);
    let ranked = [[2, 3], [1, 2], [3, 4]].map(|endpoints| Candidate {
        mode: PairMode::Unordered,
        endpoints,
    });
    let caps = [DegreeLimits::incident(1); 4];
    assert_eq!(
        degree_matching(&caps, &ranked, MatchingRule::Priority)?,
        [true, false, false]
    );
    assert_eq!(
        degree_matching(&caps, &ranked, MatchingRule::MaximumCardinality)?,
        [false, true, true]
    );
    let signs = Matrix::new(a(3), a(3), Fill(scalar!(Real, I32, 1)), Property::GENERAL)?;
    let products = (&signs)
        .result_in(NEW_OBJ)
        .periodic_sign_products(3)?
        .finish();
    assert_eq!(products.read_component(Flat(3))?, scalar!(Real, I32, 18));
    Ok(())
}
pub fn pairs() -> Result<()> {
    use wishbone::{discrete::Boundary, random::*};
    let seed = RandomStream::new(Seed::fixed(1))?;
    let weights = v([1., 0., 0., 0.]);
    let identity = Matrix::new(a(4), a(4), Fill(q(0.25)), Property::GENERAL)?;
    let sequence = Random(&seed, Draw::at(1), Joint(&weights, &identity)).indexed_pairs()?;
    let mut batch = vec![];
    sequence.fill_pairs(8, 16, &mut batch)?;
    assert_eq!(sequence.pair_at(8)?, batch[0]);
    assert_eq!(sequence.pairs(8, 16)?.collect::<Result<Vec<_>>>()?, batch);
    let w = scalar!(Real, U64, 1);
    let law = StepLaw::Mixture(vec![
        (
            w,
            StepLaw::PowerRadius(q(1.), q(4.), q(1.), Quantization::Nearest, Origin::Exclude),
        ),
        (
            w,
            StepLaw::UniformRadius(q(0.), q(2.), Quantization::Truncate, Origin::Include),
        ),
        (w, StepLaw::Fixed([scalar!(Real, I128, -1); 2])),
    ]);
    let grid = a(2);
    let sequence = Random(&seed, Draw::at(2), Joint(&weights, law))
        .lattice_pairs([(&grid, Boundary::PERIODIC); 2])?;
    for item in sequence.pairs(1, 32)? {
        assert_eq!(item?.source.0, [1, 1]);
    }
    Ok(())
}

pub fn declarations() -> Result<()> {
    use std::time::Duration;
    use wishbone::{
        random::{Experiment, Replicate, Seed},
        runtime::calibration::{Alternative, Calibration, Cost},
    };
    let two = scalar!(Real, I128, 2);
    let one = scalar!(Real, I128, 1);
    let h = Rational::new(one, two)?;
    let mut total = h;
    (&mut total)
        .result_in(SAME_OBJ)
        .rational_arithmetic(RationalOperation::Addition, &h)?
        .finish();
    assert_eq!(total.terms(), [one, one]);
    close(
        (&h).result_in(NEW_OBJ)
            .rational_approximation(F64)?
            .finish(),
        0.5,
    );
    let tiny = q(1e-18);
    assert_eq!(
        (&tiny).result_in(NEW_OBJ).exponential_minus_one()?.finish(),
        tiny
    );
    let assignments = ["left", "right", "control"].map(|case| Replicate {
        case,
        replicate: 1,
        group: (case != "control").then_some("paired"),
    });
    let rng = Experiment::splitmix64(Seed::fixed(111), &assignments)?;
    let restored = Experiment::restore(&rng.checkpoint()?)?;
    assert_eq!(
        rng.stream("left", 1)?.describe(),
        restored.stream("left", 1)?.describe()
    );
    let left = rng.stream("left", 1)?.describe().seed;
    assert_eq!(left, rng.stream("right", 1)?.describe().seed);
    assert_ne!(left, rng.stream("control", 1)?.describe().seed);
    assert!(rng.stream("control", 2).is_err());
    let trial = Calibration {
        steps: 2,
        repeats: 3,
        deadline: Duration::from_secs(2),
    };
    let costs = |setup, step| {
        [Cost {
            setup: Duration::from_nanos(setup),
            step: Duration::from_nanos(step),
        }; 2]
    };
    let slow = costs(0, 20);
    let fast = costs(50, 5);
    let mut choices = [
        Alternative {
            key: "a",
            priority: 0,
            projection: Some(&slow),
        },
        Alternative {
            key: "b",
            priority: 0,
            projection: Some(&fast),
        },
    ];
    let answer = trial.select_alternative(&choices, &[2, 100], |_, _| Ok(|| Ok(())))?;
    assert_eq!(answer.chosen, "b");
    assert!(!answer.measured);
    choices[0].projection = None;
    let mut count = 0;
    let answer = trial.select_alternative(&choices, &[2, 100], |_, _| {
        count += 1;
        Ok(|| Ok(()))
    })?;
    assert!(answer.measured);
    assert_eq!(count, 12);
    Ok(())
}

pub fn transition() -> Result<()> {
    struct Aggregate(S, S);
    impl wishbone::types::State for Aggregate {
        fn validate_successor(&self, next: &Self) -> Result<()> {
            if next.0 != self.1 {
                return Err(wishbone::Error {
                    operation: "transition",
                    category: wishbone::Category::Constraint,
                    reason: wishbone::Reason::Mismatch,
                    detail: "expected simultaneous exchange".into(),
                    coordinate: vec![],
                    owner_coordinate: vec![],
                    branches: Box::default(),
                });
            }
            Ok(())
        }
    }
    impl wishbone::types::Sweep for Aggregate {
        type Population = Self;
        type Change = ();
        fn independent(&self) -> Result<Self> {
            Ok(Self(self.0, self.1))
        }
        fn apply_sweep(
            &mut self,
            mut propose: impl FnMut(&Self, u64) -> Result<Option<()>>,
        ) -> Result<()> {
            let mut next = Self(self.0, self.1);
            while propose(&next, 0)?.is_some() {
                std::mem::swap(&mut next.0, &mut next.1);
            }
            self.validate_successor(&next)?;
            *self = next;
            Ok(())
        }
    }
    use wishbone::types::State;
    let mut state = Aggregate(q(1.), q(2.));
    let mut one = Some(());
    let swapped = (&state)
        .result_in(NEW_OBJ)
        .sweep(|_, _| Ok(one.take()))?
        .finish();
    assert_eq!(swapped.0, q(2.));
    (&mut state)
        .result_in(SAME_OBJ)
        .transition(|s| Ok(Aggregate(s.1, s.0)))?
        .finish();
    assert_eq!(state.0, q(2.));
    assert!(
        (&mut state)
            .result_in(SAME_OBJ)
            .transition(|s| Ok(Aggregate(s.0, s.1)))
            .is_err()
    );
    assert_eq!(state.0, q(2.));
    Ok(())
}

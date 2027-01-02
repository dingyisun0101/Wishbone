//! Public-API checks shared by the test and benchmark procedures.
//! A timing belongs to the whole checked closure, including fixture construction.
//! Labels are joined to full receiver bounds and signatures in catalog.py.
use std::{hint::black_box, sync::OnceLock, time::Instant};
use wishbone::{Result, prelude::*, runtime::*};

static TIMED: OnceLock<bool> = OnceLock::new();

fn run(labels: &str, mut f: impl FnMut() -> Result<()>) {
    let mut sample = || {
        let start = Instant::now();
        let result = black_box(f());
        let ns = start.elapsed().as_nanos();
        result.unwrap_or_else(|e| panic!("{labels}: {e:?}"));
        ns
    };
    sample();
    let times = if *TIMED.get().unwrap() {
        (0..11).map(|_| sample()).collect::<Vec<_>>()
    } else {
        vec![]
    };
    println!("CATALOG\t{labels}\t{times:?}");
}

macro_rules! case {
    ($labels:expr, $body:block) => {
        run($labels, || {
            $body
            Ok(())
        })
    };
}

type S = Scalar<Real, F64>;
type V = Vector<Real, F64>;
type M = Matrix<Real, F64>;
type T = Tensor<Real, F64, 2>;
type F = Family<V>;
type Batch = Family<M, 3>;

fn axis() -> Axis {
    Axis::new(3, None)
}

macro_rules! real {
    ($x:literal) => {
        scalar!(Real, F64, $x)
    };
}

fn tensor() -> T {
    Tensor::new([axis(), axis()], Fill(real!(2.))).unwrap()
}

fn vector() -> V {
    Vector::new(axis(), Fill(real!(2.))).unwrap()
}

fn matrix() -> M {
    Matrix::new(axis(), axis(), Fill(real!(2.)), Property::GENERAL).unwrap()
}

fn family() -> F {
    Family::new(axis(), axis(), Fill(real!(2.))).unwrap()
}

fn batch() -> Batch {
    Family::new(axis(), [axis(), axis()], Fill(real!(2.))).unwrap()
}

const P: Pairing = Pairing::ALIGNED;
const ROLES: [Role; 2] = [Role::ROW, Role::COLUMN];
const MEMBERS: [Role; 2] = [Role::MEMBER, Role::COMPONENT];

mod analysis;
mod arithmetic;
mod assignments;
mod graphs;
mod objects;
#[cfg(feature = "realtime")]
mod realtime;
mod runtime_checks;
mod sampling;
mod scalars;

fn main() {
    let timed = std::env::args().any(|a| a == "--timed");
    TIMED.set(timed).unwrap();
    let managed = std::env::args().any(|a| a == "--managed");
    let label = if managed {
        "RuntimeConfig.start_managed"
    } else {
        "RuntimeConfig.start"
    };
    let cfg = runtime_checks::config();
    let start = Instant::now();
    let runtime = if managed {
        cfg.start_managed()
    } else {
        cfg.start()
    }
    .unwrap();
    let times = if timed {
        vec![start.elapsed().as_nanos()]
    } else {
        vec![]
    };
    println!("CATALOG\t{label}\t{times:?}");
    assert_eq!(runtime.cpu_threads(), 1);
    if managed {
        run(
            "RuntimeOwner.grant RuntimeOwner.allocation ExecutionScope.device ExecutionScope.memory_usage ExecutionScope.run ExecutionScope.statistics",
            || {
                let scope = runtime.grant(
                    Runtime::DEFAULT
                        .limit(CPU, threads(1))
                        .limit(RAM, mib(32))
                        .execute_on(CPU),
                    (),
                )?;
                assert!(scope.device().is_none());
                runtime.allocation(&scope).resize(CPU, threads(1))?.wait()?;
                let value = scope.run(|| Ok(vector()))?;
                assert!(scope.memory_usage().0 <= 32 << 20);
                let _ = black_box(scope.statistics());
                drop(value);
                Ok(())
            },
        );
        return;
    }
    #[cfg(feature = "realtime")]
    realtime::check();
    run(
        "Scalar.additive_identity Scalar.multiplicative_identity Scalar.numeric_order Scalar.within_tolerance Estimate.CorrelationTime Estimate.Variance Integral.CrossingPeriod Vector.new.estimate Vector.new.least_squares_fit Vector.new.trajectory_integral",
        analysis::statistics,
    );
    run(
        "Grid.coordinates Grid.spacing Grid.uniform Tridiagonal.factor Vector.new.conjugate_gradient Vector.new.grid_integral Vector.new.linear_system_solution Vector.slot.grid_laplacian Vector.slot.runge_kutta_step Vector.slot.tridiagonal_solution Matrix.new.symmetric_eigenpairs",
        analysis::solvers,
    );
    run(
        "Fourier.new Fourier.wave_numbers Vector.new.inverse_real_fourier_transform Vector.new.real_fourier_transform Vector.slot.fourier_transform",
        analysis::fourier,
    );
    run(
        "CellList.new CellList.rebuild CellList.describe CellList.visit_candidates Cartesian.pair_geometry Cartesian.displacement Cartesian.displacement_in_image Cartesian.distance Cartesian.image_after_crossings Cartesian.nearest_image Cartesian.new Cartesian.periods Cartesian.visit_neighbors DISTANCE_VERSION DegreeLimits.incident Search.Incident Matrix.new.periodic_sign_products degree_matching",
        analysis::spatial,
    );
    run(
        "PairSequence.fill_pairs PairSequence.pair_at PairSequence.pairs Random.indexed_pairs Random.lattice_pairs StepLaw.Fixed StepLaw.Mixture StepLaw.PowerRadius StepLaw.UniformRadius",
        analysis::pairs,
    );
    run(
        "Calibration.select_alternative Experiment.splitmix64 Experiment.stream Experiment.checkpoint Experiment.restore Scalar.binary_digit Rational.new Rational.new.rational_approximation Rational.slot.rational_arithmetic Rational.terms Scalar.slot.exponential_minus_one",
        analysis::declarations,
    );
    run(
        "Calculation.transition State.validate_successor Calculation.sweep Sweep.independent Sweep.apply_sweep",
        analysis::transition,
    );
    scalars::check();
    arithmetic::check();
    sampling::check();
    graphs::check();
    assignments::check();
    runtime_checks::check(runtime);
    objects::check();
}

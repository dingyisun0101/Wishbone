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
    Axis::new(3, None, None).unwrap()
}

macro_rules! real {
    ($x:literal) => {
        scalar!(Real, F64, $x).unwrap()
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

mod arithmetic;
mod assignments;
mod graphs;
mod objects;
mod runtime_checks;
mod sampling;
mod scalars;

fn main() {
    let timed = std::env::args().any(|a| a == "--timed");
    TIMED.set(timed).unwrap();
    let setup = std::env::args().any(|a| a == "--setup");
    let label = if setup {
        "Runtime.setup"
    } else {
        "RuntimeConfig.start"
    };
    let cfg = runtime_checks::config();
    let start = Instant::now();
    let runtime = if setup {
        Runtime::setup(cfg)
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
    if setup {
        return;
    }
    scalars::check();
    arithmetic::check();
    sampling::check();
    graphs::check();
    assignments::check();
    runtime_checks::check();
    objects::check();
}

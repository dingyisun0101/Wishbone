//! Physics models use the application’s Wishbone runtime. State transitions
//! evaluate immediately and commit only after the entire proposal succeeds.
//! Choose a consistent system of units or nondimensionalize all quantities.
#![doc = include_str!("../docs/readme/crates.md")]
#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod archive;
pub mod discrete;
mod dynamics;
pub mod fields;
/// Bonds and changes in particle connectivity.
pub mod network;
mod radial;
mod stochastic;
pub use dynamics::{Integrator, Motion, Particle, Population, Status};
/// Pair potentials and their distance windows.
pub mod interactions {
    pub use super::radial::{PairValue, RadialLaw, Window};
}
/// The underlying numerical library, including its process-wide runtime.
pub use wishbone;
use wishbone::{
    Category, Error, Reason, Result,
    analysis::Precision,
    prelude::*,
    spatial::{Cartesian, Point},
    types::{DType, State},
};
use {interactions::*, mechanics::*, network::*, thermal::*};

/// Essential model types and the corresponding Wishbone prelude.
pub mod prelude {
    pub use crate::{Integrator, Mass, Motion, Particle, Population, Quantity, Status, TimeStep};
    pub use wishbone::prelude::*;
}
/// A real quantity with the explicit component encoding T.
pub type Quantity<T> = Scalar<Real, T>;

fn invalid(detail: &'static str) -> Error {
    Error {
        operation: "physics",
        category: Category::Constraint,
        reason: Reason::OutOfRange,
        detail: detail.into(),
        coordinate: vec![],
        owner_coordinate: vec![],
        branches: Box::default(),
    }
}
fn require(ok: bool, why: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(invalid(why)) }
}
fn zero<T: DType>() -> Quantity<T> {
    Quantity::additive_identity()
}
fn one<T: DType>() -> Quantity<T> {
    Quantity::multiplicative_identity()
}
fn finite<T: DType>(v: Quantity<T>) -> Result<Quantity<T>> {
    require(v.is_finite(), "nonfinite physical quantity")?;
    Ok(v)
}
fn positive<T: DType>(v: Quantity<T>) -> Result<bool> {
    Ok(finite(v)?.numeric_order(&zero())?.is_gt())
}
fn nonnegative<T: DType>(v: Quantity<T>) -> Result<bool> {
    Ok(!finite(v)?.numeric_order(&zero())?.is_lt())
}
macro_rules! arithmetic {
    ($name:ident,$method:ident) => {
        fn $name<T: DType>(a: Quantity<T>, b: Quantity<T>) -> Result<Quantity<T>> {
            finite((&a).result_in(NEW_OBJ).$method(&b)?.finish())
        }
    };
}
arithmetic!(add, scalar_addition);
arithmetic!(sub, scalar_subtraction);
arithmetic!(mul, scalar_multiplication);
arithmetic!(div, scalar_division);
arithmetic!(pow, power);
fn neg<T: DType>(a: Quantity<T>) -> Result<Quantity<T>> {
    finite((&a).result_in(NEW_OBJ).additive_inverse()?.finish())
}
fn sqrt<T: DType>(a: Quantity<T>) -> Result<Quantity<T>> {
    finite((&a).result_in(NEW_OBJ).square_root()?.finish())
}
fn two<T: DType>() -> Result<Quantity<T>> {
    add(one(), one())
}
fn half<T: DType>(v: Quantity<T>) -> Result<Quantity<T>> {
    div(v, two()?)
}
fn count<T: DType>(mut n: usize) -> Result<Quantity<T>> {
    let mut value = zero();
    let mut place = one();
    while n > 0 {
        if n & 1 == 1 {
            value = add(value, place)?
        }
        n >>= 1;
        if n > 0 {
            place = add(place, place)?
        }
    }
    Ok(value)
}
macro_rules! parameter {
    ($name:ident,$description:literal,$test:ident) => {
        #[doc=$description]
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub struct $name<T: Precision>(pub(crate) Quantity<T>);
        impl<T: Precision> $name<T> {
            /// Validate and bind the physical role.
            pub fn new(value: Quantity<T>) -> Result<Self> {
                require($test(value)?, concat!("invalid ", stringify!($name)))?;
                Ok(Self(value))
            }
            /// The corresponding typed scalar.
            pub fn value(self) -> Quantity<T> {
                self.0
            }
        }
    };
}
parameter!(Mass, "Finite, strictly positive particle mass.", positive);
parameter!(
    TimeStep,
    "Finite, strictly positive time interval.",
    positive
);
/// Mechanical parameters, constraints and observables.
pub mod mechanics {
    pub use super::dynamics::{Boundary, Impulse, Kinetic};
    use super::*;
    parameter!(
        Stiffness,
        "Finite, nonnegative Hooke coefficient.",
        nonnegative
    );
}
/// Thermal bath parameters and velocity sampling.
pub mod thermal {
    pub use super::stochastic::{Bath, BathStep, VelocityLaw};
    use super::*;
    parameter!(
        FrictionRate,
        "Finite, nonnegative velocity relaxation rate.",
        nonnegative
    );
    parameter!(
        ThermalEnergy,
        "Finite, nonnegative thermal energy k_B T.",
        nonnegative
    );
}
fn position(i: usize, n: usize) -> Result<usize> {
    require(i > 0 && i <= n, "particle position outside the population")?;
    Ok(i - 1)
}
fn endpoints(pair: [usize; 2], n: usize) -> Result<(usize, usize)> {
    require(pair[0] != pair[1], "a pair requires distinct endpoints")?;
    Ok((position(pair[0], n)?, position(pair[1], n)?))
}
fn sum_squares<T: Precision, const N: usize>(p: Point<T, N>) -> Result<Quantity<T>> {
    p.into_iter()
        .try_fold(zero(), |total, x| add(total, mul(x, x)?))
}

use crate::{DType, Domain, Scalar, dtype::Op};
use std::marker::PhantomData;

/// How samples beyond a visible axis are interpreted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boundary(pub(super) Policy);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    Preserve,
    Periodic,
    Zero,
    Clamp,
    Reflect,
    Repeat,
}

impl Boundary {
    /// Keep the input wherever the full footprint would cross a boundary.
    pub const PRESERVE: Self = Self(Policy::Preserve);
    /// Wrap each displaced position independently along its axis.
    pub const PERIODIC: Self = Self(Policy::Periodic);
    /// Supply a typed zero for every sample outside the input.
    pub const ZERO: Self = Self(Policy::Zero);
    /// Extend by the nearest endpoint.
    pub const CLAMP: Self = Self(Policy::Clamp);
    /// Mirror about the endpoints, with period 2(n-1) for n > 1.
    pub const REFLECT_WITHOUT_REPEATING_ENDPOINTS: Self = Self(Policy::Reflect);
    /// Mirror about the two exterior half-steps, with period 2n.
    pub const REFLECT_WITH_REPEATED_ENDPOINTS: Self = Self(Policy::Repeat);

    /// Zero-based position on a nonempty visible axis. Use wide arithmetic
    /// before reducing even when the displacement is isize::MIN.
    pub(crate) fn position(self, a: i128, len: usize) -> Option<usize> {
        let n = len as i128;
        if (0..n).contains(&a) {
            return Some(a as usize);
        }
        Some(match self.0 {
            Policy::Preserve | Policy::Zero => return None,
            Policy::Periodic => a.rem_euclid(n),
            Policy::Clamp => a.clamp(0, n - 1),
            Policy::Reflect if n == 1 => 0,
            Policy::Reflect => {
                let period = 2 * (n - 1);
                let r = a.rem_euclid(period);
                r.min(period - r)
            }
            Policy::Repeat => {
                let r = a.rem_euclid(2 * n);
                r.min(2 * n - 1 - r)
            }
        } as usize)
    }
}

/// A symbolic neighborhood in the receiver's visible axis order.
#[derive(Clone, Copy, Debug)]
pub struct Neighborhood<D: Domain, T: DType, const N: usize>(pub(super) PhantomData<(D, T)>);
impl<D: Domain, T: DType, const N: usize> Neighborhood<D, T, N> {
    /// Sample at the given signed displacement from the current position.
    pub fn offset(&self, displacement: [isize; N]) -> Expression<D, T, N> {
        Expression(vec![Step::Sample(displacement)])
    }
}

/// Typed scalar formula built once and evaluated at each output position.
/// Reusing a subexpression repeats its arithmetic in the written order.
/// Constants must match the input domain and dtype.
///
/// ```compile_fail
/// use wishbone::prelude::*;
/// fn mismatch(x: &Tensor<Real, F32, 1>, k: &Scalar<Real, F64>) -> wishbone::Result<()> {
///     x.result_in(NEW_OBJ).map(|v| v.scalar_addition(k))?.finish();
///     Ok(())
/// }
/// ```
#[derive(Clone, Debug)]
pub struct Expression<D: Domain, T: DType, const N: usize>(pub(crate) Vec<Step<D, T, N>>);
#[derive(Clone, Copy, Debug)]
pub(crate) enum Step<D: Domain, T: DType, const N: usize> {
    Sample([isize; N]),
    Constant(Scalar<D, T>),
    Binary(Op),
    Function(crate::value_math::Function),
    Negate,
    Conjugate,
}
impl<D: Domain, T: DType, const N: usize> From<&Scalar<D, T>> for Expression<D, T, N> {
    fn from(k: &Scalar<D, T>) -> Self {
        Self(vec![Step::Constant(*k)])
    }
}
impl<D: Domain, T: DType, const N: usize> From<&Expression<D, T, N>> for Expression<D, T, N> {
    fn from(x: &Self) -> Self {
        x.clone()
    }
}
impl<D: Domain, T: DType, const N: usize> Expression<D, T, N> {
    fn binary(&self, op: Op, rhs: Self) -> Self {
        let mut code = Vec::with_capacity(self.0.len() + rhs.0.len() + 1);
        code.extend_from_slice(&self.0);
        code.extend(rhs.0);
        code.push(Step::Binary(op));
        Self(code)
    }
    /// Add a typed scalar or scalar expression.
    pub fn scalar_addition(&self, rhs: impl Into<Self>) -> Self {
        self.binary(Op::Add, rhs.into())
    }
    /// Subtract a typed scalar or scalar expression.
    pub fn scalar_subtraction(&self, rhs: impl Into<Self>) -> Self {
        self.binary(Op::Subtract, rhs.into())
    }
    /// Multiply by a typed scalar or scalar expression.
    pub fn scalar_multiplication(&self, rhs: impl Into<Self>) -> Self {
        self.binary(Op::Multiply, rhs.into())
    }
    /// Divide by a typed scalar or scalar expression.
    pub fn scalar_division(&self, rhs: impl Into<Self>) -> Self {
        self.binary(Op::Divide, rhs.into())
    }
    /// Negate this scalar expression.
    pub fn additive_inverse(&self) -> Self {
        let mut x = self.clone();
        x.0.push(Step::Negate);
        x
    }
    /// Conjugate this scalar expression.
    pub fn complex_conjugate(&self) -> Self {
        let mut x = self.clone();
        x.0.push(Step::Conjugate);
        x
    }
}

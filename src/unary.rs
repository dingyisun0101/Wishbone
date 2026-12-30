//! Common dtype-preserving transformations. The operation is selected once,
//! then shared by dense, compressed and borrowed receivers.
use crate::{DType, Domain, Result, Scalar, dtype::Op};

#[derive(Debug, Clone, Copy)]
pub(crate) enum Unary<D: Domain, T: DType> {
    Scale(Scalar<D, T>),
    Divide(Scalar<D, T>),
    Negate,
    Conjugate,
}
impl<D: Domain, T: DType> Unary<D, T> {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Scale(_) => "scale",
            Self::Divide(_) => "divide",
            Self::Negate => "negate",
            Self::Conjugate => "conjugate",
        }
    }
    pub(crate) fn binary(self) -> Option<(Op, Scalar<D, T>)> {
        match self {
            Self::Scale(k) => Some((Op::Multiply, k)),
            Self::Divide(k) => Some((Op::Divide, k)),
            _ => None,
        }
    }
    pub(crate) fn apply(self, x: Scalar<D, T>) -> Result<Scalar<D, T>> {
        match self {
            Self::Scale(k) => x.binary(Op::Multiply, k),
            Self::Divide(k) => x.binary(Op::Divide, k),
            Self::Negate => x.negated(),
            Self::Conjugate => x.conjugate(),
        }
    }
}
/// Identical grammar on tensors, mathematical wrappers and selections.
macro_rules! methods {
    ($value:ty,$result:ty) => {
        /// Multiply each entry by one scalar of the same domain and dtype.
        pub fn scale(self, factor: &$value) -> $result {
            self.unary(crate::unary::Unary::Scale(*factor))
        }
        /// Divide every entry by a scalar. Integer quotients must be exact.
        pub fn divide(self, divisor: &$value) -> $result {
            self.unary(crate::unary::Unary::Divide(*divisor))
        }
        /// Negate every component, reporting any unrepresentable integer.
        pub fn negate(self) -> $result {
            self.unary(crate::unary::Unary::Negate)
        }
        /// Conjugate complex entries. Real entries keep their bits.
        pub fn conjugate(self) -> $result {
            self.unary(crate::unary::Unary::Conjugate)
        }
    };
}
pub(crate) use methods;

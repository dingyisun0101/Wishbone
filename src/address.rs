//! Explicit one-based component addresses. Only mapped addresses consult
//! view lineage. No address names a physical storage offset.
use crate::selection::Lineage;
use crate::{
    Axis, Index, Indexer, Result,
    index::{flat, length, position},
};
use std::sync::Arc;

/// A one-based position per visible axis, in logical axis order.
#[derive(Debug, Clone, Copy)]
pub struct Canonical<const N: usize>(pub [usize; N]);

/// A one-based position with the last logical index varying fastest.
#[derive(Debug, Clone, Copy)]
pub struct Flat(pub usize);

/// One declared identity per visible axis. Matching keys in different sets are distinct.
#[derive(Debug, Clone, Copy)]
pub struct ByIndex<'a, const N: usize>(pub [&'a Index; N]);

/// One coordinate for an individual axis.
#[derive(Debug, Clone, Copy)]
pub enum Coordinate<'a> {
    /// The one-based position in the visible axis.
    Position(usize),
    /// A mathematical index belonging to the active set of this axis.
    Identity(&'a Index),
}
pub use Coordinate::{Identity, Position};

/// A position or a declared identity chosen independently on each axis.
#[derive(Debug, Clone, Copy)]
pub struct ByAxis<'a, const N: usize>(pub [Coordinate<'a>; N]);

/// Address via an explicit indexer. Its source order can differ from the target order.
#[derive(Debug, Clone, Copy)]
pub struct Mapped<'a, const N: usize, const S: usize>(pub &'a Indexer<N, S>, pub [&'a Index; S]);

/// A logical address checked against the receiver at access time. Construct with [Canonical], [Flat],
/// [ByIndex], [ByAxis] or [Mapped]. Raw positions and arrays do not select a style.
///
/// ```compile_fail
/// use wishbone::prelude::*;
/// fn ambiguous(m: &Matrix<Real,F64>) -> wishbone::Result<Scalar<Real,F64>> {
///     m.read_component([1,2])
/// }
/// ```
pub trait Address<const N: usize>: sealed::Resolve<N> {}
impl<const N: usize, A: sealed::Resolve<N>> Address<N> for A {}

// Keep the set of accepted representations closed. The lazy lineage check
// avoids constructing a view history for ordinary component accesses.
mod sealed {
    use super::*;
    pub struct Target<'a, const N: usize> {
        pub(super) axes: &'a [Axis; N],
        pub(super) lineage: &'a dyn Fn() -> Option<Arc<Lineage>>,
    }
    pub trait Resolve<const N: usize> {
        fn offset(self, target: Target<'_, N>) -> Result<usize>;
    }
}
use sealed::{Resolve, Target};
pub(crate) fn offset<const N: usize>(
    address: impl Address<N>,
    axes: &[Axis; N],
    lineage: impl Fn() -> Option<Arc<Lineage>>,
) -> Result<usize> {
    address.offset(Target {
        axes,
        lineage: &lineage,
    })
}
impl<const N: usize> Resolve<N> for Canonical<N> {
    fn offset(self, Target { axes, .. }: Target<'_, N>) -> Result<usize> {
        flat(axes, self.0)
    }
}
impl<const N: usize> Resolve<N> for Flat {
    fn offset(self, Target { axes, .. }: Target<'_, N>) -> Result<usize> {
        position(self.0, length(axes)?)
    }
}
impl<const N: usize> Resolve<N> for ByIndex<'_, N> {
    fn offset(self, target: Target<'_, N>) -> Result<usize> {
        ByAxis(self.0.map(Identity)).offset(target)
    }
}
impl<const N: usize> Resolve<N> for ByAxis<'_, N> {
    fn offset(self, Target { axes, .. }: Target<'_, N>) -> Result<usize> {
        length(axes)?;
        let mut offset = 0;
        for (axis, coord) in axes.iter().zip(self.0) {
            let k = match coord {
                Position(p) => position(p, axis.len)?,
                Identity(i) => axis.position(i)?,
            };
            offset = offset * axis.len + k;
        }
        Ok(offset)
    }
}
impl<const N: usize, const S: usize> Resolve<N> for Mapped<'_, N, S> {
    fn offset(self, target: Target<'_, N>) -> Result<usize> {
        self.0.component_offset(self.1, target.axes, target.lineage)
    }
}

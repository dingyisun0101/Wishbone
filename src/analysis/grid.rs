/// Placement of n samples in an interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nodes {
    /// Left endpoint included, right endpoint identified with it.
    Periodic,
    /// Finite volume centers, half a step from each endpoint.
    Centers,
    /// Interior Dirichlet nodes, one step from each endpoint.
    Interior,
    /// Both endpoints included.
    Closed,
}

use super::*;
/// A uniform coordinate grid with explicit placement of the nodes.
pub struct Grid<T: Precision> {
    axis: Axis,
    origin: T::Word,
    spacing: T::Word,
    nodes: Nodes,
}
impl<T: Precision> Grid<T> {
    /// Compute a positive spacing from finite, increasing bounds.
    pub fn uniform(axis: &Axis, lower: R<T>, upper: R<T>, nodes: Nodes) -> Result<Self> {
        let n = axis.len;
        cpu::<T, _>("grid.uniform", n, || {
            check(n > 0, "empty grid")?;
            let cells = match nodes {
                Nodes::Closed => n - 1,
                Nodes::Interior => n
                    .checked_add(1)
                    .ok_or_else(|| invalid("grid extent overflow"))?,
                _ => n,
            };
            check(cells > 0, "empty interval")?;
            let lower = lower.parts[0];
            let h = (upper.parts[0] - lower) / count::<T::Word>(cells)?;
            check(h.is_finite() && h > T::Word::zero(), "invalid spacing")?;
            let origin = match nodes {
                Nodes::Centers => lower + h / count::<T::Word>(2)?,
                Nodes::Interior => lower + h,
                _ => lower,
            };
            Ok(Self {
                axis: axis.clone(),
                origin,
                spacing: h,
                nodes,
            })
        })
    }
    /// Mesh width.
    pub fn spacing(&self) -> R<T> {
        r(self.spacing)
    }
    /// Coordinates in logical order. Use a pointwise map to sample a function.
    pub fn coordinates(&self) -> Result<V<T>> {
        cpu::<T, _>("grid.coordinates", self.axis.len, || {
            let mut x = crate::storage::buffer(self.axis.len)?;
            for i in 0..self.axis.len {
                x.push(self.origin + self.spacing * count::<T::Word>(i)?)
            }
            vector(&self.axis, x)
        })
    }
}
impl<T: Precision, S: Independent<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Quadrature on this grid with half weights at both closed endpoints.
    pub fn grid_integral(self, grid: &Grid<T>) -> Result<Output<R<T>>> {
        let _place = self.enter("grid_integral")?;
        let v = self.slot.get();
        v.data.observed("grid_integral", || {
            check(axis(v) == &grid.axis, "incompatible grid")?;
            let n = grid.axis.len;
            let get = |i| v.data.storage.get(i).parts[0];
            let mut total = (0..n).map(get).sum::<T::Word>();
            if grid.nodes == Nodes::Closed {
                total -= (get(0) + get(n - 1)) / count::<T::Word>(2)?
            }
            let value = total * grid.spacing;
            check(value.is_finite(), "nonfinite integral")?;
            Ok(Output::ready(r(value)))
        })
    }
}
impl<T: Precision, S: Slot<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Centered second difference with periodic or zero Dirichlet boundary values.
    pub fn grid_laplacian(self, grid: &Grid<T>) -> Result<Next<Real, T, S>> {
        self.step("grid_laplacian", |v| {
            v.data.observed("grid_laplacian", || {
                check(
                    axis(v) == &grid.axis
                        && matches!(grid.nodes, Nodes::Periodic | Nodes::Interior),
                    "incompatible grid or unspecified boundary",
                )?;
                let n = grid.axis.len;
                let get = |i| v.data.storage.get(i).parts[0];
                let edge = |i| {
                    if grid.nodes == Nodes::Periodic {
                        get(i)
                    } else {
                        T::Word::zero()
                    }
                };
                let mut out = crate::storage::buffer(n)?;
                let h2 = grid.spacing * grid.spacing;
                check(
                    h2.is_finite() && h2 > T::Word::zero(),
                    "unrepresentable squared spacing",
                )?;
                for i in 0..n {
                    let left = if i > 0 { get(i - 1) } else { edge(n - 1) };
                    let right = if i + 1 < n { get(i + 1) } else { edge(0) };
                    out.push(((left - get(i)) + (right - get(i))) / h2)
                }
                retain::<_, _, S>(v, vector(&grid.axis, out)?)
            })
        })
    }
}

//! Euclidean geometry and deterministic selection on one-based point positions.
//! A point is a fixed-length tuple of typed real coordinates.
mod blossom;
mod distance;
mod geometry;
mod matching;
mod neighbors;
use crate::{
    analysis::{Precision, check, cpu, invalid, r, space},
    destination::{Independent, Output},
    *,
};
pub use distance::DISTANCE_VERSION;
pub(crate) use geometry::Coordinate;
use geometry::{CoordinateSpace, GeometryError};
pub use matching::{DegreeLimits, MatchingRule};
use matching::{MatchingError, PairMatcher};
pub use neighbors::PairMode;
use neighbors::{Pair, PairBuffer};

/// An ordered candidate in a degree-constrained matching problem.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    /// One-based vertex positions. Self-loops are invalid.
    pub endpoints: [usize; 2],
    /// Directed or unordered.
    pub mode: PairMode,
}
/// Choose ranked occurrences, including parallel edges, in the original order.
/// The maximum-cardinality rule breaks ties lexicographically by input priority.
pub fn degree_matching(
    limits: &[DegreeLimits],
    ranked: &[Candidate],
    rule: MatchingRule,
) -> Result<Vec<bool>> {
    cpu::<Usize, _>("degree_matching", ranked.len(), || {
        let bytes =
            PairMatcher::storage_bytes(rule, limits.len(), ranked.len()).map_err(invalid)?;
        let _scratch = space::<u8>(bytes, 1)?;
        let _pairs = space::<Pair>(ranked.len(), 1)?;
        let pairs = ranked
            .iter()
            .map(|c| {
                let [a, b] = c.endpoints;
                check(
                    a > 0 && b > 0 && a <= limits.len() && b <= limits.len(),
                    "endpoint outside the vertex set",
                )?;
                c.mode
                    .pair(a - 1, b - 1)
                    .ok_or_else(|| invalid("self-loop"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut solver = PairMatcher::bounded(rule, limits.len(), ranked.len()).map_err(invalid)?;
        Ok(solver
            .select(rule, limits, &pairs)
            .map_err(invalid)?
            .to_vec())
    })
}
/// A position or displacement with a fixed number of real coordinates.
pub type Point<T, const N: usize> = [Scalar<Real, T>; N];
/// Signed number of periods in each coordinate.
pub type Image<const N: usize> = [Scalar<Real, I64>; N];
/// An open space or an orthorhombic periodic cell.
#[derive(Clone, Copy, Debug)]
pub struct Cartesian<T: Precision, const N: usize>(CoordinateSpace<N, T::Word>);
/// Enumeration strategy. The indexed and exhaustive variants preserve the same order.
pub enum Search {
    /// Project onto the first coordinate and test only candidates in range.
    Indexed,
    /// Visit every pair.
    Exhaustive,
    /// Unordered pairs containing the given one-based point.
    Incident(usize),
}
/// A pair at or below the requested cutoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact<T: DType, const N: usize> {
    /// One-based endpoints.
    pub endpoints: [usize; 2],
    /// Offset from first to second.
    pub displacement: Point<T, N>,
    /// Euclidean norm of the offset.
    pub distance: Scalar<Real, T>,
}
fn unpack<T: DType, const N: usize>(x: Point<T, N>) -> [T::Word; N] {
    x.map(|v| v.parts[0])
}
impl<T: Precision<Word: Coordinate>, const N: usize> Cartesian<T, N> {
    /// Positive periods for a rectangular cell, or None for open space.
    pub fn new(periods: Option<Point<T, N>>) -> Result<Self> {
        cpu::<T, _>("cartesian.new", N, || {
            match periods {
                Some(x) => CoordinateSpace::periodic(unpack(x)),
                None => CoordinateSpace::open(),
            }
            .map(Self)
            .map_err(invalid)
        })
    }
    /// Validated side lengths, absent for open space.
    pub fn periods(&self) -> Option<Point<T, N>> {
        self.0.periods().map(|x| x.map(r))
    }
    /// Nearest-image offset, preserving the orientation at half-period ties.
    pub fn displacement(&self, from: Point<T, N>, to: Point<T, N>) -> Result<Point<T, N>> {
        cpu::<T, _>("displacement", N, || {
            self.0
                .displacement(unpack(from), unpack(to))
                .map(|v| v.map(r))
                .map_err(invalid)
        })
    }
    /// Nearest-image distance.
    pub fn distance(&self, from: Point<T, N>, to: Point<T, N>) -> Result<Scalar<Real, T>> {
        cpu::<T, _>("distance", N, || {
            self.0
                .distance(unpack(from), unpack(to))
                .map(r)
                .map_err(invalid)
        })
    }
    /// Visit pairs within the closed cutoff, in stable endpoint order. Callback errors stop iteration.
    pub fn visit_neighbors(
        &self,
        points: &[Point<T, N>],
        radius: Scalar<Real, T>,
        mode: PairMode,
        search: Search,
        mut visitor: impl FnMut(Contact<T, N>) -> Result<()>,
    ) -> Result<()> {
        cpu::<T, _>("visit_neighbors", points.len(), || {
            let _coords = space::<[T::Word; N]>(points.len(), 1)?;
            let x: Vec<_> = points.iter().copied().map(unpack).collect();
            let list = self.0.neighbors(&x, radius.parts[0]).map_err(invalid)?;
            let mut visit = |item: neighbors::Neighbor<N, T::Word>| {
                visitor(Contact {
                    endpoints: item.pair.endpoints().map(|i| i + 1),
                    distance: r(item.distance),
                    displacement: item.displacement.map(r),
                })
            };
            match search {
                Search::Exhaustive => list.pairs(mode).try_for_each(visit),
                Search::Incident(i) => {
                    check(
                        i > 0 && mode == PairMode::Unordered,
                        "expected one-based incident position and unordered pairs",
                    )?;
                    list.incident(i - 1)
                        .ok_or_else(|| invalid("position outside the point set"))?
                        .try_for_each(visit)
                }
                Search::Indexed => {
                    let bytes = PairBuffer::<T::Word>::storage_bytes(x.len()).map_err(invalid)?;
                    let _work = space::<u8>(bytes, 1)?;
                    let mut work = PairBuffer::new(x.len()).map_err(invalid)?;
                    for item in list.indexed_pairs(mode, &mut work).map_err(invalid)? {
                        visit(item)?
                    }
                    Ok(())
                }
            }
        })
    }
}
impl<const N: usize> Cartesian<F64, N> {
    /// Winding of the nearest image of the second point relative to the first.
    pub fn nearest_image(&self, from: Point<F64, N>, to: Point<F64, N>) -> Result<Image<N>> {
        cpu::<F64, _>("nearest_image", N, || {
            self.0
                .nearest_image(unpack(from), unpack(to))
                .map(|v| v.map(r))
                .map_err(invalid)
        })
    }
    /// Track a particular image when coordinates wrap across the periodic boundary.
    pub fn image_after_crossings(
        &self,
        image: Image<N>,
        from: Image<N>,
        to: Image<N>,
    ) -> Result<Image<N>> {
        cpu::<F64, _>("image_after_crossings", N, || {
            self.0
                .image_after_crossings(unpack(image), unpack(from), unpack(to))
                .map(|v| v.map(r))
                .map_err(invalid)
        })
    }
    /// Offset in the specified image, even when it is no longer the nearest.
    pub fn displacement_in_image(
        &self,
        from: Point<F64, N>,
        to: Point<F64, N>,
        image: Image<N>,
    ) -> Result<Point<F64, N>> {
        cpu::<F64, _>("displacement_in_image", N, || {
            self.0
                .displacement_in_image(unpack(from), unpack(to), unpack(image))
                .map(|v| v.map(r))
                .map_err(invalid)
        })
    }
}

impl<S: Independent<Matrix<Real, I32>>> Calculation<Matrix<Real, I32>, S> {
    /// Sum of sign products in the two positive lattice directions per lag,
    /// starting at lag zero, on a periodic square of side at least three.
    pub fn periodic_sign_products(self, lags: usize) -> Result<Output<Vector<Real, I32>>> {
        let _placement = self.enter("periodic_sign_products")?;
        let a = self.slot.get();
        a.data.observed("periodic_sign_products", || {
            let [rows, cols] = &a.data.axes;
            let n = rows.len;
            check(
                n >= 3 && n == cols.len && lags > 0 && lags <= n && n * n <= i32::MAX as usize / 2,
                "invalid lattice shape or lag extent",
            )?;
            let get = |i| a.data.storage.get(i).parts[0];
            check(
                (0..n * n).all(|i| matches!(get(i), 1 | -1)),
                "expected unit signs",
            )?;
            let mut sums = crate::storage::buffer(lags)?;
            for k in 0..lags {
                let total = (0..n * n)
                    .map(|i| {
                        get(i)
                            * (get(i / n * n + (i % n + k) % n)
                                + get(((i / n + k) % n) * n + i % n))
                    })
                    .sum::<i32>();
                sums.push(r::<I32>(total));
            }
            Ok(Output::ready(Vector::new(
                Axis::new(lags, None, None)?,
                Values(sums),
            )?))
        })
    }
}

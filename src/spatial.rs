//! Euclidean geometry and deterministic selection on one-based point positions.
//! A point is a fixed-length tuple of typed real coordinates.
use crate::accelerator::Route;
mod blossom;
mod cells;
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
    /// Declare positive periods for a rectangular cell, or None for open
    /// space. No numerical buffers or execution resources are acquired.
    pub fn new(periods: Option<Point<T, N>>) -> Result<Self> {
        match periods {
            Some(x) => CoordinateSpace::periodic(unpack(x)),
            None => CoordinateSpace::open(),
        }
        .map(Self)
        .map_err(invalid)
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
        let _placement = self.enter(Route::Host("periodic_sign_products"))?;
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
                Axis::new(lags, None),
                Values(sums),
            )?))
        })
    }
}

impl<const N: usize> Cartesian<F64, N> {
    /// Batch nearest-image displacements and distances for the given ordered
    /// endpoint occurrences. Positions start at one. Repeated occurrences
    /// stay distinct. Explicit GPU placement requires the CUDA feature.
    pub fn pair_geometry(
        &self,
        points: &[Point<F64, N>],
        pairs: &[[usize; 2]],
        placement: Execution,
    ) -> Result<Vec<Contact<F64, N>>> {
        crate::runtime::run("pair_geometry", None, F64::NAME, pairs.len(), || {
            let _place =
                crate::accelerator::enter(Some(placement), Route::Algebra("pair_geometry"))?;
            let _space = space::<Contact<F64, N>>(pairs.len(), 1)?;
            for (i, pair) in pairs.iter().enumerate() {
                if pair[0] == pair[1]
                    || pair.iter().any(|&j| {
                        j == 0 || j > points.len() || points[j - 1].iter().any(|s| !s.is_finite())
                    })
                {
                    return Err(invalid("invalid pair endpoint or coordinates").at(vec![i + 1]));
                }
            }
            let mut out = crate::storage::buffer(pairs.len())?;
            #[cfg(feature = "cuda")]
            if placement.required() && !pairs.is_empty() {
                let stride = N
                    .checked_add(1)
                    .ok_or_else(|| Error::capacity("pair_geometry"))?;
                let width = N
                    .checked_mul(2)
                    .ok_or_else(|| Error::capacity("pair_geometry"))?;
                let size = pairs
                    .len()
                    .checked_mul(stride)
                    .ok_or_else(|| Error::capacity("pair_geometry"))?;
                let _scratch = space::<Scalar<Real, F64>>(size, 3)?;
                let mut coordinates = crate::storage::buffer(
                    pairs
                        .len()
                        .checked_mul(width)
                        .ok_or_else(|| Error::capacity("pair_geometry"))?,
                )?;
                for &[i, j] in pairs {
                    coordinates.extend_from_slice(&points[i - 1]);
                    coordinates.extend_from_slice(&points[j - 1]);
                }
                let periods = self.periods().unwrap_or([Scalar::zero(); N]);
                let result = crate::accelerator::dispatch::<Real, F64, Real>(
                    wishbone_cuda::Op::Cartesian,
                    [pairs.len(), width, stride, 1],
                    &coordinates,
                    &periods,
                    size,
                )?;
                for (i, (&endpoints, row)) in
                    pairs.iter().zip(result.chunks_exact(stride)).enumerate()
                {
                    if !row.iter().all(Scalar::is_finite) {
                        return Err(invalid("nonfinite pair geometry").at(vec![i + 1]));
                    }
                    out.push(Contact {
                        endpoints,
                        displacement: std::array::from_fn(|j| row[j]),
                        distance: row[N],
                    });
                }
                return Ok(out);
            }
            for (i, &endpoints) in pairs.iter().enumerate() {
                let [a, b] = endpoints.map(|j| unpack(points[j - 1]));
                let displacement = self
                    .0
                    .displacement(a, b)
                    .map_err(|e| invalid(e).at(vec![i + 1]))?;
                let distance = <f64 as Coordinate>::length(displacement);
                if !distance.is_finite() {
                    return Err(invalid("nonfinite pair geometry").at(vec![i + 1]));
                }
                out.push(Contact {
                    endpoints,
                    displacement: displacement.map(r),
                    distance: r(distance),
                });
            }
            Ok(out)
        })
    }
}

/// A reusable cell-linked list for open, axis-aligned domains. Boundary cells
/// contain any exterior points. Candidates still require an exact distance test.
pub struct CellList<T: Precision, const N: usize> {
    index: cells::SpatialIndex<T::Word>,
    _grid: crate::memory::Claim,
    occupants: Option<(usize, crate::memory::Claim)>,
}
/// Immutable description of a sparse Cartesian cell list.
pub struct Cells<T: Precision, const N: usize> {
    /// Declared coordinate interval.
    pub bounds: [Point<T, N>; 2],
    /// Maximum cell width.
    pub width: Scalar<Real, T>,
    /// Number of cells per coordinate.
    pub shape: [usize; N],
    /// Logical cell count, including empty cells.
    pub cells: usize,
    /// Number of currently indexed points.
    pub points: usize,
}
impl<T: Precision, const N: usize> CellList<T, N> {
    /// Prepare a grid, storing only occupied cells and their neighbors' relative offsets.
    pub fn new(lower: Point<T, N>, upper: Point<T, N>, width: Scalar<Real, T>) -> Result<Self> {
        cpu::<T, _>("cell_list.new", N, || {
            check(N > 0, "empty cell dimension")?;
            let offsets = (0..N)
                .try_fold(1usize, |v, _| v.checked_mul(3))
                .filter(|&n| n <= 65536)
                .unwrap_or(0);
            let _grid = space::<usize>(N + 4, offsets + 6)?;
            let index = cells::SpatialIndex::new(&unpack(lower), &unpack(upper), width.parts[0])
                .map_err(invalid)?;
            Ok(Self {
                index,
                _grid,
                occupants: None,
            })
        })
    }
    /// Rebuild in the supplied point order. All validation precedes mutation.
    pub fn rebuild(&mut self, points: &[Point<T, N>]) -> Result<()> {
        cpu::<T, _>("cell_list.rebuild", points.len(), || {
            let _temp = space::<Point<T, N>>(points.len(), 1)?;
            let reserved = if self
                .occupants
                .as_ref()
                .is_none_or(|(n, _)| *n < points.len())
            {
                Some((points.len(), space::<usize>(points.len(), 16)?))
            } else {
                None
            };
            let x: Vec<_> = points.iter().copied().flat_map(unpack).collect();
            self.index.rebuild(&x, points.len()).map_err(invalid)?;
            if reserved.is_some() {
                self.occupants = reserved;
            }
            Ok(())
        })
    }
    /// Inspect the grid definition and current population.
    pub fn describe(&self) -> Cells<T, N> {
        debug_assert_eq!(self.index.dimension(), N);
        Cells {
            bounds: [self.index.min(), self.index.max()].map(|x| std::array::from_fn(|i| r(x[i]))),
            width: r(self.index.cell_width()),
            shape: std::array::from_fn(|i| self.index.cells_per_axis()[i]),
            cells: self.index.logical_cell_count(),
            points: self.index.point_count(),
        }
    }
    /// Visit each unordered pair in equal or adjacent cells once. Endpoint positions start at one.
    pub fn visit_candidates(&self, mut visit: impl FnMut([usize; 2])) -> Result<()> {
        cpu::<T, _>("visit_candidates", self.index.point_count(), || {
            self.index
                .for_each_candidate_pair(|i, j| visit([i.min(j) + 1, i.max(j) + 1]));
            Ok(())
        })
    }
}

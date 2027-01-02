//! Exact comparison of squared Euclidean distances on a visible vector family.
use crate::accelerator::Route;
use crate::{
    Axis, Binary, Calculation, Coordinate, DType, Domain, EdgeIds, Endpoint, Error, Family,
    GraphRecords, Incidence, IndexSet, Interpretation, ObjectId, Real, Result, Runtime, Scalar,
    TensorSource, Undirected, Vector, VertexIds, View,
    destination::{Independent, Output},
    encoding::{Magnitude, split},
    graph::{GraphInput, constraint},
    index::{length, position},
    memory::{Allocation, Claim},
    runtime::run,
    storage::buffer,
};
use num_bigint::BigInt;
use std::ops::Bound;

/// Metric used for neighborhood selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Distance {
    /// Euclidean distance on all real and imaginary components.
    EUCLIDEAN,
}

/// A frozen relation on a complete visible axis, including isolated members.
#[derive(Debug)]
pub struct UnorderedPairs {
    id: ObjectId,
    pub(crate) axis: Axis,
    pub(crate) pairs: Allocation<[usize; 2]>,
}

/// Description of a relation at the time of selection.
#[derive(Debug)]
pub struct PairInfo<'a> {
    /// Identity of this relation.
    pub id: ObjectId,
    /// Membership in enumeration order.
    pub axis: &'a Axis,
    /// Number of distinct unordered pairs.
    pub count: usize,
}

impl UnorderedPairs {
    pub(crate) fn restore(axis: Axis, pairs: Vec<[usize; 2]>) -> Result<Self> {
        if pairs.iter().any(|&[a, b]| a >= b || b >= axis.len) || !pairs.is_sorted_by(|a, b| a < b)
        {
            return Err(constraint("expected distinct ordered pairs on this axis"));
        }
        Ok(Self {
            id: ObjectId::fresh(),
            axis,
            pairs: Allocation::from_vec(pairs)?,
        })
    }
    /// Inspect the retained membership, identity and pair count.
    pub fn describe(&self) -> PairInfo<'_> {
        PairInfo {
            id: self.id,
            axis: &self.axis,
            count: self.pairs.len(),
        }
    }
    fn coordinate(&self, k: usize) -> Coordinate<'_> {
        match self.axis.describe().indices {
            Some(members) => Coordinate::Identity(&members[k]),
            None => Coordinate::Position(k + 1),
        }
    }
    /// Enumerate all neighbors of a valid member in increasing visible order.
    pub fn neighbors(
        &self,
        member: Coordinate<'_>,
    ) -> Result<impl Iterator<Item = Coordinate<'_>> + '_> {
        let k = match member {
            Coordinate::Position(i) => position(i, self.axis.len)?,
            Coordinate::Identity(i) => self.axis.position(i)?,
        };
        Ok(self
            .pairs
            .iter()
            .take_while(move |p| p[0] <= k)
            .filter_map(move |&[i, j]| {
                if j == k {
                    Some(self.coordinate(i))
                } else if i == k {
                    Some(self.coordinate(j))
                } else {
                    None
                }
            }))
    }
}

/// Canonical traversal of the selected pairs.
pub struct PairIter<'a> {
    relation: &'a UnorderedPairs,
    entries: std::slice::Iter<'a, [usize; 2]>,
}
impl<'a> Iterator for PairIter<'a> {
    type Item = (Coordinate<'a>, Coordinate<'a>);
    fn next(&mut self) -> Option<Self::Item> {
        self.entries
            .next()
            .map(|&[i, j]| (self.relation.coordinate(i), self.relation.coordinate(j)))
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.entries.size_hint()
    }
}
impl ExactSizeIterator for PairIter<'_> {}
impl<'a> IntoIterator for &'a UnorderedPairs {
    type Item = (Coordinate<'a>, Coordinate<'a>);
    type IntoIter = PairIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        PairIter {
            relation: self,
            entries: self.pairs.iter(),
        }
    }
}

// A component equals sign * magnitude * 2^exponent. Removing trailing
// zeros keeps the common unit as large as the inputs permit.
#[derive(Clone, Copy)]
struct Component {
    negative: bool,
    magnitude: u128,
    exponent: i32,
}
impl Component {
    fn narrow(self, unit: i32) -> i64 {
        if self.magnitude == 0 {
            return 0;
        }
        let value = (self.magnitude << (self.exponent - unit)) as i64;
        if self.negative { -value } else { value }
    }
    fn wide(self, unit: i32) -> BigInt {
        if self.magnitude == 0 {
            return BigInt::ZERO;
        }
        let value = BigInt::from(self.magnitude) << ((self.exponent - unit) as usize);
        if self.negative { -value } else { value }
    }
}

// All coordinates have the same power-of-two unit. In this representation
// subtraction, squaring, comparison and the pruning test are exact.
fn search<D: Domain, T: DType>(
    v: View<'_, D, T, 2>,
    lower: Bound<&Scalar<Real, T>>,
    upper: Bound<&Scalar<Real, T>>,
) -> Result<UnorderedPairs> {
    let [members, components] = &v.plan.axes;
    let n = members.len;
    let width = components
        .len
        .checked_mul(D::COUNT)
        .ok_or_else(|| Error::capacity("distance"))?;
    let count = n
        .checked_mul(width)
        .ok_or_else(|| Error::capacity("distance"))?;
    let mut unit = i32::MAX;
    let mut end = i32::MIN;
    let mut encode = |word| -> Result<Component> {
        let (negative, magnitude) = split(T::FORMAT, T::bits(word));
        let Magnitude::Finite(mut magnitude, mut exponent) = magnitude else {
            return Err(Error::new(
                "unordered_pairs_by_distance",
                crate::Category::Arithmetic,
                crate::Reason::OutOfRange,
                "nonfinite distance input",
            ));
        };
        if magnitude != 0 {
            let zeros = magnitude.trailing_zeros();
            magnitude >>= zeros;
            exponent += zeros as i32;
            unit = unit.min(exponent);
            end = end.max(exponent + 128 - magnitude.leading_zeros() as i32);
        }
        Ok(Component {
            negative,
            magnitude,
            exponent,
        })
    };
    let mut endpoint = |b: Bound<&Scalar<Real, T>>| -> Result<_> {
        let (value, included) = match b {
            Bound::Unbounded => return Ok(None),
            Bound::Included(x) => (x, true),
            Bound::Excluded(x) => (x, false),
        };
        let m = encode(value.parts[0])?;
        if m.negative && m.magnitude != 0 {
            return Err(constraint("negative distance bound"));
        }
        Ok(Some((m, included)))
    };
    let lo = endpoint(lower)?;
    let hi = endpoint(upper)?;
    let mut data = buffer(count)?; // Fixed coordinate count, independent of the number of pairs.
    for i in 0..length(&v.plan.axes)? {
        for &word in v.get(i).parts.as_ref() {
            data.push(
                encode(word)
                    .map_err(|e| e.at(vec![1 + i / components.len, 1 + i % components.len]))?,
            );
        }
    }
    // Charge this vector as live before requesting the temporary workspace.
    let data = Allocation::from_vec(data)?;
    let bits = end.saturating_sub(unit).max(0) as usize;
    let per_component = if bits <= 63 {
        size_of::<i64>()
    } else {
        size_of::<BigInt>() + bits.div_ceil(64) * 8
    };
    let scratch = count
        .checked_mul(per_component)
        .and_then(|s| s.checked_add(n.checked_mul(size_of::<usize>())?))
        .ok_or_else(|| Error::capacity("distance"))?;
    let workspace = Claim::workspace::<u8>(scratch)?;
    let found = if bits <= 63 {
        // Even opposite extremes fit an unsigned 64-bit difference.
        // Every squared bound is strictly below u128::MAX. Once a sum
        // saturates it exceeds every finite bound in this branch.
        let square = |(m, inc): (Component, bool)| {
            let v = m.narrow(unit) as u128;
            (v * v, inc)
        };
        let mut coords = buffer(count)?;
        coords.extend(data.iter().map(|m| m.narrow(unit)));
        drop(data);
        sweep(
            n,
            width,
            &coords,
            lo.map(square),
            hi.map(square),
            |sum: &mut u128, a, b| {
                let delta = u128::from(a.abs_diff(*b));
                *sum = sum.saturating_add(delta * delta);
            },
        )?
    } else {
        let square = |(m, inc): (Component, bool)| {
            let v = m.wide(unit);
            (&v * &v, inc)
        };
        let mut coords = buffer(count)?;
        coords.extend(data.iter().map(|m| m.wide(unit)));
        drop(data);
        sweep(
            n,
            width,
            &coords,
            lo.map(square),
            hi.map(square),
            |sum: &mut BigInt, a, b| {
                let delta = a - b;
                *sum += &delta * &delta;
            },
        )?
    };
    drop(workspace);
    UnorderedPairs::restore(members.clone(), found)
}

fn sweep<C: Ord, Q: Ord + Default>(
    n: usize,
    width: usize,
    data: &[C],
    lower: Option<(Q, bool)>,
    upper: Option<(Q, bool)>,
    accumulate: impl Fn(&mut Q, &C, &C),
) -> Result<Vec<[usize; 2]>> {
    if let (Some((a, _)), Some((b, _))) = (&lower, &upper)
        && a > b
    {
        return Err(constraint("reversed distance bounds"));
    }
    let too_far = |s: &Q| {
        upper
            .as_ref()
            .is_some_and(|(b, included)| s > b || !included && s == b)
    };
    let too_close = |s: &Q| {
        lower
            .as_ref()
            .is_some_and(|(b, included)| s < b || !included && s == b)
    };
    let mut found = Vec::new();
    if n < 2 || (width == 0 && (too_close(&Q::default()) || too_far(&Q::default()))) {
        return Ok(found);
    }

    let mut order = buffer(n)?;
    order.extend(0..n);
    let sorted = width != 0 && upper.is_some();
    if sorted {
        order.sort_unstable_by(|&a, &b| data[a * width].cmp(&data[b * width]));
    }
    let runtime = Runtime::active()?;
    for (p, &a) in order.iter().enumerate() {
        'candidate: for &b in &order[p + 1..] {
            let mut sum = Q::default();
            for k in 0..width {
                accumulate(&mut sum, &data[a * width + k], &data[b * width + k]);
                if too_far(&sum) {
                    // No later first coordinate can be nearer to a.
                    if k == 0 && sorted {
                        break 'candidate;
                    }
                    continue 'candidate;
                }
            }
            if !too_close(&sum) {
                if found.len() == found.capacity() {
                    let grow = found.len().clamp(1, 16384);
                    runtime.check_size::<[usize; 2]>("distance", found.len() + grow)?;
                    found
                        .try_reserve_exact(grow)
                        .map_err(|_| Error::capacity("distance"))?;
                }
                found.push([a.min(b), a.max(b)]);
            }
        }
    }
    if sorted {
        found.sort_unstable();
    }
    Ok(found)
}

impl<D: Domain, T: DType, B: TensorSource<D, T, 2>, S: Independent<Family<Vector<D, T>, 2, B>>>
    Calculation<Family<Vector<D, T>, 2, B>, S>
{
    /// Select pairs by comparing the exact distance of the stored components.
    pub fn unordered_pairs_by_distance(
        self,
        Distance::EUCLIDEAN: Distance,
        lower: Bound<&Scalar<Real, T>>,
        upper: Bound<&Scalar<Real, T>>,
    ) -> Result<Output<UnorderedPairs>> {
        let op = "unordered_pairs_by_distance";
        let _scope = self.enter(Route::Host(op))?;
        let v = self.slot.get().as_tensor();
        run(
            op,
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || search(v, lower, upper).map(Output::ready),
        )
    }
}

impl GraphInput<Undirected, Binary> for &UnorderedPairs {
    fn records(self, rule: Interpretation) -> Result<GraphRecords> {
        let Interpretation::UNORDERED_PAIRS(vertices, edges) = rule else {
            return Err(constraint("pair interpretation required"));
        };
        let vertices = match (vertices, self.axis.set_id(), self.axis.describe().indices) {
            (VertexIds::FROM_AXIS, Some(id), Some(members)) => {
                IndexSet::with_id(id, members.iter().map(|m| m.describe().key.clone()))?
            }
            (VertexIds::ByPosition(set), None, _) if set.members().len() == self.axis.len => set,
            _ => return Err(constraint("incompatible vertex identities")),
        };
        let fresh = |n| IndexSet::new(1..=i64::try_from(n).map_err(|_| Error::capacity("pairs"))?);
        let edges = match edges {
            EdgeIds::FRESH => fresh(self.pairs.len())?,
            EdgeIds::Ordered(set)
                if set.id != vertices.id && set.members().len() == self.pairs.len() =>
            {
                set
            }
            _ => return Err(constraint("incompatible edge identities")),
        };
        let count = self
            .pairs
            .len()
            .checked_mul(2)
            .ok_or_else(|| Error::capacity("pairs"))?;
        let occurrences = fresh(count)?;
        let mut rows = buffer(count)?;
        for (j, pair) in self.pairs.iter().enumerate() {
            for (k, &i) in pair.iter().enumerate() {
                rows.push(Incidence {
                    vertex: vertices.members()[i].clone(),
                    edge: edges.members()[j].clone(),
                    index: occurrences.members()[rows.len()].clone(),
                    position: k + 1,
                    role: Endpoint::Undirected,
                });
            }
        }
        Ok(GraphRecords::new(vertices, edges, rows))
    }
}

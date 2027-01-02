//! Categorical assignments and exact grouped frequencies.
use crate::accelerator::Route;
use crate::{
    family::Axes,
    index::{length, mismatch},
    memory::Allocation,
    *,
};
/// Identity-valued storage. Ordinals are private to the owner.
#[derive(Debug)]
pub struct Identities<const N: usize> {
    pub(crate) axes: [Axis; N],
    pub(crate) categories: Axis,
    pub(crate) ordinals: Allocation<usize>,
}
/// Category support and one existing index per membership coordinate.
pub struct Assignments<'a, V>(pub &'a Axis, pub Values<V>);

pub(crate) fn membership<const N: usize>(
    members: Axes,
    axes: Axes,
    categories: &Axis,
) -> Result<[Axis; N]> {
    if N == 0 || !axes.0.is_empty() || categories.describe().indices.is_none() {
        return Err(mismatch(
            "identity family requires membership axes, no component axes and labelled categories",
        ));
    }
    members
        .0
        .try_into()
        .map_err(|_| mismatch("membership order"))
}
impl<const N: usize, V: IntoIterator<Item = Index>> FamilyContents<Index, N>
    for Assignments<'_, V>
{
    fn construct(self, members: Axes, axes: Axes) -> Result<Family<Index, N>> {
        let axes = membership(members, axes, self.0)?;
        let n = length(&axes)?;
        let mut values = self.1.0.into_iter();
        let mut data = crate::storage::buffer(n)?;
        for i in 0..n {
            let x = values.next().ok_or_else(|| mismatch("missing identity"))?;
            data.push(
                self.0
                    .position(&x)
                    .map_err(|e| e.at(index::coords(&axes, i).to_vec()))?,
            );
        }
        if values.next().is_some() {
            return Err(mismatch("extra identity"));
        }
        Family::identities(axes, self.0.clone(), data)
    }
}
/// Previous and new identity of a changed member.
#[derive(Debug, PartialEq, Eq)]
pub struct Replacement {
    /// Value before the edit.
    pub previous: Index,
    /// Value after the edit.
    pub current: Index,
}
impl<const N: usize> Family<Index, N> {
    pub(crate) fn identities(
        axes: [Axis; N],
        categories: Axis,
        ordinals: Vec<usize>,
    ) -> Result<Self> {
        if N == 0
            || categories.describe().indices.is_none()
            || length(&axes)? != ordinals.len()
            || ordinals.iter().any(|&p| p >= categories.len)
        {
            return Err(mismatch("invalid identity assignment"));
        }
        Ok(Self {
            data: Identities {
                axes,
                categories,
                ordinals: Allocation::from_vec(ordinals)?,
            },
            member: Default::default(),
            declarations: Default::default(),
        })
    }
    /// Membership and category axes, including inactive groups.
    pub fn assignment_axes(&self) -> (&[Axis; N], &Axis) {
        (&self.data.axes, &self.data.categories)
    }
    fn at(&self, i: usize) -> &Index {
        &self.data.categories.describe().indices.unwrap()[self.data.ordinals[i]]
    }
    /// Borrow one category identity.
    pub fn borrow_member(&self, at: impl Address<N>) -> Result<&Index> {
        Ok(self.at(address::offset(at, &self.data.axes, || None)?))
    }
    fn change(&mut self, i: usize, p: usize) -> Option<Replacement> {
        if self.data.ordinals[i] == p {
            return None;
        }
        let previous = self.at(i).clone();
        self.data.ordinals[i] = p;
        Some(Replacement {
            previous,
            current: self.at(i).clone(),
        })
    }
    /// Substitute a category from the same active support.
    pub fn replace_member(
        &mut self,
        at: impl Address<N>,
        category: &Index,
    ) -> Result<Option<Replacement>> {
        let i = address::offset(at, &self.data.axes, || None)?;
        Ok(self.change(i, self.data.categories.position(category)?))
    }
}
/// Owned assignments with a count vector per tuple of free membership coordinates.
#[derive(Debug)]
pub struct CountedAssignment<C: DType, const N: usize> {
    pub(crate) labels: Family<Index, N>,
    pub(crate) counted: [bool; N],
    free: Vec<Axis>,
    counts: Allocation<Scalar<Real, C>>,
}
fn group<const N: usize>(axes: &[Axis; N], counted: &[bool; N], i: usize) -> usize {
    let coord = index::coords(axes, i);
    (0..N)
        .filter(|&j| !counted[j])
        .fold(0, |g, j| g * axes[j].len + coord[j] - 1)
}
fn frequency<C: DType>(v: usize) -> Scalar<Real, C> {
    Scalar {
        parts: [C::decode(v as u128)],
    }
}
fn value<C: DType>(x: Scalar<Real, C>) -> usize {
    C::bits(x.parts[0]) as usize
}
impl<C: DType, const N: usize> CountedAssignment<C, N> {
    /// Build once. A failed construction returns the unmodified family.
    pub fn new(
        labels: Family<Index, N>,
        _: C,
        axes: impl IntoIterator<Item = impl Into<AxisRef>>,
    ) -> std::result::Result<Self, Failed<Family<Index, N>>> {
        Self::build(labels, axes)
    }
    pub(crate) fn build(
        labels: Family<Index, N>,
        axes: impl IntoIterator<Item = impl Into<AxisRef>>,
    ) -> std::result::Result<Self, Failed<Family<Index, N>>> {
        let result = (|| {
            let a = &labels.data.axes;
            let mut counted = [false; N];
            for key in axes {
                let j = key.into().find(a)?;
                if std::mem::replace(&mut counted[j], true) {
                    return Err(mismatch("repeated counted axis"));
                }
            }
            if !counted.contains(&true) {
                return Err(mismatch("empty counted axes"));
            }
            let (over, free): (Vec<_>, Vec<_>) = a
                .iter()
                .cloned()
                .enumerate()
                .partition(|(j, _)| counted[*j]);
            let free: Vec<_> = free.into_iter().map(|(_, axis)| axis).collect();
            let g = length(&free)?;
            let k = labels.data.categories.len;
            let Format::Unsigned(width) = C::FORMAT else {
                return Err(mismatch("unsigned count dtype required"));
            };
            if g != 0
                && (length(&over.into_iter().map(|(_, axis)| axis).collect::<Vec<_>>())? as u128)
                    .checked_shr(width)
                    .unwrap_or(0)
                    != 0
            {
                return Err(Error::capacity("CountedAssignment.new"));
            }
            let mut counts = Allocation::<Scalar<Real, C>>::output(
                g.checked_mul(k)
                    .ok_or_else(|| Error::capacity("histogram"))?,
            )?;
            counts.fill(frequency(0));
            for (i, &p) in labels.data.ordinals.iter().enumerate() {
                let j = group(a, &counted, i) * k + p;
                counts[j] = frequency(value(counts[j]) + 1);
            }
            Ok((counted, free, counts))
        })();
        match result {
            Ok((counted, free, counts)) => Ok(Self {
                labels,
                counted,
                free,
                counts,
            }),
            Err(e) => Err(Failed {
                input: labels,
                error: Box::new(e),
            }),
        }
    }
    /// Inspect the underlying family without exposing unchecked writes.
    pub fn assignments(&self) -> &Family<Index, N> {
        &self.labels
    }
    /// Borrow all maintained frequencies without copying or recounting.
    pub fn borrow_histogram(&self) -> Histogram<'_, C> {
        Histogram {
            free: &self.free,
            axis: &self.labels.data.categories,
            counts: &self.counts,
        }
    }
    /// Validate both addresses before changing the label and exactly two bins.
    pub fn replace_member(
        &mut self,
        at: impl Address<N>,
        category: &Index,
    ) -> Result<Option<Replacement>> {
        let d = &self.labels.data;
        let i = address::offset(at, &d.axes, || None)?;
        let p = d.categories.position(category)?;
        self.replace_at(i, p)
    }
    /// Assign the category of another member without looking up its key.
    /// Both addresses are validated before either count is changed.
    pub fn copy_member(
        &mut self,
        source: impl Address<N>,
        destination: impl Address<N>,
    ) -> Result<Option<Replacement>> {
        let d = &self.labels.data;
        let src = address::offset(source, &d.axes, || None)?;
        let dst = address::offset(destination, &d.axes, || None)?;
        self.replace_at(dst, d.ordinals[src])
    }
    fn replace_at(&mut self, i: usize, p: usize) -> Result<Option<Replacement>> {
        let d = &self.labels.data;
        let old = d.ordinals[i];
        if old == p {
            return Ok(None);
        }
        let start = group(&d.axes, &self.counted, i) * d.categories.len;
        let a = value(self.counts[start + old])
            .checked_sub(1)
            .ok_or_else(|| mismatch("empty source count"))?;
        let b = value(self.counts[start + p])
            .checked_add(1)
            .ok_or_else(|| Error::capacity("histogram"))?;
        self.counts[start + old] = frequency(a);
        self.counts[start + p] = frequency(b);
        Ok(self.labels.change(i, p))
    }
}
/// Read-only count vectors in original free-axis order.
pub struct Histogram<'a, C: DType> {
    free: &'a [Axis],
    axis: &'a Axis,
    counts: &'a [Scalar<Real, C>],
}
impl<C: DType> Histogram<'_, C> {
    /// Free axes followed by the category axis.
    pub fn axes(&self) -> (&[Axis], &Axis) {
        (self.free, self.axis)
    }
    /// Address the group and category in canonical order or by identity.
    pub fn read_component<const K: usize>(&self, at: impl Address<K>) -> Result<Scalar<Real, C>> {
        if K != self.free.len() + 1 {
            return Err(mismatch("histogram order"));
        }
        let axes = std::array::from_fn(|j| self.free.get(j).unwrap_or(self.axis).clone());
        Ok(self.counts[address::offset(at, &axes, || None)?])
    }
}

use crate::destination::{Independent, Output, Recovery, SameObject, Transfer};
impl<const N: usize> Family<Index, N> {
    pub(crate) fn regroup(
        &self,
        axis: impl Into<AxisRef>,
        insertions: Vec<(Index, Vec<Index>)>,
        removals: Vec<Index>,
    ) -> Result<Self> {
        let a = axis.into().find(&self.data.axes)?;
        let incoming = insertions
            .into_iter()
            .map(|(id, v)| {
                Ok((
                    id,
                    v.iter()
                        .map(|x| self.data.categories.position(x))
                        .collect::<Result<Vec<_>>>()?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let (axes, values) = family::regroup(&self.data.axes, a, incoming, removals, |i| {
            self.data.ordinals[i]
        })?;
        Self::identities(axes, self.data.categories.clone(), values)
    }
    fn independent(&self) -> Result<Self> {
        Self::identities(
            self.data.axes.clone(),
            self.data.categories.clone(),
            self.data.ordinals.to_vec(),
        )
    }
}
impl<const N: usize, S: Independent<Family<Index, N>>> Calculation<Family<Index, N>, S> {
    /// Copy a selected subfamily with its complete category support.
    pub fn extract_slice<const K: usize>(
        self,
        selection: impl Into<Selection<N>>,
    ) -> Result<Output<Family<Index, K>>> {
        let _scope = self.enter(Route::Host("extract_slice"))?;
        let f = self.slot.get();
        let plan =
            selection::Plan::root(&f.data.axes, None).select::<K>(selection.into(), false)?;
        let values = (0..length(&plan.axes)?)
            .map(|i| f.data.ordinals[plan.resolve(i)])
            .collect();
        Ok(Output::ready(Family::identities(
            plan.axes,
            f.data.categories.clone(),
            values,
        )?))
    }
}
impl<C: DType, const N: usize> CountedAssignment<C, N> {
    fn over(&self) -> Vec<usize> {
        (1..=N).filter(|i| self.counted[i - 1]).collect()
    }
    /// Validate proposed labels and population sizes before replacing either table.
    pub(crate) fn regroup(
        &self,
        axis: impl Into<AxisRef>,
        insertions: Vec<(Index, Vec<Index>)>,
        removals: Vec<Index>,
    ) -> Result<Self> {
        let next = self.labels.regroup(axis, insertions, removals)?;
        Ok(Self::build(next, self.over())?)
    }
    fn converted<U: DType>(&self, dtype: U) -> Result<CountedAssignment<U, N>> {
        Ok(CountedAssignment::new(
            self.labels.independent()?,
            dtype,
            self.over(),
        )?)
    }
}
impl<C: DType, const N: usize> ResultIn<SameObject> for CountedAssignment<C, N> {
    type Chain = Calculation<Self, Transfer<Self>>;
    fn result_in(self, _: SameObject) -> Self::Chain {
        Calculation::new(Transfer(self))
    }
}
impl<C: DType, const N: usize>
    Calculation<CountedAssignment<C, N>, Transfer<CountedAssignment<C, N>>>
{
    /// Rebind with checked capacity while preserving the original on error.
    pub fn convert<U: DType>(
        self,
        dtype: U,
    ) -> Recovery<CountedAssignment<C, N>, CountedAssignment<U, N>> {
        self.transfer(Route::Host("convert"), |x| x.converted(dtype))
    }
}
impl<C: DType, const N: usize, S: Independent<CountedAssignment<C, N>>>
    Calculation<CountedAssignment<C, N>, S>
{
    /// Produce an independently counted copy with the requested dtype.
    pub fn convert<U: DType>(self, dtype: U) -> Result<Output<CountedAssignment<U, N>>> {
        let _scope = self.enter(Route::Host("convert"))?;
        Ok(Output::ready(self.slot.get().converted(dtype)?))
    }
}

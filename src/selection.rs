//! Composable logical address maps. A view keeps axis metadata, never a dense copy of its source.
use crate::{
    Axis, Category, Error, Index, Reason, Result,
    index::{length, mismatch, position, problem},
    storage::buffer,
};
use std::{collections::HashSet, sync::Arc};

/// One axis member by position or declared mathematical identity.
#[derive(Clone, Debug)]
pub enum Member {
    /// One-based position.
    Position(usize),
    /// Member of the declared set.
    Identity(Index),
}
impl From<usize> for Member {
    fn from(p: usize) -> Self {
        Self::Position(p)
    }
}
impl From<Index> for Member {
    fn from(i: Index) -> Self {
        Self::Identity(i)
    }
}
impl From<&Index> for Member {
    fn from(index: &Index) -> Self {
        Self::Identity(index.clone())
    }
}
impl From<crate::Coordinate<'_>> for Member {
    fn from(coord: crate::Coordinate<'_>) -> Self {
        match coord {
            crate::Position(i) => Self::Position(i),
            crate::Identity(i) => Self::from(i),
        }
    }
}
impl Member {
    fn resolve(&self, a: &Axis) -> Result<usize> {
        match self {
            Self::Position(p) => position(*p, a.len),
            Self::Identity(i) => a.position(i),
        }
    }
}
/// One selection per original axis, in order.
#[derive(Clone, Debug)]
pub struct Selection<const N: usize>(pub [AxisSelection; N]);
impl<const N: usize> Selection<N> {
    /// Scalar fills do not carry source axes. Keep fixed positions as singletons
    /// while enumerating the selected logical destinations.
    pub(crate) fn retaining_order(self) -> Self {
        Self(self.0.map(|choice| match choice.0 {
            Choice::Fix(m) => AxisSelection::members([m]),
            _ => choice,
        }))
    }
}
/// Explicit handling of one axis.
#[derive(Clone, Debug)]
pub struct AxisSelection(Choice);
#[derive(Clone, Debug)]
enum Choice {
    All,
    Fix(Member),
    Singleton(Member),
    Members(Vec<Member>),
    Range(usize, usize, isize),
}
impl AxisSelection {
    pub(crate) fn is_all(&self) -> bool {
        matches!(self.0, Choice::All)
    }
    /// Retain all members in their current order.
    pub const ALL: Self = Self(Choice::All);
    /// Bind a free index and remove its axis.
    pub fn fix(index: impl Into<Member>) -> Self {
        Self(Choice::Fix(index.into()))
    }
    /// Keep one member without allocating a gather table or losing its axis.
    pub(crate) fn singleton(index: impl Into<Member>) -> Self {
        Self(Choice::Singleton(index.into()))
    }
    /// Keep the specified ordered positions or identities. One member still leaves an axis.
    pub fn members<M: Into<Member>>(indices: impl IntoIterator<Item = M>) -> Self {
        Self(Choice::Members(
            indices.into_iter().map(Into::into).collect(),
        ))
    }
    /// Inclusive positional range. Descending ranges require a negative step.
    pub fn range(first: usize, last: usize, step: isize) -> Self {
        Self(Choice::Range(first, last, step))
    }
}

/// One stage of the mapping from a logical flat offset to the owner's flat offset.
#[derive(Debug, PartialEq, Eq)]
struct Route {
    parent: Option<Arc<Route>>,
    origin: usize,
    terms: Vec<Term>,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Term {
    extent: usize,
    stride: usize,
    positions: Option<Vec<usize>>,
}
/// Source axes and coordinate rule retained by an independently materialized result.
/// No numerical storage, lifetime or object identity is kept alive by a map.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Lineage {
    pub(crate) axes: Arc<[Axis]>,
    route: Option<Arc<Route>>,
    pub(crate) earlier: Option<Arc<Lineage>>,
}
/// Flat, serializable form of a route stage. A reshape has no stage of its own.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Stage {
    origin: usize,
    terms: Vec<Term>,
}
impl Lineage {
    pub(crate) fn stages(&self) -> Vec<Stage> {
        let mut stages = Vec::new();
        let mut link = self.route.as_deref();
        while let Some(r) = link {
            stages.push(Stage {
                origin: r.origin,
                terms: r.terms.clone(),
            });
            link = r.parent.as_deref();
        }
        stages
    }
    /// Validate mixed-radix extents, optional position tables and the largest reachable
    /// offset before a supplied mapping can participate in a lookup.
    pub(crate) fn recover(
        axes: Vec<Axis>,
        stages: &[Stage],
        visible: usize,
        earlier: Option<Arc<Self>>,
    ) -> Result<Arc<Self>> {
        let mut parent = length(&axes)?;
        let mut route = None;
        for s in stages.iter().rev() {
            let invalid = || {
                Error::new(
                    "deserialize",
                    Category::Format,
                    Reason::Mismatch,
                    "invalid view route",
                )
            };
            let mut count = if s.terms.iter().any(|t| t.extent == 0) {
                0usize
            } else {
                1
            };
            let mut largest = s.origin;
            for t in &s.terms {
                if t.positions.as_ref().is_some_and(|v| v.len() != t.extent) {
                    return Err(invalid());
                }
                count = count.checked_mul(t.extent).ok_or_else(invalid)?;
                if count != 0 {
                    let last = t
                        .positions
                        .as_ref()
                        .map_or(t.extent - 1, |p| *p.iter().max().unwrap());
                    largest = largest
                        .checked_add(t.stride.checked_mul(last).ok_or_else(invalid)?)
                        .ok_or_else(invalid)?;
                }
            }
            if count != 0 && largest >= parent {
                return Err(invalid());
            }
            route = Some(Arc::new(Route {
                parent: route,
                origin: s.origin,
                terms: s.terms.clone(),
            }));
            parent = count;
        }
        if visible != parent {
            return Err(Error::new(
                "deserialize",
                Category::Format,
                Reason::Mismatch,
                "view route length",
            ));
        }
        Ok(Arc::new(Self {
            axes: axes.into(),
            route,
            earlier,
        }))
    }
    pub(crate) fn resolve(&self, offset: usize) -> usize {
        resolve(&self.route, offset)
    }
}
#[derive(Debug, Clone)]
pub(crate) struct Plan<const N: usize> {
    pub(crate) axes: [Axis; N],
    // A root already owns its complete shape. Share a separate copy only
    // when another plan needs to remember those original coordinates.
    owner_axes: Option<Arc<[Axis]>>,
    earlier: Option<Arc<Lineage>>,
    route: Option<Arc<Route>>,
}
fn strides<const N: usize>(axes: &[Axis; N]) -> [usize; N] {
    let mut stride = 1usize;
    let mut v = [0; N];
    for i in (0..axes.len()).rev() {
        v[i] = stride;
        // An empty shape has no addressable offsets, even when another axis is very large.
        stride = stride.saturating_mul(axes[i].len);
    }
    v
}
impl<const N: usize> Plan<N> {
    pub(crate) fn root(axes: &[Axis; N], earlier: Option<Arc<Lineage>>) -> Self {
        Self {
            axes: axes.clone(),
            owner_axes: None,
            earlier,
            route: None,
        }
    }
    /// An identity mapping, including a reshape that retained canonical order.
    pub(crate) fn contiguous(&self) -> bool {
        self.route.is_none()
    }
    /// Direct, positive-stride mapping into an owner. Composed routes and
    /// arbitrary gathers retain the checked coordinate resolver.
    pub(crate) fn affine(&self) -> Option<(usize, [usize; N])> {
        match &self.route {
            None => {
                let mut step = 1usize;
                let mut strides = [0; N];
                for i in (0..N).rev() {
                    strides[i] = step;
                    step = step.checked_mul(self.axes[i].len)?;
                }
                Some((0, strides))
            }
            Some(r)
                if r.parent.is_none()
                    && r.terms.len() == N
                    && r.terms
                        .iter()
                        .zip(&self.axes)
                        .all(|(t, a)| t.extent == a.len && t.positions.is_none()) =>
            {
                Some((r.origin, std::array::from_fn(|i| r.terms[i].stride)))
            }
            _ => None,
        }
    }
    /// Return a single step only if advancing over each row boundary
    /// reaches the next value at exactly the same distance. Singleton
    /// dimensions contribute no offset. A broadcast may have step zero.
    pub(crate) fn linear_step(&self) -> Option<(usize, usize)> {
        let (start, strides) = self.affine()?;
        let mut step = None;
        let mut next = 0;
        for (axis, stride) in self.axes.iter().zip(strides).rev() {
            if axis.len == 0 {
                return None;
            }
            if axis.len == 1 {
                continue;
            }
            if step.is_some() && next != stride {
                return None;
            }
            step.get_or_insert(stride);
            next = stride.checked_mul(axis.len)?;
        }
        Some((start, step.unwrap_or(1)))
    }
    /// A canonical dense interval is injective even if the selection allows
    /// duplicate destinations. Zero-length selections have no owner offsets.
    pub(crate) fn span(&self) -> Option<std::ops::Range<usize>> {
        let (origin, strides) = self.affine()?;
        let mut step = 1usize;
        for i in (0..N).rev() {
            let n = self.axes[i].len;
            if n == 0 {
                return Some(0..0);
            }
            if n > 1 && step != strides[i] {
                return None;
            }
            step = step.checked_mul(n)?;
        }
        Some(origin..origin.checked_add(step)?)
    }
    /// For a full matrix, distinguish canonical order and one direct transpose.
    /// Arbitrary selections must still follow their checked logical mapping.
    pub(crate) fn matrix_transposed(&self) -> Option<bool> {
        if N != 2 {
            return None;
        }
        let Some(route) = &self.route else {
            return Some(false);
        };
        if route.parent.is_some()
            || route.origin != 0
            || route.terms.len() != 2
            || route.terms.iter().any(|t| t.positions.is_some())
        {
            return None;
        }
        let (row, col) = (&route.terms[0], &route.terms[1]);
        if row.extent != self.axes[0].len || col.extent != self.axes[1].len {
            return None;
        }
        if row.stride == col.extent && col.stride == 1 {
            Some(false)
        } else if row.stride == 1 && col.stride == row.extent {
            Some(true)
        } else {
            None
        }
    }
    fn original(&self) -> &[Axis] {
        self.owner_axes.as_deref().unwrap_or(&self.axes)
    }
    fn shared_original(&self) -> Arc<[Axis]> {
        self.owner_axes
            .clone()
            .unwrap_or_else(|| Arc::from(self.axes.as_slice()))
    }
    pub(crate) fn owner_coordinate(&self, mut offset: usize) -> Vec<usize> {
        let axes = self.original();
        let mut v = vec![0; axes.len()];
        for i in (0..v.len()).rev() {
            v[i] = offset % axes[i].len + 1;
            offset /= axes[i].len;
        }
        v
    }
    pub(crate) fn lineage(&self) -> Option<Arc<Lineage>> {
        if self.owner_axes.is_none() || (self.route.is_none() && self.original() == self.axes) {
            return self.earlier.clone();
        }
        Some(Arc::new(Lineage {
            axes: self.shared_original(),
            route: self.route.clone(),
            earlier: self.earlier.clone(),
        }))
    }
    pub(crate) fn resolve(&self, offset: usize) -> usize {
        resolve(&self.route, offset)
    }
}
impl Route {
    /// Resolve just one stage, keeping intermediate coordinates for enclosing views.
    fn parent_offset(&self, mut offset: usize) -> usize {
        let mut parent = self.origin;
        for t in self.terms.iter().rev() {
            let p = offset % t.extent;
            offset /= t.extent;
            parent += t.stride * t.positions.as_ref().map_or(p, |positions| positions[p]);
        }
        parent
    }
}

fn resolve(route: &Option<Arc<Route>>, mut offset: usize) -> usize {
    let mut stage = route.as_deref();
    while let Some(r) = stage {
        offset = r.parent_offset(offset);
        stage = r.parent.as_deref();
    }
    offset
}
impl<const N: usize> Plan<N> {
    /// Offsets in enclosing slices, starting with the immediate parent.
    pub(crate) fn enclosing_offsets(&self, mut offset: usize) -> impl Iterator<Item = usize> + '_ {
        let mut stage = self.route.as_deref();
        std::iter::from_fn(move || {
            let route = stage?;
            offset = route.parent_offset(offset);
            stage = route.parent.as_deref();
            Some(offset)
        })
    }
}
impl Plan<2> {
    /// For a fresh selection of a declared matrix, determine whether this is a
    /// principal submatrix and, if so, whether its paired row order is preserved.
    /// A positional axis loses its original positions in the new axis itself.
    /// Recover them from the last stage only, even for a nested selection.
    pub(crate) fn principal_order(&self, parent: &[Axis; 2]) -> Option<bool> {
        let [rows, columns] = &self.axes;
        if rows.len != columns.len {
            return None;
        }
        if let Some(ids) = rows.describe().1 {
            let mut last = None;
            let mut ordered = true;
            for id in ids {
                columns.position(id).ok()?;
                let at = parent[0].position(id).ok()?;
                ordered &= last.is_none_or(|previous| previous < at);
                last = Some(at);
            }
            return Some(ordered);
        }
        let stage = self.route.as_deref()?;
        let width = parent[1].len;
        // For two arithmetic progressions the first two pairs prove equality
        // of the starts and steps. An arbitrary gather needs every pair.
        let count = if stage.terms.iter().all(|t| t.positions.is_none()) {
            rows.len.min(2)
        } else {
            rows.len
        };
        let mut ordered = true;
        let mut last = None;
        for i in 0..count {
            let offset = stage.parent_offset(i * (columns.len + 1));
            let row = offset / width;
            if row != offset % width {
                return None;
            }
            ordered &= last.is_none_or(|previous| previous < row);
            last = Some(row);
        }
        Some(ordered)
    }
}
impl<const N: usize> Plan<N> {
    fn next<const M: usize>(
        &self,
        axes: [Axis; M],
        origin: usize,
        terms: Vec<Term>,
    ) -> Result<Plan<M>> {
        length(&axes)?;
        Ok(Plan {
            axes,
            owner_axes: Some(self.shared_original()),
            earlier: self.earlier.clone(),
            route: Some(Arc::new(Route {
                parent: self.route.clone(),
                origin,
                terms,
            })),
        })
    }
    pub(crate) fn select<const M: usize>(
        &self,
        selection: Selection<N>,
        allow_duplicates: bool,
    ) -> Result<Plan<M>> {
        let mut origin = 0usize;
        let mut terms = Vec::with_capacity(M);
        let mut axes = Vec::with_capacity(M);
        let steps = strides(&self.axes);
        for (i, AxisSelection(choice)) in selection.0.into_iter().enumerate() {
            let a = &self.axes[i];
            let stride = steps[i];
            let positions = match choice {
                Choice::Fix(member) => {
                    origin = origin.saturating_add(stride.saturating_mul(member.resolve(a)?));
                    continue;
                }
                Choice::Singleton(member) => {
                    let p = member.resolve(a)?;
                    origin = origin.saturating_add(stride.saturating_mul(p));
                    terms.push(Term {
                        extent: 1,
                        stride,
                        positions: None,
                    });
                    axes.push(a.subset(&[p])?);
                    continue;
                }
                Choice::All => None,
                Choice::Members(v) => Some(
                    v.iter()
                        .map(|key| key.resolve(a))
                        .collect::<Result<Vec<_>>>()?,
                ),
                Choice::Range(first, last, step) => {
                    let (first, last) = (position(first, a.len)?, position(last, a.len)?);
                    if step == 0 || (last > first && step < 0) || (last < first && step > 0) {
                        return Err(problem(Reason::Mismatch, "invalid range direction or step"));
                    }
                    let count = first.abs_diff(last) / step.unsigned_abs() + 1;
                    if step > 0 && a.set_id().is_none() {
                        // Encode the progression directly in the existing
                        // lineage format. Its endpoints already prove bounds.
                        origin = origin.saturating_add(first.saturating_mul(stride));
                        terms.push(Term {
                            extent: count,
                            stride: stride.saturating_mul(step.unsigned_abs()),
                            positions: None,
                        });
                        axes.push(Axis::new(count, None, a.describe().2)?);
                        continue;
                    }
                    let mut v = buffer(count)?;
                    for j in 0..count {
                        let diff = j * step.unsigned_abs();
                        v.push(if step < 0 { first - diff } else { first + diff });
                    }
                    Some(v)
                }
            };
            let axis = if let Some(v) = &positions {
                let repeated = v.iter().collect::<HashSet<_>>().len() != v.len();
                if repeated && !allow_duplicates {
                    return Err(Error::new(
                        "borrow_slice",
                        Category::Conflict,
                        Reason::Duplicate,
                        "repeated view destination",
                    ));
                }
                if repeated {
                    Axis::new(v.len(), None, None)?
                } else {
                    a.subset(v)?
                }
            } else {
                a.clone()
            };
            terms.push(Term {
                extent: axis.len,
                stride,
                positions,
            });
            axes.push(axis);
        }
        self.next(
            axes.try_into()
                .map_err(|_| mismatch("selection result order"))?,
            origin,
            terms,
        )
    }
    pub(crate) fn permute(&self, order: [usize; N]) -> Result<Self> {
        let mut used = [false; N];
        let mut axes = self.axes.clone();
        let mut terms = Vec::with_capacity(N);
        let steps = strides(&self.axes);
        for (i, p) in order.into_iter().enumerate() {
            let j = position(p, N)?;
            if used[j] {
                return Err(problem(Reason::Duplicate, "axis permutation"));
            }
            used[j] = true;
            axes[i] = self.axes[j].clone();
            terms.push(Term {
                extent: axes[i].len,
                stride: steps[j],
                positions: None,
            });
        }
        self.next(axes, 0, terms)
    }
    pub(crate) fn reshape<const M: usize>(&self, axes: [Axis; M]) -> Result<Plan<M>> {
        if M == 0 || length(&self.axes)? != length(&axes)? {
            return Err(mismatch(
                "reshape must preserve entry count and have positive order",
            ));
        }
        Ok(Plan {
            axes,
            owner_axes: Some(self.shared_original()),
            earlier: self.earlier.clone(),
            route: self.route.clone(),
        })
    }
    pub(crate) fn flatten(&self) -> Result<Plan<1>> {
        self.reshape([Axis::new(length(&self.axes)?, None, None)?])
    }
    pub(crate) fn broadcast<const M: usize>(
        &self,
        axes: [Axis; M],
        placement: [impl Into<crate::AxisRef>; N],
    ) -> Result<Plan<M>> {
        let steps = strides(&self.axes);
        let mut used = [false; M];
        let mut terms: Vec<_> = axes
            .iter()
            .map(|a| Term {
                extent: a.len,
                stride: 0,
                positions: None,
            })
            .collect();
        for (i, p) in placement.into_iter().enumerate() {
            let j = p.into().find(&axes)?;
            if used[j] {
                return Err(problem(Reason::Duplicate, "broadcast placement"));
            }
            used[j] = true;
            terms[j].stride = steps[i];
            terms[j].positions = axes[j].pair(&self.axes[i])?;
        }
        self.next(axes, 0, terms)
    }
}

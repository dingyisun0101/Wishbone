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
/// Explicit handling of one axis.
#[derive(Clone, Debug)]
pub struct AxisSelection(Choice);
#[derive(Clone, Debug)]
enum Choice {
    All,
    Fix(Member),
    Members(Vec<Member>),
    Range(usize, usize, isize),
}
impl AxisSelection {
    /// Retain all members in their current order.
    pub const ALL: Self = Self(Choice::All);
    /// Bind a free index and remove its axis.
    pub fn fix(index: impl Into<Member>) -> Self {
        Self(Choice::Fix(index.into()))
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
#[derive(Debug)]
struct Route {
    parent: Option<Arc<Route>>,
    origin: usize,
    terms: Vec<Term>,
}
#[derive(Debug)]
struct Term {
    extent: usize,
    stride: usize,
    positions: Option<Vec<usize>>,
}
#[derive(Debug, Clone)]
pub(crate) struct Plan<const N: usize> {
    pub(crate) axes: [Axis; N],
    pub(crate) owner_shape: Arc<[usize]>,
    route: Option<Arc<Route>>,
}
fn strides(axes: &[Axis]) -> Vec<usize> {
    let mut stride = 1usize;
    let mut v = vec![0; axes.len()];
    for i in (0..axes.len()).rev() {
        v[i] = stride;
        // An empty shape has no addressable offsets, even when another axis is very large.
        stride = stride.saturating_mul(axes[i].len);
    }
    v
}
impl<const N: usize> Plan<N> {
    pub(crate) fn root(axes: &[Axis; N]) -> Self {
        Self {
            axes: axes.clone(),
            owner_shape: axes.iter().map(|a| a.len).collect(),
            route: None,
        }
    }
    pub(crate) fn owner_coordinate(&self, mut offset: usize) -> Vec<usize> {
        let mut v = vec![0; self.owner_shape.len()];
        for i in (0..v.len()).rev() {
            v[i] = offset % self.owner_shape[i] + 1;
            offset /= self.owner_shape[i];
        }
        v
    }
    pub(crate) fn resolve(&self, mut offset: usize) -> usize {
        let mut stage = self.route.as_deref();
        while let Some(r) = stage {
            let mut parent = r.origin;
            for t in r.terms.iter().rev() {
                let p = offset % t.extent;
                offset /= t.extent;
                parent += t.stride * t.positions.as_ref().map_or(p, |positions| positions[p]);
            }
            offset = parent;
            stage = r.parent.as_deref();
        }
        offset
    }
    fn next<const M: usize>(
        &self,
        axes: [Axis; M],
        origin: usize,
        terms: Vec<Term>,
    ) -> Result<Plan<M>> {
        length(&axes)?;
        Ok(Plan {
            axes,
            owner_shape: self.owner_shape.clone(),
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
                        "select",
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
            owner_shape: self.owner_shape.clone(),
            route: self.route.clone(),
        })
    }
    pub(crate) fn flatten(&self) -> Result<Plan<1>> {
        self.reshape([Axis::new(length(&self.axes)?, None, None)?])
    }
    pub(crate) fn broadcast<const M: usize>(
        &self,
        axes: [Axis; M],
        placement: [usize; N],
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
            let j = position(p, M)?;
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

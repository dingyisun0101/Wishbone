//! Checked mapping preparation. Rules inspect identities once and never run in numerical kernels.
use crate::{
    Axis, Index, Reason, Result,
    index::{coords, flat, length, position, problem},
    selection::Lineage,
};
use std::{collections::HashMap, sync::Arc};

/// Mathematical domain, codomain and uniqueness of the inverse on the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexerInfo<'a, const N: usize, const S: usize = N> {
    /// Ordered input axes.
    pub source: &'a [Axis; S],
    /// Ordered output axes.
    pub target: &'a [Axis; N],
    /// Whether distinct input coordinates always have distinct images.
    pub injective: bool,
}

/// One-based logical position or a unique role in the source description.
#[derive(Clone, Debug)]
pub enum AxisRef {
    /// One-based position.
    Position(usize),
    /// Exact role name.
    Role(String),
}
impl From<usize> for AxisRef {
    fn from(n: usize) -> Self {
        Self::Position(n)
    }
}
impl From<&usize> for AxisRef {
    fn from(n: &usize) -> Self {
        Self::Position(*n)
    }
}
impl From<&str> for AxisRef {
    fn from(s: &str) -> Self {
        Self::Role(s.to_owned())
    }
}
pub(crate) fn positions(
    axes: &[Axis],
    refs: impl IntoIterator<Item = impl Into<AxisRef>>,
) -> Result<Vec<usize>> {
    refs.into_iter()
        .map(|key| key.into().find(axes).map(|n| n + 1))
        .collect()
}
impl AxisRef {
    pub(crate) fn find(&self, axes: &[Axis]) -> Result<usize> {
        match self {
            Self::Position(p) => position(*p, axes.len()),
            Self::Role(key) => {
                let mut matching = axes
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.describe().role == Some(key.as_str()));
                let p = matching
                    .next()
                    .ok_or_else(|| problem(Reason::Missing, key))?
                    .0;
                if matching.next().is_some() {
                    return Err(problem(Reason::Duplicate, key));
                }
                Ok(p)
            }
        }
    }
}
/// A finite mapping given explicitly or evaluated once in canonical source order.
/// Coordinates on both sides are one-based.
pub struct Mapping<const N: usize>(Vec<[usize; N]>);
impl<const N: usize> Mapping<N> {
    /// Supply a complete table in canonical order.
    pub fn table(values: impl IntoIterator<Item = [usize; N]>) -> Self {
        Self(values.into_iter().collect())
    }
}
/// Preparation accepts tables and arithmetic or caller-defined mapping functions.
pub trait Rule<const S: usize, const N: usize> {
    /// Check the number of source tuples before preparing any entries.
    fn check(&self, _: usize) -> Result<()> {
        Ok(())
    }
    /// Produce a one-based logical coordinate for one source tuple.
    fn coordinate(
        &mut self,
        k: usize,
        labels: [Index; S],
        positions: [usize; S],
    ) -> Result<[usize; N]>;
}
impl<const N: usize, const S: usize> Rule<S, N> for Mapping<N> {
    fn check(&self, len: usize) -> Result<()> {
        if self.0.len() != len {
            return Err(problem(Reason::Mismatch, "mapping table length"));
        }
        Ok(())
    }
    fn coordinate(&mut self, k: usize, _: [Index; S], _: [usize; S]) -> Result<[usize; N]> {
        Ok(self.0[k])
    }
}
impl<F: FnMut([Index; S], [usize; S]) -> Result<[usize; N]>, const S: usize, const N: usize>
    Rule<S, N> for F
{
    fn coordinate(
        &mut self,
        _: usize,
        labels: [Index; S],
        positions: [usize; S],
    ) -> Result<[usize; N]> {
        self(labels, positions)
    }
}
/// Directional lookup. Missing keys are outside the image and None means a collision.
type Lookup = HashMap<usize, Option<usize>>;
#[derive(Debug, Clone, Default)]
struct Compiled {
    forward: Lookup,
    reverse: Lookup,
}
fn insert(map: &mut Lookup, k: usize, v: usize) {
    map.entry(k)
        .and_modify(|x| {
            if *x != Some(v) {
                *x = None
            }
        })
        .or_insert(Some(v));
}
fn lookup(map: &Lookup, k: usize) -> Result<usize> {
    match map.get(&k) {
        Some(Some(i)) => Ok(*i),
        Some(None) => Err(problem(
            Reason::Duplicate,
            "mapping has multiple possible coordinates",
        )),
        None => Err(problem(Reason::Missing, "outside the mapping image")),
    }
}
impl Compiled {
    fn insert(&mut self, source: usize, target: usize) {
        insert(&mut self.forward, source, target);
        insert(&mut self.reverse, target, source);
    }
}
/// A checked map from S ordered source identities to N logical positions.
#[derive(Debug, Clone)]
pub struct Indexer<const N: usize, const S: usize = N> {
    source: [Axis; S],
    target: [Axis; N],
    exact: Option<Arc<Lineage>>,
    table: Option<Arc<Compiled>>,
}
fn identities<const S: usize>(source: &[Axis; S], p: [usize; S]) -> [Index; S] {
    std::array::from_fn(|i| {
        source[i]
            .describe()
            .indices
            .expect("checked labelled source")[p[i] - 1]
            .clone()
    })
}
fn validate(axes: &[Axis]) -> Result<()> {
    if axes.is_empty() || axes.iter().any(|a| a.set_id().is_none()) {
        return Err(problem(Reason::Missing, "expected labelled source axes"));
    }
    length(axes)?;
    Ok(())
}
impl<const N: usize, const S: usize> Indexer<N, S> {
    /// Check a finite rule over the full source domain. The function receives the
    /// original indices and the matching one-based positions. No closure is retained.
    pub fn new(source: [Axis; S], target: [Axis; N], mut rule: impl Rule<S, N>) -> Result<Self> {
        validate(&source)?;
        let count = length(&source)?;
        length(&target)?;
        rule.check(count)?;
        let mut table = Compiled::default();
        for k in 0..count {
            let p = coords(&source, k);
            let q = rule.coordinate(k, identities(&source, p), p)?;
            table.insert(k, flat(&target, q)?);
        }
        Ok(Self {
            source,
            target,
            table: Some(Arc::new(table)),
            exact: None,
        })
    }
    /// Source axes, target axes and whether every mapped coordinate has a unique preimage.
    pub fn describe(&self) -> IndexerInfo<'_, N, S> {
        IndexerInfo {
            source: &self.source,
            target: &self.target,
            injective: self
                .table
                .as_ref()
                .is_none_or(|t| t.reverse.values().all(Option::is_some)),
        }
    }
    fn resolve_flat(&self, indices: [&Index; S]) -> Result<usize> {
        let mut k = 0;
        for (axis, index) in self.source.iter().zip(indices) {
            k = k * axis.len + axis.position(index)?;
        }
        if let Some(t) = &self.table {
            lookup(&t.forward, k)
        } else {
            Ok(k)
        }
    }
    /// Resolve indices into canonical one-based target coordinates.
    pub fn resolve(&self, indices: [Index; S]) -> Result<[usize; N]> {
        Ok(coords(&self.target, self.resolve_flat(indices.each_ref())?))
    }
    /// Recover the unique set members, reporting absent and ambiguous preimages separately.
    pub fn inverse(&self, positions: [usize; N]) -> Result<[Index; S]> {
        let k = flat(&self.target, positions)?;
        let i = if let Some(t) = &self.table {
            lookup(&t.reverse, k)?
        } else {
            k
        };
        Ok(identities(&self.source, coords(&self.source, i)))
    }
    /// Apply this mapping followed by a mapping whose ordered source axes match the target.
    pub fn compose<const M: usize>(&self, next: &Indexer<M, N>) -> Result<Indexer<M, S>> {
        if self.target != next.source {
            return Err(problem(Reason::Mismatch, "intermediate axes do not match"));
        }
        let mut table = Compiled::default();
        for k in 0..length(&self.source)? {
            let mid = match &self.table {
                None => k,
                Some(t) => match t.forward.get(&k) {
                    None => continue,
                    Some(None) => {
                        return Err(problem(
                            Reason::Duplicate,
                            "ambiguous intermediate coordinate",
                        ));
                    }
                    Some(Some(p)) => *p,
                },
            };
            let end = match &next.table {
                None => mid,
                Some(t) => match t.forward.get(&mid) {
                    None => continue,
                    Some(None) => {
                        return Err(problem(Reason::Duplicate, "ambiguous target coordinate"));
                    }
                    Some(Some(p)) => *p,
                },
            };
            table.insert(k, end)
        }
        Ok(Indexer {
            source: self.source.clone(),
            target: next.target.clone(),
            exact: next.exact.clone(),
            table: Some(Arc::new(table)),
        })
    }
    /// Encode the finite relation, including collisions in either direction.
    /// An absent table denotes the direct, position-preserving mapping.
    pub(crate) fn record(&self) -> Option<Vec<(usize, usize)>> {
        let t = self.table.as_ref()?;
        let mut rows: Vec<_> = if t.forward.values().all(Option::is_some) {
            t.forward.iter().map(|(&a, b)| (a, b.unwrap())).collect()
        } else {
            t.reverse
                .iter()
                .map(|(&b, a)| (a.expect("broadcast maps each target to one source"), b))
                .collect()
        };
        rows.sort_unstable();
        Some(rows)
    }
    pub(crate) fn history(&self) -> Option<&Lineage> {
        self.exact.as_deref()
    }
    pub(crate) fn recover(
        source: [Axis; S],
        target: [Axis; N],
        exact: Option<Arc<Lineage>>,
        relation: Option<&[(usize, usize)]>,
    ) -> Result<Self> {
        validate(&source)?;
        let table = relation.map(|pairs| {
            let mut t = Compiled::default();
            for &(a, b) in pairs {
                t.insert(a, b);
            }
            Arc::new(t)
        });
        Ok(Self {
            source,
            target,
            exact,
            table,
        })
    }
    /// Mapped access checks the target and its origin on every use.
    /// Resolve borrowed indices without copying the index set or the target axes.
    pub(crate) fn component_offset(
        &self,
        indices: [&Index; S],
        axes: &[Axis; N],
        history: impl FnOnce() -> Option<Arc<Lineage>>,
    ) -> Result<usize> {
        if axes != &self.target || self.exact.is_some() && self.exact != history() {
            return Err(problem(
                Reason::Mismatch,
                "incompatible target axes or view mapping",
            ));
        }
        self.resolve_flat(indices)
    }
    pub(crate) fn derived(
        target: [Axis; N],
        history: Option<Arc<Lineage>>,
        refs: [AxisRef; S],
    ) -> Result<Self> {
        let mut stages = Vec::new();
        let mut axes = target.as_slice();
        let mut link = history.as_deref();
        let order = loop {
            if axes.len() == S && axes.iter().all(|a| a.set_id().is_some()) {
                let mut order = [0; S];
                let mut valid = true;
                for (i, key) in refs.iter().enumerate() {
                    match key.find(axes) {
                        Ok(j) if !order[..i].contains(&j) => order[i] = j,
                        Ok(_) => return Err(problem(Reason::Duplicate, "source axis repeated")),
                        Err(e) if e.reason == Reason::Missing && link.is_some() => {
                            valid = false;
                            break;
                        }
                        Err(e) => return Err(e),
                    }
                }
                if valid {
                    break order;
                }
            }
            let stage = link.ok_or_else(|| {
                problem(Reason::Missing, "requested labelled axes are unavailable")
            })?;
            stages.push(stage);
            axes = &stage.axes;
            link = stage.earlier.as_deref();
        };
        let source = std::array::from_fn(|i| axes[order[i]].clone());
        validate(&source)?;
        let mut table = None;
        if !stages.is_empty() || order.iter().enumerate().any(|(i, &j)| i != j) {
            let mut map = Compiled::default();
            for k in 0..length(&target)? {
                let mut offset = k;
                for stage in &stages {
                    offset = stage.resolve(offset);
                }
                let mut p = [0; S];
                for j in (0..S).rev() {
                    p[j] = offset % axes[j].len;
                    offset /= axes[j].len;
                }
                let from = order.iter().fold(0, |n, &j| n * axes[j].len + p[j]);
                map.insert(from, k);
            }
            table = Some(Arc::new(map));
        }
        let guard = !stages.is_empty();
        Ok(Self {
            source,
            target,
            table,
            exact: if guard { history } else { None },
        })
    }
}

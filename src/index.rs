//! Mathematical indices and the correspondence between axes. Positions begin at one.
use crate::{Category, Error, ObjectId, Reason, Result, Runtime};
use std::{collections::HashMap, sync::Arc};

/// An integer, label or ordered compound key within an index set.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum Key {
    /// Mathematical integer, including zero and negative values.
    Integer(i64),
    /// Named member.
    Label(String),
    /// A compound member with ordered components.
    Tuple(Vec<Key>),
}
impl From<i64> for Key {
    fn from(x: i64) -> Self {
        Self::Integer(x)
    }
}
impl From<&str> for Key {
    fn from(x: &str) -> Self {
        Self::Label(x.into())
    }
}
impl From<String> for Key {
    fn from(x: String) -> Self {
        Self::Label(x)
    }
}

/// An identity independent of all tensors and physical layouts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Index {
    set: ObjectId,
    key: Arc<Key>,
}
impl Index {
    /// Set identity and key. Both participate in equality.
    pub fn describe(&self) -> (ObjectId, &Key) {
        (self.set, &self.key)
    }
}
/// A finite collection of unique indices in declaration order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexSet {
    pub(crate) id: ObjectId,
    indices: Arc<[Index]>,
    keys: Arc<HashMap<Arc<Key>, usize>>,
}
pub(crate) fn problem(reason: Reason, detail: impl Into<String>) -> Error {
    Error::new("index", Category::Index, reason, detail)
}
pub(crate) fn mismatch(detail: impl Into<String>) -> Error {
    Error::new("shape", Category::Shape, Reason::Mismatch, detail)
}
impl IndexSet {
    /// Give these keys a new set identity. Duplicate keys fail construction.
    pub fn new<K: Into<Key>>(keys: impl IntoIterator<Item = K>) -> Result<Self> {
        Runtime::current().map_err(|e| e.during("IndexSet.new"))?;
        Self::with_id(ObjectId::fresh(), keys)
    }
    pub(crate) fn with_id<K: Into<Key>>(
        id: ObjectId,
        keys: impl IntoIterator<Item = K>,
    ) -> Result<Self> {
        let mut seen = HashMap::new();
        let mut indices = Vec::new();
        for key in keys {
            let key = Arc::new(key.into());
            if seen.insert(key.clone(), indices.len()).is_some() {
                return Err(problem(Reason::Duplicate, format!("key {key:?}")));
            }
            indices.push(Index { set: id, key });
        }
        Ok(Self {
            id,
            indices: indices.into(),
            keys: Arc::new(seen),
        })
    }
    pub(crate) fn existing(indices: Vec<Index>) -> Result<Self> {
        let id = indices.first().map_or_else(ObjectId::fresh, |i| i.set);
        let mut keys = HashMap::new();
        for (p, index) in indices.iter().enumerate() {
            if index.set != id {
                return Err(problem(Reason::Mismatch, "unrelated indices in a set"));
            }
            if keys.insert(index.key.clone(), p).is_some() {
                return Err(problem(Reason::Duplicate, "duplicate index"));
            }
        }
        Ok(Self {
            id,
            indices: indices.into(),
            keys: Arc::new(keys),
        })
    }
    pub(crate) fn position(&self, i: &Index) -> Result<usize> {
        if i.set == self.id
            && let Some(p) = self.keys.get(&i.key)
        {
            return Ok(*p);
        }
        Err(problem(Reason::Missing, format!("index outside set {i:?}")))
    }
    pub(crate) fn axis(&self) -> Result<Axis> {
        Axis::new(
            self.indices.len(),
            Some((self, self.indices.to_vec())),
            None,
        )
    }
    /// Ordered identities, including members absent from any particular axis.
    pub fn members(&self) -> &[Index] {
        &self.indices
    }
    /// Look up an existing key.
    pub fn index(&self, key: impl Into<Key>) -> Result<Index> {
        let key = key.into();
        self.keys
            .get(&key)
            .map(|&i| self.indices[i].clone())
            .ok_or_else(|| problem(Reason::Missing, format!("key {key:?}")))
    }
}

/// The active ordered members of a set, including a set with no active members.
#[derive(Debug)]
struct Members {
    set: ObjectId,
    indices: Vec<Index>,
    lookup: HashMap<Index, usize>,
    // One immutable correspondence per ordering. Weak ownership avoids
    // retaining another set or creating a cycle between opposing mappings.
    recent: std::sync::Mutex<Option<Correspondence>>,
}
#[derive(Debug)]
struct Correspondence {
    target: std::sync::Weak<Members>,
    positions: Option<Arc<[usize]>>,
}
impl PartialEq for Members {
    fn eq(&self, other: &Self) -> bool {
        self.set == other.set && self.indices == other.indices
    }
}
impl Eq for Members {}

/// An immutable positional or labelled axis. Clones share its index mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Axis {
    pub(crate) len: usize,
    members: Option<Arc<Members>>,
    role: Option<Arc<str>>,
}
impl Axis {
    pub(crate) fn set_id(&self) -> Option<ObjectId> {
        self.members.as_ref().map(|m| m.set)
    }
    pub(crate) fn relabel(&self, indices: Vec<Index>) -> Result<Self> {
        let id = self
            .set_id()
            .ok_or_else(|| problem(Reason::Missing, "membership edit requires a labelled axis"))?;
        Self::build(indices.len(), Some((id, indices)), self.role.clone())
    }
    pub(crate) fn subset(&self, positions: &[usize]) -> Result<Self> {
        let labels = self.members.as_ref().map(|m| {
            (
                m.set,
                positions.iter().map(|&i| m.indices[i].clone()).collect(),
            )
        });
        Self::build(positions.len(), labels, self.role.clone())
    }
    /// Specify extent, optional set and ordered active indices, and optional mathematical role.
    pub fn new(
        extent: usize,
        labels: Option<(&IndexSet, Vec<Index>)>,
        role: Option<&str>,
    ) -> Result<Self> {
        Runtime::current().map_err(|e| e.during("Axis.new"))?;
        Self::build(extent, labels.map(|(s, v)| (s.id, v)), role.map(Into::into))
    }
    pub(crate) fn build(
        len: usize,
        labels: Option<(ObjectId, Vec<Index>)>,
        role: Option<Arc<str>>,
    ) -> Result<Self> {
        let members = if let Some((set, indices)) = labels {
            if indices.len() != len {
                return Err(mismatch("extent and active member count differ"));
            }
            let mut lookup = HashMap::new();
            for (i, index) in indices.iter().enumerate() {
                if index.set != set {
                    return Err(problem(Reason::Mismatch, "member belongs to another set"));
                }
                if lookup.insert(index.clone(), i).is_some() {
                    return Err(problem(Reason::Duplicate, "repeated active identity"));
                }
            }
            Some(Arc::new(Members {
                set,
                indices,
                lookup,
                recent: Default::default(),
            }))
        } else {
            None
        };
        Ok(Self { len, members, role })
    }
    /// Extent, active indices if labelled and optional role.
    pub fn describe(&self) -> (usize, Option<&[Index]>, Option<&str>) {
        (
            self.len,
            self.members.as_ref().map(|m| m.indices.as_slice()),
            self.role.as_deref(),
        )
    }
    pub(crate) fn position(&self, index: &Index) -> Result<usize> {
        self.members
            .as_ref()
            .and_then(|m| m.lookup.get(index))
            .copied()
            .ok_or_else(|| {
                problem(
                    Reason::Missing,
                    format!("inactive or unrelated index {index:?}"),
                )
            })
    }
    /// Map left positions to right positions. Identical orders need no lookup table.
    pub(crate) fn pair(&self, rhs: &Axis) -> Result<Option<Vec<usize>>> {
        self.shared_pair(rhs).map(|map| map.map(|p| p.to_vec()))
    }
    pub(crate) fn shared_pair(&self, rhs: &Axis) -> Result<Option<Arc<[usize]>>> {
        if self.len != rhs.len {
            return Err(mismatch("axis extents differ"));
        }
        match (&self.members, &rhs.members) {
            (None, None) => Ok(None),
            (Some(a), Some(b)) if a.set == b.set => {
                if Arc::ptr_eq(a, b) {
                    return Ok(None);
                }
                if let Some(hit) = a.recent.lock().unwrap().as_ref()
                    && hit.target.as_ptr() == Arc::as_ptr(b)
                {
                    return Ok(hit.positions.clone());
                }
                let positions = if a.indices == b.indices {
                    None
                } else {
                    let mut v = crate::storage::buffer(self.len)?;
                    if a.indices.iter().eq(b.indices.iter().rev()) {
                        v.extend((0..self.len).rev());
                    } else {
                        for index in &a.indices {
                            v.push(rhs.position(index)?);
                        }
                    }
                    Some(Arc::from(v))
                };
                *a.recent.lock().unwrap() = Some(Correspondence {
                    target: Arc::downgrade(b),
                    positions: positions.clone(),
                });
                Ok(positions)
            }
            _ => Err(problem(
                Reason::Mismatch,
                "unrelated axes require an explicit correspondence",
            )),
        }
    }
}
/// Explicit address in logical space, independent of storage.
#[derive(Debug, Clone)]
pub struct Address<const N: usize>(AddressKind<N>);
#[derive(Debug, Clone)]
enum AddressKind<const N: usize> {
    Canonical([usize; N]),
    Flat(usize),
    ByIndex([Index; N]),
    Mapped(Box<crate::mapping::Mapped<N>>),
}
impl<const N: usize> Address<N> {
    /// One-based position per axis.
    pub fn canonical(coords: [usize; N]) -> Self {
        Self(AddressKind::Canonical(coords))
    }
    /// One-based position with the last index varying fastest.
    pub fn flat(position: usize) -> Self {
        Self(AddressKind::Flat(position))
    }
    /// One declared identity per axis.
    pub fn by_index(indices: [Index; N]) -> Self {
        Self(AddressKind::ByIndex(indices))
    }
    /// Apply an explicit reusable mapping.
    pub fn mapped<const S: usize>(indexer: &crate::Indexer<N, S>, indices: [Index; S]) -> Self {
        Self(AddressKind::Mapped(Box::new(indexer.address(indices))))
    }
    pub(crate) fn offset(
        &self,
        axes: &[Axis; N],
        lineage: impl FnOnce() -> Option<Arc<crate::selection::Lineage>>,
    ) -> Result<usize> {
        match &self.0 {
            AddressKind::Canonical(c) => flat(axes, *c),
            AddressKind::Flat(p) => position(*p, length(axes)?),
            AddressKind::ByIndex(indices) => {
                let mut c = [0; N];
                for (i, index) in indices.iter().enumerate() {
                    c[i] = axes[i].position(index)? + 1;
                }
                flat(axes, c)
            }
            AddressKind::Mapped(request) => request.offset(axes, lineage),
        }
    }
}
pub(crate) fn length(axes: &[Axis]) -> Result<usize> {
    if axes.iter().any(|a| a.len == 0) {
        return Ok(0);
    }
    axes.iter().try_fold(1usize, |n, a| {
        n.checked_mul(a.len).ok_or_else(|| Error::capacity("shape"))
    })
}
pub(crate) fn position(p: usize, len: usize) -> Result<usize> {
    if p == 0 || p > len {
        return Err(problem(
            Reason::OutOfRange,
            format!("position {p} outside 1..={len}"),
        ));
    }
    Ok(p - 1)
}
pub(crate) fn flat<const N: usize>(axes: &[Axis; N], coords: [usize; N]) -> Result<usize> {
    length(axes)?;
    let mut offset = 0;
    for (axis, c) in axes.iter().zip(coords) {
        offset = offset * axis.len + position(c, axis.len)?;
    }
    Ok(offset)
}
/// Convert a known valid flat offset to public coordinates.
pub(crate) fn coords<const N: usize>(axes: &[Axis; N], mut offset: usize) -> [usize; N] {
    let mut c = [0; N];
    for i in (0..N).rev() {
        c[i] = offset % axes[i].len + 1;
        offset /= axes[i].len
    }
    c
}

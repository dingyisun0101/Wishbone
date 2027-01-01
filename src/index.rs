//! Mathematical indices and the correspondence between axes. Positions begin at one.
use crate::{Category, Error, ObjectId, Reason, Result};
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
    // Consecutive integer labels are common for vertices and components.
    // Treat the displacement only as a hint. Verify the complete identity
    // against the actual active order before bypassing the general map.
    #[inline]
    fn consecutive_position(&self, members: &[Index]) -> Option<usize> {
        let (Key::Integer(start), Key::Integer(value)) =
            (members.first()?.key.as_ref(), self.key.as_ref())
        else {
            return None;
        };
        let offset = usize::try_from(value.checked_sub(*start)?).ok()?;
        (members.get(offset)? == self).then_some(offset)
    }
    /// Set identity and key. Both participate in equality.
    pub fn describe(&self) -> IndexInfo<'_> {
        IndexInfo {
            set: self.set,
            key: &self.key,
        }
    }
}

/// The identity of a set member. Equal keys in different sets remain distinct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexInfo<'a> {
    /// Identity of the originating set.
    pub set: ObjectId,
    /// Key within this set.
    pub key: &'a Key,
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
    /// Give these keys a new set identity without starting a runtime.
    /// Duplicate keys fail construction.
    pub fn new<K: Into<Key>>(keys: impl IntoIterator<Item = K>) -> Result<Self> {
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
            && let Some(p) = i
                .consecutive_position(&self.indices)
                .or_else(|| self.keys.get(&i.key).copied())
        {
            return Ok(p);
        }
        Err(problem(Reason::Missing, format!("index outside set {i:?}")))
    }
    pub(crate) fn axis(&self) -> Axis {
        Axis::new(self, None)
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
    indices: Arc<[Index]>,
    lookup: Arc<HashMap<Arc<Key>, usize>>,
    // One immutable correspondence per ordering. Weak ownership avoids
    // retaining another set or creating a cycle between opposing mappings.
    recent: std::sync::Mutex<Option<Correspondence>>,
}
#[derive(Debug)]
struct Correspondence {
    target: std::sync::Weak<Members>,
    order: MemberOrder,
}
#[derive(Clone, Debug, Default)]
pub(crate) struct MemberOrder {
    pub(crate) positions: Option<Arc<[usize]>>,
    pub(crate) reversed: bool,
}
impl PartialEq for Members {
    fn eq(&self, other: &Self) -> bool {
        self.set == other.set && self.indices == other.indices
    }
}
impl Eq for Members {}

/// The source fixes the extent. Only an explicit ordering needs validation.
pub trait AxisSource: sealed::Source {
    /// `Axis` for an extent or complete set, `Result<Axis>` for selected indices.
    type Output;
    #[doc(hidden)]
    fn into_axis(self, role: Option<&str>) -> Self::Output;
}

mod sealed {
    pub trait Source {}
    impl Source for usize {}
    impl Source for &super::IndexSet {}
    impl<I> Source for (&super::IndexSet, I) {}
}

impl AxisSource for usize {
    type Output = Axis;
    fn into_axis(self, role: Option<&str>) -> Axis {
        Axis {
            len: self,
            members: None,
            role: role.map(Into::into),
        }
    }
}
impl AxisSource for &IndexSet {
    type Output = Axis;
    fn into_axis(self, role: Option<&str>) -> Axis {
        // Full axes share immutable keys and ordering. Each keeps its own
        // correspondence cache so no cache owns another axis permanently.
        Axis {
            len: self.indices.len(),
            members: Some(Arc::new(Members {
                set: self.id,
                indices: self.indices.clone(),
                lookup: self.keys.clone(),
                recent: Default::default(),
            })),
            role: role.map(Into::into),
        }
    }
}
impl<I: IntoIterator> AxisSource for (&IndexSet, I)
where
    I::Item: std::borrow::Borrow<Index>,
{
    type Output = Result<Axis>;
    fn into_axis(self, role: Option<&str>) -> Self::Output {
        use std::borrow::Borrow;
        let indices: Vec<Index> = self
            .1
            .into_iter()
            .map(|index| index.borrow().clone())
            .collect();
        Axis::build(
            indices.len(),
            Some((self.0.id, indices)),
            role.map(Into::into),
        )
    }
}

/// A borrowed description. An empty labelled axis has `Some(&[])` as its indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisInfo<'a> {
    /// Number of active positions.
    pub extent: usize,
    /// Active identities in logical order, absent for a positional axis.
    pub indices: Option<&'a [Index]>,
    /// Optional mathematical role supplied at construction.
    pub role: Option<&'a str>,
}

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
    /// Declare a positional extent, an entire set, or an explicit ordering.
    /// Only the last form can fail, on duplicate or unrelated identities.
    ///
    /// ```
    /// use wishbone::prelude::*;
    /// # fn main() -> wishbone::Result<()> {
    /// let xyz = Axis::new(3, Some("component"));
    /// let modes = IndexSet::new([0, 1, -1])?;
    /// let all = Axis::new(&modes, Some("mode"));
    /// let negative = modes.index(-1)?;
    /// let subset = Axis::new((&modes, [&negative]), Some("mode"))?;
    /// assert_eq!(subset.describe().extent, 1);
    /// # Ok(()) }
    /// ```
    #[expect(
        clippy::new_ret_no_self,
        reason = "the sealed source selects Axis or Result<Axis>"
    )]
    pub fn new<S: AxisSource>(source: S, role: Option<&str>) -> S::Output {
        source.into_axis(role)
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
                if lookup.insert(index.key.clone(), i).is_some() {
                    return Err(problem(Reason::Duplicate, "repeated active identity"));
                }
            }
            Some(Arc::new(Members {
                set,
                indices: indices.into(),
                lookup: Arc::new(lookup),
                recent: Default::default(),
            }))
        } else {
            None
        };
        Ok(Self { len, members, role })
    }
    /// Extent, active indices if labelled and optional role.
    pub fn describe(&self) -> AxisInfo<'_> {
        AxisInfo {
            extent: self.len,
            indices: self.members.as_ref().map(|m| m.indices.as_ref()),
            role: self.role.as_deref(),
        }
    }
    pub(crate) fn position(&self, index: &Index) -> Result<usize> {
        self.members
            .as_ref()
            .filter(|m| index.set == m.set)
            .and_then(|m| {
                index
                    .consecutive_position(&m.indices)
                    .or_else(|| m.lookup.get(&index.key).copied())
            })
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
        self.shared_order(rhs).map(|order| order.positions)
    }
    /// Cache the exact order test with the correspondence. Endpoints alone
    /// cannot establish reversal when interior members can be permuted.
    pub(crate) fn shared_order(&self, rhs: &Axis) -> Result<MemberOrder> {
        if self.len != rhs.len {
            return Err(mismatch("axis extents differ"));
        }
        match (&self.members, &rhs.members) {
            (None, None) => Ok(MemberOrder::default()),
            (Some(a), Some(b)) if a.set == b.set => {
                if Arc::ptr_eq(a, b) {
                    return Ok(MemberOrder::default());
                }
                if let Some(hit) = a.recent.lock().unwrap().as_ref()
                    && hit.target.as_ptr() == Arc::as_ptr(b)
                {
                    return Ok(hit.order.clone());
                }
                let mut reversed = false;
                let positions = if a.indices == b.indices {
                    None
                } else {
                    let mut v = crate::storage::buffer(self.len)?;
                    if a.indices.iter().eq(b.indices.iter().rev()) {
                        reversed = true;
                        v.extend((0..self.len).rev());
                    } else {
                        for index in a.indices.iter() {
                            v.push(rhs.position(index)?);
                        }
                    }
                    Some(Arc::from(v))
                };
                let order = MemberOrder {
                    positions,
                    reversed,
                };
                *a.recent.lock().unwrap() = Some(Correspondence {
                    target: Arc::downgrade(b),
                    order: order.clone(),
                });
                Ok(order)
            }
            _ => Err(problem(
                Reason::Mismatch,
                "unrelated axes require an explicit correspondence",
            )),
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

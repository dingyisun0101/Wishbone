//! Logical storage with bit-preserving uniform, exception and contiguous layouts.
use crate::accelerator::Route;
use crate::memory::Allocation;
mod sparse;
use crate::{
    Calculation, Category, DType, Domain, Error, ObjectId, Reason, Result, Runtime, Scalar,
    destination::{Independent, Output},
    index::{mismatch, position},
    runtime::{Owner, run},
};
pub(crate) use sparse::{Entries, Rows};
use std::sync::Arc;

/// Fill every logical entry with this value.
pub struct Fill<V>(pub V);
/// Supply one value for every logical entry, in canonical order.
pub struct Values<V>(pub V);
/// Background and one-based position/value exceptions.
pub struct Exceptions<V>(pub V, pub Vec<(usize, V)>);

/// Checked initialization choices for storage and tensors.
pub enum Initial<D: Domain, T: DType> {
    /// Single repeated value.
    Fill(Scalar<D, T>),
    /// Ordered values.
    Values(Vec<Scalar<D, T>>),
    /// Background with explicit replacements.
    Exceptions(Scalar<D, T>, Vec<(usize, Scalar<D, T>)>),
    /// Transfer a compatible existing owner.
    Storage(Storage<D, T>),
}
impl<D: Domain, T: DType> From<Storage<D, T>> for Initial<D, T> {
    fn from(v: Storage<D, T>) -> Self {
        Self::Storage(v)
    }
}
impl<D: Domain, T: DType> From<Fill<Scalar<D, T>>> for Initial<D, T> {
    fn from(v: Fill<Scalar<D, T>>) -> Self {
        Self::Fill(v.0)
    }
}
impl<D: Domain, T: DType> From<Exceptions<Scalar<D, T>>> for Initial<D, T> {
    fn from(v: Exceptions<Scalar<D, T>>) -> Self {
        Self::Exceptions(v.0, v.1)
    }
}
impl<D: Domain, T: DType> From<Values<Vec<Scalar<D, T>>>> for Initial<D, T> {
    fn from(v: Values<Vec<Scalar<D, T>>>) -> Self {
        Self::Values(v.0)
    }
}
impl<D: Domain, T: DType, const N: usize> From<Values<[Scalar<D, T>; N]>> for Initial<D, T> {
    fn from(v: Values<[Scalar<D, T>; N]>) -> Self {
        Self::Values(v.0.into())
    }
}

/// Physical category observed by the caller. The runtime alone selects it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// One background for the entire object.
    Uniform,
    /// Sorted deviations from a background.
    Sparse,
    /// Contiguous logical values.
    Dense,
}
/// Logical identity and current payload use, excluding object metadata.
#[derive(Clone, Debug)]
pub struct StorageInfo {
    /// Stable identity.
    pub id: ObjectId,
    /// Number of logical entries.
    pub length: usize,
    /// Component type.
    pub dtype: &'static str,
    /// Active representation.
    pub layout: Layout,
    /// Allocated bytes for payloads and sparse positions.
    pub bytes: usize,
}
#[derive(Debug)]
pub(crate) enum Buffer<V: Send + 'static> {
    Uniform(V),
    Sparse(V, Box<Entries<V>>),
    Dense(Arc<Allocation<V>>),
}
/// Fixed-length logical collection. No access to backend buffers is exposed.
#[derive(Debug)]
pub struct Storage<D: Domain, T: DType> {
    pub(crate) id: Owner,
    pub(crate) len: usize,
    pub(crate) buffer: Buffer<Scalar<D, T>>,
}

/// Reserve an entire fallible result before exposing any element.
pub(crate) fn buffer<V>(n: usize) -> Result<Vec<V>> {
    Runtime::active()?.check_size::<V>("allocate", n)?;
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::capacity("allocate"))?;
    Ok(v)
}

impl<D: Domain, T: DType> Storage<D, T> {
    /// A negative result may reflect an invisible entry. Validate only
    /// the participating pairs before rejecting a calculation on a view.
    pub(crate) fn all_finite(&self) -> bool {
        match &self.buffer {
            Buffer::Uniform(v) => v.finite(),
            Buffer::Dense(v) => v.all_finite(),
            Buffer::Sparse(bg, v) => bg.finite() && v.all_finite(),
        }
    }
    /// Validate the logical length and initial values. No implicit numeric casts.
    pub fn new(
        length: usize,
        initial: impl crate::initialization::Contents<D, T, 1>,
    ) -> Result<Self> {
        run("storage.new", None, T::NAME, length, || {
            initial.initialize(&[crate::Axis::new(length, None)], length, Ok)
        })
    }
    pub(crate) fn build(len: usize, input: Initial<D, T>) -> Result<Self> {
        let data = match input {
            Initial::Storage(storage) => {
                if storage.len != len {
                    return Err(mismatch("storage length"));
                }
                return Ok(storage);
            }
            Initial::Values(v) => {
                if v.len() != len {
                    return Err(mismatch("initial value count"));
                }
                Runtime::active()?.check_size::<Scalar<D, T>>("values", v.capacity())?;
                Buffer::Dense(Arc::new(Allocation::from_vec(v)?))
            }
            Initial::Fill(x) => Buffer::Uniform(x),
            Initial::Exceptions(background, mut entries) => {
                entries.sort_unstable_by_key(|&(i, _)| i);
                if entries.windows(2).any(|w| w[0].0 == w[1].0) {
                    return Err(Error::new(
                        "exceptions",
                        Category::Conflict,
                        Reason::Duplicate,
                        "duplicate initial position",
                    ));
                }
                for (p, _) in &mut entries {
                    *p = position(*p, len)?
                }
                entries.retain(|(_, v)| !background.same_bits(v));
                Runtime::active()?
                    .check_size::<(usize, Scalar<D, T>)>("exceptions", entries.capacity())?;
                if entries.is_empty() {
                    Buffer::Uniform(background)
                } else {
                    Buffer::Sparse(background, Box::new(Entries::new(entries)?))
                }
            }
        };
        Ok(Self {
            id: Owner::fresh(),
            len,
            buffer: data,
        })
    }
    pub(crate) fn dense(id: Owner, v: Vec<Scalar<D, T>>) -> Result<Self> {
        Ok(Self::allocated(id, Allocation::from_vec(v)?))
    }
    pub(crate) fn allocated(id: Owner, data: Allocation<Scalar<D, T>>) -> Self {
        Self {
            id,
            len: data.len(),
            buffer: Buffer::Dense(Arc::new(data)),
        }
    }
    /// Report logical length and physical use without exposing memory.
    pub fn describe(&self) -> StorageInfo {
        let (layout, bytes) = match &self.buffer {
            Buffer::Uniform(_) => (Layout::Uniform, size_of::<Scalar<D, T>>()),
            Buffer::Sparse(_, v) => (
                Layout::Sparse,
                size_of::<Scalar<D, T>>() + v.capacity() * size_of::<(usize, Scalar<D, T>)>(),
            ),
            Buffer::Dense(v) => (Layout::Dense, v.capacity() * size_of::<Scalar<D, T>>()),
        };
        StorageInfo {
            id: self.id.id(),
            length: self.len,
            dtype: T::NAME,
            layout,
            bytes,
        }
    }
    /// Visit exceptions directly when the implicit background is zero.
    pub(crate) fn nonzero(
        &self,
        mut visit: impl FnMut(usize, Scalar<D, T>) -> Result<()>,
    ) -> Result<()> {
        let zero = Scalar::zero();
        match &self.buffer {
            Buffer::Sparse(bg, v) if *bg == zero => {
                for &(i, x) in v.iter() {
                    if x != zero {
                        visit(i, x)?
                    }
                }
            }
            Buffer::Uniform(bg) if *bg == zero => {}
            _ => {
                for (i, x) in self.iter().enumerate() {
                    if x != zero {
                        visit(i, x)?
                    }
                }
            }
        }
        Ok(())
    }
    pub(crate) fn get(&self, i: usize) -> Scalar<D, T> {
        match &self.buffer {
            Buffer::Uniform(v) => *v,
            Buffer::Dense(v) => v[i],
            Buffer::Sparse(bg, v) => v
                .binary_search_by_key(&i, |e| e.0)
                .map(|k| v[k].1)
                .unwrap_or(*bg),
        }
    }
    /// Read one wrapped value by one-based position.
    pub fn read_entry(&self, p: usize) -> Result<Scalar<D, T>> {
        run("read_entry", Some(self.id.observe()), T::NAME, 1, || {
            Ok(self.get(position(p, self.len)?))
        })
    }
    /// Iterate in canonical order, visiting a sparse exception at most once.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Scalar<D, T>> + '_ {
        let mut next = 0;
        (0..self.len).map(move |i| match &self.buffer {
            Buffer::Uniform(v) => *v,
            Buffer::Dense(v) => v[i],
            Buffer::Sparse(bg, v) => {
                if next < v.len() && v[next].0 == i {
                    next += 1;
                    v[next - 1].1
                } else {
                    *bg
                }
            }
        })
    }
    pub(crate) fn private_dense(&mut self) -> bool {
        matches!(&mut self.buffer,Buffer::Dense(v) if Arc::strong_count(v)==1)
    }
    /// Replace one value. Materialize only when the sparse positions no longer save space.
    pub fn write_entry(&mut self, p: usize, value: Scalar<D, T>) -> Result<()> {
        run("write_entry", Some(self.id.observe()), T::NAME, 1, || {
            self.set(position(p, self.len)?, value)
        })
    }
    pub(crate) fn set(&mut self, i: usize, value: Scalar<D, T>) -> Result<()> {
        let (base, used) = match &mut self.buffer {
            Buffer::Dense(v) => {
                if Arc::get_mut(v).is_none() {
                    *v = Arc::new(Allocation::copy(v)?);
                }
                Arc::get_mut(v).expect("private numerical buffer")[i] = value;
                return Ok(());
            }
            Buffer::Uniform(bg) => (*bg, 0),
            Buffer::Sparse(bg, v) => {
                if let Ok(k) = v.binary_search_by_key(&i, |e| e.0) {
                    if value.same_bits(bg) {
                        v.remove(k);
                    } else {
                        v[k].1 = value
                    }
                    return Ok(());
                }
                (*bg, v.len())
            }
        };
        if value.same_bits(&base) {
            return Ok(());
        }
        let max =
            self.len.saturating_mul(size_of::<Scalar<D, T>>()) / size_of::<(usize, Scalar<D, T>)>();
        if used >= max {
            let from = self.describe().layout;
            let start = crate::runtime::layout_start();
            let mut v = crate::memory::Draft::new(self.len)?;
            v.extend(self.iter());
            v[i] = value;
            self.buffer = Buffer::Dense(Arc::new(v.finish()?));
            crate::runtime::layout_changed(from, self.describe(), start);
        } else if let Buffer::Sparse(_, v) = &mut self.buffer {
            let slot = v.partition_point(|e| e.0 < i);
            v.insert(slot, (i, value))?;
        } else {
            let start = crate::runtime::layout_start();
            let v = Allocation::filled(1, (i, value))?;
            self.buffer = Buffer::Sparse(base, Box::new(Entries::allocated(v)));
            crate::runtime::layout_changed(Layout::Uniform, self.describe(), start);
        }
        Ok(())
    }
    /// Set every entry without allocating a full collection.
    pub fn fill(&mut self, value: Scalar<D, T>) -> Result<()> {
        run("fill", Some(self.id.observe()), T::NAME, self.len, || {
            let from = self.describe().layout;
            let start = crate::runtime::layout_start();
            self.buffer = Buffer::Uniform(value);
            crate::runtime::layout_changed(from, self.describe(), start);
            Ok(())
        })
    }
    /// Merge two sorted exception lists in canonical order. Never evaluate an absent
    /// background pair, which could overflow even if every actual entry is valid.
    pub(crate) fn merged(
        &self,
        rhs: &Self,
        id: Owner,
        mut f: impl FnMut(usize, Scalar<D, T>, Scalar<D, T>) -> Result<Scalar<D, T>>,
    ) -> Result<Option<Self>> {
        let (Buffer::Sparse(a, xs), Buffer::Sparse(b, ys)) = (&self.buffer, &rhs.buffer) else {
            return Ok(None);
        };
        let capacity = xs.len().saturating_add(ys.len()).min(self.len);
        if capacity.saturating_mul(size_of::<(usize, Scalar<D, T>)>())
            > self.len.saturating_mul(size_of::<Scalar<D, T>>())
        {
            return Ok(None);
        }
        // A cancellation may leave only the background. Allocate only once
        // an exception is needed, preserving evaluation in coordinate order.
        let mut out = None;
        let (mut i, mut j, mut next) = (0, 0, 0);
        let mut background = None;
        while i < xs.len() || j < ys.len() {
            let p = xs.get(i).map_or(usize::MAX, |x| x.0);
            let q = ys.get(j).map_or(usize::MAX, |y| y.0);
            let k = p.min(q);
            if next < k && background.is_none() {
                background = Some(f(next, *a, *b)?)
            }
            let x = if p == k {
                i += 1;
                xs[i - 1].1
            } else {
                *a
            };
            let y = if q == k {
                j += 1;
                ys[j - 1].1
            } else {
                *b
            };
            let value = f(k, x, y)?;
            if background.is_none_or(|bg| !bg.same_bits(&value)) {
                if out.is_none() {
                    out = Some(crate::memory::Draft::new(capacity)?);
                }
                if let Some(entries) = &mut out {
                    entries.push((k, value));
                }
            }
            next = k + 1;
        }
        if next < self.len && background.is_none() {
            background = Some(f(next, *a, *b)?)
        }
        let bg = background.unwrap_or_else(Scalar::zero);
        if let Some(entries) = &mut out {
            entries.retain(|(_, v)| !bg.same_bits(v));
        }
        let data = match out {
            Some(entries) if !entries.is_empty() => {
                Buffer::Sparse(bg, Box::new(Entries::allocated(entries.finish()?)))
            }
            _ => Buffer::Uniform(bg),
        };
        Ok(Some(Self {
            id,
            len: self.len,
            buffer: data,
        }))
    }
    /// Evaluate a pointwise function in logical order while visiting a repeated value once.
    /// If a background is absent, it cannot cause an error in an otherwise valid operation.
    pub(crate) fn transform<U: DType>(
        &self,
        id: Owner,
        f: impl Fn(usize, Scalar<D, T>) -> Result<Scalar<D, U>> + Sync,
    ) -> Result<Storage<D, U>> {
        let len = self.len;
        let data = match &self.buffer {
            Buffer::Uniform(bg) => {
                Buffer::Uniform(if len == 0 { Scalar::zero() } else { f(0, *bg)? })
            }
            Buffer::Sparse(bg, entries) => {
                let mut transformed = crate::memory::Draft::new(entries.len())?;
                let mut background = None;
                let mut next = 0;
                for &(i, value) in entries.iter() {
                    if i > next && background.is_none() {
                        background = Some(f(next, *bg)?)
                    }
                    transformed.push((i, f(i, value)?));
                    next = i + 1;
                }
                if next < len && background.is_none() {
                    background = Some(f(next, *bg)?)
                }
                let bg = background.unwrap_or_else(Scalar::zero);
                transformed.retain(|(_, value)| !bg.same_bits(value));
                if transformed.is_empty() {
                    Buffer::Uniform(bg)
                } else {
                    Buffer::Sparse(bg, Box::new(Entries::allocated(transformed.finish()?)))
                }
            }
            Buffer::Dense(entries) => {
                let result =
                    Allocation::build(len, || crate::cpu::generate(len, 1, |i| f(i, entries[i])))?;
                Buffer::Dense(Arc::new(result))
            }
        };
        Ok(Storage {
            id,
            len,
            buffer: data,
        })
    }
    pub(crate) fn duplicate(&self) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return crate::accelerator::convert_storage(self, Owner::fresh());
        }
        let data = match &self.buffer {
            Buffer::Uniform(x) => Buffer::Uniform(*x),
            Buffer::Sparse(x, entries) => {
                Buffer::Sparse(*x, Box::new(Entries::allocated(Allocation::copy(entries)?)))
            }
            Buffer::Dense(entries) => Buffer::Dense(Arc::new(Allocation::copy(entries)?)),
        };
        Ok(Self {
            id: Owner::fresh(),
            len: self.len,
            buffer: data,
        })
    }
}
impl<D: Domain, T: DType, S: Independent<Storage<D, T>>> Calculation<Storage<D, T>, S> {
    /// Duplicate the logical values with a fresh identity and independent writes.
    pub fn copy(self) -> Result<Output<Storage<D, T>>> {
        let _placement = self.enter(Route::Structural("copy"))?;
        let src = self.slot.get();
        run("copy", Some(src.id.observe()), T::NAME, src.len, || {
            src.duplicate().map(Output::ready)
        })
    }
}

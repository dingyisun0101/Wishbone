//! Fixed-order tensors and destination-aware calculations.
use crate::accelerator::Route;
use crate::{
    Address, Axis, Calculation, Category, DType, Domain, Error, Indexer, Reason, Result, ResultIn,
    Scalar, Storage, StorageInfo,
    destination::{Independent, Output, Recovery, SameObject, Slot, Transfer},
    dtype::Op,
    index::{coords, length, mismatch, position, problem},
    runtime::Owner,
    runtime::run,
    storage::buffer,
};

/// Correspondence for axes of equal order.
#[derive(Clone, Debug)]
pub struct Pairing(Option<Vec<(usize, Vec<usize>)>>);
impl Pairing {
    /// Pair corresponding axes by index identity or two unlabelled axes by position.
    pub const ALIGNED: Self = Self(None);
    pub(crate) fn is_aligned(&self) -> bool {
        self.0.is_none()
    }
    /// Extend an explicit component correspondence over already aligned membership axes.
    pub(crate) fn members(self, leading: &[Axis]) -> Result<Self> {
        let Some(pairs) = self.0 else {
            return Ok(Self::ALIGNED);
        };
        let mut all = Vec::new();
        for (i, a) in leading.iter().enumerate() {
            let mut map = buffer(a.len)?;
            map.extend(1..=a.len);
            all.push((i + 1, map));
        }
        for (axis, map) in pairs {
            all.push((
                axis.checked_add(leading.len())
                    .ok_or_else(|| mismatch("axis number overflow"))?,
                map,
            ))
        }
        Ok(Self(Some(all)))
    }
    /// For each left axis, supply a one-based right axis and a permutation of right positions.
    pub fn correspondence(pairs: Vec<(usize, Vec<usize>)>) -> Self {
        Self(Some(pairs))
    }
}

/// Associating logical axes once permits reuse throughout the component loop.
pub(crate) struct Alignment<const N: usize> {
    order: [usize; N],
    maps: [Option<std::sync::Arc<[usize]>>; N],
    pub(crate) direct: bool,
    reversed: bool,
}
impl<const N: usize> Alignment<N> {
    pub(crate) fn new(left: &[Axis; N], right: &[Axis; N], pairing: Pairing) -> Result<Self> {
        let mut reversed = false;
        let mut order = std::array::from_fn(|i| i);
        let mut maps = std::array::from_fn(|_| None);
        if let Some(pairs) = pairing.0 {
            if pairs.len() != N {
                return Err(mismatch("expected one correspondence for each axis"));
            }
            let mut used = [false; N];
            for (i, (p, mut map)) in pairs.into_iter().enumerate() {
                let j = position(p, N)?;
                if used[j] {
                    return Err(problem(Reason::Duplicate, "paired axis"));
                }
                used[j] = true;
                order[i] = j;
                if map.len() != left[i].len || map.len() != right[j].len {
                    return Err(mismatch("correspondence length"));
                }
                let mut seen = buffer(map.len())?;
                seen.resize(map.len(), false);
                for item in &mut map {
                    *item = position(*item, right[j].len)?;
                    if seen[*item] {
                        return Err(problem(Reason::Duplicate, "paired member"));
                    }
                    seen[*item] = true;
                }
                if i == 0 {
                    reversed = map.iter().copied().eq((0..map.len()).rev());
                }
                maps[i] = Some(map.into());
            }
        } else {
            for i in 0..N {
                let members = left[i].shared_order(&right[i])?;
                maps[i] = members.positions;
                if i == 0 {
                    reversed = members.reversed;
                }
            }
        }
        Ok(Self {
            order,
            direct: maps.iter().all(Option::is_none),
            reversed,
            maps,
        })
    }
    /// A sole leading permutation moves complete contiguous member blocks.
    pub(crate) fn leading(&self) -> Option<&[usize]> {
        if N > 0
            && self.order.iter().copied().eq(0..N)
            && self.maps[1..].iter().all(Option::is_none)
        {
            return self.maps[0].as_deref();
        }
        None
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn leading_map(&self) -> Option<&std::sync::Arc<[usize]>> {
        self.leading()?;
        self.maps[0].as_ref()
    }
    pub(crate) fn offset(&self, left: &[Axis; N], right: &[Axis; N], i: usize) -> usize {
        if self.direct {
            return i;
        }
        let c = coords(left, i);
        let mut target = [0; N];
        for k in 0..N {
            let p = c[k] - 1;
            target[self.order[k]] = self.maps[k].as_ref().map_or(p, |m| m[p]);
        }
        right.iter().zip(target).fold(0, |n, (a, t)| n * a.len + t)
    }
}

/// Reduction along the selected one-based axes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    /// Checked sum, starting at zero.
    SUM,
    /// Checked product, starting at one.
    PRODUCT,
    /// Minimum of a nonempty ordered domain.
    MINIMUM,
    /// Maximum of a nonempty ordered domain.
    MAXIMUM,
}

/// A numerical object with immutable axes and a single logical storage identity.
#[derive(Debug)]
pub struct Tensor<D: Domain, T: DType, const N: usize> {
    pub(crate) axes: [Axis; N],
    pub(crate) lineage: Option<std::sync::Arc<crate::selection::Lineage>>,
    pub(crate) storage: Storage<D, T>,
}
/// Logical and physical properties at the time of inspection.
#[derive(Debug)]
pub struct TensorInfo<const N: usize> {
    /// Ordered immutable axis descriptions.
    pub axes: [Axis; N],
    /// Logical extents.
    pub shape: [usize; N],
    /// Identity, component dtype, element count and storage use.
    pub storage: StorageInfo,
}

impl<D: Domain, T: DType, const N: usize> Tensor<D, T, N> {
    /// Validate fixed axes and initialization before publishing the tensor.
    pub fn new(
        axes: [Axis; N],
        input: impl crate::initialization::Contents<D, T, N>,
    ) -> Result<Self> {
        Self::initialize(axes, input, Ok)
    }
    pub(crate) fn initialize<R>(
        axes: [Axis; N],
        input: impl crate::initialization::Contents<D, T, N>,
        finish: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        let n = length(&axes)?;
        run("tensor.new", None, T::NAME, n, || {
            if N == 0 {
                return Err(mismatch("use Scalar when no indices are free"));
            }
            input.initialize(&axes, n, |storage| {
                finish(Self {
                    axes: axes.clone(),
                    lineage: None,
                    storage,
                })
            })
        })
    }
    /// Inspect axes without granting access to storage buffers.
    pub fn describe(&self) -> TensorInfo<N> {
        TensorInfo {
            axes: self.axes.clone(),
            shape: std::array::from_fn(|i| self.axes[i].len),
            storage: self.storage.describe(),
        }
    }
    /// True if every real and imaginary component is finite. Empty tensors pass.
    /// This host observation visits logical values without exporting a buffer.
    pub fn is_finite(&self) -> Result<bool> {
        self.observed("tensor.is_finite", || {
            Ok((0..self.storage.len).all(|i| self.storage.get(i).is_finite()))
        })
    }
    /// Transfer logical storage and its original axes.
    pub fn into_storage(self) -> (Storage<D, T>, [Axis; N]) {
        (self.storage, self.axes)
    }
    /// Build a reusable identity mapping over the current axes.
    pub fn indexer<const S: usize>(
        &self,
        source: [impl Into<crate::AxisRef>; S],
    ) -> Result<Indexer<N, S>> {
        Indexer::derived(
            self.axes.clone(),
            self.lineage.clone(),
            source.map(Into::into),
        )
    }
    /// Resolve a logical address and return its scalar.
    pub fn read_component(&self, address: impl Address<N>) -> Result<Scalar<D, T>> {
        run(
            "read_component",
            Some(self.storage.id.observe()),
            T::NAME,
            1,
            || {
                Ok(self
                    .storage
                    .get(crate::address::offset(address, &self.axes, || {
                        self.lineage.clone()
                    })?))
            },
        )
    }
    /// Replace one addressed value. No implicit conversion or layout argument.
    pub fn write_component(&mut self, address: impl Address<N>, value: Scalar<D, T>) -> Result<()> {
        run(
            "write_component",
            Some(self.storage.id.observe()),
            T::NAME,
            1,
            || {
                self.storage.set(
                    crate::address::offset(address, &self.axes, || self.lineage.clone())?,
                    value,
                )
            },
        )
    }
    pub(crate) fn map<U: DType>(
        &self,
        id: Owner,
        f: impl Fn(usize, Scalar<D, T>) -> Result<Scalar<D, U>> + Sync,
    ) -> Result<Tensor<D, U, N>> {
        let data = crate::memory::Allocation::build(self.storage.len, || {
            crate::cpu::generate(self.storage.len, 1, |i| {
                f(i, self.storage.get(i)).map_err(|e| e.at(coords(&self.axes, i).to_vec()))
            })
        })?;
        Ok(Tensor {
            axes: self.axes.clone(),
            lineage: self.lineage.clone(),
            storage: Storage::allocated(id, data),
        })
    }
    pub(crate) fn converted<U: DType>(&self, id: Owner) -> Result<Tensor<D, U, N>> {
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            let storage = crate::accelerator::convert_storage(&self.storage, id).map_err(|e| {
                if let [p] = e.coordinate.as_slice() {
                    let c = coords(&self.axes, p - 1);
                    e.at(c.to_vec())
                } else {
                    e
                }
            })?;
            return Ok(self.with_storage(storage));
        }
        if let crate::storage::Buffer::Dense(data) = &self.storage.buffer {
            let values = crate::memory::Allocation::grouped(data.len(), 8, |simd| {
                let locate = |i, e: crate::Error| e.at(coords(&self.axes, i).to_vec());
                if simd && let Some(result) = crate::cpu::convert::native(data, locate)? {
                    return Ok(result);
                }
                crate::cpu::generate(data.len(), 1, |i| data[i].cast().map_err(|e| locate(i, e)))
            })?;
            return Ok(self.with_storage(Storage::allocated(id, values)));
        }
        self.transform(id, |x| x.cast())
    }
    pub(crate) fn transform<U: DType>(
        &self,
        id: Owner,
        f: impl Fn(Scalar<D, T>) -> Result<Scalar<D, U>> + Sync,
    ) -> Result<Tensor<D, U, N>> {
        let storage = self.storage.transform(id, |i, x| {
            f(x).map_err(|e| e.at(coords(&self.axes, i).to_vec()))
        })?;
        Ok(self.with_storage(storage))
    }
    fn with_storage<U: DType>(&self, storage: Storage<D, U>) -> Tensor<D, U, N> {
        if self.storage.id.id() == storage.id.id() {
            crate::runtime::layout_changed(
                self.storage.describe().layout,
                storage.describe(),
                None,
            );
        }
        Tensor {
            axes: self.axes.clone(),
            lineage: self.lineage.clone(),
            storage,
        }
    }
    pub(crate) fn observed<R>(
        &self,
        operation: &'static str,
        work: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        run(
            operation,
            Some(self.storage.id.observe()),
            T::NAME,
            self.storage.len,
            work,
        )
    }
    pub(crate) fn identity(&self, same: bool) -> Owner {
        if same {
            self.storage.id.clone()
        } else {
            Owner::fresh()
        }
    }
    pub(crate) fn binary<const K: usize>(
        &self,
        rhs: &Tensor<D, T, K>,
        pairing: Pairing,
        op: Op,
        same: bool,
    ) -> Result<Self> {
        let right: &[Axis; N] = rhs
            .axes
            .as_slice()
            .try_into()
            .map_err(|_| mismatch("operand order"))?;
        let align = Alignment::new(&self.axes, right, pairing)?;
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            let v = crate::View {
                storage: &rhs.storage,
                plan: crate::selection::Plan::root(right, None),
            };
            return crate::accelerator::paired(self, self.identity(same), &v, &align, op);
        }
        if let crate::storage::Buffer::Uniform(y) = rhs.storage.buffer {
            return self.by_scalar(y, op, same);
        }
        let id = self.identity(same);
        let result = self.paired(&rhs.storage, right, align, op, id)?;
        if same {
            crate::runtime::layout_changed(
                self.storage.describe().layout,
                result.storage.describe(),
                None,
            );
        }
        Ok(result)
    }
    fn paired(
        &self,
        rhs: &Storage<D, T>,
        right: &[Axis; N],
        align: Alignment<N>,
        op: Op,
        id: Owner,
    ) -> Result<Self> {
        if align.direct {
            if let (crate::storage::Buffer::Dense(x), crate::storage::Buffer::Dense(y)) =
                (&self.storage.buffer, &rhs.buffer)
            {
                return self.dense_result(x, y, op, id);
            }
            if let crate::storage::Buffer::Uniform(x) = self.storage.buffer {
                let storage = rhs.transform(id, |i, y| {
                    x.binary(op, y)
                        .map_err(|e| e.at(coords(&self.axes, i).to_vec()))
                })?;
                return Ok(Self {
                    axes: self.axes.clone(),
                    lineage: self.lineage.clone(),
                    storage,
                });
            }
            if let Some(storage) = self.storage.merged(rhs, id.clone(), |i, x, y| {
                x.binary(op, y)
                    .map_err(|e| e.at(coords(&self.axes, i).to_vec()))
            })? {
                return Ok(Self {
                    axes: self.axes.clone(),
                    lineage: self.lineage.clone(),
                    storage,
                });
            }
        }
        self.map(id, |i, x| {
            x.binary(op, rhs.get(align.offset(&self.axes, right, i)))
        })
    }
    pub(crate) fn transformed(&self, op: crate::unary::Unary<D, T>, same: bool) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            use crate::{TensorSource, accelerator as gpu};
            let id = self.identity(same);
            let storage = if matches!(&self.storage.buffer, crate::storage::Buffer::Dense(_)) {
                gpu::unary_view(&self.as_view(), op)?.storage(id)?
            } else {
                gpu::map_storage(&self.storage, id, |x| gpu::unary(x, op)).map_err(|e| {
                    if let [p] = e.coordinate.as_slice() {
                        let c = coords(&self.axes, p - 1);
                        e.at(c.to_vec())
                    } else {
                        e
                    }
                })?
            };
            return Ok(Self {
                axes: self.axes.clone(),
                lineage: self.lineage.clone(),
                storage,
            });
        }
        if let Some((binary, k)) = op.binary() {
            return self.by_scalar(k, binary, same);
        }
        self.transform(self.identity(same), |x| op.apply(x))
    }
    fn dense_result(
        &self,
        left: &[Scalar<D, T>],
        right: &[Scalar<D, T>],
        op: Op,
        id: Owner,
    ) -> Result<Self> {
        let out =
            crate::cpu::dense_output(left, right, op, |i, e| e.at(coords(&self.axes, i).to_vec()))?;
        Ok(Self {
            axes: self.axes.clone(),
            lineage: self.lineage.clone(),
            storage: Storage::allocated(id, out),
        })
    }
    pub(crate) fn by_scalar(&self, factor: Scalar<D, T>, op: Op, same: bool) -> Result<Self> {
        if let crate::storage::Buffer::Dense(x) = &self.storage.buffer {
            if matches!(op, Op::Multiply)
                && let Some(data) = crate::cpu::stream::product(x, factor)?
            {
                return Ok(Self {
                    axes: self.axes.clone(),
                    lineage: self.lineage.clone(),
                    storage: Storage::allocated(self.identity(same), data),
                });
            }
            return self.dense_result(x, std::slice::from_ref(&factor), op, self.identity(same));
        }
        self.transform(self.identity(same), |x| x.binary(op, factor))
    }
    pub(crate) fn update_binary<const K: usize>(
        &mut self,
        rhs: &Tensor<D, T, K>,
        pairing: Pairing,
        op: Op,
        name: &'static str,
    ) -> Result<()> {
        run(
            name,
            Some(self.storage.id.observe()),
            T::NAME,
            self.storage.len,
            || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    *self = self.binary(rhs, pairing, op, true)?;
                    return Ok(());
                }
                if T::NATIVE_FLOAT
                    && let crate::storage::Buffer::Dense(data) = &mut self.storage.buffer
                    && let Some(values) = std::sync::Arc::get_mut(data)
                {
                    // Validate every correspondence before changing the first component.
                    let axes: &[Axis; N] = rhs
                        .axes
                        .as_slice()
                        .try_into()
                        .map_err(|_| mismatch("operand order"))?;
                    let align = Alignment::new(&self.axes, axes, pairing.clone())?;
                    if align.direct
                        && let crate::storage::Buffer::Dense(right) = &rhs.storage.buffer
                    {
                        crate::cpu::dense(&self.storage.id, values, right, op, |i, e| {
                            e.at(coords(&self.axes, i).to_vec())
                        })?;
                    } else if let crate::storage::Buffer::Uniform(right) = &rhs.storage.buffer {
                        crate::cpu::dense(
                            &self.storage.id,
                            values,
                            std::slice::from_ref(right),
                            op,
                            |i, e| e.at(coords(&self.axes, i).to_vec()),
                        )?;
                    } else if matches!(op, Op::Multiply | Op::Divide) {
                        // Validate the mapped pairs before the first store. The
                        // borrowed right operand cannot change between passes.
                        let at = |i| rhs.storage.get(align.offset(&self.axes, axes, i));
                        for (i, x) in values.iter().enumerate() {
                            x.check_binary(op, &at(i))
                                .map_err(|e| e.at(coords(&self.axes, i).to_vec()))?;
                        }
                        for (i, x) in values.iter_mut().enumerate() {
                            *x = x.binary(op, at(i)).expect("validated floating-point pair");
                        }
                    } else if let Some(map) = align.leading()
                        && !values.is_empty()
                        && let crate::storage::Buffer::Dense(right) = &rhs.storage.buffer
                    {
                        crate::cpu::update_rows(values, right, map, align.reversed, op)?;
                    } else {
                        for (i, x) in values.iter_mut().enumerate() {
                            let y = rhs.storage.get(align.offset(&self.axes, axes, i));
                            *x = x.binary(op, y).expect("infallible floating-point kernel");
                        }
                    }
                } else {
                    *self = self.binary(rhs, pairing, op, true)?;
                }
                Ok(())
            },
        )
    }
    pub(crate) fn update_unary(&mut self, op: crate::unary::Unary<D, T>) -> Result<()> {
        run(
            op.name(),
            Some(self.storage.id.observe()),
            T::NAME,
            self.storage.len,
            || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    *self = self.transformed(op, true)?;
                    return Ok(());
                }
                if T::NATIVE_FLOAT
                    && let crate::storage::Buffer::Dense(data) = &mut self.storage.buffer
                    && let Some(values) = std::sync::Arc::get_mut(data)
                {
                    if let Some((binary, factor)) = op.binary() {
                        crate::cpu::dense(
                            &self.storage.id,
                            values,
                            std::slice::from_ref(&factor),
                            binary,
                            |i, e| e.at(coords(&self.axes, i).to_vec()),
                        )?;
                    } else {
                        crate::cpu::blocks(values, crate::cpu::GRAIN, 1, |_, block| {
                            for x in block {
                                *x = op.apply(*x).expect("infallible float operation");
                            }
                            Ok(())
                        })?;
                    }
                } else {
                    *self = self.transformed(op, true)?;
                }
                Ok(())
            },
        )
    }
    pub(crate) fn duplicate(&self) -> Result<Self> {
        Ok(Self {
            axes: self.axes.clone(),
            lineage: self.lineage.clone(),
            storage: self.storage.duplicate()?,
        })
    }
}

type Next<D, T, const N: usize, S> =
    Calculation<Tensor<D, T, N>, <S as Slot<Tensor<D, T, N>>>::Next>;
impl<D: Domain, T: DType, const N: usize, S: Slot<Tensor<D, T, N>>>
    Calculation<Tensor<D, T, N>, S>
{
    pub(crate) fn binary(
        self,
        other: &impl crate::TensorSource<D, T, N>,
        pairing: Pairing,
        op: Op,
        name: &'static str,
    ) -> Result<Next<D, T, N, S>> {
        let Some(other) = other.owner() else {
            let b = other.as_view();
            return self.step(Route::Pointwise(name), |a| {
                a.observed(name, || {
                    let aligned = Alignment::new(&a.axes, &b.plan.axes, pairing)?;
                    #[cfg(feature = "cuda")]
                    if crate::accelerator::required() {
                        return crate::accelerator::paired(
                            a,
                            a.identity(S::SAME),
                            &b,
                            &aligned,
                            op,
                        );
                    }
                    let t = a.map(a.identity(S::SAME), |i, x| {
                        x.binary(op, b.get(aligned.offset(&a.axes, &b.plan.axes, i)))
                    })?;
                    if S::SAME {
                        crate::runtime::layout_changed(
                            a.storage.describe().layout,
                            t.storage.describe(),
                            None,
                        );
                    }
                    Ok(t)
                })
            });
        };
        self.dispatch(
            Route::Pointwise(name),
            pairing,
            |a, p| a.observed(name, || a.binary(other, p, op, false)),
            |a, p| a.update_binary(other, p, op, name),
        )
    }
    /// Add entries after validating every axis correspondence.
    pub fn componentwise_addition(
        self,
        rhs: &impl crate::TensorSource<D, T, N>,
        pairing: Pairing,
    ) -> Result<Next<D, T, N, S>> {
        self.binary(rhs, pairing, Op::Add, "componentwise_addition")
    }
    /// Subtract corresponding entries in the receiver's order.
    pub fn componentwise_subtraction(
        self,
        rhs: &impl crate::TensorSource<D, T, N>,
        pairing: Pairing,
    ) -> Result<Next<D, T, N, S>> {
        self.binary(rhs, pairing, Op::Subtract, "componentwise_subtraction")
    }
    /// Multiply paired entries without contracting indices.
    pub fn componentwise_multiplication(
        self,
        rhs: &impl crate::TensorSource<D, T, N>,
        pairing: Pairing,
    ) -> Result<Next<D, T, N, S>> {
        self.binary(rhs, pairing, Op::Multiply, "componentwise_multiplication")
    }
    /// Divide corresponding entries. Integer quotients must be exact.
    pub fn componentwise_division(
        self,
        rhs: &impl crate::TensorSource<D, T, N>,
        pairing: Pairing,
    ) -> Result<Next<D, T, N, S>> {
        self.binary(rhs, pairing, Op::Divide, "componentwise_division")
    }
    crate::local::methods!(D, T, N, Result<Next<D, T, N, S>>);
    pub(crate) fn local(
        self,
        name: &'static str,
        build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<D, T, N>>,
    ) -> Result<Next<D, T, N, S>> {
        self.dispatch(
            Route::Pointwise(name),
            build,
            |x, b| crate::local::create(crate::TensorSource::as_view(x), name, b),
            |x, b| x.update_local(name, b),
        )
    }
    crate::unary::methods!(Scalar<D,T>,Result<Next<D, T, N, S>>);
    pub(crate) fn unary(self, op: crate::unary::Unary<D, T>) -> Result<Next<D, T, N, S>> {
        self.dispatch(
            Route::Pointwise(op.name()),
            op,
            |a, f| a.observed(op.name(), || a.transformed(f, false)),
            Tensor::update_unary,
        )
    }
}

/// The result type determines how many indices must remain free.
pub trait FreeIndices<D: Domain, T: DType>: Sized {
    /// Expected output order. Zero selects a scalar.
    const ORDER: usize;
    #[doc(hidden)]
    fn assemble(axes: Vec<Axis>, values: Vec<Scalar<D, T>>) -> Result<Self>;
    #[doc(hidden)]
    fn from_storage(axes: Vec<Axis>, values: Storage<D, T>) -> Result<Self>;
}
impl<D: Domain, T: DType> FreeIndices<D, T> for Scalar<D, T> {
    const ORDER: usize = 0;
    fn assemble(axes: Vec<Axis>, mut values: Vec<Self>) -> Result<Self> {
        if !axes.is_empty() || values.len() != 1 {
            return Err(mismatch("scalar result expected"));
        }
        Ok(values.pop().unwrap())
    }
    fn from_storage(axes: Vec<Axis>, values: Storage<D, T>) -> Result<Self> {
        if !axes.is_empty() || values.len != 1 {
            return Err(mismatch("scalar result expected"));
        }
        Ok(values.get(0))
    }
}
impl<D: Domain, T: DType, const M: usize> FreeIndices<D, T> for Tensor<D, T, M> {
    const ORDER: usize = M;
    fn assemble(axes: Vec<Axis>, values: Vec<Scalar<D, T>>) -> Result<Self> {
        Self::from_storage(axes, Storage::dense(Owner::fresh(), values)?)
    }
    fn from_storage(axes: Vec<Axis>, storage: Storage<D, T>) -> Result<Self> {
        if M == 0 || axes.len() != M || length(&axes)? != storage.len {
            return Err(mismatch("result tensor order or size"));
        }
        Ok(Self {
            axes: axes.try_into().unwrap(),
            lineage: None,
            storage,
        })
    }
}
impl<D: Domain, T: DType, const N: usize> Tensor<D, T, N> {
    pub(crate) fn reduced<R: FreeIndices<D, T>>(
        &self,
        reduction: Reduction,
        axes: &[usize],
    ) -> Result<R> {
        use crate::TensorSource;
        reduce_values(&self.as_view(), self.storage.iter(), reduction, axes)
    }
}
/// Common reduction over canonical logical entries. A view supplies its own order.
pub(crate) fn reduce_values<D: Domain, T: DType, R: FreeIndices<D, T>, const N: usize>(
    view: &crate::View<'_, D, T, N>,
    values: impl ExactSizeIterator<Item = Scalar<D, T>>,
    reduction: Reduction,
    axes: &[usize],
) -> Result<R> {
    let input = &view.plan.axes;
    let mut selected = [false; N];
    for &axis in axes {
        let i = position(axis, N)?;
        if selected[i] {
            return Err(problem(Reason::Duplicate, "reduction axis"));
        }
        selected[i] = true;
    }
    let free: Vec<Axis> = input
        .iter()
        .zip(selected)
        .filter(|(_, s)| !*s)
        .map(|(a, _)| a.clone())
        .collect();
    if axes.is_empty() || free.len() != R::ORDER {
        return Err(mismatch("unexpected number of free indices"));
    }
    let n = length(&free)?;
    let initial = match reduction {
        Reduction::SUM => Scalar::zero(),
        Reduction::PRODUCT => Scalar::one(),
        _ if D::COUNT != 1 => {
            return Err(Error::new(
                "reduce",
                Category::Unsupported,
                Reason::NoKernel,
                "unordered domain",
            ));
        }
        _ if values.len() == 0 && n != 0 => return Err(mismatch("empty extremum")),
        _ => Scalar::zero(),
    };
    let locate = |mut error: Error, offset| {
        if !view.plan.contiguous() {
            error.owner_coordinate = view.plan.owner_coordinate(view.plan.resolve(offset));
        }
        error.at(coords(input, offset).to_vec())
    };
    #[cfg(feature = "cuda")]
    if n > 0
        && values.len() > 0
        && (crate::accelerator::required()
            || crate::accelerator::prefer_reduction(
                crate::accelerator::reduction_op(reduction),
                view,
                values.len(),
                n,
            ))
    {
        return crate::accelerator::reduce(view, selected, reduction, n, free).map_err(|e| {
            if let [index] = e.coordinate[..] {
                locate(e, index - 1)
            } else {
                e
            }
        });
    }
    if n == 1
        && let Some(result) = crate::cpu::reduce_one::single(view, values.len(), reduction, locate)?
    {
        let mut scalar = buffer(1)?;
        scalar.push(result);
        return R::assemble(free, scalar);
    }
    if n > 0
        && reduction == Reduction::SUM
        && selected[..axes.len()].iter().all(|&s| s)
        && let Some(sum) = crate::cpu::reduction::column_sum(view, n, values.len())?
    {
        return R::assemble(free, sum);
    }
    if let Some(out) = crate::cpu::axes::partial(view, selected, n, reduction)? {
        return R::assemble(free, out);
    }
    let mut output = buffer(n)?;
    output.resize(n, initial);
    // Iterating the input in canonical order also fixes each output's integer intermediate order.
    for (i, x) in values.enumerate() {
        let c = coords(input, i);
        let mut dest = 0;
        let mut first = true;
        for j in 0..N {
            if selected[j] {
                first &= c[j] == 1;
            } else {
                dest = dest * input[j].len + (c[j] - 1)
            }
        }
        let old = output[dest];
        output[dest] = match reduction {
            Reduction::SUM => old.binary(Op::Add, x),
            Reduction::PRODUCT => old.binary(Op::Multiply, x),
            _ if first => Ok(x),
            _ => x.compare(&old).map(|o| {
                if (reduction == Reduction::MINIMUM && o.is_lt())
                    || (reduction == Reduction::MAXIMUM && o.is_gt())
                {
                    x
                } else {
                    old
                }
            }),
        }
        .map_err(|e| locate(e, i))?;
    }
    R::assemble(free, output)
}
impl<D: Domain, T: DType, const N: usize, S: Independent<Tensor<D, T, N>>>
    Calculation<Tensor<D, T, N>, S>
{
    /// Reduce selected axes, preserving dtype. Specify a scalar or fixed-order tensor result.
    pub fn reduce<R: FreeIndices<D, T>>(
        self,
        reduction: Reduction,
        axes: impl IntoIterator<Item = impl Into<crate::AxisRef>>,
    ) -> Result<Output<R>> {
        let _placement = self.enter(Route::Reduction("reduce"))?;
        let t = self.slot.get();
        t.observed("reduce", || {
            t.reduced(reduction, &crate::mapping::positions(&t.axes, axes)?)
                .map(Output::ready)
        })
    }
    /// Produce an independent duplicate including all index identities.
    pub fn copy(self) -> Result<Output<Tensor<D, T, N>>> {
        let _placement = self.enter(Route::Structural("copy"))?;
        let t = self.slot.get();
        t.observed("copy", || t.duplicate().map(Output::ready))
    }
    /// Convert each component in an independent result.
    pub fn convert<U: DType>(self, _: U) -> Result<Output<Tensor<D, U, N>>> {
        let _placement = self.enter(Route::Structural("convert"))?;
        let t = self.slot.get();
        t.observed("convert", || {
            t.converted(t.identity(S::SAME)).map(Output::ready)
        })
    }
}
impl<D: Domain, T: DType, const N: usize> ResultIn<SameObject> for Tensor<D, T, N> {
    type Chain = Calculation<Self, Transfer<Self>>;
    fn result_in(self, _: SameObject) -> Self::Chain {
        Calculation::new(Transfer(self))
    }
}
impl<D: Domain, T: DType, const N: usize> Calculation<Tensor<D, T, N>, Transfer<Tensor<D, T, N>>> {
    /// Convert under the same identity. Recover the complete owner on failure.
    pub fn convert<U: DType>(self, _: U) -> Recovery<Tensor<D, T, N>, Tensor<D, U, N>> {
        self.transfer(Route::Structural("convert"), |t| {
            t.observed("convert", || t.converted(t.storage.id.clone()))
        })
    }
    crate::local::methods!(D, T, N, Recovery<Tensor<D, T, N>, Tensor<D, T, N>>);
    pub(crate) fn local(
        self,
        name: &'static str,
        build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<D, T, N>>,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.update_owner(Route::Pointwise(name), |x| x.update_local(name, build))
    }
    crate::unary::methods!(Scalar<D,T>,Recovery<Tensor<D, T, N>, Tensor<D, T, N>>);
    pub(crate) fn unary(
        self,
        op: crate::unary::Unary<D, T>,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.transfer(Route::Pointwise(op.name()), |t| {
            t.observed(op.name(), || t.transformed(op, true))
        })
    }
    /// Add to the transferred tensor.
    pub fn componentwise_addition(
        self,
        rhs: &Tensor<D, T, N>,
        pairing: Pairing,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.transfer(Route::Pointwise("componentwise_addition"), |t| {
            t.observed("componentwise_addition", || {
                t.binary(rhs, pairing, Op::Add, true)
            })
        })
    }
    /// Subtract from the transferred tensor.
    pub fn componentwise_subtraction(
        self,
        rhs: &Tensor<D, T, N>,
        pairing: Pairing,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.transfer(Route::Pointwise("componentwise_subtraction"), |t| {
            t.observed("componentwise_subtraction", || {
                t.binary(rhs, pairing, Op::Subtract, true)
            })
        })
    }
    /// Multiply corresponding entries in the transferred tensor.
    pub fn componentwise_multiplication(
        self,
        rhs: &Tensor<D, T, N>,
        pairing: Pairing,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.transfer(Route::Pointwise("componentwise_multiplication"), |t| {
            t.observed("componentwise_multiplication", || {
                t.binary(rhs, pairing, Op::Multiply, true)
            })
        })
    }
    /// Divide corresponding entries. Integer quotients must be exact.
    pub fn componentwise_division(
        self,
        rhs: &Tensor<D, T, N>,
        pairing: Pairing,
    ) -> Recovery<Tensor<D, T, N>, Tensor<D, T, N>> {
        self.transfer(Route::Pointwise("componentwise_division"), |t| {
            t.observed("componentwise_division", || {
                t.binary(rhs, pairing, Op::Divide, true)
            })
        })
    }
}

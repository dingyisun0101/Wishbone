//! Borrowed and independent structural results use the same checked logical mapping.
use crate::accelerator::Route;
use crate::{
    Address, Axis, Calculation, Category, DType, Domain, Error, Pairing, Reason, Result, Scalar,
    Selection, Storage, Tensor, TensorInfo,
    destination::{Independent, Output},
    dtype::Op,
    index::{coords, length},
    runtime::Owner,
    runtime::run,
    selection::Plan,
    tensor::Alignment,
};
use std::collections::BTreeMap;

/// A borrowed read mapping onto an owner.
#[derive(Debug)]
pub struct View<'a, D: Domain, T: DType, const N: usize> {
    pub(crate) storage: &'a Storage<D, T>,
    pub(crate) plan: Plan<N>,
}
/// An exclusive, non-overlapping mapping onto an owner.
#[derive(Debug)]
pub struct ViewMut<'a, D: Domain, T: DType, const N: usize> {
    pub(crate) storage: &'a mut Storage<D, T>,
    pub(crate) plan: Plan<N>,
    // Only typed, writable matrix slices need to propagate declarations.
    pub(crate) matrix_parents: Vec<crate::slices::MatrixParent<'a>>,
}
impl<'a, D: Domain, T: DType, const N: usize> ViewMut<'a, D, T, N> {
    pub(crate) fn from_parts(storage: &'a mut Storage<D, T>, plan: Plan<N>) -> Self {
        #[cfg(wishbone_measure)]
        crate::measurement::kernel(|| {
            format!(
                "view/{:?}/{:?}/{:?}",
                storage.describe().layout,
                plan.axes.each_ref().map(|a| a.len),
                plan.affine()
            )
        });
        Self {
            storage,
            plan,
            matrix_parents: Vec::new(),
        }
    }
}
impl<'a, D: Domain, T: DType, const N: usize> View<'a, D, T, N> {
    pub(crate) fn from_parts(storage: &'a Storage<D, T>, plan: Plan<N>) -> Self {
        #[cfg(wishbone_measure)]
        crate::measurement::kernel(|| {
            format!(
                "view/{:?}/{:?}/{:?}",
                storage.describe().layout,
                plan.axes.each_ref().map(|a| a.len),
                plan.affine()
            )
        });
        Self { storage, plan }
    }
}

/// Reborrow an owner or exclusive mapping for the duration of a typed edit.
pub(crate) trait Writable<D: Domain, T: DType, const N: usize>:
    TensorSource<D, T, N>
{
    fn writable(&mut self) -> ViewMut<'_, D, T, N>;
    /// An owner has no enclosing matrix declarations.
    fn refresh_parents(&mut self) {}
}
impl<D: Domain, T: DType, const N: usize> Writable<D, T, N> for Tensor<D, T, N> {
    fn writable(&mut self) -> ViewMut<'_, D, T, N> {
        ViewMut::from_parts(
            &mut self.storage,
            crate::selection::Plan::root(&self.axes, self.lineage.clone()),
        )
    }
}
impl<D: Domain, T: DType, const N: usize> Writable<D, T, N> for ViewMut<'_, D, T, N> {
    fn writable(&mut self) -> ViewMut<'_, D, T, N> {
        ViewMut {
            storage: self.storage,
            plan: self.plan.clone(),
            matrix_parents: self
                .matrix_parents
                .iter_mut()
                .map(crate::slices::MatrixParent::reborrow)
                .collect(),
        }
    }
    fn refresh_parents(&mut self) {
        crate::slices::refresh_parents(self);
    }
}

/// A source of typed logical entries. Implementations expose read access only.
pub trait TensorSource<D: Domain, T: DType, const N: usize> {
    /// Map the specified current or original labelled axes to the visible positions.
    fn indexer<const S: usize>(
        &self,
        source: [impl Into<crate::AxisRef>; S],
    ) -> Result<crate::Indexer<N, S>> {
        let view = self.as_view();
        crate::Indexer::derived(
            view.plan.axes.clone(),
            view.plan.lineage(),
            source.map(Into::into),
        )
    }
    /// Preserve compressed and contiguous fast paths when the source is a complete owner.
    #[doc(hidden)]
    fn owner(&self) -> Option<&Tensor<D, T, N>> {
        None
    }
    /// Borrow the current logical entries.
    fn as_view(&self) -> View<'_, D, T, N>;
    /// Repeat entries across additional axes. Placement names a result axis for each source axis.
    fn broadcast<const M: usize>(
        &self,
        axes: [Axis; M],
        placement: [impl Into<crate::AxisRef>; N],
    ) -> Result<View<'_, D, T, M>> {
        let v = self.as_view();
        Ok(View {
            storage: v.storage,
            plan: v.plan.broadcast(axes, placement)?,
        })
    }
}
impl<D: Domain, T: DType, const N: usize> TensorSource<D, T, N> for Tensor<D, T, N> {
    fn owner(&self) -> Option<&Tensor<D, T, N>> {
        Some(self)
    }
    fn as_view(&self) -> View<'_, D, T, N> {
        View {
            storage: &self.storage,
            plan: Plan::root(&self.axes, self.lineage.clone()),
        }
    }
}
impl<D: Domain, T: DType, const N: usize> TensorSource<D, T, N> for View<'_, D, T, N> {
    fn as_view(&self) -> View<'_, D, T, N> {
        View {
            storage: self.storage,
            plan: self.plan.clone(),
        }
    }
}
impl<D: Domain, T: DType, const N: usize> TensorSource<D, T, N> for ViewMut<'_, D, T, N> {
    fn as_view(&self) -> View<'_, D, T, N> {
        View {
            storage: self.storage,
            plan: self.plan.clone(),
        }
    }
}

/// A shared receiver yields read access. Borrow `(&mut tensor)` for an editable view.
///
/// ```compile_fail,E0308
/// use wishbone::prelude::*;
/// fn edit(t: &Tensor<Real, F64, 2>) -> wishbone::Result<()> {
///     let _: ViewMut<'_, Real, F64, 1> = t.flatten()?;
///     Ok(())
/// }
/// ```
pub trait Structure<const N: usize>: Sized {
    /// Result borrowing the original owner, with a statically determined order.
    type Borrowed<const M: usize>;
    /// The expected result fixes the number of free indices. A fully bound selection
    /// reads a Scalar or yields one exclusive entry for a write.
    fn borrow_slice<R: Selected<Self, N>>(self, selection: impl Into<Selection<N>>) -> Result<R> {
        R::select_from(self, selection.into()).map_err(|e| e.during("borrow_slice"))
    }
    /// Reorder all axes using one-based positions.
    fn permute(self, order: [impl Into<crate::AxisRef>; N]) -> Result<Self::Borrowed<N>>;
    /// Preserve canonical flat order with new explicit axes.
    fn reshape<const M: usize>(self, axes: [Axis; M]) -> Result<Self::Borrowed<M>>;
    /// Expose a single positional axis in canonical order.
    fn flatten(self) -> Result<Self::Borrowed<1>>;
}
/// A result of selecting a fixed number of indices from a borrowed source.
pub trait Selected<S, const N: usize>: Sized {
    /// Check the requested result order before exposing any entries.
    fn select_from(source: S, selection: Selection<N>) -> Result<Self>;
}
/// Exclusive access to a single selected scalar with no remaining free axes.
#[derive(Debug)]
pub struct EntryMut<'a, D: Domain, T: DType>(pub(crate) ViewMut<'a, D, T, 0>);
impl<D: Domain, T: DType> EntryMut<'_, D, T> {
    /// Return the current wrapped value.
    pub fn read_component(&self) -> Result<Scalar<D, T>> {
        self.0.read_component(crate::Canonical([]))
    }
    /// Replace exactly this value.
    pub fn write_component(&mut self, value: Scalar<D, T>) -> Result<()> {
        self.0.write_component(crate::Canonical([]), value)
    }
}
/// A fully fixed read yields one wrapped value. Attribute the observation
/// to the public slice or family request that resolved the position.
pub(crate) fn read_fixed<D: Domain, T: DType, const N: usize>(
    storage: &Storage<D, T>,
    plan: &Plan<N>,
    selection: Selection<N>,
    operation: &'static str,
) -> Result<Scalar<D, T>> {
    run(operation, Some(storage.id.observe()), T::NAME, 1, || {
        let chosen = plan.select::<0>(selection, false)?;
        Ok(storage.get(chosen.resolve(0)))
    })
}

macro_rules! scalar_select {
    ($source:ty,Read,$borrow:ident,$get:expr) => {
        impl<'a, D: Domain, T: DType, const N: usize> Selected<$source, N> for Scalar<D, T> {
            fn select_from($borrow: $source, selection: Selection<N>) -> Result<Self> {
                let (storage, plan) = $get;
                read_fixed(storage, &plan, selection, "borrow_slice")
            }
        }
    };
    ($source:ty,Write,$borrow:ident,$get:expr) => {
        impl<'a, D: Domain, T: DType, const N: usize> Selected<$source, N> for EntryMut<'a, D, T> {
            fn select_from($borrow: $source, selection: Selection<N>) -> Result<Self> {
                let (storage, plan) = $get;
                Ok(EntryMut(ViewMut::from_parts(
                    storage,
                    plan.select(selection, false)?,
                )))
            }
        }
    };
}
macro_rules! structure {
    ($source:ty,$perm:ident,$view:ident,$borrow:ident,$get:expr) => {
        scalar_select!($source, $perm, $borrow, $get);
        impl<'a, D: Domain, T: DType, const N: usize, const M: usize> Selected<$source, N>
            for $view<'a, D, T, M>
        {
            fn select_from($borrow: $source, selection: Selection<N>) -> Result<Self> {
                if M == 0 {
                    return Err(crate::index::mismatch(
                        "use Scalar or EntryMut for fully bound selections",
                    ));
                }
                let (storage, plan) = $get;
                Ok($view::from_parts(storage, plan.select(selection, false)?))
            }
        }
        impl<'a, D: Domain, T: DType, const N: usize> Structure<N> for $source {
            type Borrowed<const M: usize> = $view<'a, D, T, M>;
            fn permute(self, order: [impl Into<crate::AxisRef>; N]) -> Result<Self::Borrowed<N>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view::from_parts(
                    storage,
                    plan.permute(
                        crate::mapping::positions(&plan.axes, order)?
                            .try_into()
                            .expect("fixed permutation length"),
                    )?,
                ))
            }
            fn reshape<const M: usize>(self, axes: [Axis; M]) -> Result<Self::Borrowed<M>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view::from_parts(storage, plan.reshape(axes)?))
            }
            fn flatten(self) -> Result<Self::Borrowed<1>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view::from_parts(storage, plan.flatten()?))
            }
        }
    };
}
structure!(
    &'a Tensor<D, T, N>,
    Read,
    View,
    x,
    (&x.storage, Plan::root(&x.axes, x.lineage.clone()))
);
structure!(
    &'a mut Tensor<D, T, N>,
    Write,
    ViewMut,
    x,
    (&mut x.storage, Plan::root(&x.axes, x.lineage.clone()))
);
structure!(
    &'a View<'_, D, T, N>,
    Read,
    View,
    x,
    (x.storage, x.plan.clone())
);
structure!(
    &'a ViewMut<'_, D, T, N>,
    Read,
    View,
    x,
    (&*x.storage, x.plan.clone())
);
structure!(
    &'a mut ViewMut<'_, D, T, N>,
    Write,
    ViewMut,
    x,
    (&mut *x.storage, x.plan.clone())
);

impl<'a, D: Domain, T: DType, const N: usize> View<'a, D, T, N> {
    /// Report visible axes and the identity and storage of their owner.
    pub fn describe(&self) -> TensorInfo<N> {
        TensorInfo {
            axes: self.plan.axes.clone(),
            shape: std::array::from_fn(|i| self.plan.axes[i].len),
            storage: self.storage.describe(),
        }
    }
    /// Read the mapped value, including noncontiguous entries.
    pub fn read_component(&self, address: impl Address<N>) -> Result<Scalar<D, T>> {
        run(
            "read_component",
            Some(self.storage.id.observe()),
            T::NAME,
            1,
            || {
                Ok(
                    self.get(crate::address::offset(address, &self.plan.axes, || {
                        self.plan.lineage()
                    })?),
                )
            },
        )
    }
    pub(crate) fn dense(&self) -> Option<&'a [Scalar<D, T>]> {
        let crate::storage::Buffer::Dense(data) = &self.storage.buffer else {
            return None;
        };
        data.get(self.plan.span()?)
    }
    pub(crate) fn get(&self, i: usize) -> Scalar<D, T> {
        self.storage.get(self.plan.resolve(i))
    }
    fn values<U: DType>(
        &self,
        f: impl Fn(usize, Scalar<D, T>) -> Result<Scalar<D, U>> + Sync,
    ) -> Result<Vec<Scalar<D, U>>> {
        let n = length(&self.plan.axes)?;
        crate::cpu::generate(n, 1, |i| {
            f(i, self.get(i)).map_err(|mut e| {
                e.owner_coordinate = self.plan.owner_coordinate(self.plan.resolve(i));
                e.at(coords(&self.plan.axes, i).to_vec())
            })
        })
    }
    pub(crate) fn structural(&self, op: &'static str) -> Result<Output<Tensor<D, T, N>>> {
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return run(
                op,
                Some(self.storage.id.observe()),
                T::NAME,
                length(&self.plan.axes)?,
                || crate::accelerator::convert_view(self).map(Output::ready),
            );
        }
        self.produce(op, 4, |simd| {
            if let crate::storage::Buffer::Dense(data) = &self.storage.buffer
                && let Some((start, step)) = self.plan.linear_step()
            {
                let n = length(&self.plan.axes)?;
                if !simd || !crate::cpu::parallel(n, crate::cpu::GRAIN, 1) {
                    let mut out = crate::storage::buffer(n)?;
                    let src = &data[start..=start + (n - 1) * step];
                    match step {
                        0 => out.resize(n, src[0]),
                        1 => out.extend_from_slice(src),
                        2 => out.extend(src.iter().step_by(2).copied()),
                        _ => out.extend(src.iter().step_by(step).copied()),
                    }
                    return Ok(out);
                }
                let at = |i: usize| data[start + i * step];
                if let Some(mut result) = crate::cpu::groups::<_, 4>(n, false, |g| {
                    if step == 2 {
                        let span = &data[start + 8 * g..][..7];
                        [span[0], span[2], span[4], span[6]]
                    } else {
                        std::array::from_fn(|i| at(4 * g + i))
                    }
                })? {
                    result.extend((result.len()..n).map(at));
                    return Ok(result);
                }
            }
            self.values(|_, x| Ok(x))
        })
    }
    fn materialize<U: DType>(
        &self,
        op: &'static str,
        f: impl Fn(usize, Scalar<D, T>) -> Result<Scalar<D, U>> + Sync,
    ) -> Result<Output<Tensor<D, U, N>>> {
        self.produce(op, 1, |_| self.values(f))
    }
    fn produce<U: DType>(
        &self,
        op: &'static str,
        lanes: usize,
        values: impl FnOnce(bool) -> Result<Vec<Scalar<D, U>>>,
    ) -> Result<Output<Tensor<D, U, N>>> {
        run(
            op,
            Some(self.storage.id.observe()),
            T::NAME,
            length(&self.plan.axes)?,
            || {
                if N == 0 {
                    return Err(crate::index::mismatch(
                        "use scalar read for fully fixed selection",
                    ));
                }
                Ok(Output::ready(Tensor {
                    axes: self.plan.axes.clone(),
                    lineage: self.plan.lineage(),
                    storage: Storage::allocated(
                        Owner::fresh(),
                        crate::memory::Allocation::grouped(
                            length(&self.plan.axes)?,
                            lanes,
                            values,
                        )?,
                    ),
                }))
            },
        )
    }
}
impl<D: Domain, T: DType, const N: usize> ViewMut<'_, D, T, N> {
    /// Inspect the visible axes and owner identity.
    pub fn describe(&self) -> TensorInfo<N> {
        self.as_view().describe()
    }
    /// Read a visible entry.
    pub fn read_component(&self, address: impl Address<N>) -> Result<Scalar<D, T>> {
        self.as_view().read_component(address)
    }
    /// Update one owner entry at the mapped position.
    pub fn write_component(&mut self, address: impl Address<N>, value: Scalar<D, T>) -> Result<()> {
        self.replace_component(address, value).map(|_| ())
    }

    /// Return the committed position in this view so a matrix can check its
    /// declarations without resolving the address again.
    pub(crate) fn replace_component(
        &mut self,
        address: impl Address<N>,
        value: Scalar<D, T>,
    ) -> Result<usize> {
        run(
            "write_component",
            Some(self.storage.id.observe()),
            T::NAME,
            1,
            || {
                let offset =
                    crate::address::offset(address, &self.plan.axes, || self.plan.lineage())?;
                self.storage.set(self.plan.resolve(offset), value)?;
                Ok(offset)
            },
        )
    }
}

/// Publish a full result without scattering each entry into the previous buffer.
pub(crate) fn commit_allocated<D: Domain, T: DType, const N: usize>(
    storage: &mut Storage<D, T>,
    plan: &Plan<N>,
    values: crate::memory::Allocation<Scalar<D, T>>,
) -> Result<()> {
    // A complete canonical replacement owns the final buffer already.
    // Keep snapshots on the old generation and carry the logical owner
    // over to the new one. Partial writes must preserve the other entries.
    if matches!(storage.buffer, crate::storage::Buffer::Dense(_))
        && values.len() == storage.len
        && plan.span() == Some(0..storage.len)
    {
        *storage = Storage::allocated(storage.id.clone(), values);
        return Ok(());
    }
    commit(
        storage,
        values
            .iter()
            .copied()
            .enumerate()
            .map(|(i, x)| (plan.resolve(i), x)),
    )
}
pub(crate) fn commit<D: Domain, T: DType>(
    storage: &mut Storage<D, T>,
    values: impl Iterator<Item = (usize, Scalar<D, T>)>,
) -> Result<()> {
    if storage.describe().layout == crate::Layout::Dense {
        for (i, x) in values {
            storage.set(i, x)?;
        }
    } else {
        let mut candidate = storage.duplicate()?;
        for (i, x) in values {
            candidate.set(i, x)?;
        }
        candidate.id = storage.id.clone();
        *storage = candidate;
    }
    Ok(())
}
/// Policy for multiple assignments to a logical entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conflict {
    /// Reject overlapping writes before updating anything.
    REJECT,
    /// Add incoming values in selection order.
    SUM,
}
/// A scalar fill or tensor source carrying its own static order.
pub trait Assignment<D: Domain, T: DType, const N: usize> {
    /// Validate source and destination axes and commit the selected values atomically.
    fn apply(
        &self,
        destination: ViewMut<'_, D, T, N>,
        selection: Selection<N>,
        conflict: Conflict,
    ) -> Result<()>;
}
/// Resolve repeated writes and compute all checked sums before committing any entry.
fn assign_selected<D: Domain, T: DType, const M: usize>(
    storage: &mut Storage<D, T>,
    plan: Plan<M>,
    conflict: Conflict,
    contiguous: Option<&View<'_, D, T, M>>,
    value: impl Fn(usize) -> Scalar<D, T>,
) -> Result<()> {
    let count = length(&plan.axes)?;
    run(
        "write_slice",
        Some(storage.id.observe()),
        T::NAME,
        count,
        || {
            // Source, shape and index correspondence have already been checked.
            // With a private, injective destination the write cannot fail.
            if let Some(span) = plan.span()
                && let crate::storage::Buffer::Dense(data) = &mut storage.buffer
                && let Some(values) = std::sync::Arc::get_mut(data)
                && let Some(dst) = values.get_mut(span.clone())
            {
                if let Some(view) = contiguous
                    && let Some(src) = view.dense()
                {
                    crate::cpu::stream::sweep(dst, false, |start, block| {
                        block.copy_from_slice(&src[start..start + block.len()]);
                    })?;
                    #[cfg(feature = "cuda")]
                    if let crate::storage::Buffer::Dense(source) = &view.storage.buffer
                        && let Some(origin) = view.plan.span()
                    {
                        values.remember_copy(span, source, origin.start);
                    }
                } else {
                    for (i, x) in dst.iter_mut().enumerate() {
                        *x = value(i);
                    }
                }
                return Ok(());
            }
            let mut changes: BTreeMap<usize, Scalar<D, T>> = BTreeMap::new();
            for i in 0..count {
                let offset = plan.resolve(i);
                let x = value(i);
                let locate = |mut e: Error| {
                    e.owner_coordinate = plan.owner_coordinate(offset);
                    e.at(coords(&plan.axes, i).to_vec())
                };
                let result = match changes.get(&offset) {
                    None => x,
                    Some(_) if conflict == Conflict::REJECT => {
                        return Err(locate(Error::new(
                            "write_slice",
                            Category::Conflict,
                            Reason::Duplicate,
                            "repeated destination",
                        )));
                    }
                    Some(old) => old.binary(Op::Add, x).map_err(locate)?,
                };
                changes.insert(offset, result);
            }
            commit(storage, changes.into_iter())
        },
    )
}
impl<D: Domain, T: DType, const N: usize> Assignment<D, T, N> for Scalar<D, T> {
    fn apply(
        &self,
        dest: ViewMut<'_, D, T, N>,
        selection: Selection<N>,
        conflict: Conflict,
    ) -> Result<()> {
        let plan = dest.plan.select::<N>(selection.retaining_order(), true)?;
        assign_selected(dest.storage, plan, conflict, None, |_| *self)
    }
}
macro_rules! assign_source {
    ($src:ty) => {
        impl<D: Domain, T: DType, const N: usize, const M: usize> Assignment<D, T, N> for $src {
            fn apply(
                &self,
                dest: ViewMut<'_, D, T, N>,
                selection: Selection<N>,
                conflict: Conflict,
            ) -> Result<()> {
                let src = self.as_view();
                let plan = dest.plan.select::<M>(selection, true)?;
                let align = Alignment::new(&plan.axes, &src.plan.axes, Pairing::ALIGNED)?;
                let axes = plan.axes.clone();
                let contiguous = align.direct.then_some(&src);
                assign_selected(dest.storage, plan, conflict, contiguous, |i| {
                    src.get(align.offset(&axes, &src.plan.axes, i))
                })
            }
        }
    };
}
assign_source!(Tensor<D,T,M>);
assign_source!(View<'_, D, T, M>);
assign_source!(ViewMut<'_, D, T, M>);
impl<D: Domain, T: DType, const N: usize> Tensor<D, T, N> {
    /// Assign a wrapped scalar or aligned source, checking every change before publication.
    pub fn write_slice(
        &mut self,
        selection: impl Into<Selection<N>>,
        source: &impl Assignment<D, T, N>,
        conflict: Conflict,
    ) -> Result<()> {
        source
            .apply(
                ViewMut::from_parts(
                    &mut self.storage,
                    Plan::root(&self.axes, self.lineage.clone()),
                ),
                selection.into(),
                conflict,
            )
            .map_err(|e| e.during("write_slice"))
    }
}
impl<D: Domain, T: DType, const N: usize> ViewMut<'_, D, T, N> {
    /// Assign through the entire chain of logical mappings to the original owner.
    pub fn write_slice(
        &mut self,
        selection: impl Into<Selection<N>>,
        source: &impl Assignment<D, T, N>,
        conflict: Conflict,
    ) -> Result<()> {
        source
            .apply(
                ViewMut::from_parts(self.storage, self.plan.clone()),
                selection.into(),
                conflict,
            )
            .map_err(|e| e.during("write_slice"))
    }
}
macro_rules! entrywise {
    ($out:ty) => {
        /// Add corresponding logical entries.
        pub fn componentwise_addition(
            self,
            rhs: &impl TensorSource<D, T, N>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.paired(rhs, pairing, Op::Add, "componentwise_addition")
        }
        /// Subtract corresponding logical entries.
        pub fn componentwise_subtraction(
            self,
            rhs: &impl TensorSource<D, T, N>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.paired(rhs, pairing, Op::Subtract, "componentwise_subtraction")
        }
        /// Multiply paired entries without contraction.
        pub fn componentwise_multiplication(
            self,
            rhs: &impl TensorSource<D, T, N>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.paired(rhs, pairing, Op::Multiply, "componentwise_multiplication")
        }
        /// Divide corresponding entries. Integer quotients must be exact.
        pub fn componentwise_division(
            self,
            rhs: &impl TensorSource<D, T, N>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.paired(rhs, pairing, Op::Divide, "componentwise_division")
        }
    };
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<ViewMut<'_, D, T, N>, &mut ViewMut<'_, D, T, N>>
{
    /// Validate and stage the complete logical result before touching any destination.
    fn update(
        self,
        name: &'static str,
        f: impl Fn(usize, Scalar<D, T>) -> Result<Scalar<D, T>> + Sync,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Pointwise(name))?;
        let v = &mut *self.slot;
        run(
            name,
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                // The exclusive dense commit cannot allocate or depend on any other request.
                let _scratch = if v.storage.private_dense() {
                    Some(crate::memory::Claim::workspace::<Scalar<D, T>>(length(
                        &v.plan.axes,
                    )?)?)
                } else {
                    None
                };
                let product = v.as_view().values(f)?;
                commit(
                    v.storage,
                    product
                        .into_iter()
                        .enumerate()
                        .map(|(i, x)| (v.plan.resolve(i), x)),
                )
            },
        )?;
        Ok(self)
    }
    crate::local::methods!(D, T, N, Result<Self>);
    pub(crate) fn local(
        self,
        name: &'static str,
        build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<D, T, N>>,
    ) -> Result<Self> {
        let _scope = self.enter(Route::Pointwise(name))?;
        let v = &mut *self.slot;
        run(
            name,
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                let data = build(&v.plan.axes)?.evaluate(&v.as_view())?;
                commit_allocated(v.storage, &v.plan, data)
            },
        )?;
        Ok(self)
    }
    crate::unary::methods!(Scalar<D,T>,Result<Self>);
    pub(crate) fn unary(self, op: crate::unary::Unary<D, T>) -> Result<Self> {
        let _scope = self.enter(Route::Pointwise(op.name()))?;
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            let v = &mut *self.slot;
            run(
                op.name(),
                Some(v.storage.id.observe()),
                T::NAME,
                length(&v.plan.axes)?,
                || {
                    let data = crate::accelerator::unary_view(&v.as_view(), op)?;
                    commit_allocated(v.storage, &v.plan, data.values)
                },
            )?;
            return Ok(self);
        }
        self.update(op.name(), |_, x| op.apply(x))
    }
    pub(crate) fn paired(
        self,
        rhs: &impl TensorSource<D, T, N>,
        pairing: Pairing,
        op: Op,
        name: &'static str,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Pointwise(name))?;
        let axes = self.slot.plan.axes.clone();
        let b = rhs.as_view();
        let align = Alignment::new(&axes, &b.plan.axes, pairing).map_err(|e| e.during(name))?;
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            let v = &mut *self.slot;
            run(
                name,
                Some(v.storage.id.observe()),
                T::NAME,
                length(&v.plan.axes)?,
                || {
                    let data = crate::accelerator::binary(&v.as_view(), &b, &align, op)?;
                    commit_allocated(v.storage, &v.plan, data.values)
                },
            )?;
            return Ok(self);
        }
        self.update(name, |i, x| {
            x.binary(op, b.get(align.offset(&axes, &b.plan.axes, i)))
        })
    }
    entrywise!(Self);
}

/// An independent selection with a statically checked result order.
pub trait SelectedValue<D: Domain, T: DType>: Sized {
    /// Select the requested entries in logical order.
    fn own<const N: usize>(
        view: View<'_, D, T, N>,
        selection: Selection<N>,
    ) -> Result<Output<Self>>;
}
impl<D: Domain, T: DType> SelectedValue<D, T> for Scalar<D, T> {
    fn own<const N: usize>(
        view: View<'_, D, T, N>,
        selection: Selection<N>,
    ) -> Result<Output<Self>> {
        run(
            "extract_slice",
            Some(view.storage.id.observe()),
            T::NAME,
            1,
            || {
                let chosen = view.plan.select::<0>(selection, false)?;
                let value = view.storage.get(chosen.resolve(0));
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    let result = crate::accelerator::convert::<D, T, T>(&[value])?;
                    return Ok(Output::ready(result[0]));
                }
                Ok(Output::ready(value))
            },
        )
    }
}
impl<D: Domain, T: DType, const M: usize> SelectedValue<D, T> for Tensor<D, T, M> {
    fn own<const N: usize>(
        view: View<'_, D, T, N>,
        selection: Selection<N>,
    ) -> Result<Output<Self>> {
        view.borrow_slice::<View<'_, D, T, M>>(selection)?
            .structural("extract_slice")
    }
}
macro_rules! independent_structure {
    () => {
        /// Own a permutation of the current axes.
        pub fn permute(
            self,
            order: [impl Into<crate::AxisRef>; N],
        ) -> Result<Output<Tensor<D, T, N>>> {
            let _placement = self.enter(Route::Structural("permute"))?;
            crate::destination::Slot::get(&self.slot)
                .permute(order)?
                .structural("permute")
        }
        /// Own the selected entries, or a scalar when every axis is fixed.
        pub fn extract_slice<R: SelectedValue<D, T>>(
            self,
            selection: impl Into<Selection<N>>,
        ) -> Result<Output<R>> {
            let _placement = self.enter(Route::Structural("extract_slice"))?;
            R::own(
                crate::destination::Slot::get(&self.slot).as_view(),
                selection.into(),
            )
            .map_err(|e| e.during("extract_slice"))
        }
        /// Reshape into an independent tensor.
        pub fn reshape<const M: usize>(self, axes: [Axis; M]) -> Result<Output<Tensor<D, T, M>>> {
            let _placement = self.enter(Route::Structural("reshape"))?;
            crate::destination::Slot::get(&self.slot)
                .reshape(axes)?
                .structural("reshape")
        }
        /// Own a flat copy in logical order.
        pub fn flatten(self) -> Result<Output<Tensor<D, T, 1>>> {
            let _placement = self.enter(Route::Structural("flatten"))?;
            crate::destination::Slot::get(&self.slot)
                .flatten()?
                .structural("flatten")
        }
        /// Own independently editable repeated entries.
        pub fn broadcast<const M: usize>(
            self,
            axes: [Axis; M],
            placement: [impl Into<crate::AxisRef>; N],
        ) -> Result<Output<Tensor<D, T, M>>> {
            let _placement = self.enter(Route::Structural("broadcast"))?;
            crate::destination::Slot::get(&self.slot)
                .broadcast(axes, placement)?
                .structural("broadcast")
        }
    };
}
macro_rules! view_math {
    ($v:ident) => {
        impl<D: Domain, T: DType, const N: usize> Calculation<$v<'_, D, T, N>, &$v<'_, D, T, N>> {
            entrywise!(Output<Tensor<D, T, N>>);
            pub(crate) fn paired(
                self,
                rhs: &impl TensorSource<D, T, N>,
                pairing: Pairing,
                op: Op,
                name: &'static str,
            ) -> Result<Output<Tensor<D, T, N>>> {
                let _placement=self.enter(Route::Pointwise(name))?;
                let a = self.slot.as_view();
                let b = rhs.as_view();
                let map = Alignment::new(&a.plan.axes, &b.plan.axes, pairing).map_err(|e| e.during(name))?;
                #[cfg(feature="cuda")]
                if crate::accelerator::required(){
                    return run(name,Some(a.storage.id.observe()),T::NAME,length(&a.plan.axes)?,||{
                        let data=crate::accelerator::binary(&a,&b,&map,op)?;
                        crate::accelerator::publish(&a,crate::runtime::Owner::fresh(),data).map(Output::ready)
                    })
                }
                if N>0 && map.direct && let (Some(x),Some(y))=(a.dense(),b.dense()) {
                    return run(name,Some(a.storage.id.observe()),T::NAME,x.len(),||{
                        if let Some(out) = crate::cpu::stream::paired(x,y,op)? {
                            return Ok(Output::ready(Tensor {
                                axes:a.plan.axes.clone(),lineage:a.plan.lineage(),
                                storage:Storage::allocated(Owner::fresh(),out),
                            }));
                        }
                        let out=crate::cpu::dense_output(x,y,op,|i,mut e|{
                            e.owner_coordinate=a.plan.owner_coordinate(a.plan.resolve(i));
                            e.at(coords(&a.plan.axes,i).to_vec())
                        })?;
                        Ok(Output::ready(Tensor {
                            axes:a.plan.axes.clone(),lineage:a.plan.lineage(),
                            storage:Storage::allocated(Owner::fresh(),out),
                        }))
                    });
                }
                a.materialize(name, |i, x| {
                    x.binary(op, b.get(map.offset(&a.plan.axes, &b.plan.axes, i)))
                })
            }
            /// Reduce visible entries in the view's canonical order.
            pub fn reduce<R: crate::tensor::FreeIndices<D, T>>(
                self,
                reduction: crate::Reduction,
                axes: impl IntoIterator<Item = impl Into<crate::AxisRef>>,
            ) -> Result<Output<R>> {
                let _placement=self.enter(Route::Reduction("reduce"))?;
                let v = self.slot.as_view();
                let n = length(&v.plan.axes)?;
                run("reduce", Some(v.storage.id.observe()), T::NAME, n, || {
                    crate::tensor::reduce_values(
                        &v,
                        (0..n).map(|i| v.get(i)),
                        reduction,
                        &crate::mapping::positions(&v.plan.axes, axes)?,
                    )
                    .map(Output::ready)
                })
            }
            independent_structure!();
            crate::local::methods!(D,T,N,Result<Output<Tensor<D,T,N>>>);
            pub(crate) fn local(
                self,
                name: &'static str,
                build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<D, T, N>>,
            ) -> Result<Output<Tensor<D, T, N>>> {
                let _scope = self.enter(Route::Pointwise(name))?;
                crate::local::create(self.slot.as_view(), name, build).map(Output::ready)
            }
            crate::unary::methods!(Scalar<D,T>,Result<Output<Tensor<D, T, N>>>);
            pub(crate) fn unary(self,op:crate::unary::Unary<D,T>) -> Result<Output<Tensor<D, T, N>>> {
                let _placement=self.enter(Route::Pointwise(op.name()))?;
                #[cfg(feature="cuda")]
                if crate::accelerator::required(){
                    let v=self.slot.as_view();
                    return run(op.name(),Some(v.storage.id.observe()),T::NAME,length(&v.plan.axes)?,||{
                        let data=crate::accelerator::unary_view(&v,op)?;
                        crate::accelerator::publish(&v,crate::runtime::Owner::fresh(),data).map(Output::ready)
                    })
                }
                self.slot.as_view().materialize(op.name(), |_, x| op.apply(x))
            }
            /// Copy visible entries into an independent owner.
            pub fn copy(self) -> Result<Output<Tensor<D, T, N>>> {
                let _placement=self.enter(Route::Structural("copy"))?;
                self.slot.as_view().structural("copy")
            }
            /// Explicitly convert visible entries into an independent owner.
            pub fn convert<U: DType>(self, _: U) -> Result<Output<Tensor<D, U, N>>> {
                let _placement=self.enter(Route::Structural("convert"))?;
                #[cfg(feature="cuda")]
                if crate::accelerator::required(){
                    let v=self.slot.as_view();
                    return run("convert",Some(v.storage.id.observe()),T::NAME,length(&v.plan.axes)?,||{
                        crate::accelerator::convert_view(&v).map(Output::ready)
                    });
                }
                let v=self.slot.as_view();
                v.produce("convert", 8, |simd| {
                    if simd && let Some(x)=v.dense()
                        && let Some(out)=crate::cpu::convert::native(x, |i,mut e| {
                            e.owner_coordinate=v.plan.owner_coordinate(v.plan.resolve(i));
                            e.at(coords(&v.plan.axes,i).to_vec())
                        })? {
                        return Ok(out);
                    }
                    v.values(|_,x|x.cast())
                })
            }
        }
    };
}
view_math!(View);
view_math!(ViewMut);

impl<D: Domain, T: DType, const N: usize, S: Independent<Tensor<D, T, N>>>
    Calculation<Tensor<D, T, N>, S>
{
    independent_structure!();
}

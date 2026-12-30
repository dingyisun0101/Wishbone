//! Borrowed and independent structural results use the same checked logical mapping.
use crate::{
    Address, Axis, Calculation, Category, DType, Domain, Error, Pairing, Reason, Result, Scalar,
    Selection, Storage, Tensor, TensorInfo,
    destination::{Independent, Output},
    dtype::Op,
    index::{coords, length},
    runtime::Owner,
    runtime::run,
    selection::Plan,
    storage::buffer,
    tensor::Alignment,
};
use std::collections::BTreeMap;

/// Permission arguments for a structural call.
pub struct Access;
/// A shared read permission.
pub struct Read(());
/// An exclusive edit permission.
pub struct Write(());
impl Access {
    /// Borrow entries for reading.
    pub const READ: Read = Read(());
    /// Borrow entries exclusively for editing.
    pub const WRITE: Write = Write(());
}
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
    /// Borrow the current logical entries.
    fn as_view(&self) -> View<'_, D, T, N>;
    /// Repeat entries across additional axes. Placement names a result axis for each source axis.
    fn broadcast<const M: usize>(
        &self,
        axes: [Axis; M],
        placement: [usize; N],
    ) -> Result<View<'_, D, T, M>> {
        let v = self.as_view();
        Ok(View {
            storage: v.storage,
            plan: v.plan.broadcast(axes, placement)?,
        })
    }
}
impl<D: Domain, T: DType, const N: usize> TensorSource<D, T, N> for Tensor<D, T, N> {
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

/// Borrow a structural result. Use an explicit mutable receiver with write permission.
pub trait Structure<P, const N: usize>: Sized {
    /// Result borrowing the original owner, with a statically determined order.
    type Borrowed<const M: usize>;
    /// Select an ordered subset and bind any fixed axes.
    fn select<const M: usize>(
        self,
        selection: Selection<N>,
        access: P,
    ) -> Result<Self::Borrowed<M>>;
    /// Reorder all axes using one-based positions.
    fn permute(self, order: [usize; N], access: P) -> Result<Self::Borrowed<N>>;
    /// Preserve canonical flat order with new explicit axes.
    fn reshape<const M: usize>(self, axes: [Axis; M], access: P) -> Result<Self::Borrowed<M>>;
    /// Expose a single positional axis in canonical order.
    fn flatten(self, access: P) -> Result<Self::Borrowed<1>>;
}
macro_rules! structure {
    ($source:ty,$perm:ty,$view:ident,$borrow:ident,$get:expr) => {
        impl<'a, D: Domain, T: DType, const N: usize> Structure<$perm, N> for $source {
            type Borrowed<const M: usize> = $view<'a, D, T, M>;
            fn select<const M: usize>(
                self,
                selection: Selection<N>,
                _: $perm,
            ) -> Result<Self::Borrowed<M>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view {
                    storage,
                    plan: plan.select(selection, false)?,
                })
            }
            fn permute(self, order: [usize; N], _: $perm) -> Result<Self::Borrowed<N>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view {
                    storage,
                    plan: plan.permute(order)?,
                })
            }
            fn reshape<const M: usize>(
                self,
                axes: [Axis; M],
                _: $perm,
            ) -> Result<Self::Borrowed<M>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view {
                    storage,
                    plan: plan.reshape(axes)?,
                })
            }
            fn flatten(self, _: $perm) -> Result<Self::Borrowed<1>> {
                let $borrow = self;
                let (storage, plan) = $get;
                Ok($view {
                    storage,
                    plan: plan.flatten()?,
                })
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

impl<D: Domain, T: DType, const N: usize> View<'_, D, T, N> {
    /// Report visible axes and the identity and storage of their owner.
    pub fn describe(&self) -> TensorInfo<N> {
        TensorInfo {
            axes: self.plan.axes.clone(),
            shape: std::array::from_fn(|i| self.plan.axes[i].len),
            storage: self.storage.describe(),
        }
    }
    /// Read the mapped value, including noncontiguous entries.
    pub fn read(&self, address: Address<N>) -> Result<Scalar<D, T>> {
        run("read", Some(self.storage.id.observe()), T::NAME, 1, || {
            Ok(self.get(address.offset(&self.plan.axes, || self.plan.lineage())?))
        })
    }
    pub(crate) fn get(&self, i: usize) -> Scalar<D, T> {
        self.storage.get(self.plan.resolve(i))
    }
    fn values<U: DType>(
        &self,
        mut f: impl FnMut(usize, Scalar<D, T>) -> Result<Scalar<D, U>>,
    ) -> Result<Vec<Scalar<D, U>>> {
        let n = length(&self.plan.axes)?;
        let mut v = buffer(n)?;
        for i in 0..n {
            v.push(f(i, self.get(i)).map_err(|mut e| {
                e.owner_coordinate = self.plan.owner_coordinate(self.plan.resolve(i));
                e.at(coords(&self.plan.axes, i).to_vec())
            })?);
        }
        Ok(v)
    }
    fn materialize<U: DType>(
        &self,
        op: &'static str,
        f: impl FnMut(usize, Scalar<D, T>) -> Result<Scalar<D, U>>,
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
                    storage: Storage::dense(Owner::fresh(), self.values(f)?)?,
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
    pub fn read(&self, address: Address<N>) -> Result<Scalar<D, T>> {
        self.as_view().read(address)
    }
    /// Update one owner entry at the mapped position.
    pub fn write(&mut self, address: Address<N>, value: Scalar<D, T>) -> Result<()> {
        run("write", Some(self.storage.id.observe()), T::NAME, 1, || {
            self.storage.set(
                self.plan
                    .resolve(address.offset(&self.plan.axes, || self.plan.lineage())?),
                value,
            )
        })
    }
}

/// Prepare fallible sparse edits on an independent buffer. A dense commit cannot fail.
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
impl<D: Domain, T: DType, const N: usize> Tensor<D, T, N> {
    /// Assign a tensor using the selection's logical order and checked axis correspondences.
    pub fn assign<const M: usize>(
        &mut self,
        selection: Selection<N>,
        source: &impl TensorSource<D, T, M>,
        conflict: Conflict,
    ) -> Result<()> {
        let src = source.as_view();
        run(
            "assign",
            Some(self.storage.id.observe()),
            T::NAME,
            length(&src.plan.axes)?,
            || {
                let plan =
                    Plan::root(&self.axes, self.lineage.clone()).select::<M>(selection, true)?;
                let align = Alignment::new(&plan.axes, &src.plan.axes, Pairing::ALIGNED)?;
                let mut changes: BTreeMap<usize, Scalar<D, T>> = BTreeMap::new();
                for i in 0..length(&plan.axes)? {
                    let offset = plan.resolve(i);
                    let x = src.get(align.offset(&plan.axes, &src.plan.axes, i));
                    let value = match changes.get(&offset) {
                        None => x,
                        Some(_) if conflict == Conflict::REJECT => {
                            return Err(Error::new(
                                "assign",
                                Category::Conflict,
                                Reason::Duplicate,
                                "repeated destination",
                            )
                            .at(coords(&self.axes, offset).to_vec()));
                        }
                        Some(old) => old
                            .binary(Op::Add, x)
                            .map_err(|e| e.at(coords(&self.axes, offset).to_vec()))?,
                    };
                    changes.insert(offset, value);
                }
                commit(&mut self.storage, changes.into_iter())
            },
        )
    }
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<ViewMut<'_, D, T, N>, &mut ViewMut<'_, D, T, N>>
{
    /// Update only the visible entries after checking the entire step.
    pub fn scale(self, factor: &Scalar<D, T>) -> Result<Self> {
        let v = &mut *self.slot;
        run(
            "scale",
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
                let product = v.as_view().values(|_, x| x.binary(Op::Multiply, *factor))?;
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
}

macro_rules! view_math {
    ($v:ident) => {
        impl<D: Domain, T: DType, const N: usize> Calculation<$v<'_, D, T, N>, &$v<'_, D, T, N>> {
            /// Add aligned visible entries, preserving the source.
            pub fn add(
                self,
                rhs: &impl TensorSource<D, T, N>,
                pairing: Pairing,
            ) -> Result<Output<Tensor<D, T, N>>> {
                let a = self.slot.as_view();
                let b = rhs.as_view();
                let map = Alignment::new(&a.plan.axes, &b.plan.axes, pairing)?;
                a.materialize("add", |i, x| {
                    x.binary(Op::Add, b.get(map.offset(&a.plan.axes, &b.plan.axes, i)))
                })
            }
            /// Multiply visible entries by one typed factor.
            pub fn scale(self, factor: &Scalar<D, T>) -> Result<Output<Tensor<D, T, N>>> {
                self.slot
                    .as_view()
                    .materialize("scale", |_, x| x.binary(Op::Multiply, *factor))
            }
            /// Copy visible entries into an independent owner.
            pub fn copy(self) -> Result<Output<Tensor<D, T, N>>> {
                self.slot.as_view().materialize("copy", |_, x| Ok(x))
            }
            /// Explicitly convert visible entries into an independent owner.
            pub fn convert<U: DType>(self, _: U) -> Result<Output<Tensor<D, U, N>>> {
                self.slot.as_view().materialize("convert", |_, x| x.cast())
            }
        }
    };
}
view_math!(View);
view_math!(ViewMut);

impl<D: Domain, T: DType, const N: usize, S: Independent<Tensor<D, T, N>>>
    Calculation<Tensor<D, T, N>, S>
{
    /// Own a permutation of the current axes.
    pub fn permute(self, order: [usize; N]) -> Result<Output<Tensor<D, T, N>>> {
        self.slot
            .get()
            .permute(order, Access::READ)?
            .materialize("permute", |_, x| Ok(x))
    }
    /// Own the selected entries.
    pub fn select<const M: usize>(
        self,
        selection: Selection<N>,
    ) -> Result<Output<Tensor<D, T, M>>> {
        self.slot
            .get()
            .select::<M>(selection, Access::READ)?
            .materialize("select", |_, x| Ok(x))
    }
    /// Reshape into an independent tensor.
    pub fn reshape<const M: usize>(self, axes: [Axis; M]) -> Result<Output<Tensor<D, T, M>>> {
        self.slot
            .get()
            .reshape(axes, Access::READ)?
            .materialize("reshape", |_, x| Ok(x))
    }
    /// Own a flat copy in logical order.
    pub fn flatten(self) -> Result<Output<Tensor<D, T, 1>>> {
        self.slot
            .get()
            .flatten(Access::READ)?
            .materialize("flatten", |_, x| Ok(x))
    }
    /// Own independently editable repeated entries.
    pub fn broadcast<const M: usize>(
        self,
        axes: [Axis; M],
        placement: [usize; N],
    ) -> Result<Output<Tensor<D, T, M>>> {
        self.slot
            .get()
            .broadcast(axes, placement)?
            .materialize("broadcast", |_, x| Ok(x))
    }
}

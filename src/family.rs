//! Families share one tensor, including when the membership of an owned family changes.
use crate::accelerator::Route;
mod declarations;
use crate::{
    Address, Axis, AxisSelection, Calculation, Conflict, DType, Domain, Error, Failed, Index,
    Matrix, Member, NEW_OBJ, Pairing, Reason, Reduction, Result, ResultIn, Role, SAME_OBJ, Scalar,
    Selection, Storage, Tensor, TensorInfo, TensorSource, Vector, View, ViewMut,
    destination::{Independent, Output, Slot},
    dtype::Op,
    index::{coords, length, mismatch, position, problem},
    objects::Borrowed,
    runtime::Owner,
    storage::buffer,
    tensor::Alignment,
    view::Writable,
};
pub(crate) use declarations::Declarations;
use std::{collections::HashSet, marker::PhantomData};

/// Static interpretation of the trailing axes of a family.
pub trait MemberType: Send + Sync {
    /// Common domain of every entry.
    type D: Domain;
    /// Common component encoding.
    type T: DType;
    /// Same mathematical member after an explicit dtype conversion.
    type Converted<U: DType>: MemberType<D = Self::D, T = U>;
    /// Roles on each member, after all membership axes.
    const ROLES: &'static [Role];
}
macro_rules! member {
    ($name:ident,$roles:expr) => {
        impl<D: Domain, T: DType> MemberType for $name<D, T> {
            type D = D;
            type T = T;
            type Converted<U: DType> = $name<D, U>;
            const ROLES: &'static [Role] = $roles;
        }
    };
}
member!(Scalar, &[]);
member!(Vector, &[Role::COMPONENT]);
member!(Matrix, &[Role::ROW, Role::COLUMN]);

/// A list of axes supplied individually or as a fixed array.
pub struct Axes(pub(crate) Vec<Axis>);
impl From<Axis> for Axes {
    fn from(a: Axis) -> Self {
        Self(vec![a])
    }
}
impl<const N: usize> From<[Axis; N]> for Axes {
    fn from(a: [Axis; N]) -> Self {
        Self(a.into())
    }
}

type Data<M, const N: usize> = Tensor<<M as MemberType>::D, <M as MemberType>::T, N>;
type Value<M> = Scalar<<M as MemberType>::D, <M as MemberType>::T>;
/// Owned representation selected by mathematical member type.
pub trait FamilyBacking<const N: usize> {
    /// Numerical tensor or identity assignment.
    type Data;
}
impl<M: MemberType, const N: usize> FamilyBacking<N> for M {
    type Data = Data<M, N>;
}
impl<const N: usize> FamilyBacking<N> for Index {
    type Data = crate::statistics::Identities<N>;
}
/// Checked initialization appropriate for a family member.
pub trait FamilyContents<M: FamilyBacking<N>, const N: usize> {
    #[doc(hidden)]
    fn construct(self, members: Axes, axes: Axes) -> Result<Family<M, N>>;
}
/// An indexed collection of like mathematical objects. N is the order of its backing tensor.
#[derive(Debug)]
pub struct Family<M, const N: usize = 2, B = <M as FamilyBacking<N>>::Data> {
    pub(crate) data: B,
    pub(crate) declarations: Declarations,
    pub(crate) member: PhantomData<M>,
}
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>> Family<M, N, B> {
    pub(crate) fn wrap(data: B) -> Self {
        Self {
            data,
            declarations: Declarations::new::<M>(),
            member: PhantomData,
        }
    }
    /// Borrow the combined membership and member axes for reading.
    pub fn as_tensor(&self) -> View<'_, M::D, M::T, N> {
        self.data.as_view()
    }
    /// Inspect the backing identity, membership and entry shape.
    pub fn describe(&self) -> TensorInfo<N> {
        self.as_tensor().describe()
    }
    /// Read a wrapped entry.
    pub fn read_component(&self, address: impl Address<N>) -> Result<Value<M>> {
        self.as_tensor().read_component(address)
    }
}
impl<M: FamilyBacking<N>, const N: usize> Family<M, N> {
    /// Validate and prepare the entire group before publishing any replacement tensor.
    pub fn edit_membership(change: Change<'_, M, N>) -> Result<()> {
        let mut commits = Vec::new();
        for prepare in change.steps {
            commits.push(prepare()?);
        }
        for publish in commits {
            publish()
        }
        Ok(())
    }
    /// Construct from membership axes followed by one member's axes and initial contents.
    pub fn new(
        members: impl Into<Axes>,
        axes: impl Into<Axes>,
        values: impl FamilyContents<M, N>,
    ) -> Result<Self> {
        values.construct(members.into(), axes.into())
    }
}
impl<M: MemberType, const N: usize, I: crate::initialization::Contents<M::D, M::T, N>>
    FamilyContents<M, N> for I
{
    fn construct(self, members: Axes, axes: Axes) -> Result<Family<M, N>> {
        let mut members = members.0;
        let axes = axes.0;
        if members.is_empty() || axes.len() != M::ROLES.len() {
            return Err(mismatch("membership or member order"));
        }
        members.extend(axes);
        let axes = members
            .try_into()
            .map_err(|_| mismatch("family tensor order"))?;
        Ok(Family::wrap(Tensor::new(axes, self)?))
    }
}
impl<M: MemberType, const N: usize> Family<M, N, Data<M, N>> {
    /// Retain the tensor's identity and return the original owner if the roles disagree.
    pub fn from_tensor(
        data: Data<M, N>,
        roles: [Role; N],
    ) -> std::result::Result<Self, Failed<Data<M, N>>> {
        let order = match crate::objects::role_order(roles, M::ROLES, true) {
            Ok(order) => order,
            Err(error) => {
                return Err(Failed {
                    input: data,
                    error: Box::new(error),
                });
            }
        };
        Ok(Self::wrap(crate::objects::orient_owned(data, order)?))
    }
    /// Borrow existing entries with fixed membership.
    pub fn borrow<B: Borrowed<M::D, M::T, N>>(
        data: B,
        roles: [Role; N],
    ) -> Result<Family<M, N, B>> {
        let order = crate::objects::role_order(roles, M::ROLES, true)?;
        Ok(Family::wrap(data.orient(order)?))
    }
    /// Recover ownership of the current fixed-shape tensor.
    pub fn into_tensor(self) -> Data<M, N> {
        self.data
    }
    /// Assign a scalar or aligned values at the specified full tensor coordinates.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<N>>,
        v: &impl crate::view::Assignment<M::D, M::T, N>,
        conflict: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, conflict)?;
        self.refresh_members();
        Ok(())
    }
    /// Edit a single entry without changing the axes.
    pub fn write_component(&mut self, address: impl Address<N>, value: Value<M>) -> Result<()> {
        self.data.write_component(address, value)?;
        self.refresh_members();
        Ok(())
    }

    fn replacement(
        &self,
        axis: usize,
        insertions: Vec<(Index, Vec<Value<M>>)>,
        removals: Vec<Index>,
    ) -> Result<Data<M, N>> {
        let k = position(axis, N - M::ROLES.len())?;
        let (axes, values) = regroup(&self.data.axes, k, insertions, removals, |i| {
            self.data.storage.get(i)
        })?;
        Ok(Tensor {
            lineage: None,
            axes,
            storage: Storage::dense(self.data.storage.id.clone(), values)?,
        })
    }
}

type Commit<'a> = Box<dyn FnOnce() + 'a>;
type Prepare<'a> = Box<dyn FnOnce() -> Result<Commit<'a>> + 'a>;
/// One or more exclusive membership edits. The borrow lasts until the group succeeds or fails.
pub struct Change<'a, M, const N: usize> {
    steps: Vec<Prepare<'a>>,
    member: PhantomData<M>,
}
impl<'a, M: MemberType + 'a, const N: usize> Change<'a, M, N> {
    /// Supply one complete ordered slice per insertion and identify removals by index.
    pub fn new(
        target: &'a mut Family<M, N, Data<M, N>>,
        axis: usize,
        insertions: Vec<(Index, Vec<Value<M>>)>,
        removals: Vec<Index>,
    ) -> Self {
        let prepare: Prepare<'a> = Box::new(move || {
            let candidate = target.data.observed("edit_membership", || {
                target.replacement(axis, insertions, removals)
            })?;
            let declarations =
                target
                    .declarations
                    .regroup(&target.data.axes, &candidate.axes, axis - 1);
            Ok(Box::new(move || {
                target.data = candidate;
                target.declarations = declarations
            }))
        });
        Self {
            steps: vec![prepare],
            member: PhantomData,
        }
    }
}
impl<'a, M, const N: usize> Change<'a, M, N> {
    /// Include another family, even one with a different dtype or member shape.
    pub fn and<K, const P: usize>(mut self, other: Change<'a, K, P>) -> Self {
        self.steps.extend(other.steps);
        self
    }
}

/// Member shape supplied by an assembly of independent values.
pub trait Assemble: MemberType + Sized {
    #[doc(hidden)]
    fn axes(&self) -> &[Axis];
    #[doc(hidden)]
    fn value(&self, i: usize) -> Value<Self>;
    #[doc(hidden)]
    fn declaration(&self) -> crate::Property {
        crate::Property::GENERAL
    }
}
impl<D: Domain, T: DType> Assemble for Scalar<D, T> {
    fn axes(&self) -> &[Axis] {
        &[]
    }
    fn value(&self, _: usize) -> Value<Self> {
        *self
    }
}
impl<D: Domain, T: DType> Assemble for Vector<D, T> {
    fn axes(&self) -> &[Axis] {
        &self.data.axes
    }
    fn value(&self, i: usize) -> Value<Self> {
        self.data.storage.get(i)
    }
}
impl<D: Domain, T: DType> Assemble for Matrix<D, T> {
    fn axes(&self) -> &[Axis] {
        &self.data.axes
    }
    fn value(&self, i: usize) -> Value<Self> {
        self.data.storage.get(i)
    }
    fn declaration(&self) -> crate::Property {
        self.properties
    }
}
/// Membership axes of an assembled family of total order N.
pub trait MembershipAxes<M, const N: usize>: Into<Axes> {}
impl<D: Domain, T: DType> MembershipAxes<Scalar<D, T>, 1> for Axis {}
impl<D: Domain, T: DType> MembershipAxes<Vector<D, T>, 2> for Axis {}
impl<D: Domain, T: DType> MembershipAxes<Matrix<D, T>, 3> for Axis {}
impl<M, const K: usize, const N: usize> MembershipAxes<M, N> for [Axis; K] {}
impl<M: Assemble, const N: usize> Family<M, N> {
    /// Copy members in canonical membership order. Align each inner axis by identity.
    pub fn from_members(members: impl MembershipAxes<M, N>, items: &[M]) -> Result<Self> {
        let mut axes = members.into().0;
        if axes.is_empty() || axes.len() + M::ROLES.len() != N || length(&axes)? != items.len() {
            return Err(mismatch("one object per membership coordinate"));
        }
        let inner = items.first().map_or(&[][..], Assemble::axes);
        if inner.len() != M::ROLES.len() {
            return Err(mismatch("missing member axes"));
        }
        axes.extend_from_slice(inner);
        let mut values = buffer(length(&axes)?)?;
        let mut props = vec![];
        for (i, x) in items.iter().enumerate() {
            let maps = inner
                .iter()
                .zip(x.axes())
                .map(|(a, b)| a.pair(b))
                .collect::<Result<Vec<_>>>()?;
            let n = inner.first().map_or(1, |a| a.len);
            let m = inner.get(1).map_or(1, |a| a.len);
            let index =
                |k: usize, j: usize| maps.get(k).and_then(Option::as_ref).map_or(j, |p| p[j]);
            for row in 0..n {
                for col in 0..m {
                    values.push(x.value(index(0, row) * m + index(1, col)))
                }
            }
            if x.declaration() != crate::Property::GENERAL {
                props.push((i, x.declaration().0))
            }
        }
        let axes: [Axis; N] = axes.try_into().map_err(|_| mismatch("family order"))?;
        let family = Self::wrap(Tensor::new(axes, crate::Values(values))?);
        family.recheck(&props, false)?;
        Ok(family)
    }
}
/// Bind one coordinate per membership axis, leaving member components free.
pub struct MemberLocation(Vec<Member>);
impl<const K: usize> From<crate::Canonical<K>> for MemberLocation {
    fn from(indices: crate::Canonical<K>) -> Self {
        Self(indices.0.into_iter().map(Into::into).collect())
    }
}
impl<const K: usize> From<crate::ByIndex<'_, K>> for MemberLocation {
    fn from(indices: crate::ByIndex<'_, K>) -> Self {
        Self(indices.0.into_iter().map(Into::into).collect())
    }
}
impl<const K: usize> From<crate::ByAxis<'_, K>> for MemberLocation {
    fn from(indices: crate::ByAxis<'_, K>) -> Self {
        Self(indices.0.into_iter().map(Into::into).collect())
    }
}
/// Selection of membership axes leaves every axis internal to a member intact.
pub trait FamilySelection<M: MemberType, Source, const N: usize>: Sized {
    /// Apply a checked selection over the complete tensor.
    fn select_family(
        source: Source,
        declarations: Declarations,
        selection: Selection<N>,
        operation: &'static str,
    ) -> Result<Self>;
}
/// Borrow one member, or restrict the membership axes with a selection.
pub trait FamilyAccess<const N: usize>: Sized {
    /// Mathematical type of one member.
    type Member: MemberType;
    /// Tensor view carrying the receiver's permissions.
    type Input;
    /// A single member with access inherited from the selected family.
    type Output: FamilySelection<Self::Member, Self::Input, N>;
    #[doc(hidden)]
    fn source(self) -> (Self::Input, Declarations);
    /// Supply only the membership axes, using Canonical, ByIndex or ByAxis.
    /// The complete vector or matrix keeps its axes. A scalar read returns a value.
    fn borrow_member(self, index: impl Into<MemberLocation>) -> Result<Self::Output> {
        let bound = index.into().0;
        if bound.len() + Self::Member::ROLES.len() != N {
            return Err(mismatch("one index for every membership axis").during("borrow_member"));
        }
        let mut indices = bound.into_iter();
        let choices = std::array::from_fn(|_| {
            indices
                .next()
                .map_or(AxisSelection::ALL, AxisSelection::fix)
        });
        let (v, d) = self.source();
        Self::Output::select_family(v, d, Selection(choices), "borrow_member")
            .map_err(|e| e.during("borrow_member"))
    }
    /// Select on membership axes only. The expected result determines the remaining order.
    fn borrow_members<R: FamilySelection<Self::Member, Self::Input, N>, const K: usize>(
        self,
        selection: Selection<K>,
    ) -> Result<R> {
        if K + Self::Member::ROLES.len() != N {
            return Err(mismatch("membership selection order").during("borrow_members"));
        }
        let mut choices = selection.0.into_iter();
        let all = std::array::from_fn(|_| choices.next().unwrap_or(AxisSelection::ALL));
        let (v, d) = self.source();
        R::select_family(v, d, Selection(all), "borrow_members")
            .map_err(|e| e.during("borrow_members"))
    }
}
macro_rules! access {
    ($m:ident,$read:ty,$write:ty) => {
        impl<'a, D: Domain, T: DType, const N: usize, B: TensorSource<D, T, N>> FamilyAccess<N>
            for &'a Family<$m<D, T>, N, B>
        {
            type Member = $m<D, T>;
            type Input = View<'a, D, T, N>;
            type Output = $read;
            fn source(self) -> (Self::Input, Declarations) {
                (self.as_tensor(), self.declarations.clone())
            }
        }
        impl<'a, D: Domain, T: DType, const N: usize, B: Writable<D, T, N>> FamilyAccess<N>
            for &'a mut Family<$m<D, T>, N, B>
        {
            type Member = $m<D, T>;
            type Input = ViewMut<'a, D, T, N>;
            type Output = $write;
            fn source(self) -> (Self::Input, Declarations) {
                (self.data.writable(), self.declarations.clone())
            }
        }
    };
}
access!(Scalar,Scalar<D,T>,crate::EntryMut<'a,D,T>);
access!(Vector,Vector<D,T,View<'a,D,T,1>>,Vector<D,T,ViewMut<'a,D,T,1>>);
access!(Matrix,Matrix<D,T,View<'a,D,T,2>>,Matrix<D,T,ViewMut<'a,D,T,2>>);
macro_rules! slices {
    ($v:ident,$write:expr) => {
        impl<'a, M: MemberType, const N: usize, const K: usize>
            FamilySelection<M, $v<'a, M::D, M::T, N>, N> for Family<M, K, $v<'a, M::D, M::T, K>>
        {
            fn select_family(
                v: $v<'a, M::D, M::T, N>,
                _declarations: Declarations,
                s: Selection<N>,
                _operation: &'static str,
            ) -> Result<Self> {
                if K <= M::ROLES.len() {
                    return Err(mismatch("a family needs at least one membership axis"));
                }
                let d = _declarations.selected::<N, K>(&v.plan.axes, s.clone())?;
                Ok(Family::with_declarations(
                    $v::from_parts(v.storage, v.plan.select(s, false)?),
                    d,
                ))
            }
        }
        impl<'a, D: Domain, T: DType, const N: usize>
            FamilySelection<Vector<D, T>, $v<'a, D, T, N>, N> for Vector<D, T, $v<'a, D, T, 1>>
        {
            fn select_family(
                v: $v<'a, D, T, N>,
                _declarations: Declarations,
                s: Selection<N>,
                _operation: &'static str,
            ) -> Result<Self> {
                Ok(Vector::wrap($v::from_parts(
                    v.storage,
                    v.plan.select(s, false)?,
                )))
            }
        }
        impl<'a, D: Domain, T: DType, const N: usize>
            FamilySelection<Matrix<D, T>, $v<'a, D, T, N>, N> for Matrix<D, T, $v<'a, D, T, 2>>
        {
            fn select_family(
                v: $v<'a, D, T, N>,
                _declarations: Declarations,
                s: Selection<N>,
                _operation: &'static str,
            ) -> Result<Self> {
                let d = _declarations.selected::<N, 2>(&v.plan.axes, s.clone())?;
                let mut mat = Matrix::wrap(
                    $v::from_parts(v.storage, v.plan.select(s, false)?),
                    d.get(0),
                );
                if $write {
                    mat.member = Some(Box::new(d))
                }
                Ok(mat)
            }
        }
    };
}
slices!(View, false);
slices!(ViewMut, true);
impl<D: Domain, T: DType, const N: usize> FamilySelection<Scalar<D, T>, View<'_, D, T, N>, N>
    for Scalar<D, T>
{
    fn select_family(
        v: View<'_, D, T, N>,
        _declarations: Declarations,
        s: Selection<N>,
        operation: &'static str,
    ) -> Result<Self> {
        crate::view::read_fixed(v.storage, &v.plan, s, operation)
    }
}
impl<'a, D: Domain, T: DType, const N: usize> FamilySelection<Scalar<D, T>, ViewMut<'a, D, T, N>, N>
    for crate::EntryMut<'a, D, T>
{
    fn select_family(
        v: ViewMut<'a, D, T, N>,
        _declarations: Declarations,
        s: Selection<N>,
        _operation: &'static str,
    ) -> Result<Self> {
        Ok(crate::EntryMut(ViewMut::from_parts(
            v.storage,
            v.plan.select(s, false)?,
        )))
    }
}

impl<M: MemberType, const N: usize> Family<M, N, ViewMut<'_, M::D, M::T, N>> {
    /// Update an entry through a writable family selection.
    pub fn write_component(&mut self, address: impl Address<N>, value: Value<M>) -> Result<()> {
        self.data.write_component(address, value)?;
        self.refresh_members();
        Ok(())
    }
    /// Assign only within the visible membership and member axes.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<N>>,
        v: &impl crate::view::Assignment<M::D, M::T, N>,
        conflict: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, conflict)?;
        self.refresh_members();
        Ok(())
    }
}

type Operand<'a, M, const N: usize> = (
    View<'a, <M as MemberType>::D, <M as MemberType>::T, N>,
    Pairing,
);
fn shared<'a, M: MemberType, const N: usize, const K: usize>(
    axes: &[Axis; N],
    rhs: &'a Family<M, K, impl TensorSource<M::D, M::T, K>>,
    pairing: Pairing,
    placement: &[usize],
) -> Result<Operand<'a, M, N>> {
    let source = rhs.as_tensor();
    let member = N - M::ROLES.len();
    let other = K - M::ROLES.len();
    let mut shape = axes.clone();
    shape[member..].clone_from_slice(&source.plan.axes[other..]);
    let order = std::array::from_fn(|i| {
        if i < other {
            placement[i] + 1
        } else {
            member + i - other + 1
        }
    });
    Ok((
        rhs.data.broadcast(shape, order)?,
        pairing.members(&axes[..member])?,
    ))
}

macro_rules! family_pairs {
    ($out:ty) => {
        /// Add aligned members, sharing missing membership axes by identity.
        pub fn componentwise_addition<const K: usize>(
            self,
            rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Add, "componentwise_addition")
        }
        /// Subtract aligned members in receiver order.
        pub fn componentwise_subtraction<const K: usize>(
            self,
            rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Subtract, "componentwise_subtraction")
        }
        /// Multiply corresponding member components without contracting any axes.
        pub fn componentwise_multiplication<const K: usize>(
            self,
            rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Multiply, "componentwise_multiplication")
        }
        /// Divide corresponding entries. Integer quotients must be exact.
        pub fn componentwise_division<const K: usize>(
            self,
            rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Divide, "componentwise_division")
        }
    };
}

fn visible_operand<'a, M: MemberType, const N: usize, const K: usize>(
    axes: &[Axis; N],
    rhs: &'a Family<M, K, impl TensorSource<M::D, M::T, K>>,
    pairing: Pairing,
) -> Result<Operand<'a, M, N>> {
    let b = rhs.as_tensor();
    let placement = crate::family_math::Membership::placement(
        &axes[..N - M::ROLES.len()],
        &b.plan.axes[..K - M::ROLES.len()],
    )?;
    shared(axes, rhs, pairing, &placement)
}

macro_rules! view_ops {
    ($view:ident) => {
        impl<M: MemberType, const N: usize>
            Calculation<
                Family<M, N, $view<'_, M::D, M::T, N>>,
                &Family<M, N, $view<'_, M::D, M::T, N>>,
            >
        {
            family_pairs!(Output<Family<M, N, Data<M,N>>>);
            fn entrywise<const K: usize>(
                self,
                rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
                pairing: Pairing,
                op: Op,
                name: &'static str,
            ) -> Result<Output<Family<M, N, Data<M,N>>>> {
                let _placement = self.enter(Route::Pointwise(name))?;
                let a = &self.slot.data;
                let (b, p) =
                    visible_operand(&a.plan.axes, rhs, pairing).map_err(|e| e.during(name))?;
                let result = a.result_in(NEW_OBJ).paired(&b, p, op, name)?.finish();
                Ok(Output::ready(self.slot.inherited(result)))
            }
            crate::local::methods!(M::D,M::T,N,Result<Output<Family<M,N>>>);
            pub(crate) fn local(
                self,
                name: &'static str,
                build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<M::D, M::T, N>>,
            ) -> Result<Output<Family<M, N, Data<M,N>>>> {
                let _scope = self.enter(Route::Pointwise(name))?;
                let x = self.slot;
                let data = crate::local::create(x.data.as_view(), name, build)?;
                Ok(Output::ready(self.slot.inherited(data)))
            }
            crate::unary::methods!(Value<M>, Result<Output<Family<M, N, Data<M,N>>>>);
            pub(crate) fn unary(
                self,
                op: crate::unary::Unary<M::D, M::T>,
            ) -> Result<Output<Family<M, N, Data<M,N>>>> {
                let _placement = self.enter(Route::Pointwise(op.name()))?;
                let data = (&self.slot.data).result_in(NEW_OBJ).unary(op)?.finish();
                Ok(Output::ready(self.slot.inherited(data)))
            }
        }
    };
}
view_ops!(View);
view_ops!(ViewMut);

impl<M: MemberType, const N: usize>
    Calculation<
        Family<M, N, ViewMut<'_, M::D, M::T, N>>,
        &mut Family<M, N, ViewMut<'_, M::D, M::T, N>>,
    >
{
    family_pairs!(Self);
    fn entrywise<const K: usize>(
        self,
        rhs: &Family<M, K, impl TensorSource<M::D, M::T, K>>,
        pairing: Pairing,
        op: Op,
        name: &'static str,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Pointwise(name))?;
        let a = &mut self.slot.data;
        let (b, p) = visible_operand(&a.plan.axes, rhs, pairing).map_err(|e| e.during(name))?;
        a.result_in(SAME_OBJ).paired(&b, p, op, name)?.finish();
        self.slot.refresh_members();
        Ok(self)
    }
    crate::local::methods!(M::D, M::T, N, Result<Self>);
    pub(crate) fn local(
        self,
        name: &'static str,
        build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<M::D, M::T, N>>,
    ) -> Result<Self> {
        let _scope = self.enter(Route::Pointwise(name))?;
        let x = &mut *self.slot;
        (&mut x.data)
            .result_in(SAME_OBJ)
            .local(name, build)?
            .finish();

        self.slot.refresh_members();
        Ok(self)
    }
    crate::unary::methods!(Value<M>, Result<Self>);
    pub(crate) fn unary(self, op: crate::unary::Unary<M::D, M::T>) -> Result<Self> {
        let _placement = self.enter(Route::Pointwise(op.name()))?;
        (&mut self.slot.data)
            .result_in(SAME_OBJ)
            .unary(op)?
            .finish();
        self.slot.refresh_members();
        Ok(self)
    }
}

type Next<M, const N: usize, S> =
    Calculation<Family<M, N, Data<M, N>>, <S as Slot<Family<M, N, Data<M, N>>>>::Next>;
impl<M: MemberType, const N: usize, S: Slot<Family<M, N, Data<M, N>>>>
    Calculation<Family<M, N, Data<M, N>>, S>
{
    crate::local::methods!(M::D, M::T, N, Result<Next<M, N, S>>);
    pub(crate) fn local(
        self,
        name: &'static str,
        build: impl FnOnce(&[crate::Axis; N]) -> Result<crate::local::Program<M::D, M::T, N>>,
    ) -> Result<Next<M, N, S>> {
        self.dispatch(
            Route::Pointwise(name),
            build,
            |x, b| {
                let data = crate::local::create(x.data.as_view(), name, b)?;
                Ok(x.inherited(data))
            },
            |x, b| {
                x.data.update_local(name, b)?;
                x.refresh_members();

                Ok(())
            },
        )
    }
    crate::unary::methods!(Value<M>, Result<Next<M, N, S>>);
    pub(crate) fn unary(self, op: crate::unary::Unary<M::D, M::T>) -> Result<Next<M, N, S>> {
        self.dispatch(
            Route::Pointwise(op.name()),
            op,
            |f, k| {
                f.data.observed(op.name(), || {
                    f.data.transformed(k, false).map(|t| f.inherited(t))
                })
            },
            |f, k| {
                f.data.update_unary(k)?;
                f.refresh_members();
                Ok(())
            },
        )
    }
    fn entrywise<const K: usize, B: TensorSource<M::D, M::T, K>>(
        self,
        rhs: &Family<M, K, B>,
        pairing: Pairing,
        op: Op,
        name: &'static str,
    ) -> Result<Next<M, N, S>> {
        let _placement = self.enter(Route::Pointwise(name))?;
        let axes = &self.slot.get().data.axes;
        let source = rhs.as_tensor();
        let member = N - M::ROLES.len();
        let other = K - M::ROLES.len();
        let placement =
            crate::family_math::Membership::placement(&axes[..member], &source.plan.axes[..other])
                .map_err(|e| e.during(name))?;
        if N == K
            && placement.iter().copied().eq(0..member)
            && pairing.is_aligned()
            && let Some(t) = rhs.data.owner()
        {
            return self.dispatch(
                Route::Pointwise(name),
                pairing,
                |f, p| {
                    f.data.observed(name, || {
                        f.data.binary(t, p, op, false).map(|t| f.inherited(t))
                    })
                },
                |f, p| {
                    f.data.update_binary(t, p, op, name)?;
                    f.refresh_members();
                    Ok(())
                },
            );
        }
        let (b, pairing) = shared(axes, rhs, pairing, &placement).map_err(|e| e.during(name))?;
        self.step(Route::Pointwise(name), |f| {
            f.data.observed(name, || {
                let align = Alignment::new(&f.data.axes, &b.plan.axes, pairing)?;
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return crate::accelerator::paired(
                        &f.data,
                        f.data.identity(S::SAME),
                        &b,
                        &align,
                        op,
                    )
                    .map(|t| f.inherited(t));
                }
                let mapped = f.data.map(f.data.identity(S::SAME), |i, x| {
                    x.binary(op, b.get(align.offset(&f.data.axes, &b.plan.axes, i)))
                })?;
                if S::SAME {
                    crate::runtime::layout_changed(
                        f.data.storage.describe().layout,
                        mapped.storage.describe(),
                        None,
                    );
                }
                Ok(f.inherited(mapped))
            })
        })
    }
    family_pairs!(Next<M,N,S>);
}
/// Reducing all membership axes yields one member. Otherwise the remaining
/// axes still identify a family of the same mathematical member type.
pub trait ReducedFamily<M: MemberType>: Sized {
    /// Expected numerical order and output representation.
    type Data: crate::tensor::FreeIndices<M::D, M::T>;
    /// Check the interpretation after the common reduction.
    fn finish(data: Self::Data) -> Result<Self>;
}
impl<M: MemberType, const N: usize> ReducedFamily<M> for Family<M, N, Data<M, N>> {
    type Data = Data<M, N>;
    fn finish(data: Self::Data) -> Result<Self> {
        if N <= M::ROLES.len() {
            return Err(mismatch("expected one member as the result"));
        }
        Ok(Family::wrap(data))
    }
}
impl<D: Domain, T: DType> ReducedFamily<Scalar<D, T>> for Scalar<D, T> {
    type Data = Self;
    fn finish(data: Self) -> Result<Self> {
        Ok(data)
    }
}
impl<D: Domain, T: DType> ReducedFamily<Vector<D, T>> for Vector<D, T> {
    type Data = Tensor<D, T, 1>;
    fn finish(data: Self::Data) -> Result<Self> {
        Ok(Vector::wrap(data))
    }
}
impl<D: Domain, T: DType> ReducedFamily<Matrix<D, T>> for Matrix<D, T> {
    type Data = Tensor<D, T, 2>;
    fn finish(data: Self::Data) -> Result<Self> {
        Ok(Matrix::wrap(data, crate::Property::GENERAL))
    }
}
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>, S: Independent<Family<M, N, B>>>
    Calculation<Family<M, N, B>, S>
{
    /// Copy the visible members and preserve their mathematical interpretation.
    pub fn copy(self) -> Result<Output<Family<M, N, Data<M, N>>>> {
        let _placement = self.enter(Route::Structural("copy"))?;
        let f = self.slot.get();
        let data = if let Some(t) = f.data.owner() {
            t.result_in(NEW_OBJ).copy()?.finish()
        } else {
            (&f.as_tensor()).result_in(NEW_OBJ).copy()?.finish()
        };
        Ok(Output::ready(f.inherited(data)))
    }
    /// Reduce only membership axes, preserving the complete mathematical member.
    pub fn reduce<R: ReducedFamily<M>>(
        self,
        reduction: Reduction,
        axes: impl IntoIterator<Item = impl Into<crate::AxisRef>>,
    ) -> Result<Output<R>> {
        let _placement = self.enter(Route::Reduction("reduce"))?;
        let v = self.slot.get().as_tensor();
        let n = length(&v.plan.axes)?;
        crate::runtime::run(
            "reduce",
            Some(v.storage.id.observe()),
            M::T::NAME,
            n,
            || {
                let axes = crate::mapping::positions(&v.plan.axes, axes)?;
                if axes.iter().any(|&p| p == 0 || p > N - M::ROLES.len()) {
                    return Err(mismatch("expected membership axes"));
                }
                let data =
                    crate::tensor::reduce_values(&v, (0..n).map(|i| v.get(i)), reduction, &axes)?;
                R::finish(data).map(Output::ready)
            },
        )
    }
}

/// A single matrix or a family sharing some or all membership indices.
pub trait Matrices<D: Domain, T: DType> {
    /// Backing tensor order, including both matrix axes.
    type Source;
    #[doc(hidden)]
    fn apply<const N: usize>(
        &self,
        input: &View<'_, D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>>;
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> Matrices<D, T> for Matrix<D, T, B> {
    type Source = B;
    fn apply<const N: usize>(
        &self,
        input: &View<'_, D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>> {
        apply(input, self.as_tensor(), pairing, same)
    }
}
impl<D: Domain, T: DType, const K: usize, B: TensorSource<D, T, K>> Matrices<D, T>
    for Family<Matrix<D, T>, K, B>
{
    type Source = B;
    fn apply<const N: usize>(
        &self,
        input: &View<'_, D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>> {
        apply(input, self.as_tensor(), pairing, same)
    }
}
/// Pair only membership axes, once per bulk call. Missing axes repeat the argument.
fn apply<D: Domain, T: DType, const N: usize, const K: usize>(
    input: &View<'_, D, T, N>,
    matrices: View<'_, D, T, K>,
    pairing: Pairing,
    same: bool,
) -> Result<Tensor<D, T, N>> {
    let source = &input.plan.axes;
    let rhs = &matrices.plan.axes;
    let matches = crate::family_math::Membership::new(&source[..N - 1], &rhs[..K - 2])?;
    let rows = &rhs[K - 2];
    let left = [rhs[K - 1].clone()];
    let right = [source[N - 1].clone()];
    let aligned = Alignment::new(&left, &right, pairing)?;
    let mut axes = source.clone();
    axes[N - 1] = rows.clone();
    if same && axes != *source {
        return Err(mismatch("matrix changes member component axis"));
    }
    let cols = left[0].len;
    #[cfg(feature = "cuda")]
    if crate::accelerator::required()
        || (K > 2
            && aligned.direct
            && matches.direct(N - 1)
            && crate::accelerator::prefer(
                crate::accelerator::Op::Product,
                &matrices,
                input,
                [rows.len, cols, 1, length(&source[..N - 1])?],
            ))
    {
        use crate::accelerator as gpu;
        let batch = length(&source[..N - 1])?;
        let n = length(&axes)?;
        let shared = K == 2;
        let direct = shared || matches.direct(N - 1);
        let matrix_len = if shared {
            length(rhs)?
        } else {
            n.checked_mul(cols)
                .ok_or_else(|| crate::Error::capacity("matrix_vector_product"))?
        };
        let x = gpu::operand(&matrices, direct, matrix_len, |i| {
            let width = rows.len * cols;
            matches.offset(i / width) * width + i % width
        })?;
        let y = gpu::operand(input, aligned.direct, length(source)?, |i| {
            i / cols * cols + aligned.offset(&left, &right, i % cols)
        })?;
        let op = if shared {
            gpu::Op::SharedMatrix
        } else {
            gpu::Op::Product
        };
        let data = gpu::retained(
            op,
            [rows.len, cols, 1, batch],
            &x.data,
            &y.data,
            n,
            [x.key, y.key],
        )
        .map_err(|e| gpu::result_position(e, &[], &axes))?;
        let id = if same {
            input.storage.id.clone()
        } else {
            Owner::fresh()
        };
        return Ok(Tensor {
            lineage: None,
            axes,
            storage: Storage::allocated(id, data),
        });
    }
    let size = length(&axes)?;
    if aligned.direct
        && (K == 2 || matches.direct(N - 1))
        && let (Some(v), Some(m)) = (input.dense(), matrices.dense())
        && let Some(data) =
            crate::cpu::products::apply(v, m, K == 2, [length(&source[..N - 1])?, rows.len, cols])?
    {
        let id = if same {
            input.storage.id.clone()
        } else {
            Owner::fresh()
        };
        return Ok(Tensor {
            lineage: None,
            axes,
            storage: Storage::allocated(id, data),
        });
    }
    let values = crate::cpu::generate(size, cols, |index| {
        let (member, i) = (index / rows.len, index % rows.len);
        let matrix = matches.offset(member);
        let mut sum = Scalar::zero();
        for j in 0..cols {
            let x = input.get(member * cols + aligned.offset(&left, &right, j));
            let a = matrices.get((matrix * rows.len + i) * cols + j);
            sum = a
                .binary(Op::Multiply, x)
                .and_then(|term| sum.binary(Op::Add, term))
                .map_err(|e| e.at(coords(&axes, member * rows.len + i).to_vec()))?;
        }
        Ok(sum)
    })?;
    Ok(Tensor {
        lineage: None,
        axes,
        storage: Storage::dense(
            if same {
                input.storage.id.clone()
            } else {
                Owner::fresh()
            },
            values,
        )?,
    })
}
impl<D: Domain, T: DType, const N: usize, S: Slot<Family<Vector<D, T>, N>>>
    Calculation<Family<Vector<D, T>, N>, S>
{
    /// Apply one shared or identity-aligned matrix per vector without a per-member runtime call.
    pub fn matrix_vector_product(
        self,
        m: &impl Matrices<D, T>,
        pairing: Pairing,
    ) -> Result<Next<Vector<D, T>, N, S>> {
        self.step(Route::Algebra("matrix_vector_product"), |f| {
            f.data.observed("matrix_vector_product", || {
                let mut result = m.apply(&f.as_tensor(), pairing, S::FIXED)?;
                if S::SAME {
                    result.storage.id = f.data.storage.id.clone();
                }
                Ok(Family::wrap(result))
            })
        })
    }
}
macro_rules! apply_vectors {
    ($view:ident) => {
        impl<D: Domain, T: DType, const N: usize>
            Calculation<
                Family<Vector<D, T>, N, $view<'_, D, T, N>>,
                &Family<Vector<D, T>, N, $view<'_, D, T, N>>,
            >
        {
            /// Apply shared or per-member matrices to the selected vectors.
            pub fn matrix_vector_product(
                self,
                m: &impl Matrices<D, T>,
                pairing: Pairing,
            ) -> Result<Output<Family<Vector<D, T>, N>>> {
                let _placement = self.enter(Route::Algebra("matrix_vector_product"))?;
                let v = self.slot.as_tensor();
                crate::runtime::run(
                    "matrix_vector_product",
                    Some(v.storage.id.observe()),
                    T::NAME,
                    length(&v.plan.axes)?,
                    || {
                        m.apply(&v, pairing, false)
                            .map(Family::wrap)
                            .map(Output::ready)
                    },
                )
            }
        }
    };
}
apply_vectors!(View);
apply_vectors!(ViewMut);
impl<D: Domain, T: DType, const N: usize>
    Calculation<
        Family<Vector<D, T>, N, ViewMut<'_, D, T, N>>,
        &mut Family<Vector<D, T>, N, ViewMut<'_, D, T, N>>,
    >
{
    /// Update every selected vector only after all products succeed.
    pub fn matrix_vector_product(self, m: &impl Matrices<D, T>, pairing: Pairing) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("matrix_vector_product"))?;
        crate::objects::update_product(&mut self.slot.data, "matrix_vector_product", |v| {
            m.apply(v, pairing, true)
        })?;
        Ok(self)
    }
}

pub(crate) fn regroup<V: Clone, const N: usize>(
    source: &[Axis; N],
    k: usize,
    insertions: Vec<(Index, Vec<V>)>,
    removals: Vec<Index>,
    get: impl Fn(usize) -> V,
) -> Result<([Axis; N], Vec<V>)> {
    let old = &source[k];
    let active = old
        .describe()
        .indices
        .ok_or_else(|| problem(Reason::Mismatch, "membership must be labelled"))?;
    let mut removed = HashSet::new();
    for r in removals {
        old.position(&r)?;
        if !removed.insert(r) {
            return Err(problem(Reason::Duplicate, "duplicate removal"));
        }
    }
    let keep: Vec<_> = active
        .iter()
        .enumerate()
        .filter(|(_, i)| !removed.contains(i))
        .collect();
    let mut next: Vec<_> = keep.iter().map(|(_, i)| (*i).clone()).collect();
    let before = length(&source[..k])?;
    let after = length(&source[k + 1..])?;
    let block = before
        .checked_mul(after)
        .ok_or_else(|| Error::capacity("edit_membership"))?;
    for (key, v) in &insertions {
        if old.position(key).is_ok() {
            return Err(problem(Reason::Duplicate, format!("insert {key:?}")));
        }
        if v.len() != block {
            return Err(mismatch(format!("member {key:?} requires {block} entries")));
        }
        next.push(key.clone())
    }
    let mut axes = source.clone();
    axes[k] = old.relabel(next)?;
    let mut values = buffer(length(&axes)?)?;
    if after != 0 && axes[k].len != 0 {
        for i in 0..before {
            for &(j, _) in &keep {
                let offset = (i * old.len + j) * after;
                values.extend((0..after).map(|x| get(offset + x)));
            }
            for (_, v) in &insertions {
                values.extend_from_slice(&v[i * after..(i + 1) * after]);
            }
        }
    }
    Ok((axes, values))
}

impl<'a, const N: usize> Change<'a, Index, N> {
    /// Prepare identity insertions and removals as part of an atomic edit.
    pub fn assignments(
        target: &'a mut Family<Index, N>,
        axis: usize,
        insertions: Vec<(Index, Vec<Index>)>,
        removals: Vec<Index>,
    ) -> Self {
        let prepare: Prepare<'a> = Box::new(move || {
            let next = target.regroup(axis, insertions, removals)?;
            Ok(Box::new(move || *target = next))
        });
        Self {
            steps: vec![prepare],
            member: PhantomData,
        }
    }
    /// Validate count bounds together with every other member of the edit.
    pub fn counted<C: DType>(
        target: &'a mut crate::statistics::CountedAssignment<C, N>,
        axis: usize,
        insertions: Vec<(Index, Vec<Index>)>,
        removals: Vec<Index>,
    ) -> Self {
        let prepare: Prepare<'a> = Box::new(move || {
            let next = target.regroup(axis, insertions, removals)?;
            Ok(Box::new(move || *target = next))
        });
        Self {
            steps: vec![prepare],
            member: PhantomData,
        }
    }
}

//! Families share one tensor, including when the membership of an owned family changes.
use crate::{
    Address, Axis, AxisSelection, Calculation, DType, Domain, Error, Failed, Index, Initial,
    Matrix, Member, Pairing, Reason, Reduction, Result, Role, Scalar, Selection, Storage,
    Structure, Tensor, TensorInfo, TensorSource, Vector, View, ViewMut,
    destination::{Independent, Output, Slot},
    dtype::Op,
    index::{coords, length, mismatch, position, problem},
    objects::Borrowed,
    runtime::Owner,
    storage::buffer,
    tensor::Alignment,
    view::{Read, Write},
};
use std::{collections::HashSet, marker::PhantomData};

/// Static interpretation of the trailing axes of a family.
pub trait MemberType {
    /// Common domain of every entry.
    type D: Domain;
    /// Common component encoding.
    type T: DType;
    /// Roles on each member, after all membership axes.
    const ROLES: &'static [Role];
}
macro_rules! member {
    ($name:ident,$roles:expr) => {
        impl<D: Domain, T: DType> MemberType for $name<D, T> {
            type D = D;
            type T = T;
            const ROLES: &'static [Role] = $roles;
        }
    };
}
member!(Scalar, &[]);
member!(Vector, &[Role::COMPONENT]);
member!(Matrix, &[Role::ROW, Role::COLUMN]);

/// A list of axes supplied individually or as a fixed array.
pub struct Axes(Vec<Axis>);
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
/// An indexed collection of like mathematical objects. N is the order of its backing tensor.
#[derive(Debug)]
pub struct Family<
    M: MemberType,
    const N: usize = 2,
    B = Tensor<<M as MemberType>::D, <M as MemberType>::T, N>,
> {
    pub(crate) data: B,
    member: PhantomData<M>,
}
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>> Family<M, N, B> {
    pub(crate) fn wrap(data: B) -> Self {
        Self {
            data,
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
    pub fn read(&self, address: Address<N>) -> Result<Value<M>> {
        self.as_tensor().read(address)
    }
}
impl<M: MemberType, const N: usize> Family<M, N> {
    /// Construct from membership axes followed by one member's axes and initial contents.
    pub fn new(
        members: impl Into<Axes>,
        axes: impl Into<Axes>,
        values: impl Into<Initial<M::D, M::T>>,
    ) -> Result<Self> {
        let mut members = members.into().0;
        let axes = axes.into().0;
        if members.is_empty() || axes.len() != M::ROLES.len() {
            return Err(mismatch("membership or member order"));
        }
        members.extend(axes);
        let axes = members
            .try_into()
            .map_err(|_| mismatch("family tensor order"))?;
        Ok(Self::wrap(Tensor::new(axes, values)?))
    }
    fn validate(roles: [Role; N]) -> Result<()> {
        if N <= M::ROLES.len()
            || !roles.ends_with(M::ROLES)
            || roles[..N - M::ROLES.len()]
                .iter()
                .any(|&r| r != Role::MEMBER)
        {
            return Err(mismatch("expected membership axes then member roles"));
        }
        Ok(())
    }
    /// Retain the tensor's identity and return the original owner if the roles disagree.
    pub fn from_tensor(
        data: Data<M, N>,
        roles: [Role; N],
    ) -> std::result::Result<Self, Failed<Data<M, N>>> {
        if let Err(error) = Self::validate(roles) {
            return Err(Failed {
                input: data,
                error: Box::new(error),
            });
        }
        Ok(Self::wrap(data))
    }
    /// Borrow existing entries with fixed membership.
    pub fn borrow<B: Borrowed<M::D, M::T, N>>(
        data: B,
        roles: [Role; N],
    ) -> Result<Family<M, N, B>> {
        Self::validate(roles)?;
        Ok(Family::wrap(data))
    }
    /// Recover ownership of the current fixed-shape tensor.
    pub fn into_tensor(self) -> Data<M, N> {
        self.data
    }
    /// Edit a single entry without changing the axes.
    pub fn write(&mut self, address: Address<N>, value: Value<M>) -> Result<()> {
        self.data.write(address, value)
    }

    /// Validate and prepare the entire group before publishing any replacement tensor.
    pub fn edit(change: Change<'_, M, N>) -> Result<()> {
        let mut commits = Vec::new();
        for prepare in change.steps {
            commits.push(prepare()?);
        }
        for publish in commits {
            publish()
        }
        Ok(())
    }
    fn replacement(
        &self,
        axis: usize,
        insertions: Vec<(Index, Vec<Value<M>>)>,
        removals: Vec<Index>,
    ) -> Result<Data<M, N>> {
        let k = position(axis, N - M::ROLES.len())?;
        let old = &self.data.axes[k];
        let active = old
            .describe()
            .1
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
        let before = length(&self.data.axes[..k])?;
        let after = length(&self.data.axes[k + 1..])?;
        let block = before
            .checked_mul(after)
            .ok_or_else(|| Error::capacity("edit"))?;
        for (key, v) in &insertions {
            if old.position(key).is_ok() {
                return Err(problem(Reason::Duplicate, format!("insert {key:?}")));
            }
            if v.len() != block {
                return Err(mismatch(format!("member {key:?} requires {block} entries")));
            }
            next.push(key.clone())
        }
        let mut axes = self.data.axes.clone();
        axes[k] = old.relabel(next)?;
        let mut values = buffer(length(&axes)?)?;
        if after != 0 && axes[k].len != 0 {
            for i in 0..before {
                for &(j, _) in &keep {
                    let offset = (i * old.len + j) * after;
                    values.extend((0..after).map(|x| self.data.storage.get(offset + x)));
                }
                for (_, v) in &insertions {
                    values.extend_from_slice(&v[i * after..(i + 1) * after]);
                }
            }
        }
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
pub struct Change<'a, M: MemberType, const N: usize> {
    steps: Vec<Prepare<'a>>,
    member: PhantomData<M>,
}
impl<'a, M: MemberType + 'a, const N: usize> Change<'a, M, N> {
    /// Supply one complete ordered slice per insertion and identify removals by index.
    pub fn new(
        target: &'a mut Family<M, N>,
        axis: usize,
        insertions: Vec<(Index, Vec<Value<M>>)>,
        removals: Vec<Index>,
    ) -> Self {
        let prepare: Prepare<'a> = Box::new(move || {
            let candidate = target
                .data
                .observed("edit", || target.replacement(axis, insertions, removals))?;
            Ok(Box::new(move || target.data = candidate))
        });
        Self {
            steps: vec![prepare],
            member: PhantomData,
        }
    }
    /// Include another family, even one with a different dtype or member shape.
    pub fn and<K: MemberType, const P: usize>(mut self, other: Change<'a, K, P>) -> Self {
        self.steps.extend(other.steps);
        self
    }
}

impl<D: Domain, T: DType> Family<Vector<D, T>, 2> {
    /// Assemble independent vector values, aligning components to the first vector's order.
    pub fn from_members(particles: Axis, vectors: &[Vector<D, T>]) -> Result<Self> {
        if particles.len != vectors.len() || vectors.is_empty() {
            return Err(mismatch(
                "one vector per member and a known component axis required",
            ));
        }
        let components = vectors[0].data.axes[0].clone();
        let mut values = buffer(length(&[particles.clone(), components.clone()])?)?;
        for v in vectors {
            let map = components.pair(&v.data.axes[0])?;
            values.extend(
                (0..components.len).map(|i| v.data.storage.get(map.as_ref().map_or(i, |m| m[i]))),
            );
        }
        Family::new(particles, components, crate::Values(values))
    }
}
/// Borrow one member using either its identity or its position.
pub trait FamilyAccess<P> {
    /// Member with access inherited from the selected family.
    type Output;
    /// Resolve the member and borrow its entries.
    fn member(self, index: impl Into<Member>, permission: P) -> Result<Self::Output>;
}
impl<'a, D: Domain, T: DType> FamilyAccess<Read> for &'a Family<Vector<D, T>> {
    type Output = Vector<D, T, View<'a, D, T, 1>>;
    fn member(self, index: impl Into<Member>, permission: Read) -> Result<Self::Output> {
        Vector::borrow(
            self.data.select::<View<'_, D, T, 1>>(
                Selection([AxisSelection::fix(index), AxisSelection::ALL]),
                permission,
            )?,
            [Role::COMPONENT],
        )
    }
}
impl<'a, D: Domain, T: DType> FamilyAccess<Write> for &'a mut Family<Vector<D, T>> {
    type Output = Vector<D, T, ViewMut<'a, D, T, 1>>;
    fn member(self, index: impl Into<Member>, permission: Write) -> Result<Self::Output> {
        Vector::borrow(
            (&mut self.data).select::<ViewMut<'_, D, T, 1>>(
                Selection([AxisSelection::fix(index), AxisSelection::ALL]),
                permission,
            )?,
            [Role::COMPONENT],
        )
    }
}

type Next<M, const N: usize, S> = Calculation<Family<M, N>, <S as Slot<Family<M, N>>>::Next>;
impl<M: MemberType, const N: usize, S: Slot<Family<M, N>>> Calculation<Family<M, N>, S> {
    /// Scale all members as one tensor operation.
    pub fn scale(self, factor: &Value<M>) -> Result<Next<M, N, S>> {
        self.dispatch(
            *factor,
            |f, k| {
                f.data
                    .observed("scale", || f.data.scaled(k, false).map(Family::wrap))
            },
            |f, k| f.data.update_scale(k),
        )
    }
    /// Add aligned families in one step.
    pub fn add(self, rhs: &Family<M, N>, pairing: Pairing) -> Result<Next<M, N, S>> {
        self.dispatch(
            pairing,
            |f, p| {
                f.data.observed("add", || {
                    f.data
                        .binary(&rhs.data, p, Op::Add, false)
                        .map(Family::wrap)
                })
            },
            |f, p| f.data.update_binary(&rhs.data, p, Op::Add, "add"),
        )
    }
    /// Subtract aligned families in one step.
    pub fn subtract(self, rhs: &Family<M, N>, pairing: Pairing) -> Result<Next<M, N, S>> {
        self.dispatch(
            pairing,
            |f, p| {
                f.data.observed("subtract", || {
                    f.data
                        .binary(&rhs.data, p, Op::Subtract, false)
                        .map(Family::wrap)
                })
            },
            |f, p| f.data.update_binary(&rhs.data, p, Op::Subtract, "subtract"),
        )
    }
}
impl<D: Domain, T: DType, S: Independent<Family<Vector<D, T>>>>
    Calculation<Family<Vector<D, T>>, S>
{
    /// Reduce the membership axis, preserving the vector's component identities.
    pub fn reduce(
        self,
        reduction: Reduction,
        axes: impl AsRef<[usize]>,
    ) -> Result<Output<Vector<D, T>>> {
        let f = self.slot.get();
        f.data.observed("reduce", || {
            if axes.as_ref() != [1] {
                return Err(mismatch("expected vector membership axis"));
            }
            Ok(Output::ready(Vector::wrap(
                f.data.reduced(reduction, &[1])?,
            )))
        })
    }
}

/// A single matrix or a family sharing some or all membership indices.
pub trait Matrices<D: Domain, T: DType> {
    /// Backing tensor order, including both matrix axes.
    type Source;
    #[doc(hidden)]
    fn apply<const N: usize>(
        &self,
        input: &Tensor<D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>>;
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> Matrices<D, T> for Matrix<D, T, B> {
    type Source = B;
    fn apply<const N: usize>(
        &self,
        input: &Tensor<D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>> {
        apply(input, self.as_tensor(), pairing, same)
    }
}
impl<D: Domain, T: DType, const K: usize> Matrices<D, T> for Family<Matrix<D, T>, K> {
    type Source = Tensor<D, T, K>;
    fn apply<const N: usize>(
        &self,
        input: &Tensor<D, T, N>,
        pairing: Pairing,
        same: bool,
    ) -> Result<Tensor<D, T, N>> {
        apply(input, self.as_tensor(), pairing, same)
    }
}
/// Pair only membership axes, once per bulk call. Missing axes repeat the argument.
fn apply<D: Domain, T: DType, const N: usize, const K: usize>(
    input: &Tensor<D, T, N>,
    matrices: View<'_, D, T, K>,
    pairing: Pairing,
    same: bool,
) -> Result<Tensor<D, T, N>> {
    let source = &input.axes;
    let rhs = &matrices.plan.axes;
    if K - 2 > N - 1 {
        return Err(mismatch("extra matrix membership axes"));
    }
    let mut matches = Vec::new();
    for (i, axis) in rhs[..K - 2].iter().enumerate() {
        let j = if K - 2 == N - 1 && axis.set_id().is_none() {
            i
        } else {
            let mut candidates = source[..N - 1]
                .iter()
                .enumerate()
                .filter(|(_, a)| a.set_id().is_some() && a.set_id() == axis.set_id());
            let Some((j, _)) = candidates.next() else {
                return Err(problem(Reason::Missing, "unmatched matrix membership axis"));
            };
            if candidates.next().is_some() {
                return Err(problem(
                    Reason::Duplicate,
                    "ambiguous matrix membership axis",
                ));
            }
            j
        };
        if matches.iter().any(|(index, _)| *index == j) {
            return Err(problem(Reason::Duplicate, "two arguments matched one axis"));
        }
        matches.push((j, source[j].pair(axis)?));
    }
    let rows = &rhs[K - 2];
    let left = [rhs[K - 1].clone()];
    let right = [source[N - 1].clone()];
    let aligned = Alignment::new(&left, &right, pairing)?;
    let mut axes = source.clone();
    axes[N - 1] = rows.clone();
    if same && axes != *source {
        return Err(mismatch("matrix changes member component axis"));
    }
    let mut values = buffer(length(&axes)?)?;
    let cols = left[0].len;
    for member in 0..length(&source[..N - 1])? {
        let mut rem = member;
        let mut c = [0; N];
        for i in (0..N - 1).rev() {
            c[i] = rem % source[i].len;
            rem /= source[i].len;
        }
        let mut matrix = 0;
        for (k, (j, map)) in matches.iter().enumerate() {
            matrix = matrix * rhs[k].len + map.as_ref().map_or(c[*j], |m| m[c[*j]])
        }
        for i in 0..rows.len {
            let mut sum = Scalar::zero();
            for j in 0..cols {
                let x = input
                    .storage
                    .get(member * cols + aligned.offset(&left, &right, j));
                let a = matrices.get((matrix * rows.len + i) * cols + j);
                sum = a
                    .binary(Op::Multiply, x)
                    .and_then(|term| sum.binary(Op::Add, term))
                    .map_err(|e| e.at(coords(&axes, member * rows.len + i).to_vec()))?;
            }
            values.push(sum)
        }
    }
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
    pub fn apply_matrix(
        self,
        m: &impl Matrices<D, T>,
        pairing: Pairing,
    ) -> Result<Next<Vector<D, T>, N, S>> {
        self.step(|f| {
            f.data.observed("apply_matrix", || {
                m.apply(&f.data, pairing, S::FIXED).map(Family::wrap)
            })
        })
    }
}

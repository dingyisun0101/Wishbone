//! Vectors and matrices interpret existing tensor axes. Properties never select storage.
use crate::accelerator::Route;
use crate::{
    Address, Axis, Calculation, Category, Conflict, DType, Domain, Error, Failed, NEW_OBJ, Pairing,
    Reason, Result, ResultIn, SAME_OBJ, Scalar, Selection, Storage, Tensor, TensorInfo,
    TensorSource, View, ViewMut,
    contraction::{product, trace},
    destination::{Independent, Output, Slot},
    dtype::Op,
    index::mismatch,
    runtime::Owner,
    runtime::run,
    storage::buffer,
    tensor::Alignment,
};
use std::marker::PhantomData;

/// Axis interpretation in source tensor order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// Component of a vector.
    COMPONENT,
    /// Matrix row.
    ROW,
    /// Matrix column.
    COLUMN,
    /// An index selecting a family member.
    MEMBER,
}
/// Explicit declarations that currently hold. Combine several using an array.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Property(pub(crate) u8);
impl Property {
    /// No special declaration.
    pub const GENERAL: Self = Self(0);
    /// Zero outside the paired diagonal.
    pub const DIAGONAL: Self = Self(1);
    /// Zero below the diagonal.
    pub const UPPER_TRIANGULAR: Self = Self(2);
    /// Zero above the diagonal.
    pub const LOWER_TRIANGULAR: Self = Self(4);
    /// Equal entries under ordinary transposition.
    pub const SYMMETRIC: Self = Self(8);
    /// Equal entries under conjugate transposition.
    pub const HERMITIAN: Self = Self(16);
    /// Every paired diagonal component equals zero.
    pub const ZERO_DIAGONAL: Self = Self(32);
    /// Ordinary transpose equals the additive inverse, including for complex entries.
    pub const SKEW_SYMMETRIC: Self = Self(64);
    pub(crate) const KNOWN: u8 = Self::DIAGONAL.0
        | Self::UPPER_TRIANGULAR.0
        | Self::LOWER_TRIANGULAR.0
        | Self::SYMMETRIC.0
        | Self::HERMITIAN.0
        | Self::ZERO_DIAGONAL.0
        | Self::SKEW_SYMMETRIC.0;
    /// Transposing reverses triangularity. A different ordering of the two
    /// index sets can invalidate this implication, so recheck it on the result.
    fn transposed(self) -> Self {
        let mut result = self.0 & !(Self::UPPER_TRIANGULAR.0 | Self::LOWER_TRIANGULAR.0);
        if self.contains(Self::UPPER_TRIANGULAR) {
            result |= Self::LOWER_TRIANGULAR.0
        }
        if self.contains(Self::LOWER_TRIANGULAR) {
            result |= Self::UPPER_TRIANGULAR.0
        }
        Self(result)
    }
    /// Apply the same paired-entry test during declaration and after a slice edit.
    pub(crate) fn retain_at<D: Domain, T: DType>(
        &mut self,
        i: usize,
        j: usize,
        x: Scalar<D, T>,
        y: Scalar<D, T>,
    ) {
        let mut failed = 0;
        if i != j && x != Scalar::zero() {
            failed |= Property::DIAGONAL.0;
            failed |= if i > j {
                Property::UPPER_TRIANGULAR.0
            } else {
                Property::LOWER_TRIANGULAR.0
            };
        }
        if i == j {
            if !x.is_zero_value() {
                failed |= Self::ZERO_DIAGONAL.0 | Self::SKEW_SYMMETRIC.0;
            }
        } else if self.contains(Self::SKEW_SYMMETRIC) && y.negated().ok() != Some(x) {
            // An unrepresentable opposite (including signed MIN) cannot satisfy a pair.
            failed |= Self::SKEW_SYMMETRIC.0;
        }
        if x != y {
            failed |= Property::SYMMETRIC.0;
        }
        if self.contains(Property::HERMITIAN) && y.conjugate().ok() != Some(x) {
            failed |= Property::HERMITIAN.0;
        }
        self.0 &= !failed;
    }
    /// Whether all requested declarations remain active.
    pub fn contains(self, property: Self) -> bool {
        self.0 & property.0 == property.0
    }
}
impl<const N: usize> From<[Property; N]> for Property {
    fn from(v: [Property; N]) -> Self {
        Self(v.iter().fold(0, |bits, p| bits | p.0))
    }
}
/// Transposition convention for a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transpose {
    /// Exchange axes.
    PLAIN,
    /// Exchange axes and conjugate each entry.
    CONJUGATE,
}
/// Conjugation for an outer product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conjugation {
    /// Bilinear product.
    NEITHER,
    /// Conjugate left entries.
    LEFT,
    /// Conjugate right entries.
    RIGHT,
}
/// Inner product convention. Complex inputs require the conjugated side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InnerProduct {
    /// Real Euclidean scalar product.
    EUCLIDEAN,
    /// Conjugate left entries.
    LEFT,
    /// Conjugate right entries.
    RIGHT,
}

/// Mathematical vector backed by a tensor or a borrow of one.
#[derive(Debug)]
pub struct Vector<D: Domain, T: DType, B = Tensor<D, T, 1>> {
    pub(crate) data: B,
    marker: PhantomData<(D, T)>,
}
/// Mathematical matrix backed by a tensor or a borrow of one.
#[derive(Debug)]
pub struct Matrix<D: Domain, T: DType, B = Tensor<D, T, 2>> {
    pub(crate) data: B,
    pub(crate) properties: Property,
    pub(crate) member: Option<Box<crate::family::Declarations>>,
    marker: PhantomData<(D, T)>,
}
/// Current matrix declarations and tensor metadata.
#[derive(Debug)]
pub struct MatrixInfo {
    /// Underlying logical axes, identity and storage information.
    pub tensor: TensorInfo<2>,
    /// Only declarations that still hold.
    pub properties: Property,
}
/// Sources that are already borrowed. Owned tensors use from_tensor.
pub trait Borrowed<D: Domain, T: DType, const N: usize>: TensorSource<D, T, N> + Sized {
    /// Interpret existing axes in the logical order of the requested object.
    #[doc(hidden)]
    fn orient(self, order: [usize; N]) -> Result<Self>;
}
macro_rules! borrowed {
    ($v:ident) => {
        impl<D: Domain, T: DType, const N: usize> Borrowed<D, T, N> for $v<'_, D, T, N> {
            fn orient(mut self, order: [usize; N]) -> Result<Self> {
                if !order.iter().copied().eq(1..=N) {
                    self.plan = self.plan.permute(order)?;
                }
                Ok(self)
            }
        }
    };
}
borrowed!(View);
borrowed!(ViewMut);

/// Gather membership axes in the given order and each component role exactly once.
pub(crate) fn role_order<const N: usize>(
    roles: [Role; N],
    components: &[Role],
    family: bool,
) -> Result<[usize; N]> {
    let mut positions: Vec<_> = roles
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r == Role::MEMBER).then_some(i + 1))
        .collect();
    if positions.is_empty() == family || positions.len() + components.len() != N {
        return Err(mismatch("incorrect number of membership or component axes"));
    }
    for role in components {
        positions.push(
            roles
                .iter()
                .position(|r| r == role)
                .ok_or_else(|| mismatch("missing or duplicate component role"))?
                + 1,
        )
    }
    positions.try_into().map_err(|_| mismatch("role count"))
}
/// Borrowed interpretations rearrange only coordinates. For an owned interpretation
/// stage any reordered payload before replacing the original, retaining its identity.
pub(crate) fn orient_owned<D: Domain, T: DType, const N: usize>(
    data: Tensor<D, T, N>,
    order: [usize; N],
) -> std::result::Result<Tensor<D, T, N>, Failed<Tensor<D, T, N>>> {
    if order.iter().copied().eq(1..=N) {
        return Ok(data);
    }
    let candidate = data.observed("from_tensor", || {
        let view = data.as_view().orient(order)?;
        let storage = match &data.storage.buffer {
            crate::storage::Buffer::Uniform(value) => Storage {
                id: data.storage.id.clone(),
                len: data.storage.len,
                buffer: crate::storage::Buffer::Uniform(*value),
            },
            crate::storage::Buffer::Sparse(bg, entries) => {
                let mut output = buffer(entries.len())?;
                for &(i, x) in entries.iter() {
                    let p = crate::index::coords(&data.axes, i);
                    let q = order.map(|j| p[j - 1]);
                    output.push((crate::index::flat(&view.plan.axes, q)? + 1, x));
                }
                let mut storage =
                    Storage::build(data.storage.len, crate::Exceptions(*bg, output).into())?;
                storage.id = data.storage.id.clone();
                storage
            }
            crate::storage::Buffer::Dense(_) => {
                let mut entries = buffer(data.storage.len)?;
                entries.extend((0..data.storage.len).map(|i| view.get(i)));
                Storage::dense(data.storage.id.clone(), entries)?
            }
        };
        Ok(Tensor {
            lineage: view.plan.lineage(),
            axes: view.plan.axes,
            storage,
        })
    });
    candidate.map_err(|e| recovered(data, e))
}
fn invalid(detail: &'static str) -> Error {
    Error::new(
        "declare_properties",
        Category::Constraint,
        Reason::Mismatch,
        detail,
    )
}

/// Inspect paired logical entries. A row and its corresponding column can have different positions.
pub(crate) fn check<D: Domain, T: DType>(
    v: &View<'_, D, T, 2>,
    requested: Property,
    strict: bool,
) -> Result<Property> {
    if requested == Property::GENERAL {
        return Ok(requested);
    }
    let [row, col] = &v.plan.axes;
    let map = row
        .pair(col)
        .map_err(|_| invalid("declarations need corresponding square axes"))?;
    let n = row.len;
    let index = |j: usize| map.as_ref().map_or(j, |m| m[j]);
    let mut active = requested;
    for i in 0..n {
        for j in 0..n {
            let x = v.get(i * n + index(j));
            let y = v.get(j * n + index(i));
            active.retain_at(i, j, x, y);
            if strict && active != requested {
                return Err(
                    invalid("entries contradict the declaration").at(vec![i + 1, index(j) + 1])
                );
            }
            if active == Property::GENERAL {
                return Ok(active);
            }
        }
    }
    Ok(active)
}
fn recovered<B>(input: B, error: Error) -> Failed<B> {
    Failed {
        input,
        error: Box::new(error),
    }
}

impl<D: Domain, T: DType> Vector<D, T> {
    /// Build from a component axis and initial values.
    pub fn new(
        components: Axis,
        values: impl crate::initialization::Contents<D, T, 1>,
    ) -> Result<Self> {
        Ok(Self::wrap(Tensor::new([components], values)?))
    }
    /// Interpret the only axis as components and retain the original tensor.
    ///
    /// ```compile_fail,E0308
    /// use wishbone::prelude::*;
    /// fn reinterpret(t: Tensor<Real, F64, 2>) {
    ///     let _ = Vector::from_tensor(t);
    /// }
    /// ```
    pub fn from_tensor(data: Tensor<D, T, 1>) -> Self {
        Self::wrap(data)
    }
    /// Preserve the lifetime and access of a rank-one tensor view.
    pub fn borrow<B: Borrowed<D, T, 1>>(data: B) -> Vector<D, T, B> {
        Vector::wrap(data)
    }
    /// Recover the original tensor owner.
    pub fn into_tensor(self) -> Tensor<D, T, 1> {
        self.data
    }
    /// Change one vector entry.
    pub fn write_component(&mut self, address: impl Address<1>, value: Scalar<D, T>) -> Result<()> {
        self.data.write_component(address, value)
    }
    /// Assign selected components in one checked step.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<1>>,
        v: &impl crate::view::Assignment<D, T, 1>,
        c: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, c)
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> Vector<D, T, B> {
    pub(crate) fn wrap(data: B) -> Self {
        Self {
            data,
            marker: PhantomData,
        }
    }
    /// Borrow the underlying component axis.
    pub fn as_tensor(&self) -> View<'_, D, T, 1> {
        self.data.as_view()
    }
    /// Inspect the vector's shape and identity.
    pub fn describe(&self) -> TensorInfo<1> {
        self.as_tensor().describe()
    }
    /// Read one component.
    pub fn read_component(&self, address: impl Address<1>) -> Result<Scalar<D, T>> {
        self.as_tensor().read_component(address)
    }
}
impl<D: Domain, T: DType> Matrix<D, T> {
    /// Create a matrix and validate every declared property against its entries.
    pub fn new(
        rows: Axis,
        columns: Axis,
        values: impl crate::initialization::Contents<D, T, 2>,
        properties: impl Into<Property>,
    ) -> Result<Self> {
        let properties = properties.into();
        Tensor::initialize([rows, columns], values, |data| {
            Self::validated(data, properties)
        })
    }
    /// Transfer an owned row-column tensor. Failure returns the entire input.
    pub fn from_tensor(
        data: Tensor<D, T, 2>,
        roles: [Role; 2],
        properties: impl Into<Property>,
    ) -> std::result::Result<Self, Failed<Tensor<D, T, 2>>> {
        let properties = properties.into();
        let order = match role_order(roles, &[Role::ROW, Role::COLUMN], false) {
            Ok(order) => order,
            Err(e) => return Err(recovered(data, e)),
        };
        if let Err(e) = data
            .as_view()
            .orient(order)
            .and_then(|v| check(&v, properties, true))
        {
            return Err(recovered(data, e));
        }
        Ok(Self::wrap(orient_owned(data, order)?, properties))
    }
    /// Interpret a tensor view as a matrix for the lifetime of its borrow.
    pub fn borrow<B: Borrowed<D, T, 2>>(
        view: B,
        roles: [Role; 2],
        properties: impl Into<Property>,
    ) -> Result<Matrix<D, T, B>> {
        let order = role_order(roles, &[Role::ROW, Role::COLUMN], false)?;
        Matrix::validated(view.orient(order)?, properties.into())
    }
    /// Remove the interpretation and recover the underlying tensor.
    pub fn into_tensor(self) -> Tensor<D, T, 2> {
        self.data
    }
    /// Write one entry independently, then discard broken declarations.
    pub fn write_component(&mut self, address: impl Address<2>, value: Scalar<D, T>) -> Result<()> {
        if self.properties == Property::GENERAL {
            return self.data.write_component(address, value);
        }
        let mut view = crate::view::Writable::writable(&mut self.data);
        crate::slices::write_matrix_component(&mut view, &mut self.properties, address, value)
    }
    /// Assign a block and evaluate declarations on the complete resulting state.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<2>>,
        v: &impl crate::view::Assignment<D, T, 2>,
        c: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, c)?;
        self.refresh();
        Ok(())
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> Matrix<D, T, B> {
    pub(crate) fn wrap(data: B, properties: Property) -> Self {
        Self {
            data,
            properties,
            member: None,
            marker: PhantomData,
        }
    }
    fn validated(data: B, properties: Property) -> Result<Self> {
        check(&data.as_view(), properties, true)?;
        Ok(Self::wrap(data, properties))
    }
    /// Recheck all declarations as one atomic replacement.
    pub fn declare_properties(&mut self, properties: impl Into<Property>) -> Result<()> {
        let v = self.data.as_view();
        self.properties = run(
            "declare_properties",
            Some(v.storage.id.observe()),
            T::NAME,
            v.storage.len,
            || check(&v, properties.into(), true),
        )?;
        self.sync_member();
        Ok(())
    }
    fn sync_member(&self) {
        if let Some(d) = &self.member {
            d.set(0, self.properties);
            d.refresh_parents(self.as_tensor().storage);
        }
    }
    pub(crate) fn refresh(&mut self)
    where
        B: crate::view::Writable<D, T, 2>,
    {
        self.data.refresh_parents();
        // Previously checked axes remain immutable. Only entry-dependent facts can change.
        self.properties =
            check(&self.data.as_view(), self.properties, false).expect("validated axes retained");
        self.sync_member();
    }
    /// Borrow the two logical axes without accessing physical buffers.
    pub fn as_tensor(&self) -> View<'_, D, T, 2> {
        self.data.as_view()
    }
    /// Inspect current declarations and underlying tensor identity.
    pub fn describe(&self) -> MatrixInfo {
        MatrixInfo {
            tensor: self.as_tensor().describe(),
            properties: self.properties,
        }
    }
    /// Read a matrix entry.
    pub fn read_component(&self, address: impl Address<2>) -> Result<Scalar<D, T>> {
        self.as_tensor().read_component(address)
    }
}
impl<D: Domain, T: DType> Matrix<D, T, ViewMut<'_, D, T, 2>> {
    /// Assign a scalar or aligned tensor through this borrowed object.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<2>>,
        v: &impl crate::view::Assignment<D, T, 2>,
        c: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, c)?;
        self.refresh();
        Ok(())
    }
    /// Edit a visible entry and update the declarations for this borrowed interpretation.
    pub fn write_component(&mut self, address: impl Address<2>, value: Scalar<D, T>) -> Result<()> {
        crate::slices::write_matrix_component(
            &mut self.data,
            &mut self.properties,
            address,
            value,
        )?;
        self.sync_member();
        Ok(())
    }
}
impl<D: Domain, T: DType> Vector<D, T, ViewMut<'_, D, T, 1>> {
    /// Assign a scalar or aligned tensor through this borrowed object.
    pub fn write_slice(
        &mut self,
        s: impl Into<Selection<1>>,
        v: &impl crate::view::Assignment<D, T, 1>,
        c: Conflict,
    ) -> Result<()> {
        self.data.write_slice(s, v, c)?;
        Ok(())
    }
    /// Update a visible component of the owner.
    pub fn write_component(&mut self, address: impl Address<1>, value: Scalar<D, T>) -> Result<()> {
        self.data.write_component(address, value)
    }
}

/// Right-hand factors determine the mathematical type of a matrix product.
pub trait MatrixFactor<D: Domain, T: DType> {
    /// Vector or matrix result.
    type Product;
    #[doc(hidden)]
    fn multiply_left(&self, m: &View<'_, D, T, 2>, pairing: Pairing) -> Result<Self::Product>;
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> MatrixFactor<D, T> for Vector<D, T, B> {
    type Product = Vector<D, T>;
    fn multiply_left(&self, m: &View<'_, D, T, 2>, pairing: Pairing) -> Result<Self::Product> {
        Ok(Vector::wrap(product(
            m,
            &self.as_tensor(),
            [(2, 1, pairing)],
            false,
            false,
        )?))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> MatrixFactor<D, T> for Matrix<D, T, B> {
    type Product = Matrix<D, T>;
    fn multiply_left(&self, m: &View<'_, D, T, 2>, pairing: Pairing) -> Result<Self::Product> {
        Ok(Matrix::wrap(
            product(m, &self.as_tensor(), [(2, 1, pairing)], false, false)?,
            Property::GENERAL,
        ))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>, S: Independent<Matrix<D, T, B>>>
    Calculation<Matrix<D, T, B>, S>
{
    /// Multiply a vector or matrix, explicitly pairing the inside axes.
    pub fn matrix_multiplication<R: MatrixFactor<D, T>>(
        self,
        rhs: &R,
        pairing: Pairing,
    ) -> Result<Output<R::Product>> {
        let _placement = self.enter(Route::Algebra("matrix_multiplication"))?;
        let m = self.slot.get().as_tensor();
        run(
            "matrix_multiplication",
            Some(m.storage.id.observe()),
            T::NAME,
            m.storage.len,
            || rhs.multiply_left(&m, pairing).map(Output::ready),
        )
    }
    /// Sum corresponding diagonal entries.
    pub fn trace(self, pairing: Pairing) -> Result<Output<Scalar<D, T>>> {
        let _placement = self.enter(Route::Reduction("trace"))?;
        let v = self.slot.get().as_tensor();
        run(
            "trace",
            Some(v.storage.id.observe()),
            T::NAME,
            v.storage.len,
            || trace(&v, (1, 2), pairing).map(Output::ready),
        )
    }
    /// Evaluate a square matrix in its current row and column orders.
    /// Integer elimination checks every intermediate at the declared dtype.
    pub fn determinant(self) -> Result<Output<Scalar<D, T>>> {
        let _placement = self.enter(Route::Algebra("determinant"))?;
        let v = self.slot.get().as_tensor();
        run(
            "determinant",
            Some(v.storage.id.observe()),
            T::NAME,
            crate::index::length(&v.plan.axes)?,
            || crate::determinant::determinant(&v).map(Output::ready),
        )
    }
    /// Copy with exchanged row and column roles and explicit conjugation.
    pub fn transpose(self, mode: Transpose) -> Result<Output<Matrix<D, T>>> {
        let _placement = self.enter(Route::Structural("transpose"))?;
        let matrix = self.slot.get();
        let v = matrix.as_tensor();
        let n = crate::index::length(&v.plan.axes)?;
        run(
            "transpose",
            Some(v.storage.id.observe()),
            T::NAME,
            n,
            || {
                let [rows, cols] = &v.plan.axes;
                let axes = [cols.clone(), rows.clone()];
                let change = |x: Scalar<D, T>| {
                    if mode == Transpose::CONJUGATE {
                        x.conjugate()
                    } else {
                        Ok(x)
                    }
                };
                #[cfg(feature = "cuda")]
                let device = if crate::accelerator::required() {
                    Some(Storage::allocated(
                        Owner::fresh(),
                        crate::accelerator::transpose(&v, mode)?,
                    ))
                } else {
                    None
                };
                #[cfg(not(feature = "cuda"))]
                let device = None;
                let storage = if let Some(result) = device {
                    result
                } else if let Some(owner) = matrix.data.owner()
                    && !matches!(owner.storage.buffer, crate::storage::Buffer::Dense(_))
                {
                    let mut storage = owner.storage.transform(Owner::fresh(), |i, x| {
                        change(x).map_err(|e| e.at(crate::index::coords(&owner.axes, i).to_vec()))
                    })?;
                    if let crate::storage::Buffer::Sparse(_, entries) = &mut storage.buffer {
                        for (i, _) in entries.iter_mut() {
                            *i = (*i % cols.len) * rows.len + *i / cols.len;
                        }
                        entries.sort_unstable_by_key(|(i, _)| *i);
                    }
                    storage
                } else if let Some(values) = crate::cpu::transpose::dense(&v, mode)? {
                    Storage::allocated(Owner::fresh(), values)
                } else {
                    let values = crate::cpu::generate(n, 1, |i| {
                        let p = (i % rows.len) * cols.len + i / rows.len;
                        change(v.get(p))
                            .map_err(|e| e.at(crate::index::coords(&v.plan.axes, p).to_vec()))
                    })?;
                    Storage::dense(Owner::fresh(), values)?
                };
                let mut result = Matrix::wrap(
                    Tensor {
                        lineage: v.plan.permute([2, 1])?.lineage(),
                        axes,
                        storage,
                    },
                    matrix.properties.transposed(),
                );
                result.refresh();
                Ok(Output::ready(result))
            },
        )
    }
}
impl<D: Domain, T: DType> Calculation<Matrix<D, T>, &mut Matrix<D, T>> {
    /// Compute from the original entries. Both free axes must match the receiver.
    pub fn matrix_multiplication<B: TensorSource<D, T, 2>>(
        self,
        rhs: &Matrix<D, T, B>,
        pairing: Pairing,
    ) -> Result<Self> {
        self.step(Route::Algebra("matrix_multiplication"), |m| {
            m.data.observed("matrix_multiplication", || {
                let mut next: Tensor<D, T, 2> = product(
                    &m.as_tensor(),
                    &rhs.as_tensor(),
                    [(2, 1, pairing)],
                    false,
                    true,
                )?;
                next.storage.id = m.data.storage.id.clone();
                let mut result = Matrix::wrap(next, m.properties);
                result.refresh();
                Ok(result)
            })
        })
    }
}

// A product must be fully staged before any of the receiver's entries change.
pub(crate) fn update_product<D: Domain, T: DType, const N: usize>(
    view: &mut ViewMut<'_, D, T, N>,
    name: &'static str,
    evaluate: impl FnOnce(&View<'_, D, T, N>) -> Result<Tensor<D, T, N>>,
) -> Result<()> {
    run(
        name,
        Some(view.storage.id.observe()),
        T::NAME,
        crate::index::length(&view.plan.axes)?,
        || {
            let result = evaluate(&view.as_view())?;
            if result.axes != view.plan.axes {
                return Err(mismatch("product changes the borrowed axes"));
            }
            crate::view::commit(
                view.storage,
                result
                    .storage
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (view.plan.resolve(i), x)),
            )
        },
    )
}

impl<D: Domain, T: DType>
    Calculation<Matrix<D, T, ViewMut<'_, D, T, 2>>, &mut Matrix<D, T, ViewMut<'_, D, T, 2>>>
{
    /// Replace the selected matrix by its product, retaining its rows and columns.
    pub fn matrix_multiplication<B: TensorSource<D, T, 2>>(
        self,
        rhs: &Matrix<D, T, B>,
        pairing: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("matrix_multiplication"))?;
        update_product(&mut self.slot.data, "matrix_multiplication", |m| {
            product(m, &rhs.as_tensor(), [(2, 1, pairing)], false, true)
        })?;
        self.slot.refresh();
        Ok(self)
    }
}

impl<D: Domain, T: DType>
    Calculation<Vector<D, T, ViewMut<'_, D, T, 1>>, &mut Vector<D, T, ViewMut<'_, D, T, 1>>>
{
    /// Apply a matrix to this selection without changing its component axis.
    pub fn matrix_vector_product<B: TensorSource<D, T, 2>>(
        self,
        m: &Matrix<D, T, B>,
        pairing: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("matrix_vector_product"))?;
        update_product(&mut self.slot.data, "matrix_vector_product", |v| {
            product(&m.as_tensor(), v, [(2, 1, pairing)], false, false)
        })?;
        Ok(self)
    }
}

macro_rules! apply_borrowed {
    ($view:ident) => {
        impl<D: Domain, T: DType>
            Calculation<Vector<D, T, $view<'_, D, T, 1>>, &Vector<D, T, $view<'_, D, T, 1>>>
        {
            /// Apply a matrix to the visible components, producing an independent vector.
            pub fn matrix_vector_product<B: TensorSource<D, T, 2>>(
                self,
                m: &Matrix<D, T, B>,
                pairing: Pairing,
            ) -> Result<Output<Vector<D, T>>> {
                let _placement = self.enter(Route::Algebra("matrix_vector_product"))?;
                let v = self.slot;
                run(
                    "matrix_vector_product",
                    Some(v.data.storage.id.observe()),
                    T::NAME,
                    v.data.plan.axes[0].len,
                    || v.multiply_left(&m.as_tensor(), pairing).map(Output::ready),
                )
            }
        }
    };
}
apply_borrowed!(View);
apply_borrowed!(ViewMut);

type VectorStep<D, T, S> = Calculation<Vector<D, T>, <S as Slot<Vector<D, T>>>::Next>;
impl<D: Domain, T: DType, S: Slot<Vector<D, T>>> Calculation<Vector<D, T>, S> {
    /// Compute A v. A same-object update requires the original component axis.
    pub fn matrix_vector_product<B: TensorSource<D, T, 2>>(
        self,
        m: &Matrix<D, T, B>,
        pairing: Pairing,
    ) -> Result<VectorStep<D, T, S>> {
        self.step(Route::Algebra("matrix_vector_product"), |v| {
            v.data.observed("matrix_vector_product", || {
                let mut out = v.multiply_left(&m.as_tensor(), pairing)?;
                if S::SAME {
                    if S::FIXED && out.data.axes != v.data.axes {
                        return Err(mismatch("matrix changes vector components"));
                    }
                    out.data.storage.id = v.data.storage.id.clone();
                }
                Ok(out)
            })
        })
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>, S: Independent<Vector<D, T, B>>>
    Calculation<Vector<D, T, B>, S>
{
    /// Scalar product with a specified conjugated operand for complex values.
    pub fn inner_product<C: TensorSource<D, T, 1>>(
        self,
        rhs: &Vector<D, T, C>,
        pairing: Pairing,
        convention: InnerProduct,
    ) -> Result<Output<Scalar<D, T>>> {
        let _placement = self.enter(Route::Reduction("inner_product"))?;
        let a = self.slot.get().as_tensor();
        let b = rhs.as_tensor();
        let n = a.plan.axes[0].len;
        run(
            "inner_product",
            Some(a.storage.id.observe()),
            T::NAME,
            n,
            || {
                if (D::COUNT == 1) != (convention == InnerProduct::EUCLIDEAN) {
                    return Err(invalid("inner product convention and domain disagree"));
                }
                let alignment = Alignment::new(&a.plan.axes, &b.plan.axes, pairing)?;
                #[cfg(feature = "cuda")]
                if crate::accelerator::required()
                    || (alignment.direct
                        && crate::accelerator::prefer(
                            crate::accelerator::inner(convention),
                            &a,
                            &b,
                            [1, n, 1, 1],
                        ))
                {
                    use crate::accelerator as gpu;
                    let right = gpu::operand(&b, alignment.direct, n, |i| {
                        alignment.offset(&a.plan.axes, &b.plan.axes, i)
                    })?;
                    return Ok(Output::ready(gpu::dot(
                        gpu::inner(convention),
                        &gpu::values(&a)?,
                        &right.data,
                        [gpu::key(&a), right.key],
                    )?));
                }
                if let Some(sum) = crate::cpu::reduction::dot(&a, &b, &alignment, convention)? {
                    return Ok(Output::ready(sum));
                }
                let mut sum = Scalar::zero();
                for i in 0..n {
                    let mut x = a.get(i);
                    let mut y = b.get(alignment.offset(&a.plan.axes, &b.plan.axes, i));
                    if convention == InnerProduct::LEFT {
                        x = x.conjugate()?
                    }
                    if convention == InnerProduct::RIGHT {
                        y = y.conjugate()?
                    }
                    sum = sum.binary(Op::Add, x.binary(Op::Multiply, y)?)?;
                }
                Ok(Output::ready(sum))
            },
        )
    }
    /// All pairwise products of vector components in their respective orders.
    pub fn outer_product<C: TensorSource<D, T, 1>>(
        self,
        rhs: &Vector<D, T, C>,
        conjugation: Conjugation,
    ) -> Result<Output<Matrix<D, T>>> {
        let _placement = self.enter(Route::Algebra("outer_product"))?;
        let a = self.slot.get().as_tensor();
        let b = rhs.as_tensor();
        let axes = [a.plan.axes[0].clone(), b.plan.axes[0].clone()];
        let n = crate::index::length(&axes)?;
        run(
            "outer_product",
            Some(a.storage.id.observe()),
            T::NAME,
            n,
            || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    use crate::accelerator as gpu;
                    let data = gpu::retained(
                        gpu::outer(conjugation),
                        [axes[0].len, 1, axes[1].len, 1],
                        &gpu::values(&a)?,
                        &gpu::values(&b)?,
                        n,
                        [gpu::key(&a), gpu::key(&b)],
                    )
                    .map_err(|e| gpu::result_position(e, &[], &axes))?;
                    return Ok(Output::ready(Matrix::wrap(
                        Tensor {
                            lineage: None,
                            axes,
                            storage: Storage::allocated(Owner::fresh(), data),
                        },
                        Property::GENERAL,
                    )));
                }
                let mut values = buffer(n)?;
                for i in 0..axes[0].len {
                    let x = a.get(i);
                    let x = if conjugation == Conjugation::LEFT {
                        x.conjugate()?
                    } else {
                        x
                    };
                    for j in 0..axes[1].len {
                        let y = b.get(j);
                        values.push(x.binary(
                            Op::Multiply,
                            if conjugation == Conjugation::RIGHT {
                                y.conjugate()?
                            } else {
                                y
                            },
                        )?);
                    }
                }
                Ok(Output::ready(Matrix::wrap(
                    Tensor {
                        lineage: None,
                        axes,
                        storage: Storage::dense(Owner::fresh(), values)?,
                    },
                    Property::GENERAL,
                )))
            },
        )
    }
}

macro_rules! component_pairs {
    ($object:ident,$n:literal,$out:ty) => {
        /// Add after validating the component correspondences.
        pub fn componentwise_addition(
            self,
            rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Add, "componentwise_addition")
        }
        /// Subtract corresponding entries.
        pub fn componentwise_subtraction(
            self,
            rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Subtract, "componentwise_subtraction")
        }
        /// Multiply corresponding entries without contraction.
        pub fn componentwise_multiplication(
            self,
            rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Multiply, "componentwise_multiplication")
        }
        /// Divide corresponding entries. Integer quotients must be exact.
        pub fn componentwise_division(
            self,
            rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
            pairing: Pairing,
        ) -> Result<$out> {
            self.entrywise(rhs, pairing, Op::Divide, "componentwise_division")
        }
    };
}
macro_rules! borrowed_read {
    ($object:ident,$n:literal,$view:ident) => {
        impl<D: Domain, T: DType>
            Calculation<$object<D, T, $view<'_, D, T, $n>>, &$object<D, T, $view<'_, D, T, $n>>>
        {
            component_pairs!($object, $n, Output<$object<D, T>>);
            fn entrywise(
                self,
                rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
                pairing: Pairing,
                op: Op,
                name: &'static str,
            ) -> Result<Output<$object<D, T>>> {
                let _placement=self.enter(Route::Pointwise(name))?;
                let data = (&self.slot.data)
                    .result_in(NEW_OBJ)
                    .paired(&rhs.data, pairing, op, name)?
                    .finish();
                Ok(Output::ready(self.slot.replacing(data)))
            }
            crate::local::methods!(D,T,$n,Result<Output<$object<D,T>>>);
            pub(crate) fn local(
                self,
                name: &'static str,
                build: impl FnOnce(&[crate::Axis; $n]) -> Result<crate::local::Program<D, T, $n>>,
            ) -> Result<Output<$object<D, T>>> {
                let _scope = self.enter(Route::Pointwise(name))?;
                let x = self.slot;
                let data = crate::local::create(x.data.as_view(), name, build)?;
                Ok(Output::ready(x.replacing(data)))
            }
            crate::unary::methods!(Scalar<D,T>,Result<Output<$object<D, T>>>);
            pub(crate) fn unary(self,op:crate::unary::Unary<D,T>) -> Result<Output<$object<D, T>>> {
                let _placement=self.enter(Route::Pointwise(op.name()))?;
                let data = (&self.slot.data).result_in(NEW_OBJ).unary(op)?.finish();
                Ok(Output::ready(self.slot.replacing(data)))
            }
            /// Copy only the visible entries and retain their mathematical interpretation.
            pub fn copy(self) -> Result<Output<$object<D, T>>> {
                let _placement=self.enter(Route::Structural("copy"))?;
                let data = (&self.slot.data).result_in(NEW_OBJ).copy()?.finish();
                Ok(Output::ready(self.slot.replacing(data)))
            }
        }
    };
}
macro_rules! componentwise {
    ($object:ident,$n:literal) => {
        impl<D: Domain, T: DType, S: Slot<$object<D, T>>> Calculation<$object<D, T>, S> {
            component_pairs!($object, $n, Calculation<$object<D, T>, S::Next>);
            fn entrywise(
                self,
                rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
                pairing: Pairing,
                op: Op,
                name: &'static str,
            ) -> Result<Calculation<$object<D, T>, S::Next>> {
                self.dispatch(
                    Route::Pointwise(name),
                    pairing,
                    |x, p| {
                        let data = (&x.data)
                            .result_in(NEW_OBJ)
                            .binary(&rhs.data, p, op, name)?
                            .finish();
                        Ok(x.replacing(data))
                    },
                    |x, p| {
                        (&mut x.data)
                            .result_in(SAME_OBJ)
                            .binary(&rhs.data, p, op, name)?
                            .finish();
                        x.refresh();
                        Ok(())
                    },
                )
            }
            crate::local::methods!(D,T,$n,Result<Calculation<$object<D,T>,S::Next>>);
            pub(crate) fn local(
                self,
                name: &'static str,
                build: impl FnOnce(&[crate::Axis; $n]) -> Result<crate::local::Program<D, T, $n>>,
            ) -> Result<Calculation<$object<D, T>, S::Next>> {
                self.dispatch(
                    Route::Pointwise(name),
                    build,
                    |x, b| {
                        let data = crate::local::create(x.data.as_view(), name, b)?;
                        Ok(x.replacing(data))
                    },
                    |x, b| {
                        x.data.update_local(name, b)?;
                        x.refresh();
                        Ok(())
                    },
                )
            }
            crate::unary::methods!(Scalar<D,T>,Result<Calculation<$object<D, T>, S::Next>>);
            pub(crate) fn unary(self,op:crate::unary::Unary<D,T>) -> Result<Calculation<$object<D, T>, S::Next>> {
                self.dispatch(
                    Route::Pointwise(op.name()),
                    op,
                    |x, f| {
                        x.data
                            .observed(op.name(), || Ok(x.replacing(x.data.transformed(f, false)?)))
                    },
                    |x, f| {
                        x.data.update_unary(f)?;
                        x.refresh();
                        Ok(())
                    },
                )
            }
        }
        impl<D: Domain, T: DType, S: Independent<$object<D, T>>> Calculation<$object<D, T>, S> {
            /// Duplicate the values and their mathematical interpretation independently.
            pub fn copy(self) -> Result<Output<$object<D, T>>> {
                let _placement=self.enter(Route::Structural("copy"))?;
                let x = self.slot.get();
                x.data.observed("copy", || {
                    Ok(Output::ready(x.replacing(x.data.duplicate()?)))
                })
            }
        }
        borrowed_read!($object, $n, View);
        borrowed_read!($object, $n, ViewMut);
        impl<D: Domain, T: DType>
            Calculation<
                $object<D, T, ViewMut<'_, D, T, $n>>,
                &mut $object<D, T, ViewMut<'_, D, T, $n>>,
            >
        {
            component_pairs!($object, $n, Self);
            fn entrywise(
                self,
                rhs: &$object<D, T, impl TensorSource<D, T, $n>>,
                pairing: Pairing,
                op: Op,
                name: &'static str,
            ) -> Result<Self> {
                let _placement=self.enter(Route::Pointwise(name))?;
                (&mut self.slot.data)
                    .result_in(SAME_OBJ)
                    .paired(&rhs.data, pairing, op, name)?
                    .finish();
                self.slot.refresh();
                Ok(self)
            }
            crate::local::methods!(D,T,$n,Result<Self>);
            pub(crate) fn local(
                self,
                name: &'static str,
                build: impl FnOnce(&[crate::Axis; $n]) -> Result<crate::local::Program<D, T, $n>>,
            ) -> Result<Self> {
                let _scope = self.enter(Route::Pointwise(name))?;
                let x = &mut *self.slot;
                (&mut x.data)
                    .result_in(SAME_OBJ)
                    .local(name, build)?
                    .finish();
                x.refresh();
                Ok(self)
            }
            crate::unary::methods!(Scalar<D,T>,Result<Self>);
            pub(crate) fn unary(self,op:crate::unary::Unary<D,T>) -> Result<Self> {
                let _placement=self.enter(Route::Pointwise(op.name()))?;
                (&mut self.slot.data)
                    .result_in(SAME_OBJ)
                    .unary(op)?
                    .finish();
                self.slot.refresh();
                Ok(self)
            }
        }
    };
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> Vector<D, T, B> {
    pub(crate) fn refresh(&mut self) {}
    pub(crate) fn replacing(&self, t: Tensor<D, T, 1>) -> Vector<D, T> {
        Vector::wrap(t)
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> Matrix<D, T, B> {
    pub(crate) fn replacing(&self, t: Tensor<D, T, 2>) -> Matrix<D, T> {
        let mut m = Matrix::wrap(t, self.properties);
        m.refresh();
        m
    }
}
componentwise!(Vector, 1);
componentwise!(Matrix, 2);

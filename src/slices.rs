//! Dimension-preserving slices share the tensor selection and assignment machinery.
//! The wrapper supplies only its interpretation and any proven declarations.
use crate::{
    AxisSelection, Calculation, Conflict, Coordinate, DType, Domain, Family, Matrix, Property,
    Result, Selection, TensorSource, Vector, View, ViewMut,
    destination::{Independent, Output},
    family::MemberType,
    selection::Plan,
    view::{Assignment, Read, Writable, Write},
};
use std::ops::RangeInclusive;

/// Retain one row and every column. Positions start at one.
#[derive(Debug, Clone, Copy)]
pub struct Row<'a>(pub Coordinate<'a>);
/// Retain one column and every row. Positions start at one.
#[derive(Debug, Clone, Copy)]
pub struct Column<'a>(pub Coordinate<'a>);
/// Consecutive rows and columns, each with one-based inclusive bounds.
#[derive(Debug, Clone)]
pub struct Block(pub RangeInclusive<usize>, pub RangeInclusive<usize>);

impl From<Row<'_>> for Selection<2> {
    fn from(row: Row<'_>) -> Self {
        Self([AxisSelection::singleton(row.0), AxisSelection::ALL])
    }
}
impl From<Column<'_>> for Selection<2> {
    fn from(column: Column<'_>) -> Self {
        Self([AxisSelection::ALL, AxisSelection::singleton(column.0)])
    }
}
fn interval(range: RangeInclusive<usize>) -> AxisSelection {
    // Rust can retain equal endpoints on an exhausted range. Reject it at
    // selection time just like an invalid step in an explicit range.
    let step = if range.is_empty() { 0 } else { 1 };
    AxisSelection::range(*range.start(), *range.end(), step)
}
impl From<Block> for Selection<2> {
    fn from(Block(rows, columns): Block) -> Self {
        Self([interval(rows), interval(columns)])
    }
}
impl From<RangeInclusive<usize>> for Selection<1> {
    fn from(range: RangeInclusive<usize>) -> Self {
        Self([interval(range)])
    }
}

/// Borrow a vector, matrix or family without fixing any of its axes.
/// Use the tensor interpretation for an explicit reduction of order.
pub trait SliceAccess<P, const N: usize>: Sized {
    /// The same mathematical type with the requested borrowing permission.
    type Output;
    /// Retain all axes, including singleton axes, for the duration of the borrow.
    fn borrow_slice(self, selection: impl Into<Selection<N>>, access: P) -> Result<Self::Output>;
}

fn selected<const N: usize>(
    parent: &Plan<N>,
    selection: impl Into<Selection<N>>,
    op: &'static str,
) -> Result<Plan<N>> {
    parent
        .select(selection.into(), false)
        .map_err(|e| e.during(op))
}

/// Carry only declarations established by the parent's index correspondence.
/// Reordering a principal submatrix can destroy either triangular declaration.
pub(crate) fn inherited(parent: Property, source: &Plan<2>, slice: &Plan<2>) -> Property {
    if parent == Property::GENERAL {
        return parent;
    }
    match slice.principal_order(&source.axes) {
        Some(true) => parent,
        Some(false) => {
            Property(parent.0 & !(Property::UPPER_TRIANGULAR.0 | Property::LOWER_TRIANGULAR.0))
        }
        None => Property::GENERAL,
    }
}

/// The storage is already borrowed exclusively by the child. Borrow just the
/// declarations and retain the mapping needed to check each enclosing matrix.
#[derive(Debug)]
pub(crate) struct MatrixParent<'a> {
    plan: Plan<2>,
    properties: &'a mut Property,
    member: Option<Box<crate::family::Declarations>>,
}
impl MatrixParent<'_> {
    pub(crate) fn reborrow(&mut self) -> MatrixParent<'_> {
        MatrixParent {
            plan: self.plan.clone(),
            properties: self.properties,
            member: self.member.clone(),
        }
    }
}

/// Visit only the edited slice and its transpose partners, after the entire
/// update has committed. A failed operation never reaches this point.
pub(crate) fn refresh_parents<D: Domain, T: DType, const N: usize>(
    view: &mut ViewMut<'_, D, T, N>,
) {
    if view
        .matrix_parents
        .iter()
        .all(|p| *p.properties == Property::GENERAL && p.member.is_none())
    {
        return;
    }
    let count = crate::index::length(&view.plan.axes).expect("checked slice size");
    for offset in 0..count {
        refresh_enclosing_entry(view, offset);
    }
}

fn refresh_enclosing_entry<D: Domain, T: DType, const N: usize>(
    view: &mut ViewMut<'_, D, T, N>,
    offset: usize,
) {
    let mapped = view.plan.enclosing_offsets(offset);
    for (parent, k) in view.matrix_parents.iter_mut().rev().zip(mapped) {
        refresh_entry(view.storage, &parent.plan, parent.properties, k);
        if let Some(d) = &parent.member {
            d.set(0, *parent.properties);
            d.refresh_parents(view.storage);
        }
    }
}

/// The row order defines triangularity. Resolve the transpose partner by identity.
fn refresh_entry<D: Domain, T: DType>(
    storage: &crate::Storage<D, T>,
    plan: &Plan<2>,
    properties: &mut Property,
    k: usize,
) {
    if *properties == Property::GENERAL {
        return;
    }
    let [row, col] = &plan.axes;
    let n = row.len;
    let (i, c) = (k / n, k % n);
    let (j, paired_col) = match (row.describe().1, col.describe().1) {
        (Some(r), Some(s)) => (
            row.position(&s[c]).expect("validated row correspondence"),
            col.position(&r[i])
                .expect("validated column correspondence"),
        ),
        _ => (c, i),
    };
    let x = storage.get(plan.resolve(k));
    let y = storage.get(plan.resolve(j * n + paired_col));
    properties.retain_at(i, j, x, y);
}

/// Only the edited entry and its transpose partner can disprove an existing
/// declaration. Apply that test to each containing matrix after a successful write.
pub(crate) fn write_matrix_component<D: Domain, T: DType>(
    view: &mut ViewMut<'_, D, T, 2>,
    properties: &mut Property,
    address: impl crate::Address<2>,
    value: crate::Scalar<D, T>,
) -> Result<()> {
    let offset = view.replace_component(address, value)?;
    refresh_entry(view.storage, &view.plan, properties, offset);
    refresh_enclosing_entry(view, offset);
    Ok(())
}

impl<'a, D: Domain, T: DType, B: TensorSource<D, T, 2>> SliceAccess<Read, 2>
    for &'a Matrix<D, T, B>
{
    type Output = Matrix<D, T, View<'a, D, T, 2>>;
    fn borrow_slice(self, selection: impl Into<Selection<2>>, _: Read) -> Result<Self::Output> {
        let v = self.as_tensor();
        let plan = selected(&v.plan, selection, "borrow_slice")?;
        let properties = inherited(self.properties, &v.plan, &plan);
        Ok(Matrix::wrap(View::from_parts(v.storage, plan), properties))
    }
}
impl<'a, D: Domain, T: DType, B: Writable<D, T, 2>> SliceAccess<Write, 2>
    for &'a mut Matrix<D, T, B>
{
    type Output = Matrix<D, T, ViewMut<'a, D, T, 2>>;
    fn borrow_slice(self, selection: impl Into<Selection<2>>, _: Write) -> Result<Self::Output> {
        let mut v = self.data.writable();
        let plan = selected(&v.plan, selection, "borrow_slice")?;
        let properties = inherited(self.properties, &v.plan, &plan);
        // Retain intermediate mappings even through a general block of a declared owner.
        if self.properties != Property::GENERAL
            || self.member.is_some()
            || !v.matrix_parents.is_empty()
        {
            v.matrix_parents.push(MatrixParent {
                plan: v.plan,
                properties: &mut self.properties,
                member: self.member.clone(),
            });
        }
        v.plan = plan;
        Ok(Matrix::wrap(v, properties))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>, S: Independent<Matrix<D, T, B>>>
    Calculation<Matrix<D, T, B>, S>
{
    /// Extract a matrix with independent values and all proven inherited declarations.
    pub fn extract_slice(self, selection: impl Into<Selection<2>>) -> Result<Output<Matrix<D, T>>> {
        let _placement = self.enter("extract_slice")?;
        let m = self.slot.get();
        let v = m.as_tensor();
        let plan = selected(&v.plan, selection, "extract_slice")?;
        let properties = inherited(m.properties, &v.plan, &plan);
        let data = View::from_parts(v.storage, plan)
            .structural("extract_slice")?
            .finish();
        Ok(Output::ready(Matrix::wrap(data, properties)))
    }
}
impl<'a, D: Domain, T: DType, B: TensorSource<D, T, 1>> SliceAccess<Read, 1>
    for &'a Vector<D, T, B>
{
    type Output = Vector<D, T, View<'a, D, T, 1>>;
    fn borrow_slice(self, selection: impl Into<Selection<1>>, _: Read) -> Result<Self::Output> {
        let mut v = self.as_tensor();
        v.plan = selected(&v.plan, selection, "borrow_slice")?;
        Ok(Vector::wrap(v))
    }
}
impl<'a, D: Domain, T: DType, B: Writable<D, T, 1>> SliceAccess<Write, 1>
    for &'a mut Vector<D, T, B>
{
    type Output = Vector<D, T, ViewMut<'a, D, T, 1>>;
    fn borrow_slice(self, selection: impl Into<Selection<1>>, _: Write) -> Result<Self::Output> {
        let mut v = self.data.writable();
        v.plan = selected(&v.plan, selection, "borrow_slice")?;
        Ok(Vector::wrap(v))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>, S: Independent<Vector<D, T, B>>>
    Calculation<Vector<D, T, B>, S>
{
    /// Retain the selected components in an independent vector.
    pub fn extract_slice(self, selection: impl Into<Selection<1>>) -> Result<Output<Vector<D, T>>> {
        let _placement = self.enter("extract_slice")?;
        let mut v = self.slot.get().as_tensor();
        v.plan = selected(&v.plan, selection, "extract_slice")?;
        Ok(Output::ready(Vector::wrap(
            v.structural("extract_slice")?.finish(),
        )))
    }
}

impl<'a, M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>> SliceAccess<Read, N>
    for &'a Family<M, N, B>
{
    type Output = Family<M, N, View<'a, M::D, M::T, N>>;
    fn borrow_slice(self, selection: impl Into<Selection<N>>, _: Read) -> Result<Self::Output> {
        let mut v = self.as_tensor();
        let s = selection.into();
        let d = self.declarations.slice(&v.plan, s.clone())?;
        v.plan = selected(&v.plan, s, "borrow_slice")?;
        Ok(Family::with_declarations(v, d))
    }
}
impl<'a, M: MemberType, const N: usize, B: Writable<M::D, M::T, N>> SliceAccess<Write, N>
    for &'a mut Family<M, N, B>
{
    type Output = Family<M, N, ViewMut<'a, M::D, M::T, N>>;
    fn borrow_slice(self, selection: impl Into<Selection<N>>, _: Write) -> Result<Self::Output> {
        let mut v = self.data.writable();
        let s = selection.into();
        let d = self.declarations.slice(&v.plan, s.clone())?;
        v.plan = selected(&v.plan, s, "borrow_slice")?;
        Ok(Family::with_declarations(v, d))
    }
}
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>, S: Independent<Family<M, N, B>>>
    Calculation<Family<M, N, B>, S>
{
    /// Extract an independent family. The selection addresses both membership and member axes.
    pub fn extract_slice(self, selection: impl Into<Selection<N>>) -> Result<Output<Family<M, N>>> {
        let _placement = self.enter("extract_slice")?;
        let mut v = self.slot.get().as_tensor();
        let s = selection.into();
        let d = self.slot.get().declarations.slice(&v.plan, s.clone())?;
        v.plan = selected(&v.plan, s, "extract_slice")?;
        Ok(Output::ready(Family::with_declarations(
            v.structural("extract_slice")?.finish(),
            d.independent(),
        )))
    }
}

// Reuse the tensor's checked alignment, conflict policy and atomic commit when
// a typed object supplies replacement values, including noncontiguous views.
impl<D: Domain, T: DType, const N: usize, B: TensorSource<D, T, 1>> Assignment<D, T, N>
    for Vector<D, T, B>
{
    fn apply(
        &self,
        dest: ViewMut<'_, D, T, N>,
        selection: Selection<N>,
        conflict: Conflict,
    ) -> Result<()> {
        self.as_tensor().apply(dest, selection, conflict)
    }
}
impl<D: Domain, T: DType, const N: usize, B: TensorSource<D, T, 2>> Assignment<D, T, N>
    for Matrix<D, T, B>
{
    fn apply(
        &self,
        dest: ViewMut<'_, D, T, N>,
        selection: Selection<N>,
        conflict: Conflict,
    ) -> Result<()> {
        self.as_tensor().apply(dest, selection, conflict)
    }
}
impl<M: MemberType, const K: usize, const N: usize, B: TensorSource<M::D, M::T, K>>
    Assignment<M::D, M::T, N> for Family<M, K, B>
{
    fn apply(
        &self,
        dest: ViewMut<'_, M::D, M::T, N>,
        selection: Selection<N>,
        conflict: Conflict,
    ) -> Result<()> {
        self.as_tensor().apply(dest, selection, conflict)
    }
}

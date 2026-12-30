//! Reversible vertex-by-edge matrices. Endpoint order, identity and attributes
//! travel with the matrices, including occurrences that cancel numerically.
use crate::{
    DType, Directed, Endpoint, Exceptions, Fidelity, Graph, GraphRecords, I64, Incidence,
    Interpretation, Matrix, Property, Real, Result, Scalar, Storage, Tensor, U8, U64,
    destination::Output,
    dtype::Op,
    graph::{Arity, Direction, GraphForm, GraphInput, constraint},
    index::length,
    runtime::run,
    storage::buffer,
};
use std::{collections::BTreeMap, marker::PhantomData};

#[derive(Clone, Copy, Debug)]
enum Contribution {
    Membership,
    Count,
    Signed,
    Only(Endpoint),
}
/// The entry rule and its associated numerical type.
#[derive(Clone, Copy, Debug)]
pub struct IncidenceForm<T: DType>(Contribution, PhantomData<T>);

impl Incidence {
    /// One when the vertex occurs on the edge, even for repeated attachments.
    pub const MEMBERSHIP: IncidenceForm<U8> = IncidenceForm(Contribution::Membership, PhantomData);
    /// Count every endpoint, including both ends of a loop.
    pub const COUNTS: IncidenceForm<U64> = IncidenceForm(Contribution::Count, PhantomData);
    /// Number of heads minus number of tails. Reject unoriented endpoints.
    pub const SIGNED: IncidenceForm<I64> = IncidenceForm(Contribution::Signed, PhantomData);
}
/// Separate counts of directed tail and head occurrences.
pub struct Endpoints;
/// A numerical incidence matrix and the records needed to reverse its aggregation.
#[derive(Debug)]
pub struct IncidenceMatrix<D: Direction, A: Arity, T: DType> {
    /// Rows identify vertices and columns identify edges.
    pub matrix: Matrix<Real, T>,
    /// Complete occurrence identities, roles, ordering and attributes.
    pub records: GraphRecords,
    rule: Contribution,
    kind: PhantomData<(D, A)>,
}
/// Both matrices retain isolated vertex rows and distinguish parallel edge columns.
#[derive(Debug)]
pub struct EndpointMatrices<A: Arity> {
    /// Number of tail occurrences by vertex and edge.
    pub tail: Matrix<Real, U64>,
    /// Number of head occurrences by vertex and edge.
    pub head: Matrix<Real, U64>,
    /// Complete occurrence identities, roles, ordering and attributes.
    pub records: GraphRecords,
    kind: PhantomData<A>,
}

type Entries<T> = BTreeMap<usize, Scalar<Real, T>>;

// Use one rule for both directions. Zero after cancellation consumes no entry.
fn entries<T: DType>(r: &GraphRecords, rule: Contribution) -> Result<Entries<T>> {
    let mut values = Entries::new();
    for i in &r.incidences {
        if let Contribution::Only(role) = rule
            && role != i.role
        {
            continue;
        }
        let v = r.vertices.position(&i.vertex)?;
        let e = r.edges.position(&i.edge)?;
        let p = v * r.edges.members().len() + e;
        let value = values.entry(p).or_insert_with(Scalar::zero);
        *value = match (rule, i.role) {
            (Contribution::Membership, _) => Scalar::one(),
            (Contribution::Signed, Endpoint::Undirected) => {
                return Err(constraint("signed incidence requires oriented endpoints"));
            }
            (Contribution::Signed, Endpoint::Tail) => value.binary(Op::Subtract, Scalar::one())?,
            _ => value.binary(Op::Add, Scalar::one())?,
        };
    }
    values.retain(|_, x| *x != Scalar::zero());
    Ok(values)
}
fn encode<T: DType>(r: &GraphRecords, rule: Contribution) -> Result<Matrix<Real, T>> {
    let axes = [r.vertices.axis()?, r.edges.axis()?];
    let n = length(&axes)?;
    let values = entries(r, rule)?;
    let mut items = buffer(values.len())?;
    items.extend(values.into_iter().map(|(i, x)| (i + 1, x)));
    let storage = Storage::build(n, Exceptions(Scalar::zero(), items).into())?;
    Ok(Matrix::wrap(
        Tensor {
            axes,
            storage,
            lineage: None,
        },
        Property::GENERAL,
    ))
}
fn verify<T: DType>(r: &GraphRecords, m: &Matrix<Real, T>, rule: Contribution) -> Result<()> {
    let [rows, cols] = &m.data.axes;
    let vr = rows.pair(&r.vertices.axis()?)?;
    let ec = cols.pair(&r.edges.axis()?)?;
    let mut expected = entries(r, rule)?;
    m.data.storage.nonzero(|i, x| {
        let (row, col) = (i / cols.len, i % cols.len);
        let v = vr.as_ref().map_or(row, |positions| positions[row]);
        let e = ec.as_ref().map_or(col, |positions| positions[col]);
        if expected.remove(&(v * cols.len + e)) != Some(x) {
            return Err(constraint("matrix disagrees with recorded endpoints"));
        }
        Ok(())
    })?;
    if !expected.is_empty() {
        return Err(constraint("missing incidence matrix contribution"));
    }
    Ok(())
}
impl<D: Direction, A: Arity, T: DType> GraphForm<D, A, Fidelity> for IncidenceForm<T> {
    type Value = IncidenceMatrix<D, A, T>;
    fn encode(self, g: &Graph<D, A>, _: Fidelity) -> Result<Output<Self::Value>> {
        let r = g.records();
        run(
            "represent",
            Some(g.id.observe()),
            T::NAME,
            r.incidences.len(),
            || {
                Ok(Output::ready(IncidenceMatrix {
                    matrix: encode(r, self.0)?,
                    records: r.duplicate()?,
                    rule: self.0,
                    kind: PhantomData,
                }))
            },
        )
    }
}
impl<D: Direction, A: Arity, T: DType> GraphInput<D, A> for IncidenceMatrix<D, A, T> {
    fn records(self, interpretation: Interpretation) -> Result<GraphRecords> {
        if interpretation != Interpretation::INCIDENCE {
            return Err(constraint("expected incidence matrix"));
        }
        verify(&self.records, &self.matrix, self.rule)?;
        Ok(self.records)
    }
}
impl<A: Arity> GraphForm<Directed, A, Fidelity> for Endpoints {
    type Value = EndpointMatrices<A>;
    fn encode(self, g: &Graph<Directed, A>, _: Fidelity) -> Result<Output<Self::Value>> {
        let r = g.records();
        run(
            "represent",
            Some(g.id.observe()),
            U64::NAME,
            r.incidences.len(),
            || {
                Ok(Output::ready(EndpointMatrices {
                    tail: encode(r, Contribution::Only(Endpoint::Tail))?,
                    head: encode(r, Contribution::Only(Endpoint::Head))?,
                    records: r.duplicate()?,
                    kind: PhantomData,
                }))
            },
        )
    }
}
impl<A: Arity> GraphInput<Directed, A> for EndpointMatrices<A> {
    fn records(self, interpretation: Interpretation) -> Result<GraphRecords> {
        if interpretation != Interpretation::ENDPOINTS {
            return Err(constraint("expected paired endpoint matrices"));
        }
        verify(
            &self.records,
            &self.tail,
            Contribution::Only(Endpoint::Tail),
        )?;
        verify(
            &self.records,
            &self.head,
            Contribution::Only(Endpoint::Head),
        )?;
        Ok(self.records)
    }
}

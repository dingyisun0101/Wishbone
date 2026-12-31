//! Explicitly lossy binary graph projections. The occurrence representation stays reversible.
use crate::{
    Access, AttributeAccess, AttributeKey, Binary, Category, DType, Directed, Domain, Endpoint,
    Entity, Error, Exceptions, Graph, GraphRecords, Incidence, IndexSet, Interpretation, Matrix,
    Property, Real, Reason, Reduction, Result, Scalar, Storage, Tensor, U8, U64, Undirected,
    destination::Output,
    dtype::Op,
    graph::{Direction, GraphForm, GraphInput, constraint},
    index::length,
    runtime::run,
    storage::buffer,
};
use std::collections::{BTreeMap, BTreeSet};

/// Matrix orientation. The vertex order on both axes follows the graph's vertex set.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjacencyAxes {
    /// Entry (u,v) represents u → v.
    SOURCE_ROWS,
    /// Entry (u,v) represents v → u.
    DESTINATION_ROWS,
}
/// Contributions from a loop to one diagonal entry. Presence is always a single indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopCount {
    /// Count the loop as one edge.
    ONCE,
    /// Count both endpoints.
    TWICE,
}
/// How to assign edge identities when a count matrix contains none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdgeIds {
    /// Create a separate set with consecutive one-based keys.
    FRESH,
    /// Assign existing edge identities in source order, then destination order.
    Ordered(IndexSet),
}
/// Information omitted by an adjacency matrix. Each actual loss requires permission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Loss {
    /// Original edge and occurrence identities, including endpoint order.
    Identities,
    /// The number of parallel edges for a pair.
    Multiplicity,
    /// Individual weights combined or indistinguishable from absent edges.
    Weights,
    /// At least one occupied pair is indistinguishable from an absent pair.
    Connectivity,
    /// Additional numerical attributes omitted by this projection.
    Attributes,
}
/// Orientation, loop convention and a closed set of permitted losses.
#[derive(Debug, Clone)]
pub struct Projection {
    orientation: AdjacencyAxes,
    loops: LoopCount,
    permitted: BTreeSet<Loss>,
}
impl Projection {
    /// Undirected non-loop edges contribute once to each symmetric entry.
    pub fn new(
        orientation: AdjacencyAxes,
        loops: LoopCount,
        permitted: impl IntoIterator<Item = Loss>,
    ) -> Self {
        Self {
            orientation,
            loops,
            permitted: permitted.into_iter().collect(),
        }
    }
}
/// An independent projected matrix. Only the losses that actually occurred are reported.
#[derive(Debug)]
pub struct ProjectedMatrix<D: Domain, T: DType> {
    /// Typed matrix indexed by the original vertices, including isolated ones.
    pub matrix: Matrix<D, T>,
    /// Axis interpretation.
    pub orientation: AdjacencyAxes,
    /// Diagonal convention.
    pub loops: LoopCount,
    /// Information lost in this projection.
    pub losses: BTreeSet<Loss>,
}
/// Available adjacency entry meanings.
pub struct Adjacency;
/// Typed request for one value per pair of vertices.
pub struct Entries<'a, D: Domain, T: DType>(Meaning<'a, D, T>);
enum Meaning<'a, D: Domain, T: DType> {
    Presence,
    Multiplicity,
    Weight(AttributeKey<'a, D, T, 1>, Reduction),
}
impl Adjacency {
    /// A real U8 indicator for each connected pair.
    pub const PRESENCE: Entries<'static, Real, U8> = Entries(Meaning::Presence);
    /// A real U64 count for each pair.
    pub const MULTIPLICITY: Entries<'static, Real, U64> = Entries(Meaning::Multiplicity);
    /// Reduce one scalar edge attribute in edge order, retaining its domain and dtype.
    pub fn weight<D: Domain, T: DType>(
        key: AttributeKey<'_, D, T, 1>,
        reduction: Reduction,
    ) -> Entries<'_, D, T> {
        Entries(Meaning::Weight(key, reduction))
    }
}
// Hyperedges require an explicit pairing rule. Mixed graphs need an additional
// direction convention. Neither is silently projected by this binary implementation.
trait BinaryDirection: Direction {
    const MIRROR: bool;
}
impl BinaryDirection for Directed {
    const MIRROR: bool = false;
}
impl BinaryDirection for Undirected {
    const MIRROR: bool = true;
}

impl<G: BinaryDirection, D: Domain, T: DType> GraphForm<G, Binary, Projection>
    for Entries<'_, D, T>
{
    type Value = ProjectedMatrix<D, T>;
    fn encode(self, graph: &Graph<G, Binary>, policy: Projection) -> Result<Output<Self::Value>> {
        let records = graph.records();
        let count = records.edges.members().len();
        run(
            "represent",
            Some(graph.id.observe()),
            T::NAME,
            count,
            || {
                let axis = records.vertices.axis()?;
                let width = axis.len;
                let axes = [axis.clone(), axis];
                let size = length(&axes)?;
                let mut losses = BTreeSet::new();
                if count > 0 {
                    losses.insert(Loss::Identities);
                }
                let weights = if let Meaning::Weight(key, reduction) = self.0 {
                    if D::COUNT != 1 && matches!(reduction, Reduction::MAXIMUM | Reduction::MINIMUM)
                    {
                        return Err(Error::new(
                            "represent",
                            Category::Unsupported,
                            Reason::NoKernel,
                            "unordered weight domain",
                        ));
                    }
                    let view = graph.attribute(Entity::Edges, key, Access::READ)?;
                    let pairing = records.edges.axis()?.pair(&view.plan.axes[0])?;
                    Some((view, pairing))
                } else {
                    None
                };
                if graph.describe().count() > usize::from(weights.is_some()) {
                    losses.insert(Loss::Attributes);
                }
                // Incidences and attributes can both be out of edge order.
                let mut pairs = buffer(count)?;
                pairs.resize(count, [0usize; 2]);
                for i in &records.incidences {
                    let edge = records.edges.position(&i.edge)?;
                    let slot = match i.role {
                        Endpoint::Tail => 0,
                        Endpoint::Head => 1,
                        Endpoint::Undirected => i.position - 1,
                    };
                    pairs[edge][slot] = records.vertices.position(&i.vertex)?;
                }
                let mut cells = BTreeMap::new();
                for (k, [mut u, mut v]) in pairs.into_iter().enumerate() {
                    if policy.orientation == AdjacencyAxes::DESTINATION_ROWS {
                        std::mem::swap(&mut u, &mut v);
                    }
                    let value = weights
                        .as_ref()
                        .map_or_else(Scalar::one, |(view, pairing)| {
                            view.get(pairing.as_ref().map_or(k, |map| map[k]))
                        });
                    let mut contribute = |i: usize, j: usize, repeated_loop: bool| -> Result<()> {
                        let pos = i * width + j + 1;
                        let next = if let Some(&old) = cells.get(&pos) {
                            if !repeated_loop && !matches!(self.0, Meaning::Multiplicity) {
                                losses.insert(Loss::Multiplicity);
                                if weights.is_some() {
                                    losses.insert(Loss::Weights);
                                }
                            }
                            self.combine(old, value).map_err(|e| e.at(vec![k + 1]))?
                        } else {
                            value
                        };
                        cells.insert(pos, next);
                        Ok(())
                    };
                    contribute(u, v, false)?;
                    if u == v && policy.loops == LoopCount::TWICE {
                        contribute(u, v, true)?;
                    } else if u != v && G::MIRROR {
                        contribute(v, u, false)?;
                    }
                }
                if weights.is_some() && cells.values().any(|v| *v == Scalar::zero()) {
                    losses.extend([Loss::Connectivity, Loss::Weights]);
                }
                if let Some(missing) = losses.difference(&policy.permitted).next() {
                    return Err(Error::new(
                        "represent",
                        Category::InformationLoss,
                        Reason::Mismatch,
                        format!("unapproved loss of {missing:?}"),
                    ));
                }
                let mut entries = buffer(cells.len())?;
                entries.extend(cells);
                let storage = Storage::build(size, Exceptions(Scalar::zero(), entries).into())?;
                let matrix = Matrix::wrap(
                    Tensor {
                        lineage: None,
                        axes,
                        storage,
                    },
                    Property::GENERAL,
                );
                Ok(Output::ready(ProjectedMatrix {
                    matrix,
                    orientation: policy.orientation,
                    loops: policy.loops,
                    losses,
                }))
            },
        )
    }
}
impl<D: Domain, T: DType> Entries<'_, D, T> {
    fn combine(&self, x: Scalar<D, T>, y: Scalar<D, T>) -> Result<Scalar<D, T>> {
        match self.0 {
            Meaning::Presence => Ok(Scalar::one()),
            Meaning::Multiplicity | Meaning::Weight(_, Reduction::SUM) => x.binary(Op::Add, y),
            Meaning::Weight(_, Reduction::PRODUCT) => x.binary(Op::Multiply, y),
            Meaning::Weight(_, Reduction::MINIMUM) => {
                Ok(if x.compare(&y)?.is_gt() { y } else { x })
            }
            Meaning::Weight(_, Reduction::MAXIMUM) => {
                Ok(if x.compare(&y)?.is_lt() { y } else { x })
            }
        }
    }
}

impl<G: BinaryDirection> GraphInput<G, Binary> for &Matrix<Real, U64> {
    fn records(self, interpretation: Interpretation) -> Result<GraphRecords> {
        let Interpretation::MULTIPLICITY(orientation, loops, ids) = interpretation else {
            return Err(constraint("expected a multiplicity interpretation"));
        };
        self.data.observed("graph.new", || {
            let [rows, columns] = &self.data.axes;
            let (source, target) = match orientation {
                AdjacencyAxes::SOURCE_ROWS => (rows, columns),
                AdjacencyAxes::DESTINATION_ROWS => (columns, rows),
            };
            let set = source
                .set_id()
                .ok_or_else(|| constraint("multiplicity axes require vertex identities"))?;
            let destination = target.pair(source)?;
            let members = source.describe().1.expect("labelled axis");
            let vertices = IndexSet::with_id(set, members.iter().map(|i| i.describe().1.clone()))?;
            // Both positions below are expressed in the source axis's member order.
            let mut counts = BTreeMap::new();
            self.data.storage.nonzero(|i, x| {
                let (row, col) = (i / columns.len, i % columns.len);
                let (u, v) = match orientation {
                    AdjacencyAxes::SOURCE_ROWS => (row, col),
                    AdjacencyAxes::DESTINATION_ROWS => (col, row),
                };
                let v = destination.as_ref().map_or(v, |map| map[v]);
                let mut count = x.bits().next().expect("one real component");
                if u == v && loops == LoopCount::TWICE {
                    if count % 2 != 0 {
                        return Err(constraint("a twice-counted loop requires an even count")
                            .at(vec![row + 1, col + 1]));
                    }
                    count /= 2;
                }
                counts.insert(
                    (u, v),
                    usize::try_from(count).map_err(|_| Error::capacity("graph.new"))?,
                );
                Ok(())
            })?;
            if G::MIRROR {
                for (&(u, v), n) in &counts {
                    if counts.get(&(v, u)) != Some(n) {
                        return Err(constraint(
                            "undirected multiplicities must be symmetric by vertex identity",
                        ));
                    }
                }
                counts.retain(|(u, v), _| u <= v);
            }
            let count = counts
                .values()
                .try_fold(0usize, |sum, n| sum.checked_add(*n))
                .ok_or_else(|| Error::capacity("graph.new"))?;
            if let EdgeIds::Ordered(set) = &ids
                && (set.members().len() != count || set.id == vertices.id)
            {
                return Err(constraint(
                    "provide exactly one distinct edge identity per occurrence of an edge",
                ));
            }
            let size = count
                .checked_mul(2)
                .ok_or_else(|| Error::capacity("graph.new"))?;
            let mut incidences = buffer(size)?;
            let ids_for = |n: usize| {
                IndexSet::new(1..=i64::try_from(n).map_err(|_| Error::capacity("graph.new"))?)
            };
            let edges = match ids {
                EdgeIds::FRESH => ids_for(count)?,
                EdgeIds::Ordered(set) => set,
            };
            let occurrences = ids_for(size)?;
            let roles = if G::MIRROR {
                [Endpoint::Undirected; 2]
            } else {
                [Endpoint::Tail, Endpoint::Head]
            };
            for ((u, v), n) in counts {
                for _ in 0..n {
                    for (k, p) in [u, v].into_iter().enumerate() {
                        let i = incidences.len();
                        incidences.push(Incidence {
                            index: occurrences.members()[i].clone(),
                            vertex: members[p].clone(),
                            edge: edges.members()[i / 2].clone(),
                            role: roles[k],
                            position: k + 1,
                        });
                    }
                }
            }
            Ok(GraphRecords::new(vertices, edges, incidences))
        })
    }
}

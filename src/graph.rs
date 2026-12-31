//! Indexed graph records and reversible sparse occurrence tensors.
mod endpoints;
mod lookup;
use crate::{
    Calculation, Category, DType, Domain, Error, Exceptions, Index, IndexSet, Real, Reason, Result,
    Scalar, Tensor, TensorSource, U8, View, ViewMut,
    destination::{Independent, Output},
    index::{length, problem},
    runtime::Owner,
    runtime::run,
    selection::Plan,
    storage::buffer,
    view::{Read, Write},
};
pub use endpoints::{EndpointMap, EndpointOrder};
use lookup::Lookup;
use std::{
    any::{Any, type_name},
    collections::{BTreeMap, HashSet},
    marker::PhantomData,
};

/// Allowed directedness for each individual edge.
pub trait Direction: Copy + std::fmt::Debug {
    /// True if this declaration permits the specified edge kind.
    fn allows(directed: bool) -> bool;
}
/// Only directed edges.
#[derive(Debug, Clone, Copy)]
pub struct Directed;
/// Only undirected edges.
#[derive(Debug, Clone, Copy)]
pub struct Undirected;
/// Both kinds of edges can occur.
#[derive(Debug, Clone, Copy)]
pub struct Mixed;
impl Direction for Directed {
    fn allows(d: bool) -> bool {
        d
    }
}
impl Direction for Undirected {
    fn allows(d: bool) -> bool {
        !d
    }
}
impl Direction for Mixed {
    fn allows(_: bool) -> bool {
        true
    }
}
/// Permitted number of endpoint occurrences per edge.
pub trait Arity: Copy + std::fmt::Debug {
    /// Whether exactly two endpoints are required.
    const BINARY: bool;
}
/// Exactly two endpoint occurrences per edge.
#[derive(Debug, Clone, Copy)]
pub struct Binary;
/// Variable endpoint counts, including repeated vertices.
#[derive(Debug, Clone, Copy)]
pub struct Hyper;
impl Arity for Binary {
    const BINARY: bool = true;
}
impl Arity for Hyper {
    const BINARY: bool = false;
}

/// Incidence orientation within an edge.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Endpoint {
    /// Source of a directed edge.
    Tail,
    /// Target of a directed edge.
    Head,
    /// No direction.
    Undirected,
}
/// Ordered endpoints. A triple of edge, tail and head indices is a directed binary edge.
#[derive(Debug, Clone)]
pub struct Edge {
    /// Identity independent of connectivity.
    pub index: Index,
    /// Every occurrence, even if a vertex repeats.
    pub endpoints: Vec<(Index, Endpoint)>,
}
impl From<(Index, Index, Index)> for Edge {
    fn from((index, tail, head): (Index, Index, Index)) -> Self {
        Self {
            index,
            endpoints: vec![(tail, Endpoint::Tail), (head, Endpoint::Head)],
        }
    }
}
/// One occurrence of a vertex on an edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Incidence {
    /// Independent incidence identity.
    pub index: Index,
    /// Participating vertex.
    pub vertex: Index,
    /// Participating edge.
    pub edge: Index,
    /// Endpoint orientation.
    pub role: Endpoint,
    /// One-based endpoint position on this edge.
    pub position: usize,
}
/// Select incidences by role.
pub struct RoleFilter(Option<Endpoint>);
impl RoleFilter {
    /// All endpoint roles.
    pub const ALL: Self = Self(None);
    /// Only the specified endpoint role.
    pub fn role(role: Endpoint) -> Self {
        Self(Some(role))
    }
}
/// Direction of a traversal on binary edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Traversal {
    /// From tail to head.
    OUTGOING,
    /// From head to tail.
    INCOMING,
    /// Either direction, including undirected edges.
    EITHER,
}
/// Entity set addressed by a numerical attribute.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Entity {
    /// Vertices.
    Vertices,
    /// Edges.
    Edges,
    /// Endpoint occurrences.
    Incidences,
}
/// A reusable typed name, independent of the graph and access permission.
#[derive(Debug, Clone, Copy)]
pub struct AttributeKey<'a, D: Domain, T: DType, const N: usize> {
    name: &'a str,
    marker: PhantomData<(D, T)>,
}
impl<'a, D: Domain, T: DType, const N: usize> AttributeKey<'a, D, T, N> {
    /// Validate a name and an order that includes the entity axis.
    pub fn new(name: &'a str) -> Result<Self> {
        crate::Runtime::current()?;
        if name.is_empty() || N == 0 {
            return Err(problem(Reason::Missing, "attribute name or entity axis"));
        }
        Ok(Self {
            name,
            marker: PhantomData,
        })
    }
}

/// Erasure stays at the heterogeneous attribute dictionary. Entry arithmetic remains typed.
pub(crate) trait Attribute: Any + Send + Sync + std::fmt::Debug + crate::Capture {
    fn duplicate(&self) -> Result<Box<dyn Attribute>>;
    fn validate(&self, set: &IndexSet) -> Result<()>;
    fn component_type(&self) -> (usize, &str, usize);
    fn kind(&self) -> String {
        let (parts, dtype, order) = self.component_type();
        let domain = if parts == 1 { "Real" } else { "Complex" };
        format!("Tensor<{domain}, {dtype}, {order}>")
    }
}
impl<D: Domain, T: DType, const N: usize> Attribute for Tensor<D, T, N> {
    fn duplicate(&self) -> Result<Box<dyn Attribute>> {
        Ok(Box::new(self.duplicate()?))
    }
    fn validate(&self, set: &IndexSet) -> Result<()> {
        set.axis()?.pair(&self.axes[0])?;
        Ok(())
    }
    fn component_type(&self) -> (usize, &str, usize) {
        (D::COUNT, T::NAME, N)
    }
}
type Attributes = BTreeMap<(Entity, String), Box<dyn Attribute>>;
fn duplicate(attributes: &Attributes) -> Result<Attributes> {
    attributes
        .iter()
        .map(|(key, value)| Ok((key.clone(), value.duplicate()?)))
        .collect()
}
pub(crate) fn constraint(reason: &'static str) -> Error {
    Error::new("graph", Category::Constraint, Reason::Mismatch, reason)
}
fn wrong_kind<X>(actual: &str) -> Error {
    Error::new(
        "attribute",
        Category::Type,
        Reason::Mismatch,
        format!("requested {}, stored {actual}", type_name::<X>()),
    )
}

fn validate_roles<D: Direction, A: Arity>([tail, head, plain]: [usize; 3]) -> Result<()> {
    let n = tail + head + plain;
    if n == 0
        || !D::allows(plain == 0)
        || plain != 0 && plain != n
        || plain == 0 && (tail == 0 || head == 0)
        || A::BINARY && n != 2
    {
        return Err(constraint(
            "edge kind, roles or endpoint count incompatible with graph",
        ));
    }
    Ok(())
}

/// Complete logical records, including isolated vertices and attributes.
#[derive(Debug)]
pub struct GraphRecords {
    /// Complete vertex identities.
    pub vertices: IndexSet,
    /// Complete edge identities.
    pub edges: IndexSet,
    /// Distinct endpoint occurrences.
    pub incidences: Vec<Incidence>,
    pub(crate) attributes: Attributes,
    pub(crate) occurrence_set: crate::ObjectId,
}
impl GraphRecords {
    /// Assemble existing records. The graph constructor checks directionality and arity.
    pub fn new(vertices: IndexSet, edges: IndexSet, incidences: Vec<Incidence>) -> Self {
        let occurrence_set = incidences
            .first()
            .map_or_else(crate::ObjectId::fresh, |i| i.index.describe().0);
        Self {
            vertices,
            edges,
            incidences,
            attributes: BTreeMap::new(),
            occurrence_set,
        }
    }
    pub(crate) fn duplicate(&self) -> Result<Self> {
        Ok(Self {
            vertices: self.vertices.clone(),
            edges: self.edges.clone(),
            incidences: self.incidences.clone(),
            occurrence_set: self.occurrence_set,
            attributes: duplicate(&self.attributes)?,
        })
    }
    /// Obtain an entity set to construct aligned attribute axes, including for empty graphs.
    pub fn set(&self, entity: Entity) -> Result<IndexSet> {
        match entity {
            Entity::Vertices => Ok(self.vertices.clone()),
            Entity::Edges => Ok(self.edges.clone()),
            Entity::Incidences if self.incidences.is_empty() => {
                IndexSet::with_id(self.occurrence_set, std::iter::empty::<crate::Key>())
            }
            Entity::Incidences => {
                IndexSet::existing(self.incidences.iter().map(|i| i.index.clone()).collect())
            }
        }
    }
    /// Append one edge and assign a distinct incidence to each endpoint in order.
    /// During `Graph::edit`, replace affected attributes in the same change.
    pub fn insert_edge(&mut self, edge: impl Into<Edge>) -> Result<()> {
        let Edge { index, endpoints } = edge.into();
        if endpoints.is_empty() {
            return Err(constraint("an edge needs endpoints"));
        }
        for (vertex, _) in &endpoints {
            self.vertices.position(vertex)?;
        }
        let mut ids = self.edges.members().to_vec();
        ids.push(index.clone());
        let edges = IndexSet::existing(ids)?;
        let set = self.set(Entity::Incidences)?;
        let used: HashSet<_> = set
            .members()
            .iter()
            .filter_map(|i| match i.describe().1 {
                crate::Key::Integer(n) => Some(*n),
                _ => None,
            })
            .collect();
        let fresh = IndexSet::with_id(
            set.id,
            (0..=i64::MAX)
                .filter(|n| !used.contains(n))
                .take(endpoints.len()),
        )?;
        if fresh.members().len() != endpoints.len() {
            return Err(Error::capacity("insert_edge"));
        }
        self.incidences
            .try_reserve(endpoints.len())
            .map_err(|_| Error::capacity("insert_edge"))?;
        for (k, (vertex, role)) in endpoints.into_iter().enumerate() {
            self.incidences.push(Incidence {
                index: fresh.members()[k].clone(),
                vertex,
                edge: index.clone(),
                role,
                position: k + 1,
            });
        }
        self.occurrence_set = set.id;
        self.edges = edges;
        Ok(())
    }
    /// Attach or replace an attribute. Its leading axis must cover the specified entity set.
    pub fn set_attribute<D: Domain, T: DType, const N: usize>(
        &mut self,
        entity: Entity,
        key: AttributeKey<'_, D, T, N>,
        values: Tensor<D, T, N>,
    ) -> Result<()> {
        let name = (entity, key.name.to_owned());
        if let Some(old) = self.attributes.get(&name)
            && old.component_type() != (D::COUNT, T::NAME, N)
        {
            return Err(wrong_kind::<Tensor<D, T, N>>(&old.kind()));
        }
        values.validate(&self.set(entity)?)?;
        self.attributes.insert(name, Box::new(values));
        Ok(())
    }
    pub(crate) fn validate<D: Direction, A: Arity>(&mut self) -> Result<()> {
        self.validate_with::<D, A>(|_, _, _| {})
    }
    fn validate_with<D: Direction, A: Arity>(
        &mut self,
        mut visit: impl FnMut(usize, usize, usize),
    ) -> Result<()> {
        let occurrences = self.set(Entity::Incidences)?;
        if self.vertices.id == self.edges.id
            || occurrences.id == self.vertices.id
            || occurrences.id == self.edges.id
        {
            return Err(constraint(
                "vertex, edge and incidence sets must be distinct",
            ));
        }
        let mut counts = vec![[0usize; 3]; self.edges.members().len()];
        let mut positions = HashSet::new();
        for (i, incidence) in self.incidences.iter().enumerate() {
            let v = self.vertices.position(&incidence.vertex)?;
            let e = self.edges.position(&incidence.edge)?;
            if incidence.position == 0 || !positions.insert((e, incidence.position)) {
                return Err(constraint("duplicate or zero endpoint position"));
            }
            counts[e][incidence.role as usize] += 1;
            visit(i, v, e);
        }
        for (i, [tail, head, plain]) in counts.into_iter().enumerate() {
            let n = tail + head + plain;
            validate_roles::<D, A>([tail, head, plain])?;
            if !(1..=n).all(|p| positions.contains(&(i, p))) {
                return Err(constraint("nonconsecutive endpoint positions"));
            }
        }
        for ((entity, _), a) in &self.attributes {
            a.validate(&self.set(*entity)?)?
        }
        self.occurrence_set = occurrences.id;
        Ok(())
    }
}
pub use crate::adjacency::EdgeIds;

/// Vertex identities for an undirected pair relation.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VertexIds {
    /// Keep the labelled membership axis and its active identities.
    FROM_AXIS,
    /// Supply one identity per position on an unlabelled axis.
    ByPosition(IndexSet),
}
/// Reconstruction rule for complete records or a numerical representation.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Interpretation {
    /// Import pairs as binary edges, retaining isolated vertices.
    UNORDERED_PAIRS(VertexIds, EdgeIds),
    /// Existing incidences.
    RECORDS,
    /// Vertex by edge by occurrence tensor.
    OCCURRENCES,
    /// Vertex by edge matrix with endpoint records.
    INCIDENCE,
    /// Separate directed tail and head matrices.
    ENDPOINTS,
    /// Expand real U64 counts under the stated orientation, loop and edge identity rules.
    MULTIPLICITY(crate::AdjacencyAxes, crate::LoopCount, crate::EdgeIds),
}
/// General representation with independent incidence identities.
pub struct Occurrences;
/// Require a complete reversible representation.
pub struct Fidelity(());
impl Fidelity {
    /// Keep all identities, roles, positions and numerical attributes.
    pub const LOSSLESS: Self = Self(());
}
/// Sparse tensor with one unit entry per incidence and explicit endpoint metadata.
#[derive(Debug)]
pub struct Representation<D: Direction, A: Arity> {
    /// Logical axes are vertex, edge and individual incidence.
    pub tensor: Tensor<Real, U8, 3>,
    vertices: IndexSet,
    edges: IndexSet,
    incidences: IndexSet,
    roles: Vec<(Endpoint, usize)>,
    attributes: Attributes,
    kind: PhantomData<(D, A)>,
}
/// Complete recoverable sources for a typed graph.
pub trait GraphInput<D: Direction, A: Arity> {
    /// Decode the specified interpretation and reject inconsistent metadata.
    fn records(self, interpretation: Interpretation) -> Result<GraphRecords>;
}
impl<D: Direction, A: Arity> GraphInput<D, A> for GraphRecords {
    fn records(self, interpretation: Interpretation) -> Result<Self> {
        if interpretation != Interpretation::RECORDS {
            return Err(constraint("expected records"));
        }
        Ok(self)
    }
}
impl<D: Direction, A: Arity> GraphInput<D, A> for Representation<D, A> {
    fn records(self, interpretation: Interpretation) -> Result<GraphRecords> {
        if interpretation != Interpretation::OCCURRENCES {
            return Err(constraint("expected occurrence tensor"));
        }
        let axes = &self.tensor.axes;
        let maps = [
            axes[0].pair(&self.vertices.axis()?)?,
            axes[1].pair(&self.edges.axis()?)?,
            axes[2].pair(&self.incidences.axis()?)?,
        ];
        let map = |axis: usize, i: usize| maps[axis].as_ref().map_or(i, |m| m[i]);
        let n = self.roles.len();
        let mut rows = buffer(n)?;
        rows.resize(n, None);
        self.tensor.storage.nonzero(|offset, value| {
            if value != Scalar::one() {
                return Err(constraint("expected a unit occurrence"));
            }
            let k = map(2, offset % n);
            let e = map(1, offset / n % axes[1].len);
            let v = map(0, offset / n / axes[1].len);
            if rows[k].is_some() {
                return Err(constraint("multiple attachments for one incidence"));
            }
            let (role, position) = self.roles[k];
            rows[k] = Some(Incidence {
                index: self.incidences.members()[k].clone(),
                vertex: self.vertices.members()[v].clone(),
                edge: self.edges.members()[e].clone(),
                role,
                position,
            });
            Ok(())
        })?;
        let incidences = rows
            .into_iter()
            .collect::<Option<_>>()
            .ok_or_else(|| constraint("missing incidence"))?;
        Ok(GraphRecords {
            vertices: self.vertices,
            edges: self.edges,
            incidences,
            occurrence_set: self.incidences.id,
            attributes: self.attributes,
        })
    }
}
/// Graph with declared directionality and endpoint arity.
#[derive(Debug)]
pub struct Graph<D: Direction, A: Arity> {
    pub(crate) id: Owner,
    records: GraphRecords,
    lookup: Lookup,
    pub(crate) visits: std::sync::OnceLock<crate::neighborhood::Prepared>,
    kind: PhantomData<(D, A)>,
}
impl<D: Direction, A: Arity> Graph<D, A> {
    /// Validate complete records, restore a lossless representation or expand explicit counts.
    pub fn new(source: impl GraphInput<D, A>, interpretation: Interpretation) -> Result<Self> {
        let mut records = source.records(interpretation)?;
        let lookup = Lookup::build::<D, A>(&mut records)?;
        Ok(Self {
            id: Owner::fresh(),
            records,
            lookup,
            visits: Default::default(),
            kind: PhantomData,
        })
    }
    /// Assign a fresh incidence to every endpoint, including both ends of a loop.
    pub fn from_edges<E: Into<Edge>>(
        vertices: IndexSet,
        edges: impl IntoIterator<Item = E>,
    ) -> Result<Self> {
        let edges: Vec<_> = edges.into_iter().map(Into::into).collect();
        let ids = IndexSet::existing(edges.iter().map(|e| e.index.clone()).collect())?;
        let count = edges.iter().map(|e| e.endpoints.len()).sum::<usize>();
        let set =
            IndexSet::new(0..i64::try_from(count).map_err(|_| Error::capacity("from_edges"))?)?;
        let mut incidences = buffer(count)?;
        for edge in edges {
            for (i, (vertex, role)) in edge.endpoints.into_iter().enumerate() {
                incidences.push(Incidence {
                    index: set.members()[incidences.len()].clone(),
                    vertex,
                    edge: edge.index.clone(),
                    role,
                    position: i + 1,
                })
            }
        }
        Self::new(
            GraphRecords::new(vertices, ids, incidences),
            Interpretation::RECORDS,
        )
    }
    /// Read the full state of the current graph.
    pub fn records(&self) -> &GraphRecords {
        &self.records
    }
    /// List declared entity sets, attribute names and their complete static types.
    pub fn describe(&self) -> impl Iterator<Item = (Entity, &str, String)> {
        self.records
            .attributes
            .iter()
            .map(|((entity, name), v)| (*entity, name.as_str(), v.kind()))
    }
    /// Edit topology and attributes together. An invalid candidate never reaches the live graph.
    pub fn edit(&mut self, edit: impl FnOnce(&mut GraphRecords) -> Result<()>) -> Result<()> {
        let mut candidate = self.records.duplicate()?;
        edit(&mut candidate)?;
        let lookup = Lookup::build::<D, A>(&mut candidate)?;
        self.records = candidate;
        self.lookup = lookup;
        self.visits.take();
        Ok(())
    }
    /// Query one vertex or edge, preserving repeated occurrences.
    pub fn incidences(&self, index: &Index, filter: RoleFilter) -> Result<Vec<&Incidence>> {
        let (set, links) = if index.describe().0 == self.records.vertices.id {
            (&self.records.vertices, &self.lookup.vertices)
        } else {
            (&self.records.edges, &self.lookup.edges)
        };
        let entity = set.position(index)?;
        if let Some(links) = links {
            return Ok(links.find(entity, &self.records.incidences, filter));
        }
        Ok(self
            .records
            .incidences
            .iter()
            .filter(|i| {
                (&i.edge == index || &i.vertex == index) && filter.0.is_none_or(|r| r == i.role)
            })
            .collect())
    }
    /// Return traversable incidence pairs. Hyperedges require a separate pairwise rule.
    pub fn neighbors(
        &self,
        index: &Index,
        direction: Traversal,
    ) -> Result<Vec<(&Incidence, &Incidence)>> {
        self.records.vertices.position(index)?;
        let mut result = Vec::new();
        for from in self.incidences(index, RoleFilter::ALL)? {
            let all = self.incidences(&from.edge, RoleFilter::ALL)?;
            if all.len() != 2 {
                return Err(constraint("hyperedge requires an explicit pairwise rule"));
            }
            if direction == Traversal::EITHER
                || direction == Traversal::OUTGOING && from.role == Endpoint::Tail
                || direction == Traversal::INCOMING && from.role == Endpoint::Head
            {
                result.push((
                    from,
                    if all[0].index == from.index {
                        all[1]
                    } else {
                        all[0]
                    },
                ))
            }
        }
        Ok(result)
    }
}

/// Checked access to the typed tensor stored under an entity set and attribute name.
pub trait AttributeAccess<D: Domain, T: DType, const N: usize, P> {
    /// A read-only or exclusive view.
    type Output;
    /// Match all type parameters, including for an empty tensor.
    fn attribute(
        self,
        entity: Entity,
        key: AttributeKey<'_, D, T, N>,
        permission: P,
    ) -> Result<Self::Output>;
}
impl<'a, G: Direction, A: Arity, D: Domain, T: DType, const N: usize> AttributeAccess<D, T, N, Read>
    for &'a Graph<G, A>
{
    type Output = View<'a, D, T, N>;
    fn attribute(
        self,
        entity: Entity,
        key: AttributeKey<'_, D, T, N>,
        _: Read,
    ) -> Result<Self::Output> {
        // A short attribute list fits in one tree node. Compare borrowed
        // names directly instead of allocating a String for each query.
        let attributes = &self.records.attributes;
        let value = if attributes.len() <= 8 {
            attributes.iter().find_map(|((owner, name), value)| {
                (*owner == entity && name == key.name).then_some(value)
            })
        } else {
            attributes.get(&(entity, key.name.to_owned()))
        }
        .ok_or_else(|| problem(Reason::Missing, key.name))?;
        if let Some(field) =
            (value.as_ref() as &dyn Any).downcast_ref::<crate::snapshot::EncodedField>()
        {
            return Ok(field.get::<D, T, N>()?.as_view());
        }
        let t = (value.as_ref() as &dyn Any)
            .downcast_ref::<Tensor<D, T, N>>()
            .ok_or_else(|| wrong_kind::<Tensor<D, T, N>>(&value.kind()))?;
        Ok(t.as_view())
    }
}
impl<'a, G: Direction, A: Arity, D: Domain, T: DType, const N: usize>
    AttributeAccess<D, T, N, Write> for &'a mut Graph<G, A>
{
    type Output = ViewMut<'a, D, T, N>;
    fn attribute(
        self,
        entity: Entity,
        key: AttributeKey<'_, D, T, N>,
        _: Write,
    ) -> Result<Self::Output> {
        let value = self
            .records
            .attributes
            .get_mut(&(entity, key.name.to_owned()))
            .ok_or_else(|| problem(Reason::Missing, key.name))?;
        if let Some(field) =
            (value.as_ref() as &dyn Any).downcast_ref::<crate::snapshot::EncodedField>()
        {
            *value = Box::new(field.working::<D, T, N>()?);
        }
        if !(value.as_ref() as &dyn Any).is::<Tensor<D, T, N>>() {
            return Err(wrong_kind::<Tensor<D, T, N>>(&value.kind()));
        }
        let t = (value.as_mut() as &mut dyn Any)
            .downcast_mut::<Tensor<D, T, N>>()
            .expect("type checked");
        Ok(ViewMut::from_parts(
            &mut t.storage,
            Plan::root(&t.axes, t.lineage.clone()),
        ))
    }
}
/// The graph type and fidelity request determine the possible representations.
pub trait GraphForm<D: Direction, A: Arity, P> {
    /// Typed representation, including any required report.
    type Value;
    /// Produce an independent representation with the specified fidelity.
    fn encode(self, source: &Graph<D, A>, policy: P) -> Result<Output<Self::Value>>;
}
impl<D: Direction, A: Arity, S: Independent<Graph<D, A>>> Calculation<Graph<D, A>, S> {
    /// Convert to a reversible representation or an explicitly authorized projection.
    pub fn represent<P, F: GraphForm<D, A, P>>(
        self,
        form: F,
        policy: P,
    ) -> Result<Output<F::Value>> {
        let _placement = self.enter("represent")?;
        form.encode(self.slot.get(), policy)
    }
}
impl<D: Direction, A: Arity> GraphForm<D, A, Fidelity> for Occurrences {
    type Value = Representation<D, A>;
    fn encode(self, g: &Graph<D, A>, _: Fidelity) -> Result<Output<Self::Value>> {
        let r = &g.records;
        run(
            "represent",
            Some(g.id.observe()),
            U8::NAME,
            r.incidences.len(),
            || {
                let incidences = r.set(Entity::Incidences)?;
                let axes = [r.vertices.axis()?, r.edges.axis()?, incidences.axis()?];
                let n = length(&axes)?;
                let mut entries = buffer(r.incidences.len())?;
                let mut roles = buffer(r.incidences.len())?;
                for (k, i) in r.incidences.iter().enumerate() {
                    let v = r.vertices.position(&i.vertex)?;
                    let e = r.edges.position(&i.edge)?;
                    let p = (v * axes[1].len + e) * axes[2].len + k + 1;
                    entries.push((p, Scalar::one()));
                    roles.push((i.role, i.position));
                }
                let storage = crate::Storage::build(n, Exceptions(Scalar::zero(), entries).into())?;
                Ok(Output::ready(Representation {
                    tensor: Tensor {
                        axes,
                        storage,
                        lineage: None,
                    },
                    vertices: r.vertices.clone(),
                    edges: r.edges.clone(),
                    incidences,
                    roles,
                    attributes: duplicate(&r.attributes)?,
                    kind: PhantomData,
                }))
            },
        )
    }
}

/// Conversion policies and representations for graph matrices.
pub mod projection {
    pub use crate::adjacency::{
        Adjacency, AdjacencyAxes, EdgeIds, LoopCount, Loss, ProjectedMatrix, Projection,
    };
    pub use crate::incidence::{EndpointMatrices, Endpoints, IncidenceForm, IncidenceMatrix};
}

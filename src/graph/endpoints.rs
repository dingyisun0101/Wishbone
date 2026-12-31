//! Keys are local to one validated graph revision. Index-set membership is
//! checked before converting to positions and never inferred from display keys.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// Comparison of the endpoint occurrences of an edge.
pub enum EndpointOrder {
    /// Respect declared endpoint positions regardless of record storage order.
    ORDERED,
    /// Compare multisets of vertex and role pairs, preserving multiplicity.
    UNORDERED,
}

type Key = Vec<(usize, Endpoint)>;
type Keys = BTreeMap<Key, usize>;

impl EndpointOrder {
    fn canonical(self, mut key: Key) -> Key {
        if self == Self::UNORDERED {
            key.sort_unstable();
        }
        key
    }
    fn query<D: Direction, A: Arity>(
        self,
        vertices: &IndexSet,
        endpoints: &[(Index, Endpoint)],
    ) -> Result<Key> {
        let mut key = buffer(endpoints.len())?;
        let mut counts = [0; 3];
        for (v, role) in endpoints {
            key.push((vertices.position(v)?, *role));
            counts[*role as usize] += 1;
        }
        validate_roles::<D, A>(counts)?;
        Ok(self.canonical(key))
    }
    fn keys(self, records: &GraphRecords) -> Result<impl Iterator<Item = Key>> {
        let n = records.edges.members().len();
        let mut lists = buffer(n)?;
        lists.resize_with(n, Vec::new);
        for i in &records.incidences {
            let edge = records.edges.position(&i.edge)?;
            lists[edge].push((i.position, records.vertices.position(&i.vertex)?, i.role));
        }
        Ok(lists.into_iter().map(move |mut list| {
            if self == Self::ORDERED {
                list.sort_unstable_by_key(|x| x.0);
            }
            self.canonical(list.into_iter().map(|(_, v, r)| (v, r)).collect())
        }))
    }
    pub(crate) fn unique(self, records: &GraphRecords) -> Result<Keys> {
        let mut table = Keys::new();
        for (k, key) in self.keys(records)?.enumerate() {
            if let Some(first) = table.insert(key, k) {
                let ids = records.edges.members();
                return Err(Error::new(
                    "endpoint_map",
                    Category::Constraint,
                    Reason::Mismatch,
                    format!("duplicate endpoints for {:?} and {:?}", ids[first], ids[k]),
                ));
            }
        }
        Ok(table)
    }
}

impl<D: Direction, A: Arity> Graph<D, A> {
    /// Find all parallel edges in logical edge order, including loops exactly once.
    pub fn edges_with_endpoints(
        &self,
        endpoints: &[(Index, Endpoint)],
        order: EndpointOrder,
    ) -> Result<Vec<Index>> {
        let key = order.query::<D, A>(&self.records.vertices, endpoints)?;
        Ok(order
            .keys(&self.records)?
            .zip(self.records.edges.members())
            .filter(|(k, _)| *k == key)
            .map(|(_, id)| id.clone())
            .collect())
    }
}

/// An owning graph with unique endpoint lists under a fixed comparison.
#[derive(Debug)]
pub struct EndpointMap<D: Direction, A: Arity> {
    graph: Graph<D, A>,
    order: EndpointOrder,
    keys: Keys,
}
impl<D: Direction, A: Arity> EndpointMap<D, A> {
    /// Check uniqueness and return the unchanged graph on failure.
    #[expect(
        clippy::result_large_err,
        reason = "A failed transfer returns the original graph without another allocation"
    )]
    pub fn new(
        graph: Graph<D, A>,
        order: EndpointOrder,
    ) -> std::result::Result<Self, crate::Failed<Graph<D, A>>> {
        match order.unique(&graph.records) {
            Ok(keys) => Ok(Self { graph, order, keys }),
            Err(error) => Err(crate::Failed {
                input: graph,
                error: Box::new(error),
            }),
        }
    }
    /// Inspect the underlying graph without bypassing edit validation.
    pub fn graph(&self) -> &Graph<D, A> {
        &self.graph
    }
    /// Comparison used for every query and edit.
    pub fn order(&self) -> EndpointOrder {
        self.order
    }
    /// A valid endpoint list may have no edge.
    pub fn edge_at(&self, endpoints: &[(Index, Endpoint)]) -> Result<Option<Index>> {
        let records = &self.graph.records;
        let key = self.order.query::<D, A>(&records.vertices, endpoints)?;
        Ok(self
            .keys
            .get(&key)
            .map(|&k| records.edges.members()[k].clone()))
    }
    /// Check the final state once. Swaps are valid even when intermediate
    /// lists collide. A failed edit leaves both lookup tables unchanged.
    pub fn edit(&mut self, edit: impl FnOnce(&mut GraphRecords) -> Result<()>) -> Result<()> {
        let mut candidate = self.graph.records.duplicate()?;
        edit(&mut candidate)?;
        let lookup = Lookup::build::<D, A>(&mut candidate)?;
        let keys = self.order.unique(&candidate)?;
        self.graph.records = candidate;
        self.graph.lookup = lookup;
        self.keys = keys;
        Ok(())
    }
}

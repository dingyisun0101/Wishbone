# Graphs and representations

[Wishbone 0.0.1](../README.md) · [Public API](README.md)

[Target imports](imports.md) · Add `wishbone::graph::*` for graph types and traversal. For conversions, name the [projection items](imports.md#explicit-specialist-imports) you use explicitly.

`Graph` uses the same identities and typed numerical data as the other objects. The [graph contract](../graphs.md) defines connectivity and the information needed for reconstruction.

## Graph types

`Graph<Direction, Arity>` exposes [two independent structural guarantees](../graphs.md#graph-type) in its public type. The table lists the six combinations.

| Direction | Exactly two endpoint occurrences per edge | Variable number of endpoint occurrences per edge |
| --- | --- | --- |
| Undirected | `Graph<Undirected, Binary>` | `Graph<Undirected, Hyper>` |
| Directed | `Graph<Directed, Binary>` | `Graph<Directed, Hyper>` |
| Mixed | `Graph<Mixed, Binary>` | `Graph<Mixed, Hyper>` |

`Graph` in the operation tables stands for the caller's chosen type. Use the type supplied by the caller or a complete recorded declaration. Neither the current edges nor a matrix shape determines the graph type. A `Graph<Mixed, Hyper>` containing only directed binary edges still allows an undirected hyperedge in a later edit.

## Construction from an edge list

Use `from_edges` when you have vertex and edge identities and want Wishbone to assign [incidence identities](../graphs.md#creating-incidences). Construction is a direct action and needs no `result_in`.

```rust
let graph = Graph::<Directed, Binary>::from_edges(vertices, edges)?;
```

Supply the complete vertex set in `vertices`, including isolated vertices. Each entry in `edges` supplies an edge identity and its endpoint indices. For a directed binary edge, give the tail first and the head second. All identities use Wishbone [indices](tensors.md#indices-and-axes).

| Edge | Tail | Head | Result |
| --- | --- | --- | --- |
| $e_1$ | $A$ | $B$ | Two incidences, one at each endpoint |
| $e_2$ | $A$ | $B$ | Two more incidences on a distinct parallel edge |
| $e_3$ | $B$ | $B$ | Two distinct incidences at $B$, one tail and one head |

With $A,B,C$ in the vertex set, this graph has three vertices, three edges and six incidences. Vertex $C$ remains isolated. Read the generated identities with `records` or `incidences`.

The same constructor accepts the endpoint descriptions for the [declared graph type](#graph-types). For mixed graphs, state each edge's directionality. For hyperedges, supply every endpoint occurrence, including repetitions, with its role when directed and its position when ordered.

To preserve existing incidence identities, use `Graph::new(records, interpretation)?` with [complete records](#records-and-queries). Repeating `from_edges` creates fresh incidence identities. A [lossless round trip](#conversion-in-either-direction) preserves the ones already assigned.

The next-stage [construction from `UnorderedPairs`](distance-pairs.md#constructing-a-graph) uses `Graph::<Undirected, Binary>::new` with explicit vertex and edge identity rules. It retains isolated members and creates one edge per pair.

## Records and queries

`GraphRecords` carries the graph type, declared vertex, edge and incidence sets, edge kinds, incidences, attributes and applicable ordering. Each incidence identifies a vertex and an edge. Directed incidences carry their tail or head role. Preserve each endpoint's position when the edge defines an order. Supply isolated vertices independently of edge records. Distinguish repeated occurrences by their incidence identities.

| Operation on Graph | Arguments | Result and effect |
| --- | --- | --- |
| `from_edges` | Vertex set, edge list | Owned graph preserving vertex and edge identities, with a fresh incidence for every endpoint occurrence. |
| `new` | Graph records or a numerical representation, interpretation | Owned graph of the declared type. Validate the records and any recorded type against the requested type. |
| `describe` | — | Declared directionality and arity, vertex, edge and incidence sets, observed edge kinds, role conventions and attribute descriptions |
| `records` | — | Read access to the complete logical records |
| `incidences` | Vertex or edge index, role filter | Matching incidence records, including repeated occurrences. `RoleFilter::ALL` accepts every role. |
| `neighbors` | Vertex index, traversal direction | Adjacent vertices with the connecting edge and incidence identities. Preserve parallel connections and loops. |
| `attribute` | Entity set, [typed key](#typed-attribute-keys), access | [Borrow a numerical attribute](#numerical-attribute-views) as a read or writable tensor view, including any layer or time axes. |
| `edit` | Set of record insertions, replacements and removals | Exclusive checked update. Apply the edits together only if the resulting graph satisfies both type parameters and all record constraints. |
| `represent` | Representation description, fidelity | `NEW_OBJ` only. Owned `Representation` with numerical data, interpretation and any information loss report. |

`GraphRecords` and `Representation` are public data descriptions. A caller can supply them directly to `Graph.new` or read their named fields after export. Use `edit` for structural changes. When numerical values and topology must change together, include the entity set, typed attribute key and replacement values in the same change set as the topology edits.

Inside `graph.edit`, use `records.insert_edge(edge)?` to append a directed or undirected edge with its explicit identity and ordered endpoints. Each attachment gets its own incidence. Use `records.set(Entity::Incidences)?` to obtain the identities for an attribute axis, including when there are no edges. Replacing affected attributes in the same edit lets the graph validate the complete candidate. A rejected change leaves the existing weights and topology intact.

For directed binary edges, `Traversal::OUTGOING` follows tail to head and `Traversal::INCOMING` follows head to tail. `Traversal::EITHER` includes both directions and undirected edges. For a hyperedge, inspect `incidences` directly or explicitly provide the rule for making pairs as part of the traversal request. Reject a traversal that would require an unspecified projection.

The next-stage [`edges_with_endpoints`](edge-lookup.md#all-matching-edges) query returns every matching edge in logical edge order. Use [`EndpointMap`](edge-lookup.md#unique-matches) to enforce at most one match under a fixed ordered or unordered comparison.

The next-stage [ordered neighborhood reduction](neighborhood-reductions.md#order-and-ownership) follows this same traversal, including parallel edges and both incidences of an undirected loop.

The next-stage [`map_edges`](pair-contributions.md#independent-edge-results) calculation on a binary graph uses `NEW_OBJ` to return an independent family with one member per edge. Both this calculation and an [inline contribution](pair-contributions.md#inline-contributions) read the same endpoint positions. A loop has one edge value and two endpoint occurrences.

Keep entity identities stable through edits. A vertex removal must account for surviving incidences. Replacing a numerical attribute checks its index set, shape, domain and component dtype. A graph with no edges can still have vertices and attributes. Reject an incompatible edit without changing any records or silently widening the graph type.

### Typed attribute keys

Declare a numerical attribute's name and expected type once with `AttributeKey<Domain, DType, Order>`. For example, one real binary64 weight per edge has one axis.

```rust
let weight = AttributeKey::<Real, F64, 1>::new("weight")?;
let weights = graph.attribute(edges, weight, Access::READ)?;
```

The key determines the view's [domain and dtype](README.md#domain-and-dtype) and [tensor order](tensors.md#tensors). Count the entity axis and every additional axis. One weight per edge and time has order two. One complex weight per edge still has order one. The graph supplies the actual extents, index identities and member order.

Creating a key leaves the graph unchanged. At each lookup, the graph and entity set identify where to look for the name. Wishbone [checks the stored type](../graphs.md#updating-numerical-attributes) before granting access. Reuse the same key for reads and writes. The key holds no borrow or permission. Use `graph.describe()` to discover the available names, types and axes.

### Numerical attribute views

Call `attribute` directly on the graph to borrow existing vertex, edge or incidence values. Choose the [access permission](tensors.md#structural-operations) explicitly. The view retains the attribute's domain, dtype, order and axes. Check the requested attribute and type before returning the view. A missing attribute or mismatched type returns an error.

| Call | Permitted operations |
| --- | --- |
| `graph.attribute(edges, weight, Access::READ)?` | Read through a `View` or calculate an independent result with `NEW_OBJ`. |
| `(&mut graph).attribute(edges, weight, Access::WRITE)?` | Borrow a `ViewMut` exclusively. Read, write or assign entries, calculate an independent result, or update the attribute with `SAME_OBJ`. |

For a graph with signed 8-bit weights, read the weight at `edge_address` before using the same key to triple all edge weights.

```rust
let weight = AttributeKey::<Real, I8, 1>::new("weight")?;
let factor = scalar!(Real, I8, 3)?;
let before = graph.attribute(edges, weight, Access::READ)?
    .read_component(edge_address)?;

let mut weights = (&mut graph).attribute(edges, weight, Access::WRITE)?;
(&mut weights)
    .result_in(SAME_OBJ)
    .scalar_multiplication(&factor)?
    .finish();
```

The `read_component` call returns a `Scalar<Real, I8>` by value, so the read borrow ends before the write borrow begins. The update preserves the attribute's type, shape, index identities and order. Only the selected values can change. A zero weight leaves its edge in the graph. End the borrow before a conflicting graph edit. See [weight updates and overflow](workloads.md#updating-edge-weights).

## Conversion in either direction

Start a conversion with [`result_in(NEW_OBJ)`](README.md#where-a-result-goes), call `represent` and take the representation with `finish()`. Use the same representation description for reconstruction with `Graph.new`. A `Representation` exposes the named matrix or tensor values, axis roles, associated sets, auxiliary records and any loss report. Weights and other scalar attributes use `Scalar`. A caller supplying a bare matrix or tensor must provide the missing interpretation.

| Requested form | Required choices |
| --- | --- |
| `Adjacency` | Endpoint axes and directions, `Adjacency::PRESENCE`, `Adjacency::MULTIPLICITY` or `Adjacency::weight(key, reduction)` with a typed edge attribute key, undirected and loop conventions, and any time or relation axes |
| `Incidence` | Vertex and edge axes, with membership, occurrence counts or signed contributions |
| `Endpoints` | Separate tail and head matrices with edge identities and vertex order |
| `Occurrences` | One tensor or two matrices indexed by individual incidences, with roles and ordering |

Choose `Fidelity::LOSSLESS` to preserve both graph type parameters, all identities, metadata, attributes and connectivity. Retain auxiliary records where necessary and reject a representation that cannot carry them. Choose `Projection` with a specified aggregation and an explicit list of permitted losses to request a reduced result. Report actual losses. Reject any unapproved loss before returning data.

### Reversible vertex–edge matrices

In a directed graph, `Endpoints` produces separate tail and head counts with real `U64` entries. Each row represents a vertex and each column an edge. A loop gives one occurrence in each matrix. Repeated endpoints on a hyperedge each add one.

```rust
let endpoints = (&graph)
    .result_in(NEW_OBJ)
    .represent(Endpoints, Fidelity::LOSSLESS)?
    .finish();
let restored = Graph::<Directed, Binary>::new(endpoints, Interpretation::ENDPOINTS)?;
```

For a single matrix, pass `Incidence::MEMBERSHIP` (real `U8` indicator), `Incidence::COUNTS` (real `U64` number of occurrences) or `Incidence::SIGNED` (real `I64` number of heads minus number of tails). Use `Interpretation::INCIDENCE` on import. Signed incidence rejects unoriented endpoints.

The result includes `records` alongside `tail` and `head` or `matrix`. These records preserve attributes, occurrence identities, roles, positions and endpoints even when opposite contributions sum to zero. Import checks the matrices against the records by vertex and edge identity. You can reorder the axes' members independently. An extra, missing or changed contribution fails validation.

### Projecting binary edges

For a directed or undirected binary graph, choose the axis order and how a loop contributes to its diagonal entry. An undirected edge between distinct vertices contributes once to each symmetric entry. Presence uses a real `U8` indicator, multiplicity uses a real `U64` count and a weight reduction keeps the attribute's domain and dtype. Parallel weights combine in graph edge order after matching the attribute by edge identity.

```rust
let policy = Projection::new(
    AdjacencyAxes::SOURCE_ROWS,
    LoopCount::ONCE,
    [Loss::Identities, Loss::Multiplicity, Loss::Weights, Loss::Connectivity],
);
let summed = (&graph)
    .result_in(NEW_OBJ)
    .represent(Adjacency::weight(weight, Reduction::SUM), policy)?
    .finish();
```

Read the values from `summed.matrix` and the actual losses from `summed.losses`. The policy permits discarding edge and incidence identities, collapsing parallel edges and losing individual weights and connectivity. Other numerical attributes require separate permission with `Loss::Attributes`. If any loss lacks permission, `represent` returns a `Constraint` error and the graph remains intact.

For an adjacency import, declare how to distinguish an absent edge from a zero weight. Multiplicity entries must be nonnegative integers. Supply an explicit identity assignment rule when the input has no edge identities. Reconstructing a graph from projected counts creates new edges under that rule.

To supply a real `U64` count matrix, label both axes with the same active vertex identities. For example, the following declares source rows and assigns fresh identities.

```rust
let rule = Interpretation::MULTIPLICITY(
    AdjacencyAxes::SOURCE_ROWS, LoopCount::ONCE, EdgeIds::FRESH,
);
let graph = Graph::<Directed, Binary>::new(&counts, rule)?;
```

With `EdgeIds::Ordered(set)`, supply one distinct identity for each resulting edge. Assign them in source order, then destination order, using the source axis's member order for both. A zero entry contributes no edges. Undirected imports check symmetry by identity and visit each unordered pair once. A diagonal count under `LoopCount::TWICE` must be even. The graph retains isolated vertices. The caller must supply weights or other attributes separately if needed.

For example, the [three-edge graph](../graphs.md#round-trip-checks) can be restored with its original identities from `Occurrences`. An adjacency projection that sums weights yields a zero matrix. Its report must disclose the loss of individual edges, weights and connectivity when no presence data accompany the matrix.

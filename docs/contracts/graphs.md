# Graph representations and conversion

Wishbone's scope includes arbitrary graph structures and conversion in both directions between vertex and edge records, matrices and tensors. Graphs belong to the tensor-based concept layer. The tensor layer remains independently usable.

**A reversible conversion must recover the original graph, including its identities.** If a requested representation discards information, Wishbone must identify what would be lost and require an explicit projection. A change in physical storage may never perform such a projection.

## Graph type

The [public graph type](api/graphs.md#graph-types) fixes two independent properties. **Directionality** specifies which edge kinds the graph permits. **Arity** counts endpoint occurrences per edge, including repeated vertices.

| Directionality | Binary | Hyper |
| --- | --- | --- |
| Undirected | Two occurrences per edge with no direction | Undirected edges with variable arity |
| Directed | One tail and one head per edge | Directed edges with tail and head roles on the incidences |
| Mixed | Each edge declares whether its two occurrences are directed or undirected | Each edge declares its directionality and can have its own arity |

All six combinations are valid. A binary loop has two incidences at one vertex. Parallel edges keep distinct identities in every combination. Hyper permits binary edges alongside other arities. Mixed permits either edge kind even if the current graph contains only one kind. An empty graph retains both declarations.

Validate every construction and edit against the declared type. Removing the last hyperedge with more than two incidences never narrows the declaration. Adding a third endpoint to a binary edge fails without altering the graph. The backend can share kernels and representations across graph types.

## Vertices, edges and incidences

A vertex (node) has an identity in $V$. An edge has an independent identity in $E$. Keep both sets explicitly, including vertices that occur in no edge. Each occurrence of a vertex on an edge is an **incidence**. An incidence $i\in I$ identifies one vertex $v(i)$ and one edge $e(i)$.

| Graph structure | Information to preserve |
| --- | --- |
| Undirected edge | All endpoint occurrences with no preferred direction |
| Directed edge | The tail or head role of each endpoint occurrence |
| Mixed graph | The kind of each edge and the roles of its endpoints |
| Binary loop | Two endpoint occurrences at the same vertex |
| Parallel edges | Distinct edge identities even when endpoints and weights agree |
| Hypergraph | As many incidences as each edge requires, with roles, repetitions and endpoint order when defined |
| Weighted, labelled, temporal or multilayer graph | Attributes indexed by the relevant vertices, edges or incidences, with additional index sets such as time or layer when needed |

Use [standalone indices](indexing.md) for identities. Store numerical attributes in typed tensors. Keep labels, declared index sets, ordering and other information needed to interpret the values with the representation. The order in which records happen to be stored has no effect on connectivity.

### Creating incidences

[`Graph::from_edges`](api/graphs.md#construction-from-an-edge-list) preserves the caller's vertex and edge indices. Validate that every endpoint belongs to the supplied vertex set, each edge identity occurs once, and all endpoint counts, directions and roles satisfy the declared graph type. Reject an invalid input without exposing a partial graph. Equal endpoint lists are valid for different edge identities.

The next-stage [`EndpointMap`](api/edge-lookup.md#unique-matches) owns a graph and requires uniqueness across edges under its chosen comparison. Repeated vertices within one edge remain valid. Changing a numerical attribute preserves the endpoint relation. Every structural edit must preserve the map’s uniqueness rule.

Create a fresh incidence set. For each endpoint occurrence, assign one distinct index in that set and record its vertex, edge, directed role and any declared endpoint position. A loop contributes two occurrences on a binary edge. Repeated endpoints of a hyperedge also retain separate occurrences. An empty edge list yields an empty incidence set and keeps the entire vertex set and declared graph type.

Once assigned, these indices follow the same identity rules as supplied incidence records. Preserve them across layout changes, value updates, [lossless representations](#reversible-matrix-and-tensor-representations) and [serialization](serialization.md). The [edge-list checks](api/workloads.md#constructing-a-graph-from-edges) distinguish reconstruction from a second independent construction.

### Incidence lookup

Queries return occurrences in record order, preserving repeated endpoints and applying the role filter to each occurrence. During validation, larger graphs can build separate lists of record positions for vertices and edges. Each list uses one machine word per entity and one per incidence. Like an index set's key lookup, this metadata stays outside numerical payload counters. Small graphs, very sparse entity sets and graphs without space for an optional index can scan records. A successful graph edit replaces the index together with the records. A failed edit preserves both. Restoration rebuilds the index from the validated records.

## Updating numerical attributes

For a [typed key](api/graphs.md#typed-attribute-keys), resolve the entity set and attribute name in the target graph. Check the declared domain, component dtype and order against the stored description, even for an empty set. A missing set or name gives an [`Index` error](api/README.md#failure-information). An incompatible key gives a `Type` error with the expected and actual descriptions. Never create an attribute, cast its values or reshape it during lookup.

The same name may occur on several entity sets. Select only the requested set. Apply these checks to numerical replacements and weighted projections as well as reads and writes. After a graph edit or restore, validate against the current description before reusing any prepared access. A key remains independent of the graph's storage and lifetime.

A [numerical attribute view](api/graphs.md#numerical-attribute-views) borrows the attribute's tensor. Its entity axis addresses individual vertices, edges or incidences by identity. Preserve every additional axis, including time and layer. A write through the view cannot change membership, endpoints, incidence roles, graph type or another attribute. Reject conflicting access, including a write request on a [read-only restoration](api/datasets.md#deserialization).

Use the [tensor calculation rules](tensor-arithmetic.md#one-calculation-step) for each operation. A failed update preserves all entries as they were before that step. Identify the failing attribute and affected entity when known. A successful update must be visible to later reads, numerical representations and snapshots. An independent result made earlier with `NEW_OBJ` retains its previous values.

To change topology and values atomically, use one [graph edit](api/graphs.md#records-and-queries). A completed view update and a later graph edit have separate outcomes.

## Reversible matrix and tensor representations

One general construction uses two incidence matrices with a shared incidence index. Define $P_{vi}=1$ exactly when $v=v(i)$ and $Q_{ei}=1$ exactly when $e=e(i)$. All other entries are zero. Each column of each matrix contains exactly one unit entry.

An equivalent tensor uses the same incidence index. For each fixed $i$,

$$
T_{vei}=P_{vi}Q_{ei}.
$$

There is no sum over $i$. The unique unit entry in each slice identifies the vertex and edge of that occurrence. Carry the declared graph type, sets $V,E,I$, edge kinds, endpoint roles, any endpoint ordering and associated attributes with either representation. This also preserves an empty incidence set and isolated vertices.

To recover the records, read each incidence, group by edge identity and restore the declared roles and order. Validate the incidence columns or slices, index correspondences and edge constraints before accepting the graph. Reject missing endpoints, inconsistent roles or ambiguous assignments under the declared interpretation.

These equations define entries, leaving the [storage layer](../../README.md#automatic-layout-changes) free to use compact endpoint records or sparse representations. A graph with $\lvert I\rvert$ incidences has just $\lvert I\rvert$ unit entries in $T$. Constructing the graph must not require allocating the full product of axis sizes.

An explicit [contraction](tensor-arithmetic.md#operations) over the occurrence index gives the vertex–edge incidence counts

$$
H_{ve}=\sum_{i\in I} P_{vi}Q_{ei}.
$$

This counts both endpoints of a loop at the same vertex. If a caller instead requests a signed incidence matrix with a negative tail and a positive head, the contributions of a loop cancel. Retain separate tail and head information to reconstruct where the loop occurs.

## Choosing a numerical representation

The caller chooses what an entry means. An index set can appear on several axes, so the conversion must identify each axis by its role.

| Representation | Meaning | What can be recovered |
| --- | --- | --- |
| Adjacency matrix | Presence, multiplicity or an explicitly chosen aggregate for each vertex pair | The specified relation or counts. Individual edge data require additional information. |
| Vertex–edge incidence matrix | Membership or occurrence count of each vertex on each edge | Edge identities and incidences to the extent recorded. Counts alone omit endpoint order and direction. |
| Tail and head incidence matrices | Separate occurrences for each direction on each edge | Directed endpoints, including the vertex of a directed loop |
| Adjacency tensor | Entries indexed by endpoints and additional axes such as relation, layer or time | The relations distinguished by the chosen axes and entry values |
| Incidence tensor with an occurrence index | Each individual attachment of a vertex to an edge | The full graph when accompanied by its index sets, roles, ordering and attributes |

For adjacency, declare the source and destination axes for directed edges, how undirected pairs and loops are counted, and how parallel edges are combined. A hyperedge may have more than two endpoints. Converting it to pairwise links requires an explicit rule. Preserve the hyperedge identity whenever reconstruction is required.

For matrix or tensor input, use its declared interpretation or require the caller to supply one. Shape alone cannot establish direction, multiplicity, edge presence or the meaning of a weight. Preserve zero-weight edges with an independent presence or incidence representation when zero is also a possible value for an absent edge. If the input supplies no edge identities, constructing a new graph requires an explicit identity assignment rule.

For example, to import a directed multiplicity matrix, retain every vertex on its declared axes. For each entry $M_{uv}$ create exactly $M_{uv}$ edges from the declared source $u$ to the declared destination $v$. Reject negative or fractional counts. For symmetric undirected adjacency, validate symmetry after aligning identities and read each unordered pair once. Apply the declared loop convention on the diagonal. For a relation or time axis, keep its index attached to the corresponding records unless the caller explicitly combines slices.

## Round-trip checks

Consider vertices $A,B,C$ and three directed edges.

| Edge | Tail | Head | Weight |
| --- | --- | --- | ---: |
| $e_1$ | A | B | 2 |
| $e_2$ | A | B | −2 |
| $e_3$ | B | B | 0 |

With sources on rows, destinations on columns and each directed loop counted once, the multiplicity matrix in order $A,B,C$ is

$$
M=\begin{pmatrix}0&2&0\\0&1&0\\0&0&0\end{pmatrix}.
$$

Summing weights instead gives the zero matrix. Reading $M$ as counts recovers two edges from $A$ to $B$, one loop at $B$ and the isolated vertex $C$. Neither matrix supplies the individual weights and edge identities.

For a reversible check, convert the records to the two incidence matrices, then to the incidence tensor, and back to records. Verify the three vertices, three distinct edges, six incidences, tail and head roles and all three weights by identity. Repeat with the axes reordered consistently.

For a separate hypergraph check, use one directed hyperedge with tails $A,B$ and head $C$. A round trip must retain a single edge with those roles. Two separate edges ending at $C$ would describe a different graph.

Round-trip an empty graph of each of the six types. Then use a mixed hypergraph containing only one directed binary edge. The restored graph must still accept an undirected edge with three endpoints. A directed binary graph with the same initial records must reject both an undirected binary edge and a directed edge with three endpoints. Check that each failure preserves the original records.

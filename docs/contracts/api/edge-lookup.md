# Finding edges by their endpoints

[Graph records and edits](graphs.md#records-and-queries) · [Incidences](../graphs.md#vertices-edges-and-incidences) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

[Target imports](imports.md) · Use `wishbone::graph::*` for endpoint queries and maps.

**Next-stage design.** Use `Graph::edges_with_endpoints` to find every matching edge. When a workload requires at most one edge per endpoint list, give the graph to an [`EndpointMap`](#unique-matches). The current crate exposes incidences and neighbors. It does not yet implement either lookup or the map.

## Which endpoints match

Supply the complete endpoint list. Each occurrence supplies an existing vertex `Index` and its role. A binary loop contributes two occurrences. Compare identities by index set and key. Check every vertex, role and arity against the [graph type](graphs.md#graph-types) before searching. Invalid input returns an error even on an empty graph. A valid query with no match succeeds.

| Comparison | Two endpoint lists match when |
| --- | --- |
| `EndpointOrder::ORDERED` | The same vertex and role occur at each one-based endpoint position. |
| `EndpointOrder::UNORDERED` | Each vertex and role pair occurs equally often in both lists. |

The second rule compares multisets. It preserves multiplicity and direction. For example, $(A,A,B)$ and $(A,B,A)$ match only under the unordered rule. Neither matches $(A,B,B)$. Exchanging the tail and head vertices of $A\to B$ gives a different directed edge even under the unordered rule. An undirected edge joining $A$ and $B$ has different roles again.

Use the declared endpoint positions for ordered comparison. Rearranging the storage of incidence records cannot change the answer. Matching never sorts the graph itself, renumbers occurrences or changes the traversal order of an [ordered reduction](neighborhood-reductions.md#order-and-ownership).

## All matching edges

Suppose an undirected graph has one edge $e_1$ with endpoints $(A,B)$. Query the reverse order using vertex indices `a` and `b` and the same vertex and role pairs as the `endpoints` field of an `Edge`.

```rust
let endpoints = [(b, Endpoint::Undirected), (a, Endpoint::Undirected)];
let matches = graph.edges_with_endpoints(&endpoints, EndpointOrder::UNORDERED)?;
```

The caller chooses the comparison on each query. Return every matching edge `Index` once in logical edge order. The example returns $e_1$ alone. The same query with `EndpointOrder::ORDERED` returns an empty sequence. Parallel edges remain legal and retain separate identities.

## Unique matches

`EndpointMap` owns the graph and fixes the comparison at construction. It represents a partial function from endpoint lists to edge identities. Start with the same graph containing only $e_1$.

```rust
let by_endpoints = EndpointMap::new(graph, EndpointOrder::UNORDERED)?;
let edge = by_endpoints.edge_at(&endpoints)?;
```

Construction checks every existing edge. A collision returns [`Constraint`](README.md#failure-information) with the conflicting edge identities and the unchanged input graph. A valid `edge_at` query returns `Some(index)` for a match and `None` for absence. Here it finds $e_1$. The map retains the graph's directionality, arity, incidence positions and attributes.

Now try to insert a distinct edge $e_2$ with endpoints $(B,A)$. Each row starts from the original graph.

| Owner and comparison | Insertion | Subsequent lookup for $(B,A)$ |
| --- | --- | --- |
| `Graph` queried with `UNORDERED` | Succeeds | Both $e_1$ and $e_2$ |
| `Graph` queried with `ORDERED` | Succeeds | Only $e_2$ |
| `EndpointMap` built with `UNORDERED` | Fails with `Constraint` | `Some` containing $e_1$ |
| `EndpointMap` built with `ORDERED` | Succeeds | `Some` containing $e_2$ |

Building an unordered map from a graph already containing both edges also fails. Construction never merges edges or chooses a winner.

## Identities and changes

- Construction, lookup and structural edits are [direct actions](README.md#where-a-result-goes). They take no `result_in`. Any internal lookup index must agree with the current graph after every edit or restore.
- Use the map's `edit` with the same [record edits](graphs.md#records-and-queries) as `Graph::edit`. Check the final candidate graph, including changes within the same batch. Two edges may exchange endpoint lists atomically. A collision returns `Constraint` and leaves every vertex, edge, incidence, attribute and lookup unchanged. The owner must prevent unchecked topology changes through mutable access.
- To replace a weight, explicitly edit the [attribute](graphs.md#typed-attribute-keys) of the chosen edge. Preserve its edge and incidence identities. Inserting a different edge never overwrites an existing value or selects an arbitrary match.
- A [lossless round trip](../serialization.md#what-must-survive-a-round-trip) preserves the owner and comparison even when the graph has no edges. Validate uniqueness before exposing a restored map.

## Reference checks

Use the [PiP endpoint lists](https://github.com/dingyisun0101/Physics-in-Parallel/blob/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e/src/engines/soa/interaction.rs) as a reference for ordered and unordered matching. Wishbone retains its own explicit edge and incidence identities.

1. On three vertices, the 27 undirected triples give 27 ordered lists and 10 multisets. Include $(A,A,A)$, $(A,A,B)$ and $(A,B,C)$ with 1, 3 and 6 distinct permutations respectively.
2. For all three distinct unordered pairs on three vertices, a query for the reverse order finds the same edge under unordered comparison. Add a parallel edge, a loop and an isolated vertex. A loop still gives one matching edge. Reject a vertex from an unrelated set with an identical printed key.
3. Reorder incidence records, change an attribute, remove an edge and restore a checkpoint. Compare lookup against an independent scan by endpoint position after each step. Test conflicting insertions within one batch and swaps of two distinct endpoint lists in an `EndpointMap`.
4. Restore an empty map under each comparison. Insert $(A,B)$ and then $(B,A)$ as distinct undirected edges. Only the ordered map accepts both. Reject a checkpoint missing its comparison and one whose declared comparison would merge two existing edges.
5. On three vertices including loops, each undirected binary edge has nine possible endpoint sequences. For two distinct edge identities, enumerate every valid starting assignment under each comparison and try all 81 simultaneous replacements. Across the two comparisons, 11,178 batches include 1,638 collisions that must roll back and 138 exact swaps that must succeed.

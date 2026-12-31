# Finding edges by their endpoints

[Graph records and edits](graphs.md#records-and-queries) · [Incidences](../graphs.md#vertices-edges-and-incidences) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

**Next-stage proposal.** Find edges from their complete list of endpoint occurrences. The open choice is [who enforces uniqueness](#who-enforces-uniqueness) when the application needs at most one edge for a given list. The current graph API exposes incidences and neighbors. The calls proposed here are unimplemented.

## Which endpoints match

Each occurrence supplies an existing vertex `Index` and its role. A binary loop contributes two occurrences. Compare identities by index set and key. Check every vertex, role and arity against the [graph type](graphs.md#graph-types) before searching. Invalid input returns an error. A valid query with no matching edge succeeds with an empty result.

| Comparison | Two endpoint lists match when |
| --- | --- |
| `EndpointOrder::ORDERED` | The same vertex and role occur at each one-based endpoint position. |
| `EndpointOrder::UNORDERED` | Each vertex and role pair occurs equally often in both lists. |

The second rule compares multisets. It preserves multiplicity and direction. For example, $(A,A,B)$ and $(A,B,A)$ match only under the unordered rule. Neither matches $(A,B,B)$. Exchanging the tail and head vertices of $A\to B$ gives a different directed edge even under the unordered rule. An undirected edge joining $A$ and $B$ has different roles again.

Use the declared endpoint positions for ordered comparison. Rearranging the storage of incidence records cannot change the answer. Matching never sorts the graph itself, renumbers occurrences or changes the traversal order of an [ordered reduction](neighborhood-reductions.md#order-and-ownership).

## Who enforces uniqueness

Suppose an undirected graph has edge $e_1$ with endpoints $(A,B)$. The caller wants to insert a distinct $e_2$ with endpoints $(B,A)$. Under unordered comparison these endpoint lists match. Edge identities remain independent of the comparison.

In both examples, `a` and `b` are vertex indices and the query uses the same vertex and role pairs as the `endpoints` field of an `Edge`.

```rust
let endpoints = [(b, Endpoint::Undirected), (a, Endpoint::Undirected)];
```

### A. The caller checks the matches

```rust
let matches = graph.edges_with_endpoints(&endpoints, EndpointOrder::UNORDERED)?;
```

Return every matching edge identity once, in the graph's logical edge order. The caller supplies the comparison on each query. Both edges are legal. After insertion the lookup gives $(e_1,e_2)$. An application requiring uniqueness must check the proposed changes, including collisions within a single batch, before committing the edit.

This option adds one read operation to `Graph`. It supports different comparisons on successive queries. An unchecked edit can create duplicates that a later lookup reveals.

### B. Offer an optional map from endpoints to an edge

Keep the general graph lookup above. When a workload requires unique matches, let `EndpointMap` own the graph and the chosen comparison. It represents a partial function from endpoint lists to edge identities.

```rust
let by_endpoints = EndpointMap::new(graph, EndpointOrder::UNORDERED)?;
let edge = by_endpoints.edge_at(&endpoints)?;
```

Construction validates all existing edges and returns the graph with the error if any two collide. A valid query returns `Some(index)` or `None`. Edits through the owner check the complete candidate graph before publication. In the example, inserting $e_2$ fails and $e_1$ remains unchanged. Under ordered comparison the same insertion succeeds.

This option adds an owner and a check on every structural edit. It makes uniqueness reliable across writers, coordinated edits and checkpoint recovery. The owner must prevent unchecked topology changes through mutable access. Numerical attribute edits preserve the endpoint relation.

## Identities and changes

- Treat a lookup as a read. It requires no `result_in`. An implementation may accelerate repeated queries internally. Validate the answer against the current logical graph after every edit or restore.
- To replace a weight, explicitly edit the [attribute](graphs.md#typed-attribute-keys) of the chosen edge. Preserve its edge and incidence identities. Inserting a different edge never overwrites an existing value or selects an arbitrary match.
- A failed batch preserves all vertices, edges, incidences and attributes. In B validate uniqueness on the final candidate, so two edges may exchange endpoint lists atomically. Reject a collision with the conflicting edge identities. Preserve the comparison on a lossless round trip.

## Reference checks

Use the [PiP endpoint lists](https://github.com/dingyisun0101/Physics-in-Parallel/blob/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e/src/engines/soa/interaction.rs) as a reference for ordered and unordered matching. Wishbone retains its own explicit edge and incidence identities.

1. On three vertices, the 27 undirected triples give 27 ordered lists and 10 multisets. Include $(A,A,A)$, $(A,A,B)$ and $(A,B,C)$ with 1, 3 and 6 distinct permutations respectively.
2. For all three distinct unordered pairs on three vertices, a query for the reverse order finds the same edge under unordered comparison. Add a parallel edge, a loop and an isolated vertex. A loop still gives one matching edge. Reject a vertex from an unrelated set with an identical printed key.
3. Reorder incidence records, change an attribute, remove an edge and restore a checkpoint. Compare lookup against an independent scan by endpoint position after each step. Test conflicting insertions within one batch and swaps of two distinct endpoint lists under the proposed owner.

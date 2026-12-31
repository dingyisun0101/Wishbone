# Pair contributions at both endpoints

[Ordered neighborhood reductions](neighborhood-reductions.md#update-formula) · [Unordered pairs](distance-pairs.md#result-type) · [Binary graphs](graphs.md#records-and-queries)

[Imports](imports.md) · Use `wishbone::graph::*` for graph edges and `wishbone::geometry::*` for distance pairs.

Compute a contribution [inside an ordered reduction](#inline-contributions) when only the updated totals are needed. Use [`map_edges`](#independent-edge-results) to obtain an independent family of values indexed by edge. Both forms use the same endpoint positions.

## Endpoint positions and visit order

For a pair with endpoints $i,j$ in positions 1 and 2, let $y=c(x_i-x_j)$. A caller can add $y$ to the accumulator at $i$ and subtract that same $y$ at $j$. The signs are part of the formula. The relation supplies no implicit sign, weight or normalization.

| Relation | Meaning of endpoint positions 1 and 2 |
| --- | --- |
| `UnorderedPairs` | The two members in the retained axis order $i<j$. A later reordering of a field leaves these positions unchanged. |
| Binary `Graph` | The declared endpoint positions on this edge. Each incidence keeps its position even when the vertices coincide. Directional roles still determine which visits a traversal includes. |

Use `visit.endpoint_value(Position(1), &values)` or `Position(2)` for a fixed endpoint. Use `visit.receiver_endpoint_position()` for the occurrence receiving this update. The [`receiver_value` and `neighbor_value`](neighborhood-reductions.md#shared-formula-rules) follow the visit and can therefore exchange places. Validate positions, field identities, axes and numerical types before evaluation, even on an empty relation.

Endpoint positions determine the arguments of the formula. The [visit order](neighborhood-reductions.md#order-and-ownership) still determines when each accumulator changes. An undirected loop gives two visits under `Traversal::EITHER`. Parallel edges keep their own terms. Neither a loop nor two opposite updates may be cancelled in advance.

## Inline contributions

Here `totals` and `values` are scalar families indexed by vertex. `coefficients` is a scalar family indexed by edge. All three have the same domain and component dtype.

```rust
(&mut totals)
    .result_in(SAME_OBJ)
    .ordered_neighborhood_reduction((&graph, Traversal::EITHER), |sum, visit| {
        let left = visit.endpoint_value(Position(1), &values);
        let right = visit.endpoint_value(Position(2), &values);
        let term = left.scalar_subtraction(&right)
            .scalar_multiplication(visit.edge_value(&coefficients));
        visit.receiver_endpoint_position().equal(&Position(1)).choose(
            sum.scalar_addition(&term),
            sum.scalar_subtraction(&term),
        )
    })?
    .finish();
```

For a bare pair set, use `&pairs` and supply a shared scalar or derive the coefficient from member fields. Bare pairs have no edge identities. For a vector difference, use `componentwise_subtraction` with the specified component pairing. Multiplication by a scalar and addition or subtraction then follow the [vector operations](objects.md#products-and-reductions).

Both visits use the same rounded term when it depends only on the fixed endpoints and edge. A backend may share or recompute it under the [formula rules](neighborhood-reductions.md#shared-formula-rules), preserving the value, selected branches, visit order and first failure. A term that depends on the receiving member or running accumulator can differ between visits. The caller receives only the updated family. No separate array of edge values is required.

To weight each receiving member separately, use `term.scalar_multiplication(visit.receiver_value(&weights))` before the signed update. To exclude a receiver, select the unchanged accumulator with `choose`. The other endpoint can still receive its contribution. A pair-wide exclusion must skip both visits. A zero multiplier still evaluates its operands.

## Independent edge results

Use `map_edges` on a binary graph to inspect, serialize or reuse a value for each edge. The graph is borrowed and [`NEW_OBJ`](README.md#where-a-result-goes) is the only destination. This example computes the terms from the inline example with real `F64` scalar inputs.

```rust
let terms: Family<Scalar<Real, F64>, 1> = (&graph)
    .result_in(NEW_OBJ)
    .map_edges(|pair| {
        let left = pair.endpoint_value(Position(1), &values);
        let right = pair.endpoint_value(Position(2), &values);
        left.scalar_subtraction(&right)
            .scalar_multiplication(pair.edge_value(&coefficients))
    })?
    .finish();
```

The result is an ordinary [`Family`](objects.md#indexed-families) with the graph's edge identities in logical edge order as its single membership axis. Each parallel edge has its own member. A loop has one member even though it gives two visits under `Traversal::EITHER`. For a pair set, [create a graph explicitly](distance-pairs.md#constructing-a-graph) before requesting an edge-indexed result. A hypergraph requires an explicit binary projection first.

Build the expression once. It can read either endpoint and fields on the edge. It has no receiving occurrence or running accumulator. Resolve the member type, component axes, domain and dtype from the expression before evaluating entries. A vector result retains its component axis, so the corresponding family has two axes. For an empty graph, validate the expression and return an empty edge axis with the same member description. Never infer a dtype from the first value or insert an implicit conversion.

### Reusing an edge value

Read the completed family by edge identity during the reduction. Apply the same sign convention as in the inline example.

```rust
(&mut totals)
    .result_in(SAME_OBJ)
    .ordered_neighborhood_reduction((&graph, Traversal::EITHER), |sum, visit| {
        let term = visit.edge_value(&terms);
        visit.receiver_endpoint_position().equal(&Position(1)).choose(
            sum.scalar_addition(&term),
            sum.scalar_subtraction(&term),
        )
    })?
    .finish();
```

The family owns a snapshot of the computed values. A subsequent read [aligns by edge identity](../tensor-arithmetic.md#pairing-entries), including after a reordering. A different active edge set fails whole-axis pairing. Changing an edge's endpoints or an input value can preserve every edge identity. In that case the stored terms still hold the earlier values. Recompute explicitly to reflect the changes.

### Evaluation and failure

`map_edges` evaluates every edge even if a later reduction skips a receiver. Put any necessary domain guard in the edge expression itself. On failure, report the first failing edge in logical edge order and the component when applicable. Leave the inputs unchanged and return no partial family. Once the calculation succeeds, a failed reduction leaves the completed terms available.

For $m$ edges and $d$ real `F64` components per edge, a dense result contains $8md$ bytes of values before metadata. The inline form allows the backend to reuse a term within the update without requiring a persistent result.

## Reference checks

1. Use edges $AB,BC$ in that order, values $(4,1,-2)$, coefficients $(2,3)$ and initial totals $(10,20,30)$. The terms are 6 and 9. The totals become $(16,23,21)$. Multiplying each term by the receiving member's weight $(1/2,2,1)$ before its update gives $(13,26,21)$ instead. Skipping both updates at $B$ alone in the unweighted example gives $(16,20,21)$.
2. Use `I8` values $(-128,0)$, unit coefficient and initial totals $(0,-128)$. The oriented difference is $-128$ and the result is $(-128,0)$. Reversing the difference for the second visit or negating the term would overflow. Only the selected branch of [`choose`](initialization.md#building-and-evaluating) may run.
3. For an undirected loop with a constant term 1 and initial `F32` value $2^{24}$, visiting position 1 before position 2 gives $2^{24}-1$. The addition rounds back to $2^{24}$ before subtraction. The reverse visit order gives $2^{24}$.
4. Use an edge for which both visits skip a division by zero. Inline, the unselected division never executes. A separate edge calculation that explicitly evaluates that division must fail. Verify that a later failed accumulation leaves all previously completed edge values intact.
5. Give three edges $e_1,e_2,e_3$ endpoints $AB,AB,BB$ and coefficients $2,3,4$. With $(x_A,x_B)=(4,1)$ the terms are $(6,9,0)$. A reordering to $e_3,e_2,e_1$ reads $(0,9,6)$. Change $e_2$ to $BA$ without changing its identity. The stored value remains 9 and a fresh calculation gives $-9$.
6. On an empty binary graph, verify that a valid vector expression retains its component axis and dtype. Reject an invalid endpoint position, an unrelated edge field or a mismatched operand dtype even when the edge count is zero.

### Comparing traversal strategies

For a small `F32` reference, take three members and two successive binary edges. For each edge try every ordered choice of two endpoint occurrences, allowing loops and parallel edges, and coefficients $-1/2$ and $2$. Use initial totals $(2^{24},0,-0)$, receiver weights $(1/2,2,1)$ and every subset of receiving members. Test the three input tuples $(4,1,-2)$, $(2^{24},1,-1)$ and $(0.1,-0.75,17.5)$ rounded to `F32`.

Visit edges in input order and each edge's positions in order. Compare this serial reference with the corresponding per-member visits, evaluating the term inline and reading a separately prepared term. Round every scalar operation to `F32` and compare the output bits, including signed zero. The [Wishbone regression](../../../tests/contributions.rs) checks all 7,776 cases against the serial loop in both forms. The [downstream replay](../../measurements/52894fd/replacement/README.md) measures a larger ring with a separately prepared term.

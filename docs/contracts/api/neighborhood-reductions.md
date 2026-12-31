# Ordered neighborhood reductions

[Pair selection](distance-pairs.md#result-type) · [Graph traversal](graphs.md#records-and-queries) · [Family arithmetic](objects.md#member-arithmetic)

**Next-stage proposal.** Update a family by visiting the neighbors of each member in a specified order. The [general recurrence](#update-formula) is settled. Only the [normalization step](#normalization) remains under review. The current crate does not implement this operation.

## Order and ownership

Let $a_i$ be the initial value at member $i$ and $v_{i,1},\ldots,v_{i,d_i}$ its ordered visits. For each member, start at $a_i$ and apply the updates from left to right. An isolated member retains its initial value. To compute a sum from zero, supply a family initialized with `Fill(zero)` in the desired domain and dtype.

The family supplying the initial values is the receiver. Use [`result_in(NEW_OBJ)` or `result_in(SAME_OBJ)`](README.md#where-a-result-goes) once. Both start from the same initial values. The result keeps the receiver's membership, member type and component axes. Other operands remain read-only. No unrelated output argument is needed.

| Relation argument | Visit order for member $i$ |
| --- | --- |
| `&pairs` | [`UnorderedPairs::neighbors`](distance-pairs.md#result-type) order on the retained axis. Each pair contributes one visit at each endpoint. |
| `(&graph, traversal)` | [`Graph::neighbors`](graphs.md#records-and-queries) order for the requested `Traversal` on a binary graph. Follow incidence record order, including repeated occurrences. |

For an undirected graph use `Traversal::EITHER`. Two parallel edges give two visits. An undirected loop gives two visits at its single vertex. A directed loop gives one visit in each direction, hence two with `EITHER`. Preserve the edge and both incidence identities on each graph visit. Hyperedges require an explicit binary projection first.

Match the receiver and each member field to the relation's domain using the [axis rules](../tensor-arithmetic.md#pairing-entries). Match edge data by edge identity. A reordered labelled receiver determines the output order, while the relation still determines traversal. For a positional relation use the retained positions. Never infer an identity correspondence from equal lengths alone.

### Why the initial value matters

For `F32`, set $a=2^{24}$ and visit contributions $1,-a$.

| Evaluation | Result |
| --- | ---: |
| Start at $a$, add 1, then add $-a$ | 0 |
| Start at $a$, add $-a$, then add 1 | 1 |
| Sum $1,-a$ first, then add $a$ | 1 |

The [ordinary tensor reduction](../tensor-arithmetic.md#floating-point-reductions) permits regrouping. Even a reproducible grouping can differ from the first row. Ordered neighborhood updates preserve the written scalar steps in every execution mode. Parallel work across receivers is valid. A backend may also prepare independent terms in parallel if it preserves rounding, branch selection, visit order and failures.

## Update formula

**Use a general recurrence.** For a receiving member $i$, let $s_{i,0}=a_i$. At visit $k$, the formula receives the running value and the current visit, then returns

$$
s_{i,k}=F(s_{i,k-1},v_{i,k}).
$$

The reduction returns $s_{i,d_i}$. Each update must preserve the accumulator's domain, component dtype, member type and axes. There is no implicit conversion. The formula sees earlier visits only through this running value.

For a weighted sum, use the scalar weight of the current edge and the scalar value at the neighboring vertex. Here `totals` and `values` are scalar families indexed by vertex, and `weights` is indexed by edge. The example shows the recurrence before any [normalization](#normalization).

```rust
(&mut totals)
    .result_in(SAME_OBJ)
    .ordered_neighborhood_reduction((&graph, Traversal::EITHER), |sum, visit| {
        let term = visit.edge_value(&weights)
            .scalar_multiplication(visit.neighbor_value(&values));
        sum.scalar_addition(term)
    })?
    .finish();
```

A different formula can express $s_k=2s_{k-1}+t_k$. Starting at zero with successive terms 3 and 5, this gives 3 and then 11. An ordinary sum gives 3 and then 8. Arbitrary dependence on the running value can prevent independent evaluation of terms. The expression tree exposes ordinary sums for specialization.

### Conditional updates

To leave the accumulator unchanged when a predicate is false, pass it as the second argument of [`choose`](initialization.md#building-and-evaluating). For example, use this formula with `&pairs` to sum only the finite values of neighboring members.

```rust
|sum, visit| {
    let value = visit.neighbor_value(&values);
    value.is_finite().choose(sum.scalar_addition(&value), &sum)
}
```

The caller explicitly selects the finite values here. A skipped visit still counts toward the total degree. With an initial value of 2 and neighboring values $3,+\infty,5$, the successive accumulators are $5,5,10$. An unselected addition must never execute.

To subtract a term, use `sum.scalar_subtraction(term)` directly. For `I8`, $-128-(-128)=0$, but computing the additive inverse of $-128$ first would overflow.

## Shared formula rules

- Build a symbolic expression once, as for [local arithmetic](tensors.md#local-arithmetic). Each receiver has its own running value. Field reads always see the input snapshot. Each scalar operation uses its declared dtype. Round a written multiplication before adding its result. Never implicitly combine them into a fused operation.
- A visit distinguishes the receiving member from its neighbor. Use explicit lookups such as `visit.receiver_value(&field)` and `visit.neighbor_value(&field)`. A graph visit can also access `visit.edge_value(&weights)`. A bare pair has no edge identity. Reject an incompatible field or a missing role before evaluation, including on an empty domain.
- Use a logical predicate to skip an update. Validate its expression and the alternative, then evaluate only the selected branch. A skipped visit leaves the accumulator unchanged, including signed zero. Multiplication by zero can propagate a NaN or infinity. Even adding zero can change the sign of a stored zero.
- For an unordered pair $i<j$ in the retained axis order, a caller can form $y_{ij}=c_{ij}(x_i-x_j)$ and request $+y_{ij}$ at $i$ and subtraction of $y_{ij}$ at $j$. The order identifies the two endpoints for the formula. It gives the pair no inherent direction. A receiver-specific multiplier belongs inside each term when that is the requested calculation. The caller supplies signs, coefficients and participation rules.
- Apply [atomic failure](../scalar.md#explicit-types-and-mathematical-domains) across the step. Identify the first failure in canonical output order, then visit order for that entry. Report the affected member, component and visit, with edge and incidence identity when available. A later cancellation cannot erase an integer overflow.

## Normalization

**Decision 2/2 open.** Consider a zero-initialized sum of selected edge weights divided by the total number of visits before selection. At an isolate, the caller requests zero. Given weights 6 and 10 with only 6 selected, the sum is 6 and division by the total degree gives 3. Division by the selected count would give 6. Neither denominator is implicit.

Degree is a count. The caller must explicitly request its numerical representation before division. Preserve the [dtype and exact integer division rules](values.md#conversion-and-arithmetic). A sum can succeed even when an `I8` divisor cannot represent degree 129. Integer division of a sum of 5 by degree 2 fails.

For example, start with four zero `I8` totals and undirected edges $AB,AC,BD$ of weights 2, 4 and 3. Accept all visits. The sums in $A,B,C,D$ order are $(6,5,4,3)$ and the degrees are $(2,2,1,1)$. The quotient at $A$ is 3. At $B$, $5/2$ fails with `Arithmetic` and reason `NonIntegral`. Both choices reject the entire division. They differ in which state survives.

| Choice | What happens if division fails on `SAME_OBJ` |
| --- | --- |
| A. Complete the reduction, then normalize in an explicit second step | The sums $(6,5,4,3)$ remain. Even the exact quotient at $A$ is discarded. |
| B. Accept a final expression over each completed accumulator and its neighborhood in the same operation | The original values $(0,0,0,0)$ remain. The sums are discarded. |

A follows the [ordinary step boundary](README.md#where-a-result-goes). With a matching family of explicit divisors, the next call can be `.componentwise_division(&divisors, Pairing::ALIGNED)?`. B makes the combined result atomic and adds a final expression to the operation's signature. With `NEW_OBJ`, either choice leaves the input untouched and a failed chain returns no result. A backend can optimize either form only when it preserves the promised failure behavior.

## Reference checks

- Test `I8` initial 120 with additions $20,-20$ and $-20,20$. The first order fails at the first visit. The second gives 120. Test the [separately rounded product](../tensor-arithmetic.md#rounding-in-contractions) with initial $-1$ and factors $1+2^{-13}$ and $1-2^{-13}$ in `F32`. Expect zero.
- On the path $A,B,C$ with weights 2 and 3 and values $(1,2,3)$, a zero-initialized weighted sum gives $(4,11,6)$. For two unit values and a single complex edge weight $i$, expect $(i,i)$ without conjugation. With unit values, parallel edges of weights 3 and 5 between $A,B$ and an undirected loop of weight 7 at $A$, expect $(22,8)$.
- Repeat with reordered fields, isolates, a skipped nonfinite operand, invalid indices, both destinations and a failure at a later member. Compare pair traversal with [explicit graph construction](distance-pairs.md#constructing-a-graph) in the same order.
- The [PiP branch reference](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/primitives.rs#L5-L54) has 20,003 vertices, each of degree four. Two independent calculations, one visiting input edges and one reconstructing the ordered visits at each vertex, gave identical bits for every normalized sum in both `F32` and `F64`. This verifies the example. Wishbone kernel correctness, parallel replay and performance remain untested.

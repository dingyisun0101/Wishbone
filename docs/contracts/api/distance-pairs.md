# Unordered pairs by distance

[Indexed families](objects.md#indexed-families) · [Graph records](graphs.md#records-and-queries) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

**Next-stage proposal.** Select pairs of distinct members by their distance. The current crate does not implement this call. The [comparison rule](#comparison-at-a-bound) is settled. Only [the result type](#result-type) remains open.

## Selecting a neighborhood

Let $x_i$ be the vector at visible membership position $i$ of a [family of vectors](objects.md#constructing-a-family). Given a distance $d$ and interval $J$, select

$$
P=\{\{i,j\}:1\le i<j\le n,\ d(x_i,x_j)\in J\}.
$$

For a member $i$, its neighbors are the members $j$ with $\{i,j\}\in P$. A member with no matches has an empty neighborhood. The example requests ordinary Euclidean distance strictly between zero and two.

```rust
use std::ops::Bound::Excluded;

let zero = scalar!(Real, F32, 0.0)?;
let radius = scalar!(Real, F32, 2.0)?;
let pairs = (&points)
    .result_in(NEW_OBJ)
    .unordered_pairs_by_distance(
        Distance::EUCLIDEAN,
        Excluded(&zero),
        Excluded(&radius),
    )?
    .finish();
```

Here `points` is a `Family<Vector<Real, F32>>`. Use `Included(&zero)` when distinct members at the same location should count. Use the same `std::ops::Bound` vocabulary at each end, with `Included`, `Excluded` or `Unbounded`. Bounds refer to distance itself. The caller supplies no squared threshold.

Consider members $A,B,C,D$ with one-component vectors $(0),(0),(1),(2)$ respectively. Each row gives the pairs selected by a different interval.

| Interval | Pairs |
| --- | --- |
| $(0,2)$ | $AC,BC,CD$ |
| $[0,2)$ | $AB,AC,BC,CD$ |
| $(0,2]$ | $AC,AD,BC,BD,CD$ |
| $[0,0]$ | $AB$ |

No interval admits a self-pair. The first two rows differ only in their treatment of the coincident members $A,B$.

## Inputs and identity

- Use one visible membership axis and one component axis. With multiple membership axes, explicitly [select a slice](objects.md#slicing-vectors-matrices-and-families) to specify the population. Select participating members before evaluating distances. Never interpret a member attribute as a participation flag.
- `Distance::EUCLIDEAN` means $d(x_i,x_j)^2=\sum_k\lvert x_{ik}-x_{jk}\rvert^2$. Use all visible components. For complex vectors, include both real and imaginary parts. With no components every distance is zero. Wrapping coordinates into a [periodic interval](boundaries.md#real-intervals) does not change this metric. On $[0,10)$, positions 1 and 9 have ordinary distance 8, even though the shortest periodic distance is 2.
- Each supplied numerical bound is a wrapped real scalar with the vectors' component dtype. Reject negative or nonfinite bounds, reversed endpoints and nonfinite visible components. Equal finite endpoints give a singleton only when both are included. Validate the request even with fewer than two members. Return no partial result on failure. Follow the [domain and type rules](../scalar.md#explicit-types-and-mathematical-domains).
- Retain the visible member domain, including isolates. On labelled axes retain [index identities](../indexing.md#index-module-contract). On positional axes use one-based positions in the selected view. Enumerate pairs in lexicographic order of visible positions $i<j$. This fixes traversal order without assigning direction. Reordering labelled members changes the enumeration but preserves the unordered pairs of identities.
- Use `NEW_OBJ` because a relation cannot replace the input vectors. The owned result describes the input at the time of the call. Later changes to the family leave this result unchanged. A new call must use the current values and membership.

## Comparison at a bound

**Compare the exact distance of the represented inputs.** The operation answers a membership question. It produces no rounded distance and performs no implicit dtype conversion. Values already rounded by earlier operations enter the comparison exactly as stored.

Let $S=\sum_k\lvert x_{ik}-x_{jk}\rvert^2$. Because all numerical bounds are nonnegative, the following tests are equivalent to comparing the Euclidean distance directly.

| Bound | `Included` | `Excluded` | `Unbounded` |
| --- | --- | --- | --- |
| Lower $l$ | $S\ge l^2$ | $S>l^2$ | Always passes |
| Upper $u$ | $S\le u^2$ | $S<u^2$ | Always passes |

Both tests must pass. A backend may use bounds on $S$ to decide a comparison early. If those bounds leave the answer uncertain, resolve it exactly before publishing the result. Apply the same rule to candidate elimination. Rounding, intermediate overflow, underflow and an arbitrary tolerance cannot add or remove pairs. If no eligible implementation can establish the result, report `Unsupported`.

For example, take `F32` coordinates $2^{-26}$ and 1 with $0<d<1$. The exact distance $1-2^{-26}$ lies strictly below 1. Include the pair even though the nearest `F32` distance is 1. A separate calculation that rounds the distance before filtering can therefore produce a different set.

[PiP's filter](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/src/models/particles/interactions/neighbor_list.rs#L211-L226) squares differences in the component dtype. For `F32` coordinates 0 and $2^{-100}$ the positive distance is representable, but its square rounds to zero. A filter testing that rounded square for positivity loses the pair. Wishbone includes the pair for $0<d<1$.

## Result type

**Decision 2/2 open.** Consider three members $A,B,C$ at coordinates 0, 1 and 5 with $0<d<2$. Both choices retain the isolated member $C$ and the single pair $AB$.

| Proposed result | What the caller receives | Tradeoff |
| --- | --- | --- |
| A. `UnorderedPairs` | The visible member axis and a set of distinct, unordered pairs. Each pair is identified by its endpoints. | Expresses uniqueness and excludes self-pairs in the type. Direct iteration needs no independent edge or incidence identities. Graph operations require a separate construction. |
| B. `Graph<Undirected, Binary>` | Three vertices, one edge with its own identity and two separately identified endpoint occurrences. | Reuses [neighborhood queries, attributes](graphs.md#records-and-queries) and graph serialization. The general graph type permits loops and parallel edges after edits. |

A positional axis already identifies members for A. For B, the caller needs an explicit correspondence between positions and graph vertices. A labelled axis supplies the active vertex identities directly. Neither choice exposes the candidate search or dictates a physical layout.

## Checking a search

- Compare with direct enumeration of all $i<j$ using the selected predicate. Test a zero-width interval, repeated values, empty membership, one member, zero components and the exact distance 5 between $(0,0)$ and $(3,4)$. Exercise both sides of each bound and the two `F32` examples above.
- Repeat after moving one member without changing the count, replacing membership, reordering labels and editing through a view. Reuse a search structure only while it still covers every qualifying pair. Cell widths, subdivisions and rebuild scheduling belong to the backend. A change of worker count, layout or execution device must preserve membership and canonical enumeration.
- The [12-member reference case](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/models.rs#L197-L238) uses an open upper bound of $3/4$. Recomputing every pair from its binary64 inputs gives 21 pairs initially, 14 after the first move and exclusion, and 11 after the next move. Exact rational comparison and the reference's rounded squared comparison give the same pairs on these inputs. Check the actual pairs as well as the counts. These are reference calculations. No Wishbone search kernel has been tested.

# Category assignments and exact histograms

[Indexed families](objects.md#indexed-families) · [Sampling categories](randomness.md#categories-and-exact-weights) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

[Imports](imports.md) · Use `wishbone::statistics::*` for counted assignments. Drawing the assignments from a distribution also uses `wishbone::random::*`.

A `CountedAssignment` owns a family of category assignments and maintains exact histograms. Choose the count dtype and the [axes to count over](#grouping-across-axes) at construction.

## Assignments and counts

Let $I$ be the product of the visible membership axes and $S$ the active category identities on a declared labelled axis. A [`Family<Index, N>`](randomness.md#categories-and-exact-weights) represents a function $f:I\to S$. Each member has one category. Different members may share a category. For a population $G\subseteq I$, the histogram has one entry per category in the declared order.

$$
h_G(s)=\#\{i\in G:f(i)=s\},\qquad \sum_{s\in S}h_G(s)=\#G.
$$

- Retain the category axis independently of the observed assignments. Include active categories with zero occurrences. An empty population has a zero count for every active category. Sampling still requires a valid distribution.
- Check category membership by [set identity and key](../indexing.md#index-module-contract). A key from another set is unrelated, even if printed identically. Reordering the category axis reorders the counts without changing any assignment. An integer position from `Outcome::POSITION` requires explicit resolution on its category axis before use as an identity.
- Each population has a `Vector<Real, C>` indexed by category. The caller specifies the unsigned integer count dtype $C$. Require $\#G\le\max(C)$ for each population so any category can receive all its members. Reject an insufficient dtype without silently widening it. Physical packing of labels or counts remains internal.
- A borrow observes a consistent assignment and histogram. End the borrow before editing. An [`IntegerWeights`](../randomness.md#integer-mass-and-selection) snapshot taken from the counts remains independent of subsequent edits.

## Local replacement

For categories $(A,B,C)$, replacing the second member of $(A,A,C)$ by $B$ gives $(A,B,C)$. The counts change from $(2,0,1)$ to $(1,1,1)$. Repeating the replacement leaves both unchanged.

For a member $i$ with previous category $a$ and replacement $b$, validate the address and both identities. When $a\ne b$, subtract one from $h_G(a)$ and add one to $h_G(b)$ in the affected population. Check both changes before publishing the assignment and counts together. Return the previous and current identities on change and report no change for a valid equal replacement. An invalid request returns an [error](README.md#failure-information) and leaves both unchanged. No write may bypass the invariant, including one through a view.

A replacement is a direct edit, like [writing one entry](README.md#where-a-result-goes). A maintained histogram must support local changes without a full recount per edit. Keep initial validation and reconstruction costs separate from repeated edits and reads. A [membership edit](../objects.md#coordinated-membership-changes) also changes the relevant population sizes. Check the proposed sizes and all insertions or removals before publishing any part of a grouped edit.

## Histogram ownership

Construct a `CountedAssignment` when repeated edits must keep exact counts available. An ordinary `Family<Index, N>` carries no such obligation. Choosing the count dtype at construction makes the capacity limit visible before any edits. A later read can borrow the maintained counts without a recount or another dtype choice.

For `labels: Family<Index, 2>` with membership axes in row, column order, count over columns to maintain one histogram per row.

```rust
use wishbone::statistics::*;
let counted = CountedAssignment::new(labels, U8, [2])?;
let counts_by_row = counted.borrow_histogram();
```

Construction takes ownership of the family, validates axes, category membership and capacity, and builds the counts once. On failure, return the original family with the error. The caller accesses the assignments through the counted object. Every mutable view must route edits through the same checks. Construction, borrowing and direct edits follow the [usual destination rules](README.md#where-a-result-goes).

Use `Family::new(members, [], Assignments(&categories, Values(indices)))?` to provide the initial identities explicitly. Read a frequency with `counts_by_row.read_component(Canonical([row, category]))?`. After the borrow ends, `counted.replace_member(Canonical([row, column]), &identity)?` returns `Some(Replacement { previous, current })` on change or `None` on equality. Use `Change::assignments` and `Change::counted` with `Family::edit_membership` to coordinate growth or removal across owners. Both keep the category axis intact on removal of the final member.

### Growing past the count limit

Start with 255 members and `U8` counts $(128,127)$. Inserting a member into the second category would give $(128,128)$. The insertion fails because a later reassignment could require $(256,0)$. Membership stays at 255 and the counts remain $(128,127)$. To grow, explicitly [convert](values.md#conversion-and-arithmetic) the count dtype to `U16` and retry. Conversion preserves all assigned identities. A conversion to a narrower dtype must also pass the population bound before taking effect.

## Grouping across axes

The third argument to `CountedAssignment::new` is required. As in a [family reduction](objects.md#indexed-families), specify the membership axes to count over. Identify each by [one-based position or unique role](tensors.md#structural-operations). Reject an empty selection, repeated axes and unknown or ambiguous axes.

Hold the remaining membership indices fixed to form one population $G$ per tuple of those indices. `borrow_histogram()` gives read-only access to a family of count vectors with those free axes in their original order. Counting over all membership axes yields a single vector. The category axis supplies the vector components in either case.

For the two-axis example above with categories $(A,B,C)$, `[2]` maintains the two row histograms. To maintain just the global histogram, use `CountedAssignment::new(labels, U8, [1, 2])?` at construction.

| Population | Assignments | Counts before | Counts after replacing the second entry of row 1 by $B$ |
| --- | --- | --- | --- |
| Row 1 | $(A,A,C)$ | $(2,0,1)$ | $(1,1,1)$ |
| Row 2 | $(B,B,A)$ | $(1,2,0)$ | $(1,2,0)$ |
| Both rows | All six members | $(3,2,1)$ | $(2,3,1)$ |

Each object maintains only its selected grouping. With $g$ groups and $k$ categories, the result has $gk$ logical entries. Each member belongs to one group, so a replacement changes at most two counts in that group. An empty counted axis gives each existing group a zero vector. An empty free axis yields no groups. Counting over all axes of an empty family yields one zero vector.

Check capacity per group. For two rows of 128 members, counting over columns allows `U8`. Counting over both axes requires at least `U16`. Adding a row creates another group under `[2]`. Adding a column increases the size of every row group. Validate all affected groups before publishing the edit.

## Reference checks

- Compare local changes against a fresh recount. For one to four categories and zero to five members, enumerating all assignments gives 1,798 starting states and 30,942 single replacements, including 8,286 equal replacements.
- Enumerate all $3^6$ assignments on two rows and three columns. Try each category at each position for each of `[1]`, `[2]` and `[1, 2]`. Compare all 39,366 results against fresh counts, including the groups untouched by each edit.
- Count over the second axis of a $2\times0$ family and expect two zero vectors. The same selection on a $0\times2$ family yields no vectors. Counting over both axes yields one zero vector in either case. Check that [serialization](../serialization.md#what-must-survive-a-round-trip) preserves these distinctions.
- Check category order, an inactive category, a matching key from a different set, edits through views, failure of a coordinated membership edit, and the capacity example above. Preserve zero-count categories through a checkpoint. Restore the declared identities and reject any stored histogram that disagrees with its assignments, even if the total matches.
- The [PiP branch checks](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/primitives.rs#L112-L156) cover count widths, replacement and failure atomicity. The [conserved count example](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/representation.rs#L30-L36) uses $(200,100)$ with population 300. The [Wishbone tests](../../../tests/histograms.rs) cover capacity, exact recounts, rollback and recovery. The [replay study](../../measurements/52894fd/replacement/README.md#costs) times replacements and complete recounts separately.

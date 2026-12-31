# Category assignments and exact histograms

[Indexed families](objects.md#indexed-families) · [Sampling categories](randomness.md#categories-and-exact-weights) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

**Next-stage design.** A [counted assignment](#histogram-ownership) owns its category assignments and maintains exact counts as they change. Only [grouping across axes](#grouping-across-axes) remains open. The current crate does not yet implement identity-valued families or maintained histograms.

## Assignments and counts

Let $I$ be the product of the visible membership axes and $S$ the active category identities on a declared labelled axis. A [`Family<Index, N>`](randomness.md#categories-and-exact-weights) represents a function $f:I\to S$. Each member has one category. Different members may share a category. For a population $G\subseteq I$, the histogram has one entry per category in the declared order.

$$
h_G(s)=\#\{i\in G:f(i)=s\},\qquad \sum_{s\in S}h_G(s)=\#G.
$$

- Retain the category axis independently of the observed assignments. Include active categories with zero occurrences. An empty population has a zero count for every active category. Sampling still requires a valid distribution.
- Check category membership by [set identity and key](../indexing.md#index-module-contract). A key from another set is unrelated, even if printed identically. Reordering the category axis reorders the counts without changing any assignment. An integer position from `Outcome::POSITION` requires explicit resolution on its category axis before use as an identity.
- For one population, borrow a read-only view of a `Vector<Real, C>` indexed by category. The caller specifies the unsigned integer count dtype $C$. Require $\#G\le\max(C)$ so any category can receive the entire population. For example, counts $(128,128)$ each fit `U8`, but a population of 256 requires a wider dtype. Reject an insufficient dtype without silently widening it. Physical packing of labels or counts remains internal.
- A borrow observes a consistent assignment and histogram. End the borrow before editing. An [`IntegerWeights`](../randomness.md#integer-mass-and-selection) snapshot taken from the counts remains independent of subsequent edits.

## Local replacement

For categories $(A,B,C)$, replacing the second member of $(A,A,C)$ by $B$ gives $(A,B,C)$. The counts change from $(2,0,1)$ to $(1,1,1)$. Repeating the replacement leaves both unchanged.

For a member $i$ with previous category $a$ and replacement $b$, validate the address and both identities. When $a\ne b$, subtract one from $h_G(a)$ and add one to $h_G(b)$ in the affected population. Check both changes before publishing the assignment and counts together. Return the previous and current identities on change and report no change for a valid equal replacement. An invalid request returns an [error](README.md#failure-information) and leaves both unchanged. No write may bypass the invariant, including one through a view.

A replacement is a direct edit, like [writing one entry](README.md#where-a-result-goes). A maintained histogram must support local changes without a full recount per edit. Keep initial validation and reconstruction costs separate from repeated edits and reads. A [membership edit](../objects.md#coordinated-membership-changes) also changes the relevant population sizes. Check the proposed sizes and all insertions or removals before publishing any part of a grouped edit.

## Histogram ownership

**Decision 1/2 settled.** Construct a `CountedAssignment` when repeated edits must keep exact counts available. An ordinary `Family<Index, N>` carries no such obligation. Choosing the count dtype at construction makes the capacity limit visible before any edits. A later read can always borrow the maintained counts without a recount or another dtype choice.

Construction takes ownership of the family, checks category membership and capacity, and builds the counts once. On failure, return the original family with the error. The caller accesses the assignments through the counted object. Every mutable view must route edits through the same checks. Construction, borrowing and direct edits follow the [usual destination rules](README.md#where-a-result-goes).

```rust
let counts = counted.borrow_histogram();
```

### Growing past the count limit

Start with 255 members and `U8` counts $(128,127)$. Inserting a member into the second category would give $(128,128)$. The insertion fails because a later reassignment could require $(256,0)$. Membership stays at 255 and the counts remain $(128,127)$. To grow, explicitly [convert](values.md#conversion-and-arithmetic) the count dtype to `U16` and retry. Conversion preserves all assigned identities. A conversion to a narrower dtype must also pass the population bound before taking effect.

## Grouping across axes

**Decision 2/2 open.** Consider `labels: Family<Index, 2>` with axes in row, column order and categories $(A,B,C)$. The alternatives below describe two possible signatures for the same constructor. Only one would be adopted.

| Population | Assignments | Counts before | Counts after replacing the second entry of row 1 by $B$ |
| --- | --- | --- | --- |
| Row 1 | $(A,A,C)$ | $(2,0,1)$ | $(1,1,1)$ |
| Row 2 | $(B,B,A)$ | $(1,2,0)$ | $(1,2,0)$ |
| Both rows | All six members | $(3,2,1)$ | $(2,3,1)$ |

### A. One global histogram

```rust
let counted = CountedAssignment::new(labels, U8)?;
```

Always count over all membership axes. The example maintains the three entries in the last row of the table. The full population must fit the count dtype. To maintain separate histograms for individual rows, the caller would need separate counted assignments.

### B. Explicit axes to count over

```rust
let counted = CountedAssignment::new(labels, U8, [2])?;
```

Choose one set of axes at construction. Follow [family reduction](objects.md#indexed-families) conventions. Identify each counted axis by [one-based position or unique role](tensors.md#structural-operations). Reject an empty selection, repeated axes and unknown or ambiguous axes. The free membership axes stay in their original order.

- `[2]` counts over columns. Borrow a family of count vectors indexed by row. This example maintains six count entries. Replacing one assignment updates only its row.
- `[1, 2]` counts over both axes. Borrow one vector with three entries, exactly as in A.

Maintain only the selected grouping. Each member belongs to one group, so a replacement changes at most two counts in either design. With $g$ groups and $k$ categories, the grouped result has $gk$ logical entries. A group with no members has a zero vector. An empty free axis yields no groups.

Check capacity per group. For two rows of 128 members, counting over columns allows `U8`. Counting over both axes requires at least `U16`. Adding a row creates another group under `[2]`. Adding a column increases the size of every row group. Validate all affected groups before publishing the edit.

## Reference checks

- Compare local changes against a fresh recount. For one to four categories and zero to five members, enumerating all assignments gives 1,798 starting states and 30,942 single replacements, including 8,286 equal replacements.
- For the grouped proposal, enumerate all $3^6$ assignments on two rows and three columns. Try each category at each position for each of `[1]`, `[2]` and `[1, 2]`. Compare all 39,366 results against fresh counts, including the groups untouched by each edit.
- Check category order, an inactive category, a matching key from a different set, edits through views, failure of a coordinated membership edit, and the capacity example above. Preserve zero-count categories through a checkpoint. Restore the declared identities and reject any stored histogram that disagrees with its assignments, even if the total matches.
- The [PiP branch checks](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/primitives.rs#L112-L156) cover count widths, replacement and failure atomicity. The [conserved count example](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/representation.rs#L30-L36) uses $(200,100)$ with population 300. These are reference cases. Wishbone implementation, recovery and performance remain unverified.

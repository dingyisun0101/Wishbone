# Category assignments and exact histograms

[Indexed families](objects.md#indexed-families) · [Sampling categories](randomness.md#categories-and-exact-weights) · [Coverage inventory](../pip-coverage.md#coordinates-neighborhoods-and-graphs)

**Next-stage proposal.** Preserve the exact number of members assigned to each category as the assignment changes. [Histogram ownership](#histogram-ownership) and [grouping across axes](#grouping-across-axes) remain open. The current crate does not yet implement identity-valued families or maintained histograms.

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

For a member $i$ with previous category $a$ and replacement $b$, validate the address and both identities. When $a\ne b$, subtract one from $h_G(a)$ and add one to $h_G(b)$ in the affected population. Check both changes before publishing the assignment and counts together. If counts are cached on demand, update or invalidate the cache in the same step. Return the previous and current identities on change and report no change for a valid equal replacement. An invalid request returns an [error](README.md#failure-information) and leaves both unchanged. No write may bypass the invariant, including one through a view.

A replacement is a direct edit, like [writing one entry](README.md#where-a-result-goes). A maintained histogram must support local changes without a full recount per edit. Keep initial validation and reconstruction costs separate from repeated edits and reads. A [membership edit](../objects.md#coordinated-membership-changes) also changes the relevant population sizes. Check the proposed sizes and all insertions or removals before publishing any part of a grouped edit.

## Histogram ownership

**Decision 1/2 open.** Both alternatives below start from an owned one-axis `labels: Family<Index, 1>`. They illustrate competing interfaces. Only one would be adopted.

### A. An explicit counted assignment

```rust
let counted = CountedAssignment::new(labels, U8)?;
let counts = counted.borrow_histogram();
```

The constructor takes ownership of the family, validates capacity and builds the counts once. Return the original family if construction fails. The count dtype is part of the counted object's contract. Every edit through it maintains the counts. Ordinary families need no histogram. To grow beyond the current capacity, explicitly [convert](values.md) the count dtype first. This preserves the assigned identities.

### B. A histogram borrowed from the family

```rust
let counts = labels.borrow_histogram(U8)?;
```

The family remains the only owner. The dtype applies to that observation. The backend can retain counts across reads and update them with local edits. A released borrow places no capacity restriction on a later family edit. If the backend discards the counts, the next read may require a recount. Never return a stale count or silently choose a different public dtype.

### Growing past the count limit

Start with 255 members assigned to two categories, with counts $(128,127)$. End any outstanding borrow and insert one member into the second category.

| Observable effect | A. Counted assignment with `U8` | B. Family with a previous `U8` query |
| --- | --- | --- |
| Insertion | Fails before publication | Succeeds, assuming otherwise valid |
| Current membership | 255 | 256 |
| Next `U8` observation | $(128,127)$ | Fails because the population is 256 |
| To obtain $(128,128)$ | Explicitly widen the count dtype and retry the insertion | Request a `U16` histogram |

In A, the count dtype constrains future edits. In B, it constrains only the requested read. In both designs, observing counts preserves the stored category identities.

## Grouping across axes

**Decision 2/2 open.** Consider two rows of assignments over categories $(A,B,C)$.

| Population | Assignments | Counts before | Counts after replacing the second entry of row 1 by $B$ |
| --- | --- | --- | --- |
| Row 1 | $(A,A,C)$ | $(2,0,1)$ | $(1,1,1)$ |
| Row 2 | $(B,B,A)$ | $(1,2,0)$ | $(1,2,0)$ |
| Both rows | All six members | $(3,2,1)$ | $(2,3,1)$ |

One global histogram counts the full product of membership axes. Alternatively, the caller can select which membership axes to count over, retaining the others as group indices. Counting over columns gives one histogram per row. Counting over every axis gives one vector. In the grouped case check capacity per group and retain the free axes in their original order. More groups increase the number of logical count entries.

## Reference checks

- Compare local changes against a fresh recount. For one to four categories and zero to five members, enumerating all assignments gives 1,798 starting states and 30,942 single replacements, including 8,286 equal replacements.
- Check category order, an inactive category, a matching key from a different set, edits through views, failure of a coordinated membership edit, and the capacity example above. Preserve zero-count categories through a checkpoint. Restore the declared identities and reject any stored histogram that disagrees with its assignments, even if the total matches.
- The [PiP branch checks](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/primitives.rs#L112-L156) cover count widths, replacement and failure atomicity. The [conserved count example](https://github.com/dingyisun0101/Physics-in-Parallel/blob/fae0eb8f5161e800924a5bd03590b85c18ebd2d4/tests/representation.rs#L30-L36) uses $(200,100)$ with population 300. These are reference cases. Wishbone implementation, recovery and performance remain unverified.

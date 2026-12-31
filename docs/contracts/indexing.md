# Indices and indexers

An **Index** identifies a member of a mathematical index set. A caller can define, compare and retain indices independently of any tensor. Two indices identify the same member when they belong to the same set and have equal keys. A particle labelled `B` and a detector labelled `B` belong to different sets.

An **Indexer** maps an index to a logical coordinate on an axis or across several axes. The caller can reuse an indexer wherever the same mapping applies. Storage determines how to access the value at the resulting coordinate.

## Index module contract

The [public addressing forms](api/tensors.md#indices-and-axes) share one set of rules. The Index module supplies logical coordinates and correspondences independently of numerical domains, component dtypes and physical layouts.

| Question | Owner | Example |
| --- | --- | --- |
| Which identities exist? | `IndexSet` | The particle set $P$ contains $A,B,C$. |
| Which member is this? | `Index` | The pair of set identity $P$ and key $B$ names one particle. |
| Which members appear here, and in what order? | Labelled `Axis` | Positions use $A,B$. Velocities use $B,A$. Each axis has extent two. |
| Where is this member on the specified axes? | `Indexer` | Particle $B$ occupies row 2 of positions and row 1 of velocities. |
| How is the entry accessed? | [Storage](storage.md) | The logical coordinate can refer to a stored entry or an implicit background value. |

An index set's declared order determines how `members` enumerates it. Each labelled axis specifies its own ordered active members from that set. An axis can use the full set, a subset or no members. A [family edit](objects.md#changing-membership) changes the affected axes while other users of the set keep their own memberships and orders. A positional axis needs only its extent.

For one access, resolve the address against the target's logical axes. For a view, follow its [map back to the source](#selection-and-reshaping). Storage then supplies the value or performs the permitted update. A logical coordinate can remain valid across storage changes even when every physical offset changes.

## Mathematical conventions

Use the index set of the problem. For example, a spacetime index can run over $\mu=0,1,2,3$ and a magnetic quantum number over $m=-\ell,\ldots,\ell$ for a given orbital angular momentum quantum number $\ell$. Both zero and negative indices have their declared meanings. A negative index never implicitly counts backwards from the end of an axis.

For an axis of length $n$ with no declared labels, use $1,\ldots,n$. Number flat positions from 1 in lexicographic order, with the last index varying fastest. For an $m\times n$ matrix the flat position of $A_{ij}$ is $k=(i-1)n+j$. This rule fixes the order for reshaping independently of the physical layout.

The **order** of a Wishbone tensor counts its free indices. Its **shape** lists the axis extents in sequence. A labelled axis counts the members active on that axis. Both order and shape stay fixed for that tensor. For example, $T_{ijk}$ with shape $2\times 3\times 4$ has order three. A singleton axis still counts. An axis of extent zero also counts, even though the tensor has no entries. **Matrix rank** is the dimension of the image of a matrix.

An indexed family of particle positions has a particle label and a spatial component index. Its underlying tensor has order two. Each member is a vector with one component index, however many particles the family contains.

## One identity across tensors

Consider particles `A` and `B` and spatial components `x`, `y` and `z`. The particle index `B` identifies a particle. The pair `(B, x)` belongs to the product of the particle and component sets and selects one element in each tensor.

Both tensors have shape $2\times 3$ and column order $x,y,z$. They share the component indexer and use different particle indexers.

| Tensor | Logical row order | Index | Canonical coordinate | Flat position |
| --- | --- | --- | --- | ---: |
| Position | A, B | (B, x) | (2, 1) | 4 |
| Velocity | B, A | (B, x) | (1, 1) | 1 |

Using the second row in both tensors would pair the position of B with the velocity of A. Using the shared particle index selects B in both.

## Addressing an element

The caller can specify an index directly for one operation or supply a reusable indexer. Several conventions can coexist without switching a tensor-wide mode or copying tensor values.

| Convention | Meaning | Example for the position tensor |
| --- | --- | --- |
| Canonical | One position per axis, numbered from 1 in logical axis order | (2, 1) |
| Flat | Position in the lexicographic enumeration of all entries | 4 |
| ByIndex | One identity from each declared set | `ByIndex([&b, &x])` |
| ByAxis | One position or identity per axis | `ByAxis([Identity(&b), Position(1)])` |
| Mapped | An explicit mapping from the caller's index set to logical coordinates | (B, x), or (1, 0) with explicitly zero-based indices |

Custom indexers can use arithmetic, lookup tables or caller-defined functions. They can compose, for example by mapping particle labels to rows and reversing the component order. Canonical and flat access must work without constructing or consulting a custom mapping.

## Extending an axis

A boundary map takes an integer position $z$ relative to a **visible** axis of length $n\ge1$ and returns a position on that axis. Apply it only when a calculation explicitly requests the extension. Ordinary [component addresses](api/tensors.md#component-addresses) still reject positions outside $1,\ldots,n$. Resolve a labelled member to its current position before adding a displacement. Use the mapped position to look up the resulting member. Never add a displacement to a label, flat address or storage offset.

For $n=1$ every map below gives 1. For $n>1$ use the nonnegative remainder. In the reflection rows set $r=(z-1)\bmod p$ for the stated period $p$.

| Map | Image of $z$ | Images at $z=-1,0,1,2,3,4,5$ for $n=3$ |
| --- | --- | --- |
| Periodic | $1+((z-1)\bmod n)$ | $2,3,1,2,3,1,2$ |
| Clamp | $\min(n,\max(1,z))$ | $1,1,1,2,3,3,3$ |
| Reflect without repeating endpoints | $1+\min(r,p-r)$ with $p=2(n-1)$ | $3,2,1,2,3,2,1$ |
| Reflect with repeated endpoints | $1+\min(r,p-1-r)$ with $p=2n$ | $2,1,1,2,3,3,2$ |

Compute the map using exact integer arithmetic even if forming the displaced position or period directly would overflow a machine word. An empty axis has no image. If any axis is empty, the product domain has no entries to evaluate. A request to resolve an actual position on an empty axis fails.

Apply these definitions independently along each declared axis for [joint sampling](api/randomness.md#joint-laws-on-finite-sets) and the [next-stage local operations](api/boundaries.md#discrete-boundaries). Each consumer retains its own rules for repeated images. For example, two offsets can refer to one member and still contribute two terms to a sum.

## Point selection

Divide the interval $[0,n)$ into $m$ equal subdivisions, where $1\le m\le n$. Select the source entry at the left edge of each subdivision using

$$
s(j)=1+\left\lfloor\frac{(j-1)n}{m}\right\rfloor,\qquad j=1,\ldots,m.
$$

Evaluate the floor by exact integer division, with no floating-point intermediate. Source entry $i$ covers $[i-1,i)$. This convention selects positions $1,2,4$ for $n=5,m=3$, the first position for $m=1$ and all positions for $m=n$. A different sampling convention requires a different explicit position list.

For a five-row tensor with a second axis of components, use the existing [selection API](api/tensors.md#selecting-entries).

```rust
let points = Selection([AxisSelection::members([1, 2, 4]), AxisSelection::ALL]);
let rows: Tensor<_, _, 2> = (&t)
    .result_in(NEW_OBJ)
    .extract_slice(points)?
    .finish();
```

This selects whole rows, with no interpolation, averaging or dtype conversion. If the rows are labelled $(E,C,A,B,D)$, the result retains $(E,C,B)$ in that order. For a rectangular product, supply one such list per sampled axis. Their Cartesian product selects the entries. A list of paired coordinates would be a different selection.

## Selection and reshaping

Each [structural operation](api/tensors.md#structural-operations) specifies a map $\phi$ from result indices to source indices. The map determines which entries a borrowed view accesses and the initial values of an independent result. Both forms leave the source axes intact. For a source $T$ and result $S$, the defining rule at the time of the operation is

$$
S(q) = T\bigl(\phi(q)\bigr).
$$

| Operation | How to find the source entry |
| --- | --- |
| Selection | Fix an index or restrict its range to a specified collection in the requested order. |
| Slicing | Select an arithmetic progression of indices, such as $i=2,4,6$. |
| Permutation | Undo the specified reordering of members or axes. |
| Reshaping | Find the source entry with the same flat position. Both shapes must have the same number of entries. |
| Flattening | Reshape to a single free index. |
| Broadcasting | Map several result indices to one source entry by repeating it along the specified axes. |

### Fixing an index and restricting its range

Let $r_{p i}$ denote component $i$ of the position of particle $p$. Take particles in the order $A,B,C$ and components in the order $x,y,z$. Fixing an index removes it from the free indices. Restricting its range preserves it, even for a single member.

| Selection | Free indices | Result |
| --- | --- | --- |
| Fix $p=B$ | $i$ | Three components of one vector |
| Restrict $p$ to the singleton set $\lbrace B\rbrace$ | $p,i$ | A $1\times 3$ family |
| Select particles in the order $C,A$ | $p,i$ | A $2\times 3$ family |
| Fix $p=B$ and $i=y$ | None | The scalar $r_{By}$ |

### Following an identity through a reshape

Select $C,A$ in that order and then reshape the six entries to $3\times 2$.

| Stage | Coordinate of $(A,y)$ | Flat position |
| --- | --- | ---: |
| Original $3\times 3$ family | (1, 2) | 2 |
| Selection $C,A$ | (2, 2) | 5 |
| Reshaped $3\times 2$ array | (3, 1) | 5 |

The compound index $(A,y)$ still selects the same entry through the composed indexer. The new axes acquire no particle or spatial meaning unless the caller declares it. Reshaping alone performs no change of basis.

Compose successive maps in the order needed to recover the source entry. Wishbone should simplify the composition during preparation wherever possible. [Storage](../../README.md#automatic-layout-changes) decides whether the requested access requires materialization. The same index rules apply either way.

## What remains stable

- A [physical layout change](../../README.md#automatic-layout-changes) preserves every logical coordinate, flat position and index mapping. Flat positions count logical elements, even when the underlying storage is compressed or split across buffers.
- A logical row permutation changes which particle occupies each position. Carry the particle mapping through the permutation or require a compatible replacement before using particle indices again. A positional index continues to select the specified position.
- A selection can omit a particle without changing its identity. Looking up that particle in the selection fails. The index remains usable in other tensors containing the particle.

### Reusing a mapping

For a bulk operation, use the [axis pairing rules](tensor-arithmetic.md#pairing-entries) to establish the correspondence once. Matching orders permit direct traversal. Different orders can use a prepared permutation. A kernel can consume that correspondence without comparing keys in the numerical loop. These rules require no particular lookup table or allocation.

Reuse a prepared mapping only while its source and target still satisfy the assumptions used to build it. For identity alignment, check the sets, participating axes, active members and their order. For a composed view, also check the relevant selection and transformation rules. An implementation can establish this through unchanged descriptions or revisions. Equal shapes alone are insufficient.

| Change | Effect on an existing identity alignment |
| --- | --- |
| Write new numerical values or change the physical layout | Keep the logical correspondence. Refresh storage access if necessary. |
| Reverse the logical row order of one operand | Resolve the correspondence for the new order before use. |
| Exchange one active member for another at the same extent | Recheck the identities. Reject whole-axis pairing if the active sets differ. |
| Reject a grouped family edit | The original axes and their correspondence remain valid. |
| Deserialize a snapshot | Recover shared set identities and each axis's encoded order. Validate mappings against the reconstructed axes before use. |

An explicit custom indexer follows its declared rule. For example, a rule that always selects the first row keeps selecting row 1 after a reorder. Use `ByIndex` to follow a particle through the change. Reject an incompatible supplied mapping before accessing data.

## Invalid indices and collisions

Report a mismatched index set, missing key, incompatible mapping or out-of-bounds coordinate explicitly. Apply wrapping only through an indexer that specifies it.

Distinct indices can select the same element. For example, a periodic indexer with period four maps both 1 and 5 to coordinate 1. The indices remain distinct. A reverse lookup can return a single index only when the inverse is unique. If a bulk write targets the same element more than once, require an explicit conflict rule or reject the write before changing any values.

# Mathematical objects and indexed families

The caller declares the mathematical interpretation of the data. Shape alone cannot establish the roles of the indices. Wishbone validates the interpretation and uses [tensor operations](tensor-arithmetic.md), [indexers](indexing.md) and [automatic storage](storage.md) to carry out the requested calculation. Each lower layer remains usable independently.

| Object | What the caller specifies | Example operations |
| --- | --- | --- |
| Scalar | A single numerical value with a concrete representation | Scalar arithmetic |
| Tensor | A numerical value for each tuple of indices on a fixed set of ordered axes | Selection, permutation, contraction, reduction |
| Vector | One component index | Inner and outer products |
| Matrix | A row index and a column index | Matrix multiplication, determinant for square matrices |
| Graph | Directionality, edge arity, vertex, edge and incidence identities | Incidence queries and conversion between representations |
| Family | Indices that select members and a common interpretation for each member | Selection by identity and application of a member operation across the family |

Scalars belong to the scalar layer. The tensor layer supplies the indexed data. Vector, matrix, graph and family interpretations add mathematical guarantees. A [graph](graphs.md) can combine several tensors to represent connectivity and attributes.

## Concepts module contract

**Agreed for 0.0.1.** Each concept assigns mathematical roles to the underlying data and enforces its defining rules and [explicit guarantee](api/objects.md#explicit-guarantees). The [tensor module](tensor-arithmetic.md#tensor-module-contract) handles alignment, views and numerical operations. A change of storage preserves the object's mathematical form, guarantee and identity.

| Decision | Owner | Example |
| --- | --- | --- |
| Mathematical form and axis roles | Caller constructing or borrowing the object | A matrix with row and column indices |
| Additional invariant | Caller declares `Guarantee`, the concept validates and enforces it | Symmetry under exchanging the two indices |
| Physical representation | Planner and Storage | A full buffer or one stored triangle |

The concept supplies validated facts and permitted access to the numerical layers. A backend may exploit those facts. An observed pattern, chosen kernel or successful compression can never create a guarantee or authorize a different edit.

### Operations by form

| Object | What the concept decides | What the numerical operation receives |
| --- | --- | --- |
| Vector | Which axis holds components and which operand to conjugate for an inner product | The paired component axes, conjugation choice and reduction |
| Matrix | Which axes are rows and columns, which inner axes to pair and what structure must hold | The corresponding contraction or other requested operation and its validated constraints |
| Family | Which axes select members and which belong to each member | One bulk request that pairs members by identity and keeps their axes free unless explicitly reduced |
| Graph | Which vertices, edges and incidences exist, their roles and the permitted losses of a projection | The relevant indexed numerical data and explicit aggregation rules when aggregation is requested |

For example, [the same two velocity vectors](#one-shape-two-calculations) can supply a matrix product or two separate inner products. For the family, pair particles by identity and sum over components alone. For the matrix product, keep the two particle axes independent. This distinction lets the planner choose a specialized routine without constructing a pairwise matrix just to extract its diagonal.

### Applying an edit

Determine the complete set of affected entries and records from the declared guarantees. Validate access, types, identities and constraints across that set. A borrowed object can change only entries within its writable selection. If a required change would exceed that permission, return an access error before mutation.

One public edit or calculation step has one outcome, even when it touches several tensors or records. On failure, [return the error directly](api/README.md#failure-information) with the affected member, entry or graph identity when known. Preserve the state before that step across all participants. This applies to a reflected matrix edit, a [grouped family edit](#coordinated-membership-changes) and a [graph edit](api/graphs.md#records-and-queries) that changes both topology and attributes.

### Checking a matrix edit

Start each trial with the same rows $(1,2)$ and $(2,3)$. Use the same row and column order. Repeat with dense storage and any compatible compressed representation.

| Declaration and request | Immediate result | Final entries $(A_{12},A_{21})$ |
| --- | --- | --- |
| `Guarantee::Unrestricted`, write $A_{12}=7$ | Success | $(7,2)$ |
| `Guarantee::Symmetric`, write $A_{12}=7$ | Success | $(7,7)$ |
| `Guarantee::Symmetric`, assign $A_{12}=7$ and $A_{21}=8$ together | `Err` with category `Constraint` | $(2,2)$ |

An unrestricted matrix stored in one triangle may need a [layout change](storage.md#observed-structure-and-declared-constraints) for the first trial. With sufficient resources, every compatible starting layout must produce the same logical outcome for each trial.

Repeat with the same mathematical entries, rows ordered $a,b$ and columns ordered $b,a$ over the same index set. The displayed rows are now $(2,1)$ and $(3,2)$. The [index correspondence](tensor-arithmetic.md#pairing-entries) places $A_{ab}$ at position $(1,1)$ and $A_{ba}$ at $(2,2)$. A symmetric write to $A_{ab}$ must update those two positions. The values $A_{aa}=1$ and $A_{bb}=3$ stay unchanged. Changing the physical layout must have no effect on this correspondence.

## Indexed families

A vector list is a family of vectors indexed by position. A family can also use identities such as particle labels, and its members can be scalars, matrices or tensors. For particles indexed by $a$, the following families share their particle identities.

| Family | Member selected by $a$ | Indices within the member |
| --- | --- | --- |
| Mass $m(a)$ | One scalar | None |
| Velocity $\mathbf v(a)$ | One vector | $i$ |
| Stress components $\sigma_{ij}(a)$ | One matrix of components | $i,j$ |

Fixing $a$ returns the member. [Restricting its range](indexing.md#fixing-an-index-and-restricting-its-range) preserves the family, even when only one member remains. Operations between families match members by [index identity](tensor-arithmetic.md#pairing-entries). A member operation leaves the family indices free unless the caller explicitly combines members.

Store a family of equally shaped numerical members with the same representation in one tensor. A million velocity vectors share one [operation profile and layout plan](runtime.md#choosing-a-layout-for-one-tensor). A bulk operation counts once. Selecting a borrowed member preserves its connection to the underlying tensor across the lifetime of the view.

### Changing membership

An owned family can grow or shrink along a member-selecting axis. An edit preserves the number and roles of the axes and the domain, dtype, interpretation, shape and declared guarantees of each member. Removing the last member leaves an empty family with the same member type. Borrowed families have fixed membership, even when they permit writes to member values.

For example, when a family of three-component positions grows from $N$ to $N+1$ particles, the family replaces its $N\times3$ tensor with an $(N+1)\times3$ tensor. Each tensor has a [fixed order and shape](indexing.md#mathematical-conventions). Storage can reuse compatible buffers.

Each family records its own active members on each membership axis. A surviving member keeps its declared [index identity](indexing.md#what-remains-stable) even if its position changes. Removing a particle from positions leaves its velocity and its identity in the shared index set intact. Operations that pair whole families require matching active members. The caller can explicitly select a common subset.

### Coordinated membership changes

The caller can edit one owned family independently or explicitly group edits to several owned families. A group succeeds or fails as a single operation. On success, every requested change takes effect. On failure, all participating families retain their original membership, order, identities, values and guarantees. This includes failures caused by insufficient memory. Families outside the request remain untouched, even when they share the same index set.

For example, the caller can add one particle to positions, velocities and masses together. Each family checks its own member type and constraints. The shared particle identity connects the three supplied values. Wishbone infers no physical relationship and supplies no missing values. Separate calls remain independent, so failure of a later call leaves earlier successful edits in place.

### One shape, two calculations

Consider particles $A$ and $B$ with Cartesian velocities $(3,4,0)$ and $(0,1,0)$. Taking the Euclidean inner product of each velocity with itself gives one squared speed per particle.

$$
s(a)=\sum_{i=1}^{3} v_i(a)^2,\qquad s(A)=25,\quad s(B)=1.
$$

The caller can also interpret the same entries as a matrix $V$ with particles on rows and components on columns. The matrix product compares every pair of particles.

$$
V V^{\mathsf T}=\begin{pmatrix}25&4\\4&1\end{pmatrix}.
$$

The diagonal agrees with the two squared speeds. Computing the family result directly requires no matrix of pairwise products. NSwan or another caller supplies the physical meaning and any metric required for the inner product.

## Ownership and validation

- **Owned interpretation.** Validate the requested interpretation and transfer ownership of the compatible tensor data. The object retains the underlying tensor's identity and storage.
- **Borrowed interpretation.** Validate a view of existing tensor data without copying the values. The interpretation lasts for the borrow. A mutable view must preserve the guarantees of its owner and of the view itself.

An interpretation preserves domain, dtype and shape and never assigns missing index roles. A failed validation leaves the source data intact. Reuse established guarantees for later operations while they remain valid.

## Structural constraints

Validate [the requested properties](api/objects.md#explicit-guarantees) when establishing the interpretation. For a property that pairs row and column indices, establish the [axis correspondence](tensor-arithmetic.md#pairing-entries) first. If ambiguous, require an explicit correspondence in the axis roles. Reject incompatible mappings. Reuse the established guarantee while all updates preserve it. [Structure observed by storage](storage.md#observed-structure-and-declared-constraints) alone grants no mathematical guarantee.

Every mutation, including through a borrowed view, must preserve the declared constraints. Reject an incompatible edit before changing the object. Unrestricted mutable access to the underlying tensor cannot coexist with a guarantee it could invalidate.

For a new result, retain only guarantees justified by the operation and its operands. For example, if $A$ and $B$ are symmetric matrices of the same size, then $(AB)^{\mathsf T}=BA$. The product is symmetric exactly when $AB=BA$. Without a guarantee that they commute, the product carries only the square matrix guarantee.

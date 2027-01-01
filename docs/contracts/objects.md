# Mathematical objects and indexed families

The caller declares the mathematical interpretation of the data. Shape alone cannot establish the roles of the indices. Wishbone validates the interpretation and uses [tensor operations](tensor-arithmetic.md), [indexers](indexing.md) and [automatic storage](storage.md) to carry out the requested calculation. Each lower layer remains usable independently.

| Object | What the caller specifies | Example operations |
| --- | --- | --- |
| Scalar | A single numerical value with a concrete representation | Scalar arithmetic |
| Tensor | A numerical value for each tuple of indices on a fixed set of ordered axes | Selection, permutation, contraction, reduction |
| Vector | One component index | Inner and outer products, matrix application |
| Matrix | A row index and a column index | Matrix multiplication, determinant for square matrices |
| [`UnorderedPairs`](api/distance-pairs.md#result-type) (next stage) | A family of vectors, distance and interval | Pair iteration, neighborhood queries and explicit graph construction |
| Graph | Directionality, edge arity, vertex, edge and incidence identities | Incidence queries and conversion between representations |
| Family | Indices that select members and a common interpretation for each member | Selection by identity and application of a member operation across the family |

Scalars belong to the scalar layer. The tensor layer supplies the indexed data. Vector, matrix, graph and family interpretations specify how operations use those data. A [graph](graphs.md) can combine several tensors to represent connectivity and attributes.

## Concepts module contract

Each concept assigns mathematical roles to the underlying data and enforces its defining rules. The [tensor module](tensor-arithmetic.md#tensor-module-contract) handles alignment, views and numerical operations. A change of storage preserves the object's mathematical form and identity.

| Decision | Owner | Example |
| --- | --- | --- |
| Mathematical form and axis roles | Caller constructing or borrowing the object | A matrix with row and column indices |
| [Mathematical properties](#matrix-properties) | Determined by the axes and current entries | A real diagonal matrix is also symmetric |
| [Declared matrix properties](api/objects.md#declaring-matrix-properties) | Caller declares, Concepts validates | `Property::SYMMETRIC` requires equality of paired entries at declaration time |
| Physical representation | Planner and Storage | A full buffer or a packed buffer with a reconstruction rule |

The concept supplies validated facts and permitted access to the numerical layers. A backend may exploit those facts. The caller's request determines which entries change, regardless of the kernel or layout.

### Operations by form

| Object | What the concept decides | What the numerical operation receives |
| --- | --- | --- |
| Vector | Which axis holds components, which operand to conjugate for an inner product and how matrix rows become output components | The paired axes and the requested product or contraction |
| Matrix | Which axes are rows and columns, which inner axes to pair and whether the operation applies | The requested contraction or other operation with the validated axis correspondence |
| Family | Which axes select members, which belong to each member and whether a matrix is shared | One bulk request with the shared operand or the pairing of members by identity. Keep family axes free unless explicitly reduced. |
| Graph | Which vertices, edges and incidences exist, their roles and the permitted losses of a projection | The relevant indexed numerical data and explicit aggregation rules when aggregation is requested |

For example, [the same two velocity vectors](#one-shape-two-calculations) can supply a matrix product or two separate inner products. For the family, pair particles by identity and sum over components alone. For the matrix product, keep the two particle axes independent. This distinction lets the planner choose a specialized routine without constructing a pairwise matrix just to extract its diagonal.

### Checking matrix application

For both [receivers of a matrix–vector product](api/objects.md#applying-a-matrix-to-a-vector), compute $w_i = \sum_j A_{ij} v_j$ using the supplied column-to-component correspondence. Changing the receiver never transposes or conjugates the matrix. For an update, use the original vector for every row and [commit the whole result together](tensor-arithmetic.md#updating-a-tensor-by-contraction).

Use a shared set with components $x,y$, vector $(1,2)^{\mathsf T}$ and matrix rows $(0,-1)$ and $(1,0)$. Start each trial with the original inputs.

| Trial | Expected outcome |
| --- | --- |
| Calculate with either receiver and `NEW_OBJ` | Both give $(-2,1)^{\mathsf T}$. Both inputs stay unchanged. |
| Apply the matrix to the vector with `SAME_OBJ` | The vector becomes $(-2,1)^{\mathsf T}$. Transposing the matrix would give $(2,-1)^{\mathsf T}$. Reading an overwritten component would give $(-2,-2)^{\mathsf T}$. |
| Reverse the matrix columns and their labels together | Pairing by identity still produces $(-2,1)^{\mathsf T}$. The output component order stays $x,y$. |
| Reverse the matrix rows and their labels together | `NEW_OBJ` gives $(1,-2)^{\mathsf T}$ in order $y,x$. `SAME_OBJ` fails before mutation. |
| Supply a third row $(1,1)$ for an additional output component | `NEW_OBJ` gives $(-2,1,3)^{\mathsf T}$. `SAME_OBJ` fails and the vector keeps its two original components. |

To check complex arithmetic, use a one-component complex vector with entry $1+i$ and a one-by-one complex matrix with entry $i$. Both methods must give $i(1+i)=-1+i$. Conjugating either input would change the result.

### Applying an edit

Determine the affected entries and records from the requested operation. Validate access, types, identities and operation requirements across that set. A borrowed object can change only entries within its writable selection. If a required change would exceed that permission, return an access error before mutation.

One public edit or calculation step has one outcome, even when it touches several tensors or records. On failure, [return the error directly](api/README.md#failure-information) with the affected member, entry or graph identity when known. Preserve the state before that step across all participants. This applies to a matrix assignment, a [grouped family edit](#coordinated-membership-changes) and a [graph edit](api/graphs.md#records-and-queries) that changes both topology and attributes.

### Checking a matrix edit

For each trial, give $A$ the rows $(1,2)$ and $(2,3)$ with matching row and column orders. Declare `Property::SYMMETRIC`. Run each trial internally with a full buffer and with [one stored triangle](storage.md#expanding-structured-storage).

| Request | Immediate result | Final entries $(A_{12},A_{21})$ |
| --- | --- | --- |
| Write $A_{12}=7$ | Success | $(7,2)$ |
| Write $A_{12}=7$ through a writable view that excludes $A_{21}$ | Success | $(7,2)$ |
| Assign the full block with rows $(1,7)$ and $(8,3)$ | Success | $(7,8)$ |
| Assign the full block with rows $(1,7)$ and $(7,3)$ | Success | $(7,7)$ |

The diagonal stays $(1,3)$ in every trial. Check `describe` after each edit. The first three edits break symmetry and clear the declaration. The last assignment preserves it. Declaring symmetry again on the first result must fail with `Constraint` and leave $(7,2)$ intact. If a write requires expansion and no compatible representation fits the memory budget, return `Err` with category `Resources`. Preserve both rows and the original declaration.

Repeat the first trial with rows ordered $a,b$ and columns ordered $b,a$ over the same index set. The displayed rows start as $(2,1)$ and $(3,2)$. The [index correspondence](tensor-arithmetic.md#pairing-entries) places $A_{ab}$ at position $(1,1)$ and $A_{ba}$ at $(2,2)$. Writing $A_{ab}=7$ gives rows $(7,1)$ and $(3,2)$. The entry $A_{ba}$ is still 2.

## Indexed families

A vector list is a family of vectors indexed by position. A family can also use identities such as particle labels, and its members can be scalars, matrices or tensors. For particles indexed by $a$, the following families share their particle identities.

| Family | Member selected by $a$ | Indices within the member |
| --- | --- | --- |
| Mass $m(a)$ | One scalar | None |
| Velocity $\mathbf v(a)$ | One vector | $i$ |
| Stress components $\sigma_{ij}(a)$ | One matrix of components | $i,j$ |

Fixing $a$ returns the member. [Restricting its range](indexing.md#fixing-an-index-and-restricting-its-range) preserves the family, even when only one member remains. Operations between families match members by [index identity](tensor-arithmetic.md#pairing-entries). A member operation leaves the family indices free unless the caller explicitly combines members.

Store a family of equally shaped numerical members with the same representation in one tensor. A million velocity vectors share one [operation profile and layout plan](runtime.md#choosing-a-layout-for-one-tensor). A bulk operation counts once. Selecting a borrowed member preserves its connection to the underlying tensor across the lifetime of the view.

### Assembling existing members

[`Family::from_members`](api/objects.md#constructing-a-family) takes a borrowed collection of mathematical objects. Require one object for each tuple of membership indices, in canonical order. The supplied membership axes assign the indices. A source object's own identity and operation history stay with that source. The family starts with a new identity and history.

Use the first member's logical axes as the family member axes. Require matching mathematical form, domain, dtype, order, axis roles and extents. Apply the [usual pairing rules](tensor-arithmetic.md#pairing-entries) within each member. Align shared labels in a different order by identity. Reject incompatible sets, missing entries and ambiguous matches. Preserve component bits and any valid matrix declarations for each member. Never convert, reshape or broadcast a member to make it fit.

If the collection is empty, the membership axes must describe zero members. Accept it only when the member type supplies the complete member description. If any component axis is unknown, return an error. [Direct construction](api/objects.md#constructing-a-family) can supply these axes explicitly.

On failure, expose no partial family and leave every input intact. On success, the caller can drop all source objects immediately. The result has the same independence as a family built directly from the [corresponding values](api/workloads.md#assembling-particle-velocities).

### Matching family axes

For [partial sharing](api/objects.md#sharing-across-family-axes), consider only membership axes. A time index and a component index play different roles even when their sets coincide.

1. Match every membership axis of the argument to a distinct membership axis of the receiver by shared `IndexSet` identity. Require exactly one such assignment. Never infer a match from equal extents, label text or physical positions.
2. On each matched axis, check that the active members agree and [align by identity](tensor-arithmetic.md#pairing-entries) if their orders differ. Reject missing or extra members before mutation. A singleton axis still participates in this check.
3. For each tuple of receiver indices, use the matched indices in the argument's axis order. Reuse that argument member over all unmatched receiver axes. Never introduce an extra result axis by inference.

If no unique assignment exists, reject the inferred pairing. For example, when two receiver axes use the same particle set, a particle index alone cannot choose between them. The ordinary [positional pairing rule](tensor-arithmetic.md#pairing-entries) still applies to corresponding unlabelled axes when no partial sharing is needed.

For [matrix application](api/objects.md#applying-a-matrix-to-a-family-of-vectors), tell the planner which axes match, how their members correspond and which axes share each matrix. A single matrix is shared across every membership axis. A change of physical layout preserves the mapping.

### Changing membership

An owned family can grow or shrink along a member-selecting axis. An edit preserves the number and roles of the axes and the domain, dtype, interpretation and shape of each member. Removing the last member leaves an empty family with the same member type. Borrowed families have fixed membership, even when they permit writes to member values.

For example, when a family of three-component positions grows from $N$ to $N+1$ particles, the family replaces its $N\times3$ tensor with an $(N+1)\times3$ tensor. Each tensor has a [fixed order and shape](indexing.md#mathematical-conventions). Storage can reuse compatible buffers.

Each family records its own active members on each membership axis. A surviving member keeps its declared [index identity](indexing.md#what-remains-stable) even if its position changes. Removing a particle from positions leaves its velocity and its identity in the shared index set intact. Operations that pair whole families require matching active members on each paired axis. The caller can explicitly select a common subset.

### Coordinated membership changes

The caller can edit one owned family independently or explicitly group edits to several owned families. A group succeeds or fails as a single operation. On success, every requested change takes effect. On failure, all participating families retain their original membership, order, identities and values. This includes failures caused by insufficient memory. Families outside the request remain untouched, even when they share the same index set.

For example, the caller can add one particle to positions, velocities and masses together. Each family checks the type and axes of its own member. The shared particle identity connects the three supplied values. Wishbone infers no physical relationship and supplies no missing values. Separate calls remain independent, so failure of a later call leaves earlier successful edits in place.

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

- **Direct construction.** [`Vector::new`, `Matrix::new`](api/objects.md#construction-and-access) and [`Family::new`](api/objects.md#constructing-a-family) create an independent object from the supplied axes and contents. Validate the [initial values](api/values.md#standalone-storage), fixed extents, axis roles and any declared matrix properties before returning it. Use the same logical indexing and scalar rules as the equivalent tensor. The caller supplies no intermediate tensor.
- **Owned interpretation.** Validate the requested interpretation and transfer ownership of the compatible tensor data. The object retains the underlying tensor's identity and operation history. Only the planner selects the physical layout under the [usual conversion rules](storage.md#adapting-to-requests).
- **Borrowed interpretation.** Validate a view of existing tensor data without copying the values. The interpretation lasts for the borrow. A mutable view can update only its selected entries. Wishbone can change storage to support the edit while preserving the view's mapping.

An interpretation preserves domain, dtype and shape. The only axis of a vector holds its components. Supply the roles explicitly when interpreting a tensor as a matrix or family. A failed validation leaves the source data intact.

### Checking the constructors

Compare the [direct, owned tensor and borrowed forms](api/workloads.md#dense-linear-algebra) using identical axes, values and declarations. Verify component bits, ordered index identities and the results of the same calculation. Direct construction gives each object a fresh identity. Check that `from_tensor` followed by `into_tensor` preserves the original tensor's identity and history.

For a failed declaration, use rows $(1,2)$ and $(3,4)$ with positional axes. Both direct construction and `Matrix::from_tensor` with `Property::SYMMETRIC` must report `Constraint`. Recover the original tensor from the latter error and check that its entries and identity are unchanged. A failed `Matrix::borrow` must leave the owner unchanged.

For a vector, use a component axis of length three. Reject two supplied values and reject an order-two tensor of shape $3\times1$ as a vector. With three entries, compare direct construction with `Vector::from_tensor` and `Vector::borrow` in component order.

## Matrix properties

Properties can overlap. For example, a real diagonal matrix is symmetric, upper triangular and lower triangular. Wishbone can store it in full, by diagonal or as [one triangle](storage.md#reconstructing-omitted-entries). Changing that representation leaves every mathematical property intact.

The dimensions determine whether a matrix is square. For a square matrix with paired axes, the entries determine whether it is diagonal, triangular, symmetric or Hermitian. An edit can change any of these value-dependent properties while the matrix keeps its row and column axes, domain, dtype and identity. For example, writing a nonzero off-diagonal entry to a diagonal matrix is valid. A Hermitian matrix can acquire a nonreal diagonal entry and cease to be Hermitian.

A property remains unknown until construction, a calculation or a check establishes whether it holds. Storage alone cannot establish it. An operation that requires a property must establish it for the current input or [report an error](api/README.md#failure-information). For example, a determinant requires a square matrix. When a property pairs rows and columns, first establish their [correspondence](tensor-arithmetic.md#pairing-entries). Require an explicit mapping if the pairing is ambiguous. Never infer exact structure from an approximate comparison.

Check each [explicit declaration](api/objects.md#declaring-matrix-properties) when the caller makes it. Reuse a valid proof where available. `Property::GENERAL` says nothing about which properties actually hold. The planner may use other verified facts internally without changing the caller's declarations.

After a successful edit, retain declarations that still hold. Use the changed entries or the operation's mathematical rules to check them where possible. Invalidate affected facts before any dependent operation can use them, including after edits through views. An unchecked assumption can never qualify a kernel. If a step fails, restore the declarations along with the values.

For example, start with a real diagonal matrix and declare both `Property::DIAGONAL` and `Property::UPPER_TRIANGULAR`. Write a nonzero entry above the diagonal. Only `Property::UPPER_TRIANGULAR` remains declared, regardless of whether storage changed.

For a [matrix slice](api/objects.md#slicing-vectors-matrices-and-families), inherit only declarations proved by the selection. A principal submatrix retains corresponding rows and columns. Positional axes must select the same sequence of positions in their immediate parent. Labelled axes must select the same identities, paired by index. A principal submatrix preserves declared symmetry, Hermitian symmetry and diagonality. The same rule applies to [next-stage skew symmetry and zero diagonal](api/structured-matrices.md#checks-across-operations), even if the principal selection changes the order. Preserve upper or lower triangularity when the selected row order also respects the parent's order after pairing. A nonprincipal block starts with `Property::GENERAL`. Slicing never scans entries to discover extra declarations.

For example, take a symmetric matrix with rows ordered `[a, b, c]` and columns ordered `[c, a, b]`. The block `Block(1..=2, 2..=3)` retains `[a, b]` on both axes and inherits symmetry. The block `Block(1..=2, 1..=2)` pairs rows `[a, b]` with columns `[c, a]`, so it carries no symmetry declaration. Edits through nested writable slices update the declarations of each enclosing matrix, even through a block that carries no declarations of its own.

Check which properties follow from a calculation before reusing them. In exact arithmetic, for symmetric matrices $A$ and $B$ of the same size, $(AB)^{\mathsf T}=BA$. Their product is symmetric only if they commute. Use a general representation whenever the computed entries require it.

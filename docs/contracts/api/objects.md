# Mathematical objects

[Wishbone contracts](../README.md) · [Public API](README.md)

Use a mathematical interpretation when the axes have specific roles. An $N\times3$ tensor can describe a matrix or an indexed family of three-component vectors. Only the caller can choose. The [object contract](../objects.md) defines how these roles affect operations.

## Construction and access

Use `new` to build a vector or matrix directly, `from_tensor` to take ownership of an existing tensor, or `borrow` to work through a view. All three are [direct actions](README.md#where-a-result-goes). Each matrix constructor takes an explicit [property declaration](#declaring-matrix-properties).

| Starting point | Vector | Matrix |
| --- | --- | --- |
| Axes and initial values | `Vector::new(components, values)?` | `Matrix::new(rows, columns, values, Property::GENERAL)?` |
| Owned tensor | `Vector::from_tensor(data)` | `Matrix::from_tensor(data, roles, Property::GENERAL)?` |
| Tensor view | `Vector::borrow(view)` | `Matrix::borrow(view, roles, Property::GENERAL)?` |

For `new`, pass one [`Axis`](tensors.md#indices-and-axes) for the components of a vector or two axes for the rows and columns of a matrix. Argument position supplies each role. Reject conflicting roles. A successful call creates an independent object.

Initialize the entries with [`Fill`, `Values` or `Exceptions`](values.md#standalone-storage) using wrapped scalars. Supply one value per component or matrix entry when using `Values`. Follow component order for a vector and row order for a matrix, with the column index varying fastest. The typed entries or expected result must determine the [domain and dtype](README.md#domain-and-dtype), including for empty inputs.

A vector uses the sole axis of an order-one tensor for its components. Rust checks the order, so `Vector::from_tensor` and `Vector::borrow` return the vector directly. For an order-two matrix, specify which axis gives rows and which gives columns. An invalid role assignment or property returns an error. An unsuccessful owned interpretation returns the tensor with that error.

Both interpretations preserve domain, dtype, axes and logical values. The owned form retains [identity and operation history](../objects.md#ownership-and-validation). The borrowed form retains the view's lifetime and permissions.

List roles in the source's axis order. With `[Role::COLUMN, Role::ROW]` the second source axis supplies rows. A family may interleave membership and component axes. The interpreted tensor exposes membership axes in source order followed by components, with rows before columns. Borrowing only changes how coordinates are read. Taking ownership can require allocating a reordered payload.

The following operations are common to vectors, matrices and [families](#indexed-families).

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `describe` | — | Underlying tensor identity, scalar type, roles, shape and current declarations for a matrix |
| `as_tensor` | — | A read view of the same data |
| `into_tensor` | — | Consume the owned wrapper and return its tensor. |
| `read_component`, `write_component`, `write_slice` | Same arguments as the [tensor methods](tensors.md#tensors) | Read entries or apply checked edits in the object's logical coordinates |
| `borrow_slice` | Selection | Borrow the same type with every axis retained. |
| `extract_slice` | Selection | `NEW_OBJ` only. Keep an independent object of the same type. |
| `copy` | — | `NEW_OBJ` only. An independent owned object preserving the declared interpretation. |

Use `convert(dtype)` to change the component type of an entire vector, matrix or family. The domain and axes remain fixed. An independent result may come from a borrow. To retain the object identity, consume the complete owner and rebind it. For example, `let positions = positions.result_in(SAME_OBJ).convert(F64)?.finish();` preserves the family's identity. A conversion error returns the unchanged input in `Failed::input`. Matrix properties are checked against the converted values.

### Slicing vectors, matrices and families

A row of an $m\times n$ matrix is a $1\times n$ matrix. A column is an $m\times1$ matrix. A block with one row and one column is a $1\times1$ matrix. Use `read_component` to obtain the scalar at that position.

| Selector | Meaning |
| --- | --- |
| `Row(Position(2))` | Keep the second visible row and all columns. |
| `Column(Identity(&sensor))` | Keep all rows and the column identified by the declared index. |
| `Block(2..=4, 3..=6)` | Keep rows 2 through 4 and columns 3 through 6, including both endpoints. |
| `2..=4` on a vector | Keep three components in a vector. |

Use one-based positions. Both `Row` and `Column` accept `Position` or `Identity`. Inclusive ranges run forward. Use [axis selections](tensors.md#selecting-entries) for steps, reverse order or a list of indices.

For a mutable matrix `a` with at least two rows and three columns, the borrowed row below shares its entries with `a`. The saved column keeps its own values throughout the edit.

```rust
let saved = (&a)
    .result_in(NEW_OBJ)
    .extract_slice(Column(Position(3)))?
    .finish();

let mut row = (&mut a).borrow_slice(Row(Position(2)))?;
row.write_component(Canonical([1, 3]), replacement)?;
a.write_slice(Column(Position(3)), &saved, Conflict::REJECT)?;
```

The final call restores the column. Replacement values must align with the selected axes and match the domain and dtype. A wrapped scalar fills all selected entries. Failed writes leave the source and declarations intact.

A typed borrow or extraction keeps every axis, including a singleton. To remove an axis, use `AxisSelection::fix` on the [tensor view](tensors.md#selecting-entries). To borrow a whole member of a family, use [`borrow_member`](#indexed-families).

A principal submatrix inherits symmetry, Hermitian symmetry and diagonality when declared on its parent. Triangularity also requires the original paired order. [Matrix properties](../objects.md#matrix-properties) explains how matching works for labelled and positional axes.

### Declaring matrix properties

The caller declares [mathematical properties](../objects.md#matrix-properties) of the current matrix. Wishbone checks them against the axes and values. The runtime chooses storage automatically. The matrix API exposes no layout argument or setter.

| Call | Meaning |
| --- | --- |
| `Matrix::new(rows, columns, values, Property::GENERAL)?` | Make no special declaration. Any matrix with valid roles qualifies. |
| `Matrix::new(rows, columns, values, Property::SYMMETRIC)?` | Check $A=A^{\mathsf T}$ under the row and column correspondence. |
| `Matrix::new(rows, columns, values, Property::DIAGONAL)?` | Check that all entries off the diagonal are zero. |
| `Matrix::new(rows, columns, values, Property::HERMITIAN)?` | Check $A=A^\dagger$, including its real diagonal. |
| `Matrix::from_tensor(data, roles, Property::HERMITIAN)?` | Check the same property on an existing owned tensor. |
| `Matrix::borrow(view, roles, Property::HERMITIAN)?` | Check the same property on the selected entries. |
| `matrix.declare_properties(Property::SYMMETRIC)?` | Check and record symmetry on an existing matrix. |
| `matrix.declare_properties(Property::GENERAL)?` | Clear the explicit declarations. The entries stay unchanged. |

Pass the properties directly. Several can hold at once. `declare_properties` checks all the requested properties before replacing the current set. `Property::GENERAL` denotes the empty set. A declaration on a borrowed view applies only to that interpretation. Edits through the view also update any affected declarations on the owner. Use `describe` to see which declarations remain active.

A false declaration returns [`Err` with category `Constraint`](README.md#failure-information) with the conflicting entries when known. Keep the input, values and previous declarations intact. Declaring symmetry never averages or mirrors entries. A numerical transformation requires a separate calculation with `result_in`.

[Paired declarations](structured-matrices.md) include `Property::SKEW_SYMMETRIC` and `Property::ZERO_DIAGONAL`. Declare a [strict triangle](structured-matrices.md#strict-triangles-after-an-edit) by pairing upper or lower triangularity with a zero diagonal. Each declaration survives edits independently.

### Editing a matrix

A declaration describes the current values. A valid edit can break symmetry. Wishbone then drops the symmetry declaration, keeps the matrix type and [preserves the operation history](../runtime.md#independent-matrix-edits). If symmetry returns, the caller can declare it again. Redeclaring symmetry does not force recompression. Changing storage alone never changes a declaration.

A `write_component` to $A_{12}$ leaves $A_{21}$ unchanged. To change both, write each one explicitly or use `write_slice` on a block containing both. The same rule applies to a writable view and to a matrix selected from a family. Wishbone [expands storage automatically](../storage.md#expanding-structured-storage) when needed. See the [matrix edit examples](../objects.md#checking-a-matrix-edit).

## Products and reductions

Use [`result_in` and `finish()`](README.md#where-a-result-goes) around each calculation. For vectors, matrices and families, `componentwise_addition`, `componentwise_subtraction`, `componentwise_multiplication`, `componentwise_division`, `scalar_multiplication`, `scalar_division`, `additive_inverse` and `complex_conjugate` use the [tensor arguments](tensors.md#arithmetic) and require either destination. `SAME_OBJ` preserves the receiver's type and axes. Either destination can produce a result with different [matrix properties](../objects.md#matrix-properties) from its inputs.

All operations in this table support `NEW_OBJ`. The two normalization operations also accept `SAME_OBJ`, as do shape-preserving calls to `matrix_vector_product`, `matrix_multiplication` and `cross_product`. For a cross product, supply three components in a right-handed basis. The receiver defines their order, including when you have reordered its axes. Align the argument to that order. The complex extension is bilinear, without conjugation. A scalar result is always a wrapped `Scalar`.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| Vector | `euclidean_norm` | — | Euclidean length as a real scalar in the original component dtype |
| Vector | `euclidean_normalization` | — | Divide the vector by its finite nonzero Euclidean length. |
| Matrix | `frobenius_norm` | — | Square root of the sum of the squared magnitudes of all entries, in the original real component dtype |
| Matrix | `frobenius_normalization` | — | Divide the matrix by its finite nonzero Frobenius norm. |
| Vector | `cross_product` | Other vector, pairing | Three-component vector in receiver order |
| Matrix | `diagonal` | Row-to-column pairing | Diagonal vector in row order with matching column identities |
| Vector | `inner_product` | Other vector, pairing, inner product convention | Scalar. Use `InnerProduct::EUCLIDEAN` for real components or specify the conjugated operand for complex components. |
| Vector | `outer_product` | Other vector, conjugation choice | New matrix. The left component axis supplies rows and the right supplies columns. |
| Vector | `matrix_vector_product` | Matrix, pairing | [Apply a matrix to the receiving vector](#applying-a-matrix-to-a-vector) to obtain $A v$. |
| Matrix | `matrix_multiplication` | Vector or matrix, correspondence of inner axes | Vector or matrix, respectively. Pair the left columns with the right component or row axis. |
| Matrix | `transpose` | `Transpose::PLAIN` or `Transpose::CONJUGATE` | Independent matrix with exchanged axis roles and the requested conjugation. |
| Matrix | `trace` | Row-to-column correspondence | Scalar obtained by summing paired diagonal entries |
| Matrix | `determinant` | — | Scalar in the specified row and column orders. Require a square matrix and supported arithmetic. |

For $A B$, the result takes its rows from $A$ and its columns from $B$. To update $A$ with `SAME_OBJ`, the result must preserve its [ordered axes and roles](tensors.md#contraction-destinations), including the identities and order of its columns.

To borrow a plain transpose without computing a new matrix, take a read view with `as_tensor`, then use `Matrix::borrow(view, [Role::COLUMN, Role::ROW], Property::GENERAL)?`. If you already exchanged the axes with [`permute`](tensors.md#structural-operations), use `[Role::ROW, Role::COLUMN]` instead.

Conjugation choices for an outer product are `Conjugation::NEITHER`, `Conjugation::LEFT` and `Conjugation::RIGHT`. A metric or a change of basis supplied by a scientific application must appear explicitly in the calculation.

### Applying a matrix to a vector

Both methods compute $A v$. The receiver determines which object the caller can update. Use the same [pairing](../tensor-arithmetic.md#pairing-entries) in both forms, from the columns of $A$ to the components of $v$. The row indices of $A$ become the component indices of the result in row order.

| Call | Effect |
| --- | --- |
| `(&a).result_in(NEW_OBJ).matrix_multiplication(&v, pairing)?.finish()` | Return an independent vector. A matrix receiver cannot take a vector result with `SAME_OBJ`. |
| `(&v).result_in(NEW_OBJ).matrix_vector_product(&a, pairing)?.finish()` | Return an independent vector, keeping both operands unchanged. |
| `(&mut v).result_in(SAME_OBJ).matrix_vector_product(&a, pairing)?.finish()` | Update the vector, retaining its identity and operation history. The matrix stays read-only. |

The matrix and vector must match in domain and dtype. For `SAME_OBJ`, the resulting component axis must [match the vector's original axis](tensors.md#contraction-destinations) after interpreting rows as components. A different component set or member order requires `NEW_OBJ`, even for a square matrix. See [the rotation example](../../readme/result-in.md#how-do-i-rotate-a-vector).

## Indexed families

An owned `Family` has [variable membership and a fixed member type](../objects.md#changing-membership). A borrowed family has fixed membership. Callers may edit one family independently or [group several edits](../objects.md#coordinated-membership-changes) so they succeed or fail together.

| Operation | Arguments | Result |
| --- | --- | --- |
| `edit_membership` | One or more explicit membership changes | Apply all changes together. Return success or an error with every participating family unchanged. |
| `borrow_member` | One address on the family axes | One scalar or a borrowed member with its declared interpretation. Write access is checked. |
| `borrow_members` | Selection on family axes | A borrowed family over the remaining family axes, or one member when all are fixed |
| `reduce` | Reduction, selected family axes | `NEW_OBJ` only. Combine matching member components across those axes. Return a family if family axes remain or a single result otherwise. |

For next-stage [category assignments](randomness.md#categories-and-exact-weights), use [`CountedAssignment::new(labels, U8, [2])`](histograms.md#grouping-across-axes) to maintain exact counts over the second membership axis. The free axes index the count vectors.

Address one member with `Canonical`, `ByIndex` or `ByAxis` on the membership axes. The member's own axes stay free. A scalar member read returns a value. A vector or matrix member keeps its mathematical interpretation.

```rust
let velocity = velocities.borrow_member(ByIndex([&time, &particle]))?;
let y = velocity.read_component(Canonical([2]))?;
```

To retain all particles at one time, pass `Selection([AxisSelection::fix(&time), AxisSelection::ALL])` to `borrow_members` with the required access. To address a single component directly, include every membership and component axis. For example, `velocities.read_component(ByAxis([Identity(&time), Identity(&particle), Position(2)]))?` reads the same value as the two calls above. For `borrow_slice`, `extract_slice` and `write_slice`, supply a selection on all visible axes. A slice retaining one time, one particle and two components remains a family of vectors. For example, the following result has shape $1\times1\times2$.

```rust
let sample = (&velocities)
    .result_in(NEW_OBJ)
    .extract_slice(Selection([
        AxisSelection::members([&time]),
        AxisSelection::members([&particle]),
        AxisSelection::range(1, 2, 1),
    ]))?
    .finish();
```

The expected type describes the free axes of the result. A dot product over components leaves a family of scalars. Reducing its last membership axis then produces a scalar.

```rust
let speeds_squared: Family<Scalar<Real, F64>, 1> = (&velocities)
    .result_in(NEW_OBJ)
    .inner_product(&velocities, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
    .finish();
let total: Scalar<Real, F64> = (&speeds_squared)
    .result_in(NEW_OBJ)
    .reduce(Reduction::SUM, [1])?
    .finish();
```

Here `velocities` has one membership axis. The second type parameter of `Family` counts all backing tensor axes, including the member axes.

### Constructing a family

The membership axes identify the members. The remaining axes describe one member. For example, in a family of velocities, `particles` identifies a particle and `components` gives the coordinate order of its vector. Each constructor is a direct action and needs no `result_in`.

| Starting point | Call | Ownership |
| --- | --- | --- |
| Axes and initial values | `Family::new(particles, components, values)?` | Create an independent family from wrapped values. |
| Existing scalar, vector or matrix members | `Family::from_members(particles, &vectors)?` | Copy values into an independent family. Pair inner axes by identity. Preserve each matrix’s surviving declarations separately. |
| Owned tensor | `Family::from_tensor(data, roles)?` | Take ownership and retain the tensor's identity and operation history. Return the original tensor with the error on failure. |
| Tensor view | `Family::borrow(view, roles)?` | Retain the view's lifetime and permissions. Changes through a writable view reach the owner. |

For direct construction, specify the member type when the inputs leave its mathematical interpretation open.

```rust
let velocities: Family<Vector<Real, F64>> =
    Family::new(particles, components, values)?;
```

Supply one membership axis or several in order. For `new`, describe the member's axes and supply [initial contents](values.md#standalone-storage). In `Values`, list members in [canonical order](../indexing.md#mathematical-conventions) with the last membership index varying fastest. Within each member, follow its own logical entry order. For an existing tensor or view, `roles` assigns each axis exactly one role in the family or the member. A scalar member has no component axes.

If the vectors already exist, supply one per membership position in the same canonical order.

```rust
let velocities = Family::from_members(particles, &vectors)?;
```

The first vector sets the component order. Wishbone [aligns compatible vectors by index identity](../objects.md#assembling-existing-members) and rejects a domain or dtype mismatch. Assembly can copy values. Editing the family leaves the original vectors unchanged and editing those vectors leaves the family unchanged.

For an empty vector family, use `new` with an empty particle axis, the component axis and empty values. An empty list of vectors alone cannot supply the component indices.

### Independent and grouped edits

Use `Family.edit_membership` for one family or several. Each change names the owned family, its membership axis, insertions with their values and removals by identity. The caller supplies exclusive access to each target. As with `write_component`, this is a direct edit and takes no calculation destination.

Use the same `Index` across targets to add or remove the same member. Targets can have different domains, dtypes, member shapes and logical orders. Validate each value against its own family. If a family has several membership axes, inserting one index on an axis supplies a complete slice over the others. For example, adding a time point to a time-by-particle family requires one value for every current particle.

Reject duplicate insertions, unknown removal targets, incompatible values and conflicting requests. An [error](README.md#failure-information) identifies the affected family and index when known. After success, apply the usual [alignment rules](../tensor-arithmetic.md#pairing-entries) to the updated memberships. See the [independent](workloads.md#changing-particle-membership) and [grouped](workloads.md#adding-a-particle-to-several-families) particle examples.

### Member arithmetic

The [distance selection](distance-pairs.md) compares distinct vector members within one family. Use `NEW_OBJ` to obtain `UnorderedPairs` over the visible membership axis, including members with no neighbors.

Use a member's mathematical methods on the family to apply them to all members. Family arithmetic retains all family axes unless the caller reduces them. The caller selects the destination once for the whole family. A member method that supports `SAME_OBJ` can update a family only when it preserves the member type and axes. Individual matrices can gain or lose symmetry independently.

The next-stage [`ordered_neighborhood_reduction`](neighborhood-reductions.md) starts from each member's current value. A subsequent [division by degree](neighborhood-reductions.md#normalization) uses a separate operation in the same chain.

For a family, `memberwise_l2_norm` returns one real scalar per member. Each scalar member contributes its absolute value, each vector its Euclidean norm and each matrix its Frobenius norm. `memberwise_l2_normalization` divides each member by its own norm. To take a single norm across the entire family, use `as_tensor()` and `frobenius_norm`. A zero or nonfinite norm in any one member rejects the entire normalization step. Norms and normalization currently require `F32` or `F64` components. Convert explicitly to use them with other inputs.

Pair corresponding families by member identity before pairing component indices. For example, `inner_product` on two corresponding families of vectors returns a family of scalars. `matrix_multiplication` on corresponding families of matrices and vectors returns a family of vectors. A single scalar supplied to `scalar_multiplication` gives every member the same factor.

#### Lengths and directions with zero members

The zero vector has length zero and no unit direction. If an application wants to keep zero vectors in the output, explicitly select the members to normalize. For example, let `vectors` be a mutable `Family<Vector<Real, F64>, 2>` with one membership axis and members $(3,4)$, $(0,0)$ and $(0,-2)$. Compute the lengths before changing the vectors.

```rust
let lengths: Family<Scalar<Real, F64>, 1> = (&vectors)
    .result_in(NEW_OBJ)
    .memberwise_l2_norm()?
    .finish();

let mut selected: Family<Vector<Real, F64>, 2, ViewMut<'_, Real, F64, 2>> =
    (&mut vectors).borrow_members(
        Selection([AxisSelection::members([1, 3])]),
    )?;
(&mut selected)
    .result_in(SAME_OBJ)
    .memberwise_l2_normalization()?
    .finish();
```

The lengths are $(5,0,2)$. The family now contains $(0.6,0.8)$, $(0,0)$ and $(0,-1)$. The second member kept its original entries because the caller excluded it. An unselected nonzero member would also remain unchanged.

For data-dependent membership, derive the selection from the measured lengths. Check for nonfinite lengths separately so a failed comparison cannot silently discard an invalid member. If a selected length is zero or nonfinite, the entire normalization step fails and the previously computed lengths remain available.

#### Sharing across family axes

When a family argument has fewer membership axes than the receiver, Wishbone shares its members over the remaining receiver axes if [index identities give a unique match](../objects.md#matching-family-axes). The result keeps the receiver's membership axes in their original order. The same rule applies to both destinations.

For velocities $v(t,p)$ indexed by time and particle, one rotation per particle $R(p)$ gives $w(t,p)=R(p)v(t,p)$ at every time. Pass the rotation family directly to `matrix_vector_product`. The time axis needs no extra argument.

An absent axis allows sharing. An axis present in both families requires the same active members, even when one side has only one member. Equal lengths or equal labels alone cannot identify a shared axis. An ambiguous match fails before mutation. General [tensor broadcasting](tensors.md#structural-operations) remains explicit.

#### Applying a matrix to a family of vectors

The argument to [`matrix_vector_product`](#applying-a-matrix-to-a-vector) determines which matrix acts on each vector. The `pairing` argument matches matrix columns to vector components in every case.

| Argument | Result for a velocity $v(t,p)$ |
| --- | --- |
| A single `Matrix` | $A v(t,p)$ for all times and particles |
| A matrix family indexed by particle | $A(p)v(t,p)$ with each particle's matrix shared across time |
| A matrix family indexed by time | $A(t)v(t,p)$ with each time's matrix shared across particles |
| A matrix family indexed by time and particle | $A(t,p)v(t,p)$ with a matrix for each pair |

Pass one matrix to rotate every velocity in the same way.

```rust
(&mut velocities)
    .result_in(SAME_OBJ)
    .matrix_vector_product(&rotation, pairing)?
    .finish();
```

Pass a family of matrices to use each particle's own rotation.

```rust
(&mut velocities)
    .result_in(SAME_OBJ)
    .matrix_vector_product(&rotations, pairing)?
    .finish();
```

Both forms also support `NEW_OBJ`. A family containing just one matrix still pairs by identity. To share that matrix across all particles, pass the matrix obtained with `borrow_member`.

Each call is [one bulk operation](../backends.md#applying-matrices-across-a-family). An error in any member fails the entire step. See the [particle rotation walkthrough](workloads.md#rotating-particle-velocities) and [the same operation at two times](workloads.md#sharing-rotations-across-time).

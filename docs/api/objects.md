# Mathematical objects

[Public API](README.md) · Review draft

Use a mathematical interpretation when the axes have specific roles. An $N\times3$ tensor can describe a matrix or an indexed family of three-component vectors. Only the caller can choose. The [object contract](../objects.md) gives the mathematical guarantees.

## Construction and access

`Vector`, `Matrix` and `Family` share these method names. The receiving type declares the interpretation and retains the tensor's [domain and dtype](README.md#domain-and-dtype). For example, a `Tensor<Complex, F64, 2>` with row and column roles can supply a `Matrix<Complex, F64>`.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Owned tensor, roles, constraints | Validate and transfer the tensor into the requested object. Return the input with the error on failure. |
| `borrow` | Read or writable tensor view, roles, constraints | A validated interpretation with the lifetime and access of the view |
| `describe` | — | Underlying tensor identity, scalar type, roles, shape and established constraints |
| `as_tensor` | — | A read view of the same data |
| `into_tensor` | — | Consume the owned wrapper and return its tensor. The caller explicitly gives up the wrapper's guarantees. |
| `read`, `write`, `assign` | Same arguments as the [tensor methods](tensors.md#tensors) | Read entries or apply checked edits in the object's logical coordinates |
| `copy` | — | New only. An independent owned object preserving the declared interpretation. |

A vector has one component axis. A matrix designates a row and a column axis. A family lists its member-selecting axes and gives the interpretation of the remaining axes. Every axis must have exactly one role. A family of scalars has no internal component axis.

The constraint description can be empty. Matrix declarations can require square, diagonal, upper or lower triangular, symmetric, skew-symmetric, Hermitian, unitary, orthogonal or positive definite structure. An approximate check requires an explicit tolerance and must be identified as approximate. It cannot establish an exact guarantee. Reject incompatible declarations.

An edit on a symmetric matrix maintains the reflected entry. A Hermitian edit maintains its complex conjugate and requires a real diagonal. If supplied edits disagree or an edit would violate a guarantee, reject the edit. Releasing an owned interpretation is the explicit way to resume unrestricted tensor editing.

## Products and reductions

Use [`result_in` and `finish()`](README.md#where-a-result-goes) around each calculation. For vectors and matrices, `add`, `subtract`, `componentwise_multiply` and `scale` use the [tensor arguments](tensors.md#arithmetic) and require either destination. A new result retains only the constraints established by the operation. An update with `SELF` must preserve every existing guarantee.

The operations in this table require `NEW`. A scalar result is always a wrapped `Scalar`.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| Vector | `inner_product` | Other vector, pairing, inner product convention | Scalar. Use `Euclidean` for real components or specify the conjugated operand for complex components. |
| Vector | `outer_product` | Other vector, conjugation choice | New matrix. The left component axis supplies rows and the right supplies columns. |
| Matrix | `multiply` | Vector or matrix, correspondence of inner axes | New vector or matrix, respectively. Pair the left columns with the right component or row axis. |
| Matrix | `transpose` | `Plain` or `Conjugate` | Independent matrix with exchanged axis roles and the requested conjugation. |
| Matrix | `trace` | Row-to-column correspondence | Scalar obtained by summing paired diagonal entries |
| Matrix | `determinant` | — | Scalar in the specified row and column orders. Require a square matrix and supported arithmetic. |

To borrow a plain transpose without computing a new matrix, take a read view with `as_tensor`, exchange the axes with [`permute`](tensors.md#structural-operations) and use `Matrix.borrow` with the exchanged roles.

Conjugation choices for an outer product are `Neither`, `Left` and `Right`. A metric or a change of basis supplied by a scientific application must appear explicitly in the calculation.

## Indexed families

**Agreed behavior.** An owned `Family` has [variable membership and a fixed member type](../objects.md#changing-membership). A borrowed family has fixed membership. Callers may edit one family independently or [group several edits](../objects.md#coordinated-membership-changes) with an all-or-nothing guarantee.

| Operation | Arguments | Result |
| --- | --- | --- |
| `edit` | One or more explicit membership changes | Apply all changes together. Return success or an error with every participating family unchanged. |
| `member` | One address on the family axes, access | One scalar or a borrowed member with its declared interpretation. Write access is checked. |
| `select` | Selection on family axes, access | A borrowed family over the remaining family axes, or one member when all are fixed |
| `reduce` | Reduction, selected family axes | New only. Combine matching member components across those axes. Return a family if family axes remain or a single result otherwise. |

### Independent and grouped edits

The proposed `Family.edit` uses the same call for one family or several. Each change names the owned family, its membership axis, insertions with their values and removals by identity. The caller supplies exclusive access to each target. As with `write`, this is a direct edit and takes no calculation destination.

Use the same `Index` across targets to add or remove the same member. Targets can have different domains, dtypes, member shapes and logical orders. Validate each value against its own family. If a family has several membership axes, inserting one index on an axis supplies a complete slice over the others. For example, adding a time point to a time-by-particle family requires one value for every current particle.

Reject duplicate insertions, unknown removal targets, incompatible values and conflicting requests. An [error](README.md#failure-information) identifies the affected family and index when known. After success, apply the usual [alignment rules](../tensor-arithmetic.md#pairing-entries) to the updated memberships. See the [independent](workloads.md#changing-particle-membership) and [grouped](workloads.md#adding-a-particle-to-several-families) particle examples.

### Member arithmetic

Use a member's mathematical methods on the family to apply them to all members. Pair family indices by identity before pairing component indices. Scalar multiplication through `scale` already specifies a common factor. Sharing another operand across the family requires an explicit broadcast. Family arithmetic retains all family axes unless the caller reduces them.

For example, `inner_product` on two corresponding families of vectors returns a family of scalars. `multiply` on corresponding families of matrices and vectors returns a family of vectors. The caller selects the destination once for the whole family. A member method that supports `SELF` can update a family only when it preserves the member interpretation and constraints. A reduction that loses a matrix guarantee must not retain that guarantee.

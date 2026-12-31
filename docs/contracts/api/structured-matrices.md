# Skew-symmetric and strictly triangular matrices

[Matrix declarations](objects.md#declaring-matrix-properties) · [Editing a matrix](objects.md#editing-a-matrix) · [Coverage inventory](../pip-coverage.md#scalars-arrays-and-linear-algebra)

**Next-stage design.** Use `Property::SKEW_SYMMETRIC` for skew symmetry. For a strict triangle, declare ordinary triangularity together with `Property::ZERO_DIAGONAL`. The [two declarations survive edits independently](#strict-triangles-after-an-edit). The current crate does not yet implement the two new constants or their checkpoint support.

## Paired entries

Apply the existing [matrix correspondence](../objects.md#matrix-properties) first. The matrix must be square with corresponding axes. Use row order for both indices after pairing columns to rows. For example, when the rows are ordered `[a, b]` and the columns `[b, a]`, the first diagonal entry is at visible position $(1,2)$.

| Mathematical property | Exact condition in paired order |
| --- | --- |
| Zero diagonal | $A_{ii}=0$ for every $i$ |
| Skew-symmetric | Zero diagonal and $A_{ij}=-A_{ji}$ for each $i<j$ |
| Strictly upper triangular | $A_{ij}=0$ whenever $i\ge j$ |
| Strictly lower triangular | $A_{ij}=0$ whenever $i\le j$ |

`Property::ZERO_DIAGONAL` constrains only the diagonal. `Property::DIAGONAL` constrains only the entries outside it. Declaring both requires the zero matrix.

Validating a declaration reads the entries. It never casts, rounds, negates a stored value in place, clears the diagonal or writes a reflected entry. A failed declaration returns `Constraint` and preserves the values and previous declarations. A successful edit keeps its written values and drops only declarations that cease to hold.

## Skew symmetry

Use `matrix.declare_properties(Property::SKEW_SYMMETRIC)?` for $A^{\mathsf T}=-A$. Apply ordinary transposition even for complex entries. For example,

$$
A=\begin{pmatrix}0&i\\-i&0\end{pmatrix},
\qquad B=\begin{pmatrix}0&1+i\\-1+i&0\end{pmatrix}.
$$

$A$ is both skew-symmetric and Hermitian. $B$ satisfies $B^\dagger=-B$ but fails the skew-symmetry check. The declaration never implies conjugation.

Skew symmetry implies a zero diagonal mathematically. To track that fact independently, declare `[Property::SKEW_SYMMETRIC, Property::ZERO_DIAGONAL]`. Changing $A_{12}$ to $2i$ then leaves only `ZERO_DIAGONAL` active. With `SKEW_SYMMETRIC` alone, the same edit leaves `GENERAL`.

Compare each pair as exact additive inverses in the declared representation. For `I8`, $-128$ has no representable opposite. Two entries of $-128$ therefore fail the check even if wrapping negation would reproduce the same bits. With unsigned components only a zero matrix qualifies. Positive and negative floating zeros both satisfy a zero test. Any [compressed representation](../storage.md#reconstructing-omitted-entries) must preserve the original bits of both entries.

## Strict triangles after an edit

Declare a strictly upper triangular matrix by passing both properties in one call.

```rust
matrix.declare_properties([Property::UPPER_TRIANGULAR, Property::ZERO_DIAGONAL])?;
```

For a strictly lower triangular matrix, pair `Property::LOWER_TRIANGULAR` with `Property::ZERO_DIAGONAL`. The same pair can be supplied at [construction](objects.md#declaring-matrix-properties). Validate the entire request before replacing any previous declarations. Checking each fact independently after an edit preserves the information that still holds.

Start each trial with $U=\begin{pmatrix}0&2\\0&0\end{pmatrix}$ and both `UPPER_TRIANGULAR` and `ZERO_DIAGONAL` active.

| Edit of $U$ | `matrix.describe().properties` after the edit |
| --- | --- |
| Set $U_{12}=7$ | `UPPER_TRIANGULAR` and `ZERO_DIAGONAL` |
| Set $U_{11}=3$ | `UPPER_TRIANGULAR` |
| Set $U_{21}=3$ | `ZERO_DIAGONAL` |
| Set $U_{11}=3$ and $U_{21}=3$ | `GENERAL` |

After the second trial, setting $U_{11}$ back to zero makes the matrix strictly upper triangular again. Only `UPPER_TRIANGULAR` remains declared until the caller explicitly declares both properties again. The runtime may use other verified facts internally.

## Checks across operations

- Enumerate the $3^9$ matrices of order three with entries in $\{-1,0,1\}$. For each direction, compare the strict condition directly with the conjunction of ordinary triangularity and a zero diagonal. From each strict input, try all three values at each position and check which declarations survive.
- Check both triangular directions on the same paired entries. Transposition preserves a declared zero diagonal and skew symmetry. It exchanges upper and lower when the paired order is preserved. If the row order changes, verify the transformed triangular declaration against the result before keeping it.
- A principal submatrix inherits declared skew symmetry. A separately declared zero diagonal survives any principal reordering. Triangular declarations require the [parent's paired order](../objects.md#matrix-properties). A nonprincipal block inherits no declarations.
- Repeat the edits through a writable view. Changing one off-diagonal entry of $A$ must preserve its opposite and update the owner's declarations. A failed multi-property declaration or failed edit leaves every declaration and entry unchanged.
- [Round-trip](../serialization.md#what-must-survive-a-round-trip) the surviving declarations, paired axes and exact entry bits. Validate each restored declaration independently of storage. Reject an inconsistent declaration even if the encoded triangle alone would appear valid.

The [PiP reference](https://github.com/dingyisun0101/Physics-in-Parallel/blob/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e/src/math/tensor/rank_2/matrix/structured.rs) also permits triangular support on rectangular buffers. Supply such a rectangular pattern as [`Values` or `Exceptions`](values.md#standalone-storage) with `Property::GENERAL`. The pattern alone cannot establish the paired square axes required for a Wishbone declaration.

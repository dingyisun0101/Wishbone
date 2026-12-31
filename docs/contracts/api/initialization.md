# Initialization by formula

[Public API](README.md) · [Explicit axes](tensors.md#indices-and-axes) · [Local arithmetic](tensors.md#local-arithmetic)

The [CPU implementation](../../../src/initialization.rs) supports index equality, nested choices and scalar expression leaves. [Construction tests](../../../tests/initialization.rs) cover vectors, matrices, tensors, families and empty domains. A required GPU request returns `Unsupported`.

Use `Formula` as the initial contents of a numerical tensor, vector, matrix or family when an entry is a function of its indices. For axes with active index sets $I_1,\ldots,I_n$, the caller defines a scalar expression $f$ and the constructor produces

$$
T_{i_1\ldots i_n}=f(i_1,\ldots,i_n),\qquad (i_1,\ldots,i_n)\in I_1\times\cdots\times I_n.
$$

For example, assign $a$ where the two indices agree and $b$ elsewhere.

```rust
let a = scalar!(Real, F64, 2.0)?;
let b = scalar!(Real, F64, -1.0)?;
let t: Tensor<Real, F64, 2> = Tensor::new(
    [rows, columns],
    Formula(|[i, j]| i.equal(&j).choose(&a, &b)),
)?;
```

Construction creates an independent owner directly, without `result_in`. A matrix still requires its [property declaration](objects.md#declaring-matrix-properties). For a family, list membership indices first, followed by the member's component indices, in constructor order.

## Index meaning

Each symbol denotes the current mathematical index of its axis. The symbols follow the order of the supplied axes independent of storage layout. They have no implicit numerical dtype.

| Operands of `equal` | Meaning |
| --- | --- |
| Two positional axes | Compare their one-based positions. |
| Two labelled axes of the same set | Compare member identities, even if the axes list them in different orders. |
| Unrelated sets, or a labelled axis and a positional axis | Reject the comparison. Establish a common indexing explicitly before construction. |

This predicate compares one pair of indices at a time. The result retains the supplied order, and the two active lists may differ. Operations that pair entire axes still follow the [alignment rules](../tensor-arithmetic.md#pairing-entries).

To compare one symbol with a fixed coordinate, use the existing [coordinate forms](tensors.md#component-addresses). For example, `Formula(|[i]| i.equal(&Position(2)).choose(&a, &b))` on a vector of length three gives $(b,a,b)$. An explicit `Position(2)` follows the visible order. An explicit `Identity(&index)` follows the member. Reject out-of-range positions, inactive members and unrelated identities.

With row identities $(A,B)$ and column identities $(B,A)$ from the same set, the example gives

$$
\begin{pmatrix}-1&2\\2&-1\end{pmatrix}.
$$

The entry at $(A,A)$ remains 2 when either axis is reordered. With two positional axes of length two, the same formula places both 2s on the ordinary diagonal.

## Building and evaluating

Like [`map` and `stencil`](tensors.md#local-arithmetic), the closure runs once to build an expression. `Formula` supplies symbolic indices in place of an existing value or neighborhood. Execution can use any eligible backend. Changing worker count, layout or device never invokes the builder again for that request.

Use the same typed scalar arithmetic as in `map`. A predicate's `choose` takes the result for true first and the result for false second. Both alternatives must be scalar expressions or wrapped scalars of the result domain and dtype. Validate both, then evaluate only the selected alternative at each entry. An arithmetic fault in an unselected branch cannot fail that entry. No implicit conversion is permitted.

Use [`Fill`, `Values` or `Exceptions`](values.md#standalone-storage) for existing data. Arbitrary Rust code can prepare values in canonical order outside Wishbone and supply them through `Values`. There is no per-entry Rust callback. Use [`Random`](randomness.md) when the request specifies a probability law.

## Acceptance checks

- Compare every entry of the positional and labelled tensor examples with independent `Values` constructions. Check the vector example against $(b,a,b)$. Apply the two-index formula to a matrix and a family of vectors with matching index sets, preserving their distinct axis roles.
- Count one builder invocation on a valid empty domain and on a nonempty domain. Validate the expression even when no entry exists. An empty result evaluates no branches.
- Reject a mismatched symbol count, unrelated index sets, differently typed alternatives and a false matrix declaration. An unsupported required backend must report `Unsupported`.
- Exercise checked integer division in each branch. With several failing entries, report the first in canonical order. A failed constructor publishes no object. Compare successful results across eligible execution paths under the [runtime policy](runtime.md#configuration).

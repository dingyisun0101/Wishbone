# Why Wishbone asks where the result goes

[User memos](README.md) · [Destination contract](../contracts/api/README.md#where-a-result-goes)

Suppose you are advancing a particle simulation. You might want to **try** a step while keeping the current positions for comparison, or **take** the step and update those positions. The arithmetic is identical. With `result_in`, you choose whether the result belongs to a new mathematical object or the same one.

```mermaid
flowchart TD
    Q{"Keep the original for comparison?"}
    Q -->|Yes| N["Borrow and select NEW_OBJ"]
    Q -->|No| I{"Can the operation retain identity?"}
    I -->|No| N
    I -->|Yes| D{"Does the Rust type change?"}
    D -->|No| S["Borrow exclusively and select SAME_OBJ"]
    D -->|Dtype conversion| O["Move the owner and select SAME_OBJ"]
    N --> A["Finish to obtain the independent result"]
    O --> B["Rebind the converted owner"]
    S --> C["Finish to release the borrow"]
```

The examples below illustrate the [current Wishbone API](../contracts/api/README.md). Use `wishbone::prelude::*` as described in the [import guide](README.md#choosing-imports). Assume the application has [set up the runtime](../contracts/api/runtime.md#runtime-access) and the two tensors have matching domains, dtypes and particle indices.

**Try the step.** Keep the current positions and calculate a separate candidate.

```rust
let candidate = (&positions)
    .result_in(NEW_OBJ)
    .componentwise_addition(&displacements, Pairing::ALIGNED)?
    .finish();
```

**Take the step.** Update the existing positions. No assignment is needed.

```rust
(&mut positions)
    .result_in(SAME_OBJ)
    .componentwise_addition(&displacements, Pairing::ALIGNED)?
    .finish();
```

With `NEW_OBJ`, the candidate and the original positions describe the same particles but have independent object identities. Editing the candidate leaves the original positions alone. With `SAME_OBJ`, you can follow successive updates in the same tensor's [operation history](../contracts/api/runtime.md#statistics).

## Why choose once at the start?

Consider the scalar calculation $(x+y)z$. All three inputs are wrapped scalars with the same domain and dtype.

```rust
let w = (&x)
    .result_in(NEW_OBJ)
    .scalar_addition(&y)?
    .scalar_multiplication(&z)?
    .finish();

(&mut x)
    .result_in(SAME_OBJ)
    .scalar_addition(&y)?
    .scalar_multiplication(&z)?
    .finish();
```

Both chains apply the operations in the order shown. The first call tells you whether `x` can change. Each subsequent method acts on the previous result. The same method names and argument order work in both cases, and you never repeat the destination. Additional operands such as `y` and `z` stay read-only.

There is no default. A bare `scalar_addition` would force you to remember whether it modifies its receiver. Wishbone executes each step immediately, so it needs the destination before the first addition. You cannot redirect the chain to an unrelated object halfway through.

In both chains, `finish()` marks the end of the calculation. In the first it returns the independent result. In the second it ends the mutable borrow and returns `()`. All arithmetic and error checks have already happened.

## Borrowing and copying

If you only need to read the positions, borrow the tensor. If you need a second set of positions that can change independently, request a copy.

```rust
let a = &positions;
let b = a;
let c = &a;
let independent = a.result_in(NEW_OBJ).copy()?.finish();
```

| Binding | What it holds | Wishbone identity |
| --- | --- | --- |
| `a` | A shared reference to the tensor | Original |
| `b` | A copy of the shared reference | Original |
| `c` | A reference to the reference stored in `a` | Original tensor reached through `a` |
| `independent` | An owned tensor with the same values and index sets | New |

Rust's [`Copy` and `Clone` traits](https://doc.rust-lang.org/std/clone/trait.Clone.html) describe how to duplicate a Rust value. That value can itself be a [shared reference](https://doc.rust-lang.org/std/primitive.reference.html). For example, `Clone::clone(&a)` duplicates the reference in `a`. To use an existing shared reference as the receiver, call `a.result_in(NEW_OBJ)` directly. There is no need to add another `&`.

A [tensor view](../contracts/api/tensors.md#structural-operations) also keeps the original object's identity. If you already have a view, calling `copy` on it through `NEW_OBJ` gives you an independent tensor containing just the visible entries in their logical order.

## When should I borrow a view?

Suppose `tensor` has rows $(1,2,3)$ and $(4,5,6)$, and `order` exchanges the two axes. You want to work with rows $(1,4)$, $(2,5)$ and $(3,6)$.

To inspect those rows, borrow a view.

```rust
let view = tensor.permute(order)?;
```

The entry at $(2,1)$ in the view is the original entry at $(1,2)$. Both read as 2. If you need to edit the original through this arrangement, use `(&mut tensor).permute(order)?`.

To keep the rearranged values and edit them independently, ask for the result directly.

```rust
let mut owned = (&tensor).result_in(NEW_OBJ).permute(order)?.finish();
```

Changing $(2,1)$ in `owned` to 9 leaves $(1,2)$ in `tensor` equal to 2. You can also keep `owned` after releasing the source. Swapping the axes changes the tensor's defining axes, so `SAME_OBJ` cannot perform this permutation.

For a [vector, matrix or family slice](../contracts/api/objects.md#slicing-vectors-matrices-and-families), use `borrow_slice(selection)` to access the source or `result_in(NEW_OBJ).extract_slice(selection)?.finish()` to keep an independent result. The same ownership choice applies to `reshape`, `flatten` and `broadcast`. A borrowed broadcast is always read-only because several positions can refer to one entry. Choose `NEW_OBJ` to change those positions independently.

## Do I need to copy before calculating?

No. Use the shared reference `a` from [borrowing and copying](#borrowing-and-copying) to calculate a candidate directly. Both inputs stay unchanged.

```rust
let next = a
    .result_in(NEW_OBJ)
    .componentwise_addition(&displacements, Pairing::ALIGNED)?
    .finish();
```

Use `copy()` when the copy itself is the result. For example, you might keep the positions at the start of a time step so you can compare them with the same simulation object after several updates.

```rust
let initial = (&positions).result_in(NEW_OBJ).copy()?.finish();
(&mut positions)
    .result_in(SAME_OBJ)
    .componentwise_addition(&displacements, Pairing::ALIGNED)?
    .finish();
```

Owned [storage and tensors](../contracts/api/README.md#ownership-and-independent-copies) implement neither `Copy` nor `Clone`. The explicit `copy()?` lets you handle a failure to allocate the duplicate. An eager copy before addition could also cost a full extra read and write of a large tensor.

`NEW_OBJ` lets Wishbone write sums directly into the result when possible. With `SAME_OBJ`, Wishbone can still replace a buffer, for instance when a sparse tensor needs a denser layout. Neither choice promises a particular allocation, memory address or copy count.

## Can the same object change dtype?

Yes. Suppose `x` holds the value 3.5 as a `Scalar<Real, F32>`. Both of these conversions produce a `Scalar<Real, F64>`.

```rust
let y = (&x).result_in(NEW_OBJ).convert(F64)?.finish();
let x = x.result_in(SAME_OBJ).convert(F64)?.finish();
```

The first line borrows `x` and gives `y` a separate identity. The second takes ownership of `x` and returns that same mathematical object at the new precision. Rust fixes the type of each binding, so the second `let x` [binds the name again](https://doc.rust-lang.org/book/ch03-01-variables-and-mutability.html#shadowing). You could name the result `x64` and it would still be the same Wishbone object.

For a tensor, keeping its identity also keeps its operation history. Wishbone checks which execution choices still apply at the new precision. Ordinary arithmetic always preserves dtype. Only an explicit conversion can change it.

### When should I convert for a sum?

Suppose `increments` is a `Tensor<Real, I8, 1>` containing $(120,20,-20)$ and `axes` selects its only axis. Summing over that axis produces a scalar, so the calculation requires `NEW_OBJ`. The scalar inherits the dtype used for the sum.

To add in `I64`, convert the entries first.

```rust
let total: Scalar<Real, I64> = (&increments)
    .result_in(NEW_OBJ)
    .convert(I64)?
    .reduce(Reduction::SUM, axes)?
    .finish();
```

The partial sums are 120, 140 and 120. The result is a `Scalar<Real, I64>` equal to 120. The original tensor still holds its three `I8` entries.

Now reverse the two steps. The intermediate type tells Rust that the selected axes leave a scalar. It cannot change the dtype of the sum.

```rust
let total = (&increments)
    .result_in(NEW_OBJ)
    .reduce::<Scalar<Real, I8>>(Reduction::SUM, axes)?
    .convert(I64)?
    .finish();
```

The [integer sum](../contracts/tensor-arithmetic.md#integer-reductions) runs in `I8`. At the second entry the sum reaches 140, above the maximum of 127. The `?` on `reduce` propagates the overflow before the conversion can run. Even though the final mathematical sum fits, every partial sum must fit too.

Converting first applies to every input entry. On a large tensor this can cost a full pass and space for the converted entries. Converting last applies only to the scalar. Choose that order when the original dtype suffices for the entire sum.

### When does conversion round?

You supply just the target dtype. With either destination, [`.convert(F32)`](../contracts/api/values.md#conversion-and-arithmetic) keeps the value exactly when possible. Otherwise, it rounds an in-range value to the nearest representable number. Halfway cases go to the neighbor whose last stored bit is zero.

For example, near 16,777,216 the next larger `F32` value is 16,777,218. Here is what happens to three consecutive `I32` values.

| Current value | Result of `.convert(F32)` | Reason |
| --- | --- | --- |
| 16,777,216 | 16,777,216 | Exact |
| 16,777,217 | 16,777,216 | Halfway, rounded to even |
| 16,777,218 | 16,777,218 | Exact |

All three conversions succeed. Converting the middle result back to `I32` gives **16,777,216**. The original precision is gone.

An out-of-range value fails. For example, `.convert(U8)` can represent 255, but 256 returns a `Conversion` error. The same error applies to a special value with no target representation, such as infinity in an integer dtype.

## What survives a failed step?

Start with a signed 8-bit scalar equal to 120. Add 5, then add 3. The first addition gives 125. The second would give 128, outside the range of `I8`.

| Destination | What you have after the error |
| --- | --- |
| `SAME_OBJ` | The original scalar now holds 125. The first step succeeded. |
| `NEW_OBJ` | The original scalar still holds 120. No partial result is returned. |

The second `scalar_addition` reports the error directly. Skip `finish()` on that path. For tensors, [one step covers every affected entry](../contracts/tensor-arithmetic.md#one-calculation-step). One failing entry prevents the entire step from taking effect.

If a `SAME_OBJ` conversion takes ownership and fails, the error carries the object as it was immediately before that step. To recover it locally, handle the error where you call `convert`. In a function returning `wishbone::Result<_>`, `?` converts `wishbone::Failed<_>` to `wishbone::Error` and drops the returned input. Match the result first if you need to retry. For example, if `x` is an `I32` scalar equal to 256, this attempt returns the original value.

```rust
let original = match x.result_in(SAME_OBJ).convert(U8) {
    Ok(_) => unreachable!("256 does not fit in U8"),
    Err(failure) => failure.input,
};
assert_eq!(original, scalar!(Real, I32, 256));
```

## Can a contraction update the same tensor?

Yes, when it preserves [all the defining axes](../contracts/api/tensors.md#contraction-destinations). Suppose `positions` is a `Tensor<Real, F64, 2>` holding the rows $(1,2)$ and $(3,4)$ for particles $A,B$. Each row gives the components $x,y$. To rotate each position by a quarter turn counterclockwise, use a tensor `rotation` with rows $(0,1)$ and $(-1,0)$.

Let `pairs` pair the second axis of `positions` with the first axis of `rotation`. The second axis of `rotation` supplies the output components. It has the same role, index set and order $x,y$ as the original component axis.

```rust
let rotated: Tensor<Real, F64, 2> = (&positions)
    .result_in(NEW_OBJ)
    .tensor_contraction(&rotation, pairs)?
    .finish();
```

This gives `rotated` the rows $(-2,1)$ and $(-4,3)$ and leaves `positions` unchanged. To advance the original positions instead, use the same contraction with a mutable borrow.

```rust
(&mut positions)
    .result_in(SAME_OBJ)
    .tensor_contraction(&rotation, pairs)?
    .finish();
```

Both output components use the original coordinates. Wishbone can use temporary storage to do this. If the output axis instead used a separately created set also labelled $x,y$, the result would still have shape $2\times2$, but only `NEW_OBJ` would be valid.

## How do I rotate a vector?

Suppose `v` is a vector with components $(1,2)^{\mathsf T}$ and `a` has rows $(0,-1)$ and $(1,0)$. The components and both matrix axes use the same indices $x,y$. This matrix acts on a column vector, so its rows are the columns of the rotation used for the particle rows above.

To keep the original vector, start with either operand. Both expressions calculate $A v$ and give an independent vector with components $(-2,1)^{\mathsf T}$.

```rust
let first = (&a)
    .result_in(NEW_OBJ)
    .matrix_multiplication(&v, Pairing::ALIGNED)?
    .finish();
let second = (&v)
    .result_in(NEW_OBJ)
    .matrix_vector_product(&a, Pairing::ALIGNED)?
    .finish();
```

To keep tracking the same vector as it rotates, make the vector the receiver.

```rust
(&mut v)
    .result_in(SAME_OBJ)
    .matrix_vector_product(&a, Pairing::ALIGNED)?
    .finish();
```

The matrix stays unchanged. The [output components](../contracts/api/objects.md#applying-a-matrix-to-a-vector) follow the matrix's row order. If those rows use a different index set or order, choose `NEW_OBJ`.

## When is there only one choice?

A vector inner product produces a scalar. A vector cannot become that scalar and keep its identity, so the calculation requires `NEW_OBJ`. A read-only view also permits only `NEW_OBJ`. The destination stays explicit even in these cases.

Use `result_in` for calculations. Direct actions such as constructing an object, reading or writing an entry, borrowing a view and serializing data already specify their effect. They need no destination. See the [particle walkthrough](../contracts/api/workloads.md#particle-dynamics) for a complete update.

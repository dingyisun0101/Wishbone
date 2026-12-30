# Why Wishbone asks where the result goes

[User memos](README.md) · [Destination contract](../contracts/api/README.md#where-a-result-goes)

Suppose you are advancing a particle simulation. You might want to **try** a step while keeping the current positions for comparison, or **take** the step and update those positions. The arithmetic is identical. With `result_in`, you choose whether the result belongs to a new mathematical object or the same one.

The examples below illustrate the proposed Wishbone 0.0.1 API. Assume the application has [set up the runtime](../contracts/api/runtime.md#runtime-access) and the two tensors have matching domains, dtypes and particle indices.

**Try the step.** Keep the current positions and calculate a separate candidate.

```rust
let candidate = (&positions)
    .result_in(NEW_OBJ)
    .add(&displacements, Aligned)?
    .finish();
```

**Take the step.** Update the existing positions. No assignment is needed.

```rust
(&mut positions)
    .result_in(SAME_OBJ)
    .add(&displacements, Aligned)?
    .finish();
```

With `NEW_OBJ`, the candidate and the original positions describe the same particles but have independent object identities. Editing the candidate leaves the original positions alone. With `SAME_OBJ`, you can follow successive updates in the same tensor's [operation history](../contracts/api/runtime.md#statistics).

## Why choose once at the start?

Consider the scalar calculation $(x+y)z$. All three inputs are wrapped scalars with the same domain and dtype.

```rust
let w = (&x).result_in(NEW_OBJ).add(&y)?.multiply(&z)?.finish();

(&mut x).result_in(SAME_OBJ).add(&y)?.multiply(&z)?.finish();
```

You can read either line from left to right. The first call tells you whether `x` can change. Each subsequent method acts on the previous result. The same method names and argument order work in both cases, and you never repeat the destination. Additional operands such as `y` and `z` stay read-only.

There is no default. A bare `add` would force you to remember whether it modifies its receiver. Wishbone executes each step immediately, so it needs the destination before the first addition. You cannot redirect the chain to an unrelated object halfway through.

In both lines, `finish()` marks the end of the calculation. In the first it returns the independent result. In the second it ends the mutable borrow and returns `()`. All arithmetic and error checks have already happened.

## Why not clone first?

To calculate $C=A+B$, you need the sum and the original inputs. Cloning $A$ first also asks for a duplicate of its initial contents. For a large dense tensor, an eager clone can add a full read and write of $A$ before addition begins.

`NEW_OBJ` lets Wishbone write sums directly into the result when possible. With `SAME_OBJ`, Wishbone can still replace a buffer, for instance when a sparse tensor needs a denser layout. Neither choice promises a particular allocation, memory address or copy count.

## Can the same object change dtype?

Yes. Suppose `x` holds the value 3.5 as a `Scalar<Real, F32>`. Both of these conversions produce a `Scalar<Real, F64>`.

```rust
let y = (&x).result_in(NEW_OBJ).convert(F64, Exact)?.finish();
let x = x.result_in(SAME_OBJ).convert(F64, Exact)?.finish();
```

The first line borrows `x` and gives `y` a separate identity. The second takes ownership of `x` and returns that same mathematical object at the new precision. Rust fixes the type of each binding, so the second `let x` [binds the name again](https://doc.rust-lang.org/book/ch03-01-variables-and-mutability.html#shadowing). You could name the result `x64` and it would still be the same Wishbone object.

For a tensor, keeping its identity also keeps its operation history. Wishbone checks which execution choices still apply at the new precision. Ordinary arithmetic always preserves dtype. Only an explicit conversion can change it.

### What does `Exact` mean?

In `.convert(F64, Exact)`, `F64` selects the target dtype. `Exact` is the [conversion rule](../contracts/api/values.md#conversion-and-arithmetic). It forbids rounding for this conversion, whichever destination you chose.

`Exact` requires the target dtype to represent the current value exactly. Consider two integers stored as `I32`.

| Current value | Conversion to `F32` with `Exact` |
| --- | --- |
| 16,777,216 | Succeeds. This value is exactly representable. |
| 16,777,217 | Returns a conversion error. The neighboring values are 16,777,216 and 16,777,218. |

If rounding is acceptable, choose `Round` with an explicit direction. Rounding 16,777,217 to nearest with ties to even gives 16,777,216 in `F32`. Converting that result back to `I32` with `Exact` succeeds and gives **16,777,216**. Exactness applies to the value you have now.

## What survives a failed step?

Start with a signed 8-bit scalar equal to 120. Add 5, then add 3. The first addition gives 125. The second would give 128, outside the range of `I8`.

| Destination | What you have after the error |
| --- | --- |
| `SAME_OBJ` | The original scalar now holds 125. The first step succeeded. |
| `NEW_OBJ` | The original scalar still holds 120. No partial result is returned. |

The second `add` reports the error directly. Skip `finish()` on that path. For tensors, [one step covers every affected entry](../contracts/tensor-arithmetic.md#one-calculation-step). One failing entry prevents the entire step from taking effect.

If a `SAME_OBJ` conversion takes ownership and fails, the error carries the object as it was immediately before that step. To recover it locally, handle the error where you call `convert`. The `?` in the examples propagates the error to your caller.

## When is there only one choice?

A vector inner product produces a scalar. A vector cannot become that scalar and keep its identity, so the calculation requires `NEW_OBJ`. A read-only view also permits only `NEW_OBJ`. The destination stays explicit even in these cases.

Use `result_in` for calculations. Direct actions such as constructing an object, reading or writing an entry, borrowing a view and serializing data already specify their effect. They need no destination. See the [particle walkthrough](../contracts/api/workloads.md#particle-dynamics) for a complete update.

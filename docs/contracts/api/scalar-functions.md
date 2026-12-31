# Scalar functions

[Scalar contract](../scalar.md) · [Value API](values.md#scalars) · [Coverage inventory](../pip-coverage.md#scalars-arrays-and-linear-algebra)

**Design proposal.** This page covers the next scalar operations. It does not describe functions available in the current crate. Two numerical policies remain open for review. The existing arithmetic, conversion and destination contracts continue to apply.

## One mathematical meaning

Define each function once on a wrapped entry. A standalone calculation uses [`result_in`](README.md#where-a-result-goes). A formula uses the same mathematical name on an expression. The enclosing operation owns the destination. For example, the proposed calls below take a real square root and compute an entrywise square root, respectively.

```rust
let y = (&x).result_in(NEW_OBJ).square_root()?.finish();

(&mut field)
    .result_in(SAME_OBJ)
    .map(|x| x.square_root())?
    .finish();
```

The second call applies to each visible scalar, including each entry of a matrix. It does not solve the matrix equation $B^2=A$. The [expression rules](tensors.md#local-arithmetic) preserve the grouping of successive operations. A [formula initializer](initialization.md) uses the same expression vocabulary without an existing receiver.

All numerical operands of an ordinary operation have the same domain and component dtype. Only [explicit conversion](../scalar.md#explicit-dtype-conversion) changes dtype. A function with a mathematically real result can map a complex input to a real output of the same component dtype. Such a domain change requires `NEW_OBJ`. This would extend the current type-preserving `map` contract for these outputs. Resolve the result type from the function and the input type before inspecting any values, including for an empty axis.

## Magnitude and roots

| Scalar method | Mathematical result | Checks |
| --- | --- | --- |
| `magnitude()` | Real absolute value for a real input, real modulus for a complex input | $3+4i$ gives 5. Use an evaluation that avoids unnecessary intermediate overflow or underflow. |
| `squared_magnitude()` | For $z=a+bi$, the real value $a^2+b^2$. For a real input, its square. | $3+4i$ gives 25. Evaluate the specified quantity directly, without first rounding its square root. |
| `square_root()` | Nonnegative square root on the nonnegative reals. Principal square root on the complex domain. | $3+4i$ gives $2+i$. For a negative real part on the complex branch cut, the imaginary zero's sign selects the side. |
| `integer_square_root()` | For a nonnegative real-domain integer $n$, the greatest integer $k$ with $k^2≤n$ | At 15, 16 and 17 the results are 3, 4 and 4. Test the largest unsigned input without overflowing the comparison. |
| `hypotenuse(&y)` | For real inputs $x,y$, the nonnegative length $\sqrt{x^2+y^2}$ | Test $(3,4)$ and values whose squares overflow even though their length fits. |

With integer components, an ordinary root or magnitude must be exactly representable or report an arithmetic error. An explicit floor root has its own definition. For example, `square_root()` on integer 2 fails, while `integer_square_root()` gives 1. For `I8` the magnitude of $-128$ overflows. Conversion to `I16` before taking the magnitude gives 128. A negative input never triggers an implicit promotion to complex.

## Powers and elementary functions

| Scalar method | Proposed meaning |
| --- | --- |
| `power(&exponent)` | Raise the receiver to the given power. For an integral exponent use the integer power, with the empty product equal to one. A negative integral exponent requires a nonzero base. Integer results must be exact. |
| `exponential()` | Natural exponential $e^x$ |
| `natural_logarithm()` | Natural logarithm on positive reals, principal logarithm on nonzero complex inputs |
| `sine()`, `cosine()` | Sine and cosine with real arguments in radians and their analytic extensions to complex arguments |

For nonintegral real exponents on a positive base use the real power. At zero allow a positive real exponent. A negative real base with a nonintegral exponent falls outside this real operation. For a nonzero complex base and a nonintegral exponent use the principal logarithm in $\exp(w\log z)$. These formulas define values independently of the kernel's evaluation strategy. For a real-valued function with a restricted domain, the handling of excluded floating inputs is [under review](#numerical-policy-review).

## Real ordering and representation

- `minimum(&y)` and `maximum(&y)` compare two real values. Preserve the receiver on equal values, including a signed-zero tie. Reject unordered comparisons as in the [extremum reduction checks](../../../tests/extrema.rs). `clamp(&lower, &upper)` bounds a real value to the closed interval and rejects reversed bounds.
- `floor()`, `ceiling()` and `round()` return integral values in the original floating dtype. Use nearest with ties to even, as for dtype conversion. This tie rule is specific to the proposed `round` operation. The [sampling fixture](../randomness-checks.md#joint-and-conditional-draws) with halfway cases away from zero still requires an explicit integer map. `fractional_part()` returns $x-\operatorname{trunc}(x)$ for finite $x$. For $-2.5$ these four results are $-3,-2,-2,-0.5$.
- `euclidean_remainder(&modulus)` uses a nonzero real modulus and the mathematical remainder in $[0,\lvert m\rvert)$. For example, $-1$ modulo 4 gives 3. Keep the exact integer case independent of whether the quotient fits.
- `next_up()` and `next_down()` name the adjacent representable floating values toward positive and negative infinity. They depend on the declared format. Check both signed zeros, the smallest positive subnormal, the largest finite value and formats without infinity.
- `is_finite()` is a logical observation. It is true exactly when all components are finite. It needs no numerical destination. A symbolic predicate inside a formula can control [`choose`](initialization.md#building-and-evaluating).

## Numerical policy review

1. **Finite inputs outside a function's real domain.** Choose whether a new floating function reports an arithmetic error or produces the format's exceptional value when available. Compare the effect on `square_root` of $(4,-1,9)$ and `natural_logarithm` at zero. A failed step follows the [existing rollback rule](../tensor-arithmetic.md#one-calculation-step). A valid input whose output exceeds the finite range is a separate case governed by the dtype.
2. **Accuracy of transcendental functions.** Decide whether to require correct rounding for each supported input or allow a published error bound per function and format. Qualify standalone, vectorized and device kernels against the same numerical reference. Check [bitwise reproducibility](../backends.md#thread-independent-bitwise-reproducibility) separately. Repeatability alone supplies no accuracy bound.

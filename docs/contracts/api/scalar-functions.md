# Scalar functions

[Scalar contract](../scalar.md) · [Value API](values.md#scalars) · [Coverage inventory](../pip-coverage.md#scalars-arrays-and-linear-algebra)

**Implementation coverage.** [Scalar tests](../../../tests/value_math.rs) exercise real roots, integer floor roots, magnitudes, principal complex roots, interval rules and real ordering. Native real F32 and F64 support powers and elementary functions on CPU and CUDA. Other floating formats and complex elementary functions use MPFR and MPC on the CPU. A complex modulus maps into the real domain with the original component dtype and requires an independent destination. [Reference tests](../../../tests/accuracy.rs) compare each published target vector with its permitted error. These checks sample the domain and leave the full [accuracy bounds](#accuracy-of-transcendental-functions) unverified.

## One mathematical meaning

Define each function once on a wrapped entry. A standalone calculation uses [`result_in`](README.md#where-a-result-goes). A formula uses the same mathematical name on an expression. The enclosing operation owns the destination. For example, the calls below take a real square root and compute an entrywise square root, respectively.

```rust
let y = (&x).result_in(NEW_OBJ).square_root()?.finish();

(&mut field)
    .result_in(SAME_OBJ)
    .map(|x| x.square_root())?
    .finish();
```

The second call applies to each visible scalar, including each entry of a matrix. It does not solve the matrix equation $B^2=A$. The [expression rules](tensors.md#local-arithmetic) preserve the grouping of successive operations. A [formula initializer](initialization.md) uses the same expression vocabulary without an existing receiver.

All numerical operands of an ordinary operation have the same domain and component dtype. Only [explicit conversion](../scalar.md#explicit-dtype-conversion) changes dtype. A function with a mathematically real result can map a complex input to a real output of the same component dtype. Such a domain change requires `NEW_OBJ`. This is a next-stage extension of the current type-preserving `map` contract. Resolve the result type from the function and the input type before inspecting any values, including for an empty axis.

## Magnitude and roots

| Scalar method | Mathematical result | Checks |
| --- | --- | --- |
| `magnitude()` | Real absolute value for a real input, real modulus for a complex input | $3+4i$ gives 5. Use an evaluation that avoids unnecessary intermediate overflow or underflow. |
| `squared_magnitude()` | For $z=a+bi$, the real value $a^2+b^2$. For a real input, its square. | $3+4i$ gives 25. Evaluate the specified quantity directly, without first rounding its square root. |
| `square_root()` | Nonnegative square root on the nonnegative reals. Principal square root on the complex domain. | $3+4i$ gives $2+i$. For a negative real part on the complex branch cut, the imaginary zero's sign selects the side. |
| `integer_square_root()` | For a nonnegative real-domain integer $n$, the greatest integer $k$ with $k^2≤n$ | At 15, 16 and 17 the results are 3, 4 and 4. Test the largest unsigned input without overflowing the comparison. |
| `hypotenuse(&y)` | For real inputs $x,y$, the nonnegative length $\sqrt{x^2+y^2}$ | Test $(3,4)$ and values whose squares overflow even though their length fits. |

With integer components, an ordinary root or magnitude must be exactly representable or report an arithmetic error. An explicit floor root has its own definition. For example, `square_root()` on integer 2 fails, while `integer_square_root()` gives 1. For `I8` the magnitude of $-128$ overflows. Conversion to `I16` before taking the magnitude gives 128. A negative input never triggers an implicit promotion to complex.

### Maximum entry magnitude

For a nonempty matrix, compute $\max_{i,j}|A_{ij}|$ by mapping `magnitude` over its entries and [reducing](tensors.md#arithmetic) over both axes. The expression below takes `a: Matrix<Complex, F64>`.

```rust
let largest: Scalar<Real, F64> = (&a.as_tensor())
    .result_in(NEW_OBJ)
    .map(|z| z.magnitude())?
    .reduce(Reduction::MAXIMUM, [1, 2])?
    .finish();
```

For rows $(3+4i,-4)$ and $(0,2i)$ the real magnitudes are $(5,4)$ and $(0,2)$, so the result is 5. A matrix of zeros gives zero even if storage omits every entry. An empty matrix has no maximum and returns an error. A fused backend must preserve the mapped dtype, rounding and failures. For example, with complex integer entries $(1+i,5)$ the first magnitude is inexact and must fail even though the larger magnitude is representable.

## Powers and elementary functions

| Scalar method | Meaning |
| --- | --- |
| `power(&exponent)` | Raise the receiver to the given power. For an integral exponent and nonzero base use the integer power, with exponent zero giving one. Integer results must be exact. |
| `exponential()` | Natural exponential $e^x$ |
| `natural_logarithm()` | Natural logarithm on positive reals, principal logarithm on nonzero complex inputs |
| `sine()`, `cosine()` | Sine and cosine with real arguments in radians and their analytic extensions to complex arguments |

For nonintegral real exponents on a positive base use the real power. For a nonzero complex base and a nonintegral exponent use the principal logarithm in $\exp(w\log z)$. These formulas define values independently of the kernel's evaluation strategy. Exponents have the same declared domain and dtype as the base. Test integrality in that representation. Never round an exponent to an integer or infer a rational exponent from an approximation.

### Domain checks

Require finite inputs for roots, magnitudes, powers, exponentials, logarithms, sines and cosines. The following checks apply to each evaluated entry.

| Request | Required behavior |
| --- | --- |
| Real `square_root()` of $(4,-1,9)$ | Fail at entry 2 with `Arithmetic`. A `SAME_OBJ` update retains $(4,-1,9)$. The square root of negative zero is negative zero. |
| Principal square root of $-4+0i$ and $-4-0i$ with floating components | Return $+2i$ and $-2i$ respectively, with zero real component. The caller constructs complex inputs explicitly. |
| `natural_logarithm()` at zero, or at a negative real input in the real domain | Reject both signed zeros, complex zero and all negative real arguments. To take the principal logarithm of a negative number, supply it explicitly in the complex domain. |
| `power` with a negative real base and nonintegral real exponent | Reject the request. For example, $(-2)^3=-8$, while $(-2)^{1/2}$ fails in the real domain. |
| `power` with a zero base | Return zero only when the exponent is real-valued and strictly positive. Reject zero, negative and non-real exponents. The separate [empty product](tensors.md#arithmetic) is defined by reduction. |
| `euclidean_remainder` with zero modulus, or `clamp` with reversed bounds | Fail directly. Never exchange the bounds or substitute a modulus. |

To apply a different mathematical operation, write it explicitly. For example, $\sqrt{\lvert x\rvert}$ first takes the magnitude. It gives 2 at $x=-4$. The real square root of $-4$ alone fails. Do not insert the magnitude, select a complex branch or discard a failed entry on the caller's behalf.

## Real ordering and representation

- `minimum(&y)` and `maximum(&y)` compare two real values. Preserve the receiver on equal values, including a signed-zero tie. Reject unordered comparisons as in the [extremum reduction checks](../../../tests/extrema.rs). `clamp(&lower, &upper)` bounds a real value to the closed interval and rejects reversed bounds.
- `floor()`, `ceiling()` and `round()` return integral values in the original floating dtype. Use nearest with ties to even, as for dtype conversion. This tie rule is specific to the `round` operation. The [sampling fixture](../randomness-checks.md#joint-and-conditional-draws) with halfway cases away from zero still requires an explicit integer map. `fractional_part()` returns $x-\operatorname{trunc}(x)$ for finite $x$. For $-2.5$ these four results are $-3,-2,-2,-0.5$.
- `euclidean_remainder(&modulus)` uses a nonzero real modulus and the mathematical remainder in $[0,\lvert m\rvert)$. For example, $-1$ modulo 4 gives 3. Keep the exact integer case independent of whether the quotient fits.
- `next_up()` and `next_down()` name the adjacent representable floating values toward positive and negative infinity. They depend on the declared format. Check both signed zeros, the smallest positive subnormal, the largest finite value and formats without infinity.
- `is_finite()` is a logical observation. It is true exactly when all components are finite. It needs no numerical destination. A symbolic predicate inside a formula can control [`choose`](initialization.md#building-and-evaluating).

## Accuracy of transcendental functions

Wishbone specifies a maximum error per function and component dtype. These **acceptance limits** apply to every kernel. The reference panel alone cannot certify a worst-case bound. A caller chooses the mathematical function and dtype. Runtime placement cannot change its limit, and no additional accuracy argument is required.

For each accepted input, take the exact function of the represented operands, then round its result once to the declared format, breaking ties to even. This gives the reference value. Measure error by counting adjacent representable steps from the reference to the returned value. The table calls one such step one ULP. A zero limit requires the correctly rounded result. Use the [step-count and special-value rules](../scalar-accuracy.md#interpreting-the-limits) even at zero and at format boundaries. The limits apply to **each entry** and to **each real and imaginary component independently**. A small relative error in a complex norm cannot hide a wrong component.

| Component dtype | `exponential` | `natural_logarithm` | `sine` | `cosine` | `power` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `F8E4M3FN` | 0 | 0 | 0 | 0 | 0 |
| `F8E5M2` | 0 | 0 | 0 | 0 | 0 |
| `F16` | 1 | 1 | 1 | 1 | 1 |
| `BF16` | 1 | 1 | 1 | 1 | 1 |
| `F32` | 2 | 1 | 2 | 2 | 4 |
| `F64` | 1 | 1 | 2 | 2 | 2 |
| `F128` | 1 | 1 | 1 | 1 | 2 |

For example, `exponential()` at `F32` input 1 has reference bits `0x402df854`. Both `0x402df852` and `0x402df856` are two steps away and meet the limit. `0x402df857` is three steps away and fails. For a sequence of calls, the next call uses the preceding call's actual rounded output. The table gives no end-to-end error bound for a chain.

These limits cover floating results only. `exponential`, `natural_logarithm`, `sine` and `cosine` require floating components. Integer `power` follows exact checked integer arithmetic. No tolerance applies to typing, domain validation, exact integer results, explicit conversion, comparisons or the selection of a complex branch. In particular, a real square root is a distinct operation from a power with exponent one half.

### Other scalar functions

Real magnitude is exact. Real squared magnitude and real square root require correct rounding. The table gives the maximum error in representable steps for the remaining floating results.

| Component dtype | Complex squared magnitude | Complex square root, per component | Real hypotenuse or complex magnitude |
| --- | ---: | ---: | ---: |
| `F8E4M3FN` and `F8E5M2` | 0 | 0 | 0 |
| `F16` and `BF16` | 1 | 1 | 1 |
| `F32` | 1 | 1 | 3 |
| `F64` | 1 | 1 | 2 |
| `F128` | 1 | 1 | 1 |

The same pair of real components has the same bound whether the caller requests a hypotenuse or a complex magnitude. A scalar result from a reduction, such as a vector norm, follows that reduction's own contract.

The [qualification rules](../scalar-accuracy.md) define exceptional cases, reference vectors and evidence for each implementation. The same limits apply in ordinary and [bitwise](../backends.md#thread-independent-bitwise-reproducibility) execution. Bitwise execution also requires identical output bits under the permitted scheduling changes.

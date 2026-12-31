# Qualifying scalar functions

[Public error limits](api/scalar-functions.md#accuracy-of-transcendental-functions) · [Domain checks](scalar.md#explicit-types-and-mathematical-domains) · [Backend contract](backends.md#kernels-module-contract)

**Status.** The [accuracy test](../../tests/accuracy.rs) checks the published vectors on CPU and the native F32 and F64 vectors on CUDA. The high-precision backend and reference calculation both use MPFR. Treat the test as a check of encoding, dispatch and rounding on these points. It does not give an independent worst-case proof.

## Exhaustive FP8 checks

The [CPU tests](../../src/value_math/fp8.rs) compare every finite encoding, including both signed zeros, to independently generated tables for [E4M3FN](../../tests/fixtures/e4m3fn.u8) and [E5M2](../../tests/fixtures/e5m2.u8). There are 254 and 248 inputs respectively. Each has seven real checks for the exponential, logarithm, sine, cosine, square root, magnitude and squared magnitude. All 126,020 ordered pairs exercise real power, hypotenuse, complex magnitude, complex squared magnitude and both components of the principal square root. The check compares encodings, domain errors and overflow.

Run `python3 tests/fixtures/fp8.py` to regenerate the [tables](../../tests/fixtures/fp8.py). The script uses mpmath with the Python backend at 192 and 384 bits. It compares against exact midpoints of adjacent target values with ties to even and requires both passes to agree. Codes `ff` and `7f` represent invalid input and overflow errors in these tables. Run `cargo test --locked --lib value_math::fp8` to check them. Agreement at two precisions is empirical evidence. It does not certify other functions, wider formats or devices.

## Interpreting the limits

The two eight-bit formats have very coarse spacing, so require correct rounding. Allow one adjacent step for binary16 and bfloat16. Allow a larger margin for selected binary32 and binary64 functions to leave room for vector and device kernels. Keep the binary128 limits tight and report missing support explicitly. For a complex function, compare each final component directly to the mathematical reference on the specified branch. The limits constrain the function's observable output, leaving internal numerical techniques to the backend.

The binary32 and binary64 limits for real transcendental functions and the hypotenuse take account of the [CUDA 13.5 mathematical function tables](https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/mathematical-functions.html). Those tables report observations from testing. A library name, default compiler mode or finite test sample alone cannot establish a worst-case bound. The Wishbone limits are independent of vendor, hardware and execution path.

1. **Validate first.** Match the declared domain, component dtype, operand roles, sign conventions and branch. Reject an invalid input even if the device would return a special value. No error allowance permits a different domain or dtype.
2. **Classify the rounded reference.** For a reference that rounds to zero, require zero with the specified sign. A finite nonzero reference requires a finite nonzero result of the same sign, including subnormals. A correctly rounded overflow must follow the format's overflow rule. Where infinity is unavailable, report arithmetic overflow instead of substituting a finite maximum or NaN. Check each component separately. For example, the principal logarithms of $-1+0i$ and $-1-0i$ have a zero real part and opposite imaginary parts $+\pi$ and $-\pi$.
3. **Count steps.** For same-sign finite nonzero values, clear each sign bit and take the absolute difference of the two unsigned encodings. This counts representable steps even at an exponent boundary. For example, the `F32` predecessor and successor of 1 are both one step away, although the gaps have different sizes. A backend cannot flush subnormals to zero or skip representable values.
4. **Preserve exact identities.** In the real domain require $\exp(0)=1$, $\log(1)=+0$, $\sin(\pm 0)=\pm 0$, $\cos(\pm 0)=1$, $x^1=x$, $1^x=1$ and $x^0=1$ for nonzero $x$. For a real zero base and a positive real exponent, return negative zero only for negative zero raised to an odd integer. Return positive zero in all other valid real zero-base cases. The [zero-base restrictions](api/scalar-functions.md#domain-checks) still apply. Exact identities and mathematical ranges take precedence over step counts. A real sine or cosine outside $[-1,1]$ fails.
5. **Check compositional behavior.** For an expression, reference each operation at its own represented inputs. A fused implementation must respect the same intermediate rounding and failure boundaries. Verify both branches of a conditional separately, including that an invalid unselected entry is never evaluated. Compare rollback and canonical failure coordinates for scalar and bulk paths.

## Reference vectors

Each cell gives the hex bits of the correctly rounded **real** result, most significant digit first. Inputs are exactly representable in every listed format. Use radians. The final column exercises `power` with exponent $1/2$.

| Dtype | $\exp(1)$ | $\log(2)$ | $\sin(1)$ | $\cos(1)$ | $3^{1/2}$ |
| --- | --- | --- | --- | --- | --- |
| `F8E4M3FN` | `43` | `33` | `35` | `31` | `3e` |
| `F8E5M2` | `41` | `3a` | `3b` | `38` | `3f` |
| `F16` | `4170` | `398c` | `3abb` | `3853` | `3eee` |
| `BF16` | `402e` | `3f31` | `3f57` | `3f0a` | `3fde` |
| `F32` | `402df854` | `3f317218` | `3f576aa4` | `3f0a5140` | `3fddb3d7` |
| `F64` | `4005bf0a8b145769` | `3fe62e42fefa39ef` | `3feaed548f090cee` | `3fe14a280fb5068c` | `3ffbb67ae8584caa` |
| `F128` | `40005bf0a8b1457695355fb8ac404e7a` | `3ffe62e42fefa39ef35793c7673007e6` | `3ffeaed548f090cee0418dd3d2138a1e` | `3ffe14a280fb5068b923848cdb2ed0e3` | `3fffbb67ae8584caa73b25742d7078b8` |

The calculation used [GNU MPFR](https://www.mpfr.org/mpfr-current/mpfr.html) 4.2.2. Evaluate each positive real example with downward and upward rounding at 256 bits and repeat at 512 bits. For each pair, round both enclosing endpoints directly to the target, using the format's own precision and exponent range. All 35 rounded results agree between the lower and upper bounds at both precisions. A separate evaluation at the target significand precision also agrees for these normal results. An inconclusive interval requires more precision or an exact analysis. Never use an unverified binary64 intermediate as a reference for a wider or narrower result.

## Evidence for backend selection

- Record the function, domain, format, supported input region, kernel and library revisions, compiler options, hardware and subnormal behavior. Establish the bound over that region using exhaustive checks where feasible, a validated error analysis or an applicable guaranteed bound with matching semantics. Document the largest observed distances and their inputs separately from the established maximum.
- Exercise every real unary input for the 8- and 16-bit encodings and every real power pair for the 8-bit encodings. Include invalid inputs and special encodings. In larger spaces target adjacent values around zero, one, powers of two, underflow and overflow, large trigonometric arguments, powers near integral exponents and both sides of complex branch cuts.
- Compare scalar, SIMD, CPU worker and device paths against the same independent reference. Include strided views, sparse backgrounds, repeated constants and partial final blocks. In mixed execution qualify every participating kernel. In bitwise mode also [vary worker counts and scheduling](backends.md#checking-worker-independence).
- The planner may choose a qualified implementation or a qualified emulation within the requested placement. A kernel restricted to part of the input space must guard that region and have a qualified path for the remainder, or decline unsupported inputs before publication. When no eligible path remains, report `Unsupported`. Never widen a bound to admit a faster kernel.

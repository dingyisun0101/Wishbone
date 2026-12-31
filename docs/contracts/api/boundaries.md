# Boundaries and indexing

[Position maps](../indexing.md#extending-an-axis) · [Point selection](../indexing.md#point-selection) · [Current local arithmetic](tensors.md#local-arithmetic)

[Imports](imports.md) · Use `wishbone::discrete::*` for stencil and convolution boundaries. Continuous interval conventions belong to `wishbone::geometry::*`.

Discrete boundaries use one rule per participating axis. On the CPU, the [real interval operations](#real-intervals) use exact integer arithmetic on the represented binary coordinates. Requests for periodic or reflected real intervals on a required CUDA device return `Unsupported`.

## Discrete boundaries

A stencil samples the visible axes in the order of its offsets. Give one rule per axis in that order. A convolution binds each kernel axis to an input axis, so pair each selected input axis with its rule in kernel order. This keeps a rule attached to its axis even when the kernel visits the axes in a different order.

```rust
let shifted = (&field)
    .result_in(NEW_OBJ)
    .stencil([Boundary::PERIODIC, Boundary::CLAMP], |x| x.offset([-1, 1]))?
    .finish();

let filtered = (&field)
    .result_in(NEW_OBJ)
    .convolution(&kernel, [(2, Boundary::CLAMP), (1, Boundary::PERIODIC)])?
    .finish();
```

Here `field` has two axes. At position $(1,4)$ of a $3\times4$ field, the stencil reads position $(3,4)$ because row 0 wraps to 3 and column 5 clamps to 4. Both calls apply the same rules to the field. The convolution uses its own weights and the usual reversed displacement. Repeating the same rule on all three stencil axes takes `[Boundary::PERIODIC; 3]`. Unselected convolution axes and stencil axes with zero displacement throughout remain independent.

| Rule | Meaning |
| --- | --- |
| `PERIODIC` | Wrap the position. |
| `CLAMP` | Use the nearest endpoint outside the axis. |
| `REFLECT_WITHOUT_REPEATING_ENDPOINTS` | Mirror about each endpoint. At position 0 on an axis of length at least two, read position 2. |
| `REFLECT_WITH_REPEATED_ENDPOINTS` | Mirror about the half-steps beyond the endpoints. At position 0, read position 1. |
| `ZERO` | Supply a zero in the input domain and dtype for the exterior sample. |
| `PRESERVE` | Retain the original output entry wherever the full footprint crosses this boundary. |

The first four rules are the [integer position maps](../indexing.md#extending-an-axis) shared with sampling. Only these rules return positions. A selection or ordinary component read never inherits a boundary rule.

### Corners and repeated images

1. Before evaluating a formula, check its whole footprint against every `PRESERVE` axis. If any such axis is crossed, copy the input at the center unchanged and evaluate nothing there. For a stencil use all declared offsets. For convolution include the full kernel extent even at zero weights.
2. For each required sample, use a typed zero if any displaced position crosses a `ZERO` boundary. Otherwise map each displaced position on its own visible axis and read the resulting entry from the input snapshot. A view never samples hidden entries of its owner.
3. Evaluate in the [declared operation order](tensors.md#local-arithmetic). Repeated images keep their separate terms. For example, at the first position, reflection without repetition maps both neighbors of a three-entry vector to its second entry. Both contribute to a centered second difference.

With unit spacing and $x=(1,4,9)$, the second difference $x_{i-1}-2x_i+x_{i+1}$ is $(11,2,-13)$ under periodic extension, $(6,2,-10)$ under reflection without repetition and $(3,2,-5)$ under clamping. Reflection with repetition agrees with clamping for this radius. A displacement of $-2$ at the first position distinguishes them by returning 4 and 1 respectively.

## Real intervals

Real interval maps act on scalar **values**. They never resolve an index or change an axis. For periodicity and reflection supply finite real floating-point coordinates and bounds $a<b$, all wrapped in the same dtype. Convert integer coordinates explicitly before requesting these operations. Each numerical result retains the input dtype. The [scalar operation](scalar-functions.md#real-ordering-and-representation) `clamp` also accepts integer coordinates and coincident bounds.

For $L=b-a$, write $t\bmod p=t-p\lfloor t/p\rfloor$ over the exact represented inputs with $p>0$.

| Operation on $x$ | Result |
| --- | --- |
| `clamp(&a, &b)` | $\min(b,\max(a,x))$ in $[a,b]$ |
| `periodic_representative(&a, &b)` | $a+((x-a)\bmod L)$ in $[a,b)$ with [periodic rounding](#rounding-at-a-periodic-endpoint) |
| `reflection_into_interval(&a, &b)` | $a+\min(r,2L-r)$ in $[a,b]$, where $r=(x-a)\bmod 2L$ |
| `has_odd_reflection_count(&a, &b)` | True exactly when the original coordinate has an odd number of [strict crossings](#reflection-at-an-exact-endpoint). |

Use [`result_in`](README.md#where-a-result-goes) for a numerical result. A predicate is a separate observation that can control [`choose`](initialization.md#building-and-evaluating). For example, 3 and 5 both reflect to 1 on $[0,2]$, with odd and even counts respectively. Inspect parity before an in-place update. A reflected coordinate alone cannot recover it. Any change to another quantity belongs to the caller.

```rust
let odd = x.has_odd_reflection_count(&a, &b)?;
let y = (&x).result_in(NEW_OBJ).reflection_into_interval(&a, &b)?.finish();
```

For wrapping and reflection, return an in-range coordinate unchanged, including the sign of zero. In periodic mode $b$ is outside and maps to $a$. Determine the interval and reflection parity exactly before rounding the result once to nearest with ties to even, subject to the [periodic endpoint rule](#rounding-at-a-periodic-endpoint). Avoid intermediate overflow in $x-a$ or $2L$ and never infer parity from a rounded quotient. Reject nonfinite operands and invalid intervals with `Arithmetic`. Follow the [atomic failure rules](../scalar.md#explicit-types-and-mathematical-domains). A backend that cannot meet the rules must report `Unsupported`.

The CPU [native interval path](../../measurements/0e1635f/README.md#wrapping-and-reflection) covers F32 and F64 with a zero lower endpoint and finite period. Other origins and overflowing periods use exact dyadic coordinates. The [comparison](../../../src/value_math/intervals.rs) checks output bits, crossing parity and invalid inputs.

## Reflection at an exact endpoint

**Count only boundaries strictly crossed.** Landing exactly on a boundary adds no reflection. In unfolded coordinates, count the points $a+kL$ for integer $k$ strictly between any interior point of $(a,b)$ and $x$. The choice of interior point makes no difference. This matches [PiP's reflection convention](https://github.com/dingyisun0101/Physics-in-Parallel/blob/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e/src/space/continuous/boundary.rs#L445-L464).

Equivalently, let $d=\max(a-x,0,x-b)$ be the distance outside the interval. The count is $C=\lceil d/L\rceil$. Evaluate its parity on the exact represented inputs, even if $C$ exceeds the largest machine integer. Every $x$ in $[a,b]$, including both endpoints, has count zero.

| Unfolded $x$ for interval $[0,2]$ | Reflected coordinate | Strict crossings $C$ | `has_odd_reflection_count` |
| --- | ---: | ---: | --- |
| $-4$ | 0 | 2 | `false` |
| $-2$ | 2 | 1 | `true` |
| $0$ | 0 | 0 | `false` |
| $2$ | 2 | 0 | `false` |
| $4$ | 0 | 1 | `true` |
| $6$ | 2 | 2 | `false` |

For example, from 1 to 4 the unfolded segment crosses 2 and ends at 4. A caller that reverses direction at each crossing gets the incoming direction at the reflected endpoint 0. The caller decides how to respond to contact. Test the nearest representable coordinates on both sides of each boundary, including cases where rounding yields the same reflected coordinate.

## Rounding at a periodic endpoint

**If rounding reaches the excluded upper endpoint, return the lower endpoint.** The two endpoints represent the same point under periodicity. The result stays in $[a,b)$ and retains the input dtype.

1. Return any input already in $[a,b)$ unchanged, including signed zero.
2. Otherwise take the exact representative $y=a+((x-a)\bmod L)$ of the represented operands. If $y=a$, return the supplied lower endpoint. This includes $x=b$ and offsets by whole periods.
3. Round $y$ once to the declared dtype, breaking ties to even. If the rounded value equals $b$, return the supplied $a$. Otherwise return the rounded value. Use exact equality here. No tolerance or implicit conversion applies.

For `F32` on $[0,1)$, the largest representable value below 1 is $1-2^{-24}$. The midpoint between that value and 1 is $1-2^{-25}$.

| Input $x$ | Exact representative $y$ | Nearest `F32` | Returned `F32` |
| --- | --- | --- | --- |
| $-2^{-26}$ | $1-2^{-26}$ | $1$ | $0$ |
| $-2^{-25}$ | $1-2^{-25}$ | $1$ (even) | $0$ |
| $-3\cdot 2^{-26}$ | $1-3\cdot 2^{-26}$ | $1-2^{-24}$ | $1-2^{-24}$ |
| $1$ | $0$ | $0$ | $0$ |

A midpoint can also round inward. On $[0,1+2^{-23})$, the `F32` input $-2^{-24}$ gives $y=1+2^{-24}$. The even neighbor is 1, so return 1. On $[2,3)$, the `F32` input $2-2^{-23}$ gives $y=3-2^{-23}$, which rounds to 3 and returns 2.

Check both tie directions, the adjacent inputs on either side, exact periods and intervals with a nonzero lower bound. Reapplying the map must preserve the returned bits. Apply these rules equally to standalone scalars and expressions on all eligible backends.

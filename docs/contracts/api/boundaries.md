# Boundaries and indexing

[Position maps](../indexing.md#extending-an-axis) · [Point selection](../indexing.md#point-selection) · [Current local arithmetic](tensors.md#local-arithmetic)

**Next-stage proposal.** The current crate accepts a single `Boundary` for a stencil or convolution. It implements `PRESERVE`, `PERIODIC` and `ZERO`. The per-axis calls and interval operations below describe the proposed API. Two endpoint decisions remain [under review](#endpoint-decisions).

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
| `periodic_representative(&a, &b)` | $a+((x-a)\bmod L)$ in $[a,b)$ |
| `reflection_into_interval(&a, &b)` | $a+\min(r,2L-r)$ in $[a,b]$, where $r=(x-a)\bmod 2L$ |
| `has_odd_reflection_count(&a, &b)` | Logical predicate on the original coordinate, using the same reflection rule. See decision 1 for exact endpoints. |

Use [`result_in`](README.md#where-a-result-goes) for a numerical result. A predicate is a separate observation that can control [`choose`](initialization.md#building-and-evaluating). For example, 3 and 5 both reflect to 1 on $[0,2]$, with odd and even counts respectively. Inspect parity before an in-place update. A reflected coordinate alone cannot recover it. Any change to another quantity belongs to the caller.

```rust
let odd = x.has_odd_reflection_count(&a, &b)?;
let y = (&x).result_in(NEW_OBJ).reflection_into_interval(&a, &b)?.finish();
```

For wrapping and reflection, return an in-range coordinate unchanged, including the sign of zero. Compute parity separately according to decision 1. In periodic mode $b$ is outside and maps to $a$. Determine the interval and reflection parity exactly before rounding the result once to nearest with ties to even, subject to decision 2. Avoid intermediate overflow in $x-a$ or $2L$ and never infer parity from a rounded quotient. Reject nonfinite operands and invalid intervals with `Arithmetic`. Follow the [atomic failure rules](../scalar.md#explicit-types-and-mathematical-domains). A backend that cannot meet the rules must report `Unsupported`.

## Endpoint decisions

1. **Reflection at an exact wall.** Consider the segment from any interior point to the unfolded coordinate $x$. The walls are $a+kL$ for integer $k$. Counting only walls strictly passed matches [PiP's reflection convention](https://github.com/dingyisun0101/Physics-in-Parallel/blob/9108e4af6d1eae5f574e8ef6dcd98f3716cc5f2e/src/space/continuous/boundary.rs#L445-L464). Counting the final contact as well gives the outgoing orientation immediately. At $x=4$ for $[0,2]$, both return 0. The first counts one reflection at 2, the second counts two at 2 and 4. A coordinate alone cannot tell whether an actual trajectory started on a wall.
2. **Rounding at a periodic endpoint.** On $[0,1)$, the `F32` input $-2^{-26}$ wraps exactly to $1-2^{-26}$. Its nearest `F32` value is 1, outside the chosen interval. Returning 0 preserves periodic proximity. Returning $1-2^{-24}$ minimizes the ordinary absolute error among values inside the interval. Rejecting the result makes the rounding conflict explicit. This decision affects only rounding onto the excluded endpoint. An exact integral number of periods always maps to the lower endpoint.

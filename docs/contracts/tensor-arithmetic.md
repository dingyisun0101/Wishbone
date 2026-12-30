# Tensor arithmetic and contraction

[Index identity](indexing.md) determines which entries correspond. The operation determines which indices remain free, which are summed over and which are introduced. Use explicit methods for mathematical operations. Check [domain and dtype](api/README.md#domain-and-dtype) independently. No operation implicitly casts an operand.

## Tensor module contract

**Agreed for 0.0.1.** A tensor owns one logical object with a fixed domain, order and ordered axes. Each valid tuple of indices selects one scalar. All entries share one component dtype. Only [explicit conversion](api/tensors.md#tensors) can change it. A [storage replacement](storage.md#storage-module-contract) preserves the tensor's identity, axes, dtype and values. If a [family changes size](objects.md#changing-membership), the family replaces its underlying tensor.

### Ownership and views

| Action | Identity and axes | Effect on the source |
| --- | --- | --- |
| Borrow a read view | Retain the source identity. The view has its own fixed axes and a map to the source. | Read the mapped entries while the borrow is live. |
| Borrow a writable view | Retain the source identity. Distinct writable entries must select distinct source entries. | Permit exclusive updates within the selection. [Expand storage](storage.md#expanding-structured-storage) when an edit requires it. |
| Calculate with `NEW_OBJ` | An owned tensor result has independent identity and the axes determined by the operation. Surviving indices retain their identities. | Preserve all source values. |
| Calculate through a mutable borrow with `SAME_OBJ` | Preserve the receiver's identity, scalar type and axes. | Apply each successful step to the receiver. Through a writable view, update only its mapped entries. |
| Convert an owned tensor with `SAME_OBJ` | Preserve identity, domain and axes. Change the component dtype explicitly. | Return the converted tensor on success. On failure, return the input to the failed step with the error. |

Compose [view mappings](indexing.md#selection-and-reshaping) back to the owner before checking whether writes overlap. A borrowed broadcast can repeat a source entry and always yields a read view. The conflict rule for a [bulk assignment](api/tensors.md#structural-operations) applies to that single assignment. It cannot grant general writable access to repeated destinations.

An owned structural result has no continuing dependency on a source borrow. If the map repeats a source entry, each resulting position can be edited independently. Storage can share immutable data when it preserves this behavior. An edit must leave the source and all other positions unchanged.

### One calculation step

1. Check the [scalar rules](scalar.md#operation-boundary), pair the requested axes through [Index](indexing.md#index-module-contract) and determine the result's free indices. Check the expected result type and the [destination](api/README.md#where-a-result-goes) before writing. A contraction with no free indices returns a scalar.
2. Give the planner the operation, aligned traversals, input and result types, permitted destination and numerical requirements. The planner and [Storage](storage.md#storage-module-contract) arrange access for an eligible kernel. Tensor code can use the same request with different layouts and backends.
3. On failure, [return the error from this step](api/README.md#failure-information) and leave the destination unchanged. Propagate a worker's error through the invoking tensor operation. A kernel that can fail after writing some entries needs a way to prevent partial changes from reaching the caller. For example, it can validate the inputs before a write pass that cannot fail. Include any extra pass or temporary space in the operation's cost and memory budget.

The unit of success is one step across all participating entries. Earlier successful `SAME_OBJ` steps remain visible if a later step fails. A failed `NEW_OBJ` chain returns no partial result. `finish()` performs no additional computation or write.

### Checking a writable view

Use a signed 8-bit tensor with rows $(1,2,3)$ and $(63,4,5)$. Select the first column by fixing the second index. The resulting writable view has order one. In one `SAME_OBJ` chain, scale by two twice.

| Call | Result returned by this call | Selected column after the call |
| --- | --- | --- |
| First `scale` | `Ok` with the continuing chain | $(2,126)$ |
| Second `scale` | `Err` with category `Arithmetic` and reason `Overflow` because $126\times2=252$ exceeds 127 | $(2,126)$ |

Check the error on the second call before releasing the view. It must identify `scale`, signed 8-bit arithmetic and entry 2 in the view, corresponding to $(2,1)$ in the owner. The caller can propagate it with `?` or handle it directly. There is no `finish()` on this path.

Release the view and check the owner's rows. They must be $(2,2,3)$ and $(126,4,5)$. A first entry of 4 reveals a partial write. A first entry of 1 reveals that the first successful step was lost.

Repeat from the original input using `NEW_OBJ` on a read view. The same overflow must leave both original rows intact. Run both checks with row and column storage. The physical stride must have no effect on the outcome.

### Checking structural results

For each [structural operation](api/tensors.md#structural-operations), compare a direct read with the corresponding `NEW_OBJ` result. Check the logical axes, surviving index identities, domain, dtype and component bits. Run the checks from a tensor and from a noncontiguous view. An owned result must remain usable after the source is dropped.

| Request | Expected outcome |
| --- | --- |
| Compare fixing one row with selecting that row as a singleton collection | The fixed row has one free index. The collection has two. Fixing both axes gives a scalar. |
| Exchange the axes of the [two-row example](../readme/result-in.md#when-should-i-borrow-a-view) | Both forms read 2 at $(2,1)$. Editing that entry through a writable view updates the source at $(1,2)$. Editing the independent result leaves the source unchanged. |
| Reshape the [six particle entries](indexing.md#following-an-identity-through-a-reshape) and flatten the result | Both forms map $(A,y)$ to flat position 5. A reshape with a different entry count fails without modifying the source. |
| Broadcast a single value of 3 over two positions | Both positions read 3. The borrowed result permits no write. Setting the first owned position to 7 leaves the second and the source equal to 3. |

Also exercise an owned chain that permutes the two-row example and then flattens it. Expect $(1,4,2,5,3,6)$ with one destination selection and no intermediate `copy()`. Reject an axis-changing `SAME_OBJ` request before any mutation.

## Pairing entries

Apply these rules to each pair of axes the operation associates.

| Relationship | Rule |
| --- | --- |
| Same index set, same active members in the same logical order | Pair corresponding entries directly. |
| Same index set, same active members in different orders | Align automatically by the shared identities when the correspondence is unique. |
| Same index set, different active members | Reject whole-axis pairing. Select the matching members explicitly or update membership before pairing. |
| Different declared sets, even of equal size | Reject direct pairing. The caller can supply an explicit correspondence. |
| Partially overlapping sets | Require an explicit selection of the participating members. |
| Both axes unlabelled and of equal length | Pair by canonical position. |
| Ambiguous correspondence, including a labelled axis paired with an unlabelled one | Require an explicit mapping. |

Use an alignment map for as long as the index correspondence stays valid. An automatic change of physical layout preserves the correspondence. After a [membership edit](objects.md#changing-membership), check the active identities and order again before reusing the map, even when the axis length stays the same. Account for map construction during preparation and for the cost of indirect access each time it occurs.

## Operations

Each operand keeps its [fixed order and shape](indexing.md#mathematical-conventions). Count the free indices in the result to determine its order. For operands of orders $p$ and $q$, the tensor product has order $p+q$. Contracting $k$ disjoint pairs between them leaves $p+q-2k$ free indices. A trace removes two indices from one operand. Reducing over $k$ distinct axes removes $k$ indices. With no free indices left, return a scalar.

| Operation | Effect on entries |
| --- | --- |
| Addition or subtraction | Combine corresponding entries and retain their indices. |
| Scalar multiplication | Multiply each entry by the scalar. |
| Componentwise multiplication | Multiply corresponding entries and retain their indices. |
| Tensor product | Form all pairs of entries and retain the indices of both factors. |
| Contraction | Pair specified indices and sum their products over their common range. |
| Trace | Identify two indices of one tensor and sum the corresponding diagonal entries. |
| Reduction | Apply the requested reduction along specified indices. |
| Broadcasting | Explicitly specify the additional indices over which an operand repeats. Scalar multiplication already specifies this behavior. |

For example, a contraction over $j$ gives

$$
C^{i}{}_{k} = \sum_{j\in J} A^{i}{}_{j} B^{j}{}_{k}.
$$

Only $j$ is summed. Matrix multiplication uses one such pair. Double contraction uses two pairs. The occurrence of a label in both operands alone never requests a sum.

### Updating a tensor by contraction

For [`SAME_OBJ`](api/tensors.md#contraction-destinations), derive the ordered output axes from the unpaired left axes followed by the unpaired right axes. Compare them with the logical axes of the receiver, including when the receiver is a writable view. A correspondence between contracted axes cannot relabel a free axis.

Compute every output from the values at the start of this step. An earlier write in the same contraction must never supply a later input. The backend can use temporary storage under the [usual memory budget](api/runtime.md#waiting-for-memory). Apply the [whole-step failure rule](#one-calculation-step) to the complete result.

Check the [particle rotation](../readme/result-in.md#can-a-contraction-update-the-same-tensor) on an owned tensor and on a writable view. Pair the component axis of the positions with the first axis of the rotation.

| Trial | Expected outcome |
| --- | --- |
| Use `NEW_OBJ` with the original rotation | The result has rows $(-2,1)$ and $(-4,3)$. The source keeps $(1,2)$ and $(3,4)$. |
| Use `SAME_OBJ` with the original rotation | The receiver now has rows $(-2,1)$ and $(-4,3)$. The second component in each row uses the original first component. Entries outside a view stay unchanged. |
| Give the rotation's second axis a fresh index set with the same labels, reverse its active order, or change its role, one change per trial | Each `SAME_OBJ` call fails before mutation. Each `NEW_OBJ` result carries the requested output axis. |
| Change only the order of the rotation's first axis and reorder its rows accordingly | Pairing by identity still gives the original rotation. The free axis is unchanged, so `SAME_OBJ` succeeds. |

### Rounding in contractions

**Agreed for 0.0.1.** Within one floating-point contraction, a kernel may use fused multiply-add to evaluate $a b + c$ with a single rounding, where $c$ is the accumulator. This also applies to [vector inner products and matrix multiplication](objects.md#operations-by-form). Preserve the declared component dtype, accuracy requirements and [reproducibility policy](backends.md#thread-independent-bitwise-reproducibility).

With separate calls to `componentwise_multiply` and `reduce`, each product has already been rounded when the reduction begins. Preserve that [intermediate result](scalar.md#operation-boundary) and report any failure from the method where it occurs.

For a check, use two `Tensor<Real, F32, 1>` inputs $x=(-1,1+2^{-13})$ and $y=(1,1-2^{-13})$ with matching axes. Round to nearest with ties to even. The exact second product is $1-2^{-26}$.

| Calculation | Expected result |
| --- | --- |
| Multiply componentwise, then sum | The products round to $(-1,1)$. Their sum is 0. |
| Contract with separately rounded products | The same rounded products give 0. |
| Contract by accumulating the first product, then fusing the second multiplication and addition | The accumulator starts the fused operation at $-1$. Rounding once gives $-2^{-26}$. |

The two contraction cases describe possible kernel choices for the same request. Check each available path against its expected rounding behavior.

### Integer reductions

**Agreed for 0.0.1.** For `Reduction::SUM` and `Reduction::PRODUCT` with integer components, use the [dtype at the start of the reduction](api/tensors.md#result-order-and-dtype) for every addition or multiplication and for the result. For each output entry, hold the free indices fixed. Start with the additive or multiplicative identity and visit the reduced axes in [canonical order](indexing.md#mathematical-conventions), with the last reduced axis in the input varying fastest. For a view, use its logical axes and member order.

Apply the [scalar arithmetic rules](api/values.md#conversion-and-arithmetic) at each step of that sequence. If any intermediate result overflows, `reduce` returns `Arithmetic` with reason `Overflow`. A later cancellation or zero cannot erase the error. The [whole reduction fails](#one-calculation-step). A backend may parallelize the work if it preserves these results and failures.

Check the following cases with different storage layouts and worker counts. Each input has type `Tensor<Real, I8, 1>` and the reduction removes its only axis.

| Input | Steps in a `NEW_OBJ` chain | Expected outcome |
| --- | --- | --- |
| $(120,20,-20)$ | Sum | Overflow at entry 2 because $120+20=140$. |
| $(120,-20,20)$ | Sum | `Scalar<Real, I8>` equal to 120. All partial sums fit. |
| $(120,20,-20)$ | Convert to `I64`, then sum | `Scalar<Real, I64>` equal to 120. |
| $(120,20,-20)$ | Sum, then convert to `I64` | The sum fails. The conversion never runs. |
| $(64,2,0)$ | Product | Overflow at entry 2 because $64\times2=128$. |

Also sum over both axes of a `Tensor<Real, I8, 2>` with rows $(120,20)$ and $(-20,0)$. Canonical order reaches 140 at $(1,2)$ even in column storage. A view exchanging the axes visits $-20$ before $20$ and gives 120.

### Floating-point reductions

**Agreed for 0.0.1.** For `Reduction::SUM` and `Reduction::PRODUCT` with floating-point components, Wishbone may regroup the terms contributing to each output entry. Each group uses the declared component dtype. The selected axes, participating entries and applicable accuracy requirements stay the same.

| Runtime setting | Grouping and result |
| --- | --- |
| Ordinary execution (default) | The planner can choose a grouping for sustained performance. Different groupings can give different rounded results. |
| [Bitwise reproducibility](backends.md#thread-independent-bitwise-reproducibility) | Use a deterministic grouping independent of worker count and scheduling. With the same logical inputs, numerical settings, hardware and build, every output component must have identical bits across runs. |

For example, reduce the three `F32` entries $(a,1,-a)$ with $a=2^{24}$. Round each addition to nearest with ties to even. Grouping the first two entries rounds $a+1$ to $a$, giving a final sum of 0. Grouping the last two first gives the exactly representable $1-a$, then a final sum of 1.

Both groupings use `F32`. A reproducible parallel sum can differ from a sequential sum. Check [numerical accuracy](release.md#correctness-comes-first) separately from [agreement across worker counts](backends.md#checking-worker-independence).

## Particle momentum

For a particle label $a$ and spatial component $i$, let $p^i(a)=m(a)v^i(a)$. Align the particle indices and explicitly broadcast mass over $i$. Both $a$ and $i$ remain free. For one component, take masses in the order $A,B$ with values $2,3$ and velocities in the order $B,A$ with values $10,20$. The result is $p^i(A)=40$ and $p^i(B)=30$.

Wishbone performs the requested numerical operations. NSwan or another caller interprets variance, metrics, physical units, coordinate systems, changes of basis and Einstein summation. Raising or lowering an index requires the caller to supply the corresponding operation.

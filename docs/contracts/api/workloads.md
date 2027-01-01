# Caller walkthroughs

[Wishbone contracts](../README.md) · [Public API](README.md)

[Imports](imports.md) · Start with the [prelude](imports.md). Add `discrete::*` for boundary rules, `graph::*` for graph computation, `serialization::*` for checkpoints and `runtime::*` for policy controls. Each path starts at `wishbone`.

These examples give the calls and expected results for the [seven release workloads](../backends.md#representative-workloads). See [implementation status](../implementation-plan.md#implementation-status) for the cases already covered by focused tests.

At application startup, call [`let runtime = Runtime::DEFAULT.start()?;`](runtime.md#runtime-access) once. Supply a custom configuration here if needed. All examples in the same process share this setup, including those called through libraries. No workload or worker repeats it.

Numerals and tuples below describe mathematical values. Every numerical input and output uses [wrapped scalars](values.md#scalars), including the elements of `Values` and `Exceptions`. Every calculation selects its [destination](README.md#where-a-result-goes) once and ends with `finish()` on success. The particle example spells out both calls. Later descriptions use the same convention.

## Particle dynamics

Update two Cartesian positions with $\Delta t=1/2$. Both objects use the same particle identities. The caller receives velocities in the reverse order.

| Step | Caller request | Expected effect |
| --- | --- | --- |
| Declare values | Use `Tensor<Real, F64, 2>` for positions and velocities. Declare the step size with `scalar!(Real, F64, 0.5)`. | A `Scalar<Real, F64>` equal to 0.5, matching the entries of both tensors |
| Declare axes | Use `IndexSet.new` once for particles $A,B$ and once for components $x,y,z$. Use `Axis.new` to request particle orders $A,B$ and $B,A$ over the same set. | Two valid particle orders with one shared component axis |
| Create positions | Use `Tensor.new` with the position axes and `Values` in order $(1,2,3,4,5,6)$. | Positions $A=(1,2,3)$ and $B=(4,5,6)$ |
| Create velocities | Use `Tensor.new` with the reversed particle axis and `Values` in order $(0,-2,4,2,0,-2)$. | Velocities $B=(0,-2,4)$ and $A=(2,0,-2)$ |
| Interpret | Use `Family::from_tensor(data, roles)?` on each tensor with the particle axis for membership and the component axis for each vector. | Two owned families of vectors |
| Compute displacement | `(&velocities).result_in(NEW_OBJ).scalar_multiplication(&step)?.finish()` | A new displacement family. Velocities are unchanged. |
| Advance positions | `(&mut positions).result_in(SAME_OBJ).componentwise_addition(&displacements, Pairing::ALIGNED)?.finish()` | Positions become $A=(2,2,2)$ and $B=(4,4,8)$. The caller keeps the original object. |
| Inspect | Use `borrow_member` with `ByIndex` for each particle. Use `result_in(NEW_OBJ)`, `reduce` with `Reduction::SUM` on the particle axis and `finish()`. | Sum $(6,6,10)$. The separate member checks catch a positional pairing error that the sum alone would miss. |

Replacing the velocity particle set with an independently created set containing the same labels must fail at alignment. The position family must retain its original entries.

### Assembling particle velocities

Repeat the velocity construction using the [family constructors](objects.md#constructing-a-family). Keep the particle axis in order $B,A$ and the component axis in order $x,y,z$.

| Input | Expected result |
| --- | --- |
| `Family::new(particles, components, values)?` with entries $(0,-2,4,2,0,-2)$ | The vectors for $B$ and $A$ are $(0,-2,4)$ and $(2,0,-2)$ respectively. |
| `Family::from_members(particles, &vectors)?` with the vector for $B$ first and the vector for $A$ second | The same two vectors and particle identities. The family is independent of both sources. |
| Keep the first vector and supply the second in order $z,y,x$ with entries $(-2,0,2)$ over the same component set | The family still reads $(2,0,-2)$ for $A$ in order $x,y,z$. |
| Supply just one vector, or give the second vector an independently created component set with the same labels | Construction fails. The inputs keep their values and identities. |

With each successful family, repeat the displacement and position update from the same starting positions. Expect $A=(2,2,2)$ and $B=(4,4,8)$.

For `from_members`, edit the first source vector and verify the assembled family still holds the original velocity for $B$. Edit the family's second member and verify the source vector for $A$ stays unchanged. Repeat with an empty particle axis. An empty list of `Vector<Real, F64>` supplies no component axis, so `from_members` fails. Direct construction with the $x,y,z$ axis and empty values preserves all three component identities for future insertions.

### Following a particle across row orders

After the first update, select positions in order $B,A$ through a read view. Keep the original particle and component indices. Both the source and the view have shape $2\times3$. Compare the [three addresses](tensors.md#indices-and-axes) below.

| Read | Source $A,B$ | View $B,A$ |
| --- | --- | --- |
| `ByIndex` for $(B,x)$ | 4 at $(2,1)$ | 4 at $(1,1)$ |
| `Canonical` at $(2,1)$ | 4 for $B$ | 2 for $A$ |
| `Flat` at position 4 | 4 for $B$ | 2 for $A$ |

Use `NEW_OBJ` to add the existing displacements in order $B,A$ to the view with `Pairing::ALIGNED` pairing. Expect $B=(4,3,10)$ followed by $A=(3,2,1)$. Reusing the source's reversed correspondence here would swap the displacements. The original positions must remain at step one.

### Rotating particle velocities

Start each trial with the original velocities in order $B,A$. Let $R$ turn a vector through a quarter turn about the positive $z$ axis, taking $(x,y,z)$ to $(-y,x,z)$. Its inverse takes $(x,y,z)$ to $(y,-x,z)$. Both use the original component indices.

Use [`matrix_vector_product` on the velocity family](objects.md#applying-a-matrix-to-a-family-of-vectors) with `Pairing::ALIGNED`. Check the following results in the receiver's order.

| Argument | Expected result |
| --- | --- |
| One matrix $R$ | $B=(2,0,4)$ and $A=(0,2,-2)$ |
| A matrix family in order $A,B$ with $R$ for $A$ and $R^{-1}$ for $B$ | $B=(-2,0,4)$ and $A=(0,2,-2)$ |
| A family containing only the matrix for $A$ | Pairing fails. Both original velocities remain unchanged. |

Repeat with each destination. A successful `NEW_OBJ` result leaves the initial velocities intact. A successful `SAME_OBJ` call updates both particles together. With statistics enabled, check that each call counts as one operation regardless of the worker count.

### Sharing rotations across time

Give `velocities` two membership axes, times $t_1,t_2$ and particles $B,A$. Use distinct index sets for time and particle. Give `rotations` only the particle axis in order $A,B$ with the same $R$ and $R^{-1}$ as above. Both receiver axes have length two. The shared particle set [identifies the pairing](objects.md#sharing-across-family-axes).

```rust
let rotated = (&velocities)
    .result_in(NEW_OBJ)
    .matrix_vector_product(&rotations, Pairing::ALIGNED)?
    .finish();
```

| Time | Input for $B$ | Input for $A$ | Output for $B$ | Output for $A$ |
| --- | --- | --- | --- | --- |
| $t_1$ | $(0,-2,4)$ | $(2,0,-2)$ | $(-2,0,4)$ | $(0,2,-2)$ |
| $t_2$ | $(1,2,3)$ | $(4,5,6)$ | $(2,-1,3)$ | $(-5,4,6)$ |

Repeat with `SAME_OBJ` and check both times in the original order. Then start again from the original velocities and supply the same two matrices indexed by time, $R$ at $t_1$ and $R^{-1}$ at $t_2$. The call and shapes stay the same. Now $B$ at $t_1$ gives $(2,0,4)$ and $A$ at $t_2$ gives $(5,-4,6)$.

Check three invalid particle pairings separately. Omit the matrix for $B$, use a separately created particle set with the same labels, or give the receiver two membership axes over the same particle set without distinguishing them. Each `SAME_OBJ` request must fail before any velocity changes.

### Changing particle membership

On a separate copy of the particle example after the first update, retain the original indices for $A$ and $B$. Use [`edit_membership`](objects.md#indexed-families) to remove $A$ from positions alone. The same index for $B$ now finds $(4,4,8)$ at position 1. Looking up $A$ in positions fails. Its velocity remains $(2,0,-2)$.

A whole-family update with both velocities must fail before changing positions. Select the singleton $B$ in both families, with write access to positions and read access to velocities. Repeat the update to obtain $(4,3,10)$ for $B$. Release both views.

Try to reinsert $A$ with a two-component position. The edit must fail and leave $B$ as the only active position. Reinserting $A$ with its original index and a three-component position restores matching membership.

For an equal-length check, start with a shared particle set $A,B,C$ and active members $A,B$ in both families. Replace $A$ with $C$ in positions alone. Both families still contain two vectors. An aligned addition of the velocity-derived displacements to positions must fail without writing any entry because $C$ has no corresponding velocity.

### Adding a particle to several families

Start with a shared particle set $A,B,C$ and three owned families containing $A,B$. Positions and velocities each hold three-component vectors. Masses hold scalars. Use the same index for $C$ in all three changes in one [`Family.edit_membership`](objects.md#independent-and-grouped-edits) call.

| Trial | Position for $C$ | Velocity for $C$ | Mass for $C$ | Expected result |
| --- | --- | --- | --- | --- |
| Invalid velocity | $(7,8,9)$ | $(0,2)$ | $4$ | Report the velocity shape error for $C$. All three families retain their original members, values and order. |
| Corrected velocity | $(7,8,9)$ | $(0,2,-2)$ | $4$ | All three families gain $C$. Looking up $C$ in each returns the corresponding value. |

Removing $C$ from those same three families in one call restores their original membership. A fourth family sharing the particle set but omitted from the group remains unchanged throughout.

## Dense linear algebra

Create a matrix directly with `Matrix::new(rows, columns, values, Property::GENERAL)?`. Supply two row indices, three column indices and `Values` in the order $3,4,0,0,1,0$. This gives rows $(3,4,0)$ and $(0,1,0)$. Borrow the [transposed view](objects.md#products-and-reductions). On the original matrix use `result_in(NEW_OBJ)` and pass that view to `matrix_multiplication`. Pair the component axes. The result has entries $25,4,4,1$ in canonical order. Repeat with `Matrix::from_tensor(data, roles, Property::GENERAL)?` on an owned tensor of the same entries and with `Matrix::borrow(view, roles, Property::GENERAL)?` over a strided selection. Check that all three products agree.

Use `as_tensor` on the original matrix to obtain a read view. Pass it to `Family::borrow(view, roles)?` with particles selecting members and spatial components forming vectors. Choose `result_in(NEW_OBJ)` and take the `InnerProduct::EUCLIDEAN` inner product of each vector with itself. The result contains only the two values $25,1$. Both interpretations share the original entries.

### Breaking symmetry

Use `Matrix::from_tensor(data, roles, Property::SYMMETRIC)?` for $A$ with rows $(1,2)$ and $(2,3)$ and positional axes. For $x=(1,1)^{\mathsf T}$, both $Ax$ and $A^{\mathsf T}x$ give $(3,5)^{\mathsf T}$. Release the transposed view. Use `write_component` to set $A_{12}=7$. Read back $A_{21}=2$. Check that `describe` no longer lists symmetry. Calling `matrix.declare_properties(Property::SYMMETRIC)` now returns `Constraint` and preserves both entries.

Repeat both products with a fresh transposed view. Expect $Ax=(8,5)^{\mathsf T}$ and $A^{\mathsf T}x=(3,10)^{\mathsf T}$. These distinct answers check that Wishbone has stopped using symmetry even when the [edit](../objects.md#checking-a-matrix-edit) required no storage change.

Release the new view and restore $A_{12}=2$. The matrix is symmetric again. Now `matrix.declare_properties(Property::SYMMETRIC)?` succeeds. Check the original products. If the first edit forced expansion, [repeating this sequence](../runtime.md#checking-symmetry-changes) must reuse the expanded storage even when the caller declares symmetry after every restoration.

### Checking the same layout with different matrices

Use the [two matrices with the same upper triangle](../storage.md#reconstructing-omitted-entries). Declare `Property::SYMMETRIC` for $S$ and `Property::UPPER_TRIANGULAR` for $U$. With $x=(1,1)^{\mathsf T}$, verify $Sx=(3,5)^{\mathsf T}$ and $Ux=(3,3)^{\mathsf T}$. A symmetry declaration must fail for $U$. Repeat with `Property::GENERAL` for both and check the same products. Internal tests cover full and packed buffers without exposing a storage choice in the calls.

## Sparse linear algebra

Use `Matrix::new(rows, columns, exceptions, Property::GENERAL)?` for a $3\times3$ matrix $M$. Supply `Exceptions` over a background of zero with 2 at $(1,2)$ and 3 at $(3,1)$. Use `Vector::new(components, values)?` for $x=(1,2,3)^{\mathsf T}$. Start each product with `result_in(NEW_OBJ)`. With positional pairing, `matrix_multiplication` gives $(4,0,3)^{\mathsf T}$. Applying `matrix_multiplication` to a borrowed transposed view gives $(9,2,0)^{\mathsf T}$. The caller supplies the same matrix to each step.

## Field evolution

Start with a one-dimensional tensor $x=(0,0,4,0,0)$ and a wrapped scalar `half` of the same dtype. The update $y_i=(x_{i-1}+x_{i+1})/2$ leaves the endpoints fixed.

```rust
(&mut field)
    .result_in(SAME_OBJ)
    .stencil(Boundary::PRESERVE, |x| {
        x.offset([-1])
            .scalar_addition(x.offset([1]))
            .scalar_multiplication(&half)
    })?
    .finish();
```

The first two steps yield $(0,2,0,2,0)$ and $(0,0,2,0,0)$. Each step reads both neighbors from the same input. The equivalent explicit chain selects two shifted views, adds them componentwise, multiplies the sum by `half` and assigns the result to the interior. The stencil expresses the entire step in one operation.

### Convolution on the interior

With `zero` of the same dtype, build a reusable kernel.

```rust
let kernel = Tensor::new(
    [Axis::new(3, None)],
    Values([half, zero, half]),
)?;
let weighted = (&field)
    .result_in(NEW_OBJ)
    .convolution(&kernel, [1], Boundary::PRESERVE)?
    .finish();
```

In exact arithmetic this computes the same interior update. The radius is one, the kernel spans three sites and two weights are nonzero. A centered length-one kernel would use only the current site.

The stencil rounds the neighbor sum before multiplying by one half. The convolution rounds each product before addition. Two maximum finite positive F64 neighbors overflow when summed first, while adding their halves gives a finite value. The zero center weight is skipped, so an infinite center does not contribute a NaN through multiplication by zero.

A [nonlinear stencil](tensors.md#local-arithmetic) can multiply two neighboring samples together. A fixed convolution is linear in its samples and cannot express that rule.

## Tensor contraction

Create the array with rows $(1,2)$ and $(3,4)$ and labelled axes. Use `borrow_slice` with `AxisSelection::members` to read the rows in reverse order, keeping both columns. Use `result_in(NEW_OBJ)` on the original tensor and pass this view to `tensor_contraction`, pairing rows with rows and columns with columns by identity. The result is the `Scalar` $1^2+2^2+3^2+4^2=30$.

## Graph computation

Supply the [three-edge example](../graphs.md#round-trip-checks) as `GraphRecords` for `Graph<Directed, Binary>`. Query `incidences` with `RoleFilter::ALL` on vertex $B$. Expect four occurrences, including the two ends of the loop. Vertex $C$ has none.

Use `result_in(NEW_OBJ)` and request `Occurrences` with `Fidelity::LOSSLESS` through `represent`. Pass the representation with its recorded interpretation to `Graph.new`. Check both type parameters, all six incidence identities, the three weights and the isolated vertex. Requesting only a matrix of summed weights requires an explicit `Projection` that permits the lost information.

In a single `edit`, change the weight of $e_1$ from 2 to 5 and insert an edge of weight $1$ with tails $A,B$ and head $C$. The binary graph must return `Err` for the incompatible arity. Verify that $e_1$ still has weight 2 and the three original edges and six incidences remain intact.

Repeat from the same initial records declared as `Graph<Directed, Hyper>`. The edit now sets the weight of $e_1$ to 5 and adds one edge with three incidences, giving four edges and nine incidences.

### Constructing a graph from edges

Use [`Graph::from_edges`](graphs.md#construction-from-an-edge-list) with vertices $A,B,C$ and the three edge identities and endpoint pairs in the [original binary graph](../graphs.md#round-trip-checks). Check two incidences at $A$, four at $B$ and none at $C$. The incidences of $e_3$ have different identities and opposite roles at the same vertex.

| Trial | Expected result |
| --- | --- |
| Construct twice from the same vertex and edge indices | Both graphs retain those indices. Each graph has six fresh incidence identities. |
| Reconstruct one graph from its complete records or a lossless occurrence representation | Every original incidence retains its identity, vertex, edge and role. |
| Supply the same edge identity twice, or supply a vertex from a different set with the same label | Each input fails without returning a partial graph. |
| Keep the vertex set and supply no edges | Three isolated vertices, no edges and no incidences. The type remains `Graph<Directed, Binary>`. |
| Give one edge tails $A,A$ and head $B$ | The binary constructor rejects the third occurrence. `Graph<Directed, Hyper>` retains both tail incidences and the head incidence. |

### Updating edge weights

Use the [original binary graph](../graphs.md#round-trip-checks) with `Scalar<Real, I8>` weights $(2,-2,0)$ in edge order $e_1,e_2,e_3$. Declare `weight` with `AttributeKey::<Real, I8, 1>::new("weight")?`. Start each trial from these weights. Release the [attribute view](graphs.md#numerical-attribute-views) before inspecting the graph.

| Request | Expected outcome |
| --- | --- |
| Borrow the weights through `&graph` and multiply by 3 with `NEW_OBJ` | The result holds $(6,-6,0)$. The graph still holds $(2,-2,0)$. |
| Borrow the weights through `&mut graph` and multiply by 3 with `SAME_OBJ` | Reading the graph again gives $(6,-6,0)$. A new lossless occurrence representation carries those values by edge identity. |
| Borrow the weights through `&mut graph` and multiply by $-64$ with `SAME_OBJ` | The first product $-128$ fits. The second is 128, so `scalar_multiplication` reports `Arithmetic` with reason `Overflow` at $e_2$. All three weights remain $(2,-2,0)$. |
| Set the weight of $e_1$ to zero through a writable view | Only $e_1$ changes. Both parallel edges from $A$ to $B$ still exist and $e_2$ retains weight $-2$. |

In every trial, verify the original three edge identities, all six incidences, the loop at $B$ and the isolated vertex $C$. Repeat the successful update on one time slice of an edge-by-time attribute with an order-two key. Check that other times stay unchanged.

### Checking typed keys

Use the same [edge weight key](graphs.md#typed-attribute-keys) to read the original values, request write access, and read the updated values after the write borrow ends. Check these lookups separately.

| Request | Expected outcome |
| --- | --- |
| Use the name `weight` with `Complex`, `F64` or order two, changing one parameter at a time | Each lookup fails with `Type` before exposing a view. The three `Real, I8` weights remain unchanged. |
| Request `weight` on vertices when only edges carry it | Return `Index`. The edge attribute stays untouched. |
| Remove the last edge while retaining the weight attribute, then reuse the key | The view has order one and extent zero. A mismatched key still fails. |
| Restore the original graph with `Restore::READ` and use its edge set with the same key | Reading succeeds. A write request fails with `Access`. |

## Simulation checkpointing

Exercise the entire [serialization round trip](datasets.md) in memory. After the first particle update, use `Dataset.new` to name positions, velocities and the step size. Call `serialize` with `Purpose::CHECKPOINT`. Keep the resulting snapshot and advance the live simulation one more step.

Call `deserialize` on the snapshot with `Roots::ALL` and `Restore::WORKING`. Repeat using the representation returned by `parts` and reconstructed with `Snapshot.from_parts`. Neither path needs a file or a destination.

| Observation | Position of $A$ | Position of $B$ |
| --- | --- | --- |
| Live state after step two | $(3,2,1)$ | $(4,3,10)$ |
| Reconstructed step one from the snapshot | $(2,2,2)$ | $(4,4,8)$ |
| Reconstructed step one from the supplied parts | $(2,2,2)$ | $(4,4,8)$ |

For each reconstructed dataset, take the position family with `take` and borrow the other two roots with `get`. Obtain $B$ from the position axis. The same index must resolve to position row 2 and velocity row 1. Repeat the update once and check that both results match the live state at step two. The original snapshot must still reproduce step one.

In a separate fixture, supply a copy with a changed particle chunk and the original manifest. Require `Integrity` before exposing any requested object. Repeat with an absent required region and check that the error identifies it. Verify both cases with statistics disabled.

## Observing any workload

Use the handle from setup or retrieve the [shared runtime](runtime.md) with `Runtime::current()?`. To measure every operation in an interval, enable `.log_from(NORMAL)` and take `runtime.statistics()` snapshots before and after the calculation. Apply `since` to the later snapshot with the earlier one. Filter by tensor identity if other simulations run in the same process.

For the particle example, use [`operations()`](runtime.md#statistics) after the first update to identify the computation dtype and any emulation. The first update must put $A$ at $(2,2,2)$. Observation must leave it there until the application requests the next step. Once the workload stabilizes, measure the next interval separately. When the filtered reports are implemented, request `Report::LAYOUTS` ordered by total time, `Report::WORKSPACE` for packing costs and `Report::SERIALIZATION` for encoding and decoding costs.

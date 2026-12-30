# Caller walkthroughs

[Public API](README.md) · Review draft

These examples trace the proposed calls and expected values for the [seven release workloads](../backends.md#representative-workloads). They describe behavior for review. No examples have been executed.

At application startup, call [`let runtime = Runtime::setup(RuntimeConfig::default())?;`](runtime.md#runtime-access) once. Supply a custom configuration here if needed. All examples in the same process share this setup, including those called through libraries. No workload or worker repeats it.

Numerals and tuples below describe mathematical values. Every numerical input and output uses [wrapped scalars](values.md#scalars), including the elements of `Values` and `Exceptions`. Every calculation selects its [destination](README.md#where-a-result-goes) once and ends with `finish()` on success. The particle example spells out both calls. Later descriptions use the same convention.

## Particle dynamics

Update two Cartesian positions with $\Delta t=1/2$. Both objects use the same particle identities. The caller receives velocities in the reverse order.

| Step | Caller request | Expected effect |
| --- | --- | --- |
| Declare values | Use `Tensor<Real, F64, 2>` for positions and velocities. Declare the step size with `scalar!(Real, F64, 0.5)`. | A `Scalar<Real, F64>` equal to 0.5, matching the entries of both tensors |
| Declare axes | Use `IndexSet.new` once for particles $A,B$ and once for components $x,y,z$. Use `Axis.new` to request particle orders $A,B$ and $B,A$ over the same set. | Two valid particle orders with one shared component axis |
| Create positions | Use `Tensor.new` with the position axes and `Values` in order $(1,2,3,4,5,6)$. | Positions $A=(1,2,3)$ and $B=(4,5,6)$ |
| Create velocities | Use `Tensor.new` with the reversed particle axis and `Values` in order $(0,-2,4,2,0,-2)$. | Velocities $B=(0,-2,4)$ and $A=(2,0,-2)$ |
| Interpret | Use `Family.new` on each tensor with the particle axis for membership and the component axis for each vector. | Two owned families of vectors |
| Compute displacement | `(&velocities).result_in(NEW).scale(&step)?.finish()` | A new displacement family. Velocities are unchanged. |
| Advance positions | `(&mut positions).result_in(SELF).add(&displacements, Aligned)?.finish()` | Positions become $A=(2,2,2)$ and $B=(4,4,8)$. The caller keeps the original object. |
| Inspect | Read each `member` by identity. Use `result_in(NEW)`, `reduce` with `Sum` on the particle axis and `finish()`. | Sum $(6,6,10)$. The separate member checks catch a positional pairing error that the sum alone would miss. |

Replacing the velocity particle set with an independently created set containing the same labels must fail at alignment. The position family must retain its original entries.

### Following a particle across row orders

After the first update, select positions in order $B,A$ through a read view. Keep the original particle and component indices. Both the source and the view have shape $2\times3$. Compare the [three addresses](tensors.md#indices-and-axes) below.

| Read | Source $A,B$ | View $B,A$ |
| --- | --- | --- |
| `ByIndex` for $(B,x)$ | 4 at $(2,1)$ | 4 at $(1,1)$ |
| `Canonical` at $(2,1)$ | 4 for $B$ | 2 for $A$ |
| `Flat` at position 4 | 4 for $B$ | 2 for $A$ |

Use `NEW` to add the existing displacements in order $B,A$ to the view with `Aligned` pairing. Expect $B=(4,3,10)$ followed by $A=(3,2,1)$. Reusing the source's reversed correspondence here would swap the displacements. The original positions must remain at step one.

### Changing particle membership

On a separate copy of the particle example after the first update, retain the original indices for $A$ and $B$. Use [`edit`](objects.md#indexed-families) to remove $A$ from positions alone. The same index for $B$ now finds $(4,4,8)$ at position 1. Looking up $A$ in positions fails. Its velocity remains $(2,0,-2)$.

A whole-family update with both velocities must fail before changing positions. Select the singleton $B$ in both families, with write access to positions and read access to velocities. Repeat the update to obtain $(4,3,10)$ for $B$. Release both views.

Try to reinsert $A$ with a two-component position. The edit must fail and leave $B$ as the only active position. Reinserting $A$ with its original index and a three-component position restores matching membership.

For an equal-length check, start with a shared particle set $A,B,C$ and active members $A,B$ in both families. Replace $A$ with $C$ in positions alone. Both families still contain two vectors. An aligned addition of the velocity-derived displacements to positions must fail without writing any entry because $C$ has no corresponding velocity.

### Adding a particle to several families

Start with a shared particle set $A,B,C$ and three owned families containing $A,B$. Positions and velocities each hold three-component vectors. Masses hold scalars. Use the same index for $C$ in all three changes in one [`Family.edit`](objects.md#independent-and-grouped-edits) call.

| Trial | Position for $C$ | Velocity for $C$ | Mass for $C$ | Expected result |
| --- | --- | --- | --- | --- |
| Invalid velocity | $(7,8,9)$ | $(0,2)$ | $4$ | Report the velocity shape error for $C$. All three families retain their original members, values and order. |
| Corrected velocity | $(7,8,9)$ | $(0,2,-2)$ | $4$ | All three families gain $C$. Looking up $C$ in each returns the corresponding value. |

Removing $C$ from those same three families in one call restores their original membership. A fourth family sharing the particle set but omitted from the group remains unchanged throughout.

## Dense linear algebra

Use `Matrix::new(data, roles, General)?` on a tensor with rows $(3,4,0)$ and $(0,1,0)$. Borrow the [transposed view](objects.md#products-and-reductions). On the original matrix use `result_in(NEW)` and `multiply` by that view. Pair the component axes. The result has entries $25,4,4,1$ in canonical order. Repeat with `Matrix::borrow(view, roles, General)?` over a strided selection containing the same values.

Use `as_tensor` on the original matrix to obtain a read view. Pass it to `Family.borrow` with particles selecting members and spatial components forming vectors. Choose `result_in(NEW)` and take the `Euclidean` inner product of each vector with itself. The result contains only the two values $25,1$. Both interpretations share the original entries.

### Breaking symmetry

Use `Matrix::new(data, roles, Symmetric)?` for $A$ with rows $(1,2)$ and $(2,3)$ and positional axes. For $x=(1,1)^{\mathsf T}$, both $Ax$ and $A^{\mathsf T}x$ give $(3,5)^{\mathsf T}$. Release the transposed view. Use `write` to set $A_{12}=7$. Read back $A_{21}=2$. Check that `describe` no longer lists symmetry. Calling `matrix.declare_properties(Symmetric)` now returns `Constraint` and preserves both entries.

Repeat both products with a fresh transposed view. Expect $Ax=(8,5)^{\mathsf T}$ and $A^{\mathsf T}x=(3,10)^{\mathsf T}$. These distinct answers check that Wishbone has stopped using symmetry even when the [edit](../objects.md#checking-a-matrix-edit) required no storage change.

Release the new view and restore $A_{12}=2$. The matrix is symmetric again. Now `matrix.declare_properties(Symmetric)?` succeeds. Check the original products. If the first edit forced expansion, [repeating this sequence](../runtime.md#checking-symmetry-changes) must reuse the expanded storage even when the caller declares symmetry after every restoration.

### Checking the same layout with different matrices

Use the [two matrices with the same upper triangle](../storage.md#reconstructing-omitted-entries). Declare `Symmetric` for $S$ and `UpperTriangular` for $U$. With $x=(1,1)^{\mathsf T}$, verify $Sx=(3,5)^{\mathsf T}$ and $Ux=(3,3)^{\mathsf T}$. A symmetry declaration must fail for $U$. Repeat with `General` for both and check the same products. Internal tests cover full and packed buffers without exposing a storage choice in the calls.

## Sparse linear algebra

Use `Tensor.new` for a $3\times3$ array with `Exceptions` over a background of zero. Set $(1,2)$ to 2 and $(3,1)$ to 3. Use `Matrix::new(data, roles, General)?` for $M$ and `Vector.new` for $x=(1,2,3)^{\mathsf T}$. Start each product with `result_in(NEW)`. With positional pairing, `multiply` gives $(4,0,3)^{\mathsf T}$. Applying `multiply` to a borrowed transposed view gives $(9,2,0)^{\mathsf T}$. The caller supplies the same matrix to each step.

## Field evolution

Use `Tensor.new` with positional indices for $(0,0,4,0,0)$. Borrow the left and right neighbors using `select` with read access and inclusive ranges $1$ through $3$ and $3$ through $5$. These two unlabelled views pair by local position.

With `half` holding the wrapped factor $1/2$, compute the interior with `(&left).result_in(NEW).add(&right, Aligned)?.scale(&half)?.finish()`. Release the read views. Use `assign` with `Reject` on the interior range $2$ through $4$. The endpoints stay zero. The first two steps yield $(0,2,0,2,0)$ and $(0,0,2,0,0)$.

## Tensor contraction

Create the array with rows $(1,2)$ and $(3,4)$ and labelled axes. Use `select` with `Members` to read the rows in reverse order, keeping both columns. Use `result_in(NEW)` on the original tensor and `contract` with this view, pairing rows with rows and columns with columns by identity. The result is the `Scalar` $1^2+2^2+3^2+4^2=30$.

## Graph computation

Supply the [three-edge example](../graphs.md#round-trip-checks) as `GraphRecords` for `Graph<Directed, Binary>`. Query `incidences` with `All` on vertex $B$. Expect four occurrences, including the two ends of the loop. Vertex $C$ has none.

Use `result_in(NEW)` and request `Occurrences` with `Lossless` through `represent`. Pass the representation with its recorded interpretation to `Graph.new`. Check both type parameters, all six incidence identities, the three weights and the isolated vertex. Requesting only a matrix of summed weights requires an explicit `Projection` that permits the lost information.

In a single `edit`, change the weight of $e_1$ from 2 to 5 and insert an edge of weight $1$ with tails $A,B$ and head $C$. The binary graph must return `Err` for the incompatible arity. Verify that $e_1$ still has weight 2 and the three original edges and six incidences remain intact.

Repeat from the same initial records declared as `Graph<Directed, Hyper>`. The edit now sets the weight of $e_1$ to 5 and adds one edge with three incidences, giving four edges and nine incidences.

## Simulation checkpointing

Use [`runtime.io()`](runtime.md#io-access) to `open` a store with publication authority. After the first particle update, use `Dataset.new` to name positions, velocities and the step size. Call `save` with that store, the dataset and `Checkpoint`. The synchronous default completes publication before returning. Call `wait` to obtain the first receipt.

On the same runtime, call `runtime.configure(CheckpointMode::Background)?`. Make a new save description for the same state and repeat the same `save` call. Advance the live simulation one more step while publication is pending. Call `wait` for the second receipt. Open each checkpoint with `open_snapshot` and use `restore` for all roots with `Working` access.

| Observation | Position of $A$ | Position of $B$ |
| --- | --- | --- |
| Live state after step two | $(3,2,1)$ | $(4,3,10)$ |
| Restored synchronous checkpoint | $(2,2,2)$ | $(4,4,8)$ |
| Restored background checkpoint | $(2,2,2)$ | $(4,4,8)$ |

For each restored dataset, take the position family with `take` and borrow the other two roots with `get`. Obtain $B$ from the restored position axis. The same index must resolve to position row 2 and velocity row 1. Repeat the update once and check that both recoveries match the live state at step two.

Repeat with a background write that fails verification after capture. A waiting caller must receive `Err` with category `Integrity`. Repeat with no waiter and then with a handle dropped before failure. In both cases check that the [runtime](runtime.md#background-errors) immediately sends the submission and cause to the configured handler once. Without a configured handler, check standard error. A later `wait` on a retained handle must return the same failure without a second notification. Repeat with statistics disabled.

In every case the first receipt must still open the synchronous checkpoint. A copied snapshot containing an altered particle chunk must fail verification before any requested object is returned.

## Observing any workload

Use the handle from setup or retrieve the [shared runtime](runtime.md) with `Runtime::current()?`. To measure an interval, take `runtime.statistics()` snapshots before and after the calculation. Apply `since` to the later snapshot with the earlier one. Filter by tensor identity if other simulations run in the same process.

For the particle example, inspect `Operations` after the first update to identify the computation dtype and any emulation. The first update must put $A$ at $(2,2,2)$. Observation must leave it there until the application requests the next step. Once the workload stabilizes, measure the next interval separately. Request a `Layouts` report ordered by total time, `Workspace` for packing costs and `Serialization` for checkpoint costs.

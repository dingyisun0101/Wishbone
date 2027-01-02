# Wishbone 0.0.1 public API

This reference defines the call patterns for the four public layers of [Wishbone contracts](../README.md). The individual contracts specify the required behavior. Rust declarations, kernel selection and execution strategy belong to implementation.

**Explicit over implicit.** Use the vocabulary and conventions of mathematics and physics throughout the public API. Every name must describe the quantity, relation or operation with scientific precision. Where accepted conventions differ, require the caller to specify the choice. Make domains, component dtypes, index correspondence, conversions, object identity and result destinations explicit in the types or calls that establish them. Carry those choices forward without silently changing them.

**Mathematical identity.** Define each public object by its mathematical meaning and preserve its defining properties. If an operation changes those properties, give the result its own appropriate type. Symmetry describes the current entries of a matrix. Breaking symmetry leaves the matrix type intact. Storage convenience cannot relax the definition of an object.

Give symmetry and visual clarity priority when choosing how callers express equivalent operations. Keep names, argument order and the sequence of calls consistent across objects and destinations, even when one form could be shorter. Keep ownership explicit. This stylistic priority applies only to the public interface. [Backend design](../backends.md) follows correctness and measured performance.

Define one rigorous public API for each [mathematical operation](../architecture.md#general-mathematical-operations) before considering shorthands. Specify its inputs, result, ownership and failure behavior. Reuse the same call for special values. For example, `Fill(zero)` is the ordinary constant initializer with a wrapped zero. Application-specific conventions belong in the calling model.

The [implementation status](../implementation-plan.md#implementation-status) tracks which portions are available. The extended contracts cover [scalar functions and their accuracy limits](scalar-functions.md), [initialization by formula](initialization.md), [random sampling](randomness.md), [per-axis boundaries and real intervals](boundaries.md), [unordered pairs by distance](distance-pairs.md), [ordered neighborhood reductions](neighborhood-reductions.md), [exact histograms over selected axes](histograms.md), [skew symmetry and strict triangles](structured-matrices.md), [edge lookup by endpoints](edge-lookup.md) and [pair contributions at both endpoints](pair-contributions.md). The index below covers the 0.0.1 target.

For the signatures available in this checkout, use the [generated API catalog](../../catalog/README.md). Its [name index](../../catalog/names.md) links each operation to the receivers that provide it.

## Find an operation

| Caller task | Entry points |
| --- | --- |
| [Choose imports](imports.md) | Prelude, optional subjects and explicit specialist names |
| [Set up Wishbone and inspect measurements](runtime.md) | `Runtime::DEFAULT.start()`, `config.start_managed()`, `RuntimeConfig`, `Runtime::current`, `Statistics` |
| [Declare values and access storage](values.md) | `Scalar<Domain, DType>`, `Storage<Domain, DType>` |
| [Create indices and address data](tensors.md#indices-and-axes) | `IndexSet`, `Index`, `Indexer`, `Axis`, `Address` |
| [Read or replace a component](tensors.md#component-addresses) | `read_component`, `write_component` |
| [Slice a tensor](tensors.md#selecting-entries) or [retain a mathematical object](objects.md#slicing-vectors-matrices-and-families) | `borrow_slice`, `extract_slice`, `write_slice` |
| [Borrow a family member or a subset](objects.md#indexed-families) | `borrow_member`, `borrow_members` |
| [Construct, inspect and transform tensors](tensors.md#tensors) | `Tensor`, `View`, `ViewMut`, `Selection` |
| [Calculate with tensors](tensors.md#arithmetic) | Explicit arithmetic methods, axis pairs, reductions and result destinations |
| [Repeat a formula on the host’s clock](realtime.md) | `PrepareRealtime`, `prepare_realtime`, `Prepared`, `execute`, `submit`, `try_complete`, `Observed`, `StepError` |
| [Evaluate a local formula](tensors.md#local-arithmetic) | `map`, `stencil`, `convolution`, `Boundary` |
| [Construct vectors and matrices](objects.md#construction-and-access) | `Vector.new`, `Matrix.new`, `Vector.from_tensor`, `Matrix.from_tensor`, `Vector.borrow`, `Matrix.borrow` |
| [Construct an indexed family](objects.md#constructing-a-family) | `Family.new`, `Family.from_members`, `Family.from_tensor`, `Family.borrow` |
| [Declare matrix properties](objects.md#declaring-matrix-properties) | `Matrix.new`, `Matrix.from_tensor`, `Matrix.borrow`, `Matrix.declare_properties`, `Matrix.describe` |
| [Change membership in one or several families](objects.md#independent-and-grouped-edits) | `Family.edit_membership` |
| [Construct a graph](graphs.md#construction-from-an-edge-list) | `Graph<Direction, Arity>`, `Graph.from_edges`, `Graph.new`, `GraphRecords` |
| [Convert between graphs and numerical representations](graphs.md#conversion-in-either-direction) | `Graph.represent`, `Graph.new`, `Representation`, `Projection` |
| [Read or update numerical graph attributes](graphs.md#typed-attribute-keys) | `AttributeKey<Domain, DType, Order>`, `graph.attribute(entities, key)`, `(&mut graph).attribute(entities, key)` |
| [Serialize, verify and deserialize objects](datasets.md) | `Dataset`, `Snapshot` |
| [Follow a complete calculation](workloads.md) | Caller walkthroughs for the seven release workloads |

Examples assume the [prelude and relevant subject imports](imports.md). Sections marked next-stage describe approved work still to be implemented. In a table, `Tensor.new` identifies the owner and operation. A Rust call uses `Tensor::new(axes, values)?` for construction and method syntax such as `tensor.read_component(Flat(1))?` on an existing object. Argument columns list inputs after any required destination selection. A dash means the operation takes no additional input.

## Argument names

Express a fixed choice as an associated constant on the type that describes the choice. Use `Type::NAME` for typed choices even when a method accepts several different kinds of arguments. For example, `Reduction::SUM` specifies how to combine entries. A borrow already expresses whether an edit is allowed. Use `tensor.borrow_slice(selection)?` to read and `(&mut tensor).borrow_slice(selection)?` to edit.

| Intent | Argument | Meaning |
| --- | --- | --- |
| [Reduce a tensor](tensors.md#arithmetic) | `Reduction::SUM` | Sum entries along the selected axes. |
| [Resolve duplicate writes](tensors.md#structural-operations) | `Conflict::SUM` | Combine incoming values for each repeated destination. |
| [Select an axis](tensors.md#structural-operations) | `AxisSelection::ALL` | Keep every member of this axis. |
| [Query graph incidences](graphs.md#records-and-queries) | `RoleFilter::ALL` | Include every incidence role. |
| [Restore a snapshot](datasets.md#deserialization) | `Roots::ALL` | Restore all named roots together. |

When the caller supplies data, use a constructor such as `Flat(position)` or `AxisSelection::members(indices)`. Types keep their ordinary spelling in `Scalar<Real, F64>` and `Graph<Directed, Binary>`. A [dtype conversion](values.md#conversion-and-arithmetic) takes only the target dtype, as in `.convert(F32)`.

Two contexts use short names. [Runtime configuration](runtime.md#placement-and-limits) scopes resource and policy names such as `CPU` and `AUTOMATIC` to the runtime subject. The [result destinations](#where-a-result-goes) belong to the prelude. Write `result_in(SAME_OBJ)` or `result_in(NEW_OBJ)`. The method already identifies the choice and appears in every calculation.

## Domain and dtype

Numerical types take the mathematical domain first, the component dtype second and any object-specific parameters after them. Both choices are part of the static type. The operation tables abbreviate type names for readability.

| Object | Real entries | Complex entries |
| --- | --- | --- |
| [Scalar](values.md#scalars) | `Scalar<Real, F64>` | `Scalar<Complex, F64>` |
| [Storage](values.md#standalone-storage) | `Storage<Real, F64>` | `Storage<Complex, F64>` |
| [Tensor of order two](tensors.md#tensors) | `Tensor<Real, F64, 2>` | `Tensor<Complex, F64, 2>` |
| [Vector](objects.md#construction-and-access) | `Vector<Real, F64>` | `Vector<Complex, F64>` |
| [Matrix](objects.md#construction-and-access) | `Matrix<Real, F64>` | `Matrix<Complex, F64>` |

Infer either parameter only when typed inputs or the expected result determine it unambiguously. Require the caller to specify any unresolved parameter. `F64` alone leaves the domain open. `Real` alone leaves the component precision open. Conflicting declarations fail without converting the inputs.

Tensor views and numerical families retain the domain and dtype of their entries. A `Matrix<Real, F64>` keeps that type when an [edit breaks symmetry](objects.md#editing-a-matrix). A [graph](graphs.md#graph-types) declares its structure separately. Its numerical attributes can have different domains and dtypes. Callers can inspect a serialized object's type before requesting it. The public API exposes no kernel handles or backend-specific array types.

## Rules shared by the API

- The application [starts the runtime](runtime.md#runtime-access) once before the first managed workload. Scalar construction and index declarations need no setup. Unplaced scalar arithmetic uses the CPU directly until setup succeeds. Use `Runtime::DEFAULT.start()?` or customize the policy and call `config.start()?`. Libraries and workers share the runtime automatically. Each layer can be used independently of the layers above it.
- Use [mathematical operation names](#mathematical-operation-names) that identify the arithmetic, product, reduction, conversion or contraction. No arithmetic operator chooses an interpretation for the caller.
- [Never cast implicitly or silently repair an invalid input](../scalar.md#explicit-types-and-mathematical-domains). Make the effect on the data apparent from the method and its arguments. When a choice changes the mathematical result, require an explicit choice or a uniquely defined mathematical operation. Only infer information already fixed by the local types and arguments.
- Return a value directly when the argument types and the operation guarantee success. Reserve `Result` for a possible runtime error, including invalid data, unsupported execution, resource limits and failures from caller-supplied work. Validate type relationships at compile time.
- Every scalar input and result of a mathematical operation is a [`Scalar`](values.md#scalars), including factors, tolerances, weights, individual entries and reductions. Use `scalar!` to bring a native value into Wishbone. Raw Rust numbers cannot replace wrapped operands. Values of different types require an explicit conversion. A shape never selects a mathematical interpretation.
- Observations and mathematical inputs borrow their arguments unless an entry explicitly transfers ownership. A view retains the identity of its source, and a writable view requires exclusive access to the affected data.
- Every fallible call returns a [checked result](#failure-information), including commands whose success carries no value. A failed consuming interpretation or `SAME_OBJ` conversion returns its input with the error. A failed update leaves the receiver at the last successful step.
- Numerical calls execute immediately. The runtime handles execution planning, backend selection and physical layout. [Serialization](datasets.md#serialization) returns immutable data to the caller. External I/O belongs to the application.

Infer the result type when the operands and operation determine it locally. If the number of free indices depends on a choice made at run time, the caller specifies the expected result type and Wishbone checks it. Reject a mismatch. No operation returns a tensor whose order can vary.

## Mathematical operation names

Choose the method from the mathematical operands. Storage layout and execution policy do not select a different interpretation. The same names appear in operation statistics and arithmetic errors.

| Intended calculation | Method on the receiver | Argument |
| --- | --- | --- |
| $x+y$ or $x-y$ for two scalars | `scalar_addition`, `scalar_subtraction` | A scalar |
| $xk$ or $x/k$ for a scalar, tensor, vector, matrix or family | `scalar_multiplication`, `scalar_division` | One scalar factor or divisor |
| $A_i+B_i$ or $A_i-B_i$ | `componentwise_addition`, `componentwise_subtraction` | An object with corresponding entries and a pairing |
| $A_i B_i$ or $A_i/B_i$ | `componentwise_multiplication`, `componentwise_division` | An object with corresponding entries and a pairing |
| $AB$ or $Av$ with matrix receiver $A$ | `matrix_multiplication` | A matrix or vector and a pairing of the contracted axes |
| $Av$ with vector receiver $v$ | `matrix_vector_product` | A matrix acting from the left and a pairing |
| $-x$ or $\overline{x}$ | `additive_inverse`, `complex_conjugate` | None |

Here $i$ denotes the complete entry index after pairing. A componentwise product of complex entries uses complex multiplication at each index. The real and imaginary parts of a single scalar are never paired as separate entries.

For a $2 \times 2$ matrix of ones, the componentwise square is another matrix of ones. The matrix square has a two in every entry. Both requests are valid for the same shapes. The caller chooses which product to form.

For a [vector or matrix](objects.md#products-and-reductions), `euclidean_norm` measures vector length and `frobenius_norm` measures the combined magnitude of the matrix entries. A [tensor or view](tensors.md#arithmetic) uses the Frobenius norm over all visible entries. A [family](objects.md#member-arithmetic) uses `memberwise_l2_norm` for one length per member. The corresponding methods ending in `_normalization` divide by those lengths.

Use `tensor_contraction` for an explicit set of paired axes. Use `reduce` with a `Reduction` argument to specify a sum, product, minimum or maximum over selected axes. Methods such as `inner_product` and `transpose` take explicit arguments for conventions that vary with the application.

## Where a result goes

Choose the mathematical object's identity with `result_in` **once at the start** of every calculation. Call `finish()` **once at the successful end**. This applies to arithmetic, reductions, numerical conversions, copies and [structural operations producing owned results](tensors.md#structural-operations), even for a single step with only one valid destination. There is no default. Additional operands are read-only. See the [user memo on `result_in`](../../readme/result-in.md) for the rationale and worked examples.

| Start of chain | Effect | `finish()` |
| --- | --- | --- |
| `(&x).result_in(NEW_OBJ)` | Borrow the source for reading. Give the result independent identity. Further steps act on that result. | Return the owned result. |
| `(&mut x).result_in(SAME_OBJ)` | Borrow the receiver exclusively. Each step updates the same object and preserves its Rust type. | End the borrow and return `()`. |
| `x.result_in(SAME_OBJ)` for a dtype change | Take ownership so an explicit `convert` can change the static dtype while preserving object identity. | Return the owned object at the resulting dtype. |

The destination determines identity independently of the Rust binding, physical layout and allocation. A `SAME_OBJ` conversion preserves the domain, mathematical interpretation, axes and existing [operation history](../runtime.md#discovery). Only explicit conversion can change dtype. A `NEW_OBJ` result starts its own history. Neither destination requires a particular memory address or copying strategy.

**Either destination** means the caller must choose one. **`NEW_OBJ` only** requires an independent result. For example, a vector inner product produces a scalar, so `SAME_OBJ` is invalid. Each step must respect the chosen destination. Reject an incompatible step before mutation. Never switch destinations or accept an unrelated target object.

Each successful step takes effect immediately and lets the caller continue the chain. `finish()` consumes the chain and is infallible. It performs no arithmetic or additional write. A separate calculation on the finished object requires a fresh destination selection.

If a step fails, it returns the error and ends the chain. The caller skips `finish()` on that path. `NEW_OBJ` leaves the source unchanged and returns no partial result. `SAME_OBJ` preserves all previous successful updates. If the chain took ownership of the object, return it with the error in its state immediately before the failed step. Dropping a chain neither finishes it nor reverses completed steps.

Constructing an object from inputs, reading an entry, borrowing a view, editing specified entries, declaring matrix properties, transferring ownership and converting to or from a serialized representation are direct actions. They do not start a calculation. For example, `write_component` stores an already wrapped value while `componentwise_addition` computes a result and requires a destination.

### Ownership and independent copies

Owned `Storage` and `Tensor` types implement neither Rust's `Copy` nor `Clone`. Moving an owner preserves its identity. Borrowing it, copying a shared reference or borrowing a view leaves the same underlying object. An existing shared reference can start a `NEW_OBJ` calculation directly.

Arithmetic never requires a preliminary `copy()` to preserve its source. `NEW_OBJ` gives the calculated result independent identity. Use `copy()` with `NEW_OBJ` when the desired result is an [independent duplicate of the current values](../../readme/result-in.md#borrowing-and-copying). The operation is fallible and reports allocation failure through the usual [resource rules](runtime.md#waiting-for-memory). A copy of a view contains its visible entries in logical order.

## Failure information

**No silent failures.** Ordinary fallible calls return `wishbone::Result<T>`, including `wishbone::Result<()>` for a command with no output. A consuming call that must return its input on failure uses `std::result::Result<T, wishbone::Failed<Input>>`. Match the error to recover the input in its last successful state. Propagating it with `?` into `wishbone::Result<T>` keeps the error but gives up that recovery opportunity.

Return `Err` from the call that fails, even when the receiver is unchanged. Never substitute a default value, report success, defer a known error to `finish()` or require the caller to inspect logs or statistics. This rule applies with collection disabled.

An `Error` identifies the operation, category, specific reason and relevant input details. Preserve the underlying cause across module and worker boundaries. Callers can branch on the category and reason without parsing text. For a failed tensor entry, include the logical coordinate when known. A storage offset alone cannot identify an entry across layouts.

For example, if the second `scalar_multiplication` overflows, it returns `Err` with category `Arithmetic` and reason `Overflow`. The chain ends there. The first multiplication still took effect under `SAME_OBJ`. See the [writable view check](../tensor-arithmetic.md#checking-a-writable-view).

| Category | Information for the caller |
| --- | --- |
| `Type`, `Conversion`, `Arithmetic` | Actual and requested types, failing conversion or arithmetic condition, and logical position when known |
| `Shape`, `Index`, `Conflict` | Expected and supplied extents, axis or index set, offending address or duplicate destination |
| `Constraint`, `InformationLoss` | False matrix declaration, unmet operation requirement, invalid graph relation or information a requested representation would discard |
| `Unsupported`, `Access`, `Resources` | Unsupported operation and dtype, conflicting borrows or insufficient permissions, or unavailable resources |
| `Configuration` | Missing setup (`NotInitialized`), repeated setup (`AlreadyInitialized`) or an invalid policy setting |
| `Device` | Accelerator driver, stream or execution failure |
| `Statistics` | Incompatible snapshots or unavailable measurement |
| `Format`, `Integrity` | Snapshot, object and part when known, and the failed encoding or validation step |

For an unapproved loss the [adjacency implementation](../../../src/adjacency.rs) returns `InformationLoss`. The error identifies the missing permission.

One [grouped membership edit](objects.md#independent-and-grouped-edits) is a single operation. On failure, every participant retains its state from before the call. The error identifies the affected family and index when known. Separate calls have separate outcomes.

Choosing a compatible layout or emulation during planning is normal. Once execution begins, propagate a failed kernel or [layout change](../runtime.md#safe-replacement) to the invoking call. Never mask the failure by returning success from a different execution path.

Encoding and decoding failures return directly from the corresponding call. A failed serialization preserves the sources. A failed deserialization exposes no partial group. Subsequent failures in external storage belong to the component performing the transfer.

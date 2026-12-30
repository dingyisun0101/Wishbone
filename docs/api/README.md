# Wishbone 0.0.1 public API

**Review draft.** Numerical values always use Wishbone wrappers. Every calculation starts with `result_in` and selects New or Self. Both forms require `finish()` on success. The [matrix property declarations](objects.md#declaring-matrix-properties) are agreed for 0.0.1. Other names and call shapes remain proposals unless explicitly marked as agreed. The linked mathematical contracts supply the rules each operation must follow. Rust declarations, kernel selection and execution strategy are separate work.

**Public API design principle.** Define each public object by its mathematical meaning and preserve its defining properties. If an operation changes those properties, give the result its own appropriate type. Symmetry describes the current entries of a matrix. Breaking symmetry leaves the matrix type intact. Storage convenience cannot relax the definition of an object.

Give symmetry and visual clarity priority when choosing how callers express equivalent operations. Keep names, argument order and the sequence of calls consistent across objects and destinations, even when one form could be shorter. Keep ownership explicit. This stylistic priority applies only to the public interface. [Backend design](../backends.md) follows correctness and measured performance.

## Find an operation

| Caller task | Entry points |
| --- | --- |
| [Set up Wishbone and inspect measurements](runtime.md) | `Runtime::setup`, `RuntimeConfig`, `Runtime::current`, `Statistics` |
| [Declare values and access storage](values.md) | `Scalar<Domain, DType>`, `Storage<Domain, DType>` |
| [Create indices and address data](tensors.md#indices-and-axes) | `IndexSet`, `Index`, `Indexer`, `Axis`, `Address` |
| [Construct, inspect and transform tensors](tensors.md#tensors) | `Tensor`, `View`, `ViewMut`, `Selection` |
| [Calculate with tensors](tensors.md#arithmetic) | Explicit arithmetic methods, axis pairs, reductions and result destinations |
| [Interpret data as mathematical objects](objects.md#construction-and-access) | `Vector`, `Matrix`, `Family` |
| [Declare matrix properties](objects.md#declaring-matrix-properties) | `Matrix.new`, `Matrix.borrow`, `Matrix.declare_properties`, `Matrix.describe` |
| [Change membership in one or several families](objects.md#independent-and-grouped-edits) | `Family.edit` |
| [Work with graphs and numerical representations](graphs.md) | `Graph<Direction, Arity>`, `GraphRecords`, `Representation`, `Projection` |
| [Save, verify and restore objects](datasets.md) | `runtime.io()`, `Store`, `Dataset`, `SaveHandle`, `Snapshot`, `Receipt` |
| [Follow a complete calculation](workloads.md) | Caller walkthroughs for the seven release workloads |

The proposed import path is the crate root, `wishbone`. Each section names the type that owns an operation. A name such as `Tensor.new` identifies the owner and method in this reference. Argument columns give the order of inputs after any required destination selection. A dash means the operation takes no additional input.

## Domain and dtype

**Agreed.** Numerical types take the mathematical domain first, the component dtype second and any object-specific parameters after them. Both choices are part of the static type. The operation tables abbreviate type names for readability.

| Object | Real entries | Complex entries |
| --- | --- | --- |
| [Scalar](values.md#scalars) | `Scalar<Real, F64>` | `Scalar<Complex, F64>` |
| [Storage](values.md#standalone-storage) | `Storage<Real, F64>` | `Storage<Complex, F64>` |
| [Tensor of order two](tensors.md#tensors) | `Tensor<Real, F64, 2>` | `Tensor<Complex, F64, 2>` |
| [Vector](objects.md#construction-and-access) | `Vector<Real, F64>` | `Vector<Complex, F64>` |
| [Matrix](objects.md#construction-and-access) | `Matrix<Real, F64>` | `Matrix<Complex, F64>` |

Infer either parameter only when typed inputs or the expected result determine it unambiguously. Require the caller to specify any unresolved parameter. `F64` alone leaves the domain open. `Real` alone leaves the component precision open. Conflicting declarations fail without converting the inputs.

Tensor views and numerical families retain the domain and dtype of their entries. A `Matrix<Real, F64>` keeps that type when an [edit breaks symmetry](objects.md#editing-a-matrix). A [graph](graphs.md#graph-types) declares its structure separately. Its numerical attributes can have different domains and dtypes. Callers can inspect a saved object's type before requesting it. The public API exposes no kernel handles or backend-specific array types.

## Rules shared by the API

- The application must call [`Runtime::setup(config)?`](runtime.md#runtime-access) once before the first workload. Libraries and workers share the runtime automatically. Each layer can be used independently of the layers above it.
- Use methods for mathematical operations. Name the product, reduction, conversion or contraction. No arithmetic operator chooses an interpretation for the caller.
- Every scalar input and result is a [`Scalar`](values.md#scalars), including factors, tolerances, weights, individual entries and reductions. Raw Rust numeric types cannot substitute for Wishbone types, even when their bit patterns match. Values of different types require an explicit conversion. A shape never selects a mathematical interpretation.
- Observations and mathematical inputs borrow their arguments unless an entry explicitly transfers ownership. An owned result is independent of the input. A view retains the identity of its source, and a writable view requires exclusive access to the affected data.
- Every fallible call returns a [checked result](#failure-information), including commands whose success carries no value. A failed consuming interpretation returns the original input with the error. A failed update leaves the receiver at the last successful step.
- Numerical calls execute immediately. The runtime handles execution planning, backend selection and physical layout. [Checkpoint saves](datasets.md#checkpoint-completion) are synchronous by default and can explicitly use background publication.

Infer the result type when the operands and operation determine it locally. If the number of free indices depends on a choice made at run time, the caller specifies the expected result type and Wishbone checks it. Reject a mismatch. No operation returns a tensor whose order can vary.

## Where a result goes

Call `result_in` **once at the start** and `finish()` **once at the successful end** of every calculation chain. This applies to arithmetic, reductions, numerical conversions and other transformations that produce an independent numerical object, including a single operation with only one valid destination. There is no default and no direct arithmetic method on an ordinary object. Additional operands are read-only.

| Destination | Proposed Rust spelling | During the calculation | `finish()` |
| --- | --- | --- | --- |
| New | `result_in(NEW)` | Borrow the source for reading. Further steps act on the independent result. The source stays unchanged. | Return the owned result. |
| Self | `result_in(SELF)` | Borrow the receiver exclusively. Update that same object at each successful step. | End the chain's exclusive access and return `()`. No assignment is needed. |

The proposed spellings follow [Rust constant naming](https://rust-lang.github.io/api-guidelines/naming.html#casing-conforms-to-rfc-430-c-case). Rust reserves [`Self`](https://doc.rust-lang.org/reference/keywords.html#strict-keywords) and disallows [`r#Self`](https://doc.rust-lang.org/reference/identifiers.html#raw-identifiers).

**Either destination** means the caller must choose one. **New only** requires `result_in(NEW)`. For example, a vector inner product produces a scalar, so `SELF` is invalid. A Self chain cannot change destination or replace the receiver with an object of a different type or axes. Reject an incompatible step before mutation. Never substitute New or accept an unrelated destination object.

Each successful step takes effect immediately and lets the caller continue the chain. `finish()` consumes the chain and is infallible. It performs no arithmetic or additional write. A separate calculation on the finished object requires a fresh destination selection.

If a step fails, it returns the error and ends the chain. The caller skips `finish()` on that path. New leaves the source unchanged and returns no partial result. Self preserves all previous successful updates. For example, if addition succeeds and division by zero then fails on a signed integer, Self retains the sum. Dropping a chain neither finishes it nor reverses completed steps.

Constructing an object from inputs, reading an entry, borrowing a view, editing specified entries, declaring matrix properties, transferring ownership and publishing a snapshot are direct actions. They do not start a calculation. For example, `write` stores an already wrapped value while `add` computes a result and requires a destination.

## Failure information

**No silent failures.** Every fallible call returns `Result<T, Error>`, including `Result<(), Error>` for a command with no output. Return `Err` from the call that fails, even when the receiver is unchanged. Never substitute a default value, report success, defer a known error to `finish()` or require the caller to inspect logs or statistics. This rule applies with collection disabled.

An `Error` identifies the operation, category, specific reason and relevant input details. Preserve the underlying cause across module and worker boundaries. Callers can branch on the category and reason without parsing text. For a failed tensor entry, include the logical coordinate when known. A storage offset alone cannot identify an entry across layouts.

For example, if a second `scale` overflows, that `scale` returns `Err` with category `Arithmetic` and reason `Overflow`. The chain ends there. The first `scale` still took effect under `SELF`. See the [writable view check](../tensor-arithmetic.md#checking-a-writable-view).

| Category | Information for the caller |
| --- | --- |
| `Type`, `Conversion`, `Arithmetic` | Actual and requested types, failing conversion or arithmetic condition, and logical position when known |
| `Shape`, `Index`, `Conflict` | Expected and supplied extents, axis or index set, offending address or duplicate destination |
| `Constraint`, `InformationLoss` | False matrix declaration, unmet operation requirement, invalid graph relation or information a requested representation would discard |
| `Unsupported`, `Access`, `Resources` | Unsupported operation and dtype, incompatible access requests or unavailable resources |
| `Configuration` | Missing setup (`NotInitialized`), repeated setup (`AlreadyInitialized`) or an invalid policy setting |
| `Statistics` | Incompatible snapshots or unavailable measurement |
| `Format`, `Integrity`, `Publication`, `Io` | Snapshot, object and part when known, and the failed validation or storage action |

One [grouped membership edit](objects.md#independent-and-grouped-edits) is a single operation. On failure, every participant retains its state from before the call. The error identifies the affected family and index when known. Separate calls have separate outcomes.

Choosing a compatible layout or emulation during planning is normal. Once execution begins, propagate a failed kernel or [layout change](../runtime.md#safe-replacement) to the invoking call. Never mask the failure by returning success from a different execution path.

For a [background save](datasets.md#checkpoint-completion), acceptance confirms capture only. Report a later failure against that same submission as soon as it occurs, even if the caller drops the handle. A failed publication leaves previously published snapshots intact.

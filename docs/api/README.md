# Wishbone 0.0.1 public API

**Review draft.** This reference proposes what callers can request, what they receive and what happens to their data. The operation names and argument choices are proposals. The linked mathematical contracts supply the rules each operation must follow. Rust declarations, kernel selection and execution strategy are separate work.

## Find an operation

| Caller task | Entry points |
| --- | --- |
| [Declare values and access storage](values.md) | `DType`, `ValueType`, `Scalar`, `Storage` |
| [Create indices and address data](tensors.md#indices-and-axes) | `IndexSet`, `Index`, `Indexer`, `Axis`, `Address` |
| [Construct, inspect and transform tensors](tensors.md#tensors) | `Tensor`, `View`, `ViewMut`, `Selection` |
| [Calculate with tensors](tensors.md#arithmetic) | Explicit arithmetic methods, axis pairs, reductions and result destinations |
| [Interpret data as mathematical objects](objects.md) | `Vector`, `Matrix`, `Family` |
| [Work with graphs and numerical representations](graphs.md) | `Graph`, `GraphRecords`, `Representation`, `Projection` |
| [Inspect capability, prepare a workload and measure it](runtime.md) | `Runtime`, `Plan`, `Statistics` |
| [Save, verify and restore objects](datasets.md) | `Store`, `Dataset`, `Snapshot`, `Receipt` |
| [Follow a complete calculation](workloads.md) | Caller walkthroughs for the seven release workloads |

The proposed import path is the crate root, `wishbone`. Each section names the type that owns an operation. A name such as `Tensor.new` identifies the owner and method in this reference. Argument columns give the order of inputs. A named choice such as `NewObj` is an explicit argument. A dash means the operation takes no additional input.

Type names in the tables omit the component parameter for readability. A typed object has a statically known component dtype. A descriptor returned by inspection or snapshot discovery lets the caller check the stored type before requesting a typed object. The public API exposes no kernel handles or backend-specific array types.

## Rules shared by the API

- Use methods for mathematical operations. Name the product, reduction, conversion or contraction. No arithmetic operator chooses an interpretation for the caller.
- The type of a scalar or tensor determines its component encoding. Values of different types require an explicit conversion. A shape never selects a mathematical interpretation.
- Observations and mathematical inputs borrow their arguments unless an entry explicitly transfers ownership. An owned result is independent of the input. A view retains the identity of its source, and a writable view requires exclusive access to the affected data.
- A fallible operation returns its stated result or a structured `Error`. A command with no output reports success alone. A failed consuming interpretation returns the original input with the error. A failed update leaves the receiver at the last successful step.
- Ordinary calls execute immediately. A caller can use the lower layers independently and can perform a calculation without first constructing a plan, selecting a backend or naming a physical layout.

When an operation's result depends on the axes selected at run time, its result distinguishes a scalar, a borrowed view and an owned object explicitly. A caller can inspect which case was returned without a cast. When the method and its inputs already determine the result, the caller receives that type directly.

## Where a result goes

For a calculation that can either create a value or update its receiver, use `result_in` once before the arithmetic. It selects the destination for consecutive operations on that result. Additional operands are read-only.

| Choice | Access required | Result of a successful operation |
| --- | --- | --- |
| `NewObj` | Read access to the source | A new owned result. Further steps can continue on that result. The source is unchanged. |
| `ThisObj` | Exclusive access to the receiver | Update the receiver and return access to the same object for chaining. No assignment or final write is required. |

The destination is always the receiver or a new object. An unrelated existing object cannot be supplied. Each successful step takes effect immediately. A later failure leaves earlier successful steps in place. There is no implicit commit on release of a borrow.

Only methods marked **either destination** accept this choice. Results that change the value type, axes or mathematical interpretation have an explicit return type. Reading an entry, assigning a value, borrowing a view or publishing a snapshot already determines the ownership effect and takes no destination argument.

## Failure information

An `Error` reports the operation, category and relevant input details. Callers can branch on the category without parsing text.

| Category | Information for the caller |
| --- | --- |
| `Type`, `Conversion`, `Arithmetic` | Actual and requested value types, failing conversion or arithmetic condition, and logical position when known |
| `Shape`, `Index`, `Conflict` | Expected and supplied extents, axis or index set, offending address or duplicate destination |
| `Constraint`, `InformationLoss` | Violated mathematical guarantee or information a requested representation would discard |
| `Unsupported`, `Access`, `Resources` | Unsupported operation and dtype, incompatible access requests or unavailable resources |
| `Plan`, `Statistics` | Affected binding or execution context and invalid request |
| `Format`, `Integrity`, `Publication`, `Io` | Snapshot, object and part when known, and the failed validation or storage action |

An automatic layout change or compatible emulation is a normal outcome. Callers can inspect these through the [runtime](runtime.md). A failed required layout change preserves the original object. A failed publication leaves previously published snapshots intact.

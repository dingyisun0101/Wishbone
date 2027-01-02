# Internal module boundaries

Wishbone owns each numerical object. A backend borrows the data needed for an operation. The nine modules below divide responsibility within one crate. The [four public layers](../readme/objects.md) describe what a caller can use independently.

The [public import scopes](api/imports.md) organize names by caller task. They do not expose this internal dependency structure or require one Rust module per import scope.

## General mathematical operations

For every proposed operation, specify the input sets, axes, domains and dtypes, the map or probability law, its preconditions and the result. State any independence assumptions, numerical guarantees and failure cases. A caller must be able to understand and test the operation using that description alone. Follow the [explicit type and domain rules](scalar.md#explicit-types-and-mathematical-domains) at every layer. The planner can select a layout and kernel. It cannot silently cast an operand, discard components, change boundary conditions or choose how to repair invalid input.

When migrating a function, separate the mathematical operation from the model that used it. Applications supply units, parameter formulas, boundary choices, active sets and update schedules. Keep these decisions out of public names, arguments, hidden defaults and kernel behavior. Record the original use case in a verification example. Prefer composition of existing operations. Add a primitive only for a distinct mathematical operation or a guarantee the composition cannot provide. A backend can fuse the composition while preserving its observable semantics.

## Dispatch and planning

A call site supplies a typed implementation family to `accelerator::enter`. A host-only operation rejects required GPU placement even if its display name matches a CUDA operation. Display names only identify observations and errors. Admitting a family permits a device request. The CUDA adapter and the launch checks both use `Precision::supports` for the concrete operation. A device must still meet domain, shape, layout, policy and resource constraints.

```mermaid
flowchart TD
    R["Typed operation and destination"] --> V["Check domain, dtype, axes and invariants"]
    V --> P["Find eligible layouts and kernels"]
    P --> C{"Placement and policy satisfied?"}
    C -->|No| E["Report an error before publication"]
    C -->|Yes| B["Reserve workspace and worker capacity"]
    B -->|Unavailable| E
    B -->|Admitted| K["Execute the chosen implementation"]
    K -->|Failure| E
    K -->|Success| O["Commit this step to its destination"]
    O --> T["Record eligible observations"]
    E --> T
```

The [planning module](../../src/runtime/planning.rs) compares setup cost amortized over a reuse estimate plus the cost per step. Sparse row selection estimates bytes moved and accelerator placement estimates elapsed time. Each comparison uses one unit throughout. Device residency can remove an upload cost. Expected reuse never establishes residency. Capacity checks include live inputs, scratch and output sizes with checked addition. A projection cannot authorize an allocation. The owning budget or device must still admit it.

## Ownership

| Module | Owns | Supplies to other modules |
| --- | --- | --- |
| [Scalar](scalar.md) | Component encodings, logical value types, arithmetic and conversion rules | The exact meaning of one entry and the requirements for computing a result |
| [Index](indexing.md#index-module-contract) | Index sets, member identity, axis order and logical addressing | Validated correspondences between identities and logical coordinates |
| [Storage](storage.md#storage-module-contract) | Buffers, physical layouts, structural compression, conversions and access lifetimes | Feasible layouts, their resource needs and permitted access to values |
| [Tensor](tensor-arithmetic.md#tensor-module-contract) | Fixed axes, shape, views and tensor operations | Validated operand alignment, operation and result requirements |
| [Concepts](objects.md#concepts-module-contract) | Mathematical form, [axis roles](api/objects.md#construction-and-access) and [graph semantics](graphs.md) | Validated properties, permitted operations and affected entries, plus the identities needed for reconstruction |
| [Kernels](backends.md#kernels-module-contract) | Numerical implementations and their capabilities | Supported operations, types, layouts, precision and reproducibility, required access and workspace, and execution on compatible data |
| [Planner](runtime.md#planner-module-contract) | Choice of eligible layouts and kernels, including bounded exploration on real requests | A reusable execution choice with its conditions for reuse |
| [Runtime](runtime.md#runtime-module-contract) | Process policy, scheduling, resource accounting and observation | Shared memory reservations, [waiting rules](runtime.md#temporary-memory-pressure), operation history and scheduling for numerical work and serialization |
| [Serialization](serialization.md#serialization-module-contract) | Consistent capture, encoding, [integrity checks](integrity.md) and deserialization | Immutable manifest and payload regions, or reconstructed objects from supplied data |

## Dependencies

Scalar and Index are independent foundations. An index can identify a set member independently of numerical storage. A scalar has a value without an index. Storage uses Scalar's entry description. Tensor combines logical axes with storage. Concepts build on those facilities and define how each mathematical object uses its data.

The [public entry point](api/runtime.md#runtime-access) admits managed operations. Scalar construction, component extraction, indices and mathematical declarations are independent of execution. Unplaced scalar arithmetic uses direct CPU kernels before setup and obeys process or task policy after setup. This lets a host prepare inputs before it reserves compute resources. A bulk operation checks policy and selects its execution path outside the element loop. A kernel can specialize for a concrete encoding and layout without calling the public scalar API for each entry.

The caller [declares mathematical properties](api/objects.md#declaring-matrix-properties). The Concepts module checks them against the current entries and supplies verified facts. Storage describes feasible layouts and [how to recover omitted entries](storage.md#reconstructing-omitted-entries). The planner alone chooses the physical layout using these facts, operation requirements and observed costs. A declaration can make several execution paths eligible. A packed buffer alone cannot justify using a symmetry shortcut.

Storage performs approved layout changes. Kernels receive compatible access to operands, a permitted destination and bounded workspace. Backend-specific types stay within their adapters. Changing the planner leaves these access rules and kernel behavior intact.

For serialization, each object supplies its meaning and relationships. Storage retains the required buffer revisions. Serialization produces an immutable snapshot under the runtime's memory policy. Deserialization reconstructs verified objects from caller-supplied data. The application controls all external I/O, including any synchronous or background saving.

## Check a backend replacement

Evaluate $y_i=x_i+αv_i$ for $i∈\{A,B\}$ with $x$ stored in order $A,B$ and $v$ in order $B,A$. Index supplies the correspondence. Tensor applies it when defining the update. Storage can expose a suitable traversal or a kernel can use the mapping directly.

Run the same request through each eligible backend. Check $y_A$ and $y_B$ individually, the component encoding, the destination and the unchanged identities. Equal component sums alone would miss a pairing error. Compare [sustained costs](backends.md#comparison-plan) only after those checks pass.

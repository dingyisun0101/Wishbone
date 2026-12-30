# Wishbone 0.0.1 implementation plan

The [0.0.1 specification](README.md) defines the required behavior and the [public API](api/README.md) defines names and call patterns. This plan describes the build order and the evidence needed to evaluate the result. Implementation is in progress.

The first release should let a scientific application construct typed, indexed objects, update them repeatedly, inspect execution costs, serialize a consistent state and resume from its verified representation in memory. Start with CPU execution in one Rust library. Follow the [internal module boundaries](architecture.md) and keep the four [layers](../../README.md#planned-layers) independently usable from the bottom up. A standalone caller should be able to exercise the entire release without NSwan.

## Implementation status

The Rust crate is under development. The contract pages describe the target. Run `cargo test` for the focused checks, including the particle calculation in `tests/particles.rs`. Publication is disabled during development.

- **Runtime.** Explicit process setup, settings, per-operation totals, interval queries and bounded tracing. The runtime retains per-owner detail for live objects and the last 256 completed owners with observations. It folds older records into process totals. `Statistics::folded()` counts those owners. The CPU path is serial. Adaptive planning remains open.
- **Layout reports.** For storage writes, fills and tensor entrywise updates, `Record.layout_changes` counts committed representation changes. `layout_output_bytes` counts the resulting payload sizes. `layout_elapsed` measures separate conversions and `fused_changes` counts those performed during arithmetic. In trace mode `Event.layouts` gives the initial and final layouts for each change. See `tests/layouts.rs`.
- **Memory.** The shared budget counts live dense and sparse payloads, shared snapshots, private dense view workspace and determinant workspace. Temporary reservations can release capacity for a waiting operation. Some transient allocations, metadata and supplied byte regions are still outside the budget.
- **Values.** All documented widths support exact bit construction and storage. Integer, `F32` and `F64` components use native arithmetic. `F8E5M2`, `F16` and `BF16` use software arithmetic with rounding after each elementary operation. `Record.emulated` counts calls that ran software kernels and `Event.emulated` identifies them in traces. `F8E4M3FN` and `F128` support explicit conversions and report `Unsupported` for arithmetic. The [literal](api/values.md#scalars) requires runtime setup.
- **Indexing.** `tests/mapping.rs` checks arithmetic and table rules, ambiguous inverses, checked composition and following a particle through selection, reshape and restart. The current implementation prepares full tables for custom rules and transformed views. Large maps can require substantial memory.
- **Storage and tensors.** Uniform, sparse exception and dense storage, fixed axes, identity alignment, checked arithmetic, explicit conversions and reductions. After validating axes, scaling and entrywise arithmetic can reuse privately owned dense `F32` and `F64` payloads. Shared buffers and fallible kernels stage changes before committing. Scaling and conversion preserve compressed storage. Compatible sparse binary operations merge sorted exceptions without materializing the entire tensor. The tests cover invalid indices, failed updates and both orders of the particle rows.
- **Views and contractions.** Selection, permutation, reshape, flattening and broadcast use logical mappings. The tests cover the five-site field update, overflow through a column view, reordered double contraction, an empty sum and rotations into an owner or a writable selection. The expected result of `select` determines the number of free indices. A fully bound read returns a scalar, and a fully bound write provides an `EntryMut`. `tests/entrywise.rs` covers arithmetic, reductions and assignments through strided views.
- **Vectors, matrices and families.** The CPU implementation supports component vectors, row-column matrices, checked declarations and products, and indexed families. `tests/roles.rs` checks named axes, interpreting interleaved roles, writing through a borrowed transpose and recovering the original tensor after validation fails. The backing tensor order is the second `Family` parameter and defaults to two. Determinants use checked fraction-free elimination for integers and partial pivoting for larger floating-point matrices. Tests cover row exchanges, rotations, sparse products, independent matrix edits, grouped changes across vector and scalar families and per-particle matrices shared over time. `tests/borrowed_objects.rs` checks independent copies, rotations and arithmetic through borrowed family members, including failed updates and changes to matrix properties. See also `tests/objects.rs`, `tests/determinant.rs` and `tests/families.rs`.
- **Member arithmetic.** `tests/family_members.rs` checks partial and complete membership reductions, scalar, vector and matrix borrows, selection over time, entrywise sharing, the two squared speeds, outer products and products of matrix families. Sharing requires an unambiguous assignment of index sets.
- **Graphs.** Edge lists and complete records support the six direction and arity combinations. [Reversible incidence matrices](api/graphs.md#reversible-vertexedge-matrices) preserve distinctions lost to cancellation. The three-edge test restores reordered tail and head counts through an occurrence tensor and checks all six incidence identities and weights. Directed and undirected binary graphs support [adjacency projections](api/graphs.md#projecting-binary-edges) with explicit loss checks. `tests/adjacency.rs` checks directed and undirected count imports with reordered axes, loop conventions and explicit edge assignment. `tests/graphs.rs` checks counts, presence, weight cancellation, a sparse occurrence tensor in both directions, isolated vertices, repeated and parallel attachments, typed attribute views and atomic edit rejection.
- **Snapshots.** The [current encoder](serialization.md#current-implementation) supports indices, index sets, axes, indexers, numerical values, storage, tensors, selected entries, vectors, matrices, families and graphs with typed attributes. `tests/graph_checkpoint.rs` checks type mismatches, restored identities, isolated vertices and independent edits. `tests/checkpoints.rs` resumes the two-particle calculation from a snapshot and from supplied bytes. `tests/roundtrip.rs` exercises every dtype, signed zero, a NaN payload, sparse regions, view isolation and matrix declarations.
- **Outstanding work.** Per-member matrix declarations, full family view operations, additional graph representations, the remaining snapshot capabilities and benchmark comparisons remain open. Passing a focused calculation does not establish release readiness.

## First working calculation

Run `cargo run --example particles` to execute this update with two indexed vector families. The tensor version in `tests/particles.rs` also checks the reduction and rejects mismatched identities.

After [one application setup](api/runtime.md#runtime-access), update two particles using a dense tensor of 64-bit floating-point values. This small calculation exercises identity, ownership, arithmetic and reduction before introducing automatic optimization.

For each particle $a$, compute $\mathbf r'(a)=\mathbf r(a)+\Delta t\,\mathbf v(a)$ with $\Delta t=1/2$. Supply positions in the order $A,B$ and velocities in the order $B,A$.

| Particle | Initial position | Velocity for this identity | Expected position after one step |
| --- | --- | --- | --- |
| A | (1, 2, 3) | (2, 0, −2) | (2, 2, 2) |
| B | (4, 5, 6) | (0, −2, 4) | (4, 4, 8) |

Check each particle by identity and then check the component sums $(6,6,10)$. Pairing the rows by position would produce the same sums with incorrect individual positions. Repeat with both tensors in the same order, and reject pairing with an unrelated index set carrying the same labels.

Keep this example as a regression check. As each capability arrives, repeat it with indexed vector families, different physical layouts and an in-memory checkpoint between steps. After deserializing the first step, the second step must yield $(3,2,1)$ for A and $(4,3,10)$ for B, matching uninterrupted execution.

## Development order

Start each correctness check with the capability it exercises. Keep the calculation separate from storage selection from the first dense operation so the same inputs can later exercise different backends.

| Deliverable | Work | Evidence of completion |
| --- | --- | --- |
| Runtime setup, scalar and index foundations | Require one explicit process setup. Define component encodings, explicit conversions and operation support. Define [index sets, identities and mappings](indexing.md#index-module-contract) independently of storage. | Pass the [setup checks](runtime.md#checking-the-shared-runtime). Exact component round trips. Distinct sets stay distinct. Resolve the same member on differently ordered axes and reject an inactive member. Native, emulated and unsupported operations are distinguishable. |
| Dense tensor calculation | Introduce owned buffers, borrowed views, shape validation, index alignment, scalar multiplication, addition and reduction. Add bulk operation counting here. | Check the particle calculation and [overflow through a writable view](tensor-arithmetic.md#checking-a-writable-view). Invalid shapes and index pairings leave the original data intact. |
| Storage and runtime | Add uniform storage, background values with sparse exceptions, sparse operators and alternative dense layouts. Add automatic execution planning and per-tensor profiles in the shared runtime. | Check concurrent callers, [temporary memory pressure](runtime.md#checking-temporary-memory-pressure), independent profiles, [bounded exploration](runtime.md#checking-bounded-exploration), required and rejected conversions and a stable alternating workload from different starting layouts. |
| Tensor operations and mathematical objects | Complete structural operations, broadcasting and contraction. Add owned and borrowed vectors, matrices and families with explicit axis roles. Validate [matrix declarations](api/objects.md#declaring-matrix-properties) independently of [automatic layout selection](runtime.md#optimization). | Reordered axes, singleton selections and reshapes preserve the specified identities. Check [family and matrix results](objects.md#one-shape-two-calculations), [products after symmetry breaks](api/workloads.md#breaking-symmetry) and [independent matrix edits](objects.md#checking-a-matrix-edit) across layouts. Verify [stable storage across repeated declarations](runtime.md#checking-symmetry-changes). |
| Graph representations | Build vertex, edge and incidence identities on the same indexed storage. Support reversible conversions and explicitly requested projections. | Pass the [graph round trips](graphs.md#round-trip-checks) without requiring a dense adjacency tensor. Distinguish zero weight from absence. Check [topology and attribute edits](api/workloads.md#graph-computation) together. |
| Serialization and deserialization | Convert named Rust objects into a manifest and immutable regions. Reconstruct verified objects from those parts without any external service. | Resume the particle calculation, reuse unchanged parts and pass the [integrity cases](integrity.md#verification-cases). Demonstrate zero intermediate payload copies on [compatible paths](serialization.md#performance-checks). |
| Backend comparison and release evaluation | Compare direct Rust and eligible ndarray routines with fixed and automatic Wishbone plans. Evaluate the hybrid only with kernels that satisfy the same contracts. | Record correctness, overhead, memory and sustained time for every designated case. Apply the [release criteria](release.md) individually. |

## Minimum coverage for 0.0.1

- **Numerical coverage.** Start the dense calculation with `Tensor<Real, F64, 2>`. Exercise the [scalar checks](scalar.md#checks-for-alternative-implementations), including changes to each parameter independently, signed and unsigned arithmetic and complex values. Cover storage and bitwise round trips for the [full component table](../../README.md#component-dtypes). Publish support by operation, domain and dtype, including [automatic emulation](../../README.md#automatic-software-emulation) where a compatible implementation exists. Never widen silently to fill a gap.
- **Access and computation.** Cover canonical, flat and custom indexing, [structural operations](indexing.md#selection-and-reshaping), [tensor arithmetic](tensor-arithmetic.md#operations), axis roles and graph conversion. Share the same numerical kernels across equivalent operations. Implement physical layouts as needed to satisfy the workload and memory requirements.
- **Execution.** Exercise missing, invalid, duplicate and concurrent setup, repeated calls from multiple libraries, all three statistics modes, safe replacement of storage and [bounded working blocks](storage.md#working-blocks). Verify that observation never repeats a calculation. Keep readiness checks and timing outside per-element loops.
- **Serialization.** Support both [representation purposes](serialization.md#purposes) at `v0.1`. Exercise a complete in-memory round trip. Keep persistence, transport and third-party format tools outside the crate. Apply the [pre-1.0 policy](../../README.md#pre-10-policy) throughout.

## Small correctness cases

These cases give each workload a result that can be checked by hand. Keep the small inputs for regression checks as the benchmark sizes increase.

| Workload | Input and expected result |
| --- | --- |
| Dense linear algebra | Use the [two velocity vectors](objects.md#one-shape-two-calculations) as rows of $V$. Compute $VV^{\mathsf T}$ with contiguous and strided inputs. Both results must have diagonal entries 25 and 1 and off-diagonal entries 4. Check [different matrices with the same packed entries](api/workloads.md#checking-the-same-layout-with-different-matrices) and the same matrices stored in full. |
| Sparse linear algebra | Let $M$ be a $3\times 3$ matrix with only $M_{12}=2$ and $M_{31}=3$ nonzero. For $x=(1,2,3)^{\mathsf T}$, check $Mx=(4,0,3)^{\mathsf T}$ and $M^{\mathsf T}x=(9,2,0)^{\mathsf T}$. |
| Particle dynamics | Run the [first working calculation](#first-working-calculation) with reversed velocity rows. Check the two positions before checking the sums. Repeat with a [reordered view](api/workloads.md#following-a-particle-across-row-orders) to detect reuse of an invalid correspondence. |
| Field evolution | Start with $(0,0,4,0,0)$, fix the endpoints at zero and update each interior site to the mean of its two previous neighbors. Expect $(0,2,0,2,0)$ after one step and $(0,0,2,0,0)$ after two. |
| Graph computation | Use the [three-edge example](graphs.md#round-trip-checks). Recover the two parallel edges, the loop, all six incidences and the isolated vertex even though the summed weight matrix vanishes. |
| Tensor contraction | Contract a $2\times2$ array with rows $(1,2)$ and $(3,4)$ against a second copy over both indices. Reverse the logical row order of the second copy while preserving labels. The sum of paired products must remain 30. |
| Simulation checkpointing | [Serialize the first particle step](api/workloads.md#simulation-checkpointing), advance the simulation and reconstruct the original state. Verify restart from supplied parts and rejection of a changed data chunk. |

## Release evidence

Before measuring performance, fix the inputs, reference results, numerical tolerances and configurations. Exercise small, medium and large sizes and designate the representative sustained cases in advance. Use the [backend comparison plan](backends.md#comparison-plan) for the measurements.

For each case, report setup and conversion separately from recurring costs. Record the [three timing ratios](release.md#sustained-performance), peak live memory, layout changes and copied bytes. A missing measurement stays unverified. Release readiness requires evidence for every applicable criterion.

## Replacing Physics-in-Parallel

Immediately after this implementation round, the next goal is to **fully replace Physics-in-Parallel**. Keep the existing [0.0.1 constructors](api/README.md#find-an-operation) in the current round. The following work belongs to the next stage.

1. **Convenience constructors.** Identify repeated setup in downstream simulations and provide shorter ways to create those objects. Check each against the equivalent explicit construction for values, domain, dtype, axes and mathematical interpretation.
2. **Random generation.** Specify how to reproduce a run and resume it from a checkpoint. Match or exceed the reproducibility of Physics-in-Parallel. Check the statistical properties of each supported distribution separately from reproducibility. Choose generators and distributions in that stage.
3. **Remaining capabilities.** Inventory the operations Physics-in-Parallel provides and map them to Wishbone and the workloads that use them. Record gaps and add a check for each one. Apply the [pre-1.0 policy](../../README.md#pre-10-policy) when designing the new interfaces.

For a [bitwise reproducibility](api/runtime.md#configuration) check, hold the generator, seed, sampling settings, logical inputs, hardware and software build fixed. Compare samples by logical identity across worker counts and schedules. Then resume from a checkpoint with a different worker count and compare every subsequent sample bit for bit with the uninterrupted run.

Verify replacement by running downstream workloads end to end with Wishbone and no dependency on Physics-in-Parallel. Check results against independent references and the required reproducibility. Compare sustained time and memory with the original runs, reporting setup costs separately. Keep any unverified capability visible until the evidence is available.

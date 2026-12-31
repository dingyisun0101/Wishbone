# Wishbone implementation plan

[Specification](README.md) · [Public API](api/README.md) · [Current coverage](#implementation-status) · [Benchmark phases](benchmark-plan.md) · [Release criteria](release.md)

**Current work.** Keep the [two-particle calculation](#first-working-calculation), [domain checks](../../tests/domains.rs) and [public import checks](../../tests/imports.rs) as regression tests. See [implementation status](#implementation-status) for remaining work.

| Phase | Deliverable | Depends on |
| --- | --- | --- |
| [I1](#i1-arithmetic-and-failure-recovery) | Correct arithmetic and atomic failures | Existing operations |
| [I2](#i2-public-imports) | Curated public imports and updated callers | I1 regression tests |
| [I3](#i3-objects-and-reconstruction) | Complete object, index, graph and snapshot behavior | I1–I2 |
| [I4](#i4-execution-and-storage) | Observable, bounded CPU and device execution | I3 invariants |
| [I5](#i5-release-workloads) | Reproducible 0.0.1 candidate and matched controls | I1–I4 |
| [I6](#i6-scalar-functions-and-construction) | Scalar functions, formula construction and matrix declarations | I5 correctness |
| [I7](#i7-sampling-and-counted-assignments) | Reproducible draws, joint laws and counted families | I6 expressions and I3 checkpoints |
| [I8](#i8-neighborhoods-and-replacement) | Spatial operations, edge operations and downstream replacement | I6 and I7 for stochastic cases |

Each phase below describes work still to verify or complete. A failed case stays open in its owning phase. Independent work can proceed while a missing backend or comparison awaits verification. Keep passing implementations. For each change, record the revision, feature set, focused checks, expected and actual results, unsupported cases and remaining gaps. Update the [status](#implementation-status) when the corresponding evidence exists. Keep public behavior independent of kernel choice and the [four layers](README.md#public-layers) usable without NSwan. Apply the [breaking-change policy](../../README.md#pre-10-policy) throughout.

## Development order

### I1 Arithmetic and failure recovery

1. Turn the [observed signed-zero and parallel failures](pip-coverage.md#cpu-checks-after-the-api-review) into permanent regressions before changing kernels. Include the first and last SIMD lanes, the scalar tail and multiple failures in different partitions.
2. Apply the [domain contract](scalar.md#explicit-types-and-mathematical-domains) to real and complex divisors, both signed zeros, products such as zero times infinity and evaluated branches. Cover implicit sparse entries and correct the conflicting expectation in [the sparse tests](../../tests/sparse.rs). Keep valid floating overflow separate from invalid input and explicit conversion failure.
3. Check publication at the [step boundary](tensor-arithmetic.md#one-calculation-step). Preserve the original values, axes, declarations and aliases on failure, including through writable views. Exercise a failure after a successful step and a consuming conversion that returns its input.

Start with `cargo test --locked --test scalars --test transforms --test sparse --test views --test local --test cpu` plus the new regressions. Include [device checks](api/runtime.md#cuda-execution) on qualified hardware. The existing passing suite alone misses the failures above.

**Exit.** Each eligible scalar, dense, sparse, SIMD, parallel, emulated, expression and CUDA path returns the same specific error at the first failing logical coordinate. In the 65,539-entry case that is 32,769. No result escapes from a failed `NEW_OBJ` step. No failed `SAME_OBJ` step changes the previous state. Record any path lacking hardware evidence explicitly.

### I2 Public imports

Implement the [three import levels](api/imports.md) through selected public exports. Keep the operation traits required for ordinary methods in scope. Move specialist names to their subject paths, qualify errors, and use associated constants consistently. Update macros, examples, tests, Rustdoc, benchmark callers and walkthroughs together. Preserve one spelling for each operation. Add later subject names as the corresponding functionality lands.

**Exit.** From a separate consumer, compile and exercise the [prelude program](api/imports.md#ordinary-calculations), every implemented subject, all subjects together and explicit specialist imports. Verify application error names still work. Include failing examples for a missing specialist import, raw numerical operands, mixed dtypes and a missing destination. Repeat on default and CUDA builds. Confirm no public name requires importing a backend.

### I3 Objects and reconstruction

- Close gaps in [indexing](indexing.md), declared extents, [views and structural operations](tensor-arithmetic.md#checking-structural-results), role-preserving products, contractions and grouped family edits. Test reordered and inactive identities. Preserve per-member matrix declarations independently of compression.
- Check [matrix edits](objects.md#checking-a-matrix-edit), reversible [graph representations](graphs.md#round-trip-checks) and explicit projections. Distinguish zero weight from absence. Report unapproved information loss through the [specified diagnostic](api/README.md#failure-information).
- Complete the [snapshot contract](serialization.md#what-must-survive-a-round-trip) for both purposes, including byte encoding options, cross-platform decoding, alias preservation, subset dependencies and direct buffer reuse. Keep conversion in memory. The calling application owns persistence.

**Exit.** The [small cases](#small-correctness-cases) agree for owned, borrowed and reconstructed inputs where applicable. Verify each dtype bitwise, distinguish independent equal objects from aliases, resume the indexed update, and reject each [integrity failure](integrity.md#verification-cases) before publishing a partial restore.

### I4 Execution and storage

Complete per-object planning, [memory admission](runtime.md#temporary-memory-pressure), workspace accounting, filtered [statistics](api/runtime.md#statistics) and [bounded exploration](runtime.md#checking-bounded-exploration). Admit a required layout change on the request that first needs it. Retain all observed requirements, then optimize the measured operation mix. Preserve correct CPU, required GPU, automatic and explicitly mixed execution, including the [bitwise policy](backends.md#checking-worker-independence).

**Exit.** Check [shared startup](runtime.md#checking-the-shared-runtime), independent profiles, competing reservations and failed replacements. Show [alternating operations](runtime.md#checking-that-alternating-operations-reuse-one-layout) settle without repeated conversions from different starting layouts. Check edits that break symmetry, bounded working blocks and real transfer counts. Verify that disabled collection leaves errors intact, required placement never silently falls back and a trace accounts for dropped events.

### I5 Release workloads

Exercise all [seven walkthroughs](api/workloads.md) without NSwan. Add internal controls for direct kernels and fixed plans using identical kernels, layouts and schedules. Capture identifiers for the actual plan and evidence for charges that occur outside Wishbone's counters. Do not add public plan selection. Close remaining coverage gaps in the [release checklist](#minimum-coverage-for-001).

**Exit.** Produce a versioned case manifest, correctness results and a backend support table. Mark a path unverified if its device or comparator is missing. Hand the candidate to [B1–B5](benchmark-plan.md). [Release acceptance](release.md) also requires measured evidence. Preserve the candidate revision while the following stage proceeds.

## Replacing Physics-in-Parallel

Begin this stage immediately after the 0.0.1 implementation round. Compare against the [pinned coverage inventory](pip-coverage.md), including the additions on the scalar preparation branch. Keep scientific models, dimensional conventions and update schedules in caller fixtures. Only [general mathematical operations](architecture.md#general-mathematical-operations) belong in Wishbone.

### I6 Scalar functions and construction

Implement the [scalar functions](api/scalar-functions.md) on standalone values and expressions, beginning with magnitude, squared magnitude, square root and finiteness. Implement [formula initialization](api/initialization.md) through the existing constructors. Apply [skew symmetry and zero diagonal](api/structured-matrices.md) independently of layout. Use existing triangular declarations for strict triangles.

**Exit.** Verify the [accuracy limits](scalar-accuracy.md) on each supported path. Check the [constructor cases](api/initialization.md#acceptance-checks), empty axes and conditional evaluation. Preserve [independent matrix declarations](api/structured-matrices.md#checks-across-operations) through selection, edits, transposition and recovery. Confirm the new names meet I2.

### I7 Sampling and counted assignments

Implement [indexed and sequential streams](randomness.md), then the [sampling laws](api/randomness.md), including finite, joint and conditional draws. Add stream state to snapshot capture. Implement [counted assignments](api/histograms.md) over declared axes. Check local updates against full recomputation.

**Exit.** Check generator addresses independently of distribution transforms. Compare sample bits by logical identity across allowed worker counts, orderings and partitions. Resume a checkpoint with a different worker count and compare every subsequent draw. A failed draw must preserve both stream state and destination. Verify count capacity, rollback and empty groups. Keep [statistical qualification](randomness-checks.md#evidence-required-from-wishbone) distinct from exact replay.

### I8 Neighborhoods and replacement

1. Share the [integer position maps](indexing.md#extending-an-axis) across sampling, stencils and convolution. Test mixed boundaries on views, [real interval maps](api/boundaries.md#real-intervals), exact endpoint crossings and [point selection](indexing.md#point-selection).
2. Implement [distance pairs](api/distance-pairs.md#checking-a-search), graph construction, [endpoint lookup](api/edge-lookup.md#reference-checks) and optional uniqueness. Compare against enumeration and scans. Check repeated edges, collisions, swaps and independent reconstruction.
3. Implement [ordered neighborhood reductions](api/neighborhood-reductions.md#reference-checks) and [pair contributions](api/pair-contributions.md#comparing-traversal-strategies). Compare serial visit order, alignment by identity, skipped branches and isolated vertices. Verify that a successful `map_edges` result survives a later reduction failure.

**Exit.** Record an outcome for each of the 24 [inventory entries](pip-coverage.md), with executable evidence or the responsible caller fixture. Run deterministic and stochastic downstream workloads with Wishbone alone and compare against independently run references. Check operation order, precision, identities, resumed evolution and replay. Use [B6](benchmark-plan.md#b6-verify-downstream-replacement) to report remaining differences and sustained costs before claiming replacement.

## Minimum coverage for 0.0.1

- **Numerical coverage.** Retain the dense regression with `Tensor<Real, F64, 2>`. Exercise the [scalar checks](scalar.md#checks-for-alternative-implementations), including changes to each parameter independently, signed and unsigned arithmetic and complex values. Cover storage and bitwise round trips for the [full component table](../../README.md#component-dtypes). Publish support by operation, domain and dtype, including [automatic emulation](../../README.md#automatic-software-emulation) where a compatible implementation exists. Never widen silently to fill a gap.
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

## First working calculation

Run `cargo run --example particles` to execute this update with two indexed vector families. The tensor version in `tests/particles.rs` also checks the reduction and rejects mismatched identities.

After [one application setup](api/runtime.md#runtime-access), update two particles using a dense tensor of 64-bit floating-point values. This small calculation exercises identity, ownership, arithmetic and reduction before introducing automatic optimization.

For each particle $a$, compute $\mathbf r'(a)=\mathbf r(a)+\Delta t\,\mathbf v(a)$ with $\Delta t=1/2$. Supply positions in the order $A,B$ and velocities in the order $B,A$.

| Particle | Initial position | Velocity for this identity | Expected position after one step |
| --- | --- | --- | --- |
| A | (1, 2, 3) | (2, 0, −2) | (2, 2, 2) |
| B | (4, 5, 6) | (0, −2, 4) | (4, 4, 8) |

Check each particle by identity and then check the component sums $(6,6,10)$. Pairing the rows by position would produce the same sums with incorrect individual positions. Repeat with both tensors in the same order, and reject pairing with an unrelated index set carrying the same labels.

Keep this example as a regression check. Repeat it with indexed vector families, different physical layouts and an in-memory checkpoint between steps. After deserializing the first step, the second step must yield $(3,2,1)$ for A and $(4,3,10)$ for B, matching uninterrupted execution.

## Implementation status

The crate uses [three import levels](api/imports.md) for implemented operations. External [consumer tests](../../tests/imports.rs) and compile-fail examples check scope and type errors. The [CPU review](pip-coverage.md#cpu-checks-after-the-api-review) records the prior arithmetic failures at `91f3b27`. Run `cargo test --locked --test particles` for the indexed particle calculation. Publication remains disabled during development.

- **Runtime.** Explicit process setup, settings, per-operation totals, interval queries, [filtered reports](api/runtime.md#statistics) and bounded tracing. The runtime retains per-owner detail for live objects and the last 256 completed owners with observations. It folds older records into process totals. `Statistics::folded()` counts those owners. Independent output blocks can use Rayon. Dense real and complex F32 and F64 entrywise operations and compatible matrix products have explicit SIMD paths. The runtime controls the CPU worker budget, device count, GPU units and numerical RAM and VRAM. Automatic placement considers recent input reuse.
- **CUDA and placement.** The optional [device backend](api/runtime.md#cuda-execution) handles floating and checked integer arithmetic, dtype conversion, dense and sparse products, and batched operations. The [workload comparison at `93a9c52`](../measurements/93a9c52/workloads/README.md) covers eight cases across the seven release families. Automatic placement considers aligned dense products including families, inner products and eligible scalar and partial reductions on one device. The [mixed example](../../examples/mixed.rs) explicitly assigns successive steps to GPU and CPU. Concurrent required GPU callers can share several admitted devices. Hardware tests used one physical GPU. The [reduction study](../measurements/1a12319/README.md) includes cold transfers and recurring reuse. The cost model is provisional and was measured on one host.
- **CPU checks.** `tests/cpu_library.rs` checks real and complex faer products, the worker ceiling and switching back to ordered arithmetic. `tests/cpu.rs` compares the result bytes of entrywise updates and matrix products in pools of one, two and four workers. It also checks tail entries, integer rollback and worker reporting of emulation. The CPU sparse matrix–vector path splits independent rows across workers and traverses transposed exceptions in canonical order. The CUDA tests include a 100,000 × 100,000 integer matrix with only two stored entries, complex sparse products and a device workspace that fits just one orientation. Nonfinite vector entries require the full arithmetic path.
- **Layout reports.** For storage writes, fills and tensor entrywise updates, `Record.layout_changes` counts committed representation changes. `layout_output_bytes` counts the resulting payload sizes. `layout_elapsed` measures separate conversions and `fused_changes` counts those performed during arithmetic. In trace mode `Event.layouts` gives the initial and final layouts for each change. See `tests/layouts.rs`.
- **Memory.** The shared budget counts live dense and sparse payloads, shared snapshots, private dense view workspace and determinant workspace. Temporary reservations can release capacity for a waiting operation. Some transient allocations, metadata and supplied byte regions are still outside the budget. Enforce process memory limits separately.
- **Values.** All documented widths support exact bit construction and storage. Integer, `F32` and `F64` components use native arithmetic. `F8E5M2`, `F16` and `BF16` use software arithmetic with rounding after each elementary operation. `Record.emulated` counts calls that ran software kernels and `Event.emulated` identifies them in traces. `F8E4M3FN` and `F128` support explicit conversions and report `Unsupported` for arithmetic. The [literal](api/values.md#scalars) requires runtime setup.
- **Indexing.** `tests/mapping.rs` checks arithmetic and table rules, ambiguous inverses, checked composition and following a particle through selection, reshape and restart. The current implementation prepares full tables for custom rules and transformed views. Large maps can require substantial memory.
- **Entry transforms.** `tests/transforms.rs` covers division by a scalar, aligned componentwise division, negation, conjugation and explicit conversion through owned and borrowed inputs. A consuming dtype change keeps the identity and returns the prior owner on failure. Native floating complex division scales finite denominators to avoid directly squaring extreme values.
- **Storage and tensors.** Uniform, sparse exception and dense storage, fixed axes, identity alignment, checked integer arithmetic, explicit conversions and reductions. Native kernels preflight exceptional divisors and factors before committing in-place results. After validating axes, scaling and entrywise arithmetic can reuse privately owned dense `F32` and `F64` payloads. Shared buffers and fallible kernels stage changes before committing. Scaling and conversion preserve compressed storage. Compatible sparse binary operations merge sorted exceptions without materializing the entire tensor. The tests cover invalid indices, failed updates and both orders of the particle rows.
- **Views and contractions.** Selection, permutation, reshape, flattening and broadcast use logical mappings. The tests cover the five-site field update, overflow through a column view, reordered double contraction, an empty sum and rotations into an owner or a writable selection. The expected result of `borrow_slice` or `extract_slice` determines the number of free indices. A fully bound read returns a scalar, and a fully bound write provides an `EntryMut`. `tests/entrywise.rs` covers arithmetic, reductions and assignments through strided views.
- **Vectors, matrices and families.** The CPU implementation supports component vectors, row-column matrices, checked declarations and products, and indexed families. `tests/roles.rs` checks named axes, interpreting interleaved roles, writing through a borrowed transpose and recovering the original tensor after validation fails. The backing tensor order is the second `Family` parameter and defaults to two. Determinants use checked fraction-free elimination for integers and partial pivoting for larger floating-point matrices. Tests cover row exchanges, rotations, sparse products, independent matrix edits, grouped changes across vector and scalar families and per-particle matrices shared over time. `tests/borrowed_objects.rs` checks independent copies, rotations and arithmetic through borrowed family members, including failed updates and changes to matrix properties. See also `tests/objects.rs`, `tests/determinant.rs` and `tests/families.rs`.
- **Geometric operations.** `tests/geometry.rs` checks right-handed cross products, paired diagonals, stable Euclidean and Frobenius norms in F64, normalization failure across a whole family and sparse transposition with triangular declarations.
- **Member arithmetic.** `tests/family_members.rs` checks partial and complete membership reductions, scalar, vector and matrix borrows, selection over time, entrywise sharing, the two squared speeds, outer products and products of matrix families. Sharing requires an unambiguous assignment of index sets. Selected families support independent copies, assignments, entrywise arithmetic and products through the underlying view. Tests verify staged failure, a rotation of just one time slice and multiplication of reordered matrices.
- **Graphs.** Edge lists and complete records support the six direction and arity combinations. [Reversible incidence matrices](api/graphs.md#reversible-vertexedge-matrices) preserve distinctions lost to cancellation. The three-edge test restores reordered tail and head counts through an occurrence tensor and checks all six incidence identities and weights. Directed and undirected binary graphs support [adjacency projections](api/graphs.md#projecting-binary-edges) with explicit loss checks. `tests/graph_edits.rs` checks that the binary graph rejects a three-endpoint edit together with its weight changes, the hypergraph accepts both and an empty incidence attribute survives restart. `tests/adjacency.rs` checks directed and undirected count imports with reordered axes, loop conventions and explicit edge assignment. `tests/graphs.rs` checks counts, presence, weight cancellation, a sparse occurrence tensor in both directions, isolated vertices, repeated and parallel attachments, typed attribute views and atomic edit rejection.
- **Snapshots.** The [current encoder](serialization.md#current-implementation) supports indices, index sets, axes, indexers, numerical values, storage, tensors, selected entries, vectors, matrices, families and graphs with typed attributes. `tests/aliases.rs` checks shared bindings, independent copies of equal data and single ownership transfer. `tests/graph_checkpoint.rs` checks type mismatches, restored identities, isolated vertices, independent edits and partial imports with a missing attribute. `tests/checkpoints.rs` resumes the two-particle calculation from a snapshot and from supplied bytes. `tests/roundtrip.rs` exercises every dtype, signed zero, a NaN payload, sparse regions, view isolation and matrix declarations.
- **Comparisons.** The [comparison harness](backends.md#running-the-comparison-harness) covers 53 cases. It includes direct Rust, ndarray, faer, cuBLAS and cuSPARSE references where available. The default run checks 173 small combinations. A separate [NumPy and OpenBLAS comparison](backends.md#comparing-with-numpy-and-openblas) covers dense products. The [initial CPU measurements](../measurements/29ffba8/README.md) cover three sizes, multiple worker counts, concurrent jobs and a separate memory-bandwidth case. The [CPU and CUDA comparison](../measurements/7cbac9a/README.md) and [device reuse and reduction study](../measurements/1db29fe/README.md) report recurring work on one system. The broader release criteria remain open.
- **Arithmetic regressions.** [Direct and componentwise operations](../../tests/domains.rs) now reject signed-zero divisors on CPU and CUDA. The [sparse tests](../../tests/sparse.rs) require a failure for an evaluated zero times infinity. Retain the [original failures](pip-coverage.md#cpu-checks-after-the-api-review) as a historical baseline. Qualification of all higher-level operations and exceptional operands remains separate.
- **Scalar functions.** [Real, complex, interval and hardware checks](../../tests/value_math.rs) cover representative results and atomic errors. Integer and binary coordinate fallbacks use exact dyadic arithmetic with `num-bigint`. Native F32 and F64 use native kernels for common real functions. [Support and qualification](api/scalar-functions.md) vary by operation.
- **New coverage.** [Independent declarations](../../tests/structured.rs) cover both strict triangles and skew symmetry. [Endpoint tests](../../tests/endpoints.rs) cover ordered queries, unordered multisets, owner restoration and atomic swaps. [Local formulas](../../tests/local.rs) exercise mixed boundaries and extreme displacements on CPU and CUDA. [Report tests](../../tests/reports.rs) cover selection by outcome and missing trace data. The [two-block study](../measurements/c7e1d7d/README.md) measures the preceding implementation at `c7e1d7d`. It leaves fixed-plan overhead and release qualification open.
- **Sampling.** [Generator fixtures](../../src/random/engine.rs) and [public API tests](../../tests/random.rs) cover indexed Philox, uniform, normal and Bernoulli draws, origins, label bindings and checkpoint continuation. The [sampling harness](../../benches/sampling.rs) times first and recurring requests separately. The [device kernel](../../cuda/src/sampling.cu) implements a [subset of the CPU laws](api/randomness.md). Additional laws, counted assignments, wider device coverage and statistical qualification remain open.
- **Outstanding work.** Persistent per-member matrix declarations, additional graph projections, cross-platform encoding, byte compression and adaptive layout planning remain open. Passing a focused calculation does not establish release readiness.

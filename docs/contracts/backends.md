# Numerical backends and benchmarking

Wishbone decides what an operation means, which layouts satisfy its requirements and where the result belongs. A numerical backend executes the operation on compatible data. Backend choices must preserve [index identities](indexing.md), [arithmetic semantics](tensor-arithmetic.md), the requested write targets, ownership and the requested numerical precision.

The [public API](api/README.md#where-a-result-goes) gives `NEW_OBJ` and `SAME_OBJ` the same sequence of calls. Backend interfaces and execution paths can differ freely within the observable contract. Choose kernels, buffer reuse and execution strategy by correctness, resource limits and measured performance. Public symmetry alone never requires matching routines, an extra copy or a backend call at `finish()`.

Check the [mathematical properties](objects.md#matrix-properties) and the data access a kernel needs separately. A kernel that uses symmetry can read a full buffer if it supports that arrangement. It cannot assume symmetry from [a packed triangle](storage.md#reconstructing-omitted-entries). When an edit breaks symmetry, [stop using that shortcut](runtime.md#stable-execution) even if the physical layout stays the same.

## Kernels module contract

Each kernel reports the operations, domains, dtypes, layouts and numerical policies it supports, the access it needs and the workspace it uses. The planner checks eligibility before comparing costs. Execution receives compatible access to the operands and the selected destination. Preserve the [failure behavior of a tensor step](tensor-arithmetic.md#tensor-module-contract) across worker and backend boundaries.

For next-stage scalar functions, [qualify the error bound](scalar-accuracy.md#evidence-for-backend-selection) before admitting a kernel. Ordinary and bitwise execution share the same [per-function limits](api/scalar-functions.md#accuracy-of-transcendental-functions).

### Applying matrices across a family

Keep the [choice of one shared matrix or a family of matrices](api/objects.md#applying-a-matrix-to-a-family-of-vectors) visible to the planner. For one matrix $A$ and vectors stored logically as rows of $V$ in aligned component order, all results can be computed as $V A^{\mathsf T}$. The transpose here describes the indexing. A kernel can reuse $A$ directly without copying it for every member or materializing a transpose.

When the operand is a family of matrices, use the [prepared correspondence](indexing.md#reusing-a-mapping) to find each matrix. For [one rotation per particle](api/workloads.md#sharing-rotations-across-time), the planner can reuse $R(p)$ across times without expanding it into a time-by-particle array. Before reusing a plan, check the [matched axes](objects.md#matching-family-axes), member order and which axes share each matrix. A rotation per time and a rotation per particle can have identical shapes and require different mappings.

The runtime can traverse contiguous entries linearly, vectorize across independent members with SIMD, partition members among workers, or combine these strategies. Select an eligible strategy by layout, workload size, resource limits and measured cost. The caller uses the same method for serial and parallel execution.

Keep the receiver's logical member order and read each vector's original components throughout the step. A worker failure must reach the caller without exposing partial updates. Count the [bulk operation once](runtime.md#collection-modes) and enforce the active [reproducibility policy](#thread-independent-bitwise-reproducibility).

For dense native F32 and F64 reductions with several outputs, the CPU can coalesce consecutive axes of the same kind. It walks adjacent results together and keeps all terms of an output on the same worker. Products and sums through this path retain canonical term order. For ordered real extrema, equal terms retain the first component, including its zero sign. A detected NaN routes the operation to the canonical scan, preserving the first failed comparison and its coordinates. A group with only one term needs no comparison.

### Contiguous CPU sweeps

After shape, placement and domain checks, the CPU can split a uniform sweep into disjoint contiguous regions. Each worker gets the same region on consecutive equal-length sweeps. Each worker handles any partial SIMD group at the end of its own region. This schedule covers contiguous slice assignment, real floating-point view sums and differences, validated scalar products, and common affine and two-sample local formulas. Checked and irregular kernels keep their independent dispatch rules. A validated formula still observes every specified rounding and boundary.

The current cutoffs are implementation choices. For destinations of at least 32,768 entries, a bounded pool can use up to seven Rayon workers and one additional partition on the caller within the worker ceiling. See the [shared CPU budget](api/runtime.md#cpu-execution). Short jobs can finish during a bounded spin on the caller. The Rayon scope always joins before publication. The worker count in the trace includes the caller only when it processed output.

For a rank-one real `F32` or `F64` field of at least 5 MiB, a `SAME_OBJ` update can reuse the field itself. This applies to a scaled sum or weighted sum of the two immediate neighbors with finite, nonzero coefficients and `Boundary::PRESERVE`. The first and last entries stay unchanged. Before any writes, each worker receives the original values just outside its region. Delaying each store until the next group has read its inputs preserves simultaneous updates and the declared order of arithmetic. Smaller fields and shared allocations, including snapshots, keep a separate output for these formulas.

### Thread-independent bitwise reproducibility

When the caller enables [bitwise reproducibility](api/runtime.md#configuration), keep the hardware, software build (including numerical libraries), numerical settings, operation and logical inputs fixed. The inputs include the component bits, index order and explicit pairings. Every successful execution must produce identical bits for every output component across supported worker counts and scheduling orders. This includes both components of a complex value and any signed zeros or NaN payloads in the output. The contract makes no promise across different hardware or builds.

The planner may vary layout, kernel or work distribution only when the resulting execution preserves those bits. Two kernels can each give repeatable results yet disagree with each other. In that case the planner must keep their arithmetic consistent across worker counts or restrict its choices. These checks apply to cached plans and to parallel work inside a backend as well as work scheduled directly by Wishbone.

Apply the same check to [fused multiply-add](tensor-arithmetic.md#rounding-in-contractions). In the two-entry `F32` example, a planner that switches from 0 to $-2^{-26}$ when the worker count changes violates bitwise reproducibility. A backend can use fusion in reproducible mode when it preserves the same result bits across the supported executions.

For example, a reproducible [floating-point reduction](tensor-arithmetic.md#floating-point-reductions) can partition entries by logical position into blocks independent of the worker count. Workers may finish blocks in any order. Combine partial results in a fixed tree over block indices, even with one worker. For [integer reductions](tensor-arithmetic.md#integer-reductions), any such plan must also preserve the overflow behavior of the canonical sequence.

Ordinary execution can optimize for sustained performance within the operation's numerical contract. Neither policy permits an implicit change of domain or dtype. If no eligible implementation supports the requested bitwise behavior, return `Unsupported` before mutation.

### Checking worker independence

1. Use `F64` with rounding to nearest. For $a=2^{55}$, $(a+(-a))+1$ gives 1 while $a+((-a)+1)$ gives 0. Include these terms in a longer sum with zeros so they span work partitions. Verify the numerical result independently against the operation's accuracy rules. Agreement between workers alone cannot establish accuracy.
2. With bitwise reproducibility enabled, repeat the same sum, a product reduction, an inner product and a matrix product with one worker and several supported counts, for example 4 and 16. Use inputs large enough to exercise parallel paths and uneven final partitions. Vary task completion order, compare each component's bits with the one-worker execution and record the paths actually exercised.
3. Run an operation in ordinary mode to populate the plan cache. Enable bitwise reproducibility and repeat it. Check that an incompatible cached kernel is excluded. With only incompatible kernels available, a `SAME_OBJ` step must return `Unsupported` directly and preserve the receiver.

## Candidates

| Candidate | Scope of the comparison |
| --- | --- |
| Custom Rust | Operate directly on Wishbone storage with specialized kernels. |
| ndarray | Use borrowed views for compatible inputs and destinations. Record which workloads the backend can execute under the contract. |
| faer | Use borrowed native real or complex matrix views for ordinary CPU products, scaled norms, complex sums and conjugated complex vector products. Use the admitted Rayon pool for parallel work. |
| Hybrid | Select among eligible kernels for each operation and layout. Include selection and dispatch costs. |

An adapter can describe a compatible buffer with its shape and strides through [ArrayView](https://docs.rs/ndarray/latest/ndarray/type.ArrayView.html#method.from_shape) or [ArrayViewMut](https://docs.rs/ndarray/latest/ndarray/type.ArrayViewMut.html#method.from_shape). Check the actual execution path as well. For example, [ndarray matrix multiplication](https://docs.rs/ndarray/latest/ndarray/linalg/fn.general_mat_mul.html) can use different routines according to its features and the input layout. The [matrixmultiply implementation](https://docs.rs/matrixmultiply/latest/src/matrixmultiply/gemm.rs.html) packs panels of the operands.

Apply the same [working block rules](storage.md#working-blocks) to every backend. A candidate that requires a fresh, complete layout conversion on every call is ineligible for that workload. Report unsupported combinations explicitly.

## Comparison plan

The [benchmark plan](benchmark-plan.md) defines the phases, controls, budgets and evidence. This page defines backend obligations and documents the current harness.

1. Verify results against a reference before comparing speed. Use the required numerical and reproducibility rules for each workload. Reject implicit changes to domain or dtype and mismatched indices.
2. Compare kernels on identical inputs and layouts where possible. Then compare the full recurring workload with each candidate's best compatible layout under the same memory and worker limits.
3. Record hardware, compiler settings, backend versions and features, numerical libraries, worker count, domain, dtype, shape and input structure. Keep these conditions comparable and identify any differences.
4. Separate initial preparation and conversion from steady execution. Repeat measurements and report variation, sustained throughput, peak memory, [workspace costs](runtime.md#kernel-workspace) and any recurring conversions. Include all work needed to deliver the result.
5. Choose by projected time for the [recurring operation mix](runtime.md#optimization). Keep unsupported or unmeasured cases visible. The comparison makes no assumption that a single backend wins every workload.

## Running the comparison harness

Run `cargo bench --locked --bench compare -- --check` from the crate root. The default command without `--check` also selects the small correctness checks. The [case list](../../benches/support/runner.rs) has 53 cases. The [driver](../../benches/compare.rs) expands them to 174 untimed checks on little-endian hosts, including extra backend profiles. Other hosts omit the native F64 checkpoint reference. The three base backends in the table are direct Rust, ndarray and Wishbone. Each small check runs three untimed steps. The harness checks every output value after each step and stops on a mismatch. The fixtures use deterministic finite values. For separate checks of component bits across Rayon pools, run `cargo test --locked --test cpu`.

The command uses stable case identifiers for the [archived measurements](../../README.md#performance-measurements). For example, `add` exercises `componentwise_addition`, `scale` exercises `scalar_multiplication` and `contract` exercises `tensor_contraction`. Runtime events use the [mathematical method names](api/README.md#mathematical-operation-names).

| Case | One step | Small / medium / large | Backends |
| --- | --- | --- | --- |
| `add` | Update a real F32 vector in place, including a partial SIMD block | 19 / 65,539 / 1,048,579 entries | All three |
| `scale` | Scale a real vector into a fresh result matching the length of `particles` | 15 / 49,161 / 786,441 entries | All three |
| `sum` | Sum all entries of a real vector into one scalar | 19 / 65,539 / 1,048,579 entries | All three |
| `min`, `max` | Find the first minimum or maximum with repeated extrema | 19 / 65,539 / 1,048,579 entries | All three |
| `product` | Product of signed units and a reciprocal pair of powers of two | 19 / 65,539 / 1,048,579 entries | All three |
| `complexdotf32`, `complexdotf64` | Complex inner product conjugating the left vector | 19 / 65,539 / 1,048,579 entries | All three |
| `complexaddf32`, `complexaddf64` | Add a complex tensor to an existing one | 19 / 65,539 / 1,048,579 entries | All three |
| `complexmulf32`, `complexmulf64` | Multiply complex entries into a new tensor | 19 / 65,539 / 1,048,579 entries | All three |
| `complexscalef32`, `complexscalef64` | Multiply by one complex scalar into a new tensor | 19 / 65,539 / 1,048,579 entries | All three |
| `complexsumf32`, `complexsumf64` | Sum of a complex vector | 19 / 65,539 / 1,048,579 entries | All three |
| `complexproductf32`, `complexproductf64` | Product of a complex vector | 19 / 65,539 / 1,048,579 entries | All three |
| `complexnormf32`, `complexnormf64` | Euclidean norm of a complex vector | 19 / 65,539 / 1,048,579 entries | All three |
| `dot` | Real inner product with a reversed input | 19 / 65,539 / 1,048,579 entries | All three |
| `dense` | Multiply an $m$ by $m+1$ matrix by an $m+1$ by $m+3$ matrix | $m$ = 5 / 128 / 384 | All three |
| `batchf64`, `batchcomplexf32` | Multiply matching matrix pairs in a family | 5 rectangular / 32,771 three-by-three / 33 rectangular | All three |
| `densef32`, `complexf32`, `complexf64` | The dense product in real F32 or complex F32 and F64 | $m$ = 5 / 128 / 384 | All three |
| `transpose`, `adjoint` | Materialize a real F64 transpose or complex F32 conjugate transpose | $m$ × $(m+2)$ for $m$ = 5 / 129 / 1,025 | All three |
| `strided` | Same product on every second column of both source matrices | $m$ = 5 / 128 / 384 | All three |
| `norm` | Euclidean norm of one real vector | 19 / 65,539 / 1,048,579 entries | All three |
| `normalize` | Divide every component by the vector norm in a fresh result | 19 / 65,539 / 1,048,579 entries | All three |
| `batchmvf64`, `batchmvcomplexf32` | Multiply each matrix by its corresponding vector | 5 rectangular / 32,771 three-by-three / 513 rectangular | All three |
| `memberdot` | Inner product of each corresponding pair of three-component vectors | 5 / 16,387 / 262,147 members | All three |
| `cross` | Right-handed cross product of each corresponding pair of three-component vectors | 5 / 16,387 / 262,147 members | All three |
| `family` | Apply one shared 3 × 3 matrix to an indexed family of three-component vectors | 5 / 16,387 / 262,147 members | All three |
| `sparse` | Apply a cyclic two-entry-per-row operator and its transpose | 11 / 4,096 / 65,537 rows | Rust, Rust CSR, faer, cuSPARSE and Wishbone |
| `particles` | Advance positions by half the velocity, align reversed member labels and sum each coordinate | 5 / 16,387 / 262,147 particles | All three |
| `field` | Add the two shifted views, multiply by one half and assign the interior | 9 / 8,195 / 131,075 sites | All three |
| `stencil` | Average the same two neighbors in one step and keep both endpoints fixed | 9 / 8,195 / 131,075 sites | All three |
| `convolution` | Multiply the two neighbors by one half before adding and keep both endpoints fixed | 9 / 8,195 / 131,075 sites | All three |
| `map` | Reflect each entry by applying $x \mapsto 1/4-x$ | 9 / 8,195 / 131,075 sites | All three |
| `contract` | Contract an $n$ by 3 by 4 tensor with a 4 by 3 matrix over both matched axes | $n$ = 7 / 4,099 / 65,539 | Rust, ndarray, faer, cuBLAS and Wishbone |
| `convert` | Convert F64 to F32 with ties and signed zero checked bitwise | 19 / 65,539 / 1,048,579 entries | All three |
| `gather` | Select the first and third of four columns into a new tensor | 5 / 16,387 / 262,147 rows | All three |
| `axissum`, `axisproduct`, `axismin`, `axismax` | Reduce the first and third axes of a 3 by $n$ by 4 tensor | $n$ = 7 / 4,099 / 131,075 | All three |
| `mixedsum` | Sum axes 5, 3 and 1 of a 3 by 16 by 7 by $n$ by 8 tensor | $n$ = 3 / 41 / 521 | All three |
| `graph` | Query weighted incidences in the last group, preserving parallel edges and both ends of a zero-weight loop | 2 / 1,024 / 16,384 groups of three vertices | Rust and Wishbone |
| `checkpoint` | Serialize a field in memory, verify the supplied parts, restore a working owner and double its values | 13 / 8,195 / 262,147 entries | Rust on little-endian hosts and Wishbone |

The `add` and `densef32` cases use real F32. The `complexf32` and `complexf64` cases store both components at the indicated precision. An independent integer calculation checks each component of every output for these products. Cases beginning with `complex` use the component width in the case name. The adjoint and the `batchcomplexf32` and `batchmvcomplexf32` families use complex F32. The remaining cases use real F64 inputs. The `convert` case returns F32. For `norm` and `normalize`, the bounded integer fixture has an exact F64 sum of squares. The harness accepts relative error up to $32\sqrt{n}$ times F64 machine epsilon and checks zeros exactly. Rust and ndarray use the square root of a dot product on these bounded values. This shortcut can overflow or underflow on unrestricted scientific inputs. The direct `faer` profile uses the library’s scaled norm and a separate division for normalization. The Rust reference operates on plain arrays or lists. The `ndarray` reference uses the same ndarray dependency pinned in `Cargo.lock`. The harness rejects unsupported combinations. The [independent checkpoint reference](../../benches/reference/checkpoint.rs) accepts exactly the one-root dense F64 case in this table. It preserves the extent and snapshot identity in the canonical manifest and validates both SHA-256 digests. It checks the name and verifies that labels, aliases and metadata are absent. The first write produces a private result. Run `cargo test --locked --test checkpoint_reference` for [two-way compatibility](../../tests/checkpoint_reference.rs). The [supplementary campaign](benchmark-plan.md#independent-dense-checkpoint-comparison) specifies the matching controls.

### Collecting measurements

Use `--measure CASE SIZE BACKEND WORKERS STEPS SAMPLES STATS` to time one configuration per process. Select `small`, `medium` or `large`, 1 to 1,000,000 recurring steps and 3 to 101 samples. Only `add` also accepts `stream` for a memory-bandwidth check. Its two vectors of 104,857,603 F32 entries occupy about 800 MiB together. Each step reads both inputs and writes one result in place. Verification reads the complete updated vector through a shared snapshot outside the timed interval. The following commands compare the same medium product with a single worker and statistics disabled.

```sh
cargo bench --locked --bench compare -- --measure dense medium rust 1 10 7 disabled
cargo bench --locked --bench compare -- --measure dense medium ndarray 1 10 7 disabled
cargo bench --locked --bench compare -- --measure dense medium faer 1 10 7 disabled
cargo bench --locked --bench compare -- --measure dense medium cpu 1 10 7 disabled
cargo bench --locked --bench compare -- --measure dense medium wishbone 1 10 7 disabled
```

Choose `wishbone` for ordered CPU results or `cpu` for the ordinary numerical policy. With the `cuda` feature, `gpu` and `gpu-ordered` require GPU dispatch. The latter enables bitwise reproducibility and permits a fixed parallel tree for floating-point sums and inner products. `automatic` allows the runtime to choose. For GPU placement and automatic measurements the driver requests one device, at most 70% of its streaming multiprocessors and 8 GiB each of numerical RAM and VRAM. These are internal ceilings. Enforce aggregate process limits separately, including direct references. Select `cublas` for a direct norm, dot, dense, strided, contracted, batched or shared family product, including input transfers, any required packing, output allocation and full readback. This reference uses the same driver adapter and partition as Wishbone. Select `cublas-reuse` to pack once at setup and reuse unchanged inputs on the device, matching Wishbone’s input reuse for repeated products. Both profiles allocate ordinary output storage on each step. The `cublas-pinned` profile adds a reusable page-locked output buffer allocated once per sample. All three include the full synchronous readback. The contraction packs the right operand in summation order during setup for both reuse profiles. For `norm` these profiles call cuBLAS nrm2 on the bounded fixture. The runtime uses its own scaled reduction to preserve subnormal results and the precedence of infinity over NaN.

```sh
cargo bench --locked --features cuda --bench compare -- --measure strided large gpu 1 5 7 summary
cargo bench --locked --features cuda --bench compare -- --measure strided large cublas 1 5 7 disabled
```

For `contract`, the direct `faer` profile packs the right operand in summation order during setup and performs a matrix–vector product for every step.

For `axissum`, `axisproduct`, `axismin`, `axismax` and `mixedsum`, the direct `rust` reference accepts multiple workers. It distributes independent outputs over a Rayon pool. For minimum and maximum it compares adjacent pairs first and resolves ties in favor of the earlier value.

Complex entrywise addition, multiplication and scaling check each output component against an independent integer formula. Direct Rust accepts one or several workers and ndarray uses one worker.

Complex sums, products and norms use one $1+2i$ and powers of $i$. This keeps every product bounded. Integer arithmetic checks both components of sums and products and the exact squared norm. The norm must agree with the square root to within 32 machine epsilons of relative error. Direct Rust runs on one or several workers for all three operations. Direct faer supports sums and norms, and cuBLAS supports norms. The direct Rust and ndarray norms use the bounded fixture to avoid overflow.

For `complexdotf32` and `complexdotf64`, both `rust` and `faer` accept multiple workers. The first and final product must agree in both components with an independent integer sum. The direct cuBLAS profiles use its conjugating inner product.

For `batchmvf64` and `batchmvcomplexf32`, the small matrices have three rows and four columns and the large matrices have 48 rows and 49 columns. Each vector has one component per matrix column. For a square matrix per vector, use `COUNTxSIDE`. The Rust reference takes one dot product per row and the ndarray reference uses matrix–vector multiplication.

For a family of separate real F64 matrix–vector pairs, the CUDA backend can use an ordered kernel for rows of 16 through 64 terms. In ordinary mode the runtime selects this path for at least 8,192 output components and two or more rows per matrix. Those thresholds are tuning choices. Each row uses separate multiplication and addition in ascending column order. A mapped write and a retained device value must agree bit for bit. The cuBLAS profiles continue to use the library product. Charge the entire host-visible result to transfer statistics even when a kernel writes directly to a mapped page.

For `batchf64` and `batchcomplexf32`, the small inputs have shapes $3 \times 4$ and $4 \times 2$. The large inputs use $96 \times 97$ and $97 \times 99$. Use `COUNTxSIDE` such as `1024x16` for a batch of square matrices with at most 16,777,216 entries per family. Every product uses the corresponding member, including the direct strided batched cuBLAS reference. Direct Rust and faer can split members across workers. The ndarray profile uses a single worker.

For `transpose` and `adjoint`, a size of `ROWSxCOLUMNS` such as `1024x1024` selects a matrix of 1 through 16,777,216 entries. The `rust` profile accepts one or more workers. Use the `transpose` profile with one worker and disabled statistics for the direct Rust transpose library. All implementations return the complete transposed result in row-major order. The adjoint checks both components byte for byte, including the sign of an imaginary zero.

For `field`, `stencil`, `convolution` and `map`, use `rows=N` in place of the size name to set the length of the one-dimensional field, including both endpoints. For `sparse` the same syntax sets the matrix dimension (3 through 2,097,152 with an addressable logical length). For this workload the direct `rust` reference traverses coordinate entries twice. The `rust-csr` reference prepares two compressed row matrices, one for each orientation, and partitions the outputs using Rayon. The `rust-stencil` reference evaluates the two periodic differences directly with the coefficients and displacements known in advance. It uses the same worker count and appends periodic ghost cells to the immutable input during setup. The `faer` reference prepares a single compressed row matrix and uses its borrowed transpose. The `cusparse` profile calls the same CUDA adapter as Wishbone with one device operator and an unchanged vector. The `cusparse-pinned` profile allocates two page-locked output buffers once during setup. Both cuSPARSE profiles use one host worker. Select disabled statistics for all direct references. Each step produces both full host vectors. The checks cover both orientations.

For Wishbone, compare `summary` and `critical` separately with `disabled`. The driver selects `NORMAL` for `summary` and `trace`. The `critical` control selects the shipping `CRITICAL` threshold with `SUMMARY`. A successful critical-only series has no per-operation timing details. Attribute the difference to collection only after checking the [fixed-plan controls](benchmark-plan.md#b4-measure-complete-workloads-and-overhead). Vary the Rayon worker count separately to study scaling. The `cpu`, `automatic` and required GPU profiles run from the main thread with the worker ceiling installed by Wishbone. An extra outer Rayon pool can compete for a worker during a library dispatch. The ordered `wishbone` profile exercises the calling pool. Use one worker for `ndarray`. The `rust` reference accepts multiple workers for local arithmetic, selected complex and batched operations, transposition and selected-axis reductions. Check the [driver](../../benches/compare.rs) for the exact case and profile combinations. The direct parallel Rust reference runs the whole trial inside its pool. For eligible dense, strided, batched, family, sparse, contraction and vector cases, set the worker count on the direct `faer` reference. It uses the same borrowed inputs and allocates the complete output on each step. Record the CPU, available cores, build revision, `rustc -Vv`, `Cargo.lock` and compiler flags alongside each comparison. If using `RUSTFLAGS="-C target-cpu=native"`, rebuild every candidate with that setting on the same machine.

Each sample starts with fresh data. The harness records input preparation, first use and the entire recurring loop separately. Process startup, runtime and pool creation, reference generation, statistics queries and independent output verification fall outside those intervals. Validation required by the operation itself stays inside the step. The loop includes per-step outputs and intermediate allocations. It releases intermediate results and retains the last output for checking. A failed first or last check prevents publication of the timing record.

The JSON record includes raw per-sample nanoseconds, the minimum, median and maximum recurring duration, steps per second based on the median, shape, dtype, build features and worker count. With `summary`, each sample includes counts of calls, parallel dispatches, SIMD use, layout changes and cumulative bytes reserved during recurring work. The field `elapsed_by_operation_ns` sums the inclusive time for each recorded operation name over all owners. Times can overlap for nested calls, and work outside an instrumented operation contributes only to the elapsed time for the full step. The Wishbone peak includes tracked numerical allocations during setup and validation across the process. Measure whole-process memory separately for comparisons.

These are application-level comparisons. For example, the direct particle reference knows the reversal in advance and can combine the update and summation. Wishbone resolves the member correspondence through its public API. Isolating dispatch overhead will require running the same kernel with a fixed plan. These checks alone cannot choose an adaptive layout or establish a release speed target.

### Comparing with NumPy and OpenBLAS

For a separate CPU comparison, use a Python environment with NumPy linked to OpenBLAS and with `threadpoolctl` installed. Run one configuration per process. For instance, compare a complex F32 matrix product with eight workers, 31 recurring steps and 11 samples.

```sh
python3 benches/compare_openblas.py complexf32 large 8 31 11
```

The script accepts `dense`, `densef32`, `complexf32` and `complexf64` and the standard three sizes. It checks the configured OpenBLAS worker limit and the complete first and last results for every sample. It times NumPy matrix multiplication with a new output at every step. Input construction, the first product and verification stay outside the recurring measurement. This measures the complete NumPy call including allocation and Python dispatch. The library can use fewer workers than its limit.

### Repeating a workload comparison

Build the optimized benchmark with `cargo bench --locked --features cuda --bench compare --no-run`. Run the following command with the executable path printed by Cargo and a new output file. This comparison requires a working GPU and the CUDA libraries. Enforce whole-process CPU and memory limits on the parent process and its children.

```sh
python3 benches/campaign.py "$COMPARE" target/workloads.jsonl --workers 12
```

The script runs the small correctness checks, then measures each configuration in a fresh process. It includes both contiguous and strided dense products, required CPU and GPU placement with collection disabled and enabled, automatic placement and matching direct references where available. Processor selection alone cannot measure [fixed-plan overhead](benchmark-plan.md#b4-measure-complete-workloads-and-overhead). Graph queries and checkpoints use the host. Use `--cases field stencil convolution map sum` to repeat the [local operations comparison](../measurements/179cbca/README.md) or `--samples 15` to change the repetition count. The file stores the argument list and all samples for each completed configuration. A failure stops the comparison and preserves earlier records.

## Representative workloads

Exercise all seven families at small, medium and large sizes. Designate the representative sustained cases before collecting results. Report each case separately under the [release criteria](release.md).

| Family | What to check |
| --- | --- |
| Dense linear algebra | Matrix multiplication on contiguous and strided inputs, throughput, workspace scaling and packing traffic |
| Sparse linear algebra | Repeated products in both orientations without dense expansion or recurring transposes of the entire operator |
| Particle dynamics | Position updates alternating with coordinate reductions, stable storage from different initial layouts and [shared and per-particle rotations](api/workloads.md#rotating-particle-velocities) across worker counts and uneven partitions |
| Field evolution | Stencil updates, boundary handling, repeated neighbor access and temporary storage |
| Graph computation | Traversal and incidence operations preserving isolated vertices, parallel edges and zero-weight edges |
| Tensor contraction | Contractions over multiple indices, index alignment across different orders and execution cost |
| Simulation checkpointing | [In-memory serialization](serialization.md), verification, payload copies, time to reconstruct and first computation after reconstruction |

For the working block check, hold block sizes and worker count fixed and increase operand sizes beyond a single block. Compare the measured peak packing workspace with the declared bound. Count the caller's result separately. Check that repeated calls neither replace the source storage nor stage a complete alternate copy.

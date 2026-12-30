# Numerical backends and benchmarking

Wishbone decides what an operation means, which layouts satisfy its requirements and where the result belongs. A numerical backend executes the operation on compatible data. Backend choices must preserve [index identities](indexing.md), [arithmetic semantics](tensor-arithmetic.md), the requested write targets, ownership and the requested numerical precision.

The [public API](api/README.md#where-a-result-goes) gives New and Self the same sequence of calls. Backend interfaces and execution paths can differ freely within the observable contract. Choose kernels, buffer reuse and execution strategy by correctness, resource limits and measured performance. Public symmetry alone never requires matching routines, an extra copy or a backend call at `finish()`.

Check the [mathematical properties](objects.md#matrix-properties) and the data access a kernel needs separately. A kernel that uses symmetry can read a full buffer if it supports that arrangement. It cannot assume symmetry from [a packed triangle](storage.md#reconstructing-omitted-entries). When an edit breaks symmetry, [stop using that shortcut](runtime.md#stable-execution) even if the physical layout stays the same.

## Candidates

| Candidate | Scope of the comparison |
| --- | --- |
| Custom Rust | Operate directly on Wishbone storage with specialized kernels. |
| ndarray | Use borrowed views for compatible inputs and destinations. Record which workloads the backend can execute under the contract. |
| Hybrid | Select among eligible kernels for each operation and layout. Include selection and dispatch costs. |

An adapter can describe a compatible buffer with its shape and strides through [ArrayView](https://docs.rs/ndarray/latest/ndarray/type.ArrayView.html#method.from_shape) or [ArrayViewMut](https://docs.rs/ndarray/latest/ndarray/type.ArrayViewMut.html#method.from_shape). Check the actual execution path as well. For example, [ndarray matrix multiplication](https://docs.rs/ndarray/latest/ndarray/linalg/fn.general_mat_mul.html) can use different routines according to its features and the input layout. The [matrixmultiply implementation](https://docs.rs/matrixmultiply/latest/src/matrixmultiply/gemm.rs.html) packs panels of the operands.

Apply the same [working block rules](storage.md#working-blocks) to every backend. A candidate that requires a fresh, complete layout conversion on every call is ineligible for that workload. Report unsupported combinations explicitly.

## Comparison plan

1. Verify results against a reference before comparing speed. Use the required numerical and reproducibility rules for each workload. Reject implicit changes to domain or dtype and mismatched indices.
2. Compare kernels on identical inputs and layouts where possible. Then compare the full recurring workload with each candidate's best compatible layout under the same memory and worker limits.
3. Record hardware, compiler settings, backend versions and features, numerical libraries, worker count, domain, dtype, shape and input structure. Keep these conditions comparable and identify any differences.
4. Separate initial preparation and conversion from steady execution. Repeat measurements and report variation, sustained throughput, peak memory, [workspace costs](runtime.md#kernel-workspace) and any recurring conversions. Include all work needed to deliver the result.
5. Choose by projected time for the [recurring operation mix](runtime.md#optimization). Keep unsupported or unmeasured cases visible. The comparison makes no assumption that a single backend wins every workload.

## Representative workloads

Exercise all seven families at small, medium and large sizes. Designate the representative sustained cases before collecting results. Report each case separately under the [release criteria](release.md).

| Family | What to check |
| --- | --- |
| Dense linear algebra | Matrix multiplication on contiguous and strided inputs, throughput, workspace scaling and packing traffic |
| Sparse linear algebra | Repeated products in both orientations without dense expansion or recurring transposes of the entire operator |
| Particle dynamics | Position updates alternating with coordinate reductions, stable storage from different initial layouts and correct particle identities |
| Field evolution | Stencil updates, boundary handling, repeated neighbor access and temporary storage |
| Graph computation | Traversal and incidence operations preserving isolated vertices, parallel edges and zero-weight edges |
| Tensor contraction | Contractions over multiple indices, index alignment across different orders and execution cost |
| Simulation checkpointing | Simulation pause, integrity verification, bytes copied and restart time under the [serialization contract](serialization.md) |

For the working block check, hold block sizes and worker count fixed and increase operand sizes beyond a single block. Compare the measured peak packing workspace with the declared bound. Count the caller's result separately. Check that repeated calls neither replace the source storage nor stage a complete alternate copy.

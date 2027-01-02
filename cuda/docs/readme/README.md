# Maintaining the CUDA backend

[Backend overview](../../README.md) · [Kernel contract](../../../docs/contracts/backends.md#kernels-module-contract) · [Verification procedure](../../../benches/README.md)

## Trace a request

Start with a concrete operation and record its format, shape, ordering and numerical policy. Follow it from the [Wishbone adapter](../../../src/accelerator/cuda.rs) into the [engine](../../src/context.rs) and back through the error or result path.

1. **Eligibility.** Keep placement decisions in Wishbone. An explicit GPU request must report an unsupported combination. When changing automatic selection, compare complete operations including transfers and workspace. A similar shape can inform a cost estimate without proving that an input is resident.
2. **Validation.** For operations described by a [`Plan`](../../src/plan.rs), check the component format, operation, dimension products and actual buffer sizes before submitting work. Preserve the meaning of `rows`, `inner`, `cols` and `batches` for that operation. Respect the plan’s permission for library algorithms and reduction grouping.
3. **Execution.** Bind the owning context for driver work. Document why pointers, stream ordering and handle lifetimes are valid through completion. Include temporary library workspace in the capacity check. Follow the [Fourier plan](../../src/context/fourier.rs) for an example of resource destruction under the owning context.
4. **Results.** Preserve the first failing coordinate. For arithmetic failures the adapter translates device offsets to one-based positions. A product failure also carries the term within that output. Check the mapping for batched, permuted and selected inputs. Keep upload and download counts consistent with the bytes actually transferred.

## Review memory reuse

The [input identity](../../src/lib.rs) combines a generation token with a region. The [cache](../../src/context/cache.rs) checks the live generation and region when matching data. The same address can hold a different generation later. A scratch write must be disjoint from every interval still borrowed by the launch.

Test unchanged input, a changed generation with the same shape, a different region of the same generation and a dropped owner. For a [download](../../src/context/download.rs), check the destination capacity, initialization and exclusive borrow through completion. Cover partially initialized state and errors during cleanup.

For a cuBLAS matrix or vector product, the [pinned destination](../../src/context/download/pinned.rs) can accept a copy on the producing stream when the allocating context matches. Keep the device interval and exclusive host borrow live until the stream drains, including after a submission error. Publish the initialized length only after synchronization succeeds. The ordered F64 matrix–vector kernel uses the fourth argument for an optional mapped host address. It writes the device result on every launch. Only an empty page from the active context can receive the second write. A page without mapping support uses a queued copy, and a page from a different context uses ordinary readback. Scalar results retain mapped or synchronous readback. The [driver checks](../../../tests/cuda_driver.rs) recycle a page across changing products and verify each generation.

## Check a patch

From the repository root, run the focused checks first.

```sh
cargo test --locked -p wishbone-cuda --lib
cargo clippy --locked -p wishbone-cuda --all-targets -- -D warnings
cargo check --locked -p wishbone --features cuda
```

The first command skips ignored hardware probes. For a device change, compare numerical results, errors and resource accounting with the matching host reference on a supported device. Follow the [hardware verification procedure](../../../benches/README.md) for the GPU checks. The [measurement procedure](../../../benches/README.md#measure-a-workload) separates warm-up, transfer costs and repeated execution.

If capability changes, update the [execution contract](../../../docs/contracts/api/runtime.md#cuda-execution) and [Wishbone operation coverage](../../../docs/readme/cuda/operations.md) together. Keep the [dependency pin and package checks](../../../docs/contracts/release.md#packaging-the-current-workspace) aligned before releasing.

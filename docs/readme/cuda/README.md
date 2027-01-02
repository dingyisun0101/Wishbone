# CUDA in Wishbone

[Wishbone](../../../README.md) · [All user memos](../README.md) · [Runtime API](../../catalog/runtime.md)

Enable the `cuda` feature on `wishbone` or `wishbone-physics`. Keep the same equations, indices, domain and dtype. Choose where to execute each operation through the shared Wishbone runtime. Cargo selects the matching backend.

## Start with your calculation

| Question | Guide |
| --- | --- |
| Can this process use the GPU? | [Enable CUDA and verify a calculation](setup.md) |
| Will this operation run at my chosen precision? | [Operations and precision](operations.md) |
| Can I reuse the input between steps? | [Device memory and transfers](memory.md) |
| Can the host loop continue during GPU work? | [Prepare a formula and collect selected outputs](realtime.md) |
| Will the whole calculation run faster? | [Measure first use and repeated work](performance.md) |
| Why did placement fail or stay on CPU? | [Diagnose a run](diagnostics.md) |

## Choose a processor

Use `AUTOMATIC` when the runtime may choose among eligible implementations within your budget. Use `execute_on(GPU)` when the processor is part of the experiment. Wishbone reports an error if the requested device, kernel or resources are unavailable. The requirement applies to subsequent operations in that chain until you change it.

The [mixed example](../../../examples/mixed.rs) rotates a family of vectors on the GPU, then uses `execute_on(CPU)` for a scalar multiplication. Changing processors preserves the result destination. A new chain starts from the runtime policy.

## Compare like with like

Use [index identities](../indices.md) to compare the same modes, sites or particles on both processors. Specify the pairing the calculation requires. A different order can require a gather, so use the actual field ordering when timing a step.

For a sum of 1,048,579 unchanged F64 values in the [0.0.5 measurements](performance.md#reusing-an-input), the CPU finished the first step sooner. Repeated steps took 14.82 µs on the GPU and 24.01 µs on the CPU. The GPU reused the input and returned just one scalar each time.

[Placement and limits](../../contracts/api/runtime.md#placement-and-limits) · [CUDA execution contract](../../contracts/api/runtime.md#cuda-execution)

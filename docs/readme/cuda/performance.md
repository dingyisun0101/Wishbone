# Measuring GPU performance

[CUDA in Wishbone](README.md) · [All user memos](../README.md)

## Reusing an input

The 0.0.5 sum benchmark used the same 1,048,579 real F64 entries for 101 calls after the first step. Each repeated GPU call uploaded zero bytes and returned one eight-byte scalar to the host. The measurements below are medians with full operation summaries enabled. Runtime initialization is separate.

| Placement | First step | Recurring step |
| --- | ---: | ---: |
| Fixed CPU, 12 workers on an Intel Core i9-13900KF | 76.33 µs | 24.01 µs |
| Required GPU, NVIDIA RTX 4090 with a 70% unit limit | 752.07 µs | 14.82 µs |

The first upload costs time. If the input changes every step, include each new upload. For a large output, include the full download too. The [measured profiles](https://github.com/dingyisun0101/Wishbone/blob/main/docs/measurements/0d74ea6/report/profiles.csv) record the first step, runtime initialization, cold first use and recurring cost separately. See the `sum` rows for `large` with `summary` collection.

## Reading a product on the host

For a matrix or vector result in pinned host memory, Wishbone can queue the transfer immediately after the cuBLAS operation. The call waits for both to finish. A later read sees the complete result. This saves a separate host wait while the same number of bytes still has to cross the bus.

When each real F64 matrix in a family acts on its own vector, Wishbone can assign a GPU thread to each row. The thread evaluates the terms in column order. On devices that support mapped host memory, it can write the result to a host page and retain the same value on the GPU for the next operation. Otherwise Wishbone copies the completed result. Both paths wait for the stream before exposing the answer.

A dot product returns one scalar. On supported devices, cuBLAS can write directly into mapped host memory. If no mapping is available, the runtime uses a synchronous readback. Measure this path separately from a full matrix transfer.

## Time the actual workload

Suppose the same matrix acts on a long sequence of changing vectors. A loop that reuses both inputs measures a different transfer pattern. Change the operands that change in the study.

1. Validate a complete step against the CPU implementation. Check the processor recorded for each operation during a short diagnostic run.
2. Separate initialization, compilation, plan creation and the first upload from repeated updates. Report both startup and recurring time.
3. Time equal work under required CPU, required GPU where supported, then automatic placement. Include downloads, observations and any required host stage. Use the production logging threshold.
4. Repeat with several batch sizes. Report median time and variability, dtype, hardware, resource limits and which operands stayed fixed.

For a chain, include the force evaluation and observation cadence. A fast stencil may occupy little of the interval between saved observations. Report throughput in sites advanced per second alongside elapsed time.

[Benchmark procedure](../../../benches/README.md#measure-a-workload) · [Reading transfers](memory.md) · [Wishbone measurement guide](../performance.md)

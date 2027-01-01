# Measuring GPU performance

[Wishbone CUDA](../../README.md) · [All memos](README.md)

Suppose the same matrix acts on a long sequence of changing vectors. A loop that reuses both inputs measures a different transfer pattern. Change the operands that change in the study.

1. Validate a complete step against the CPU implementation. Check the processor recorded for each operation during a short diagnostic run.
2. Separate initialization, compilation, plan creation and the first upload from repeated updates. Report both startup and recurring time.
3. Time equal work under required CPU, required GPU where supported, then automatic placement. Include downloads, observations and any required host stage. Use the production logging threshold.
4. Repeat with several batch sizes. Report median time and variability, dtype, hardware, resource limits and which operands stayed fixed.

For a chain, include the force evaluation and observation cadence. A fast stencil may occupy little of the interval between saved observations. Report throughput in sites advanced per second alongside elapsed time.

[Reading transfers](memory.md) · [Wishbone measurement guide](../../../docs/readme/performance.md)

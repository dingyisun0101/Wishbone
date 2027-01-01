# Measuring a scientific workload

[Wishbone](../../README.md) · [All memos](README.md)

How long does it take to advance the ensemble by one accepted step? Decide first whether the next consumer needs a full field on the host, a scalar observable or another device calculation. Compare implementations that return the same result to the same place.

## A timing worksheet

| Phase | Include | Report |
| --- | --- | --- |
| Setup | Runtime startup, allocation, initial conversion, plan construction | Once per workload |
| First use | First completed operation and any kernel compilation | Separately |
| Repeated steps | All required reads, writes, transfers, reductions and recurring conversions | Time per completed step and variation across runs |
| Restart | Capture, transfer, restore and the first resumed step | Separately at the actual checkpoint frequency |

If initialization costs an extra 40 ms and saves 2 µs per step, the savings equal the extra cost after 20,000 steps. Count a layout change on every step as a recurring cost. If a plan saves no recurring time, more repetitions cannot pay back extra setup.

## Diagnose before rewriting

1. Compare the [particle example](../../examples/particles.rs) with the same model at the intended working size. Confirm the coordinates by particle identity.
2. Enable `NORMAL` logging for a short interval. Inspect operations, bytes moved, layout changes and the selected processor.
3. Investigate repeated transfers or conversions. Time again using your production logging policy and a fixed CPU, GPU and memory budget.

In the 0.0.2 study, automatic field updates took 10.54 µs per step versus 13.33 µs for a 12-worker Rust reference. In a separate ordered-ring workload, a 12-worker Wishbone composition took 122.11 µs versus 10.83 µs for a direct loop. The equivalent output and measured operating conditions matter when choosing a library for a specific calculation.

[Runtime diagnostics](runtime.md) · [Execution choices](execution.md) · [Measuring GPU performance](cuda/performance.md) · [Benchmark procedure](../../benches/README.md)

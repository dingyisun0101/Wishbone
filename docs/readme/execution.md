# Where does my calculation run?

[Wishbone](../../README.md) · [All memos](README.md)

Three choices determine where an update can run. Cargo builds the available backends. Runtime setup admits devices and establishes limits. An operation can request a specific placement.

| Intent | Choice |
| --- | --- |
| Let Wishbone select an eligible implementation | `AUTOMATIC` |
| Keep a calculation on the host | `CPU` |
| Require an admitted NVIDIA device | `GPU` |
| Require a particular admitted device | `Execution::device(handle)` |

An explicit requirement that cannot be satisfied returns an error. Automatic placement can keep work on the CPU even in a CUDA build.

In [real-time mode](runtime.md#when-the-application-supplies-the-clock), `AUTOMATIC` and `CPU` both select the calling CPU thread for every prepared step. With both `cuda` and `realtime`, request `GPU` or `Execution::device(handle)` before preparation to [keep a field on the device](cuda/realtime.md). Placement stays fixed for the lifetime of the calculation.

```mermaid
flowchart TD
    S{"Prepared real-time step?"}
    S -->|Yes| P{"Explicit device request?"}
    P -->|No| H["Run on the calling CPU thread"]
    P -->|Yes| G{"Eligible kernel and admitted device?"}
    S -->|No| C{"Placement for this operation"}
    C -->|CPU| W["Use the CPU budget"]
    C -->|GPU or a device| G
    C -->|Automatic| A["Compare eligible paths including transfer cost"]
    A --> W
    A --> D["Run on the device"]
    G -->|Yes| D
    G -->|No| E["Return a placement error"]
```

For NVIDIA devices, [enable the `cuda` feature and verify placement](cuda/setup.md). Check [operation coverage](cuda/operations.md) for the required domain, dtype and shape. A device requirement stays in effect until the chain changes placement or ends.

## Follow the data across a boundary

The [mixed example](../../examples/mixed.rs) rotates a family of vectors on the GPU and multiplies the result by a scalar on the CPU. It repeats the operation and reports bytes transferred for each step. Compare the two passes. Reusing unchanged inputs can avoid another upload, while the host calculation can still require a download.

For a large ensemble, time the complete update including any results that the host must read. A kernel-only comparison misses those transfers. When a small part must run on the host, check whether you can return a reduced observable instead of every particle.

## Separate planning from execution

Choose a CPU budget before measuring a crossover point. If you change the budget, batch shape or precision, check the decision again. A scheduler can grant different tasks different capacities. A placement request stays within its task's allocation.

[Execution contract](../contracts/api/runtime.md#placement-and-limits) · [Runtime API](../catalog/runtime.md) · [Measuring a workload](performance.md)

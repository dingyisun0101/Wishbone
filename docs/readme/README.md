# Wishbone user memos

[Wishbone](../../README.md) · [API catalog](../catalog/README.md) · [Contracts](../contracts/api/README.md) · [Visual guide](../README.md)

Start with the [two-particle example](../../README.md#quick-start). These memos follow the same data from the first calculation through a restart. Each memo can also answer a single design question.

## Model the data

1. [Thinking in mathematical objects](data-facing.md) — What information belongs in the data?
2. [Why Wishbone asks where the result goes](result-in.md) — What survives a calculation, a conversion or an error?
3. [Domain and dtype](dtype.md) — When does precision change?
4. [What is an index?](indices.md) — How do I align measurements, preserve signed mode numbers and translate between coordinate systems?
5. [Choosing an object](objects.md) — Which dimensions belong to a member, and which identify the population?

## Run the calculation

6. [Layout and compression](layout.md) — What changes when a filled field receives its first edit?
7. [CPU, GPU and mixed execution](execution.md) — Where will each operation run?
8. [The shared runtime](runtime.md) — Who owns resource limits and diagnostics?

### Real-time mode

Start with the [live signal filter](../../README.md#smooth-a-live-signal). The [runtime guide](runtime.md#when-the-application-supplies-the-clock) explains what to prepare before the first reading, how to handle a busy CPU and when an update takes effect. For a large field with a few probes, see [prepared CUDA steps](cuda/realtime.md).

### NVIDIA acceleration

Use the [CUDA guide](cuda/README.md) for both Wishbone and Wishbone Physics. Start with [setup and a verified GPU operation](cuda/setup.md). Check [operations and precision](cuda/operations.md), [memory and transfers](cuda/memory.md), [timings](cuda/performance.md) or [diagnostics](cuda/diagnostics.md) as needed.

## Repeat and diagnose

9. [Reproducible randomness](randomness.md) — Which inputs identify a draw?
10. [Snapshots and restart](snapshots.md) — What must travel together?
11. [Understanding failures](errors.md) — What can I safely retry?
12. [Measuring a workload](performance.md) — Which costs repeat at every step?

## Choosing imports

Begin with `use wishbone::prelude::*;`. Start the runtime once for managed work. Scalar inputs and index definitions can come first. Libraries can use the existing runtime. Write `wishbone::Result<T>` if another `Result` is already in scope.

The prelude includes `parallel` and `random` as modules. For a graph calculation, add `use wishbone::graph;` and qualify subject names when different disciplines share a term. Name specialist options explicitly, such as `use wishbone::graph::projection::{LoopCount, Projection};`. An import makes names available. The Cargo feature determines which backends are built, and runtime policy determines which can execute a call.

[Import rules](../contracts/api/imports.md) · [Name index](../catalog/names.md) · [Instructions for AI assistants](../../README.md#using-wishbone-with-an-ai-assistant)

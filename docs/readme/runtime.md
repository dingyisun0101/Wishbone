# Who owns the runtime?

[Wishbone](../../README.md) · [All memos](README.md)

One standalone application starts one runtime before creating numerical values. A library uses the existing runtime, retrieving a handle with `Runtime::current()?` if needed. Starting a second runtime in the same process reports `AlreadyInitialized`.

## Observe one interval

Default logging collects critical events only. For a short investigation, enable `NORMAL` before taking the first statistics snapshot. This example updates the third component of a vector and inspects the interval containing the update.

```rust
use wishbone::{prelude::*, runtime::*, Result};

fn main() -> Result<()> {
    let runtime = Runtime::DEFAULT.log_from(NORMAL).collect(TRACE).start()?;
    let mut v = Vector::<Real, F64>::new(Axis::new(3, None, None)?, Fill(scalar!(Real, F64, 0.)?))?;
    let start = runtime.statistics();
    v.write_component(Flat(3), scalar!(Real, F64, 4.)?)?;
    let interval = runtime.statistics().since(&start)?;
    for (_, operation, dtype, record) in interval.operations() {
        println!("{operation} on {dtype} used {} layout changes", record.layout_changes);
    }
    Ok(())
}
```

`SUMMARY` aggregates operations. `TRACE` also retains a bounded event history. Use `IMPORTANT` to diagnose changes in layout, memory waits, trials and emulation. Lowering the threshold later cannot reconstruct events that were filtered out. Compare times under the logging policy used in production.

## Set the budget at the boundary

Use `limit(CPU, threads(4))` to cap workers and `limit(RAM, gib(2))` for numerical memory. Leave headroom for application allocations, external libraries and the rest of the process. A numerical budget alone cannot enforce a whole-process memory ceiling.

A scheduler can instead call `start_managed` once and grant a scope to each task. Enter the scope on a worker before calling numerical methods. A retained numerical owner can keep its grant alive after a task returns. Check outstanding owners before retrying a denied grant.

[Runtime setup](../contracts/api/runtime.md) · [Managed workloads](../contracts/immediate.md#hosts) · [Measuring a workload](performance.md)

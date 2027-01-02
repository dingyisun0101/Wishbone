# Sample a field while the GPU advances it

[CUDA in Wishbone](README.md) · [Prepared execution contract](../../contracts/api/realtime.md) · [API catalog](../../catalog/realtime.md)

A field may have millions of components while the host needs only a few values at each step. Keep the field on one GPU, replace the boundary input and read the positions that represent your probes. The host decides when to submit the next step.

For [prepared CUDA execution](../../../README.md#real-time-mode), enable `cuda` and `realtime` on `wishbone` 0.0.6 and [verify the device setup](setup.md). This example averages the two neighbors of each interior point. An input of 2 at the left boundary gives a reading of 1 at the first interior point.

```rust
use wishbone::{discrete::Boundary, prelude::*, realtime::*, runtime::*};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(128))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(mib(128)))
        .start()?;
    let zero = scalar!(Real, F64, 0.0);
    let half = scalar!(Real, F64, 0.5);
    let mut field = Tensor::new([Axis::new(65_536, None)], Fill(zero))?;
    let probe = Canonical([2]);
    let mut step = (&mut field)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .stencil([Boundary::PRESERVE], |x| {
            x.offset([-1]).scalar_addition(x.offset([1])).scalar_multiplication(&half)
        })?
        .observe_components([probe])?;

    step.write_component(Canonical([1]), scalar!(Real, F64, 2.0))?;
    step.submit()?;
    while step.try_complete()? == Pending {
        // An event loop can return to its other work between checks.
        std::thread::yield_now();
    }
    assert_eq!(step.read_component(probe)?, scalar!(Real, F64, 1.0));
    step.finish()?;
    assert_eq!(field.read_component(probe)?, scalar!(Real, F64, 1.0));
    Ok(())
}
```

## Choose how much to transfer

- **Full field**. Omit `observe_components`. After each successful completion the full field is available on the host. Collect the last result before calling `finish()`. Dropping a pending result discards it.
- **Selected positions**. Pass distinct one-based positions. You can write anywhere, including at positions outside the selection. Only selected values are readable between steps. Adjacent positions share a transfer. Use `observe_components([])` if you need only the success or error status.
- **Final result**. With a selection, call `finish()?` outside the loop. It waits for any outstanding step, downloads the full field and publishes it, including subsequent input writes. Dropping the session or failing to finish leaves a borrowed tensor as it was when observation began.

## Measure the time to a usable result

In the [0.0.6 latency study](../../measurements/9fb2444/README.md#prepared-cuda-latency), reading selected probes reduced the median of the three p50 times from 88.60 µs to 16.84 µs without the competing workload. Under contention the same selection took 190.46 µs. Time from submission to a usable result includes waiting for other work.

![Full-field and selected-probe latency. The longest step with competing GPU work was 769.7 µs.](../../figures/cuda-latency.svg)

The three marks summarize different statistics from the [step measurements](../../measurements/9fb2444/latency.csv). Each mode ran three trials. The plot shows the median p50, the largest p99 and the largest single observation across those trials.

## Keep the host responsive

Use `execute()` when the caller can wait. For asynchronous operation, submit one step and check once whenever the host has time. `Pending` leaves the request outstanding. `Complete` makes the result available once. A second submission returns `Busy`. If collecting a result returns `Busy`, the worker lacked CPU capacity and you may resubmit. Correct arithmetic errors before retrying. Retire a calculation after `Device`. Keep the fixed-size `StepError` in time-sensitive code and format or box it elsewhere.

```mermaid
flowchart TD
    R["Ready"] --> S["Submit one step"]
    S --> P["Poll try_complete"]
    P -->|Pending| W["Continue other host work"]
    W --> P
    P -->|Complete| C{"Step outcome"}
    C -->|Success| V["Read selected components"]
    V --> R
    C -->|Busy| R
    C -->|Arithmetic error| F["Correct the input before retrying"]
    F --> R
    C -->|Device failure| X["Retire this calculation"]
```

Preparation allocates device and host buffers, loads the kernel, warms the stream and starts one worker. The worker performs CUDA calls and waits for device completion. Even a dedicated stream can wait behind other work. Measure the full interval from input to usable result under realistic contention. See the [latency benchmark](../../../benches/README.md#prepared-cuda-latency). Wishbone provides no hard deadline or automatic cancellation.

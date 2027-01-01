# Enable CUDA and verify placement

[CUDA in Wishbone](README.md) · [All user memos](../README.md)

## Enable the feature

For a numerical application, use the [Wishbone installation command with `--features cuda`](../../../README.md#enable-nvidia-acceleration). For a physics application, use the same flag on [Wishbone Physics](../../../physics/README.md). Its feature forwards to `wishbone/cuda`. Both routes give the application one shared runtime. Use `cargo tree -e features` to check the selected features.

## Check the execution environment

1. Check that the process can see a compatible NVIDIA device and driver. A build can succeed without a visible GPU.
2. Make CUDA libraries and their dependencies discoverable to the process loader. NVRTC compiles kernels. Dense and sparse products can require cuBLAS and cuSPARSE. Full complex Fourier transforms require cuFFT. Check inside the job or container that will run the experiment.
3. Choose a device count, a limit on streaming multiprocessors and a separate [memory budget](memory.md). Start the runtime once. Inspect `runtime.gpu_usage()?` for the admitted devices and effective limits.

## Verify placement

Run this as a standalone `src/main.rs` with `cargo run`. If the only dependency is `wishbone-physics`, put `use wishbone_physics::wishbone;` before the imports. This example requests one GPU, limits its usable units to 70% and budgets 1 GiB of numerical memory on the device. The trace records the processor that completed the multiplication.

```rust
use wishbone::{prelude::*, runtime::*, Result};

fn main() -> Result<()> {
    let runtime = Runtime::DEFAULT
        .execute_on(AUTOMATIC)
        .limit(CPU, threads(4))
        .limit(RAM, gib(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(1)))
        .log_from(NORMAL)
        .collect(TRACE)
        .start()?;
    let two = scalar!(Real, F64, 2.0);
    let axis = Axis::new(4096, None);
    let x = Tensor::new([axis], Values(vec![two; 4096]))?;
    let before = runtime.statistics();
    let y = (&x).result_in(NEW_OBJ).execute_on(GPU)
        .scalar_multiplication(&two)?.finish();
    let step = runtime.statistics().since(&before)?;
    assert!(step.events().any(|e| e.operation == "scalar_multiplication" && e.device.is_some()));
    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, F64, 4.0));
    Ok(())
}
```

The assertions check the recorded execution device and the result. A successful multiplication establishes that this path works. Test the specific operation you plan to use as well, since it may need a different library or more workspace. Return to the default critical logging threshold before production timing.

From a workspace checkout, run `cargo run --locked --features cuda --example mixed` to follow two consecutive passes across processors.

[Operations and precision](operations.md) · [Placement policy](../../contracts/api/runtime.md#placement-and-limits) · [Troubleshooting](diagnostics.md)

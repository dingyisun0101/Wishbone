# Wishbone CUDA

**NVIDIA acceleration for Wishbone calculations.**

Wishbone CUDA supplies device kernels and library calls for the [Wishbone runtime](../README.md). Use the public numerical or physics API. Cargo selects the matching backend when you enable the `cuda` feature.

## Enable CUDA

Choose the dependency that owns your calculation.

```sh
cargo add wishbone@=0.0.3 --features cuda
```

For a physics application, use the model layer.

```sh
cargo add wishbone-physics@=0.0.2 --features cuda
```

Device execution needs a compatible NVIDIA driver and loadable CUDA libraries. Check [installation](docs/readme/setup.md) before requesting a device. The backend interface is internal to the matching release.

## Verify placement

With the numerical dependency above, paste this into `src/main.rs` and run `cargo run`. It requires one GPU for a single multiplication and checks the result and the execution record. The diagnostic settings include ordinary successful operations.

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
    let two = scalar!(Real, F64, 2.0)?;
    let axis = Axis::new(4096, None, None)?;
    let x = Tensor::new([axis], Values(vec![two; 4096]))?;
    let before = runtime.statistics();
    let y = (&x).result_in(NEW_OBJ).execute_on(GPU)
        .scalar_multiplication(&two)?.finish();
    let step = runtime.statistics().since(&before)?;
    assert!(step.events().any(|e| e.operation == "scalar_multiplication" && e.device.is_some()));
    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, F64, 4.0)?);
    Ok(())
}
```

Use `AUTOMATIC` for a workload that can run on either processor. An explicit GPU request reports an error when no eligible device or kernel is available. The [mixed example](../examples/mixed.rs) follows a GPU rotation with a CPU multiplication and reports transfers on two successive passes.

## What to measure

Compare complete steps with identical inputs and precision. Include the cost of moving results back to the host. See the [backend guides](docs/readme/README.md) for [operation coverage](docs/readme/operations.md), [memory and transfers](docs/readme/memory.md), [timing](docs/readme/performance.md) and [diagnostics](docs/readme/diagnostics.md). See also the [third-party notices](THIRD_PARTY.md).

## Using Wishbone with an AI assistant

> Before implementing anything, read the matching [Wishbone catalog](../docs/catalog/README.md) and check the relevant signatures and [placement rules](../docs/contracts/api/runtime.md). Compose every mathematical operation through Wishbone's public API. Report missing primitives before implementing that part.

## License and stability

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](../LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

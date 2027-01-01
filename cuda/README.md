# Wishbone CUDA

**NVIDIA acceleration through the same mathematical API.**

Wishbone CUDA brings NVIDIA acceleration to [Wishbone](../README.md) and [Wishbone Physics](../physics/README.md). A tensor contraction, a complex inner product and a Fourier transform each keep their mathematical name and conventions across processors. The runtime can weigh computation against transfer costs and reuse unchanged data on the GPU.

**Explicit over implicit.** The mathematics specifies what to compute. The execution policy specifies where it may run. You can compare CPU and GPU implementations while holding the domain, precision, index pairing and result destination fixed. When you require a GPU, an unsupported operation reports an error.

**Measured with repeated inputs.** In the [0.0.2 study](#performance-measurements), a repeated sum of 1,048,579 F64 values took **14.73 µs** on an RTX 4090, including the result transfer, versus **23.99 µs** on 12 CPU workers. The CPU was faster on the first call.

[Backend guides](docs/readme/README.md) · [Supported operations](docs/readme/operations.md) · [Enable CUDA](#enable-cuda) · [Verify placement](#verify-placement)

## Choosing a processor

Use `AUTOMATIC` to let the runtime choose among eligible implementations within your budget. Use `execute_on(GPU)` when the processor is part of the experiment. The requirement applies to subsequent operations in the chain until you change it.

A later `execute_on(CPU)` changes placement for the next operation while keeping the same result destination. The [mixed example](../examples/mixed.rs) does this for a GPU rotation followed by a CPU multiplication. It reports transfers on two successive passes so you can see what the runtime reused.

Check [operation coverage](docs/readme/operations.md) and [device memory](docs/readme/memory.md) before committing to a placement. Use the [timing guide](docs/readme/performance.md) and [diagnostics](docs/readme/diagnostics.md) to investigate a workload.

## Keep the same indices across processors

[Wishbone indices](../docs/readme/indices.md) identify the same modes, sites or particles whichever processor runs an operation. You can compare a CPU result and a GPU result by the same physical labels even when the underlying buffers differ. If the calculation requires a particular alignment, specify that pairing in the model.

Alignment can affect performance. Gathering values into a different order adds work. Check the chosen processor and transfer counts with the actual ordering of your fields when you benchmark.

## Performance measurements

The sum benchmark reused the same input over 101 calls after the first step. Each GPU call returned one eight-byte scalar to the host. After the initial upload, the repeated calls uploaded zero bytes. Both profiles recorded full diagnostic summaries.

| Placement | First step | Recurring step |
| --- | ---: | ---: |
| Fixed CPU, 12 workers on an Intel Core i9-13900KF | 82.32 µs | 23.99 µs |
| Required GPU, NVIDIA RTX 4090 with a 70% unit limit | 754.03 µs | 14.73 µs |

These are median times with runtime initialization measured separately. If the input changes at every step, include each new upload in the comparison. For a large output, include the full download too.

<!-- repository-only -->
[Measured profiles](../docs/measurements/a94382a/report/profiles.csv) · [Benchmark procedure](../benches/README.md#measure-a-workload)
<!-- end-repository-only -->

## Enable CUDA

Choose the dependency that owns your calculation.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone --features cuda
```

For a physics application, use the model layer.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone-physics --features cuda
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
    let two = scalar!(Real, F64, 2.0);
    let axis = Axis::new(4096, None, None)?;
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

## Using Wishbone with an AI assistant

> Before implementing anything, read the matching [Wishbone catalog](../docs/catalog/README.md) and check the relevant signatures and [placement rules](../docs/contracts/api/runtime.md). Compose every mathematical operation through Wishbone's public API. Report missing primitives before implementing that part.

## License and stability

See the [third-party notices](THIRD_PARTY.md) for the backend dependencies.

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](../LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

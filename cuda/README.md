# wishbone-cuda

**Internal NVIDIA backend for Wishbone maintainers.** For application setup, supported operations and examples, see [CUDA in Wishbone](../docs/readme/cuda/README.md).

[Wishbone](../README.md) owns the mathematical API, execution policy and reporting. This crate implements the CUDA driver calls, kernel launches, library dispatch and device memory management behind that API. Cargo selects the exact backend release through Wishbone’s `cuda` feature. The Rust interface between the two crates can change with each release.

## Where to make a change

| Responsibility | Source |
| --- | --- |
| Map public operations and resource policy to device work. Translate backend failures to Wishbone errors. | [Wishbone adapter](../src/accelerator/cuda.rs) and [placement decisions](../src/accelerator/cuda/placement.rs) |
| Validate the operation, component format, dimensions and buffer lengths. | [Plan and shape checks](src/plan.rs) |
| Bind the owning context, manage streams, launch kernels and release handles. | [Engine](src/context.rs) |
| Track immutable input generations, scratch space and output transfers. | [Cache](src/context/cache.rs) and [downloads](src/context/download.rs) |
| Integrate a device library with its workspace and lifetime rules. | [cuFFT](src/context/fourier.rs) and [sparse products](src/context/sparse.rs) |

## Safety boundary

Wishbone [forbids unsafe Rust](../src/lib.rs). This crate keeps the driver interface behind [a separate compilation boundary](src/lib.rs) with `unsafe_op_in_unsafe_fn` denied. Each unsafe block needs a local justification for its assumptions about the active context, buffer bounds, aliasing and resource lifetime. Keep CUDA handles out of the public numerical types.

Read the [backend developer notes](docs/readme/README.md) before changing a kernel or transfer path. Check the [public catalog](../docs/catalog/README.md) and [kernel contract](../docs/contracts/backends.md#kernels-module-contract) for the mathematical behavior the backend must preserve.

## License and stability

See the [third-party notices](THIRD_PARTY.md) for the backend dependencies.

Treat every pre-1.0 update as breaking. Check the exact dependency pin in the [release procedure](../docs/contracts/release.md#packaging-the-current-workspace) when preparing a backend change.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](../LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

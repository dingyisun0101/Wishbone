# Wishbone 0.0.4 and Wishbone Physics 0.0.3

This documentation release explains how explicit choices about domains, precision and object identity shape the scientific API. The [indexing guide](../../readme/indices.md) includes an executable example of five ways to address the same data.

All three packages came from revision `2cd96680ef7b7c72952f6e90b68ea2055b62feea` under [MITNA-1.1.471](../../../LICENSE). The [release record](qualification.json) contains the crates.io checksums, publication times and status of each version at verification.

| Published package | Yanked in this release | Already yanked |
| --- | --- | --- |
| [Wishbone 0.0.4](https://crates.io/crates/wishbone/0.0.4) | 0.0.3 | 0.0.2, 0.0.1, 0.0.0-reserved |
| [Wishbone CUDA 0.0.4](https://crates.io/crates/wishbone-cuda/0.0.4) | 0.0.3 | 0.0.2, 0.0.1 |
| [Wishbone Physics 0.0.3](https://crates.io/crates/wishbone-physics/0.0.3) | 0.0.2 | 0.0.1 |

## Verification

The [hardware checks](../../../benches/README.md#check-a-checkout) ran with 12 CPU workers, an 11,915 MiB memory ceiling and a 70% GPU unit limit. The [results](verification.json) include 107 CPU tests, 3 physics tests, 135 checks with CUDA hidden, 10 device tests, 10 backend probes and 12 guide tests. These groups overlap. All 174 comparison checks passed. The catalog checks covered 894 executable entries and 1,549 declarations.

The downloaded archives matched the uploads byte for byte. An independent application ran all three published README examples. All 49 distinct docs.rs source links in the published guides returned the packaged content.

The numerical implementation, feature definitions and third-party dependency versions are unchanged from [the 0.0.2 study](../a94382a/README.md). Regenerating the reports from its recorded data reproduced the timing and replay tables exactly. This release adds no new timings.

## Reproduce the consumer check

In an empty directory, save the [manifest](consumer.toml.txt) as `Cargo.toml`, the [lockfile](consumer.lock.txt) as `Cargo.lock` and the [program](consumer.rs.txt) as `src/main.rs`. The GPU run requires the [CUDA libraries](https://github.com/dingyisun0101/Wishbone/blob/2cd96680ef7b7c72952f6e90b68ea2055b62feea/cuda/docs/readme/setup.md).

```sh
cargo tree --locked -e features
cargo run --locked
cargo tree --locked -e features --features cuda
cargo run --locked --features cuda
```

The default dependency tree excluded Wishbone CUDA. Both builds verified a physics transition, a checkpoint restart and a Fourier transform. After the yanks, crates.io and the Cargo index agreed on every version. A fresh application with both direct requirements set to `"0"` and no lockfile selected the versions in the table and passed the same checks.

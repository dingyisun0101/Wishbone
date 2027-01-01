# Documentation release

The three packages below were published from clean revision `c2b7a2de6a3a5b8af2ccd8586db96ad80f003c61` under [MITNA-1.1.471](../../../LICENSE). The [registry record](qualification.json) contains their checksums, publication times and yank status at verification.

| Published guide | User memos | Superseded versions yanked |
| --- | ---: | --- |
| [Wishbone 0.0.3](https://crates.io/crates/wishbone/0.0.3) | [12](../../readme/README.md) | 0.0.2, 0.0.1, 0.0.0-reserved |
| [Wishbone CUDA 0.0.3](https://crates.io/crates/wishbone-cuda/0.0.3) | [5](https://github.com/dingyisun0101/Wishbone/blob/c2b7a2de6a3a5b8af2ccd8586db96ad80f003c61/cuda/docs/readme/README.md) | 0.0.2, 0.0.1 |
| [Wishbone Physics 0.0.2](https://crates.io/crates/wishbone-physics/0.0.2) | [11](../../../physics/docs/readme/README.md) | 0.0.1 |

## Verification

The [hardware procedure](../../../benches/README.md#check-a-checkout) ran with 12 CPU workers, an 11,915 MiB memory ceiling and a 70% GPU unit limit. The [results](verification.json) include 107 CPU checks, three physics checks, 135 checks with CUDA hidden, nine numerical and one physics device tests, ten backend probes and 11 guide tests. Profiles overlap. All 174 comparison checks passed. Catalog checks covered 894 executable numerical entries and 1,549 declarations. The physics catalog matched the generated documentation for 31 model declarations and 60 methods.

The destination guide exercised its 16 fragments together. The other examples ran independently. The three README examples also ran in a separate application against crates.io. The downloaded archives matched the uploads byte for byte. All 46 distinct docs.rs source links in the published guides returned the packaged content.

The numerical implementation, feature definitions and third-party dependency versions are unchanged from [the 0.0.2 study](../a94382a/README.md). Its recorded measurements reproduced the archived timing and replay tables. This release adds no new timing estimates.

## Reproduce the consumer check

Create an empty directory and place the [manifest](consumer.toml.txt) at `Cargo.toml`, the [lockfile](consumer.lock.txt) at `Cargo.lock` and the [program](consumer.rs.txt) at `src/main.rs`. Use a host with the [CUDA libraries](https://github.com/dingyisun0101/Wishbone/blob/c2b7a2de6a3a5b8af2ccd8586db96ad80f003c61/cuda/docs/readme/setup.md) for the GPU run.

```sh
cargo tree --locked -e features
cargo run --locked
cargo tree --locked -e features --features cuda
cargo run --locked --features cuda
```

The default tree excluded Wishbone CUDA. Both builds verified a physics transition, restart and Fourier transform. After the six yanks, the crates.io API and Cargo index agreed on every version. A second application with both direct requirements set to `"0"` and no lockfile selected the versions in the table and passed the same checks.

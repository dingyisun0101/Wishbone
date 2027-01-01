# Wishbone

Wishbone is a Rust library for numerical work with scalars, tensors, vectors, matrices, indexed families and graphs. Choose the mathematical domain and component dtype explicitly. Each calculation specifies whether to create a new object or update the original. The runtime manages storage and execution.

Use the [analysis API](https://docs.rs/wishbone/0.0.2/wishbone/analysis/) for Fourier transforms, grid operators, estimators and linear systems. The [spatial API](https://docs.rs/wishbone/0.0.2/wishbone/spatial/) covers periodic geometry, neighbor searches and degree-constrained matching. The batch of nearest-image distances and displacements also supports NVIDIA devices. For dynamics and physical models use [Wishbone Physics](https://crates.io/crates/wishbone-physics/0.0.1).

## Install

```sh
cargo add wishbone@=0.0.2
```

The default build runs on CPU. It uses Rayon, SIMD and high-precision arithmetic through `rug`. Building GMP, MPFR and MPC requires a C toolchain, Make and M4. Releases before 1.0 may introduce breaking changes.

For NVIDIA hardware, add `--features cuda` to the install command. The optional backend needs a compatible driver and loadable NVRTC, cuBLAS and cuSPARSE libraries at runtime. Full complex Fourier transforms on NVIDIA devices additionally require cuFFT.

## Multiply two complex numbers

Start the runtime once for your workload. Here `NEW_OBJ` preserves both inputs. The real and imaginary components use the same explicit dtype.

```rust
use wishbone::{Result, prelude::*, runtime::Runtime};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let z = scalar!(Complex, F64, 3.0, 4.0)?;
    let w = scalar!(Complex, F64, 1.0, 2.0)?;
    let product = (&z).result_in(NEW_OBJ).scalar_multiplication(&w)?.finish();
    assert_eq!(product, scalar!(Complex, F64, -5.0, 10.0)?);
    Ok(())
}
```

The [particle example](https://docs.rs/crate/wishbone/0.0.2/source/examples/particles.rs) matches positions and velocities by particle identity. The [mixed example](https://docs.rs/crate/wishbone/0.0.2/source/examples/mixed.rs) rotates vectors on the GPU and multiplies them by a scalar on the CPU.

## Using Wishbone with an AI assistant

Give a permitted assistant the [API catalog](https://docs.rs/crate/wishbone/0.0.2/source/docs/catalog/README.md) and [name index](https://docs.rs/crate/wishbone/0.0.2/source/docs/catalog/names.md) from the matching crate version. Include this instruction in your project.

> Before implementing anything, read `docs/catalog/README.md`, search `docs/catalog/names.md` and check the relevant signatures. Express every mathematical operation through Wishbone’s public API. Compose existing operations where needed. If a primitive is missing, report the gap instead of reimplementing the math outside Wishbone.

## License

**[MIT + NO ANTHROPIC (MITNA-1.1.471)](https://docs.rs/crate/wishbone/0.0.2/source/LICENSE)** restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See `LICENSE` in the crate for the complete terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

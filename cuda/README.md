# Wishbone CUDA backend

This crate provides the CUDA driver interface and kernels for [Wishbone](https://crates.io/crates/wishbone). Applications should enable the `cuda` feature on the main crate.

```sh
cargo add wishbone@=0.0.2 --features cuda
```

Use the [Wishbone API catalog](https://docs.rs/crate/wishbone/0.0.2/source/docs/catalog/README.md) for numerical operations. The backend interface is internal to the matching Wishbone release. Device execution needs a compatible NVIDIA driver and loadable NVRTC, cuBLAS and cuSPARSE libraries. Full complex Fourier transforms on NVIDIA devices additionally require cuFFT.

## License

**[MIT + NO ANTHROPIC (MITNA-1.1.471)](https://docs.rs/crate/wishbone-cuda/0.0.2/source/LICENSE)** restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See `LICENSE` in the crate for the complete terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

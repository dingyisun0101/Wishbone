# Installation and runtime dependencies

[Wishbone CUDA](../../README.md) · [All memos](README.md)

Enable `cuda` on `wishbone` or `wishbone-physics`. Use the matching backend selected by Cargo. Check the feature tree with `cargo tree -e features` in the application.

## From a build to a calculation

1. Check that the process can see a supported NVIDIA device and driver. A build can succeed on a machine with no visible GPU.
2. Make CUDA libraries and their dependencies discoverable to the process loader. NVRTC compiles kernels. Dense and sparse products can require cuBLAS and cuSPARSE. Full complex Fourier transforms require cuFFT. Check the environment inside the job or container that will run the experiment.
3. Start the runtime once. With `AUTOMATIC` configure a device allowance such as `limit(GPU, devices(1))`. Set a separate unit and memory budget. Inspect `gpu_usage()` after startup.
4. Require `GPU` for the [placement example](../../README.md#verify-placement) and check its event. With a workspace checkout, also run `cargo run --locked --features cuda --example mixed` at the repository root.

A successful device query establishes visibility. Executing the intended operation also tests the libraries and workspace that it needs.

[Placement policy](../../../docs/contracts/api/runtime.md#placement-and-limits) · [Troubleshooting](diagnostics.md)

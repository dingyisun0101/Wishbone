# Performance studies

[Wishbone](../../README.md) · [Reproduction instructions](../../benches/README.md) · [Release criteria](../contracts/release.md)

Each record describes the named revision, machine, workload, logging level and measurement procedure. Check initialization cost separately from sustained execution. A diagnostic target and a release comparison can have different outcomes on the same build.

The [0.0.4 release record](2cd9668/README.md) covers the published guides, package checks and three new yanks. The [0.0.3 record](c2b7a2d/README.md) covers the six earlier yanks. Timings remain attached to their original studies.

| Study | What it measures |
| --- | --- |
| [Wishbone and wishbone-cuda 0.0.6, Wishbone Physics 0.0.5](9fb2444/README.md) | Published after all 21 sustained comparisons passed together. Includes real-time CUDA latency, scalar readback, indexed random words and an independent consumer of the registry packages. |
| [Ordered F64 batched matrix–vector products](d4c3415/README.md) | The mapped kernel passed against pinned cuBLAS. 17 of 21 sustained comparisons passed, with four inconclusive during concurrent host work. This candidate predates the Workflow migration APIs. |
| [Managed streaming, matrix reuse and pinned transfers](e53811f/README.md) | Both 0.0.6 campaigns passed 20 of 21. The field update was inconclusive in the first and F64 batched matrix-vector multiplication in the second. Publication withheld. |
| [0.0.6 and physics 0.0.5 release candidate](3584410/README.md) | Publication withheld. Two full campaigns passed 17 and 16 of 21 sustained comparisons. The remaining intervals crossed the release limit. Both reports, the package checks and prepared CUDA latency measurements are available. |
| [Scientific regressions and changing CUDA probes](525bded/README.md) | Numerical, stochastic and memory checks, all 911 executable catalog entries and 36,864 CUDA updates checked against a changing reference. |
| [Prepared CUDA steps](fe7992f/README.md) | Host submission and completion times for full and selective readback, including competition with an ordinary GPU calculation. |
| [0.0.5 and physics 0.0.4](0d74ea6/README.md) | All 21 large workloads passed. Includes whole-set axis timings, 2,491 catalog entries, all-size diagnostic results and a migration guide. |
| [0.0.2 and physics 0.0.1](a94382a/README.md) | All 21 large workloads passed. The record includes the 2,443-entry numerical catalog, model checks, release archives and remaining PiP replay costs. |
| [0.0.1 qualification](882c1a0/README.md) | All 21 large workloads passed with default logging. The complete catalog and 174 workload checks passed. |
| [Runtime, logging and CPU scheduling](dd0da9c/README.md) | The [retrospective assessment](../contracts/release.md) of this earlier campaign gave 19 passes, one failure and one inconclusive result. |
| [Field evolution and catalog coverage](12ed997/README.md) | All 2,162 catalog entries at that revision, 21 matched workloads, CPU and GPU comparisons, worker counts and field lengths up to 2,097,152 |
| [Earlier 0.0.1 qualification](bc755dd/README.md) | Two cases cleared all three timing limits, 36 failed at least one and 25 were inconclusive. Includes the independent dense F64 checkpoint comparison. |
| [Interval optimization and replay](0e1635f/README.md) | Native wrapping and reflection against exact arithmetic, with four repeated trajectory blocks |
| [Downstream coverage and memory](63c87f8/README.md) | Outcomes for all 24 entries, graph plan reuse, joint draws, coordinate changes and checkpoint phases |
| [Release recheck and stability](52894fd/README.md) | All 2,424 processes validated. Of 63 overall performance comparisons, 13 passed, 39 failed and 11 were inconclusive. |
| [Downstream replay](52894fd/replacement/README.md) | Exact F64 agreement at every step for a ring update, indexed stochastic evolution and restart on three CPU configurations |
| [Four-block release comparison](7cfe8d4/README.md) | All 2,424 checks passed. The overall performance criterion failed in 40 of 63 comparisons. |
| [Distance pairs and sampling recheck](9f71fa8/README.md) | Exact pair search against two Rust controls and CPU versus CUDA draws after the memory fix |
| [Large workloads after sampling integration](216165e/README.md) | All 21 large cases, with 362 checked processes under the 70% GPU unit ceiling |
| [Indexed random sampling](74b5d92/README.md) | CPU, CUDA and automatic selection with replay checks, setup and recurring costs |
| [Large-case recheck](a8afb93/README.md) | Six cases after the native scalar and per-axis boundary changes |
| [Automatic placement across three sizes](c7e1d7d/README.md) | Two blocks across 21 cases with a 70% GPU unit ceiling, raw samples and remaining gaps |
| [Local arithmetic and field evolution](179cbca/README.md) | Map, stencil, convolution and sum compared with the original field update, serial and parallel Rust, and ndarray |
| [CPU and CUDA workload comparison](93a9c52/workloads/README.md) | Eight workloads, remaining performance gaps and the effect of worker limits |
| [Complex component arithmetic](93a9c52/README.md) | SIMD performance and preserving NaN payloads across worker counts |
| [Matrix–vector families](60e3755/README.md) | Per-member transforms, first GPU use, automatic placement and library comparisons |
| [Matrix families and complex arithmetic](47a33c5/README.md) | CPU kernels for paired matrices, batched cuBLAS, ordered products and reuse across calls |
| [Complex sums, products and norms](06a0f51/README.md) | CPU library choices, GPU warp shuffles and the effect of recurring input reuse |
| [Complex vector inner products](ae42da8/README.md) | Comparing faer and cuBLAS and measuring when the first upload pays for itself |
| [Matrix transpose and adjoint](8eea862/README.md) | Choosing CPU libraries by shape and testing CUDA tiles with exact component bits |
| [Real and complex products](f4f7533/README.md) | Automatic CPU or GPU selection, ordered kernels, cuBLAS, faer and NumPy with OpenBLAS |
| [Grouping adjacent outputs](0fe9707/README.md) | CPU throughput, caller overhead and parallel Rust comparisons |
| [Reducing selected axes](5520e8e/README.md) | CPU grouping, GPU kernel choice, automatic placement and comparison to parallel Rust |
| [Sparse operators and mixed reductions](9f23b78/README.md) | CPU reuse of verified sparse patterns and CUDA reductions over selected axes |
| [GPU transfers and narrow products](0484b66/README.md) | GPU readback costs, direct cuBLAS and cuSPARSE comparisons and kernel selection by shape |
| [Contractions, conversions and selections](b2373fc/README.md) | CPU scaling, GPU transfer reuse, partial sums and vector families |
| [Ordered GPU products and automatic placement](2857d26/README.md) | Fused products, shared tiles and device selection across CPU limits |
| [Field updates and sparse operators](44b66d0/README.md) | Reusing GPU inputs, compressed rows and the cost of returning both results |
| [Extrema and products](eee2ffd/README.md) | SIMD comparisons, GPU reduction trees and choosing a device for repeated inputs |
| [Sums and particle updates](1a12319/README.md) | CPU reduction order, scaling and the cost of moving to a GPU |
| [Norms and normalization](f8a02fb/README.md) | Returning one scalar or a complete normalized vector |
| [Vector families](8bd77ba/README.md) | Shared transforms, paired products and transferring results |
| [Device reuse](1db29fe/README.md) | Bitwise and ordinary execution, memory bandwidth and repeated inputs |
| [CPU and GPU](7cbac9a/README.md) | First use, transfers and recurring work across eight cases, including faer and cuBLAS |
| [First CPU measurements](29ffba8/README.md) | Single-worker comparisons, scaling and memory use |

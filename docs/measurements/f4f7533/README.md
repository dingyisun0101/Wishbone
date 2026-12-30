# Real and complex matrix products

The strongest improvement came from moving large complex F32 products to cuBLAS. With up to twelve CPU workers, automatic execution took **143.0 µs per step**, down from **500.3 µs** over 31 steps. With 501 steps the initial transfers had less effect, and the median fell to **131.1 µs**. Direct cuBLAS took **129.4 µs** over the same 501 steps.

## Sustained measurements

The table gives median microseconds per product across 11 samples of 501 steps. Medium multiplies a 128 × 129 matrix by a 129 × 131 matrix. Large multiplies 384 × 385 by 385 × 387. The complex rows specify the dtype of each component.

| Size and components | Automatic | CPU | GPU | Direct faer | Direct cuBLAS | NumPy with OpenBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium real F32 | 18.57 | 23.27 | 18.40 | 24.05 | 17.37 | 10.56 |
| Medium complex F32 | 28.52 | 39.30 | 28.20 | 39.08 | 26.50 | 23.93 |
| Medium complex F64 | 63.30 | 57.30 | 78.17 | 53.29 | 152.01 | 44.06 |
| Large real F32 | 65.92 | 145.70 | 65.45 | 144.75 | 64.59 | 115.90 |
| Large complex F32 | 131.09 | 434.97 | 131.02 | 430.29 | 129.43 | 419.01 |
| Large complex F64 | 842.26 | 855.30 | 1063.06 | 776.65 | 1542.56 | 827.20 |

Wishbone uses summary statistics. Its CPU and automatic profiles and direct faer have a twelve-worker ceiling. Direct cuBLAS reuses device inputs and returns the full output to page-locked host memory. The NumPy column shows the faster of six and eight workers, eight for these six rows. These counts came from a separate sweep of 1, 2, 4, 6, 8 and 12. NumPy includes Python dispatch and result allocation. The library can use fewer threads than its configured limit. The different worker counts make this a comparison of available configurations within the budget. It does not isolate framework overhead.

All three medium cases have performance gaps against NumPy. The large complex F64 product still favors direct faer. With just one CPU worker, the same large complex F64 product favors the GPU. Automatic time fell from 5,872 to 1,061 µs in the 31-step comparison. The measured CPU and GPU crossover depends on hardware, shape, worker budget and input reuse. This study does not establish [release readiness](../../contracts/release.md).

## What the first use costs

A new process can pay for device and library initialization in the first call or later when automatic execution first selects the GPU. The first large real F32 call plus the first loop of 501 calls took **146.8 ms** in automatic mode and **88.5 ms** on the CPU. For large complex F32 the totals were **160.1 ms** and **224.2 ms**, respectively. These totals exclude input construction and verification.

To estimate the excess start-up cost, subtract 502 steady steps from those first 502 calls for each profile and take the difference. Divide positive excess by the median time saved per step. This gives about 1,230 steps for large real F32 and 290 for large complex F32. For medium products the estimates rise to about 20,900 and 6,400 steps. Each estimate uses one process start and assumes the same inputs recur. Both twelve-worker complex F64 automatic runs went to the CPU, so their timing differences do not measure GPU payback.

## Choosing a GPU kernel

The [kernel measurements](complex.csv) include 4,032 rounds over 112 shapes, two component precisions and two hardware allocations. Each round rotates among one output per thread, direct cuBLAS and a shared-memory tile. All three paths use resident inputs and a synchronous page-locked readback. The probe verifies that each call used the requested path, checks for unexpected uploads, and compares the full last output of each timed group to an integer reference. The two custom paths evaluate terms in index order, using four fused multiply-adds per complex term. [Hardware tests](../../../tests/cuda_driver.rs) also check cancellation in both components, including on incomplete tiles in batched products.

The first 38 shapes informed the initial rules. A second set of 38 exposed narrow and rectangular cases where the original rules chose cuBLAS too early. Revision `f4f7533` uses the number of independent outputs along with the contraction length. On 36 further shapes, the selected ordinary path finished within 10% of the fastest median for **136 of 144** shape, precision and allocation combinations. The worst ratio was **1.65** for a complex F64 product of shape 103 × 512 × 99 with 24 GPU units. These ratios compare the path indicated by the selector to the three forced paths. They exclude the public API and its placement costs.

## Reproduction and limits

Use the [host and build settings](../1a12319/README.md) and the [comparison harness](../../contracts/backends.md#running-the-comparison-harness). The December 30, 2026 runs used an i9-13900KF, up to twelve logical processors, a host budget of 11.25 GiB or less and one RTX 4090. Public GPU trials used 50 of 128 units and an 8 GiB numerical allocation limit. The kernel probe used 50 and 24 units in separate runs. One card cannot establish performance on other devices.

- The [timing table](results.csv) and [2,970 individual samples](samples.jsonl.gz) include 270 configurations at `6b34768` and `5547f40`. The first revision supplies the baseline and the extra direct CPU references. The second includes the fused ordered kernels and automatic placement. The later selector revision leaves the measured public shapes on the same paths.
- The [660 NumPy samples](openblas.jsonl.gz) came from [this separate script](../../../benches/compare_openblas.py) using NumPy 2.5.3 and OpenBLAS 0.3.34. The initial sweep also covers real F64, which is outside the six-row comparison.
- Every public configuration uses a fresh process, new inputs for each sample and a separate first call. First and last outputs undergo full verification outside the timed loop. Recurring time includes all subsequent transfers, output allocation and delivery. It can include the first actual GPU dispatch after the CPU performed the initial call.

```sh
cargo bench --locked --features cuda --bench compare -- --measure complexf32 large automatic 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure complexf32 large cublas-pinned 1 501 11 disabled
cargo test --locked --release -p wishbone-cuda --lib compare_complex_products -- --ignored --nocapture
python3 benches/compare_openblas.py complexf32 large 8 501 11
```

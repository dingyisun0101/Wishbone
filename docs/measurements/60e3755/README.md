# A different matrix for every vector

[Public operations](results.csv) · [Full samples](samples.jsonl.gz) · [Paired CUDA measurements](kernels.csv) · [Harness](../../contracts/backends.md#running-the-comparison-harness)

Each member $p$ computes $y_p=A_p x_p$. Both operands vary by member. This differs from applying one common matrix to a collection of vectors. The two ways of calling the operation, now named `matrix_multiplication` and `matrix_vector_product`, use the same device input identities and placement history when the members and component axes align.

## Sustained performance

The table reports median microseconds per operation at `60e3755` for eleven samples of 317 steps. Each sample starts with fresh inputs and a separately timed first call. The columns for CPU, automatic selection and direct faer use up to twelve workers. The GPU columns use 50 units. The direct cuBLAS profile reuses resident inputs with page-locked result transfers.

| Matrices | Components | CPU | GPU | Automatic | GPU calls in 317 automatic steps | Direct faer | Direct cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 513 of 48 × 49 | Real F64 | 44.4 | 35.8 | 44.4 | 0 | 29.5 | 34.6 |
| 513 of 48 × 49 | Complex F32 | 53.0 | 30.0 | 42.5 | 207 | 36.7 | 29.0 |
| 65 of 128 × 128 | Real F64 | 29.1 | 23.8 | 28.2 | 215 | 21.3 | 22.8 |
| 65 of 128 × 128 | Complex F32 | 33.2 | 21.6 | 26.6 | 284 | 25.1 | 21.0 |
| 17 of 256 × 256 | Real F64 | 34.0 | 26.1 | 32.1 | 258 | 26.7 | 21.9 |
| 17 of 256 × 256 | Complex F32 | 38.7 | 21.1 | 28.0 | 290 | 31.2 | 18.9 |

The automatic path starts on the CPU for these cases. It charges for uploading missing operands, reading back every result and waiting for enough repeated calls to recover the upload cost. The 513-member F64 case stayed on the CPU even though the measured GPU path was faster with resident inputs. The direct library baselines still lead on several shapes.

### First GPU use

The first GPU call in a fresh process can cost much more than an upload alone. In the explicit GPU run for 513 complex products it took 84.3 ms. Across the eleven samples the median first call took 0.90 ms. With automatic selection, the first use of the GPU occurred inside the timed loop. The first loop averaged **312.9 µs per step**. The median across the eleven loops was **42.5 µs**. The summary keeps process-first and median times separately. The first result and the last result of each sample were verified against an independent integer calculation.

## What changed

At `47a33c5`, matrix families outside a few fixed-size real transforms reached the general scalar loop. At `dfc6062`, the CPU used direct row products or faer, while bitwise execution kept term order. For 513 products, nine samples of thirteen CPU steps with twelve workers went from 6,452 to 60 µs for real F64 and from 6,763 to 78 µs for complex F32. At `60e3755` the direct row threshold decreased to twelve terms in ordinary mode. For 4,096 complex 16 × 16 matrices with one CPU worker, the change from direct row products to faer reduced the median from 840 to 316 µs. Real F64 with twelve workers was slower in this short test, rising from 60 to 143 µs. Independent processes at the same thread count varied substantially.

The CUDA backend uses an ordered kernel for rows up to 24 terms with real F32 and twelve terms for the other native floating-point cases. For longer rows it can dispatch a strided batched product to cuBLAS. For 32,771 real 3 × 3 matrices the GPU median fell from 131.7 to 70.3 µs. The CPU still won at 31.7 µs with twelve workers.

### Independent shapes

The device probe rotated kernel order for nine rounds on each of 67 shapes, real and complex F32 and F64 and two device allocations. Every pair used the same resident inputs and the same synchronous readback. The first 51 shapes informed the row rule. The last sixteen shapes checked it on 128 further configurations. The rule was within 10% of the faster median in 119 of those 128 cases. Always using cuBLAS achieved that in 79. The largest miss on these additional shapes was 28.4% for 151 real F32 matrices of size 63 × 47 with 24 units.

## Reproduction

The December 30, 2026 runs used the [same host](../1a12319/README.md) with twelve logical processors, 11.25 GiB of host memory and one RTX 4090. Public GPU calls used an 8 GiB numerical memory ceiling. The probes used a 512 MiB device limit and successive allocations of 50 and 24 units. The public archive holds 3,660 samples across 396 configurations. The device archive holds 4,824 paired rounds. Public Wishbone operations enabled summary statistics. Direct references disabled them.

```sh
cargo bench --locked --features cuda --bench compare -- --measure batchmvcomplexf32 large automatic 12 317 11 summary
cargo bench --locked --features cuda --bench compare -- --measure batchmvf64 65x128 faer 12 317 11 disabled
cargo test --locked --release -p wishbone-cuda --lib compare_matrix_vectors -- --ignored --nocapture
```

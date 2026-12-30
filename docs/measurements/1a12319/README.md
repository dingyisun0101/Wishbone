# Repeated reductions and particle updates

[Wishbone](../../../README.md) · [Benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [1,485 samples](samples.jsonl.gz)

For a stable input across 2,049 steps, automatic placement finished within **4% of explicit GPU execution** for both the sum and the norm. Over 101 steps with twelve CPU workers available, the CPU handled every automatic call. Explicit GPU execution had already uploaded the input during the untimed first call. The benefit of that head start depends on how long the input will be reused.

## Which calls run on the GPU

Each entry is the median number of microseconds per recurring step across eleven samples. The input is an immutable vector of 1,048,579 real F64 entries. All automatic runs in this table could use twelve CPU workers and one GPU with 50 streaming multiprocessors. The last column counts GPU calls in the measured interval.

| Operation | Steps | CPU 12 | GPU | Automatic before eligibility | Automatic initial estimate | Automatic revised estimate | Revised GPU calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sum | 101 | 35.36 | 21.82 | 25.14 | 33.96 | 25.06 | 0 |
| Norm | 101 | 43.78 | 38.77 | 44.22 | 50.48 | 44.64 | 0 |
| Sum | 2,049 | 25.28 | 20.39 | — | 21.07 | 21.11 | 1,875 |
| Norm | 2,049 | 41.84 | 36.15 | — | 36.85 | 37.16 | 1,921 |

The three automatic estimates correspond to `32d5607`, `fb6af51` and `1a12319`. The CPU and GPU timings are from `1a12319`. With a small projected gain the revised estimate waits until the observed sequence would have paid for one upload. Each long automatic sample uploaded 8,388,632 numerical bytes once. A change to the input generation invalidates the estimate. A hardware check also verified reuse without a transfer when a norm and a sum followed a GPU inner product on the same data.

The 101-step CPU sum varied from 25.67 to 63.43 µs. CPU and automatic execution used the same numerical path in the short run. The variation limits comparisons between those two columns. With a single CPU worker the initial estimate already helped. Over 101 steps automatic sums fell from 119.17 to 29.07 µs, and norms from 158.11 to 45.08 µs.

First use can occur inside a timed sequence. The first automatic 2,049-step loop in the process averaged 30.82 µs for sums and 46.92 µs for norms. The CSV separates this first loop, the first operation on each prepared input, and the recurring distribution. Every timed step counts, including the first GPU call after a CPU start.

## CPU reductions and scaling

The CPU uses fixed groups of 4,096 terms for real inner products and scalar sums, with ndarray handling each group. A sum over multiple components stops each block at a row boundary. The bitwise tests vary thread counts, include noncontiguous inputs and repeat the work with insufficient scratch for a partial array.

| Operation and policy | Revisions | Before, µs | After, µs |
| --- | --- | ---: | ---: |
| Inner product, bitwise 12 | `f8a02fb` to `e702578` | 404.94 | 36.70 |
| Inner product, ordinary 12 | `f8a02fb` to `e702578` | 48.46 | 48.59 |
| Sum, bitwise 12 | `a1550dd` to `f1d1bd8` | 1,594.82 | 19.55 |
| Sum, ordinary 12 | `a1550dd` to `f1d1bd8` | 227.56 | 26.48 |
| Scale, ordinary 1 | `ed85b80` to `32d5607` | 346.57 | 200.71 |
| Particle step, ordinary 12 | `ed85b80` to `32d5607` | 187.38 | 166.17 |
| Particle step, bitwise 12 | `ed85b80` to `32d5607` | 155.00 | 139.56 |

Each sample ran 101 steps. The bitwise profile runs inside a caller-owned Rayon pool. The ordinary profile uses the runtime's own worker allocation. Compare across revisions within a row. Switching between the two profiles changes both the numerical policy and the submission cost.

A particle step scales velocities, matches reversed particle labels, updates positions and returns three component sums. The ordinary twelve-worker step originally took 161.38 µs at `f8a02fb`. It slowed to 189.86 µs at `f1d1bd8` even as the bitwise version improved from 248.42 to 155.66 µs. Isolating the 786,441-component scale operation showed a gap to direct Rust at 196.48 µs and ndarray at 193.72 µs on one worker. Moving scalar broadcast outside the loop recovered most of the lost throughput. The final ordinary particle step still took about 3% longer than the original. The single-worker Rust particle reference combines all three operations in one pass and took 224.30 µs at `ed85b80`.

## Reproduction

Use the corresponding revision and the arguments stored with each raw record. Runs used locked dependencies, default CPU target settings, Rust 1.100.1 and the optimized benchmark profile on Linux x86-64 on December 30, 2026. CPU affinity on the Core i9-13900KF was `0,2,4,6,8,10,12,14,16,17,18,19`. CPU-only runs used a 3.25 GiB per-process address-space ceiling. GPU campaigns used an 11.25 GiB process group limit, no swap and a twelve-CPU quota. The RTX 4090 ran with 50 of 128 streaming multiprocessors and an 8 GiB numerical allocation limit. GPU-only requests used one host worker. Runtime setup, state preparation, first operation, final verification and statistics queries were timed separately or excluded. Direct references used disabled collection. These results cover one host and part of the [release criteria](../../contracts/release.md).

```sh
cargo bench --locked --features cuda --bench compare -- --measure sum large automatic 12 2049 11 summary
cargo bench --locked --features cuda --bench compare -- --measure particles large wishbone 12 101 11 summary
cargo bench --locked --features cuda --bench compare -- --measure scale large rust 1 101 11 disabled
```

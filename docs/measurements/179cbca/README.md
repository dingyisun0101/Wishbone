# Local arithmetic and field evolution

The stencil reduced the median field step from **64.90 to 21.34 µs on the CPU** and **272.61 to 99.75 µs on the GPU**. For this workload, use the stencil when the operation order matters. It preserves the original rounding and gave a 3.04× CPU speedup. Direct parallel Rust was still faster at 15.55 µs per step.

## Median recurring time in microseconds

| Workload | Automatic | CPU, up to 12 | GPU | CPU, 1 | Rust, 1 | Rust, 12 | ndarray, 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original field update | 56.43 | 64.90 | 272.61 | 96.89 | 49.82 | 15.44 | 27.58 |
| Stencil | 23.68 | 21.34 | 99.75 | 27.65 | 46.86 | 15.55 | 26.14 |
| Convolution | 20.18 | 22.31 | 124.06 | 27.32 | 52.27 | 15.18 | 26.95 |
| Map | 12.22 | 12.40 | 96.11 | 12.14 | 11.87 | 9.46 | 11.89 |
| Sum | 28.37 | 27.13 | 20.60 | — | 400.57 | — | 142.66 |

Automatic placement used the CPU throughout these trials. The automatic and fixed CPU columns come from separate processes. Their differences include run-to-run variation. The two direct field baselines use the same fused reference for the original and stencil rows. The convolution references put the multiplication first. A dash indicates an unmeasured configuration.

- **Field evolution.** The original CPU chain made three parallel calls per step and reserved 1,048,608 numerical bytes. Each stencil and convolution made one parallel SIMD call and reused an existing buffer after the first step. The runtime measured zero new numerical buffer reservations in every recurring CPU sample for both operations. Formula construction and dispatch still take time. With twelve workers the stencil took 37% longer than the direct Rayon loop and the convolution took 47% longer.
- **GPU transfers.** The original field chain returned two intermediate results totaling 2,097,168 bytes per step. The stencil and convolution returned one result of 1,048,600 bytes each. They reused the input on the GPU and uploaded 64 and 80 bytes of formula data respectively. Even with the reduced traffic, the CPU was faster for these host-visible field steps.
- **Map.** The unique dense input permits an in-place SIMD pass. For this size Wishbone used one worker even with twelve available. The CPU median was within 5% of serial Rust and ndarray. Parallel Rust completed the step in 9.46 µs.
- **Sum.** The GPU reused its input, uploaded zero bytes in the timed loop and returned only eight bytes per step. It gave the fastest sustained sum. Automatic placement missed that advantage on this repeated input.

## Startup and reuse

For the fixed CPU stencil, median input setup took 157.64 µs and the median first update took 62.84 µs. For the fixed GPU stencil these times were 154.95 and 306.08 µs. The first GPU stencil call in the process took 25.64 ms. The recurring medians above exclude all three costs.

## How to read the numbers

The field cases each advance 131,075 real F64 sites with fixed zero endpoints. `field` takes two shifted views, adds them, multiplies by one half and assigns the interior. `stencil` adds the same neighbors before multiplying in one operation. `convolution` applies the centered kernel $[1/2,0,1/2]$ in canonical kernel order. The two formulas agree on this fixture. Their intermediate rounding can differ on other inputs, as the [field example](../../contracts/api/workloads.md#field-evolution) explains.

The map reflects each of 131,075 values with $x \mapsto 1/4-x$. The even and odd steps have separate exact answers. Its direct references update in place. The sum uses the existing `reduce(Reduction::SUM, [1])` benchmark with 1,048,579 entries and one scalar result. The input stays unchanged between reductions.

One process runs each profile. Each of the 21 samples times state construction, a separate first step and then 401 recurring steps for local formulas or 101 for the sum. The runner checks every output against an independent reference after the first step and after the timed sequence. The medians below are per step. Setup excludes process and runtime initialization. The first call in the process can include device compilation or cache loading. Later samples can reuse runtime resources. The [CSV](results.csv) separates the first call of the process from the median first call across samples and includes the interquartile range for recurring work.

CPU and automatic placement have a ceiling of twelve workers unless stated otherwise. The GPU profile uses one host worker. All three include summary collection. Direct references disable collection. Parallel Rust runs each trial within an existing Rayon pool, while Wishbone submits each operation from the caller. The direct field loops swap preallocated buffers. These are end-to-end timings for these implementations. The GPU time includes returning the complete result to host memory.

## Reproduction

The measured revision is [179cbca](https://github.com/dingyisun0101/Wishbone/commit/179cbca174a8404d7e87d2ac179b259943a9b4dd). The host used an Intel Core i9-13900KF and an NVIDIA GeForce RTX 4090 with driver 580.196.11. CPU affinity covered logical processors 0, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18 and 19. The process group had a twelve-CPU quota, 11.25 GiB RAM ceiling and no swap. GPU requests capped device use at 40% of 128 streaming multiprocessors and 8 GiB numerical VRAM. Rust 1.100.1 (20ddd0171), LLVM 23.1.5, x86_64-unknown-linux-gnu, default release flags, SSE2 enabled, AVX2 and FMA disabled. The SHA-256 digest of `Cargo.lock` was `3b2d1e45f2a7b5041710b82959e3dc87a8911379be2478d5592f4ad29497aaf5`.

From the repository root, use the [comparison harness](../../contracts/backends.md#running-the-comparison-harness) with the same process limits and CUDA libraries. Set `COMPARE` to the executable printed by Cargo.

```sh
cargo bench --locked --features cuda --bench compare -- --check
python3 benches/campaign.py "$COMPARE" target/local.jsonl \
    --workers 12 --samples 21 --cases field stencil convolution map sum
```

To verify the published numbers from the [recorded samples](samples.jsonl.gz) without a GPU, run the following in this directory.

```sh
python3 recompute.py | diff -u results.csv -
```

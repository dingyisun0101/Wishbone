# Matrix families and complex arithmetic

The [summary](results.csv) and [raw public calls](samples.jsonl.gz) compare Wishbone with direct Rust, ndarray, faer and cuBLAS. The [device rounds](batched.csv) compare GPU kernels on identical data. Timings below are medians in microseconds per recurring operation. Each sample checks the first and final answer. The first call is measured separately. Device results are always read back.

## Matching matrix pairs

Each member has its own matrix on each side. At `8be81a2`, the CPU calculated each result entry through the generic indexing path. The current CPU path uses fixed loops for small square matrices and faer for larger products. When members have shared or reordered identities, Wishbone maps the right member before multiplying. The GPU chooses between strided batched cuBLAS and two ordered kernels, one of which shares input tiles within a block.

| Members and component type | Earlier automatic | Current automatic | CPU | GPU | Direct faer | Direct cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,771 small real F64 | 784.3 | 40.1 | 92.8 | 189.0 | 160.7 | 384.9 |
| 32,771 small complex F32 | 737.3 | 79.1 | 93.0 | 189.0 | 178.5 | 409.0 |
| 33 large real F64 | 16,329.4 | 203.5 | 234.9 | 325.5 | 198.0 | 400.1 |
| 33 large complex F32 | 18,577.4 | 286.2 | 277.5 | 220.0 | 273.7 | 225.8 |

The small matrices are 3 × 3 and the large product is 96 × 97 by 97 × 99. There are nine samples of 19 and five steps respectively. The CPU and automatic runs use a private twelve-worker limit. The direct faer run partitions members over twelve workers. The direct cuBLAS reference uses resident inputs and page-locked readback. Both automatic and CPU runs used the CPU in these short sequences. Their timing difference reflects separate processes and scheduling variability.

### Repeated inputs

For a family with a modest projected GPU advantage, the runtime now limits the reuse estimate to twice the number of successive calls observed on these operands. The 101-step runs used eleven samples. With twelve CPU workers, the large complex F32 case took 278.2 µs on CPU, 217.1 on GPU and 231.9 with automatic selection. In the first automatic sample the timed loop used faer for sixteen calls, then transferred 4,993,560 bytes once and used the GPU for the remaining 85 calls. Direct cuBLAS took 222.2 µs. Large F64 stayed on CPU with twelve workers and used the GPU when restricted to one. With twelve workers, automatic F64 took 203.0 µs. Direct faer was faster at 188.9 µs.

### GPU choices

The device probe used 71 different shapes, two component widths, real and complex entries and successively 50 and 24 GPU units. It rotated kernel order and checked the final result of each timed loop against integer arithmetic. A zero in `tiled_ns` indicates that the tiled kernel was excluded for that shape. The `selected` column applies the rule at `0d24628` to the measured geometry on this device.

The first 55 shapes informed the rule. On the sixteen additional shapes the policy was within 10% of the fastest measured kernel for 124 of 128 configurations. Always calling cuBLAS met that bound in 29. The largest miss was 25.7% on 33 real F32 products of shape 16 × 159 by 159 × 48 at 24 units. All 5,112 paired rounds are included.

## Complex CPU operations

Each SIMD group holds complete complex values. Ordered matrix products update independent output columns together, preserving the sequence of terms within each sum. Tests compare component bytes, including signed zeros and scalar tails. The large ordered matrix case uses 384 × 385 by 385 × 387. At twelve workers the F32 product went from 44,794.8 µs at `2ef202d` to 2,901.3 µs at `8be81a2`. F64 went from 44,532.5 to 2,792.0 µs. Ordinary faer products can run faster with different rounding.

The large pointwise cases contain 1,048,579 entries. Twelve-worker automatic F32 multiplication went from 423.1 to 166.8 µs. Direct parallel Rust took 67.6 µs. Single-worker F32 multiplication regressed from 1,088.1 to 1,409.3 µs. The [follow-up SIMD study](../93a9c52/README.md) reduced that time to 731.2 µs. F64 multiplication improved from 1,092.5 to 343.1 µs with twelve automatic workers. Direct parallel Rust took 271.3 µs.

## Reproduction

The December 30, 2026 runs used the [same host](../1a12319/README.md), twelve logical processors, a host RAM ceiling of 11.25 GiB and one RTX 4090. Public GPU requests had 50 units and an 8 GiB numerical VRAM ceiling. Direct probes used a 512 MiB device limit. The public archive contains 4,068 observations across 444 configurations. It records the revision, arguments, first-call timing and recurring timings for each configuration. The public Wishbone calls collect summary statistics. Direct references disable them.

```sh
cargo bench --locked --features cuda --bench compare -- --measure batchcomplexf32 large automatic 12 101 11 summary
cargo bench --locked --features cuda --bench compare -- --measure batchcomplexf32 large cublas-pinned 1 101 11 disabled
cargo bench --locked --features cuda --bench compare -- --measure complexmulf32 large cpu 12 21 9 summary
cargo test --locked --release -p wishbone-cuda --lib compare_batched_products -- --ignored --nocapture
```

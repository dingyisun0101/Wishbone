# Field updates and sparse operators

The largest gain in these workloads came from reusing both orientations of a sparse operator on the CPU. The field calculation still favored a single fused pass over the data in ndarray. Timings below are median microseconds per complete recurring step on December 30, 2026.

[Results by configuration](results.csv) and [all 831 samples](samples.jsonl.gz) include setup, the first call in the process, the first call with each new input, variation across repeated loops, hardware transfer counts where enabled, and tracked Wishbone payload peaks. The compressed file contains one JSON object per configuration with the full revision and command arguments. A blank transfer field indicates that observation was disabled.

## Repeated field update

The 131,075-site real F64 field has fixed zero endpoints. Each step replaces the interior by the mean of the two previous neighbors. The measured loop runs 401 steps. The GPU profiles use one host worker. Both results from the Wishbone addition and scaling return to the host before assignment.

| CUDA change | Revision | Upload bytes per step | Download bytes per step | Ordinary µs | Bitwise µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Separate inputs | `eee2ffd` | 2,097,176 | 2,097,168 | 606.84 | 599.38 |
| One contiguous input for overlapping views | `af40b27` | 1,048,608 | 2,097,168 | 496.22 | 488.34 |
| Reuse the assigned interior | `3311499` | 24 | 2,097,168 | 377.81 | 377.43 |

Each row uses 11 fresh samples. The final 24 bytes consist of two boundary values and one scalar. The interior moves within device memory. Reusing it requires the exact source interval to be available and the host assignment to remain unchanged. A later edit, eviction or insufficient space for disjoint copies can trigger another upload.

In the 21-sample repeat at `44b66d0`, automatic placement used the CPU and took 49.98 µs. The fixed CPU and GPU runs with summary statistics took 50.23 and 376.06 µs. The Rust loop took 66.08 µs and ndarray took 24.27 µs. Both direct implementations fuse the mean into one pass and swap two existing buffers. That is a valid comparison for the complete update. It cannot isolate the cost of dispatching the separate Wishbone operations. Automatic time was 2.06 times the fastest reference. CPU summary time divided by CPU time with observation disabled was 1.023.

## Sparse matrix and transpose

Each step applies a 65,537 by 65,537 real F64 operator with two stored coefficients per row and then its transpose to the same input. Each sample has 101 measured steps. Every implementation returns the two host vectors. The direct compressed-row Rust implementation builds both orientations during setup. The faer and cuSPARSE comparisons each reuse a single compressed matrix.

| Profile at `44b66d0` | Host workers | Median µs | Range µs | Median first call µs |
| --- | ---: | ---: | ---: | ---: |
| Automatic with summary | 12 | 49.64 | 47.25–53.40 | 988.54 |
| CPU with summary | 12 | 47.98 | 47.13–107.83 | 992.72 |
| CPU with observation disabled | 12 | 48.58 | 47.33–132.64 | 991.32 |
| GPU with summary | 1 | 178.93 | 178.59–184.36 | 793.97 |
| GPU with observation disabled | 1 | 180.51 | 177.82–188.91 | 791.12 |
| Rust coordinates | 1 | 316.81 | 316.08–409.10 | 322.11 |
| Rust compressed rows | 12 | 45.49 | 44.71–110.00 | 62.40 |
| faer | 12 | 189.57 | 188.84–292.99 | 190.82 |
| cuSPARSE through the driver adapter | 1 | 183.06 | 177.37–219.45 | 480.38 |

The 21-sample automatic ratio against Rust compressed rows was 1.091. An earlier 11-sample comparison at `5b2e171` gave 50.04 µs versus 43.93 µs, a ratio of 1.139. These observations fall on opposite sides of the [1.10 criterion](../../contracts/release.md). A sustained pass remains unverified. For the latest GPU runs, dispatch time divided by the direct adapter time was 0.986. The summary ratios were 0.988 on CPU and 0.991 on GPU. Ratios below one can reflect timing variation. The Rust CPU reference uses a different worker entry point and independently prepared arrays, so the CPU dispatch cost remains unisolated.

Before retaining compressed rows, automatic time at `8adb9f5` was 229.96 µs and the median first call took 285.29 µs. At `5b2e171` the median first call took 1,056.32 µs. The extra preparation cost was recovered after about five more steps. The tracked payload peak grew from 3,670,072 to 7,340,152 bytes. Both optional tables can be reclaimed under memory pressure. Direct Rust remained faster per step, so there was no crossover against that reference.

The bitwise GPU run at `da7306d` uploaded an extra 2,359,336 bytes once per 101-step loop. At `979646c` the two orientations shared the resident input vector and the measured loop uploaded zero bytes after the first call. The median fell from 174.37 to 166.82 µs. Each step still downloaded 1,048,592 bytes.

## Reproduction

The [benchmark procedure](../../contracts/backends.md) checks the initial and final results against independent references outside the timed loop. Each configuration ran in a separate process on the [same host and build target](../1a12319/README.md) as the reduction measurements. The process group used at most 12 logical CPUs and 11.25 GiB of RAM. GPU execution used 50 streaming multiprocessors of one RTX 4090 and at most 8 GiB of numerical VRAM. The CPU and GPU limits are ceilings. The direct Rust coordinate and ndarray loops each used one worker. Setup and library initialization remain separate from recurring time.

```sh
cargo bench --locked --features cuda --bench compare --no-run
python3 benches/campaign.py "$COMPARE" results.jsonl --workers 12 --cases field sparse --samples 21
```

Set `COMPARE` to the executable path printed by Cargo and enforce the group limits externally. Earlier runs in the archive use the command arguments and code revisions recorded in the individual samples.

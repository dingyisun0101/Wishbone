# Wishbone CPU measurements on the Core i9-13900KF

**A strided matrix product is the largest absolute cost.** On one worker it took 734 ms per step, compared with 18.8 ms for the same dimensions in contiguous storage. Twelve workers reduced it to 82.2 ms. For perspective, ndarray took 1.72 ms with a single worker on the strided inputs.

**The largest relative gap is the field update.** On one worker, Wishbone took 19.0 ms against 28.7 µs for ndarray. More workers changed little. The [operation breakdown](#where-the-time-goes) points to writing the interior of the field as the first place to investigate.

These measurements cover the [ten application cases](../../contracts/backends.md#running-the-comparison-harness) on one machine. The measurements compare complete steps with deterministic inputs, including allocation, alignment and validation inside each API. Plain Rust can combine loops and use the known correspondence directly. Some baseline routines also use a different reduction order. All produced the required numerical answers on these inputs. Qualification under the broader [release criteria](../../contracts/release.md) remains open.

![Single-worker gaps and speedups from twelve workers in ten large workloads](comparison.svg)

## Repeated work

The table gives median **microseconds per step** for the large cases in the default optimized build. The Rust and ndarray columns each use one worker. W1 through W12 are Wishbone with the indicated Rayon pool size, bitwise mode and summary statistics. Speedup is W1 divided by W12. The last column divides W1 by the faster single-worker reference. A larger ratio in that column means a larger remaining gap.

| Case | Rust | ndarray | W1 | W4 | W8 | W12 | Speedup | W1 / best reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Add | 131.5 | 131.5 | 204.1 | 59.87 | 37.28 | 36.18 | 5.64× | 1.55× |
| Dot | 410.7 | 244.5 | 3,243 | 3,228 | 3,230 | 3,199 | 1.01× | 13.27× |
| Dense | 34,572 | 1,681 | 18,784 | 4,940 | 2,539 | 2,113 | 8.89× | 11.17× |
| Strided | 36,843 | 1,720 | 733,588 | 196,911 | 98,333 | 82,204 | 8.92× | 426.48× |
| Sparse | 318.0 | — | 997.7 | 1,020 | 1,025 | 1,007 | 0.99× | 3.14× |
| Particles | 230.3 | 870.1 | 15,917 | 15,106 | 14,997 | 14,838 | 1.07× | 69.11× |
| Field | 63.44 | 28.70 | 19,028 | 18,455 | 18,313 | 18,288 | 1.04× | 663.10× |
| Contract | 146.7 | 609.5 | 8,485 | 2,275 | 1,171 | 911.6 | 9.31× | 57.85× |
| Graph | 19.21 | — | 181.2 | 183.5 | 182.5 | 181.8 | 1.00× | 9.44× |
| Checkpoint | — | — | 1,764 | 1,789 | 1,818 | 1,813 | 0.97× | — |

All nine large single-worker comparisons exceed the 1.10× target when screened against the fastest available reference. The pool sizes describe capacity. The dot product, sparse products and graph queries recorded zero parallel dispatches. The references have no matched 12-worker implementation. Checkpointing has no external baseline with equivalent integrity and identity guarantees.

### Preparation, first use and variation

These are **milliseconds** for one Wishbone worker in the same large cases. Preparation and first use are independent medians over fresh inputs. The last two columns describe the recurring loop divided by the step count. Process startup and pool creation are outside the intervals.

| Case | Preparation | First use | Median recurring | Min–max recurring |
| --- | ---: | ---: | ---: | ---: |
| Add | 2.400 | 0.303 | 0.204 | 0.203–0.205 |
| Dot | 2.801 | 3.342 | 3.243 | 3.223–3.254 |
| Dense | 0.341 | 19.048 | 18.784 | 18.656–18.951 |
| Strided | 0.686 | 719.245 | 733.588 | 730.562–734.624 |
| Sparse | 1.463 | 1.042 | 0.998 | 0.981–1.008 |
| Particles | 70.877 | 16.533 | 15.917 | 15.738–17.463 |
| Field | 0.152 | 18.893 | 19.028 | 18.982–19.048 |
| Contract | 0.911 | 8.478 | 8.485 | 8.454–8.519 |
| Graph | 57.419 | 0.384 | 0.181 | 0.178–0.186 |
| Checkpoint | 0.586 | 2.043 | 1.764 | 1.759–1.778 |

Turning summary statistics on changed the median recurring time by **+0.19%** across the ten large one-worker cases, using the median of their individual percentage changes. Individual changes ranged from −1.23% to +1.56%. The median change was +0.57% for medium and +17.36% for small inputs. Separate process runs include timing noise. The data cannot establish a precise collection overhead or isolate the cost of dispatch. No measured summary interval reported a layout change. Temporary outputs and mapping work still occurred.

## Where the time goes

The following observations separate the measured cost of a call from possible explanations inside it. The follow-up used the same large inputs and recorded operation durations after the timed loop.

1. **Strided products.** `src/contraction.rs` selects the specialized row kernel when the right operand is contiguous and dense. A stride of two falls through to the general contraction loop, which resolves coordinates in the sum. Both versions used Rayon at 12 workers. Only the contiguous product recorded explicit SIMD. A dedicated strided kernel or bounded panel packing is the first comparison to make.
2. **Field assignment.** At 12 workers, `assign` took 13.26 ms, a median 72.4% of the step. At one worker it took 13.28 ms. The selected interval is contiguous and unique. `assign_selected` in `src/view.rs` stages each edit in a sorted map to handle possible collisions. A validated contiguous write could skip this work. The timer covers the assignment call as a whole.
3. **Particle alignment.** At 12 workers, adding the displacement in reversed member order accounted for 81.2% of the step, reduction for 15.6% and scaling for 3.2%. Reusing the member correspondence is worth testing. The timings combine alignment and arithmetic.
4. **Snapshots.** Serialization and verification of supplied parts each took about 0.82 ms. Together they accounted for roughly 93% of one-worker checkpoint time. The first computation after restoration took 0.126 ms. No filesystem or network transfer was included.
5. **Graph queries.** The operation timers cover the four weight reads, about 0.2% of the step. The total query time is measured, but this limited coverage cannot attribute the rest.

### CPU-specific compilation

Rebuilding the large cases with `RUSTFLAGS="-C target-cpu=native"` enabled AVX2 and FMA as target features. The optimized binaries contained packed floating-point operations in Wishbone kernels in both builds. With one worker, the native build reduced the dot product from 3.243 to 2.767 ms and dense multiplication from 18.784 to 17.603 ms. Strided multiplication increased from 733.588 to 752.660 ms. This comparison changes code generation across the entire executable. It cannot isolate the effect of SIMD alone.

## Working sets beyond cache

Two F32 vectors with 104,857,603 entries each occupy 800 MiB plus 24 bytes. The measured update reads both vectors and overwrites the first. Effective throughput counts twelve useful bytes per entry and uses decimal GB. It does not measure physical DRAM traffic.

| Execution | Median ms per step | Effective GB/s |
| --- | ---: | ---: |
| Direct Rust, 1 worker | 33.944 | 37.07 |
| ndarray, 1 worker | 34.021 | 36.99 |
| Wishbone, 1 worker | 40.451 | 31.11 |
| Wishbone, 4 workers | 21.577 | 58.32 |
| Wishbone, 8 workers | 19.899 | 63.23 |
| Wishbone, 12 workers | 19.936 | 63.12 |

Going from eight to twelve workers gained no measurable throughput in this run. The much smaller 8 MiB vector pair achieved 5.64× speedup from one to twelve workers, compared with 2.03× here. A single worker threshold based only on the element count would miss this distinction.

### Concurrent jobs

The separate load runs launched twelve independent copies of the same single-worker case at a time, one on each selected CPU. They shared cache and memory bandwidth. Workers finished at different times, so contention varied over a run. The table reports the median of process medians within each core type. Each cell is the recurring time for one process. These samples never enter the isolated ratios above.

| Large case | Eight performance cores, ms | Four efficiency cores, ms |
| --- | ---: | ---: |
| Wishbone dense | 19.120 | 42.410 |
| Wishbone strided | 721.551 | 2,131.728 |
| Wishbone particles | 27.247 | 45.574 |
| Wishbone field | 20.046 | 31.860 |
| Rust add, 800 MiB per process | 170.103 | 203.399 |
| ndarray add, 800 MiB per process | 174.840 | 242.397 |
| Wishbone add, 800 MiB per process | 175.363 | 229.623 |

## Measurement record

All 247 batches completed. Their 566 processes produced 3,878 checked samples over 374 seconds of batch wall time, including preparation and verification. The highest whole-batch mean CPU use was 11.12 logical CPUs (34.7% of the machine). The 12-CPU affinity cap also applied during shorter bursts.

- CPU affinity covered at most 12 of 32 logical CPUs (37.5%). The isolated runs used the first 1, 4, 8 or 12 entries of `0,2,4,6,8,10,12,14,16,17,18,19`. The first eight entries are distinct performance cores. The last four are efficiency cores. For the load runs each process received one distinct entry. The host was otherwise shared. Clock frequencies and other applications were uncontrolled.
- Linux 7.0.0-56-generic, 30.62 GiB of RAM, Rust 1.100.1, LLVM 23.1.5, x86-64 Linux target, Cargo bench profile with locked dependencies. The default build enabled SSE2. The separate native build used the same flags for all three implementations. Rayon 1.12.0, wide 1.8.0 and ndarray 0.17.2 were used. `MALLOC_ARENA_MAX=2` was set for the timed executables.
- The launcher had a 256 MiB address-space limit. Single benchmarks had a 10.5 GiB address-space limit. Concurrent jobs had 896 MiB each. The combined address-space allowance was 10.75 GiB. The maximum observed sum of benchmark resident sizes was 9.42 GiB (30.8% of RAM), sampled every 50 ms during the concurrent 800 MiB runs. Shared pages can count multiple times. The per-process peak includes setup and validation.
- Every sample prepared fresh inputs, checked the first output, timed a recurring loop and checked its final output. Small correctness checks preceded calibration. Pilot timings informed the step counts for the main comparisons. No pilot timings enter the tables. Seven samples per process were used for the primary and operation breakdown runs. The 800 MiB runs used five samples of twelve steps each. Each group of configurations was shuffled with seed 13900. The min–max ranges describe the observed spread in one process, without independent machine restarts.
- The base executable came from `29ffba8`. The additional operation timings and memory-bandwidth runs used the benchmark extensions in `429bc1f`. Both used identical library sources. No CPU kernels were changed during measurement. Run the [comparison commands](../../contracts/backends.md#collecting-measurements) with the matching revision, flags and worker affinity. For example, `cargo bench --locked --bench compare -- --measure add stream wishbone 8 12 5 summary` selects the eight-worker bandwidth case.

### Recorded files

The accompanying `results.csv` contains one row per benchmark process with CPU affinity, worker count, steps, sample count, median setup and first-use time, recurring range, throughput, peak resident KiB and runtime counters. `samples.jsonl.gz` contains the individual samples and executable digests. Each decompressed line describes one batch. The `config` array directly supplies the seven arguments after `--measure`. Each entry in `runs` contains a process result, its CPU affinity, user and system CPU time and peak resident memory.

| Mode | Scope |
| --- | --- |
| `solo` | Default build, isolated one-worker comparisons for all three sizes, including Wishbone with statistics disabled |
| `scale` | Default build, isolated Wishbone pools of 4, 8 and 12 workers for medium and large cases |
| `load` | Default build, twelve concurrent single-worker processes per large case and backend |
| `simd` | CPU-native build, isolated large cases with one worker and a second Wishbone pass with twelve |
| `detail` | Follow-up with inclusive operation timings for four workloads at one and twelve workers |
| `stream` | Isolated in-place F32 addition over an 800 MiB working set |
| `traffic` | Twelve independent processes, each using an 800 MiB working set |

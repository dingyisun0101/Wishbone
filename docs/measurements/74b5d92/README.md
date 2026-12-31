# Indexed sampling under a 70% device ceiling

[Measurements](../../../README.md#performance-measurements) · [Sampling contract](../../contracts/api/randomness.md) · [Driver](../../../benches/sampling.rs)

At `74b5d92`, automatic placement used the GPU for all four 65,539-entry draws. The [operation counters](placement.txt) show 23 GPU operations per law in each automatic and required GPU process. These comprise the constructor, 11 sequential updates and 11 explicit replays. The separate CPU controls used zero GPU calls.

## Recurring cost

Median microseconds per completed `SAME_OBJ` draw with summary collection. Each mode has two blocks of 11 draws. The last column compares the 12-worker median with the automatic median. It measures the benefit of placement on this machine for this vector length.

| Distribution | CPU × 1 | CPU × 12 | Required GPU | Automatic | CPU × 12 / automatic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard normal F64 | 2,578.79 | 378.80 | 68.10 | 68.25 | 5.55× |
| Uniform F64 on $[0,1)$ | 1,293.74 | 218.91 | 59.46 | 60.47 | 3.62× |
| Uniform I32 on $[-13,53]$ | 1,679.03 | 230.60 | 39.89 | 39.86 | 5.79× |
| Bernoulli with $p=1/4$, U32 | 709.61 | 133.43 | 37.40 | 37.23 | 3.58× |

Both blocks used a new process for each mode. The two automatic block medians were 68.21 and 68.30 µs for normal, 59.88 and 73.06 µs for unit uniform, 39.80 and 39.87 µs for integer uniform, and 37.38 and 37.15 µs for Bernoulli. The 22-sample median alone hides the unit uniform variation. Treat the results as descriptive. There is no independent library control, confidence bound or statistical qualification of a distribution in this study.

## Setup and first use

The two automatic runtime starts took 127.40 and 117.28 ms. CPU × 12 took 0.31 and 0.26 ms. First draws include coordinate construction, collision checks, allocation, first device use and any compilation. Later draws reuse the same axes. Each result is available on the host when timing stops.

| Distribution | First CPU × 12 draw, ms | First automatic draw, ms |
| --- | ---: | ---: |
| Normal | 3.37, 2.71 | 29.25, 29.36 |
| Unit uniform | 2.17, 2.22 | 1.93, 1.95 |
| Integer uniform | 1.97, 2.08 | 10.95, 14.16 |
| Bernoulli | 1.90, 1.92 | 10.63, 10.79 |

For a process starting with the normal workload, the mean extra startup and first-draw cost was about 148 ms. At the measured median saving of 311 µs per subsequent draw, recovering that cost takes roughly 480 further draws. A running application with a configured GPU may already have paid much of that cost. The laws ran in table order and share runtime state.

## Validation and reproduction

The driver branches from fixed seed 731. It checks identity and cursor, compares every timed result to a CPU draw at the same address, and repeats every update with an explicit draw identifier. Validation, serialization and hashing run outside the timer between draws. All uniform and Bernoulli bytes matched across placements. The largest component difference in standard normal samples was $8.882\\times 10^{-16}$, below the test threshold of $10^{-13}$. Normal draws matched bit for bit within each backend. GPU normal sampling is unavailable in strict bitwise mode.

The [raw rows](samples.csv) contain the mode, law, draw, time in nanoseconds, numerical region digest and maximum absolute difference. Draw 0 is the first call for each law. Use the [build and hardware record](env.txt), [resource counters](usage.txt) and [bounded campaign setup](../c7e1d7d/README.md#reproduction). The measurement scope peaked at 55,156,736 host bytes without CPU throttling. The device admitted 88 of 128 units and an 8 GiB numerical budget. The limit applies to allocated execution units. A utilization reading can differ.

Build in a separate bounded scope. Set `EXE` to the path Cargo reports. Use the same resource limits for the complete measurement loop.

```sh
cargo bench --locked --offline --features cuda --bench sampling --no-run
for mode in 1 12 gpu automatic automatic gpu 12 1; do
    "$EXE" "$mode"
done
```

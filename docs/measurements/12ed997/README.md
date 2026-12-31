# Field evolution and public API coverage

Wishbone [12ed997](https://github.com/dingyisun0101/Wishbone/tree/12ed997b7588f216b76bd96ffd3a7232d864c56c) · [Full report](report/README.md) · [API ledger](report/catalog.csv) · [Test results](verification/summary.json)

**Hold the release.** Of 63 cases, the large pointwise map and large checkpoint passed all three timing criteria. At least one criterion failed in 28 cases and 33 remain inconclusive. See the [three timing criteria](../../contracts/release.md#sustained-performance) and the [individual intervals](report/matched.csv). The independent comparison below measures the cost of using Wishbone for a complete calculation. The release criteria also evaluate the fastest fixed Wishbone plan, dispatch and summary collection.

## Evolving a field

Use [`stencil`](../../catalog/calculate-tensor.md#stencil) when the mathematical operation is one simultaneous local update. For this example, the two endpoints keep their values. Each interior entry becomes half the sum of the previous entries immediately to its left and right. Write the sum first to preserve the rounding order.

```rust
use wishbone::{discrete::Boundary, prelude::*};

fn step(x: &mut Tensor<Real, F64, 1>, half: &Scalar<Real, F64>) -> wishbone::Result<()> {
    x.result_in(SAME_OBJ)
        .stencil([Boundary::PRESERVE], |v| {
            v.offset([-1])
                .scalar_addition(v.offset([1]))
                .scalar_multiplication(half)
        })?
        .finish();
    Ok(())
}
```

Pass `scalar!(Real, F64, 0.5)?` by reference after runtime startup. The [benchmark](../../../benches/support/models.rs) constructs this coefficient once. The `field` row expresses the same calculation with two borrowed slices, addition, multiplication and a write to the interior. `convolution` multiplies before summing, which can change floating-point results. `map` is a separate pointwise reflection.

### Standard large field

The table gives median microseconds per step at 131,075 real `F64` entries. Automatic execution includes summary collection. Each profile uses four processes with eleven independent series of 401 updates each. The driver checks the first step and the final field against a separate sequential calculation outside the timed loop. The ratio divides automatic time by the fastest independent median. Brackets show the central 95% of 256 ordered block resamples with reference selection repeated. The final column uses the broader overall criterion.

| Calculation | Automatic | Independent (workers) | Independent time | Ratio [interval] | Overall |
| --- | ---: | --- | ---: | ---: | --- |
| `field` | 10.691 | Rust (12) | 14.046 | 0.761 [0.756, 0.773] | passed |
| `stencil` | 3.955 | Rust (12) | 14.055 | 0.281 [0.280, 0.282] | passed |
| `convolution` | 3.962 | Rust (12) | 13.634 | 0.291 [0.270, 0.296] | passed |
| `map` | 2.927 | Rust (12) | 9.108 | 0.321 [0.319, 0.328] | passed |

All four large calculations passed both overall performance and dispatch. On the explicit update, summary collection cost 6.7% on the fixed CPU plan, with an interval of 4.1–7.3%. This exceeds the 2% limit. For the stencil and convolution the collection intervals straddle the threshold.

At 8,195 entries the explicit update took 3.987 µs against 1.403 µs for ndarray. The stencil took 1.453 µs against 1.634 µs in its own comparison. At nine entries all four Wishbone forms missed the overall criterion. The [per-profile timings](report/profiles.csv) separate setup and first use from these recurring costs.

The [previous qualification](../bc755dd/comparisons.csv) recorded 54.67 µs for the explicit large update and 18.06 µs for the stencil. These observations come from different revisions. Use the independent comparisons within each run to judge relative performance.

### Recurring costs

The [CPU schedule](../../contracts/backends.md#contiguous-cpu-sweeps) keeps contiguous regions on stable workers and uses SIMD for the two-input formula. A reclaimable spare can serve later explicit results. A uniquely owned large field can update in place by saving the neighbors across worker boundaries and delaying stores until each original value has been read. This last optimization requires at least 5 MiB. It applies only to eligible local formulas. The standard large fixture is smaller and uses a separate output.

At 131,075 entries, the [operation medians](report/operations.csv) for the explicit update were 3.62 µs for addition, 2.79 µs for multiplication and 3.18 µs for writing the slice. The stencil carries out one sweep. Across 105,864 operations in the recurring loops, automatic execution reported no new numerical payload reservations, layout changes or transfers. Forced GPU execution with summary collection took 241.83 µs per explicit update and 97.69 µs per stencil. Each step returned 2,097,168 and 1,048,600 bytes to the host respectively.

The [diagnostics](report/diagnostics.csv) used 1, 8, 64 and 512 steps. After dropping each series’ working data, the runtime retained a reusable buffer of 1,048,584 bytes for `field` and 1,048,600 bytes for `stencil`. The initial and final readings matched at all four lengths. These are numerical payload counts. The [process observations](environment.json) include the build and the rest of the benchmark.

### Larger CPU fields

The [separate CPU comparison](sizes/report/README.md) includes the standard large size and three additional lengths. It uses the same arithmetic, checks, sampling and worker ceiling. These extra lengths are outside the release schedule.

| Entries | Calculation | Automatic (µs) | Independent (workers) | Independent (µs) | Ratio [interval] | Overall |
| ---: | --- | ---: | --- | ---: | ---: | --- |
| 524,291 | `field` | 28.104 | Rust (12) | 43.358 | 0.648 [0.644, 0.655] | passed |
| 524,291 | `stencil` | 11.245 | Rust (12) | 43.486 | 0.259 [0.255, 0.262] | passed |
| 1,048,579 | `field` | 66.811 | Rust (12) | 71.613 | 0.933 [0.918, 1.048] | unverified |
| 1,048,579 | `stencil` | 23.908 | Rust (12) | 71.962 | 0.332 [0.327, 0.333] | passed |
| 2,097,152 | `field` | 211.822 | Rust (12) | 105.373 | 2.010 [1.841, 2.030] | failed |
| 2,097,152 | `stencil` | 73.980 | Rust (12) | 104.966 | 0.705 [0.454, 0.956] | unverified |

At the largest length, choose the stencil when the intermediate sums are unnecessary. Its [block medians](sizes/report/spread.csv) were 47.91, 101.75, 100.30 and 47.64 µs. The pooled median falls between the two groups. No observation was dropped. The comparison with independent Rust favors the stencil, while the [interval against the fastest fixed plan](sizes/report/matched.csv) crosses the 1.10 limit. The explicit update takes three passes and is about twice as slow as Rust here.

### CPU worker limits

The additional CPU-only runs compare the same 131,075 entries at different worker ceilings. Each row links to a machine-readable summary. Each independent time comes from that calculation's comparison at the same ceiling. The Rust loop can use Rayon with chunks of 4,096 entries or run serially. The schedule also includes single-threaded ndarray. All times are medians in microseconds per step.

| Ceiling | Explicit | Reference (workers) | Time | Ratio | Stencil | Reference (workers) | Time | Ratio |
| ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| [2](workers/2/summary.json) | 26.512 | Rust (2) | 24.489 | 1.083 | 10.299 | Rust (2) | 24.515 | 0.420 |
| [4](workers/4/summary.json) | 15.796 | Rust (4) | 16.520 | 0.956 | 6.082 | Rust (4) | 16.450 | 0.370 |
| [6](workers/6/summary.json) | 12.411 | Rust (6) | 13.879 | 0.894 | 6.323 | Rust (6) | 14.244 | 0.444 |
| [8](workers/8/summary.json) | 10.796 | Rust (8) | 13.091 | 0.825 | 3.958 | Rust (8) | 12.902 | 0.307 |
| [12](sizes/report/summary.json) | 10.866 | Rust (12) | 13.501 | 0.805 | 4.004 | Rust (12) | 13.512 | 0.296 |

Of the ceilings tested, eight workers gave the lowest medians for both Rust and Wishbone. The explicit update came within 10% of Rust at two workers and ran faster at the other four ceilings. The stencil was faster at every ceiling tested. The CPU-only comparison with twelve workers produced wider intervals than the main campaign, so the overall outcomes for those two repeats are inconclusive.

## Catalog and checks

Both the [verification procedure](verification/summary.json) and the [timed procedure](report/README.md#api-coverage) covered all 817 executable entries in 463 checked scenarios. The [exercise ledger](report/catalog.csv) links each to its receiver and [scenario measurements](report/scenarios.csv). Each reported duration includes the entire checked scenario. A single observation covers each cold runtime startup. Rustdoc verified the remaining 1,345 static declarations. These checks cover the catalog surface. They do not enumerate every possible dtype, shape, argument or backend.

The [Python tests](verification/python.log.gz) passed all 19 checks. Formatting and Clippy passed. The [CPU build](verification/cpu.log.gz) passed 100 tests and the [CUDA build with devices hidden](verification/cuda-hidden.log.gz) passed 124. Their counts overlap. All 18 hardware-dependent tests ran separately as eight [hardware tests](verification/hardware.log.gz) and ten [lower-level probes](verification/probes.log.gz). The [mixed example](verification/mixed.log.gz) and [174 untimed comparison checks](verification/checks.txt) passed. The [verification environment](verification/environment.json) records the commands and return codes.

## Reproduce

Use the [reproduction guide](../../../benches/README.md) with the measured revision. The [environment](environment.json) records the command sequence, binary hashes, resource limits, compiler and lockfile digest. The host used an Intel Core i9-13900KF, an RTX 4090 with driver 580.196.11, NVRTC 12.9.86, cuBLAS 12.8.4.1 and cuSPARSE 12.5.8.93. The toolchain was Rust 1.100.1, Python 3.13.2, NumPy 2.5.3 and Beautiful Soup 4.13.5.

Each run used one external Linux scope limited to 12 logical CPUs (0, 2, 4, 6, 8, 10, 12, 14 and 16–19), 11 GiB of RAM and zero swap. The device profile admitted 88 of 128 units and 8 GiB of numerical VRAM. The commands below assume the same external enforcement and a populated Cargo cache. Omit `--external-limits` to let the helper set the limits, and omit `--offline` when fetching dependencies.

```sh
python3 benches/verify.py --offline --external-limits --hardware
python3 benches/benchmark.py --offline --external-limits --workers 12 --suite all --cuda --diagnostics
python3 benches/benchmark.py --offline --external-limits --workers 12 --cases field stencil --sizes large rows=524291 rows=1048579 rows=2097152
for n in 2 4 6 8
do
    python3 benches/benchmark.py --offline --external-limits --workers "$n" --cases field stencil --sizes large
done
```

To regenerate the report from the [recorded inputs](hashes.json), use the checkout containing this directory. This needs neither Cargo nor a GPU. Repeat with each supplemental directory as the input and a fresh output path. Each directory under `workers/` stores the inputs and `summary.json`. Compare that file with the regenerated summary. The additional CPU runs list the five device entries as pending. The full hardware campaign covers them.

```sh
python3 benches/report.py docs/measurements/12ed997 --output target/replay-12ed997
diff -ru docs/measurements/12ed997/report target/replay-12ed997
```

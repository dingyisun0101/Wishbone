# Pair search and sampling after the memory fix

[Performance studies](../../../README.md#performance-measurements) · [Distance API](../../contracts/api/distance-pairs.md) · [Earlier sampling study](../74b5d92/README.md)

At `9f71fa8` the [pair driver](../../../benches/pairs.rs) matched the complete ordered output of both controls in every trial. The [sampling driver](../../../benches/sampling.rs) matched the earlier replay checks after moving the result reservation ahead of temporary memory. The studies use separate executables and independent fresh processes. Times below are medians in microseconds from two opposite blocks with 11 timed repetitions each. Draw zero measures first use separately.

## Exact distance pairs

| Members | Returned pairs | Wishbone | Rust enumeration | Rust sorted sweep | Wishbone block medians |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 2,011 | 67.54 | 33.52 | 44.91 | 92.79, 35.13 |
| 4,096 | 28,707 | 933.39 | 4,509.42 | 710.17 | 989.31, 873.75 |

At 4,096 members the exact Wishbone search took 1.31 times the time of the specialized sorted Rust control. It ran 4.83 times as fast as exhaustive enumeration. The two 256-member blocks differ substantially. A speed ranking at that size needs more data.

All searches used one CPU worker. For zero-based fixture indices $i$, the two coordinates are $173i \bmod n$ and $11i \bmod 13$. Each search selects $0<d<10$ with I32 components. The direct controls exploit the small integer range to compute exact squared distances in I32. Wishbone checks the representation and derives an exact common scale. Search preparation, enumeration, ordering and output creation are timed. Source construction and full pair comparisons are outside the timer. These fixtures do not measure the arbitrary-precision fallback, graph reconstruction or a cached neighbor list. See the [raw pair timings](pairs.csv).

## Indexed sampling

| Distribution | CPU × 1 | CPU × 12 | GPU | Automatic | Automatic block medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard normal F64 | 2,555.13 | 376.05 | 68.72 | 71.04 | 79.48, 68.90 |
| Unit uniform F64 | 1,292.61 | 217.47 | 60.86 | 60.07 | 59.59, 60.26 |
| Uniform I32 from −13 to 53 | 1,671.95 | 224.12 | 40.43 | 39.66 | 39.72, 39.60 |
| Bernoulli with probability ¼, U32 | 720.70 | 131.28 | 37.50 | 37.60 | 37.66, 37.51 |

Each call produced 65,539 entries. Automatic placement used CUDA for all four laws, as shown by the [runtime counters](placement.txt). The [raw times, digests and errors](samples.csv) include startup and first draws. All checked uniform and Bernoulli samples were identical across modes. The largest absolute normal discrepancy was $8.882\times 10^{-16}$. Each CPU run reproduced the same normal bytes. The automatic and required GPU normal bytes matched each other. These checks concern replay and placement. They do not qualify the laws statistically.

The two automatic starts took 118 and 120 ms and their first normal draws took 29 and 31 ms. With a running GPU the subsequent automatic normal draw saved about 305 µs versus 12 CPU workers. Charging the entire setup and first-draw difference to this workload gives a break-even point near 480 further draws.

## Reproduction

Use the [same resource scope](../c7e1d7d/README.md#reproduction) and [build environment](env.txt). The [group measurements](usage.txt) include both series after building, with a peak of 50,536,448 host bytes. The device partition was 88 of 128 units under a 70% limit. Set each executable variable from the Cargo output. The [transcript checker](../../../benches/check_indexed.py) verifies the recorded schedule, digest agreement, device calls, error limits and pair counts. It also recomputes the recurring medians.

```sh
cargo bench --locked --offline --features cuda --bench pairs --bench sampling --no-run
echo mode,law,draw,ns,sha256,max_abs_error >samples.csv
for mode in 1 12 gpu automatic automatic gpu 12 1; do
    "$SAMPLING" "$mode"
done >>samples.csv 2>placement.txt
echo reverse,n,method,draw,ns,count >pairs.csv
for order in forward reverse; do
    "$PAIRS" "$order"
done >>pairs.csv
python3 benches/check_indexed.py .
```

## GPU reduction schedules

The [schedule analysis](../../../benches/summarize_axes.py) compares the median time of the selected schedule to the smaller of the two schedule medians. The [axis probe](../../../cuda/src/context/axis_probe.rs) compares serial and tree reductions of the same resident inputs. It checks uploads and exact output against independently accumulated small integers. Both F32 and F64 represent those intermediates exactly. For each shape, operation, precision and partition, the probe alternates order and times six rounds after one warm-up, with seven calls per timing.

| Admitted units | Configurations | Selected faster or tied | Selected within 10% | Largest ratio |
| ---: | ---: | ---: | ---: | ---: |
| 88 | 4,128 | 3,834 | 3,990 | 1.81 |
| 24 | 4,128 | 3,851 | 3,959 | 1.77 |

The [breakdown](axes.csv) also separates the calibration and check shapes. On the 88-unit partition the largest miss was an F32 product reduction with 6,339 groups, 432 terms and contiguous width one. The tree took 45.03 µs against 24.85 µs for the serial kernel. Here serial means one thread accumulates a group in order. The GPU can work on multiple groups simultaneously. These ratios compare the two internal schedules. They do not measure end-to-end dispatch overhead. The 24-unit runs deliberately use a smaller partition.

## Completed device-to-host transfers

The [transfer probe](../../../cuda/src/context/download/probe.rs) rotated the order of three paths over nine trials, using a known byte pattern. The staged timing includes copying the received data from pinned memory to ordinary memory. The buffer registration cost of 1.90 ms is separate.

| Bytes | Ordinary, µs | Pinned, µs | Pinned then copied, µs |
| ---: | ---: | ---: | ---: |
| 8 | 3.67 | 3.38 | 3.43 |
| 65,536 | 15.70 | 8.25 | 13.65 |
| 524,288 | 75.22 | 43.29 | 65.57 |
| 1,048,584 | 147.84 | 83.79 | 131.77 |
| 8,388,608 | 712.39 | 640.41 | 1,090.51 |

At 8 MiB, a direct download to pinned memory was the fastest path. A caller requiring an ordinary buffer paid more for the staged copy than for a direct download to ordinary memory. This is a transfer measurement. It excludes serialization and calculation.

## Checks at this revision

The default suite passed 72 tests. The CUDA workspace run passed 95 tests and skipped 17 hardware checks. All 17 passed separately, including seven integration tests and ten release-mode backend probes. The [backend transcript](probes.log.gz) retains results for reduction schedules, downloads, products, transposes and scalar reduction trees. Its [scope counters](probe-usage.txt) include compilation and all ten probes. They show a 768,229,376-byte host peak and zero CPU throttling. The smaller partition is deliberate for comparisons across different resource allocations.

The [test record](validation.txt) contains the names and results from the following commands. The feature configurations overlap, so the counts should be read separately. The release comparison binary also passed [173 untimed checks](checks.txt). The [large workload study](../216165e/README.md) preceded the memory fix and the distance API.

```sh
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --locked --offline --workspace --features cuda --all-targets -- -D warnings
cargo test --locked --offline --workspace --features cuda -- --test-threads=1
cargo test --locked --offline -- --test-threads=1
cargo test --locked --offline --features cuda --test domains --test cuda --test local --test cuda_driver --test value_math --test initialization --test random -- --ignored --test-threads=1
cargo run --locked --offline --features cuda --example mixed
cargo test --locked --offline --release -p wishbone-cuda --lib -- --ignored --test-threads=1 --nocapture >probes.log 2>&1
python3 benches/summarize_axes.py probes.log axes.csv
```

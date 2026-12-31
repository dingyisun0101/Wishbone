# Interval arithmetic and repeated downstream runs at 0e1635f

The [new native path](../../../src/value_math.rs) reduced the time for the 8,193-entry periodic map by 20.5× and reflection by 21.0×. The change is local to CPU interval operations. The [release matrix](../52894fd/README.md) qualifies its own executable. Its performance failures still prevent a release.

## Wrapping and reflection

| Map | Earlier Wishbone, µs | New Wishbone, µs | Direct F64, µs |
| --- | ---: | ---: | ---: |
| Periodic | 2,572.07 | 125.69 | 37.29 |
| Reflection | 2,642.49 | 125.58 | 34.38 |

The [baseline](../63c87f8/moving-summary.csv) used integer arithmetic with a shared binary exponent for every coordinate. For native F32 and F64 with a zero lower endpoint, the fast path reduces the absolute value modulo the period at the original width. It handles negative inputs, the excluded periodic endpoint and parity at exact crossings separately. Interior coordinates retain their original encoding. General intervals and overflowing reflection periods keep the exact path.

The [differential test](../../../src/value_math/intervals.rs) checks both result bits and parity against the arbitrary-precision calculation on finite inputs and compares failure reasons on invalid inputs. It draws 16,384 deterministic pairs for each native width, tests two intervals and both maps, then checks endpoint neighbors, signed zeros, subnormals, nonfinite values and the largest finite values. The [timed summary](moving-summary.csv) uses the same inputs and two orders as the earlier study. The [raw observations](moving.csv) include one initial call and eleven repeated samples per order. The direct loops have a smaller contract for the bounded test values.

## Independent replay

Each block ran four fresh processes. Even blocks ran the reference and then Wishbone at one, six and twelve workers. Odd blocks reversed the order. Each reference trajectory matched the [pinned byte stream](../52894fd/replacement/trajectory.sha256) and each replay compared all 130 fields including the restart. The [replay executable digest](build.txt) matches [63c87f8](../63c87f8/build.txt). The interval change therefore provides no explanation for variation between these replay timings.

| Time per 8,193-member step, µs | Reference | 1 worker | 6 workers | 12 workers |
| --- | ---: | ---: | ---: | ---: |
| Ordered ring | 11.03 | 392.70 | 191.92 | 113.82 |
| Stochastic update | 47.04 | 198.20 | 120.38 | 198.41 |

These are [medians of four process medians](repeats.csv). The twelve-worker ring measurements ranged from 90.81 to 219.07 µs. All four ran substantially faster than the [previous uncached traversal](../52894fd/replacement/timings.csv). The specialized Rust loop and PiP stochastic reference remained faster. Six workers gave the lowest observed median among Wishbone stochastic runs. These four blocks establish neither a universal worker choice nor downstream speed parity.

[Block 0](block-0/timings.csv) · [Block 1](block-1/timings.csv) · [Block 2](block-2/timings.csv) · [Block 3](block-3/timings.csv) · [Repeated checkpoint costs](checkpoint-summary.csv) · [Checkpoint samples](checkpoint.csv)

## Verification and reproduction

The [default suite](default-suite.log.gz) passed 94 tests. The [CUDA-enabled workspace suite](workspace-full.log.gz) passed 117 with device visibility disabled. Of its 18 ignored device checks, the eight Wishbone [hardware tests](i3-hw.log.gz) then passed on the admitted RTX 4090. The ten lower-level probes have [separate results](../9f71fa8/probes.log.gz) on the unchanged `cuda/` tree. The counts overlap across builds. The [mixed example](mixed.txt) reported no second upload, and all [173 small comparisons](checks.txt) passed. Formatting, Clippy on both builds and rustdoc with warnings denied passed. The [final verification scope](final-usage.txt) stayed below its resource ceilings.

```bash
cargo fmt --all --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo clippy --locked --offline --workspace --features cuda --all-targets -- -D warnings
cargo test --locked --offline -- --test-threads=1
CUDA_VISIBLE_DEVICES='' cargo test --locked --offline --workspace --features cuda -- --test-threads=1
cargo test --locked --offline --features cuda --test accuracy --test domains --test cuda --test local --test cuda_driver --test value_math --test initialization --test random -- --ignored --test-threads=1
cargo run --locked --offline --features cuda --example mixed
RUSTDOCFLAGS="-D warnings" cargo doc --locked --offline --no-deps --features cuda
```

Use the [same resource ceilings](../52894fd/README.md#reproduction) as the full campaign. Build the [spatial and replacement benchmarks](../63c87f8/README.md#reproduction) at this revision. Run both moving orders and the split checkpoint workload as shown there. After extracting the [pinned reference](../../../benches/reference/run.sh), set `pip` to its working directory, `replacement` to Cargo's printed executable path and `d` to a fresh output directory. Each block keeps the raw reference and replay CSVs.

```bash
for b in 0 1 2 3; do
    out="$d/block-$b"
    mkdir -p "$out"
    order="0 1 6 12"
    if (( b % 2 )); then order="12 6 1 0"; fi
    for w in $order; do
        if (( w == 0 )); then
            "$pip/target/release/wishbone_reference" "$out/expected.bin" > "$out/reference.csv"
            cmp "$pip/expected.bin" "$out/expected.bin"
        else
            "$replacement" "$pip/expected.bin" "$w" > "$out/replay-$w.csv" 2>> "$out/memory.txt"
        fi
    done
done
PYTHONPATH=benches python3 -c "from evidence import *; repeat_replay(Path('$d'))"
```

Use [the reporting script](../../../benches/evidence.py) from the reporting revision to regenerate the tables from the records.

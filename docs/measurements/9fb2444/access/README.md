# Scalar readback and indexed random words

The [probe](main.rs.txt) compares two ways of reading the same values with Wishbone 0.0.6 on the CPU. The [one-worker](operations-1.csv) and [four-worker](operations-4.csv) measurements used the same revision and host as the [release study](../README.md). The host was shared during this separate test. Small timing differences may reflect scheduling. The release criterion uses independent references in the main campaign.

| Workers | Operation | Items per call | Control, ns/item | Access, ns/item | Time ratio | Control allocations/call | Access allocations/call |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | readback | 65,539 | 0.532 | 0.469 | 0.880 | 0 | 0 |
| 1 | scattered | 257 | 405.125 | 12.639 | 0.031 | 1028 | 0 |
| 1 | scattered | 65,539 | 404.286 | 12.540 | 0.031 | 262156 | 0 |
| 1 | fill | 257 | 17.719 | 4.265 | 0.241 | 6 | 0 |
| 1 | fill | 65,539 | 15.925 | 4.107 | 0.258 | 6 | 0 |
| 4 | readback | 65,539 | 0.281 | 0.281 | 1.000 | 0 | 0 |
| 4 | scattered | 257 | 402.905 | 12.400 | 0.031 | 1028 | 0 |
| 4 | scattered | 65,539 | 401.826 | 12.325 | 0.031 | 262156 | 0 |
| 4 | fill | 257 | 18.054 | 4.255 | 0.236 | 6 | 0 |
| 4 | fill | 65,539 | 4.624 | 1.063 | 0.230 | 6 | 0 |

Times are medians over twelve pairs of batches with alternating order. The last two columns give the median number of allocation and reallocation requests in a separate call after each batch, across all Rust workers. Counting stays off during timing. All 120 measured calls on the access side recorded zero requests. Device memory and foreign allocators are outside this count.

- **Readback** compares direct f64 bit reads with constructing an explicit real scalar from each value and extracting its native bits. Both paths run before startup. The worker count applies only to subsequent random operations. Each process started a CPU runtime once, taking 91.5 and 153.4 µs respectively. These single observations give context for setup.
- **Scattered** compares constructing a typed scalar per word against borrowing one indexed handle per call. A call visits all listed addresses in a nonsequential order with local word ordinals 0 through 6. Each output matched the typed control before timing.
- **Fill** compares creating a typed vector and reading its last element against filling an existing buffer and reading its last element. This includes vector creation and destruction in the control. The two paths answer different ownership needs. Both produce every word, including a partial final item. A separate check compared every element at each length.

Both random workloads use indexed SplitMix64 with seed 17, step 2 and numeric namespace 3. Column `path` is 0 for the control and 1 for the access path. The [summarizer](summarize.py) preserves all pairs when recomputing [the table](operations.csv).

## Reproduce

Use a clean checkout of the [measured commit](https://github.com/dingyisun0101/Wishbone/commit/9fb244418cf14bd7ef5734fce89079ef8d2cc24c) for the dependency. Set `evidence` to the absolute path of this access directory in the checkout containing the measurement files. From the measured checkout root, run the commands under the same resource limits as the main study.

```sh
set -eu
p=target/qualification/operations
mkdir -p "$p/src"
cp "$evidence/main.rs.txt" "$p/src/main.rs"
cp "$evidence/Cargo.toml.txt" "$p/Cargo.toml"
cp "$evidence/Cargo.lock.txt" "$p/Cargo.lock"
cp "$evidence/summarize.py" "$p/"
cargo build --release --locked --manifest-path "$p/Cargo.toml" --target-dir target
for w in 1 4
do
    RAYON_NUM_THREADS="$w" target/release/wishbone-readback-probe "$w" > "$p/operations-$w.csv"
done
python3 "$p/summarize.py"
```

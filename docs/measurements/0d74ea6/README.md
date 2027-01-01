# Wishbone 0.0.5 and Wishbone Physics 0.0.4

[Wishbone 0.0.5](https://crates.io/crates/wishbone/0.0.5), [Wishbone CUDA 0.0.5](https://crates.io/crates/wishbone-cuda/0.0.5) and [Wishbone Physics 0.0.4](https://crates.io/crates/wishbone-physics/0.0.4) were published from [`0d74ea6`](https://github.com/dingyisun0101/Wishbone/commit/0d74ea6a67fc93cede3eb5b92b62335c604b2ac4) under [MITNA-1.1.471](../../../LICENSE). All 21 large workloads passed the [sustained performance criterion](../../contracts/release.md#sustained-performance). The [report](report/README.md) also shows where small workloads and automatic execution still cost extra.

## Migrating an application

The public API has breaking changes. See the [catalog](../../catalog/README.md) for signatures and the [independent application](consumer.rs.txt) for a complete example.

| Task | Current API |
| --- | --- |
| Prepare parameters before startup | `scalar!(Real, F64, value)` accepts an expression of the declared dtype and returns the scalar directly. Unplaced scalar arithmetic can run locally before startup. Arithmetic errors still propagate. |
| Start managed numerical work | Use `Runtime::DEFAULT.start()?` or `config.start()?`. A host that grants resources to individual workloads uses `config.start_managed()?`. |
| Declare an axis | `Axis::new(3, None)` and `Axis::new(&set, Some("mode"))` return an axis directly. Use `Axis::new((&set, [&b, &a]), Some("mode"))?` to check a specific ordering or subset. |
| Interpret a rank-one tensor | `Vector::from_tensor(t)` transfers the tensor. `Vector::borrow(view)` retains the borrow. Matrix and family interpretations still require roles. |
| Borrow data | For an owner `t`, `t.borrow_slice(s)?` reads and `(&mut t).borrow_slice(s)?` permits edits. The receiver also determines access to family members, graph attributes and structural views. |
| Inspect identities and mappings | Use `index.describe().key`, `axis.describe().indices` and `indexer.describe().injective`. Named descriptions keep the source and target axes distinct. |

## Verification and timing

The [verification results](verification.json) include 115 CPU tests, 3 physics tests, 143 tests with CUDA compiled and devices hidden, 10 hardware tests across the two crates, 10 lower-level CUDA probes and 13 guide examples. These configurations overlap. All 174 workload checks passed. The [catalog ledger](report/catalog.csv) covers 890 executable entries in 472 scenarios and 1,601 declarations. The [six physics scenarios](physics.csv) each have 11 measured repetitions.

The [campaign](environment.json) used an Intel Core i9-13900KF, 12 of 32 logical CPUs, a memory ceiling of 11,915 MiB and up to 70% of the units of one RTX 4090. Four blocks produced 2,940 timed runs and 172 additional diagnostic runs. The reported intervals resample complete blocks and select the fastest eligible reference again for each resample.

| Large workload | Automatic time per step | Fastest independent implementation | Time ratio and 95% interval |
| --- | ---: | ---: | ---: |
| Field update | 10.57 µs | 13.22 µs, Rust with 12 workers | 0.800 [0.795, 0.807] |
| Batched double-precision matrix products | 201.73 µs | 196.75 µs, faer with 12 workers | 1.025 [0.991, 1.059] |

The highest upper endpoint across all large workloads was 1.0591, below the 1.10 release limit. The [separate optimization comparison](report/critical.csv) includes Wishbone's own fixed implementations among the eligible references. With the shipping logging threshold, 28 of 63 comparisons passed, 32 failed and 3 were inconclusive. All 21 small cases missed this target. At medium size 8 passed, 10 failed and 3 were inconclusive. At large size 20 passed. The graph workload took 1.53 times the fastest fixed path. With full operation summaries, 26 comparisons passed, 33 failed and 4 were inconclusive.

## Whole-set axis construction

The [axis benchmark](axes.rs.txt) measures creating and dropping an axis on one CPU after the index set already exists. The previous API needed a separate copy of the active identities and a new lookup table. The whole-set constructor shares both. The explicit sequence uses the same identities in the same order while checking membership and uniqueness.

| Members | Previous API at `eb12dab` | Whole set at `0d74ea6` | Explicit sequence at `0d74ea6` |
| ---: | ---: | ---: | ---: |
| 8 | 469 ns | 47.7 ns | 415 ns |
| 1,024 | 51.6 µs | 47.8 ns | 44.1 µs |
| 65,536 | 4.07 ms | 47.8 ns | 3.24 ms |

Each entry is the median of 12 [block averages](axes.csv) after warm-up. Every order of the three constructors occurs twice. Index-set creation, runtime startup and tensor operations are outside this measurement.

## Reproduction and publication

Run the [standard procedure](../../../benches/README.md) on the clean release revision with the [verification settings](verification-environment.json) and [campaign settings](environment.json). To regenerate the tables and repeat the axis comparison from the repository root, use fresh output paths and an offline Cargo cache containing the locked dependencies.

```sh
d=docs/measurements/0d74ea6
python3 benches/report.py "$d" --output target/report-0d74ea6
diff -qr "$d/report" target/report-0d74ea6
bash "$d/axes.sh.txt" target/axes-0d74ea6
```

The regenerated tables matched byte for byte. See the [publication record](qualification.json) for the registry checksums. Each downloaded archive matched its prepared package. The independent application passed with the extracted packages, the pinned registry versions and a fresh resolution of the 0.x dependencies. The default build excluded CUDA. Both CPU and CUDA runs exercised typed inputs, index sets, a mutable vector view, a physics transition, checkpoint restore and a Fourier transform. The three registry guide examples ran successfully. To repeat the pinned checks in an empty project, copy the [manifest](consumer.toml.txt), [lockfile](consumer.lock.txt) and [program](consumer.rs.txt) to `Cargo.toml`, `Cargo.lock` and `src/main.rs`. Run `cargo run --locked` and `cargo run --locked --features cuda`.

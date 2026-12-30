# Grouping adjacent outputs on the CPU

In each step, reduce the first and last axes of a 3 × 131,075 × 4 real F64 tensor. Each output combines twelve values in the same logical order as before. Revision `0fe9707` computes four neighboring outputs together. Three outputs remain at the end of this workload. Their calculation uses the original scalar order. If padded capacity would exceed the budget, the exact-length calculation remains available.

## Results

Each entry is the median recurring time in microseconds per step over 11 samples of 501 steps on twelve workers. The [full table](results.csv) includes two, four and eight workers and the [528 samples](samples.jsonl.gz) include setup, first use and recurring times. The input and reference checks match the [earlier study](../5520e8e/README.md).

| Operation | Before | Grouped | Grouped without statistics | Grouped inside a Rayon pool | Direct Rust |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sum | 52.97 | 39.90 | 38.53 | 32.62 | 33.80 |
| Product | 53.53 | 40.04 | 38.85 | 33.18 | 34.64 |
| Minimum | 53.49 | 38.88 | 37.50 | 32.08 | 34.14 |
| Maximum | 52.59 | 38.63 | 37.74 | 31.81 | 34.19 |

The first three columns use the runtime's private CPU pool. The first two enable summary statistics. Grouping reduced the median by 25–27%. The private pool still costs more than the direct parallel reference. The last two columns run the loop inside the application's Rayon pool. There, ordered Wishbone with summary statistics completed each operation in less time than the direct loop. The difference between these environments includes the handoff between the caller and the worker pool.

## Reproduction

Use the [benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) and [host settings](../1a12319/README.md). The December 30, 2026 runs used up to twelve logical processors of the i9-13900KF. The baseline executable came from `5547f40`. Both builds included the CUDA feature and used only CPU kernels here.

```sh
cargo bench --locked --features cuda --bench compare -- --measure axissum large cpu 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure axissum large wishbone 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure axissum large rust 12 501 11 disabled
cargo test --locked --test partial_reductions
```

The [regression tests](../../../tests/partial_reductions.rs) cover every remainder from zero to three, cancellation with large and small terms, signed zeros, error positions and a budget admitting only the exact output length.

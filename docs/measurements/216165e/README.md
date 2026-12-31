# Large workloads after CUDA sampling integration

[Performance studies](../../../README.md#performance-measurements) · [Three-size baseline](../c7e1d7d/README.md) · [Release criteria](../../contracts/release.md)

**The sustained performance target remains open.** Six of 21 workloads were within 10% of the fastest observed control at `216165e`. These were contraction, checkpoint, dense F32 product, family product, componentwise addition and transpose. These are observed median ratios. They do not establish a release pass or isolate the cost of dispatch and statistics collection.

The [untimed checks](checks.txt) passed 173 configurations. All 362 fresh processes completed the driver's result checks across 181 profiles. Each profile ran in two opposite orders with 11 samples per block. The table gives microseconds per completed recurring step. Each ratio divides the pooled automatic median with summary collection by the fastest tested median with collection disabled. The range uses that same control in each block. A range crossing 1.10 leaves the outcome sensitive to block order.

| Workload | Automatic | Control × CPU workers | Control | Ratio | Block range |
| --- | ---: | --- | ---: | ---: | ---: |
| `dense` | 364.09 | `gpu` × 1 | 239.21 | 1.522 | 1.42–1.65 |
| `strided` | 419.44 | `gpu` × 1 | 232.55 | 1.804 | 1.46–2.33 |
| `sparse` | 22.95 | `rust-stencil` × 12 | 13.38 | 1.715 | 1.71–1.72 |
| `particles` | 292.87 | `rust` × 1 | 218.22 | 1.342 | 1.32–1.38 |
| `field` | 54.26 | `rust` × 12 | 14.88 | 3.646 | 3.55–3.91 |
| `graph` | 0.97 | `cpu` × 12 | 0.66 | 1.459 | 1.43–1.47 |
| `contract` | 26.57 | `cpu` × 12 | 26.47 | 1.004 | 0.99–1.01 |
| `checkpoint` | 1752.33 | `cpu` × 12 | 1734.40 | 1.010 | 0.99–1.02 |
| `map` | 12.13 | `rust` × 12 | 9.15 | 1.326 | 1.24–1.33 |
| `stencil` | 18.06 | `rust` × 12 | 14.04 | 1.286 | 1.29–1.30 |
| `convolution` | 18.24 | `rust` × 12 | 13.54 | 1.347 | 1.34–1.35 |
| `sum` | 24.46 | `gpu` × 1 | 14.64 | 1.671 | 1.67–1.68 |
| `densef32` | 68.70 | `cublas-pinned` × 1 | 62.72 | 1.095 | 1.05–1.19 |
| `batchf64` | 221.27 | `faer` × 12 | 191.54 | 1.155 | 1.13–1.24 |
| `batchmvf64` | 44.10 | `cublas-pinned` × 1 | 32.75 | 1.347 | 1.33–1.37 |
| `family` | 142.45 | `cpu` × 12 | 144.99 | 0.982 | 0.97–1.07 |
| `add` | 36.69 | `cpu` × 12 | 36.90 | 0.994 | 1.02–1.03 |
| `dot` | 36.94 | `cublas-reuse` × 1 | 19.55 | 1.889 | 1.82–1.95 |
| `norm` | 36.44 | `gpu` × 1 | 28.13 | 1.296 | 1.32–1.32 |
| `complexf64` | 961.44 | `gpu` × 1 | 702.14 | 1.369 | 1.34–1.42 |
| `transpose` | 150.78 | `cpu` × 12 | 150.25 | 1.003 | 1.01–1.01 |

The largest gap remains the slice-based field update. The stencil expresses the same mathematical update in one operation and takes about a third of the time. Even the stencil trails its parallel Rust control. The first result stays in the comparison because adopting the stencil requires changing the caller. The sparse stencil control exploits known structure. Checkpoint has no independent implementation here. CPU and GPU placement controls can still change internal plans.

## Reproduction

Use the [bounded baseline procedure](../c7e1d7d/README.md#reproduction) with revision `216165e` and the [recorded executable and lockfile digests](env.txt). Only the large size was repeated in this run. The [resource counters](usage.txt) show a peak of 223,395,840 host bytes with no throttling or memory events. The limits were 12 of 32 logical CPUs, 11 GiB host memory, one device with a 70% unit limit and 8 GiB numerical VRAM. Each profile uses the same workload, operands, operation order and step count as the earlier three-size run.

```sh
"$EXE" --check
python3 benches/campaign.py "$EXE" results.jsonl --workers 12 --sizes large --samples 11 --blocks 2
python3 benches/summarize.py results.jsonl results.manifest.json .
```

The [schedule](results.manifest.json.gz) and [raw samples](results.jsonl.gz) include all results. The [profile summary](profiles.csv) separates preparation, first call and recurring work. The [comparisons](comparisons.csv) retain both block ratios, the observed control and the best independent control where available.

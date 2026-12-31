# Large workloads after per-axis boundaries and scalar functions

[Baseline study](../c7e1d7d/README.md) · [Benchmark plan](../../contracts/benchmark-plan.md)

After the CPU and CUDA expression changes, revision `a8afb93` passed the [173 untimed checks](checks.txt) and all 86 measured runs. The six workloads below exercise existing update, query and reconstruction paths. They do not time the newly added elementary functions, endpoint map construction or mixed boundaries.

| Case | Automatic µs per step | Fastest observed × host workers | Control µs per step | Ratio |
| --- | ---: | --- | ---: | ---: |
| `field` | 55.91 | `rust` × 12 | 14.10 | 3.96 |
| `stencil` | 18.29 | `rust` × 12 | 14.09 | 1.30 |
| `convolution` | 18.27 | `rust` × 12 | 13.53 | 1.35 |
| `map` | 12.14 | `rust` × 12 | 9.23 | 1.32 |
| `graph` | 0.94 | `cpu` × 12 | 0.65 | 1.44 |
| `checkpoint` | 1776.84 | `cpu` × 12 | 1736.11 | 1.02 |

Only checkpoint came within 10% of the fastest tested configuration for that case. It lacks an independent reference. The slice-based field update remains the largest gap. A stencil expresses this particular update as one operation. Its full trajectory passed validation. The two operations have separate rows because changing the caller matters to this comparison.

The [earlier protocol](../c7e1d7d/README.md#reproduction) applies with the same machine, process limits, GPU partition policy and two opposite profile orders. Rebuild at `a8afb93` and use the [updated digests](digests.txt). The [group counters](usage.txt) include the optimized build. Compare those separately from the earlier run-only peak.

```sh
python3 benches/campaign.py "$EXE" results.jsonl --workers 12 --sizes large --samples 11 --blocks 2 --cases field stencil convolution map graph checkpoint
python3 benches/summarize.py results.jsonl results.manifest.json .
```

The [manifest](results.manifest.json.gz) and [samples](results.jsonl.gz) preserve the configuration order. The [profile table](profiles.csv) separates setup, first use and recurring work. The [comparison table](comparisons.csv) includes both block ratios. The results remain descriptive. No release claim follows from these placement controls.

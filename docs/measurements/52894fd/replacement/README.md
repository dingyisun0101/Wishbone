# Downstream comparisons at 52894fd

**The trajectory matched exactly.** At each of one, six and twelve CPU workers, [the Wishbone executable](../../../../benches/replacement.rs) compared 1,065,090 F64 components to an independently written [reference trajectory](../../../../benches/reference/pip.rs). Every byte matched. The two executables have separate dependency graphs. Only the reference imports Physics-in-Parallel (PiP).

## What the check covers

1. Initialize 8,193 values as $(i\bmod 37)/64$ for zero-based $i$. On a ring, form $d_i=-(x_i-x_{i+1})/4$ from the old field, add $d_i$ to the first endpoint and subtract it from the second. Repeat 65 times. The independent Rust loop copies the old field once and applies the contributions in increasing edge order. Wishbone builds an edge family then folds the incidents of each vertex in occurrence order.
2. Continue from the last field for 65 steps of $y_i\gets(y_i+u_i)/2$. The reference uses PiP's indexed SplitMix64 stream at [fae0eb8](https://github.com/dingyisun0101/Physics-in-Parallel/tree/fae0eb8f5161e800924a5bd03590b85c18ebd2d4), seed 731, domain 43, step and zero-based item number. Draw and lane offsets are zero. Wishbone checkpoints the field and stream before stochastic step 32, reconstructs them from parts and continues by explicit step number.
3. Compare every state outside the timer. The [SHA-256 digest](trajectory.sha256) identifies the little-endian trajectory. The byte stream can be regenerated. A mismatch aborts the run at the first different step and component.

## Costs

All times are in microseconds. [Timing summary](timings.csv) separates setup and first use from recurring medians. The deterministic step has 64 recurring samples, the stochastic step 63 after excluding its first call and the restart step. These are diagnostics from single processes. They do not have the four-block uncertainty estimates of the release matrix.

| Recurring unit | Independent reference | 1 worker | 6 workers | 12 workers |
| --- | ---: | ---: | ---: | ---: |
| One ring update | 15.40 | 3,534.46 | 3,286.10 | 3,500.89 |
| One stochastic update | 81.48 | 198.12 | 118.03 | 119.96 |
| 256 endpoint queries | 1,319.61 | 36.41 | 38.09 | 36.14 |
| 8,193 individual replacements | See below | 296.98 | 306.43 | 296.21 |

At twelve workers, initial graph and field preparation took 10,360.50 µs. The first ring step took 3,942.92 µs. The recurring rate was about 2.34 million vertex updates per second. The specialized reference avoids identity lookup, explicit edge storage and general expression evaluation. The measured gap motivated reuse of the endpoint ordering. The stochastic step reached about 68.3 million entries per second. Capturing and restoring took 31.58 and 55.59 µs. The numerical reservation peak was [1,048,720 bytes](memory.txt) at all three worker counts. This counter excludes graph metadata, caller buffers and the reference file.

The lookup control scans the edge list for each query. The table shows the scan from the twelve-worker process. Preparing the index cost 1,201.86 µs, recovered within one 256-query batch at the measured rates. The assignment check applies twelve permutations of 8,193 single edits and compares every bin to a complete recomputation after each pass. The simple overwrite and recount took 4.44 µs at twelve workers. It produces only the final histogram. Wishbone keeps all intermediate histograms queryable.

[Reference](reference.csv) · [One worker](replay-1.csv) · [Six workers](replay-6.csv) · [Twelve workers](replay-12.csv)

## Sampling and distance search

- The [21 prospective tests](../qualification/tests.csv) on 20 indexed draws of 131,072 entries exactly reproduced the [earlier panel](../../38f88cd/README.md). The smallest Holm-adjusted probability was 0.398304. Minimum power for a one percentage point change was 0.999910. [One](../qualification/workers-1.csv), [six](../qualification/workers-6.csv) and [twelve](../qualification/workers-12.csv) workers emitted identical sample bytes. These results cover the specified events only.
- For 65,539-entry draws, [two orders](../sampling/samples.csv) tested one and twelve CPU workers, required GPU and automatic placement. The largest normal discrepancy was $8.882\times10^{-16}$. The exact integer, Bernoulli and unit draws matched across placements. [Device observations](../sampling/placement.txt) confirm actual execution. The [pooled recurring medians](../sampling/summary.txt) were 411.82 µs at twelve workers, 69.25 µs on the GPU and 73.62 µs in automatic mode for normal draws.
- [Distance results](../sampling/pairs.csv) matched enumeration and an independent sorted sweep in canonical order. For 256 points the three medians were 94.54, 41.78 and 64.52 µs respectively. For 4,096 points they were 943.92, 4,612.21 and 715.80 µs. The Wishbone blocks differed substantially at 4,096 points. Include both orders when interpreting the pooled median.

## Reproduction

Use the [release campaign limits](../README.md) and CUDA library paths. The pinned reference needs its vendored dependencies and `docs/PAIRING.md`. The original run supplied that file in the extracted tree. The [replay script](../../../../benches/reference/run.sh) includes it automatically from revision `23640ae` onward. Use a fresh target directory. Build with the ordinary release benchmark profile and `WISHBONE_MEASURE` unset. Set `replacement`, `qualification`, `sampling` and `pairs` to the corresponding executable paths printed by Cargo.

```bash
cargo bench --features cuda --locked --offline --no-run \
  --bench replacement --bench qualification --bench sampling --bench pairs
d=target/recheck
mkdir -p "$d"/{sampling,qualification}
bash benches/reference/run.sh ../Physics-in-Parallel "$d/pip" "$replacement" "$d/replacement"
PYTHONPATH=benches python3 -c 'from pathlib import Path; import evidence; evidence.replay(Path("target/recheck/replacement"))'
for n in 1 6 12; do
    "$qualification" "$n" "$d/qualification/$n" > "$d/qualification/workers-$n.csv"
done
python3 benches/qualification.py "$d/qualification/"{1,6,12} > "$d/qualification/tests.csv"
echo mode,law,draw,ns,sha256,max_abs_error > "$d/sampling/samples.csv"
for w in 1 12 gpu automatic automatic gpu 12 1; do
    "$sampling" "$w" >> "$d/sampling/samples.csv" 2>> "$d/sampling/placement.txt"
done
echo reverse,n,method,draw,ns,count > "$d/sampling/pairs.csv"
for order in forward reverse; do "$pairs" "$order" >> "$d/sampling/pairs.csv"; done
python3 benches/check_indexed.py "$d/sampling"
```

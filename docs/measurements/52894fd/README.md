# Release campaign at 52894fd

**Hold Wishbone 0.0.1.** The four-block campaign finished all 2,424 checked processes. Each of the 606 profiles produced 44 validated samples. The 63 sets of matched CPU controls agreed on their audited execution plans. Performance failed the [release criteria](../../contracts/release.md). The [downstream trajectories](replacement/README.md) passed byte comparison separately.

## Outcome by size

Each cell lists **passed / failed / unverified**. Each size has 21 cases. The [per-case results](matched.csv) include ratios and 95% block intervals. The [change table](change.csv) compares the [previous executable](../7cfe8d4/README.md). These are separate campaigns on one host.

| Criterion | Maximum ratio | Small | Medium | Large | Total |
| --- | ---: | --- | --- | --- | --- |
| Automatic with summary / fastest eligible fixed workload | 1.10 | 1 / 18 / 2 | 6 / 8 / 7 | 6 / 13 / 2 | 13 / 39 / 11 |
| Fixed CPU / direct checked kernel path | 1.05 | 0 / 3 / 18 | 4 / 5 / 12 | 10 / 1 / 10 | 14 / 9 / 40 |
| Summary / disabled on fixed CPU | 1.02 | 0 / 3 / 18 | 4 / 3 / 14 | 9 / 3 / 9 | 13 / 9 / 41 |

The [support table](support.csv) names independent implementations by workload and size. The graph query and checkpoint paths have no device comparison. Checkpoint results compare the full protocol against fixed Wishbone only. An equivalent independent checkpoint implementation is unverified. The dispatch and collection controls isolate the CPU execution path. Separate GPU telemetry includes placements and transfers.

## Large cases

Times are recurring medians per step in microseconds. The [profile data](profiles.csv) also reports startup, first use, preparation, observed participation, throughput, transfers, reservations and host memory. [Complete comparisons](comparisons.csv) include the fastest eligible control and the number of steps to recover preparation plus first-use cost.

- **Complex F64 product.** The scheduling change reduced the time from 950.25 to 710.84 µs, a 25.2% improvement. The fixed GPU path took 702.28 µs. The overall ratio was 1.0122 with interval 1.0120 to 1.0123. All 53 recurring products used the GPU. A typical timed sample uploaded 4,749,360 bytes in total and returned 126,019,584 bytes. The ordinary real F64 product stayed on the CPU and took 283.41 µs against 242.58 µs on the GPU.
- **Field update.** The explicit slice formulation took 54.37 µs against 13.56 µs for the parallel Rust loop. Median operation times per step were 20.60 for addition, 14.12 for multiplication and 17.48 for writing back the interior. The stencil took 18.06 µs against 13.52 µs. Convolution took 18.13 µs against 14.28 µs. These timings keep the materialization and write costs of the explicit operations visible.
- **Summation and dot product.** Automatic summation took 24.60 µs against 14.73 µs on fixed GPU. A typical 101-step interval used the device 86 times and uploaded 8,388,632 bytes. The dot product used it 98 times with 16,777,264 bytes uploaded and took 36.95 µs against 19.27 µs for the pinned cuBLAS control. The comparison charges transfers made during the switch.
- **Checkpoints.** Capture, integrity verification, restoration and the first mutation took 1,742.93 µs against 1,743.08 µs. The small median difference implies 429 steps to recover the extra setup and first use. This estimate is sensitive to run-to-run variation.

## Stability and worker counts

All 21 [large automatic workloads](stability.csv) recorded zero committed layout changes at 1, 8, 64 and 512 steps. The peak numerical payload for each workload stayed constant across all four lengths. The highest process RSS was 352,788,480 bytes. The [scope](sweep-usage.txt) peaked at 1,693,044,736 bytes across compilation, comparison and both sweeps. A constant payload peak alone cannot establish the absence of transient packing or copies inside external libraries.

In the [fixed CPU sweep](workers.csv), twelve admitted workers were fastest for 13 cases, six for six cases and one for two cases. The large complex F64 product took 5,762.02, 1,143.75 and 893.98 µs, respectively. The worker audit observes Wishbone scheduling and may see only the caller when a numerical library distributes work internally. These sweeps used one process with eleven samples per configuration. See the [stability samples](stability.jsonl.gz) and [worker samples](workers.jsonl.gz).

The [mixed example](mixed.txt) used a GPU matrix–vector product followed by a CPU scalar multiplication. The first pass uploaded 786,576 bytes and the next uploaded zero. Both returned 786,504 bytes. The CPU steps reported zero transfers.

## Reproduction

The [build record](build.txt) contains the source revision, binary and lockfile digests, compiler, CPU affinity, device and driver. The host was a Core i9-13900KF. The library search path supplied NVRTC 12.9.86, cuBLAS 12.8.4.1 and cuSPARSE 12.5.8.93. The [lockfile](../../../Cargo.lock) pins the Rust libraries. The RTX 4090 admitted 88 of 128 multiprocessors (68.75%) and 8 GiB of numerical storage. The scope allowed 12 of 32 logical CPUs, 11 GiB of RAM and no swap. The unit ceiling describes admitted hardware. Driver utilization is a separate measure.

The [173 small checks](checks.txt) preceded the [recorded order](results.manifest.json.gz). The [raw samples](results.jsonl.gz) use four complete process blocks with reversed order in alternate blocks. The [prespecified analysis](../../contracts/benchmark-plan.md#prospective-matched-campaign) recalculates the fastest eligible reference in each of 256 ordered resamples. Intervals crossing a limit are unverified. Four blocks cannot resolve every small overhead. Summary controls use the same typed operations, layout, checked publication and numerical kernels. The independent audit runs outside the interval.

Use a fresh output directory and the printed executable from the measured revision. Make NVRTC, cuBLAS and cuSPARSE available through the library search path. Run the commands inside the process scope described above.

```sh
export WISHBONE_MEASURE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=8
cargo bench --locked --offline --features cuda --bench compare --no-run
# Set EXE to the path Cargo printed.
"$EXE" --check
python3 benches/campaign.py "$EXE" results.jsonl --workers 12 --samples 11 --sizes small medium large --blocks 4 --matched
python3 benches/matched.py results.jsonl results.manifest.json .
python3 benches/stability.py "$EXE" stability.jsonl --workers 12
python3 benches/worker_sweep.py "$EXE" .
```

To regenerate the tables from archived inputs, use `benches/matched.py` with the compressed run and manifest files. Run `python3 benches/evidence.py docs/measurements/7cfe8d4 docs/measurements/52894fd` from the reporting revision for the stability, support, change and replay tables.

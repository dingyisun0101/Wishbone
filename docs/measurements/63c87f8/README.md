# Downstream implementation and measurements at 63c87f8

**The two trajectories match, including the restart.** The [reference executable](../../../benches/reference/pip.rs) regenerated exactly the [same trajectory](replacement/trajectory.sha256) as [52894fd](../52894fd/replacement/README.md). Wishbone compared all 1,065,090 F64 values per worker configuration. The change to graph traversal preserves the bits and reduces the recurring cost. The release decision remains [on hold](../../contracts/release.md).

## Repeated graph updates

The [new traversal](../../../src/neighborhood.rs) reuses immutable memberships and one incidence order for all directions. Changing the direction filters occurrences in place. A successful edit invalidates the plan. A failed edit preserves it. Workspace reservations allow eviction under pressure. A smaller block size lets more workers participate in the 8,193-vertex fixture.

| CPU workers | Earlier ring step, µs | New ring step, µs | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 3,534.46 | 391.64 | 9.0× |
| 6 | 3,286.10 | 126.07 | 26.1× |
| 12 | 3,500.89 | 143.19 | 24.4× |

Each [recurring median](replacement/timings.csv) covers 64 ring updates after first use. At twelve workers, preparing the field and graph cost 7,705 µs and the first step cost 3,095 µs. The direct reference loop took 23.07 µs per recurring step. The optimized traversal retains 786,600 counted numerical bytes with the graph alive, up from 196,696. The [peak](replacement/memory.txt) fell from 1,048,720 to 786,600 bytes. [Eviction and edit tests](../../../tests/visit_plans.rs) check release of this reservation. Caller storage, identity metadata and the reference trajectory lie outside these counters.

The stochastic step at twelve workers took 335.70 µs against 115.67 µs in the pinned PiP process. The earlier run took 119.96 and 81.48 µs respectively. Both observations are retained. These single-process measurements are sensitive to host load. They do not isolate a change in stochastic execution. See the [reference](replacement/reference.csv), [one-worker](replacement/replay-1.csv), [six-worker](replacement/replay-6.csv) and [twelve-worker](replacement/replay-12.csv) records.

## Random sampling

All 20 scalar and seven joint draws of 131,072 groups matched across one, six and twelve workers. The [scalar panel](qualification/tests.csv) reproduced the previous 21 results. The [joint panel](joint/tests.csv) followed the [ten prespecified comparisons](../../contracts/randomness-checks.md#prospective-joint-sampling-experiment). No hypothesis was rejected at familywise error 0.01. Minimum power for a one percentage point displacement was 0.999984. The [observed covariances](joint/diagnostics.txt) were 0.498206 and −0.997055 against 0.5 and −1. The maximum error in the squared length of a three-dimensional direction was $6.67\times10^{-16}$ or less. These tests have limited sensitivity to other events, extreme tails and smaller biases.

The initial harness at `ae2dae2` stopped at draw 2 when it reused a live rank-two stream for a rank-one result. The runtime rejected the mismatch. The corrected harness opens the same seed and branch independently for each rank and retains the original seven distinct draw indices. The two existing draws were compared byte for byte with the rerun. No statistical outcomes or seeds were discarded.

## Moving points and formulas

Each pass changes one coordinate of one eighth of the members. The [individual observations](moving.csv) separate the edits from a full search. At 4,096 points Wishbone took 99.69 µs to write 512 components individually. The search took 1,201.00 µs against 4,510.51 µs for enumeration and 981.35 µs for a sorted sweep. At 256 points it took 63.73 µs against 32.57 and 49.37 µs. The 8,193-entry formula took 22.92 µs against 6.28 µs. Wrapping took 2,572.07 µs and reflection took 2,642.49 µs. Their bounded direct F64 controls took 39.23 and 34.13 µs. Those controls are suitable for these dyadic test values. They do not establish accuracy at general interval endpoints.

The [summary](moving-summary.csv) pools eleven repeated measurements in each of two orders. [Numerical memory](moving-memory.txt) peaked at 557,056 bytes. Every resulting pair and every scalar output was checked outside the timer.

## Compatible and supplied checkpoint regions

At 262,147 F64 entries, all twelve captures shared the source buffer. After verification and reconstruction, all twelve compatible regions still shared storage. Supplying separately allocated bytes used the decoding path and none shared the working buffer. The [per-stage measurements](checkpoint.csv) exclude external I/O. Each [reported median](checkpoint-summary.csv) excludes the first measurement. The fixture checks every value before and after the first update. It captures the restored value to inspect sharing, so the stage times do not sum to the end-to-end workload time.

| Buffer | Capture, µs | Caller copy, µs | Verify, µs | Rebuild, µs | First update, µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared | 835.35 | 0 | 836.76 | 1.39 | 110.49 |
| Supplied bytes | 835.23 | 67.87 | 839.67 | 2,025.30 | 96.91 |

## Memory audit

The [84 checked runs](stability.csv) used the ordinary release build after the [small checks](checks.txt). For every large workload and horizon, the numerical bytes retained after the first sample stayed constant for the next ten. No monitored call reported a capacity wait or a layout conversion. The maximum numerical host payload was 18,879,240 bytes. Peak process RSS reached 353,275,904 bytes. The [process scope](build.txt) reached 5,096,697,856 bytes including builds, with no memory limit events.

The [raw samples](stability.jsonl.gz) report 88 admitted GPU units and 8 GiB device capacity. The largest managed device workspace was 22,020,864 bytes in the dot product. The [device allocator](../../../cuda/src/context.rs) grows this buffer only when needed and frees the previous allocation before increasing capacity. The final capacity used therefore captures its high-water mark on a successful run. Driver and library metadata are outside that counter.

After 512 steps the host budget retained 1,048,600 bytes for each of stencil and convolution, 594,432 for dense F32 and 2,377,728 for complex F64. Other cases returned to zero on the host. These reservations include reusable output and transfer buffers. The measurements establish bounded use for the tested inputs and step counts. They do not exclude transient private packing by an external library.

## Downstream coverage

The numbers follow the [24-entry Physics-in-Parallel inventory](../../contracts/pip-coverage.md). “Checked” refers to the listed test domain. “Caller” identifies composition in an application. “Partial” marks remaining differences or qualification limits. A successful component check does not establish end-to-end performance parity.

| # | Capability | Outcome and evidence |
| ---: | --- | --- |
| 1 | Scalar arithmetic and conversion | Checked [native precision](../../../tests/native_precision.rs) and [failure order](../../../tests/domains.rs). Complex-to-real extraction requires a component choice. |
| 2 | Real and complex elementary functions | Partial. [FP8 enumeration](../../../src/value_math/fp8.rs), [target vectors and branch cuts](../../../tests/accuracy.rs) and [real-valued magnitude maps](../../../tests/value_math.rs) passed. Other floating domains have sampled coverage. |
| 3 | Real scalar functions | Checked [roots, rounding, intervals and exceptional operands](../../../tests/value_math.rs). Higher-precision scratch does not change the selected dtype. |
| 4 | Tensor creation, indexing and maps | Checked [formula construction](../../../tests/initialization.rs), [slice writes](../../../tests/slices.rs) and [index mapping](../../../tests/mapping.rs). The moving-point experiment times construction separately. |
| 5 | Tensor sums, dot products and transforms | Checked [contractions](../../../tests/contractions.rs), [conjugation](../../../tests/complex_dot.rs), [ordered reductions](../../../tests/ordered_reductions.rs) and [transforms](../../../tests/transforms.rs). |
| 6 | Matrix arithmetic and products | Checked [matrix and vector products](../../../tests/objects.rs), [batches](../../../tests/matrix_batches.rs), [sparse plans](../../../tests/sparse_plans.rs) and the [release comparisons](../52894fd/comparisons.csv). |
| 7 | Structured matrices | Checked [triangle and skew declarations](../../../tests/structured.rs), [independent member changes](../../../tests/member_properties.rs) and [recovery](../../../tests/roundtrip.rs). |
| 8 | Vector lists | Checked [family operations](../../../tests/family_members.rs) and [reordered fields](../../../tests/particles.rs). Shared factors pair by identity. |
| 9 | Vector geometry | Checked [cross products](../../../tests/geometry.rs). The caller forms the bilinear exterior product by subtracting [two complex outer products](../../../tests/downstream.rs). |
| 10 | Lengths and directions | Checked [normalization and zero-length rollback](../../../tests/geometry.rs) and [large reductions](../../../tests/long_norm.rs). A zero direction is undefined and must be excluded explicitly. |
| 11 | Discrete geometry and point selection | Caller. [Integer subdivisions](../../../tests/downstream.rs) include 5 to 3, the singleton, unchanged length and an extent above exact binary64 integer coverage. |
| 12 | Finite differences | Checked [per-axis boundary rules](../../../tests/local.rs), [sparse inputs](../../../tests/sparse_stencil.rs) and independent timings for slices, stencils and convolution. |
| 13 | Continuous boundaries | Checked [strict crossing parity and rounding](../../../tests/value_math.rs) on CPU. The [moving-point study](moving-summary.csv) includes exact dyadic inputs for wrapping and reflection. General device coverage is unverified. |
| 14 | Candidate pairs and distances | Checked [enumeration, labels, changes and restore](../../../tests/distance_pairs.rs) and two direct search implementations after caller updates. |
| 15 | Interaction topology | Checked [record round trips](../../../tests/graphs.rs), [transactional edits](../../../tests/graph_edits.rs) and [endpoint uniqueness](../../../tests/endpoints.rs). |
| 16 | Neighbor reductions | Checked [20,003 vertices](../../../tests/neighborhood.rs), [mixed traversals and eviction](../../../tests/visit_plans.rs) and the ring trajectory. |
| 17 | Counted assignments | Checked [30,942 ordinary and 39,366 grouped replacements](../../../tests/histograms.rs), capacity and recovery. The trajectory fixture also checks every bin against full recounts. |
| 18 | Sampling and stochastic updates | Partial. [Exact generator tests](../../../tests/generators.rs), [finite measures](../../../tests/finite.rs), [joint cases](../../../tests/joint.rs), [conditional kernels](../../../tests/conditional.rs), statistical panels and the PiP trajectory cover the stated cases. Raw triples, radial increments and a dedicated parallel iterator remain outside this measured set. |
| 19 | Heterogeneous records | Caller. [Grouped family edits](../../../tests/families.rs) and [borrowed members](../../../tests/borrowed_objects.rs) preserve field types. Applications enforce cross-field constraints. |
| 20 | Pair contributions | Checked all 7,776 [three-vertex combinations](../../../tests/contributions.rs), bitwise, both inline and through edge families. The reference workload separately exercises shared endpoints. Model-specific coefficient laws remain caller choices. |
| 21 | Explicit and semi-implicit updates | Caller. [Both update orders](../../../tests/downstream.rs) give the same velocity and distinct positions, preserve the excluded member and check a weighted squared norm. |
| 22 | Representation and prepared evolution | Caller. [Simultaneous assignment](../../../tests/downstream.rs) reads both old values. [Count capacity](../../../tests/histograms.rs) checks the population bound. No automatic dtype selection occurs. |
| 23 | Thread participation and access | Checked [runtime controls](../../../tests/runtime.rs), [worker counts](../52894fd/workers.csv), [typed borrowed access](../../../tests/borrowed_objects.rs) and [cross-worker resume](../../../tests/downstream.rs). |
| 24 | Serialization and recovery | Checked [byte integrity](../../../tests/codec.rs), [independent versus shared owners](../../../tests/aliases.rs), [graph dependencies](../../../tests/graph_checkpoint.rs) and [checkpoint costs](checkpoint-summary.csv). The application transports the parts. |

## Reproduction

Use the [original process ceilings](../52894fd/README.md#reproduction) and a clean output directory at `63c87f8`. The [build log](build.txt) includes the executable identities and memory counters for the complete checks and memory audit. The [downstream scope](follow-usage.txt) covers compilation and measurement of the additional benchmarks. Leave `WISHBONE_MEASURE` unset for this audit. Run the [baseline commands](../52894fd/replacement/README.md#reproduction) to obtain the separate reference and scalar panel and set the four executable paths. The additional steps below emit the joint, spatial, checkpoint and stability results. Input directories are assumed to be fresh.

```bash
mkdir -p "$d/joint"
for w in 1 6 12; do
    "$qualification" "$w" "$d/joint/$w" joint > "$d/joint/workers-$w.csv"
done
python3 benches/qualification.py --joint "$d/joint/"{1,6,12} > "$d/joint/tests.csv"
"$replacement" --checkpoint 12 > "$d/checkpoint.csv"
"$pairs" forward moving > "$d/moving.csv"
"$pairs" reverse moving > "$d/backward.csv"
tail -n +2 "$d/backward.csv" >> "$d/moving.csv"
cargo bench --locked --offline --features cuda --bench compare --no-run
# Set EXE to the compare executable printed by Cargo.
"$EXE" --check
WISHBONE_MEMORY_AUDIT=1 python3 benches/stability.py "$EXE" "$d/stability.jsonl" --workers 12
PYTHONPATH=benches python3 -c "from evidence import *; d=Path('$d'); breakdown(d); steady(d/'stability.jsonl',d)"
```

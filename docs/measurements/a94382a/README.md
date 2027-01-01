# Wishbone 0.0.2 and Wishbone Physics 0.0.1

All three crates were published under [MITNA-1.1.471](../../../LICENSE) from clean revision `a94382a7c1a7341d862ef721e33a839279330e63`. Downloaded registry archives matched the local publication archives byte for byte. The [publication record](qualification.json) lists the SHA-256 checksums.

| Package | Role |
| --- | --- |
| [wishbone 0.0.2](https://crates.io/crates/wishbone/0.0.2) | Immediate numerical operations, spatial searches, statistics, calibration, managed resource grants and serialization |
| [wishbone-cuda 0.0.2](https://crates.io/crates/wishbone-cuda/0.0.2) | Optional NVIDIA backend including F64 pair geometry and full complex F32 and F64 Fourier transforms |
| [wishbone-physics 0.0.1](https://crates.io/crates/wishbone-physics/0.0.1) | Particle and chain dynamics, baths, persistent interactions, impulses, discrete populations and restart |

The [migration guide](../../contracts/immediate.md) describes the immediate equivalents and execution limits. Physical models share the application's runtime. Model construction, host callbacks and topology management remain host responsibilities. The tests do not establish equivalence for every possible historical workload, dtype or device.

## Correctness and replay

The [verification record](verification.json) includes 107 core and three physics checks without CUDA, 135 checks with the device hidden, nine numerical hardware tests, one physics hardware test, ten CUDA probes and all 174 independent workload checks. Profiles overlap. The numerical catalog has 2,443 entries including 894 executable entries in 473 scenarios. The [physics catalog](../../../physics/docs/catalog.md) maps 60 methods to six checked and timed scenarios.

The [independent chain test](../../../physics/tests/chain_reference.rs) compared F64 positions, velocities and energy exactly through step 64 at one, three and 257 sites and two coupling constants. The hardware test compared both FFT directions against CPU at lengths 128 and 257. It compared all 257 displacement and distance records exactly in open and periodic cells. The physics device test compared the field implementation with the particle implementation. These checks use distinct tolerances where specified in the tests.

The [PiP reference](../../../benches/reference/pip.rs) produced identical trajectory bytes in four blocks. At each worker count, each replay checked 1,065,090 F64 values across two 8,193-member trajectories, including a stochastic restart. This verifies the specific ring and stochastic calculations at `fae0eb8`. Dedicated direct loops remained faster than the Wishbone compositions in both cases.

| Median recurring step (µs) | Reference | 1 worker | 6 workers | 12 workers |
| --- | ---: | ---: | ---: | ---: |
| Ordered ring | 10.83 | 383.12 | 127.95 | 122.11 |
| Stochastic update | 84.90 | 199.29 | 130.58 | 187.03 |

Each cell is a [median across four independent process medians](replay/repeats.csv). The reference uses a direct loop for the ordered ring and PiP for stochastic draws. The report excludes initialization and the stochastic restore step from recurring time. The [earlier comparison](../0e1635f/README.md#independent-replay) describes the execution order.

## Timing decision

**All 21 large workloads passed the [sustained performance criterion](../../contracts/release.md#sustained-performance).** Each upper interval bound stayed within 1.10 times the fastest eligible independent reference. Automatic placement and critical-only summaries took 10.54 µs per field update versus 13.33 µs for 12-worker native Rust. The ratio was 0.791 with a complete-block interval of 0.786–0.801. This comparison measures a field update, separate from the trajectory replays above.

The [complete report](report/README.md) covers 2,940 timed processes and 172 diagnostics. Across three sizes with full diagnostic summaries, the overall optimization target had 27 passes, 34 failures and two inconclusive comparisons. Dispatch and logging still have measurable overhead. The [model timings](physics.csv) include validation and fixture construction. They give a regression baseline without making independent performance claims for the physics models.

The earlier development run at `ee3507b` had 20 sustained passes and an inconclusive field result. Its slowest field block reached 18.54 µs. A validator hardcoded to version 0.0.1 initially rejected that run. Replaying the same records using the archived catalog version recovered the comparison. The complete release run used a separately frozen revision and recorded its package version at startup. No development samples were used to qualify the release.

## Reproduce

Follow the [standard commands](../../../benches/README.md) at the release revision with the [verification settings](verification-environment.json) and [campaign settings](environment.json). The host used 12 of 32 logical CPUs, an 11,915 MiB process group memory ceiling, and a 70% GPU unit limit on one RTX 4090. The CUDA runtime needs cuFFT for the complex transform checks. The host provided NVRTC, cuBLAS, cuSPARSE and nvJitLink as well.

To regenerate the tables from the checked-in evidence, run these commands from the repository root with fresh output paths.

```bash
d=docs/measurements/a94382a
python3 benches/report.py "$d" --output target/release-report
diff -qr "$d/report" target/release-report
cp -r "$d/replay" target/replay-report
PYTHONPATH=benches python3 -c 'from evidence import Path, repeat_replay; repeat_replay(Path("target/replay-report"))'
diff -qr "$d/replay" target/replay-report
```

Both comparisons passed when the records were archived. To repeat the registry check, create a separate Cargo project using the [consumer manifest](consumer.toml.txt), [locked dependencies](consumer.lock.txt) and [main program](consumer.rs.txt). The default build excluded wishbone-cuda. Both `cargo run --locked` and `cargo run --locked --features cuda` verified a transition, snapshot restore and complex Fourier transform. Registry documentation built locally with warnings denied under both profiles.

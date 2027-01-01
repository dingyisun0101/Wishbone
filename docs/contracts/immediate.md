# Immediate numerical execution and physical models

## Scope

The comparison uses PiP 4.2.0-alpha and fae0eb8, staged-compute 0.5.3, staged-math 0.8.0 and staged-physics 0.6.0. Test mathematical capabilities at the public boundary. Deferred graphs, compilation, generated method names and legacy archive readers are outside this contract. Keep domain and component dtype explicit. A change in precision or a failed operation must be visible to the caller.

## Hosts

A standalone process starts the ordinary runtime once. A scheduler starts one managed runtime with a fixed capacity. A task requests a fixed CPU count, numerical RAM and optionally one of the admitted GPU partitions. The device partition is exclusive and includes the units and VRAM established at process startup. No GPU request means CPU only. No grant can exceed the process capacity. The host can attach a transferable admission guard. All calls of a task share its policy, statistics, counters and worker permits. Returned owners and retained payloads keep the grant alive. Releasing the final owner returns capacity even after a panic. A managed process rejects unscoped numerical calls.

The host chooses the study, tasks, seeds, sampling schedule and persistence. Wishbone owns random addresses, numerical operations and in-memory serialization. For restart, bind the archive to its exact Wishbone version and schema, validate it, obtain a fresh allocation and resume at the next uncommitted step.

## Acceptance

Compare the release with independent formulas, generator vectors, reference trajectories, scalar error bounds and recorded steady costs. Verify nontrivial calls of each new API and report missing backend coverage explicitly. Reproduce the catalog and qualify clean release archives before publishing. A successful round trip or one hardware configuration alone cannot establish full parity.

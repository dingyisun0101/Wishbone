# Immediate numerical execution and physical models

## Scope

The comparison uses PiP 4.2.0-alpha and fae0eb8, staged-compute 0.5.3, staged-math 0.8.0 and staged-physics 0.6.0. Test mathematical capabilities at the public boundary. Deferred graphs, compilation, generated method names and legacy archive readers are outside this contract. Keep domain and component dtype explicit. A change in precision or a failed operation must be visible to the caller.

## Hosts

A standalone process starts the ordinary runtime once. A scheduler starts one managed runtime with a fixed capacity. A task requests a fixed CPU count, numerical RAM and optionally one of the admitted GPU partitions. The device partition is exclusive and includes the units and VRAM established at process startup. No GPU request means CPU only. No grant can exceed the process capacity. The host can attach a transferable admission guard. All calls of a task share its policy, statistics, counters and worker permits. Returned owners and retained payloads keep the grant alive. Releasing the final owner returns capacity even after a panic. A managed process rejects unscoped numerical calls.

The host chooses the study, tasks, seeds, sampling schedule and persistence. Wishbone owns random addresses, numerical operations and in-memory serialization. For restart, bind the archive to its exact Wishbone version and schema, validate it, obtain a fresh allocation and resume at the next uncommitted step.

## Acceptance

Compare the release with independent formulas, generator vectors, reference trajectories, scalar error bounds and recorded steady costs. Verify nontrivial calls of each new API and report missing backend coverage explicitly. Reproduce the catalog and qualify clean release archives before publishing. A successful round trip or one hardware configuration alone cannot establish full parity.

## Choosing an implementation

Use [Calibration](../catalog/runtime.md#calibration) once for a set of explicit, scientifically interchangeable alternatives. The application filters hard requirements, chooses priorities and defines the cases. An alternative may include a device, dtype or implementation. Choosing it never converts existing values. The selector ranks the highest priority candidates by the sum of setup time and per-step cost times run length over the entire sweep. Complete estimates avoid trial execution. Missing estimates trigger a common protocol with disposable fixtures and a wall-time limit checked between calls. Trial closures must finish their work before returning. A single closure cannot be preempted.

A [state transition](../catalog/types.md#state) computes a proposed aggregate from an immutable input, validates it and commits once. Preserve the old state on any failure. Use indexed draws when external random cursor advancement would otherwise make a failed proposal observable. A host can retain its own record names and snapshot parts for restart or movement between execution policies. The host owns files and transport.

## Numerical extensions

| Capability | Contract and checks |
| --- | --- |
| Exact arithmetic | Unsigned counts use the integer scalar API. [Rational](../catalog/analysis.md#rational) reduces exact intermediates to signed I128 terms. Approximation requires an explicit floating dtype. |
| Ordered samples | [Vector calculations](../catalog/calculate-vector.md) require matching observation axes. Standard error assumes independent measurements. Jackknife takes leave-one-out estimates. Power fits include every positive pair and report log intercept and log residual. |
| Linear and spectral methods | [Analysis](../catalog/analysis.md) supports F32 and F64, arbitrary complex and real FFT lengths, unscaled forward transforms, angular frequencies, uniform grids, quadrature, direct and iterative solves, symmetric eigensystems, real or complex tridiagonal midpoint updates and RK4. Report the recomputed CG residual on exhaustion. No-pivot band factorization rejects zero pivots. |
| Reproducibility | [Experiment](../catalog/random.md#experiment) validates SplitMix64 v1 replicate assignments. Equal group and replicate resolve to the same seed. [Pair sequences](../catalog/random.md#pairsequence) use one-based global positions for random access, parallel fill and bounded iteration. Lattice increments retain both raw and mapped endpoints. A mixture selects a branch once per event. A nonzero condition allows 65,536 trials before an explicit error. |
| Geometry | [Spatial methods](../catalog/spatial.md) define one-based endpoints and fixed coordinate counts. Open and periodic searches return the same order for indexed and exhaustive enumeration. Explicit winding counts require exact representation in F64. Degree matching accepts parallel occurrences, priority order or maximum cardinality with lexical priority among ties. |
| Reference checks | [Catalog scenarios](../../benches/catalog/analysis.rs) compare direct solutions, analytic estimates, interval quadrature, FFT conventions, periodic geometry and selection. [Conditional sampling](../../tests/conditional.rs) checks replay across batch partitions. |

These analysis and spatial kernels use CPU implementations. A required device without a corresponding kernel returns an error. CUDA availability for other operations is specified in the [execution contract](api/runtime.md). The [original notices](../../THIRD_PARTY.md) accompany the adapted CPU algorithms. Performance claims require separate measurements for the actual model and device.

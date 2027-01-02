# Immediate numerical execution and physical models

## Scope

The comparison uses PiP 4.2.0-alpha and fae0eb8, staged-compute 0.5.3, staged-math 0.8.0 and staged-physics 0.6.0. Test mathematical capabilities at the public boundary. Deferred graphs, compilation, generated method names and legacy archive readers are outside this contract. Keep domain and component dtype explicit. A change in precision or a failed operation must be visible to the caller.

## Hosts

A host can read configuration, wrap exact native values with `scalar!` and declare indices, axes and parameters before starting Wishbone. Parsing and checking external data belong to the host. Use the [scalar construction rules](api/values.md#scalars) to supply the values without a cast. A scalar passed into a task carries no grant, runtime handle or execution history.

A standalone process starts the ordinary runtime once for managed work. A scheduler starts one managed runtime with a fixed capacity. A task requests a fixed CPU count, numerical RAM and optionally one of the admitted GPU partitions. The device partition is exclusive and includes the units and VRAM established at process startup. No GPU request means CPU only. No grant can exceed the process capacity. The host can attach a transferable admission guard. All calls of a task share its policy, statistics, counters and worker permits. Returned owners and retained payloads keep the grant alive. Releasing the final owner returns capacity even after a panic. A managed process rejects unscoped arithmetic, including calculations on scalars prepared before setup. Value construction and inspection remain available outside a task. See the [setup boundary](api/runtime.md#when-setup-is-required).

The host chooses the study, tasks, seeds, sampling schedule and persistence. Wishbone owns random addresses, numerical operations and in-memory serialization. For restart, bind the archive to its exact Wishbone version and schema, validate it, obtain a fresh allocation and resume at the next uncommitted step.

## Acceptance

Compare the release with independent formulas, generator vectors, reference trajectories, scalar error bounds and recorded steady costs. Verify nontrivial calls of each new API and report missing backend coverage explicitly. Reproduce the catalog and qualify clean release archives before publishing. A successful round trip or one hardware configuration alone cannot establish full parity.

## Choosing an implementation

Use [Calibration](../catalog/runtime-calibration.md#calibration) once for a set of explicit, scientifically interchangeable alternatives. The application filters hard requirements, chooses priorities and defines the cases. An alternative may include a device, dtype or implementation. Choosing it never converts existing values. The selector ranks the highest priority candidates by the sum of setup time and per-step cost times run length over the entire sweep. Complete estimates avoid trial execution. Missing estimates trigger a common protocol with disposable fixtures and a wall-time limit checked between calls. Trial closures must finish their work before returning. A single closure cannot be preempted.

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

The default implementation of the extensions above runs on the CPU. Explicit NVIDIA placement supports full complex FFT in F32 and F64 through cuFFT and nearest-image pair geometry in F64. The transform plan reuses the engine allocation and charges the required workspace against its numerical VRAM limit. Inverse normalization runs on the host. The selected CUDA libraries and device can affect the last bits. A missing library, unsupported required placement or incompatible reproducibility policy returns an error. See the [execution contract](api/runtime.md) and the original [CPU](../../THIRD_PARTY.md) and [CUDA](../../cuda/THIRD_PARTY.md) notices.

## Immediate equivalents

Use one process runtime, choose the dtype explicitly, and bind concrete values before each call. The [public catalog](../catalog/README.md) and [physics catalog](../../physics/docs/catalog.md) give the exact signatures. These are capability mappings, with limits shown where an older execution strategy has no direct counterpart.

| Previous responsibility | Immediate interface and limits |
| --- | --- |
| Compute context, sweeps and placement | Start the standalone or managed runtime. Resolve a sweep with Calibration. Choose the dtype of each concrete run at creation. The host runs the loop, retains initial observations and owns the experiment record. |
| Fields, transitions and observation | Use named axes and typed owners, views, explicit destinations and proposals. Pair two states to validate both before either changes. Cross-state constraints belong in a named aggregate or in its proposal. |
| Scientific Workflow integration | The scheduler admits tasks. Attach its resource guard to the grant. Enter the grant on each host worker and release returned owners before reusing capacity. Workflow still owns task identity, cancellation, files and retries. This is the Wishbone boundary for a separate Workflow adapter. |
| Reproducible studies | Use Experiment, named stream branches, indexed draws and checkpointed assignments. Keep branch names, index and replicate stable across partitions. Record the generator and dtype. Exact stream replay does not imply equal trajectories under different arithmetic. |
| Scalar laws, discrete objects and spatial search | Use wrapped operations and comparisons for a single sample, array formulas for bulk work, counted assignments, IntegerWeights, graph neighborhoods, CellList and Cartesian. Rebuild cell membership after moving coordinates. The visitor reports candidates and the caller applies the physical cutoff. |
| Spectral evolution | Compose full complex transforms and pointwise multiplication in the original order. Reuse the plan, including the inverse normalization. Real half spectra run on CPU. A sequence of immediate calls can transfer intermediate buffers. |
| Grid calculations, solves, fitting and time integration | Use analysis, tensor and matrix calculations. Uniform grids supply coordinates for sampling. Check residuals and convergence before accepting an iterate. Use RK4 or the tridiagonal midpoint operator with explicit initial data. |
| Chain mechanics and stochastic driving | Use ChainState with SpringChain for equal masses, or Motion for individual masses. Use impulses at the declared boundary. The bath consumes one indexed event per accepted BAOAB step. Chain energy observes a snapshot of both fields. |
| Particles and persistent connections | Use Motion, RadialLaw, Bond and Network. Choose nearest or continuous images explicitly. Retire old lifetimes before formation. Commit impulses and topology as one proposal. Track boundary crossings separately for continuous images. |
| Discrete dynamics | Use simultaneous strict Threshold updates or sequential Categorical sweeps. Save labels and the clock, and rebuild counts on restore. |
| Restart and device migration | Serialize motion, chain, topology or discrete state through Wishbone snapshots. Retain model declarations, timestep, seed mapping and solver metadata together. Restore the matching schema and request the next operation on the target device. A deferred program or an archive from the old suite cannot be loaded. |

The [independent W01 reference](../../physics/tests/chain_reference.rs) compares both fields and the energy against the archived whole-array solver at every step through step 64. It checks one, three and 257 sites for two couplings in F64. See the [test license](../../physics/THIRD_PARTY.md). The [checked model scenarios](../../physics/tests/scenarios/mod.rs) cover both deterministic and stochastic stepping, clocks, conserved quantities, force signs, empty networks, retirement, coupled rollback, histograms and restart. The optional device test compares the chain field and particle formulations at one step. Arbitrary Rust force callbacks, graph selection, continuous winding updates, ordered network accumulation and discrete proposals execute on the host. CUDA geometry and field kernels alone do not establish a fully device-resident particle or network integrator. Performance claims require separate measurements for the actual model and device.

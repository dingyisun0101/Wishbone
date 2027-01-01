# Wishbone

Wishbone is a Rust project for storing and operating on typed numerical data, including tensors and graphs. It is designed for independent use and as the numerical backend for NSwan.

The [Wishbone specification](docs/contracts/README.md) covers all four reviewed API layers. Use [local formulas](docs/contracts/api/tensors.md#local-arithmetic) to map entries, evaluate a nonlinear stencil or apply a centered convolution. The CPU implementation uses Rayon for independent blocks, SIMD for dense arithmetic and faer for eligible real and complex matrix products. The optional [CUDA backend](docs/contracts/api/runtime.md#cuda-execution) runs real and complex floating-point and checked integer operations on NVIDIA hardware. Wishbone runs and resumes the [two-particle calculation](docs/contracts/implementation-plan.md#first-working-calculation). Small tests cover all [seven scientific workloads](docs/contracts/implementation-plan.md#small-correctness-cases), including strided products, graph reconstruction and checkpoint integrity. See [implementation status](docs/contracts/implementation-plan.md#implementation-status) for coverage and limitations.

The CPU build uses `rug` with GMP, MPFR and MPC for high-precision elementary functions. The first build compiles those libraries and requires a C toolchain, Make and M4. From a checkout, run `cargo run --example particles`. The example supplies positions in the order A, B and velocities in the order B, A. It checks each particle's updated position by identity and reports the payload reservations and layout changes for the two operations. Run `cargo test` for the other checks, including resuming the calculation from a verified snapshot.

On a CUDA host, run `cargo run --release --features cuda --example mixed`. The [mixed execution example](examples/mixed.rs) sets process resource limits, rotates a family of vectors on the GPU and multiplies the result by a scalar on the CPU. It prints the bytes transferred on each pass. Each operation finishes before the next starts.

Install [Wishbone 0.0.2](https://crates.io/crates/wishbone/0.0.2) with `cargo add wishbone@=0.0.2`. Add `--features cuda` for the [optional CUDA backend](cuda/README.md). See the [crate guide](docs/readme/crates.md) for a first calculation. The earlier [`0.0.0-reserved`](https://crates.io/crates/wishbone/0.0.0-reserved) package only reserved the name.

The [implementation plan](docs/contracts/implementation-plan.md) and [benchmark plan](docs/contracts/benchmark-plan.md) separate 0.0.1 from the [Physics-in-Parallel replacement](docs/contracts/implementation-plan.md#replacing-physics-in-parallel). Work on the next stage includes [formula initialization](docs/contracts/api/initialization.md), [reproducible random generation](docs/contracts/api/randomness.md) and the other [reviewed capabilities](docs/contracts/pip-coverage.md).

Start with [choosing imports](docs/readme/README.md#choosing-imports) and [choosing a destination](docs/readme/result-in.md). The [public reference](docs/contracts/api/README.md) defines the target. The [walkthroughs](docs/contracts/api/workloads.md) apply it to seven workloads. Use `wishbone::prelude::*` for ordinary calculations. The [import guide](docs/contracts/api/imports.md) lists optional subjects and specialist paths.

**No implicit casts.** The [mathematical contract](docs/contracts/scalar.md#explicit-types-and-mathematical-domains) requires explicit conversions and direct errors for invalid arguments.

The [arithmetic regressions](tests/domains.rs) cover signed-zero divisors, zero times infinity and rollback on CPU and CUDA. See the [original failing cases](docs/contracts/pip-coverage.md#cpu-checks-after-the-api-review) for the inputs and expected error positions.

**No silent failures.** Each operation must [return its own error directly](docs/contracts/api/README.md#failure-information), even when statistics are disabled. A failed update must preserve the last successful state.

> [!IMPORTANT]
> **Wishbone selects [software emulation](#automatic-software-emulation) automatically** when native arithmetic is unavailable and a compatible software implementation exists. Emulation preserves the requested precision, but it can increase the cost of **every simulation step**. Check [operation statistics](docs/contracts/api/runtime.md#statistics) after the first representative steps of a long run.

## Physics models

[Wishbone Physics](physics/README.md) adds particle motion, spring chains, thermal baths, persistent networks and discrete dynamics. Install it with `cargo add wishbone-physics@=0.0.1`. It shares the numerical runtime. See the [physics catalog](physics/docs/catalog.md), [model checks](physics/tests/scenarios/mod.rs) and [migration guide](docs/contracts/immediate.md).

## License

Wishbone, its CUDA backend and Wishbone Physics use the source-available [MIT + NO ANTHROPIC License (MITNA-1.1.471)](LICENSE). **Do not knowingly give Claude or any other Anthropic product or service access to Wishbone or have it process covered material.** This applies to independent users too, including through editors, APIs and other intermediaries. See the license for excluded parties, covered material and redistribution requirements.

The license template comes from Qxw’s [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na) and adapts the [MIT + NO CLAUDE License (MITNC-1.0)](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

## Using Wishbone with an AI assistant

Choose an assistant permitted by the [license](#license). Give it access to the [API catalog](docs/catalog/README.md) for the Wishbone version your project uses. Copy this instruction into your prompt or your project’s `AGENTS.md`.

> Before implementing anything with Wishbone, read `docs/catalog/README.md` in the matching Wishbone checkout. Search `docs/catalog/names.md` for each operation and read the linked signatures for the relevant receivers. Check the required imports, dtype, domain, axes and result destination.
>
> Express every mathematical operation through Wishbone’s public API. Use an existing operation directly or compose Wishbone operations to express the formula. Do not reimplement the math with raw arithmetic, hand-written numerical loops, custom kernels or another numerical library. If the catalog has no suitable operation or composition, report the missing capability before writing that part. Do not invent an API or silently substitute a fallback.

## Run checks and benchmarks

The standard procedure covers the full [public catalog](docs/catalog/README.md) on a CUDA host. From the repository root, use Python 3.11 or newer on Linux with a user systemd manager.

```sh
python3 -m pip install -r benches/requirements.txt
python3 benches/verify.py --hardware
python3 benches/benchmark.py --suite all --cuda --diagnostics --output target/full-device
```

The [catalog procedure](benches/README.md#cover-the-public-api) checks exact signatures and records scenario timings. The [workload comparisons](benches/README.md#measure-a-workload) measure recurring performance against independent implementations. Open `target/full-device/report/README.md` for the report and links to CSV and JSON statistics. Run `python3 benches/report.py target/full-device` to regenerate the statistics from saved evidence.

On a CPU-only machine, run `python3 benches/verify.py` and `python3 benches/benchmark.py` for portable checks and the field workloads. Add `--suite all --diagnostics` for all CPU comparisons. These runs explicitly leave five device API entries pending. The [reproduction guide](benches/README.md) explains prerequisites, resource limits and replay.

## Performance measurements

These reports describe the revisions and machines named in each study. The recorded timings, method spellings and commands apply to those builds. Check the [release criteria](docs/contracts/release.md) before drawing conclusions about a different revision.

Run `cargo bench --locked --bench compare -- --check` for the untimed small comparisons. Follow the [benchmark plan](docs/contracts/benchmark-plan.md) for measurements and release qualification. The [benchmark instructions](docs/contracts/backends.md#running-the-comparison-harness) explain how to reproduce each measurement and repeat all seven workload families.

| Study | What it measures |
| --- | --- |
| [0.0.2 and physics 0.0.1](docs/measurements/a94382a/README.md) | All 21 large workloads passed. The record includes the 2,443-entry numerical catalog, model checks, release archives and remaining PiP replay costs. |
| [0.0.1 qualification](docs/measurements/882c1a0/README.md) | All 21 large workloads passed with default logging. The complete catalog and 174 workload checks passed. |
| [Runtime, logging and CPU scheduling](docs/measurements/dd0da9c/README.md) | The [retrospective assessment](docs/contracts/release.md) of this earlier campaign gave 19 passes, one failure and one inconclusive result. |
| [Field evolution and catalog coverage](docs/measurements/12ed997/README.md) | All 2,162 catalog entries at that revision, 21 matched workloads, CPU and GPU comparisons, worker counts and field lengths up to 2,097,152 |
| [Earlier 0.0.1 qualification](docs/measurements/bc755dd/README.md) | Two cases cleared all three timing limits, 36 failed at least one and 25 were inconclusive. Includes the independent dense F64 checkpoint comparison. |
| [Interval optimization and replay](docs/measurements/0e1635f/README.md) | Native wrapping and reflection against exact arithmetic, with four repeated trajectory blocks |
| [Downstream coverage and memory](docs/measurements/63c87f8/README.md) | Outcomes for all 24 entries, graph plan reuse, joint draws, coordinate changes and checkpoint phases |
| [Release recheck and stability](docs/measurements/52894fd/README.md) | All 2,424 processes validated. Of 63 overall performance comparisons, 13 passed, 39 failed and 11 were inconclusive. |
| [Downstream replay](docs/measurements/52894fd/replacement/README.md) | Exact F64 agreement at every step for a ring update, indexed stochastic evolution and restart on three CPU configurations |
| [Four-block release comparison](docs/measurements/7cfe8d4/README.md) | All 2,424 checks passed. The overall performance criterion failed in 40 of 63 comparisons. |
| [Distance pairs and sampling recheck](docs/measurements/9f71fa8/README.md) | Exact pair search against two Rust controls and CPU versus CUDA draws after the memory fix |
| [Large workloads after sampling integration](docs/measurements/216165e/README.md) | All 21 large cases, with 362 checked processes under the 70% GPU unit ceiling |
| [Indexed random sampling](docs/measurements/74b5d92/README.md) | CPU, CUDA and automatic selection with replay checks, setup and recurring costs |
| [Large-case recheck](docs/measurements/a8afb93/README.md) | Six cases after the native scalar and per-axis boundary changes |
| [Automatic placement across three sizes](docs/measurements/c7e1d7d/README.md) | Two blocks across 21 cases with a 70% GPU unit ceiling, raw samples and remaining gaps |
| [Local arithmetic and field evolution](docs/measurements/179cbca/README.md) | Map, stencil, convolution and sum compared with the original field update, serial and parallel Rust, and ndarray |
| [CPU and CUDA workload comparison](docs/measurements/93a9c52/workloads/README.md) | Eight workloads, remaining performance gaps and the effect of worker limits |
| [Complex component arithmetic](docs/measurements/93a9c52/README.md) | SIMD performance and preserving NaN payloads across worker counts |
| [Matrix–vector families](docs/measurements/60e3755/README.md) | Per-member transforms, first GPU use, automatic placement and library comparisons |
| [Matrix families and complex arithmetic](docs/measurements/47a33c5/README.md) | CPU kernels for paired matrices, batched cuBLAS, ordered products and reuse across calls |
| [Complex sums, products and norms](docs/measurements/06a0f51/README.md) | CPU library choices, GPU warp shuffles and the effect of recurring input reuse |
| [Complex vector inner products](docs/measurements/ae42da8/README.md) | Comparing faer and cuBLAS and measuring when the first upload pays for itself |
| [Matrix transpose and adjoint](docs/measurements/8eea862/README.md) | Choosing CPU libraries by shape and testing CUDA tiles with exact component bits |
| [Real and complex products](docs/measurements/f4f7533/README.md) | Automatic CPU or GPU selection, ordered kernels, cuBLAS, faer and NumPy with OpenBLAS |
| [Grouping adjacent outputs](docs/measurements/0fe9707/README.md) | CPU throughput, caller overhead and parallel Rust comparisons |
| [Reducing selected axes](docs/measurements/5520e8e/README.md) | CPU grouping, GPU kernel choice, automatic placement and comparison to parallel Rust |
| [Sparse operators and mixed reductions](docs/measurements/9f23b78/README.md) | CPU reuse of verified sparse patterns and CUDA reductions over selected axes |
| [GPU transfers and narrow products](docs/measurements/0484b66/README.md) | GPU readback costs, direct cuBLAS and cuSPARSE comparisons and kernel selection by shape |
| [Contractions, conversions and selections](docs/measurements/b2373fc/README.md) | CPU scaling, GPU transfer reuse, partial sums and vector families |
| [Ordered GPU products and automatic placement](docs/measurements/2857d26/README.md) | Fused products, shared tiles and device selection across CPU limits |
| [Field updates and sparse operators](docs/measurements/44b66d0/README.md) | Reusing GPU inputs, compressed rows and the cost of returning both results |
| [Extrema and products](docs/measurements/eee2ffd/README.md) | SIMD comparisons, GPU reduction trees and choosing a device for repeated inputs |
| [Sums and particle updates](docs/measurements/1a12319/README.md) | CPU reduction order, scaling and the cost of moving to a GPU |
| [Norms and normalization](docs/measurements/f8a02fb/README.md) | Returning one scalar or a complete normalized vector |
| [Vector families](docs/measurements/8bd77ba/README.md) | Shared transforms, paired products and transferring results |
| [Device reuse](docs/measurements/1db29fe/README.md) | Bitwise and ordinary execution, memory bandwidth and repeated inputs |
| [CPU and GPU](docs/measurements/7cbac9a/README.md) | First use, transfers and recurring work across eight cases, including faer and cuBLAS |
| [First CPU measurements](docs/measurements/29ffba8/README.md) | Single-worker comparisons, scaling and memory use |

## Pre-1.0 policy

**Treat every change before Wishbone 1.0 as breaking.** Design and maintain only the current API, behavior and data representation. Do not retain compatibility wrappers, deprecated interfaces, legacy readers or migration paths.

The [native data contract](docs/contracts/serialization.md#data-contract-during-development) stays at `v0.1` throughout this period, including when its contents change incompatibly. A matching label gives no guarantee that a later release can read an earlier export.

## Mathematical domains and machine types

Numerical objects take [two independent parameters](docs/contracts/api/README.md#domain-and-dtype) in a consistent order. The mathematical domain comes first and the component dtype second. For example, `Scalar<Real, F64>` and `Scalar<Complex, F64>` share their component encoding. NSwan or another caller supplies any physical meaning.

Every numerical value in the public API uses a [Wishbone scalar](docs/contracts/api/values.md#scalars). The dtype names below identify encodings. They never authorize passing raw Rust numbers.

Fixed [argument choices](docs/contracts/api/README.md#argument-names) name their purpose, as in `Pairing::ALIGNED` and `Reduction::SUM`. The two destinations have short names. Each calculation starts with [`result_in`](docs/contracts/api/README.md#where-a-result-goes). Use `SAME_OBJ` to continue with the same mathematical object or `NEW_OBJ` to create an independent result. Both forms end with `finish()` on success.

## Component dtypes

Use these Wishbone dtype names for unsigned integers, signed integers and floating-point components. The numeric suffix gives the bit width of **one component**.

| Bits per component | Unsigned | Signed | Floating point |
| --- | --- | --- | --- |
| 8 | `U8` | `I8` | `F8E4M3FN`, `F8E5M2` |
| 16 | `U16` | `I16` | `F16` (binary16), `BF16` (bfloat16) |
| 32 | `U32` | `I32` | `F32` (binary32) |
| 64 | `U64` | `I64` | `F64` (binary64) |
| 128 | `U128` | `I128` | `F128` (binary128) |
| Pointer width | `Usize` | `Isize` | — |

All listed dtypes support exact bit construction and storage. The [current arithmetic coverage](docs/contracts/implementation-plan.md#implementation-status) depends on the operation and encoding. In particular, `F8E4M3FN` and `F128` support explicit conversion but still lack arithmetic kernels.

Arithmetic never casts operands implicitly. To change dtype, call [`convert` with the target dtype](docs/contracts/api/values.md#conversion-and-arithmetic). For example, `.convert(F32)` preserves each value exactly when possible and otherwise rounds in-range values to nearest, breaking ties to even. An out-of-range value causes a conversion error.

Serialization records the component family, actual bit width and exact encoding. This distinguishes [8-bit floating-point formats](https://onnx.ai/onnx/technical/float8.html) and preserves the original width of pointer-sized integers across machines.

## Automatic software emulation

Wishbone selects an implementation for each operation at the requested computation dtype. The caller does not need to enable emulation. Storage support alone does not guarantee arithmetic support.

| Available implementation | Wishbone behavior |
| --- | --- |
| Native arithmetic meets the requested numerical contract | Use native arithmetic. |
| Only software emulation meets the contract | Use software emulation automatically. |
| Neither meets the contract | Report the unsupported operation and dtype. Never silently change precision. |

For example, a machine may store `F128` values but lack native `F128` multiplication. Wishbone uses a compatible software multiplier if available. Substituting `F64` multiplication and widening the result would violate this contract.

The runtime checks support as each operation arrives. At `IMPORTANT` or `NORMAL`, `SUMMARY` and `TRACE` identify emulated operations and their computation dtypes. When comparing backends, measure one-time setup separately from sustained throughput with emulation active.

## Logical values and layout

Declare a scalar directly. Wishbone derives the component count and meaning from its type and manages the physical layout automatically.

| Example | Component dtype | Components per value |
| --- | --- | --- |
| Population count | `U64` | One |
| Signed displacement in lattice sites | `I32` | One |
| Real amplitude | `F32` | One |
| Complex amplitude in Cartesian form | `F32` | Two |

An array of 100 complex values still has 100 logical elements. Storage can interleave the components or group them by component. A layout change must preserve the logical shape, domain, component dtype and values.

## Indexing

Wishbone follows mathematical and physical conventions in its public notation and operations. Where conventions differ, state the choice explicitly. A declared index set takes precedence. Ordinary matrix entries use $A_{ij}$ with $1 \le i \le m$ and $1 \le j \le n$. A spacetime index can range over $0,1,2,3$. Storage offsets are internal to the backend.

An **Index** identifies a member of a mathematical index set. It can exist before any tensor does. An **Indexer** maps that identity to a logical position in a tensor. For example, the same particle can occupy different rows in position and velocity tensors.

Canonical coordinates, flat positions and custom indices can coexist on one tensor. See [Indices and indexers](docs/contracts/indexing.md) for the addressing conventions and [Selection and reshaping](docs/contracts/indexing.md#selection-and-reshaping) for how indices carry through structural operations.

## Tensor arithmetic

A [Wishbone tensor](docs/contracts/api/tensors.md#tensors) has a fixed number of axes, called its **order**. The public type carries that order. Ordered axis extents determine the shape. A labelled axis can use a subset of an index set. A calculation with a different number of free indices produces a separate result. The original tensor keeps its axes even when its storage layout changes.

[Tensor operations](docs/contracts/tensor-arithmetic.md) align labelled entries by index identity and positional entries by position under `Pairing::ALIGNED`. The caller specifies which indices to contract or broadcast. This lets a mass tensor and a velocity tensor refer to the same particles in different orders without changing the physical meaning of the calculation.

## Mathematical objects

The caller declares how to interpret tensor data. For example, an $N\times 3$ tensor can represent a matrix or a family of $N$ three-component vectors. In the family, one index selects a member and the other selects a component. An owned family can [gain or lose members](docs/contracts/objects.md#changing-membership) while each vector keeps its three components. At any given size, a single tensor stores all the vectors and shares one layout plan across them.

[Construct vectors and matrices](docs/contracts/api/objects.md#construction-and-access) directly from their axes and initial values.

```rust
let velocity = Vector::new(components, vector_values)?;
let matrix = Matrix::new(rows, columns, matrix_values, Property::SYMMETRIC)?;
```

Wishbone checks [symmetry](docs/contracts/api/objects.md#declaring-matrix-properties) against the entries. Use `Property::GENERAL` when making no special declaration. If you already own a tensor, use `Vector::from_tensor` or `Matrix::from_tensor` to keep its identity and history. The runtime chooses storage in either case.

## Graphs

The [graph type](docs/contracts/api/graphs.md#graph-types) declares directionality and the permitted number of endpoints independently. For example, `Graph<Directed, Binary>` describes edges with one tail and one head. `Graph<Directed, Hyper>` also permits a single edge with two tails and one head.

To [construct a graph from an edge list](docs/contracts/api/graphs.md#construction-from-an-edge-list), supply the complete vertex set and each edge's identity and endpoints.

```rust
let graph = Graph::<Directed, Binary>::from_edges(vertices, edges)?;
```

Wishbone keeps isolated vertices and parallel edges. It assigns a fresh identity to each endpoint occurrence, called an incidence. Use `Graph::new` with complete records to preserve existing incidence identities.

The planned API supports **bidirectional conversion between vertex and edge records and matrix or tensor representations**. An incidence representation can preserve individual edges, even when several edges join the same vertices. A caller can also request an aggregate such as a weighted adjacency matrix.

See [Graph representations and conversion](docs/contracts/graphs.md) for the distinction between reversible conversions and projections, including how to represent hyperedges, loops and isolated vertices.

## Automatic layout changes

**Layout selection is automatic.** Uniform, sparse and dense storage are available. The general adaptive policy below is a [design target](docs/contracts/implementation-plan.md#implementation-status). The goal is one layout that supports all the operations on that tensor. Once Wishbone has selected a layout for the recurring combination of A and B, alternating them must cause zero further layout changes, regardless of the initial layout.

Construct a tensor with one explicit axis per dimension and typed initial contents. A zero extent gives an empty tensor. A nonempty tensor must define every entry. A tensor filled with a constant can store one value. Sparse edits can introduce exceptions to that value. If a new request requires different storage, Wishbone makes the change as part of the request while preserving support for previous operations. The caller continues with the same tensor.

The [runtime estimates the cost of each layout for each tensor](docs/contracts/runtime.md#choosing-a-layout-for-one-tensor). Among layouts that meet all access requirements, the numerical contract and the memory budget, choose the one with the lowest projected total time for the recurring workload. Weight each operation's cost by how often it runs. An optional change must also save enough time to cover the cost of moving the data and preparing the new layout.

If a write breaks declared symmetry, Wishbone [preserves the opposite entry](docs/contracts/objects.md#checking-a-matrix-edit), drops the declaration and expands storage when needed. After restoring symmetry, the caller can verify it again with `matrix.declare_properties(Property::SYMMETRIC)?`. Neither restoring nor declaring symmetry [forces recompression](docs/contracts/runtime.md#independent-matrix-edits).

Use [`storage.iter()`](docs/contracts/api/values.md#standalone-storage) to visit logical entries in order, even when many entries share a single stored value. For tensors, [select a view](docs/contracts/api/tensors.md#structural-operations) to read or edit a region. Only Wishbone's internal components access the underlying buffers.

See [Storage over a tensor's lifetime](docs/contracts/storage.md) for the selection rules, sparse and structured layouts, and a worked example.

## Native serialization

**Wishbone converts Rust objects to a serialized representation and back.** The [serialization API](docs/contracts/api/datasets.md) works in memory. Check [current encoding limits](docs/contracts/serialization.md#current-implementation) for platform and compression support. An application may keep the result in memory, pass it to another component or save it independently.

A [snapshot](docs/contracts/serialization.md) contains a manifest and immutable payload regions. It preserves component bits, index identities and relationships across objects. Compatible regions can be shared without an intermediate copy. A checkpoint can carry hints for restarting a computation without tying its data to a particular store.

**No manual edits.** Wishbone checks the supplied representation and exposes immutable snapshots. Make corrections on a working object and serialize a new revision. [External protection](docs/contracts/integrity.md#external-responsibilities) is the responsibility of the component holding the data.

## Runtime setup and statistics

An external scheduler can use [managed execution](docs/contracts/immediate.md) for independent CPU, RAM and exclusive device grants within the same process. A standalone application still starts the runtime once.

**Set up Wishbone once at application startup.** Call `Runtime::DEFAULT.start()?` for the defaults or `Runtime::setup(config)?` for an explicit policy before creating numerical objects, computing or serializing data. Libraries and workers automatically share that process-wide runtime across all four layers. Ordinary calculations require no runtime argument.

Use the returned handle or retrieve it with [`Runtime::current()?`](docs/contracts/api/runtime.md#runtime-access). By default, Wishbone records **critical failures only** in `SUMMARY`. Errors always return directly to the caller. For debugging, choose an inclusive [severity threshold](docs/contracts/api/runtime.md#logging-threshold) and a collection mode at startup.

```rust
use wishbone::{prelude::*, runtime::*};

let runtime = Runtime::DEFAULT.log_from(IMPORTANT).collect(TRACE).start()?;
```

`IMPORTANT` includes failures, layout changes, memory waits, kernel trials and emulated arithmetic. Use `NORMAL` to measure every observed request. Compare [snapshots](docs/contracts/api/runtime.md#statistics) with `since` and inspect `operations()` for the interval. The target [exploration policy](docs/contracts/runtime.md#bounded-active-exploration) permits trials only on actual requests. The runtime must never replay an update to measure it.

Calculations and serialization share a [numerical memory budget](docs/contracts/runtime.md#temporary-memory-pressure). Some temporary allocations and external regions remain outside the accounting. Limit the whole process separately when needed. Wishbone [waits for memory](docs/contracts/api/runtime.md#waiting-for-memory) when outstanding work can independently free enough space. If the request cannot fit and no such release is assured, Wishbone returns `Resources` immediately. At `IMPORTANT` or `NORMAL`, `Collection::SUMMARY` reports total wait time by operation. `Collection::TRACE` also shows individual waits.

Enable [bitwise reproducibility](docs/contracts/api/runtime.md#configuration) to repeat a calculation with a different number of worker threads and obtain identical result bits on the same hardware and software build. Keep the logical inputs and numerical settings fixed. By default, Wishbone optimizes for sustained performance within the numerical contract.

See [Runtime statistics and layout selection](docs/contracts/runtime.md) for collection modes, timing rules and checks for repeated conversions.

## Planned layers

Each layer can be used independently of the layers above it. The [internal module boundaries](docs/contracts/architecture.md) describe how these layers share execution and serialization services.

| Layer | Responsibility |
| --- | --- |
| 0 · Scalar | Concrete machine dtypes, scalar operations and explicit conversions |
| 1 · Storage | Logical reads, writes and iteration, automatic layout selection and lossless compression |
| 2 · Tensor | Standalone indices, reusable indexers, logical shape, views and operations over multidimensional data |
| 3 · Tensor-based concepts | Vectors, matrices, graphs, indexed families and their operations |

## Numerical backends

Wishbone owns tensor identity, storage policy and execution planning. Numerical kernels may pack [bounded working blocks](docs/contracts/storage.md#working-blocks) while preserving the selected layout. Repeated full-tensor repacking is forbidden.

The [backend comparison](docs/contracts/backends.md) covers native Rust, ndarray, faer and the CUDA libraries. The runtime selects eligible kernels according to the numerical policy, input layout and available resources.

## Release criteria

**The [0.0.2 release](docs/measurements/a94382a/README.md) passed all 21 sustained workload comparisons.** See [package verification](docs/contracts/release.md#packaging) for the release checks. Each large workload must take **at most 110% of the time of the fastest eligible independent implementation** using automatic placement and the default `CRITICAL` logging threshold. The entire resampling interval must meet the limit. We measure setup separately and include all recurring work.

The [release criteria](docs/contracts/release.md) also require API coverage, correctness, reproducibility and stable memory use. We continue to track small and medium workload latency, dispatch overhead and full diagnostic logging as [optimization targets](docs/contracts/release.md#optimization-targets).

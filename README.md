# Wishbone

**Mathematical objects. Intelligent execution.**

Wishbone is a [data-facing scientific computing library](docs/readme/data-facing.md) for Rust. Write your model in the language of mathematics and physics. Every public API follows the same naming principle. A mathematician or physicist should recognize the precise quantity, operation or relation from its name alone.

**Explicit over implicit.** You should be able to reconstruct the calculation by [reading the model](#why-the-api-reads-this-way). The objects carry the domain, precision and index identities. The calls specify the operation, its conventions, where the result goes and which mathematical object keeps its identity.

**Index by what you study.** Give particles, modes, sensors or lattice sites [identities that travel with the data](#scientific-indexing). Fields can arrive in different orders and still agree on which observations belong together. Keep the labels from your equations, including zero and negative indices, throughout the calculation.

**Automatic, safe parallelism under explicit resource limits.** Set a CPU budget once or let Wishbone size it automatically. Independent tasks and the numerical operations inside them [share the same workers](#parallel-calculations). You can adjust the budget during a run and see when released workers are available again.

**Let the runtime optimize execution.** Once you specify the mathematics and resource limits, Wishbone can choose a storage layout, parallelize work across CPU cores and weigh the cost of GPU computation against data transfers. You can inspect those decisions or require a particular processor.

**Run on your application’s clock.** In [real-time mode](#real-time-mode), prepare a tensor formula once and call it as each measurement arrives. Wishbone reserves the working memory up front. Your application decides when to take a step and when to use the result.

**Measured under load.** In the [0.0.2 study](#performance-measurements), Wishbone recorded a lower median time per step than the fastest independent reference tested on **18 of 21 large workloads**. On the other three, its median was within **2.5%**. These runs used automatic placement and default logging.

[Scientific indexing](#scientific-indexing) · [Quick start](#quick-start) · [Real-time mode](#real-time-mode) · [User memos](docs/readme/README.md) · [API catalog](docs/catalog/README.md) · [Wishbone Physics](physics/README.md) · [GPU execution](docs/readme/cuda/README.md)

## Why the API reads this way

Wishbone uses named methods for arithmetic because a familiar symbol can admit several interpretations. For square matrices, `matrix_multiplication` and `componentwise_multiplication` can produce results with identical dimensions. Their names tell you whether to sum over a shared index or multiply corresponding entries.

When two scientific conventions coexist, the choice belongs in the call. For a complex inner product, `InnerProduct::LEFT` conjugates the first vector and `InnerProduct::RIGHT` conjugates the second. A reader can see which convention the author used without guessing from their field of study.

| Scientific question | How Wishbone makes the answer explicit |
| --- | --- |
| What kind of number is this? | `Scalar<Real, F64>` names the mathematical domain and the precision of each component separately. |
| Which entries correspond? | An `Index` identifies a member of a set. Its position can change. `Pairing::ALIGNED` matches identities on labelled axes. |
| Which indices are summed over? | `tensor_contraction` takes the axis pairs to contract. The remaining axes define the result. |
| When does precision change? | `convert` marks the exact point of conversion. Widening before a sum can prevent an overflow. Widening afterwards is too late. |
| Where does the result go? | [`result_in`](docs/readme/result-in.md) chooses an independent object with `NEW_OBJ` or preserves the receiver’s mathematical identity with `SAME_OBJ`. |

You specify each choice where it first matters. A scalar carries its domain through subsequent arithmetic. A destination applies to an entire calculation chain. The runtime can reorganize storage while preserving the identities and relationships you specified.

## Scientific indexing

An index answers **which member?** A position answers **where is it in this field?** Wishbone keeps those questions separate. Define an `IndexSet` once and share it across measurements, model inputs and simulation results. Each labelled axis can list its own subset in its own order.

| Scientific task | What indexing lets you do |
| --- | --- |
| Combine measurements from different instruments | Match observations by sample identity with `Pairing::ALIGNED` even when the instruments report them in different orders. |
| Sum over repeated trials | Name the axis `"trial"` and reduce over that role. Moving the trial axis leaves the instruction unchanged. |
| Analyze a spectrum | Address modes by their signed mode numbers. Mode −1 keeps its physical meaning when you reorder a spectrum. |
| Follow a changing population | Keep a particle’s identity across selections. Looking up an absent member reports an error, even if another particle now occupies its former row. |
| Compare grids or coordinate conventions | Define a checked `Indexer` from a table or a rule. Reuse it across compatible fields and compose it with other mappings. |
| Distinguish two populations with overlapping labels | A detector and a sample can both be called A. Separate index sets keep their identities distinct. |

You can address the same tensor by identity, by coordinates, by flat position, by a mix of labels and positions, or through an explicit mapping. The [indexing guide](docs/readme/indices.md) shows all five forms on one spectrum. The [particle demonstration](#matching-particles-across-two-fields) shows how alignment prevents a plausible calculation from assigning a velocity to the wrong particle.

## Mathematical objects

Choose the object that expresses the relationships your calculation depends on. A matrix can represent a linear map. A family of vectors with the same rectangular shape can represent a population whose membership changes over time.

| What you have | What to use |
| --- | --- |
| One time interval | A `Scalar` with a domain and a component dtype |
| One displacement or a linear map | A `Vector` or `Matrix` |
| A fixed set of grid axes | A `Tensor` with one axis per dimension |
| A changing population of vectors | A `Family` with a separate membership axis |
| Connections between particles | A `Graph` with explicit endpoints |

See [choosing an object](docs/readme/objects.md) and [index identity](docs/readme/indices.md).

## Intelligent execution

**Express the mathematics. Automate the optimization.**

Wishbone manages uniform, sparse and dense storage. A write can trigger a change in representation. The CPU backend uses Rayon, SIMD and specialized matrix kernels. On a GPU, reusing unchanged inputs can save an upload on every subsequent call.

Start with [automatic placement](docs/readme/execution.md) and a resource budget. Use [runtime diagnostics](docs/readme/runtime.md) to see transfers, allocations and layout changes. The [mixed example](examples/mixed.rs) shows how to require different processors for successive operations. The [CUDA guide](docs/readme/cuda/README.md) explains how to check which steps ran on the GPU and what moved between processors. The [storage guide](docs/readme/layout.md) distinguishes the current layout choices from longer-term plans for optimization based on access history.

## Parallel calculations

<!-- repository-only -->
```mermaid
flowchart TD
    A{"What is independent?"}
    A -->|Entries of one object| B["Use the object's map method"]
    A -->|Two calculations| C["Use parallel::join"]
    A -->|Jobs in a batch| D["Use parallel::map"]
    B --> E["Schedule numerical work within the active budget"]
    C --> E
    D --> E
```
<!-- end-repository-only -->

The runtime chooses how many CPU workers an operation can use. For example, a tensor's `.map(...)` builds a scalar expression once and evaluates it across the entries. You never have to split the tensor into jobs.

Use `parallel::join` for two independent calculations or `parallel::map` for a batch of independent jobs, such as one calculation per initial condition. Both come through the prelude. The example gives the application four workers, then releases two before the next batch.

```rust
use wishbone::{prelude::*, runtime::{CPU, threads}};

fn main() -> wishbone::Result<()> {
    let owner = Runtime::DEFAULT.limit(CPU, threads(4)).start()?;
    let inputs = [1.0_f64, 2.0, 3.0];
    let squares = parallel::map(inputs, |x| {
        let value = scalar!(Real, F64, x);
        Ok((&value).result_in(NEW_OBJ).scalar_multiplication(&value)?.finish())
    })?;
    assert_eq!(squares[1], scalar!(Real, F64, 4.0));
    owner.resources().resize(CPU, threads(2))?.wait()?;
    Ok(())
}
```

With one worker the jobs run in sequence. Nested jobs reuse the admitted workers. Rust checks shared and exclusive borrows. If a job returns an error, the other jobs still finish. Inspect `error.branches` for every failure in one-based input order. Each successful change to a separate object stands, so use independent results if you need to commit the batch together.

## Real-time mode

When a sensor or simulation sets the pace, you can move memory allocation and planning outside the update loop. In Wishbone 0.0.6, enable the optional `realtime` feature to prepare a `map`, `stencil` or `convolution` on a fixed-shape tensor. It supports real and complex values in `F32` and `F64`.

1. **Prepare once.** Choose `SAME_OBJ` or `NEW_OBJ` as usual. Call `prepare_realtime()?` before the operation. Wishbone captures the formula and reserves its working memory.
2. **Advance one step.** With `CPU` or `AUTOMATIC`, `execute()` runs on the calling thread without heap allocation or replanning. If CPU capacity is unavailable, it returns `StepError::Busy` immediately. A failed step preserves its input.
3. **Decide when to use the result.** A successful step has already updated the state, even if it finished late. The application owns scheduling and deadlines. Wishbone makes no hard real-time guarantee.

**For CUDA**, enable `cuda,realtime` and request `.execute_on(GPU)` before `.prepare_realtime()?`. Wishbone keeps the field on the device. Use `execute()` to wait for the result, or `submit()` and `try_complete()` to keep the host loop free. If you sample only a few positions, [choose which components to read back](docs/readme/cuda/realtime.md) and transfer the whole field once at the end.

Try [smoothing a live signal](#smooth-a-live-signal) or see the [runtime guide](docs/readme/runtime.md#when-the-application-supplies-the-clock) for memory requirements and error handling.

## Scientific reliability

**Upgrading to 0.0.6.** [Indexed random streams](docs/readme/randomness.md#preserve-the-address-scheme) now use mapping revision 2. Revision 1 could reuse draws in nested Cartesian and mixture distributions. Review experiments that relied on independent samples. Use the original build to resume a revision 1 stream. Wishbone 0.0.6 rejects those streams on restore.

For a stochastic ensemble, give each random variable a named stream and each event a stable address. Checkpoint the fields and stream together. Preserve the units, model parameters and build information alongside them. Test the next step after restoring.

- [Explicit precision](docs/readme/dtype.md) keeps the numerical choice visible.
- [Randomness](docs/readme/randomness.md) explains which draws repeat across runs.
- [Snapshots](docs/readme/snapshots.md) cover integrity checks and the caller's role in storage.
- [Failure boundaries](docs/readme/errors.md) explain which changes survive an error.

## Performance measurements

The 0.0.2 study measured repeated work separately from startup and first use. It predates real-time mode. The test machine had an Intel Core i9-13900KF and an NVIDIA RTX 4090. The runtime could use up to 12 CPU workers and 70% of the GPU's streaming multiprocessors.

All 21 large workloads passed the [sustained performance criterion](docs/contracts/release.md#sustained-performance). Each workload had to stay within 1.10 times its fastest eligible independent reference even at the upper end of the measured interval.

| Recurring workload | Wishbone, automatic placement | Fastest independent reference tested |
| --- | ---: | ---: |
| Update 262,147 particle positions from velocities in reverse order and sum each coordinate | 87.30 µs | 218.99 µs, single-threaded Rust |
| Update a 131,075-site field | 10.54 µs | 13.33 µs, 12-worker Rust |

The particle benchmark measures a complete update. Wishbone matches the particle labels. The Rust reference uses the known reversal directly. These timings cover repeated steps with a fixed correspondence. They exclude the initial construction of the labelled fields.

Workload size and logging matter. With full diagnostic summaries across three sizes, 27 comparisons passed, 34 failed and two were inconclusive. Separate ordered-ring and stochastic trajectory replays matched the reference values but took longer than the direct loops. See [how to measure your workload](docs/readme/performance.md).

<!-- repository-only -->
[Plot of all 21 workloads](docs/readme/performance.md#reading-the-sustained-comparison) · [Release evidence](docs/measurements/a94382a/README.md) · [All studies](docs/measurements/README.md) · [Reproduce the checks](benches/README.md)
<!-- end-repository-only -->

## Wishbone and Wishbone Physics

Use Wishbone for numerical calculations. [Wishbone Physics](physics/README.md) adds physical laws, integration, thermal baths, evolving networks and discrete models. Both use the same numerical objects and runtime. NVIDIA acceleration is an optional feature of either dependency.

## Quick start

Use `scalar!` for literals and values supplied by your application. A matching native value such as `scalar!(Real, F64, config.dt)` produces a scalar directly. [Input types and bit widths](docs/readme/dtype.md#bring-values-into-a-model) are checked at compile time. Unplaced scalar arithmetic works on the CPU before setup. The [runtime](docs/readme/runtime.md) takes over calculations once you start it.

The default build uses the CPU. The first build requires a C toolchain, Make and M4 for GMP, MPFR and MPC.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone
```

### Enable NVIDIA acceleration

For GPU execution, use this command in place of the default installation command.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone --features cuda
```

Cargo selects the matching backend. Keep writing the same Wishbone operations. The runtime can choose an eligible processor with `AUTOMATIC` or enforce a placement with `execute_on(GPU)`. See [setup and verification](docs/readme/cuda/setup.md) for a runnable calculation that checks the GPU event and its numerical result.

### Matching particles across two fields

Two instruments report particle positions and velocities in different orders. Both arrays have shape 2 × 3. Pairing rows by position would apply B’s velocity to A.

| Row | Position | Velocity |
| --- | --- | --- |
| 1 | A = (1, 2, 3) | B = (0, −2, 4) |
| 2 | B = (4, 5, 6) | A = (2, 0, −2) |

For a time interval of 0.5, advance each particle by its own velocity times the interval. The index *i* in **x**ᵢ ← **x**ᵢ + **v**ᵢ Δt identifies the same particle in both fields. With `Pairing::ALIGNED`, Wishbone matches those indices even when the rows differ.

Paste this into `src/main.rs` and run `cargo run`. Prepare the time step and particle identities first. Start the runtime once before allocating the two fields. Both fields share one set of particle identities.

```rust
use wishbone::{prelude::*, Result};

fn main() -> Result<()> {
    type Field = Family<Vector<Real, F64>>;
    let particles = IndexSet::new(["A", "B"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let ab = Axis::new(&particles, Some("particle"));
    let ba = Axis::new((&particles, [&b, &a]), Some("particle"))?;
    let xyz = Axis::new(3, Some("component"));

    let interval = 0.5_f64;
    let dt = scalar!(Real, F64, interval);
    Runtime::DEFAULT.start()?;
    let mut x = Field::new(ab, xyz.clone(), Values([
        scalar!(Real, F64, 1.), scalar!(Real, F64, 2.), scalar!(Real, F64, 3.),
        scalar!(Real, F64, 4.), scalar!(Real, F64, 5.), scalar!(Real, F64, 6.),
    ]))?;
    let v = Field::new(ba, xyz, Values([
        scalar!(Real, F64, 0.), scalar!(Real, F64, -2.), scalar!(Real, F64, 4.),
        scalar!(Real, F64, 2.), scalar!(Real, F64, 0.), scalar!(Real, F64, -2.),
    ]))?;

    let dx = (&v).result_in(NEW_OBJ).scalar_multiplication(&dt)?.finish();
    (&mut x).result_in(SAME_OBJ)
        .componentwise_addition(&dx, Pairing::ALIGNED)?.finish();

    let za = x.borrow_member(ByIndex([&a]))?.read_component(Flat(3))?;
    let zb = x.borrow_member(ByIndex([&b]))?.read_component(Flat(3))?;
    assert_eq!(za, scalar!(Real, F64, 2.));
    assert_eq!(zb, scalar!(Real, F64, 8.));
    Ok(())
}
```

A arrives at **(2, 2, 2)** and B at **(4, 4, 8)**. The assertions check their third coordinates. The [complete particle example](examples/particles.rs) checks every coordinate and reports allocation and layout activity.

`NEW_OBJ` gives the displacement an independent identity. `SAME_OBJ` updates the tracked positions. The component dtype stays `F64` throughout. Changing precision requires an explicit conversion.

### Smooth a live signal

To enable [real-time mode](#real-time-mode), add `"realtime"` to the `features` list for your `wishbone` dependency in `Cargo.toml`.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone --features realtime
```

This filter averages each new reading with the previous output, starting from zero. A two-component tensor holds the reading at position 1 and the output at position 2. The stencil preserves the first component and updates the second using its left neighbor and its own previous value.

```rust
use wishbone::{discrete::Boundary, prelude::*, realtime::*};

fn main() -> wishbone::Result<()> {
    Runtime::DEFAULT.start()?;
    let zero = scalar!(Real, F64, 0.0);
    let half = scalar!(Real, F64, 0.5);
    let mut state = Tensor::new([Axis::new(2, None)], Fill(zero))?;
    let mut filter = (&mut state).result_in(SAME_OBJ).prepare_realtime()?
        .stencil([Boundary::PRESERVE], |x| {
            x.offset([-1]).scalar_addition(x.offset([0])).scalar_multiplication(&half)
        })?;

    // The application calls this once per reading.
    let mut update = |reading| -> Result<_, StepError<1>> {
        filter.write_component(Canonical([1]), reading)?;
        filter.execute()?;
        filter.read_component(Canonical([2]))
    };

    assert_eq!(update(scalar!(Real, F64, 4.0)), Ok(scalar!(Real, F64, 2.0)));
    assert_eq!(update(zero), Ok(scalar!(Real, F64, 1.0)));
    filter.finish();
    Ok(())
}
```

The second output is 1 because the filter retained the first output of 2. If `execute()` returns `Busy`, the new reading is still in position 1 and position 2 still holds the previous output. The application can retry that reading or replace it with the next one.

## Documentation

<!-- repository-only -->
The [visual guide](docs/README.md) links the flowcharts, measured performance plots and worked examples for both crates.
<!-- end-repository-only -->

| I want to… | Start here |
| --- | --- |
| Understand how to design a calculation | [User memos](docs/readme/README.md) |
| Find an operation and its exact Rust signature | [API catalog](docs/catalog/README.md) and [name index](docs/catalog/names.md) |
| Run a calculation on each incoming sample | [Real-time mode](#real-time-mode), [prepared operations](docs/catalog/realtime.md) and [execution contract](docs/contracts/api/realtime.md) |
| Check GPU support, memory limits or transfer costs | [Supported operations](docs/readme/cuda/operations.md), [device memory](docs/readme/cuda/memory.md) and [timing](docs/readme/cuda/performance.md) |
| Diagnose a GPU request | [CUDA diagnostics](docs/readme/cuda/diagnostics.md) |
| Check the rules for an operation | [Public contracts](docs/contracts/api/README.md) |
| Understand implementation scope and execution limits | [Specification](docs/contracts/README.md) and [immediate execution guide](docs/contracts/immediate.md) |

## Reading the API catalog

Open the [CSV catalog](docs/catalog/api.csv) as UTF-8 with a comma delimiter and a header row. Filter `usage` by **Common usage** for everyday calculations, **Expert usage** for specialized methods or **Developer usage** for implementation contracts and trait details. The `projected_frequency` column estimates how often an application may need an entry. It records an editorial estimate independent of runtime measurements.

For a vector inner product, filter `path` for `::inner_product`. Check `receiver_bounds` for the vector overload, then read `inputs` for axis pairing and the conjugation convention. The `output` column shows the scalar calculation returned on success.

Use `description` to choose the operation and `declaration` to confirm its full Rust signature. Overloads share a path. Keep the row matching your receiver, dtype and destination. A declaration marked `Not callable` describes a type or bound.

## Using Wishbone with an AI assistant

Give a permitted assistant the following instruction with your project's dependency versions.

> Before implementing anything, read the [CSV catalog](docs/catalog/api.csv) for the exact dependency version. Search all usage groups, match the receiver and input and output types, then read the matching [Wishbone catalog](docs/catalog/README.md), search the [name index](docs/catalog/names.md) and check the relevant signatures. Compose every mathematical operation through Wishbone's public API. If a primitive is missing, report the gap before implementing that part.

## License and stability

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

The native data contract stays at `v0.1` during development. This label does not guarantee compatible encodings across releases. Retain the exact producing version when archiving results.

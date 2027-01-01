# Wishbone

**Mathematical objects. Intelligent execution.**

Wishbone is a [data-facing scientific computing library](docs/readme/data-facing.md) for Rust. Give your data a mathematical domain, a component dtype and meaningful indices. The runtime uses that information to choose storage and execution strategies within your resource limits.

[Quick start](#quick-start) · [User memos](docs/readme/README.md) · [API catalog](docs/catalog/README.md) · [Physics](physics/README.md) · [CUDA](cuda/README.md)

## Why Wishbone?

Two instruments report particle positions and velocities in different orders. Both arrays have shape 2 × 3. Adding their rows in sequence would give particle A the velocity of B.

| Row | Position | Velocity |
| --- | --- | --- |
| 1 | A = (1, 2, 3) | B = (0, −2, 4) |
| 2 | B = (4, 5, 6) | A = (2, 0, −2) |

For a time interval of 0.5, advance each particle by its own velocity times the interval. The index *i* in **x**ᵢ ← **x**ᵢ + **v**ᵢ Δt identifies the same particle in both fields. With `Pairing::ALIGNED`, Wishbone matches those indices even when the rows differ.

## Quick start

Add the CPU library to a Rust application. The first build requires a C toolchain, Make and M4 for GMP, MPFR and MPC.

```sh
cargo add wishbone@=0.0.3
```

Paste this into `src/main.rs` and run `cargo run`. The application starts the runtime once. Both fields share one set of particle identities.

```rust
use wishbone::{prelude::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    type Field = Family<Vector<Real, F64>>;
    let particles = IndexSet::new(["A", "B"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let ab = Axis::new(2, Some((&particles, vec![a.clone(), b.clone()])), Some("particle"))?;
    let ba = Axis::new(2, Some((&particles, vec![b.clone(), a.clone()])), Some("particle"))?;
    let xyz = Axis::new(3, None, Some("component"))?;

    let mut x = Field::new(ab, xyz.clone(), Values([
        scalar!(Real, F64, 1.)?, scalar!(Real, F64, 2.)?, scalar!(Real, F64, 3.)?,
        scalar!(Real, F64, 4.)?, scalar!(Real, F64, 5.)?, scalar!(Real, F64, 6.)?,
    ]))?;
    let v = Field::new(ba, xyz, Values([
        scalar!(Real, F64, 0.)?, scalar!(Real, F64, -2.)?, scalar!(Real, F64, 4.)?,
        scalar!(Real, F64, 2.)?, scalar!(Real, F64, 0.)?, scalar!(Real, F64, -2.)?,
    ]))?;

    let dt = scalar!(Real, F64, 0.5)?;
    let dx = (&v).result_in(NEW_OBJ).scalar_multiplication(&dt)?.finish();
    (&mut x).result_in(SAME_OBJ)
        .componentwise_addition(&dx, Pairing::ALIGNED)?.finish();

    let za = x.borrow_member(ByIndex([&a]), Access::READ)?.read_component(Flat(3))?;
    let zb = x.borrow_member(ByIndex([&b]), Access::READ)?.read_component(Flat(3))?;
    assert_eq!(za, scalar!(Real, F64, 2.)?);
    assert_eq!(zb, scalar!(Real, F64, 8.)?);
    Ok(())
}
```

A arrives at **(2, 2, 2)** and B at **(4, 4, 8)**. The assertions check their third coordinates. The [complete particle example](examples/particles.rs) checks every coordinate and reports allocation and layout activity.

## Mathematical objects

`NEW_OBJ` gives the displacement an independent identity. `SAME_OBJ` updates the tracked positions. The component dtype stays `F64` throughout. Changing precision requires an explicit conversion.

| What you have | What to use |
| --- | --- |
| One time interval | A `Scalar` with a domain and a component dtype |
| One displacement or a linear map | A `Vector` or `Matrix` |
| A fixed set of grid axes | A `Tensor` with one axis per dimension |
| A changing population of vectors | A `Family` with a separate membership axis |
| Connections between particles | A `Graph` with explicit endpoints |

See [choosing an object](docs/readme/objects.md), [index identity](docs/readme/indices.md) and [result destinations](docs/readme/result-in.md).

## Intelligent execution

**Express the mathematics. Automate the optimization.**

At ten million particles, moving a field between processors can cost more than the arithmetic. Start with [automatic placement](docs/readme/execution.md) and a resource budget. Measure repeated updates separately from startup, allocation and first use. For eligible operations, the runtime weighs the available CPU workers, GPU capacity and data transfers. It can reuse unchanged inputs on the GPU. On the CPU it can use Rayon, SIMD and specialized matrix kernels. The [mixed example](examples/mixed.rs) makes placement explicit for each operation.

Wishbone manages uniform, sparse and dense storage. A write can require a representation change. General layout optimization based on an object's entire access history remains a design goal. See [storage decisions](docs/readme/layout.md) and [runtime diagnostics](docs/readme/runtime.md) to inspect a real workload.

## Scientific reliability

For a stochastic ensemble, give each random variable a named stream and each event a stable address. Checkpoint the fields and stream together. Preserve the units, model parameters and build information alongside them. Test the next step after restoring.

- [Explicit precision](docs/readme/dtype.md) keeps the numerical choice visible.
- [Randomness](docs/readme/randomness.md) explains which draws repeat across runs.
- [Snapshots](docs/readme/snapshots.md) cover integrity checks and the caller's role in storage.
- [Failure boundaries](docs/readme/errors.md) explain which changes survive an error.

## Performance measurements

In the 0.0.2 release study, a 131,075-entry field update took **10.54 µs** per recurring step against **13.33 µs** for 12-worker Rust. All 21 large workloads passed the sustained criterion with default logging. Full diagnostic logging across three sizes yielded 27 passes, 34 failures and two inconclusive comparisons. The separate ordered-ring and stochastic replays matched reference values and ran slower.

These results apply to the measured revision and hardware. See [how to measure your workload](docs/readme/performance.md) for a comparison that includes the cost of moving data.

<!-- repository-only -->
[Release evidence](docs/measurements/a94382a/README.md) · [All studies](docs/measurements/README.md) · [Reproduce the checks](benches/README.md)
<!-- end-repository-only -->

## Ecosystem

When particles interact, their accelerations depend on the evolving state. [Wishbone Physics](physics/README.md) adds force laws, integration, thermal baths, networks and discrete models on the same runtime. Enable `cuda` on your application dependency for [NVIDIA acceleration](cuda/README.md). Cargo selects the matching backend.

## Documentation

| I want to… | Start here |
| --- | --- |
| Understand how to design a calculation | [User memos](docs/readme/README.md) |
| Find an operation and its exact Rust signature | [API catalog](docs/catalog/README.md) and [name index](docs/catalog/names.md) |
| Check the rules for an operation | [Public contracts](docs/contracts/api/README.md) |
| Understand implementation scope and execution limits | [Specification](docs/contracts/README.md) and [immediate execution guide](docs/contracts/immediate.md) |

## Using Wishbone with an AI assistant

Give a permitted assistant the following instruction with your project's dependency versions.

> Before implementing anything, read the matching [Wishbone catalog](docs/catalog/README.md), search the [name index](docs/catalog/names.md) and check the relevant signatures. Compose every mathematical operation through Wishbone's public API. If a primitive is missing, report the gap before implementing that part.

## License and stability

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

The native data contract stays at `v0.1` during development. This label does not guarantee compatible encodings across releases. Retain the exact producing version when archiving results.

# Wishbone Physics

**From equations of motion to reproducible experiments.**

Wishbone Physics gives a [Wishbone](../README.md) calculation a physical state, a law of motion and a clock. Advance particles, spring chains, changing networks or discrete populations. Inspect each accepted state immediately and checkpoint the data needed for the next step.

[First experiment](#one-step-of-a-harmonic-oscillator) · [Model guides](docs/readme/README.md) · [Physics API](docs/catalog.md) · [Numerical API](../docs/catalog/README.md)

## Installation

Add the model layer to a Rust application. It re-exports Wishbone 0.0.3 as `wishbone_physics::wishbone` and shares its process-wide runtime. The numerical dependency needs a C toolchain, Make and M4 for the first build.

```sh
cargo add wishbone-physics@=0.0.2
```

## One step of a harmonic oscillator

A unit mass starts at rest one unit from equilibrium. A spring with unit stiffness gives it acceleration **a = −x**. With velocity Verlet and a time step of 1, the first half kick gives velocity −½. The drift brings the mass to ½. Evaluating the spring there gives a final velocity of −¾.

Paste this experiment into `src/main.rs` and run `cargo run`.

```rust
use wishbone_physics::{prelude::*, wishbone::Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let particle = Particle {
        position: [one],
        velocity: [zero],
        mass: Mass::new(one)?,
        status: Status::Mobile,
    };
    let mut state = Motion::new(vec![particle], zero, 0)?;
    let springs = SpringChain {
        tether: Stiffness::new(one)?,
        coupling: Stiffness::new(zero)?,
        periodic: false,
    };
    let dt = TimeStep::new(one)?;
    (&mut state).result_in(SAME_OBJ).transition(|old| {
        old.advance(dt, Integrator::VelocityVerlet, |stage| Ok(springs.totals(stage)?.0))
    })?.finish();

    let p = state.particles()[0];
    assert_eq!(p.position, [scalar!(Real, F64, 0.5)?]);
    assert_eq!(p.velocity, [scalar!(Real, F64, -0.75)?]);
    assert_eq!(state.clock(), (one, 1));
    Ok(())
}
```

These are the discrete values for one deliberately large step. For a convergence check, halve the interval, take twice as many steps and compare with **x(t) = cos(t)** at the same final time. See [equations of motion](docs/readme/equations.md) and [choosing an integrator](docs/readme/integrators.md).

## Choose a model

| Scientific question | Start with |
| --- | --- |
| How do forces move a collection of masses? | [Particles and boundaries](docs/readme/particles.md) with `Motion<T, N>` |
| How does a disturbance propagate through identical masses? | Two site fields in [`ChainState<T>`](docs/catalog.md#chainstate) |
| Which connections form when endpoints have limited capacity? | [Evolving networks](docs/readme/networks.md) with `Network<N>` |
| How does a thermal bath affect the trajectory? | [Stochastic dynamics](docs/readme/stochastic.md) with `Bath<T>` |
| Which sites or categories change after each sweep? | [Discrete dynamics](docs/readme/discrete.md) with `Threshold` or `Categorical` |

## From one step to a study

Choose a [consistent unit system](docs/readme/units.md) and component precision. Use `NEW_OBJ` to compare two proposals from the same input. Use `SAME_OBJ` to commit a validated [transition](docs/readme/state.md). Record the model, integration settings and units alongside the [checkpoint](docs/readme/restart.md). Check that a restored run produces the expected next state.

The `cuda` feature enables [eligible NVIDIA operations](../cuda/README.md). Whole-field chain arithmetic and stencils can use the GPU. Chain energy observations and noise preparation run on the host. Network acceleration covers the nearest-image batch. Topology decisions, radial laws and accumulation run on the host. Allow memory for application-owned particle lists and topology in addition to runtime buffers.

## Extending a model

Use [custom laws](docs/readme/custom.md) to express a new physical interaction and [the migration guide](docs/readme/migration.md) to compare an existing Physics-in-Parallel study. The [model tests](tests/models.rs) exercise the scenarios in the catalog. The independent open-chain solver carries an [MIT notice](THIRD_PARTY.md).

## Using Wishbone with an AI assistant

Give a permitted assistant this instruction.

> Before implementing anything, read the matching [physics catalog](docs/catalog.md) and [Wishbone catalog](../docs/catalog/README.md). Check the relevant signatures. Use the model API for physical laws and compose every mathematical operation through Wishbone's public API. Report any missing primitive before implementing that part.

## License and stability

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](../LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

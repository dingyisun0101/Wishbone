# Wishbone Physics

**From equations of motion to reproducible experiments.**

Wishbone Physics is a Rust library for simulating particles, fields, evolving networks and discrete populations. Its API follows the way physicists describe an experiment. State the physical quantities and laws, choose how to integrate the equations and specify what to observe. You can change the integrator without rewriting the force law.

**Explicit over implicit.** The API names quantities by their physical meaning. You can read which particles interact, which boundary conditions apply and how the state evolves. Distinct types let Rust catch a mix-up between physical quantities even when they use the same numerical precision.

**Automatic, safe parallelism under explicit resource limits.** Run independent replicas with [one shared worker budget](../README.md#parallel-calculations). Wishbone schedules the numerical work inside each replica automatically. Rust keeps mutable states separate, and results stay in input order even when simulations finish out of order.

**Resume from an accepted step.** [Wishbone](../README.md) supplies typed arithmetic, indexed randomness and a shared CPU and GPU runtime. Save the state, clock and random stream together so you can replay the next stochastic event under the same model settings.

**Measured end to end.** In the 0.0.1 CPU study, median run times across [six small model scenarios](#performance-measurements) ranged from **26 to 529 µs**, including construction and validation. The stochastic scenario took **171 µs** to initialize the system, evolve it and verify that a restart reproduced the next step.

[Model guides](docs/readme/README.md) · [Physics API](docs/catalog.md) · [Numerical API](../docs/catalog/README.md) · [First experiment](#one-step-of-a-harmonic-oscillator)

## Choose a model and its imports

`wishbone_physics::prelude::*` brings in the Wishbone prelude and the common types `Quantity`, `Mass`, `TimeStep`, `Motion`, `Particle`, `Population`, `Status` and `Integrator`. Add the module for your model. For example, import `wishbone_physics::{fields, mechanics}` and use `fields::SpringChain` with `mechanics::Stiffness`. Pair laws live in `interactions`, baths in `thermal`, bonds in `network` and discrete states in `discrete`. Import numerical subjects through `wishbone_physics::wishbone`.

<!-- repository-only -->
```mermaid
flowchart TD
    A{"What evolves?"}
    A -->|Particles| P["Motion and mechanical quantities"]
    P -->|Pair forces| I["interactions"]
    P -->|Persistent bonds| N["network"]
    P -->|Thermal fluctuations| T["thermal"]
    A -->|Whole spring chain| F["fields"]
    A -->|Thresholds or categories| D["discrete"]
```
<!-- end-repository-only -->

Use `parallel::map` across independent trajectories. Inside a trajectory, ordinary operations such as a tensor's `.map(...)` choose their own execution strategy. Keep dependent time steps and proposals within a categorical sweep in order. If one trajectory fails, `error.branches` identifies all failed inputs. Successful updates to separate trajectories remain in effect.

## Why the API distinguishes physical quantities

A mass and a timestep can both have the numerical value 1. Giving them distinct types, `Mass` and `TimeStep`, lets Rust reject a timestep where a mass is required. Constructors check the allowed range. You choose a consistent [unit system](docs/readme/units.md).

The names also tell you which form of a physical law to use. For a drag force **F = −b v**, the [thermal bath](docs/readme/stochastic.md) takes the relaxation rate `FrictionRate`, **γ = b/m**. Its `ThermalEnergy` parameter is **k<sub>B</sub>T** in your chosen energy units.

## Why the API separates a proposal from a transition

An integrator may evaluate a force several times before it can accept one step. Each evaluation needs the positions, velocities and time of its own stage. That’s why the force callback receives a complete stage and why `advance` returns a proposed successor.

Use `NEW_OBJ` to compare two trajectories starting from the same state or `SAME_OBJ` to continue one trajectory. The force law and integrator calls stay identical. A [transition](docs/readme/state.md) validates the complete proposal before it can replace the original.

If any stage fails, the original state and clock remain available. The same rule applies when a proposal couples motion to a change in network connections.

## Choose a model

| Scientific question | Start with |
| --- | --- |
| How do forces move a collection of masses? | [Particles and boundaries](docs/readme/particles.md) with `Motion<T, N>` |
| How does a disturbance propagate through identical masses? | Two site fields in [`ChainState<T>`](docs/catalog.md#chainstate) |
| Which connections form when endpoints have limited capacity? | [Evolving networks](docs/readme/networks.md) with `Network<N>` |
| How does a thermal bath affect the trajectory? | [Stochastic dynamics](docs/readme/stochastic.md) with `Bath<T>` |
| Which sites or categories change after each sweep? | [Discrete dynamics](docs/readme/discrete.md) with `Threshold` or `Categorical` |

## Keep the right quantities together

Use [Wishbone indices](../docs/readme/indices.md) to align measurements by identity before building a physical state. A pair of sensors can report displacement and velocity in different orders. Matching the site labels first prevents an apparent wave from emerging solely because the two files disagree on row order.

For a spring chain, site order also determines which masses are neighbors. Put both fields in physical chain order. `ChainState` checks that displacement and velocity have identical, nonempty site axes. For a particle network, keep the correspondence between particle labels and the one-based endpoint positions used by `Network`.

## From one step to a study

**Upgrading to 0.0.5.** The [thermal bath](docs/readme/stochastic.md) computes noise variance from the damping coefficient at the selected precision. If positive friction gives a coefficient that rounds to one, the step returns an error. Wishbone 0.0.6 also changes the [indexed random stream mapping](../docs/readme/randomness.md#preserve-the-address-scheme). Keep the original build to resume a revision 1 stream.

Record the model, integration settings and units alongside the [checkpoint](docs/readme/restart.md). Compare the next accepted state after restoration with an uninterrupted run.

For GPU work, check [which parts of a physics step can run on the device](../docs/readme/cuda/operations.md#physics-workloads). Include the host stages when timing a complete step.

## Performance measurements

The [model benchmark](benches/models.rs) ran each [scenario](tests/scenarios/mod.rs) once to warm up, then timed 11 runs on an Intel Core i9-13900KF. Each median covers a complete scenario with its checks.

| Scenario | Median time |
| --- | ---: |
| Mechanics and boundary conditions | 25.95 µs |
| Integrators and rejected updates | 30.55 µs |
| Discrete dynamics | 32.86 µs |
| Network evolution | 53.23 µs |
| Stochastic dynamics and restart | 171.45 µs |
| Chain fields and particle comparisons | 529.31 µs |

These measurements give a baseline for checking changes to the models. They cover small, fixed inputs on the CPU. For a large simulation, measure your actual system size, integration method and observation schedule.

<!-- repository-only -->
![Median and range of 11 runs per model. Chain fields took the longest and varied most.](docs/figures/scenarios.svg)

[Recorded timings](../docs/measurements/a94382a/physics.csv) · [Benchmark procedure](../benches/README.md#physics-models)
<!-- end-repository-only -->

## Installation

Add the model layer to a Rust application. It re-exports Wishbone as `wishbone_physics::wishbone` and shares its process-wide runtime. The numerical dependency needs a C toolchain, Make and M4 for the first build.

```sh
cargo add --git https://github.com/dingyisun0101/Wishbone wishbone-physics
```

For NVIDIA acceleration, add `--features cuda` to that command. Wishbone Physics forwards the feature to Wishbone. Follow [Wishbone’s setup and verification guide](../docs/readme/cuda/setup.md) to check the device and the runtime limits.

## One step of a harmonic oscillator

A unit mass starts at rest one unit from equilibrium. A spring with unit stiffness gives it acceleration **a = −x**. With velocity Verlet and a time step of 1, the first half kick gives velocity −½. The drift brings the mass to ½. Evaluating the spring there gives a final velocity of −¾.

Paste this experiment into `src/main.rs` and run `cargo run`. The scalar values can be prepared before startup. `Mass::new(one)?` still validates that the mass is finite and positive.

```rust
use wishbone_physics::{prelude::*, fields::SpringChain, mechanics::Stiffness, wishbone::Result};

fn main() -> Result<()> {
    let zero = scalar!(Real, F64, 0.0);
    let one = scalar!(Real, F64, 1.0);
    let particle = Particle {
        position: [one],
        velocity: [zero],
        mass: Mass::new(one)?,
        status: Status::Mobile,
    };
    Runtime::DEFAULT.start()?;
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
    assert_eq!(p.position, [scalar!(Real, F64, 0.5)]);
    assert_eq!(p.velocity, [scalar!(Real, F64, -0.75)]);
    assert_eq!(state.clock(), (one, 1));
    Ok(())
}
```

These are the discrete values for one deliberately large step. For a convergence check, halve the interval, take twice as many steps and compare with **x(t) = cos(t)** at the same final time. See [equations of motion](docs/readme/equations.md) and [choosing an integrator](docs/readme/integrators.md).

## Extending a model

Use [custom laws](docs/readme/custom.md) to express a new physical interaction and [the migration guide](docs/readme/migration.md) to compare an existing Physics-in-Parallel study. The [model tests](tests/models.rs) exercise the scenarios in the catalog. The independent open-chain solver carries an [MIT notice](THIRD_PARTY.md).

## Reading the API catalog

Open the [CSV catalog](docs/catalog.csv) as UTF-8 with a comma delimiter and a header row. Filter `usage` by **Common usage** for everyday calculations, **Expert usage** for specialized methods or **Developer usage** for implementation contracts and trait details. The `projected_frequency` column estimates how often an application may need an entry. It records an editorial estimate independent of runtime measurements.

For a time step, search `path` for `::advance`. Choose `Motion` for particles or `ChainState` for a displacement field. Check `inputs` for the integrator and `output` for the proposed state. For ordered updates search `::sweep` and read the [categorical sweep guide](docs/readme/discrete.md#sequential-sweeps). Use the [numerical CSV](../docs/catalog/api.csv) for the underlying mathematical operations.

Use `description` to choose the operation and `declaration` to confirm its full Rust signature. Overloads share a path. Keep the row matching your receiver, dtype and destination. A declaration marked `Not callable` describes a type or bound.

## Using Wishbone with an AI assistant

Give a permitted assistant this instruction.

> Before implementing anything, read the [CSV catalog](docs/catalog.csv) for the exact dependency version. Search all usage groups, match the receiver and input and output types, then read the matching [physics catalog](docs/catalog.md) and [Wishbone catalog](../docs/catalog/README.md). Check the relevant signatures. Use the model API for physical laws and compose every mathematical operation through Wishbone's public API. Report any missing primitive before implementing that part.

## License and stability

Treat every pre-1.0 update as breaking. Pin the versions used for a study and keep its environment with the results.

[MIT + NO ANTHROPIC (MITNA-1.1.471)](../LICENSE) restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See the complete license for its terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

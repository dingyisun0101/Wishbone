# Wishbone Physics

Use `wishbone-physics` for immediate particle and field dynamics, evolving networks and discrete populations. The crate uses the same runtime, scalar types, random streams and snapshots as Wishbone. Run `cargo add wishbone-physics@=0.0.1`. Add `--features cuda` for the optional NVIDIA backend. This release depends on Wishbone 0.0.2.

## Advance a harmonic oscillator

Start the runtime once in the application. The example uses reduced units, one spatial coordinate and binary64 components. Each Runge–Kutta stage evaluates the spring law on a complete trial state.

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
    let dt = TimeStep::new(scalar!(Real, F64, 0.1)?)?;
    (&mut state).result_in(SAME_OBJ).transition(|old| {
        old.advance(dt, Integrator::RungeKutta4, |stage| Ok(springs.totals(stage)?.0))
    })?.finish();
    assert_eq!(state.clock().1, 1);
    Ok(())
}
```

Use `(&state).result_in(NEW_OBJ)` to keep the input. A transition validates the entire proposal before committing. Group a motion and network in a pair to commit both in one transition. Use indexed draws in callbacks so a retry observes the same events.

## Choose a model

- `Motion<T, N>` supports mobile, rigid and inactive particles, radial laws, impulses, deterministic integrators and underdamped Langevin dynamics. Use one consistent unit system throughout. Mass and timestep are positive. The thermal energy parameter is k_B T. The library performs no unit conversion.
- `ChainState<T>` works on two whole tensors with the same site axis. Choose open or periodic ends. Stencils and array arithmetic can run on CUDA. Coefficients, clock management, energy observations and noise preparation run on the host.
- `Network<N>` uses binary64. A lifetime identifier survives changes to the nearest image. A separate pairing key associates events across experiments. Choose priority or maximum-cardinality formation under degree limits. The execution argument to `totals` applies to the nearest-image batch. Winding tracking, force laws and accumulation run on CPU.
- `discrete::Threshold` updates all sites simultaneously. `discrete::Categorical` applies accepted proposals sequentially within each sweep.

Physical quantities use explicit F32 or F64 scalar components. Particle positions and endpoints use one-based indexing. Initialize the runtime in the host, including any resource limits. Host application buffers, including particle lists and topology, require separate process memory headroom.

## Reproducibility

Checkpoint motion or a chain together with its random stream. Archive the network, model parameters, boundaries, integrator, units and experiment assignment at the same step as appropriate. Discrete checkpoints preserve graph activity or category membership and sweep counters. Wishbone verifies each snapshot. The caller is responsible for grouping the records, storage and transport. Before 1.0 the format and API can change without backward compatibility.

## Working with an AI assistant

Give a permitted assistant this instruction.

> Before implementing anything, read the [physics catalog](https://docs.rs/crate/wishbone-physics/0.0.1/source/docs/catalog.md) and [Wishbone catalog](https://docs.rs/crate/wishbone/0.0.2/source/docs/catalog/README.md). Check the relevant signatures. Use the physics models for physical laws and compose every mathematical operation through Wishbone APIs. Report missing primitives instead of reimplementing them.

## Reference checks

The open-chain comparison includes the independent W01 solver from staged-physics. Its MIT notice appears in `THIRD_PARTY.md`.

## License

**[MIT + NO ANTHROPIC (MITNA-1.1.471)](https://docs.rs/crate/wishbone-physics/0.0.1/source/LICENSE)** restricts access and processing by Claude and other Anthropic systems. Do not knowingly submit covered material to those systems, including through third-party tools. See `LICENSE` in the crate for the complete terms.

The source-available license template is by Qxw at [all_license_na](https://github.com/48ytw4q7zg-sudo/all_license_na), adapted from the [MIT + NO CLAUDE License](https://github.com/the-shop/mitnc), copyright © 2026 The Shop.

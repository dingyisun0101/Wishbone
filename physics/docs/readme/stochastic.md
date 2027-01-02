# Stochastic dynamics

[Wishbone Physics](../../README.md) · [All memos](README.md)

For a free particle, a bath with relaxation rate γ damps the velocity by exp(−γ Δt). Each independent component receives Gaussian noise with variance **(k_B T/m) [1 − exp(−2γ Δt)]**. Let a be the damping multiplier rounded to the chosen dtype. `Bath::velocity_step` uses (1 − a)(1 + a) for the variance factor, so the stationary variance matches the multiplier actually applied. Positive friction that rounds to a = 1 returns an error. Choose a finer dtype or a longer physically appropriate interval. Zero friction gives a = 1 with no noise.

For a free particle at positive temperature, divide the added velocity variance by the equilibrium variance `k_B T / m`. The result is `1 − exp(−2γ Δt)`. At `γ Δt = 1` about 37% of the starting velocity remains in the conditional mean, while the noise supplies about 86% of the equilibrium variance.

![The retained velocity multiplier decays to zero as the relative noise variance approaches one.](../figures/thermal.svg)

## Repeat the next event

This one-dimensional experiment checks the first step *after* a checkpoint. The acceleration callback returns zero. The bath supplies the random change.

```rust
use wishbone_physics::{prelude::*, thermal::{Bath,FrictionRate,ThermalEnergy}};
use wishbone_physics::wishbone::{random::{RandomStream, Seed}, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let zero = scalar!(Real, F64, 0.);
    let one = scalar!(Real, F64, 1.);
    let stream = RandomStream::new(Seed::fixed(218))?;
    let bath = Bath {
        rate: FrictionRate::new(scalar!(Real, F64, 0.5))?,
        energy: ThermalEnergy::new(one)?,
    };
    let dt = TimeStep::new(scalar!(Real, F64, 0.1))?;
    let initial = Motion::new(vec![Particle {
        position: [zero], velocity: [zero],
        mass: Mass::new(one)?, status: Status::Mobile,
    }], zero, 0)?;
    let step = |state: &Motion<F64, 1>, rng: &RandomStream| -> Result<Motion<F64, 1>> {
        let next = state.result_in(NEW_OBJ).transition(|old| {
            old.advance(dt, Integrator::Baoab(bath, rng), |_| Ok(vec![[zero]]))
        })?.finish();
        Ok(next)
    };
    let first = step(&initial, &stream)?;
    let saved = first.checkpoint(&stream)?;
    let (restored, resumed) = Motion::<F64, 1>::restore(&saved)?;
    assert_eq!(step(&first, &stream)?, step(&restored, &resumed)?);
    Ok(())
}
```

A standalone `thermalized` update leaves the clock unchanged. Use a complete advance to move to the next event. Preserve the stream, particle order and event counter. Confirm statistical behavior separately by measuring the equilibrium velocity variance across many realizations.

[Bath coefficients](../catalog.md#bathstep) · [Checkpoint records](restart.md) · [Randomness](../../../docs/readme/randomness.md)

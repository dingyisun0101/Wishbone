# Wishbone Physics user memos

[First experiment](../../README.md#one-step-of-a-harmonic-oscillator) · [Physics catalog](../catalog.md) · [Numerical library](../../../README.md) · [Visual guide](../../../docs/README.md) · [GPU execution in Wishbone](../../../docs/readme/cuda/README.md)

## Design an experiment

1. [From equations of motion to code](equations.md) — What should a stage callback return?
2. [Physical quantities and units](units.md) — Which choices belong in the experiment record?
3. [State, evolution and observation](state.md) — When is a step safe to commit?
4. [Choosing an integrator](integrators.md) — How do I test the time step?

## Choose the dynamics

5. [Particles and boundaries](particles.md) — Which image and cutoff define a pair?
6. [Evolving networks](networks.md) — Which bonds survive a topology change?
7. [Stochastic dynamics](stochastic.md) — How do I repeat the next stochastic step?
8. [Discrete and collective dynamics](discrete.md) — Who sees a change within one sweep?

## Reproduce and extend

9. [Checkpointing and restart](restart.md) — Which records belong together?
10. [Custom models](custom.md) — Where does a new physical law belong?
11. [Migrating from Physics-in-Parallel](migration.md) — Which comparisons establish agreement?

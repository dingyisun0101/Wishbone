# From equations of motion to code

[Wishbone Physics](../../README.md) · [All memos](README.md)

For a mass attached to a spring, the two equations are **dx/dt = v** and **dv/dt = −kx/m**. The [first experiment](../../README.md#one-step-of-a-harmonic-oscillator) uses unit mass and stiffness. A single site has no adjacent springs. Its tether supplies the entire restoring force.

## Follow the callback

`Motion::advance` asks for one acceleration vector per particle at each trial stage. The argument contains the stage positions, velocities and time. Read these values inside the callback. Reading the initial position at every stage turns the oscillator into a constant-acceleration problem for the duration of the step.

`SpringChain::totals(stage)` returns accelerations and total potential energy. Its first result already accounts for mass. For a custom force, divide each force by its own mass once. A useful check is to double the mass while keeping displacement fixed. The initial acceleration should halve.

## Extend to a field

For distinct masses or particle statuses keep `Motion`. For identical masses with one displacement component per site, use `ChainState` with displacement and velocity tensors on the same site axis. An open end has no outside spring. A periodic chain adds the closing bond. Compare a short chain site by site before moving to a large field.

[Motion](../catalog.md#motion) · [SpringChain](../catalog.md#springchain) · [ChainState](../catalog.md#chainstate)

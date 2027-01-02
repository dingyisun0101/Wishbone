# Custom models

[Wishbone Physics](../../README.md) · [All memos](README.md)

Suppose an external linear drag must accompany a spring. With rate γ, the required acceleration is **a_spring − γv**. Start with the accelerations from `SpringChain::totals(stage)`. For each mobile particle use the velocity from the same stage, form the drag with `scalar_multiplication` and subtract it with `scalar_subtraction`. Preserve the component dtype. Return a complete acceleration vector for every particle.

Use an integrator that evaluates the coupled position and velocity law, such as `RungeKutta4`. At zero drag, compare against the existing spring calculation. At zero spring stiffness, check exponential velocity decay. For an equilibrium heat bath, use the existing `Bath` model to include its matching noise.

## Where the extension belongs

- For a radial interaction, supply the potential and signed outward force through `PairValue` to the pair evaluator. Verify the derivative and cutoff behavior.
- For a coupled update, use one transition and keep external observations outside the stage callback.
- For a new numerical primitive, first check the [Wishbone catalog](../../../docs/catalog/README.md). Keep physical parameters and experimental policy in the model layer.

Import specialist types through `wishbone_physics::{mechanics, interactions, fields, thermal, network, discrete}` and numerical modules from `wishbone_physics::wishbone`. Reuse the host runtime.

[PairValue](../catalog.md#pairvalue) · [Integrator choices](integrators.md) · [Motion](../catalog.md#motion)

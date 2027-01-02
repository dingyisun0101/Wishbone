# Choosing an integrator

[Wishbone Physics](../../README.md) · [All memos](README.md)

Start with a system whose trajectory or equilibrium distribution you can check. In the unit oscillator, the initial state is (1, 0). One step of length 1 gives the following discrete results.

| Integrator | Position | Velocity | Evaluation rule |
| --- | ---: | ---: | --- |
| `ExplicitEuler` | 1 | −1 | Evaluate drift and acceleration on the old state. |
| `SemiImplicitEuler` | 0 | −1 | Update velocity before the drift. |
| `VelocityVerlet` | ½ | −¾ | Evaluate position-dependent forces around a full drift. |
| `RungeKutta4` | 13/24 | −5/6 | Evaluate four coupled trial stages. |

The exact solution at time 1 is `(cos(1), −sin(1))`. Both Euler variants predict the same velocity here. Their different drift rules put them on opposite sides of the exact position.

![Absolute position and velocity errors after one unit step. Runge–Kutta 4 has the smallest errors for this step.](../figures/oscillator.svg)

For underdamped Langevin motion, `Baoab` inserts an Ornstein–Uhlenbeck velocity update between two half drifts, with half kicks at the ends. It requires a bath and a random stream.

## Check the step size

Fix the final time. Run with h, h/2 and h/4 and compare position, phase and energy at common times. A small energy error alone can conceal a phase error. Examine the fastest mode when adding stiff springs. Repeat the study if contact events or boundary crossings change the smoothness of the trajectory.

For a stochastic model, also compare distributions over independent realizations. Equal seeds at different step sizes alone do not couple the noise over equal physical intervals.

[Integrator API](../catalog.md#integrator) · [Reference scenarios](../../tests/scenarios/mod.rs) · [Stochastic steps](stochastic.md)

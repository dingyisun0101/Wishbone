# Migrating from Physics-in-Parallel

[Wishbone Physics](../../README.md) · [All memos](README.md)

Freeze a small reference run with its original environment. Keep the initial state, one accepted step, a boundary event, a restart and several final observables. Preserve the units, summation order, dtype, seed and event ordering used by the reference.

| Existing calculation | Starting point | First comparison |
| --- | --- | --- |
| Particle list and physical fields | `Motion` or indexed Wishbone families | Identity, order, status and per-particle mass |
| Open or periodic elastic chain | `SpringChain` or `ChainState` | End forces, closing bond and total energy |
| Persistent interactions | `Network` and `Bond` | Images, exclusions, retirement order and accepted events |
| Thermal motion | `Bath` and indexed streams | Coefficients, event addresses and equilibrium moments |
| Graph activity or category counts | `Threshold` or `Categorical` | Synchronous or sequential update order |

Reproduce the deterministic cases on CPU first. Compare individual accelerations before integrating. A matched seed only reproduces draws when the generator, stream assignment and transformation also match. For an intentionally different generator, compare distributions under a declared tolerance.

Measure a complete update and observation cycle after checking the results. Historical ordered-ring and stochastic tests agreed with the references and ran slower. Measure your own workload before moving it. The model API executes immediately. Existing deferred plans must be expressed as explicit steps.

[Model scenarios](../../tests/scenarios/mod.rs) · [Coverage map](../../../docs/contracts/immediate.md) · [Performance](../../../docs/readme/performance.md)

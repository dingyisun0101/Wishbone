# Physical quantities and units

[Wishbone Physics](../../README.md) · [All memos](README.md)

Choose a length L, mass M and time τ. In a reduced-unit oscillator, taking τ = √(m/k) and M = m gives unit mass and unit stiffness. A numerical time step of 0.01 then means 0.01 τ. Store all three scales so that a measured velocity can later be multiplied by L/τ.

| Parameter | Dimensions | Accepted value |
| --- | --- | --- |
| `Mass` | M | Finite and positive |
| `TimeStep` | τ | Finite and positive |
| `Stiffness` | M/τ² | Finite and nonnegative |
| `FrictionRate` | 1/τ | Finite and nonnegative |
| `ThermalEnergy` | ML²/τ² | Finite and nonnegative |

Give the bath **k_B T** in your energy units. If the input is a drag coefficient in force per velocity, first divide it by the mass to obtain the relaxation rate. Recording only the numerical temperature loses both choices.

The wrappers validate the parameter role and range. The caller supplies a consistent unit system. Keep the same explicit F32 or F64 precision across a calculation. Network quantities require F64.

[Quantity](../catalog.md#quantity) · [Bath](../catalog.md#bath) · [Domain and dtype](../../../docs/readme/dtype.md)

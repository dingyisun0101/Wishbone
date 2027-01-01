# Particles and boundaries

[Wishbone Physics](../../README.md) · [All memos](README.md)

A mobile particle responds to forces. A rigid particle can exert a force while remaining fixed. An inactive particle contributes neither endpoint to a physical interaction. Physical endpoint numbers start at one. The Rust slice returned by `particles()` starts at offset zero.

## Define separation and sign

`RadialLaw::evaluate` takes a strictly positive separation and returns the potential and its negative radial derivative. Positive outward force means repulsion. A stretched Hooke spring attracts. The power law specifies a force exponent, with a logarithmic potential at exponent −1.

An inclusive `Window` restricts distances. To make the potential and force vanish at a cutoff, use `force_shifted` with the law evaluated at that cutoff and apply the cutoff separately. Check points just inside, on and outside the boundary.

For networks, `Separation::Cartesian` uses an ordered norm. `SquaredExclusion(ε)` skips nonfinite sums of squares and values at or below ε. The threshold has dimensions of length squared. Document the exclusion because it changes which pairs contribute.

## Choose the boundary and image separately

`bounded` applies an open, periodic or reflecting convention per coordinate. Two particles near opposite faces of a periodic box can be close neighbors. Match the geometry used in the force evaluation to the box. A permanent connection may need to follow a continuous winding even when a different image becomes nearer.

[Boundary](../catalog.md#boundary) · [RadialLaw](../catalog.md#radiallaw) · [Network images](networks.md)

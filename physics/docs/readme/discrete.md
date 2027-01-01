# Discrete and collective dynamics

[Wishbone Physics](../../README.md) · [All memos](README.md)

Two sites share a unit-weight edge. The first site starts active. Each becomes active when its neighbor's influence strictly exceeds zero. After one synchronous step the second site is active and the first is quiet. A second step restores the original activity.

```rust
use wishbone_physics::{prelude::*, discrete::{Reduction, Threshold}, wishbone::Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let zero = scalar!(Real, F64, 0.)?;
    let one = scalar!(Real, F64, 1.)?;
    let mut sites = Threshold::new(
        vec![true, false], vec![zero; 2], vec![([1, 2], one)], Reduction::DegreeMean,
    )?;
    (&mut sites).result_in(SAME_OBJ).transition(Threshold::advance)?.finish();
    assert_eq!(sites.fields().0, [false, true]);
    assert_eq!(sites.fields().1, [one, zero]);
    assert_eq!(sites.advance()?.fields().0, [true, false]);
    Ok(())
}
```

`Sum` totals weights from active neighbors. `DegreeMean` divides by the full degree, including inactive neighbors. Isolated sites have zero influence. An equality with the threshold leaves the site inactive.

## Sequential sweeps

Use `Categorical` for a population of named categories with exact counts. A proposal reads the changes already accepted in the current sweep. Return `None` to end it. Save the proposal order or the random addresses that reproduce it. Changing the order can change the resulting population even with the same initial counts.

[Threshold](../catalog.md#threshold) · [Categorical](../catalog.md#categorical) · [Reference scenarios](../../tests/scenarios/mod.rs)

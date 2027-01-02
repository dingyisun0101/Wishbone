# Discrete and collective dynamics

[Wishbone Physics](../../README.md) · [All memos](README.md)

Two sites share a unit-weight edge. The first site starts active. Each becomes active when its neighbor's influence strictly exceeds zero. After one synchronous step the second site is active and the first is quiet. A second step restores the original activity.

```rust
use wishbone_physics::{prelude::*, discrete::{Reduction, Threshold}, wishbone::Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let zero = scalar!(Real, F64, 0.);
    let one = scalar!(Real, F64, 1.);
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

Choose `(&mut state).result_in(SAME_OBJ).sweep(propose)?.finish()` for an in-place sweep. Return `Some(discrete::Change::Assign { site, label })` or `Some(discrete::Change::Copy { source, destination })` inside `Ok`. Sites use one-based flat positions. Copy reads the current source category. Each effective replacement updates two counts. If a proposal fails, Wishbone reverses prior replacements and leaves the sweep clock unchanged. External effects such as consuming a random stream remain the caller's responsibility. With `(&state).result_in(NEW_OBJ)` the original population stays available.

```mermaid
flowchart TD
    A["Start an in-place sweep"] --> B["Read the current labels and counts"]
    B --> C{"Next proposal"}
    C -->|Assign or copy| D{"Valid sites and category?"}
    D -->|Yes| E["Journal any change and update both bins"]
    E --> B
    D -->|No| F["Undo changes in reverse order"]
    C -->|Error| F
    F --> G["Keep the previous clock"]
    C -->|None| H["Commit the counts and advance the clock"]
```

[Threshold](../catalog.md#threshold) · [Categorical](../catalog.md#categorical) · [Reference scenarios](../../tests/scenarios/mod.rs)

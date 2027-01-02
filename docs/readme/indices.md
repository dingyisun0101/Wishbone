# What is an index?

[Wishbone](../../README.md) · [All memos](README.md)

An index identifies a member of a mathematical set. A position locates that member on a particular axis. Particle A can be first in one field and third in another. Mode −1 can be the first mode, the last mode or absent from an observation.

## Choose the labels your equations use

An `IndexSet` accepts [integer, named and compound keys](../catalog/indexing.md#key). Use signed integers for mode numbers, names for components or ordered tuples for quantities identified by several labels. An index belongs to its set. Identical names in independently created sets refer to different members.

A labelled axis specifies which members are present and in what order. Logical positions start at one. A declared label of zero or −1 is an ordinary identity. A negative label never counts backwards from the end of an axis.

## Five ways to find one measurement

Suppose a spectrum contains the modes 0, +1, −1 in that order, with two measured components x and y. The power in the y component of mode −1 occupies row 3, column 2.

| Address | Question |
| --- | --- |
| `ByIndex([&minus, &y])` | What is the power at mode −1 for component y? |
| `ByAxis([Identity(&minus), Position(2)])` | What is the second component of mode −1? |
| `Canonical([3, 2])` | What is in row 3, column 2? |
| `Flat(6)` | What is the sixth entry in logical order, with the last axis varying fastest? |
| `Mapped(&map, [&y, &minus])` | How do I use a component-first convention to query a mode-first table? |

```rust
use wishbone::{indexing::mapping::Mapped, prelude::*, Result};

fn main() -> Result<()> {
    let modes = IndexSet::new([0, 1, -1])?;
    let components = IndexSet::new(["x", "y"])?;
    let minus = modes.index(-1)?;
    let y = components.index("y")?;
    let rows = Axis::new(&modes, Some("mode"));
    let columns = Axis::new(&components, Some("component"));
    Runtime::DEFAULT.start()?;
    let mut power = Tensor::new([rows, columns], Fill(scalar!(Real, F64, 0.)))?;
    let measured = scalar!(Real, F64, 7.);
    power.write_component(ByIndex([&minus, &y]), measured)?;

    let map = power.indexer(["component", "mode"])?;
    assert_eq!(power.read_component(ByIndex([&minus, &y]))?, measured);
    assert_eq!(power.read_component(ByAxis([Identity(&minus), Position(2)]))?, measured);
    assert_eq!(power.read_component(Canonical([3, 2]))?, measured);
    assert_eq!(power.read_component(Flat(6))?, measured);
    assert_eq!(power.read_component(Mapped(&map, [&y, &minus]))?, measured);

    // Read the same data with the modes in ascending order.
    let sorted = power.borrow_slice::<View<'_, _, _, 2>>(
        Selection([AxisSelection::members([3, 1, 2]), AxisSelection::ALL]),
    )?;
    assert_eq!(sorted.read_component(ByIndex([&minus, &y]))?, measured);
    assert_eq!(sorted.read_component(Canonical([1, 2]))?, measured);
    assert_eq!(sorted.read_component(Canonical([3, 2]))?, scalar!(Real, F64, 0.));
    Ok(())
}
```

All five addresses agree in the original table. In the reordered view, mode −1 moves to the first row. The same identity lookup still finds it. The address `Canonical([3, 2])` now refers to the y component of mode +1. Build a new mapping for the reordered view before using mapped addresses there.

## Align measurements before combining them

In the [particle demonstration](../../README.md#matching-particles-across-two-fields), both instruments observe the same particles. Create `IndexSet::new(["A", "B"])` once and derive both axes from it. Keep the indices beside their values as you sort each field. `Pairing::ALIGNED` can then match A with A.

```mermaid
flowchart LR
    subgraph X["Position field"]
        A["First · A · z = 3"]
        B["Second · B · z = 6"]
    end
    subgraph V["Velocity field"]
        VB["First · B · vz = 4"]
        VA["Second · A · vz = −2"]
    end
    A --> ZA["A · 3 + 0.5 × (−2) = 2"]
    VA --> ZA
    B --> ZB["B · 6 + 0.5 × 4 = 8"]
    VB --> ZB
```

If two instruments use different catalogues, reconcile their identifiers at the input boundary. Check for duplicates, missing observations and mismatched populations. Wishbone can check the identities you give it. It cannot deduce that two different instrument codes refer to the same sample.

## Reuse a coordinate mapping

Use an `Indexer` when an instrument numbers channels in a different order from the simulation, or when several images of a periodic lattice refer to the same site. Define the correspondence with a table or a function. Wishbone checks the finite mapping at construction. A compatible mapping can serve several fields and compose with another mapping.

The inverse exists at a target coordinate only if exactly one source maps there. If two periodic images share a site, `inverse` reports ambiguity. If no channel maps to a coordinate, it reports a missing source. Keep any information needed to distinguish images when the experiment requires that distinction.

[Indexing rules](../contracts/indexing.md) · [Mapping API](../catalog/indexing-mapping.md) · [Component access](../contracts/api/tensors.md#component-addresses)

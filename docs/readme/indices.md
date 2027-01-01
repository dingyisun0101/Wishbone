# What is an index?

[Wishbone](../../README.md) · [All memos](README.md)

After sorting velocities by speed, the first row might belong to particle B. Particle A still has the same identity. How you ask for a value determines which fact you use.

| Address | Meaning in the particle example |
| --- | --- |
| `ByIndex([&a])` | The member identified by A in this family |
| `Canonical([2, 3])` | The second row and third component of a rank-two tensor |
| `Flat(3)` | The third logical entry, for example the z component of a vector |

Positions start at one. A flat position follows logical order even if the underlying buffer is compressed or a view permutes its axes.

## Share the set

Create `IndexSet::new(["A", "B"])` once. Derive both labelled axes from that set, listing their indices in the order the corresponding values arrive. `Pairing::ALIGNED` can then match A with A. A second independently created set with the same printed keys has a different identity.

If two instruments use different catalogues, reconcile their identifiers at the input boundary. Check for duplicates, missing observations and mismatched populations before declaring the correspondence. Positional pairing is appropriate only when the position itself defines the relationship.

## Reuse a mapping

When you repeatedly translate the same coordinates, use an indexer tied to the relevant axes. Recheck the mapping after changing membership. A physical layout change alone leaves the logical addresses intact.

[Indexing rules](../contracts/indexing.md) · [Mapping API](../catalog/indexing-mapping.md) · [Particle example](../../examples/particles.rs)

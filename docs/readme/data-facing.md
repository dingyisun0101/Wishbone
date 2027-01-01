# Thinking in mathematical objects

[Wishbone](../../README.md) · [All memos](README.md)

The [particle example](../../examples/particles.rs) has two rows of positions and two rows of velocities. Shape alone cannot tell you whose velocity belongs to each position.

In **data-facing programming**, objects carry the information that a calculation needs to interpret and check its inputs. Wishbone can represent the identity of particle A independently of the row where A happens to appear. The program supplies that identity once, when constructing the data.

## Decide what travels with the values

| Question | Where to put the answer |
| --- | --- |
| Who is moving? | A shared `IndexSet` with one member per particle |
| What does each member contain? | A vector with a component axis |
| How are components represented? | A domain and dtype, such as `Real, F64` |
| Which members participate in the addition? | A pairing policy on the operation |
| Should the previous state remain available? | The destination chosen with `result_in` |

Displacement and velocity can have identical Rust types. Wishbone cannot infer the time interval or the physical units from those types. Multiply velocity by the interval before adding it to a position. Keep the unit convention with the model.

## Check the interpretation

Permute only the velocity rows and move their labels with them. The final positions by particle should be unchanged. Then try exchanging the values while leaving the labels fixed. That second experiment describes a different physical state. The library cannot repair incorrect labels supplied at ingestion.

[Index identity](indices.md) · [Family operations](../catalog/calculate-family.md) · [Object contract](../contracts/objects.md)

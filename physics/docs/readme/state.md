# State, evolution and observation

[Wishbone Physics](../../README.md) · [All memos](README.md)

A trial state can be numerically valid and still belong to a rejected experiment. Decide which changes must survive together.

- To compare two integrators, start each calculation from a shared borrow with `NEW_OBJ`. Evaluate both at the same physical time.
- For an accepted update, `(&mut state).result_in(SAME_OBJ).transition(...)` checks the proposed successor before committing it. An invalid final stage leaves the input and clock unchanged.
- When a bond event transfers momentum, group motion and network together. Return both proposed successors from one transition. A failure in the impulse calculation must leave both original states available.

```mermaid
flowchart TD
    A["Current motion, topology and clock"] --> B["Evaluate trial stages"]
    B --> C["Propose the coupled successor"]
    C --> D{"Do all invariants hold?"}
    D -->|No| E["Keep the old state and clock"]
    D -->|Yes| F["Commit the complete successor"]
    F --> G["Observe, checkpoint or start the next step"]
    E --> H["Correct the proposal before retrying"]
```

## Observe the accepted state

Read the clock after the transition. `kinetic(Population::Mobile)` counts only moving degrees of freedom assigned mobile status. `Alive` includes rigid particles and `All` also includes inactive ones. The reported thermal energy is twice the kinetic energy divided by the selected Cartesian degree count, with zero for an empty selection. Check whether the intended observable also requires subtracting a bulk velocity.

For energy accounting, evaluate the potential and kinetic terms on the same accepted state. A stage's potential generally belongs to a different time. Write external records after acceptance. A transition cannot roll back file writes or outside mutations.

[Kinetic observations](../catalog.md#kinetic) · [Result destinations](../../../docs/readme/result-in.md) · [Coupled events](networks.md)

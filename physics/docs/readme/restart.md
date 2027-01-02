# Checkpointing and restart

[Wishbone Physics](../../README.md) · [All memos](README.md)

Choose an accepted step as the checkpoint boundary. For a coupled experiment, give all records the same experiment ID and step number. A valid checksum on two files cannot tell you that they describe different steps.

```mermaid
flowchart TD
    A["Select records from one accepted step"] --> B{"Same experiment and step?"}
    B -->|No| X["Reject the mixed records"]
    B -->|Yes| C["Verify each snapshot and restore the model"]
    C --> D["Resume with the saved event number and random stream"]
    D --> E{"Does the next accepted step match the reference?"}
    E -->|No| F["Check model settings, units, precision and stream mapping"]
    E -->|Yes| G["Continue the trajectory"]
```

| Record | What it preserves |
| --- | --- |
| `Motion` with its stream | Positions, velocities, masses, statuses, time and next event |
| `ChainState` with its stream | Displacement and velocity fields, common mass and clock |
| `Network` | Ordered bonds, laws, windows, relative images and retired lifetime IDs |
| `Threshold` | Graph, thresholds, reduction choice and activity |
| `Categorical` | Membership and sweep progress |

Keep an accompanying experiment record with the units, force configuration, boundaries, integrator, timestep, bath, controller state, random assignment and exact crate versions. Save any separate streams used by proposal callbacks. The application owns storage, transport and the decision that the whole group is complete.

## Verify a restart

Retain the uninterrupted run through one more accepted step. Restore the group with the same dtype and coordinate count. Compare the next clock, fields, topology events and observations with the uninterrupted run. Use exact comparisons where the replay contract applies. Keep the producing build for long-term studies.

[Executable restart check](stochastic.md) · [Wishbone snapshots](../../../docs/readme/snapshots.md) · [Physics API](../catalog.md)

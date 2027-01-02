# What belongs in a checkpoint?

[Wishbone](../../README.md) · [All memos](README.md)

To restart a particle calculation, save the positions, velocities and random state at the same accepted step. Include the index sets that connect related fields through the same dataset. Keep the model configuration, units, numerical policy, crate versions and next event number with the experiment.

## A minimal round trip

This example restores one coordinate and the stream used by the calculation. The named roots carry the numerical data. Metadata carries the application's clock.

```rust
use wishbone::{prelude::*, random::*, serialization::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let z = scalar!(Real, F64, 8.);
    let stream = RandomStream::new(Seed::fixed(731))?;
    let meta = Metadata::from([("next_step".into(), "18".into())]);
    let saved = Dataset::new([("z", &z), ("noise", &stream)], meta)?
        .serialize(Purpose::CHECKPOINT)?;
    let mut restored = saved.deserialize(Roots::ALL, Restore::WORKING)?;
    assert_eq!(restored.take::<Scalar<Real, F64>>("z")?, z);
    let _noise = restored.take::<RandomStream>("noise")?;
    assert_eq!(saved.describe().metadata["next_step"], "18");
    Ok(())
}
```

## Who handles the files?

Wishbone converts between Rust objects and an immutable snapshot. `parts()` exposes the manifest, digest and payload regions for the caller's storage or transport. Preserve all referenced regions. When receiving parts, use `Snapshot::from_parts` and verify the required roots. Check the expected digest against a trusted record if provenance matters.

```mermaid
flowchart TD
    A["One accepted state with shared indices"] --> B["Serialize the dataset"]
    B --> C["Manifest, digest and referenced regions"]
    C --> D["Application stores or transports all parts"]
    D --> E["Reconstruct the snapshot from its parts"]
    E --> F{"Required roots verify?"}
    F -->|No| G["Reject the checkpoint"]
    F -->|Yes| H["Restore and compare the next step with an uninterrupted run"]
```

Never edit serialized data manually. Restore a working object, make the correction through its API and capture a new revision. Test the next accepted step against an uninterrupted run before relying on a restart path.

[Serialization API](../contracts/api/datasets.md) · [Verification boundary](../contracts/integrity.md#verification-boundary) · [Randomness](randomness.md)

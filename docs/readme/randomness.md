# Which random draws will repeat?

[Wishbone](../../README.md) · [All memos](README.md)

Suppose particle velocities receive a random kick at each step. A retry after a failed proposal should usually repeat that kick. An explicit draw address makes retries independent of how many times a function has been called.

## Give each variable its own branch

```rust
use wishbone::{prelude::*, random::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let root = RandomStream::new(Seed::fixed(731))?;
    let kicks = root.branch("velocity.kick")?;
    let mean = scalar!(Real, F64, 0.);
    let sigma = StandardDeviation(scalar!(Real, F64, 1.));
    let at = |step| Scalar::<Real, F64>::new(
        Random(&kicks, Draw::at(step), Normal(mean, sigma))
    );
    let first = at(17)?;
    let _later = at(18)?;
    assert_eq!(first, at(17)?);
    Ok(())
}
```

Use `Draw::NEXT` with a mutable stream when sequence order is part of the experiment. Advancing that external cursor inside a proposal can affect the next attempt even if the state transition fails. Archive the stream with the state.

## Preserve the address scheme

Record `stream.describe().version` with each experiment. Indexed mapping revision 2 assigns separate draws to nested Cartesian components and mixture branches, including laws that shuffle or sample the whole group in advance. Revision 1 could reuse those draws, so review earlier experiments that assumed independent components. To continue a revision 1 checkpoint, use its original Wishbone revision. The [mapping contract](../contracts/api/randomness.md) describes the change.

Record the generator, seed, branch names, event numbering, dtype, distribution and mapping from items to draw positions. When particles change order, verify how the selected sampling mode associates draws with identities. A shared seed by itself does not establish the mapping.

For paired experiments, use `Experiment::splitmix64` and give the corresponding cases the same group and replicate. Checkpoint the assignments. Keep unrelated random variables on separate branches.

Random replay and numerical replay are separate questions. Test them separately when changing thread count, kernel or device. A repeatable stream can drive two trajectories that diverge because of arithmetic order.

[Sampling contract](../contracts/api/randomness.md) · [Experiment API](../catalog/random.md#experiment) · [Restart](snapshots.md)

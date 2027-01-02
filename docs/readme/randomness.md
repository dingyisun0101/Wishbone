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

## Draw a block and retry one event

For a distribution already provided by Wishbone, draw it directly. When an algorithm specifies its own random words, an indexed SplitMix64 root can fill a reusable buffer and supply individual retries. The address is zero-based. `Items(4, 2)` starts with item 4 and assigns two components per item. The buffer below ends after the first component of item 5.

Suppose a choice has three equally likely outcomes. Use the two highest bits of a uniform word and reject the fourth outcome. Only the rejected component advances its local word number.

```rust
use wishbone::{prelude::*, random::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let root = RandomStream::new(
        generator::Generator::INDEXED_SPLITMIX64.seeded(Seed::fixed(17))
    )?;
    let indexed = root.indexed(2, 3)?;
    let mut block = [0_u64; 3];
    indexed.fill(Items(4, 2), &mut block)?;
    assert_eq!(block[1], indexed.word(Component(4, 1, 0))?);
    assert_eq!(block[1] >> 62, 3);

    let (retry, candidate) = indexed.with_words(|words| {
        let mut candidate = block[1] >> 62;
        let mut retry = 0;
        while candidate == 3 {
            retry += 1;
            candidate = words.word(Component(4, 1, retry)) >> 62;
        }
        Ok((retry, candidate))
    })?;
    assert_eq!((retry, candidate), (1, 1));
    assert_eq!(block[2], indexed.word(Component(5, 0, 0))?);
    Ok(())
}
```

Use `with_words` to admit an irregular loop once. The borrowed word reader stays on the admitted thread and expires when the closure returns. Independent jobs can each open a reader from the same indexed stream. The handle borrows the stream and resolves the step and namespace once. A retry leaves the other events, the stream cursor and any bound tensor axes unchanged. To replay the original proposal, use its original address. These [explicit word operations](../contracts/api/randomness.md) require a CPU-capable runtime or task grant.

## Preserve the address scheme

Record `stream.describe().version` with each experiment. Indexed mapping revision 2 assigns separate draws to nested Cartesian components and mixture branches, including laws that shuffle or sample the whole group in advance. Revision 1 could reuse those draws, so review earlier experiments that assumed independent components. To continue a revision 1 checkpoint, use its original Wishbone revision. The [mapping contract](../contracts/api/randomness.md) describes the change.

Record the generator, seed, branch names, event numbering, dtype, distribution and mapping from items to draw positions. When particles change order, verify how the selected sampling mode associates draws with identities. A shared seed by itself does not establish the mapping.

For paired experiments, use `Experiment::splitmix64` and give the corresponding cases the same group and replicate. Checkpoint the assignments. Keep unrelated random variables on separate branches.

Random replay and numerical replay are separate questions. Test them separately when changing thread count, kernel or device. A repeatable stream can drive two trajectories that diverge because of arithmetic order.

[Sampling contract](../contracts/api/randomness.md) · [Experiment API](../catalog/random.md#experiment) · [Restart](snapshots.md)

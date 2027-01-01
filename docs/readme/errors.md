# What survives a failure?

[Wishbone](../../README.md) · [All memos](README.md)

A chain is a sequence of calculations. Each successful step can change the receiver. Calling `finish()` ends the chain. The choice of destination and the boundary of the step determine what survives an error.

## A failure in the second addition

```rust
use wishbone::{prelude::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let mut n = scalar!(Real, I8, 120);
    let five = scalar!(Real, I8, 5);
    let three = scalar!(Real, I8, 3);
    let attempt = (&mut n).result_in(SAME_OBJ)
        .scalar_addition(&five)?
        .scalar_addition(&three);
    assert!(attempt.is_err());
    assert_eq!(n, scalar!(Real, I8, 125));
    Ok(())
}
```

The first addition commits 125. The second cannot represent 128. With `NEW_OBJ` the source would still hold 120. Within a single tensor operation one failing entry prevents that step from committing any of its entries.

## Choose the retry boundary

- For a speculative calculation, keep the old state and ask for `NEW_OBJ`.
- For a consuming conversion, match its error before propagating it if you need `failure.input` back.
- For a coupled model, propose both changes through one `transition` and validate the aggregate before committing. Side effects outside the proposal, including a file write or consumption of a sequential draw, need separate handling.

Inspect the operation and failure reason directly. Logging is optional and its threshold can omit context. Changing logging never repairs an invalid dtype or coordinate.

[Error contract](../contracts/api/README.md#failure-information) · [GPU diagnostics](cuda/diagnostics.md) · [Recovering a conversion](result-in.md#what-survives-a-failed-step) · [State transitions](../catalog/types.md#state)

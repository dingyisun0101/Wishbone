# Wishbone user memos

[Project overview](../../README.md) · [Contracts](../contracts/README.md)

These memos explain design choices through examples from the [0.0.1 API](../contracts/api/README.md). For the exact rules of a method, follow the links to its contract.

## Choosing imports

Start with `use wishbone::prelude::*;` for ordinary calculations. Start the runtime once in your application with `Runtime::DEFAULT.start()?;`. Libraries can use the objects directly. Write `wishbone::Result<T>` for a fallible function so your own `Result` stays available.

The [import contract](../contracts/api/imports.md) describes the planned split. Today the prelude still exposes the whole crate root. Once the split lands, a module that traverses graphs can use

```rust
use wishbone::{prelude::*, graph::*};
```

Only a module choosing how to project a graph needs to name the projection policy.

```rust
use wishbone::graph::projection::{LoopCount, Projection};
```

Importing a subject makes its vocabulary available. Starting the runtime, selecting a device and enabling a Cargo feature remain separate choices.

## Calculations

[Why Wishbone asks where the result goes](result-in.md) explains how to choose between `SAME_OBJ` and `NEW_OBJ`, why a dtype conversion can keep the same object, and what survives a failed calculation.

# Where does my data live?

[Wishbone](../../README.md) · [All memos](README.md)

Suppose all ten million particles initially have zero velocity. A uniform representation can describe the field with a shared value. A kick to one particle breaks uniformity. Wishbone must preserve the unchanged particles and represent the edited value independently.

## What can change

Uniform, sparse and dense storage represent logical values in different ways. The runtime owns the choice of representation. The first edit of a filled field may allocate storage. A later edit may reuse it. `SAME_OBJ` preserves the mathematical object even when its storage changes.

A declared matrix property is mathematical information. For example, changing one off-diagonal component of a symmetric matrix can invalidate symmetry. A one-entry edit preserves the opposite component and may require more storage. Inspect the resulting declaration before relying on symmetry again.

## Investigate a costly loop

1. Construct the initial field and take a statistics snapshot.
2. Perform the first update and inspect its allocations and layout changes.
3. Repeat the same calculation, including any reads needed by the application.
4. Compare per-step changes and elapsed times over the steady interval. Check whether a conversion repeats before changing the model.

For example, a small sparse operator used repeatedly with a dense vector can acquire a compressed row index. Wishbone estimates how many reads will repay building the index. It keeps a separate history for the transpose. A coefficient edit invalidates both indexes and their histories. The coordinate data remain available when RAM is tight.

The [layout policy](../contracts/runtime.md) describes the goal of choosing representations by operation history. The current implementation has specialized choices and reuse paths. A particular change in density does not guarantee an immediate transition to a particular representation. Snapshot compression is a separate decision made during serialization.

[Storage contract](../contracts/storage.md) · [Runtime diagnostics](runtime.md) · [Snapshots](snapshots.md)

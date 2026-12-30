# Native archives and checkpoints

[Public API](README.md) · Review draft

Wishbone saves individual values and related objects under the same [native data contract](../serialization.md). A `Dataset` groups named roots and their shared data. A `Snapshot` is a published, immutable revision. A `Receipt` identifies a completed publication and the information required to locate and authenticate it.

## I/O interface

Access the [shared runtime's I/O interface](runtime.md#io-access) through `runtime.io()` on the handle returned by setup or `Runtime::current()?`. It coordinates transfers. The caller explicitly selects the `Store`, which carries the destination, access rights and trust configuration. Independent stores can use different credentials and protection mechanisms in the same process. The runtime never chooses a trust source from observed performance.

### Preparing a save

| Owner | Operation | Arguments | Result and effect |
| --- | --- | --- | --- |
| I/O | `open` | Destination, access, trust configuration | Store handle for `Read` or `Publish`. Check that the destination can enforce the requested protection. |
| Store | `describe` | — | Supported access, immutability, direct buffer access and available verification facilities |
| Dataset | `new` | Named objects, declared metadata | A collection that borrows its sources for capture. A single root is sufficient. |
| I/O | `save` | Store, dataset, save options | Consume the save description. Return a `SaveHandle` for this submission. |
| SaveHandle | `wait` | — | Return the `Receipt` or publication error, waiting only if work remains. |

Named roots may include standalone scalars, storage, index sets, reconstructible indexers, tensors, views, mathematical objects and graphs. Reject duplicate names. Persist the data selected by a view, including its required identities. No live borrow becomes a saved object. Preserve shared identity across all roots.

Save options select `Archive` by default or `Checkpoint` for a restart, optional previous snapshot for sharing unchanged revisions, and `Automatic` or `Uncompressed` byte encoding. Both preserve component bits and mathematical relationships. Disabling byte compression leaves structural compression available. A previous snapshot is a source of exact immutable parts. Opening the new snapshot never requires replaying earlier calculations.

The receipt contains the snapshot identity, location of the manifest, contract label and authenticated manifest reference. A caller configures a protected registry or an independently trusted signature verifier. Publication also requires authority to register or sign the new snapshot. A receipt alone cannot supply its own trust. See [export integrity](../integrity.md).

## Checkpoint completion

**Agreed behavior.** Checkpoints use synchronous saving by default. Background saving is opt-in. Both modes have [identical capture and publication guarantees](../serialization.md#checkpoint-completion).

Set `CheckpointMode` in the initial runtime configuration. All checkpoint submissions use the same `save` call and return the same handle type. A later policy change through `configure` applies to future submissions. Each accepted save retains the settings in effect when submitted.

| Configured mode | When `save` succeeds | Effect of `wait` |
| --- | --- | --- |
| `Synchronous` (default) | The checkpoint has been verified and published. | Return the available receipt immediately. |
| `Background` | Wishbone has secured a consistent state and accepted the write. The caller can resume editing the live objects. | Wait for the outcome and return the receipt or error. |

Even in background mode, `save` can [wait for memory](runtime.md#waiting-for-memory) before it accepts the checkpoint. The returned handle holds no borrow of the caller's working objects. A failure before acceptance returns `Err` directly from `save`, as does a synchronous publication failure. No failure supplies a receipt. `open_snapshot` and the previous-snapshot option accept only completed publications.

A background failure completes the corresponding handle with `Err` immediately. Wake a waiting caller. A later `wait` returns that same error without retrying the save. If nobody is waiting when the failure occurs, the [runtime reports it immediately](runtime.md#background-errors). Dropping a handle leaves the write running and cannot suppress a failure. Wait before exiting if the application depends on that checkpoint. See the [particle example](workloads.md#simulation-checkpointing).

## Reading and verification

| Owner | Operation | Arguments | Result and effect |
| --- | --- | --- | --- |
| I/O | `open_snapshot` | Store, receipt or registered snapshot identity | Authenticate the manifest for the exact requested snapshot and return a read handle |
| Snapshot | `describe` | — | Root names, object descriptions, declared metadata, revision references and save purpose |
| I/O | `verify` | Snapshot, named roots or `All` | Verification report covering the requested roots and their dependencies, with checked objects, parts and bytes |
| I/O | `restore` | Snapshot, named roots or `All`, access | A collection of verified objects sharing the restored index identities |
| Dataset | `get` | Root name, expected object type | Checked borrow of the named object. A mismatch never requests conversion. |
| Dataset | `take` | Root name, expected object type | Transfer an owned object out of a working collection. Failure retains the entry. |

Check the requested [domain and dtype](README.md#domain-and-dtype) independently against the verified snapshot, even for an empty object. A saved `Tensor<Complex, F64, 2>` fails a request for `Tensor<Real, F64, 2>` on domain and a request for `Tensor<Complex, F32, 2>` on dtype.

For a saved tensor, `describe` reports its [order and shape](tensors.md#tensors). Both `get` and `take` check the requested order and any declared extents against the saved axes. The saved shape supplies any extents established at construction. For example, a saved $2\times3$ tensor matches a request for $N\times3$ with $N$ determined on restore. A request for $3\times2$ or a single axis of length six fails. Restoration preserves the original axes.

For a saved vector, matrix or family, `describe` reports its mathematical form and axis roles. For matrices it also reports the [active declarations](objects.md#declaring-matrix-properties) at capture. Restore validates the roles, index correspondences and declarations before exposing the object. A matrix saved as a single triangle permits the same [independent edits](objects.md#editing-a-matrix) after a `Working` restore as one saved in full.

For a saved graph, `describe` reports its [declared directionality and arity](graphs.md#graph-types). Both `get` and `take` require a matching type. A saved `Graph<Mixed, Hyper>` retains that type even when every recorded edge has one tail and one head.

`Read` restoration grants read-only access. Compatible regions can be borrowed directly and remain valid for the lifetime of the returned collection. `Working` restoration gives independent editable objects. Affected bytes must be private before mutation. Either form validates the required regions before exposure. Explicit `verify` is useful for an audit and is never a prerequisite the caller must remember.

Opening a manifest authenticates its description. Verifying a subset establishes integrity only for that subset and its dependencies. Failure identifies the affected snapshot and part where known. There is no partial success for a requested group, no unchecked read, no in-place edit of a published file and no manual checksum replacement.

To correct an export, restore a working collection, take the object, make the checked change and save a new dataset with a new snapshot identity. Keep the original immutable. External format conversion belongs to separate tools. All pre-1.0 snapshots use `v0.1` under the [current-only contract](../serialization.md#data-contract-during-development).

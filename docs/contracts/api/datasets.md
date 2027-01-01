# Serialization and deserialization

[Wishbone contracts](../README.md) · [Public API](README.md)

[Imports](imports.md) · Add `wishbone::serialization::*`. Name [integrity and region types](imports.md#explicit-specialist-imports) explicitly when exchanging parts. Check [current encoding limits](../serialization.md#current-implementation) before relying on the target options below.

A `Dataset` names related objects. Serializing it produces an immutable `Snapshot`, the [native representation](../serialization.md) of one consistent state. Deserialization reconstructs objects from supplied data. Both operations work entirely in memory.

## Serialization

| Owner | Operation | Arguments | Result and effect |
| --- | --- | --- | --- |
| Dataset | `new` | Named objects, declared metadata | Borrow the selected sources for capture. A single root suffices. |
| Dataset | `serialize` | Encoding options | Consume the capture description and return a complete `Snapshot` or an error. |
| Snapshot | `parts` | — | Read-only manifest bytes, manifest digest and identified immutable payload regions. No concatenation is required. |

Named roots may include standalone scalars, storage, index sets, reconstructible indexers, tensors, views, mathematical objects, graphs, [pair relations](distance-pairs.md) and [indexed random streams](randomness.md). Reject duplicate names. Capture only the entries selected by a view and the identities they require. Preserve shared identity across all roots.

Binding the same object as both `"x"` and `"position"` records it once. Each name has the same `region` in `snapshot.describe().roots`. When both names are requested, `get` borrows the same object through either name. A successful `take` transfers it once and makes both names unavailable. A failed type check consumes neither name. Independent objects with equal values remain independent.

Pass `Purpose::ARCHIVE` or `Purpose::CHECKPOINT` to `serialize`. The default compression policy is `Compression::AUTOMATIC`. Use `serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))` for uncompressed region bytes. To share unchanged revisions, append `&earlier_snapshot` as the last tuple element. The earlier snapshot is optional with either policy. Both policies preserve component bits and mathematical relationships. Disabling byte compression leaves structural compression available. The [root description](../serialization.md#current-implementation) reports `compressed` and `encoded_bytes`.

On success, the caller may edit or release the source objects. The snapshot keeps its [immutable regions](../serialization.md#direct-buffer-access) alive independently. `serialize` never opens a destination. The caller can use the snapshot directly or pass its parts to another component for storage or transmission. Success means that the serialized data are ready.

## Deserialization

| Owner | Operation | Arguments | Result and effect |
| --- | --- | --- | --- |
| Snapshot | `from_parts` | Manifest, expected manifest digest, identified payload regions | Validate the manifest and bind supplied regions by identity and revision. No external lookups. |
| Snapshot | `describe` | — | Root names, object descriptions, declared metadata, revision references and encoding purpose |
| Snapshot | `verify` | Named roots or `Roots::ALL` | Check the selected roots and all dependencies. Report checked objects, parts and bytes. |
| Snapshot | `deserialize` | Named roots or `Roots::ALL`, access | Reconstruct the selected objects together as a verified dataset sharing the original index identities. |
| Dataset | `get` | Root name, expected object type | Checked borrow of the named object. A mismatch never requests conversion. |
| Dataset | `take` | Root name, expected object type | Transfer an owned object out of a working collection. Failure retains the entry. |

A snapshot returned by `serialize` is ready for `deserialize`. Use `from_parts` when a caller supplies encoded regions. The [expected digest](../integrity.md#verification-boundary) is supplied as a value. Wishbone performs no identity, credential or registry lookup. Wishbone checks every region required for the requested result before exposing its objects. Missing dependencies return an error directly to the caller.

Pass `Snapshot::from_parts(parts)` to require every root. To import a subset use `Snapshot::from_parts((parts, Roots::Named(&["graph"])))`. Provide the original manifest, its expected digest, the graph region and all its attribute regions. The manifest still describes the complete dataset. The returned snapshot retains only verified regions, including the dependencies of each requested object. Inspect `snapshot.describe().roots[name].available` before requesting another root. A missing region makes a request for `Roots::ALL` fail.

Check the requested [domain and dtype](README.md#domain-and-dtype) independently against the verified snapshot, even for an empty object. A serialized `Tensor<Complex, F64, 2>` fails a request for `Tensor<Real, F64, 2>` on domain and a request for `Tensor<Complex, F32, 2>` on dtype.

For a serialized tensor, `describe` reports its [order and shape](tensors.md#tensors). Both `get` and `take` check the requested order and any declared extents against the serialized axes. The serialized shape supplies any extents established at construction. For example, a serialized $2\times3$ tensor matches a request for $N\times3$ with $N$ determined on restore. A request for $3\times2$ or a single axis of length six fails. Restoration preserves the original axes.

For a serialized vector, matrix or family, `describe` reports its mathematical form and axis roles. For matrices it also reports the [active declarations](objects.md#declaring-matrix-properties) at capture. Deserialization validates the roles, index correspondences and declarations before exposing the object. A matrix encoded as a single triangle permits the same [independent edits](objects.md#editing-a-matrix) after a `Restore::WORKING` restore as one encoded in full.

For a serialized graph, `describe` reports its [declared directionality and arity](graphs.md#graph-types). Both `get` and `take` require a matching type. A serialized `Graph<Mixed, Hyper>` retains that type even when every recorded edge has one tail and one head.

`Restore::READ` gives a read-only collection. Compatible regions can be borrowed directly and remain valid for the lifetime of the returned collection. `Restore::WORKING` gives independent editable objects. Affected bytes must be private before mutation. Either form validates the required regions before exposure. Explicit `verify` is useful for an audit and is never a prerequisite the caller must remember.

Verifying a subset establishes integrity only for that subset and its dependencies. Failure identifies the snapshot and part where known. Never expose a partial result for a requested group. To correct data, deserialize with `Restore::WORKING` access, edit the object and serialize a new snapshot. The original remains immutable.

See the [in-memory restart example](workloads.md#simulation-checkpointing). External persistence and format conversion belong to the caller. Pre-1.0 snapshots use `v0.1` under the [current-only contract](../serialization.md#data-contract-during-development).

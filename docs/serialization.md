# Native serialization

**Wishbone defines its own lossless contract. The complete dataset is the unit of reconstruction.** A dataset may occupy one file or share immutable parts across many files. Individual files can depend on other parts of the dataset.

Optimize the time to save an object and the time to resume useful work after loading it. Prefer direct access to existing data on both paths. The storage layer transfers buffers and describes their encoding. Each mathematical object supplies the information needed to restore and validate its interpretation.

## Data contract during development

Until Wishbone 1.0, every native archive and checkpoint carries the data contract label `v0.1`. Revise the contract in place even for breaking changes. Only the current definition is supported. Snapshot identities and object revisions distinguish saved data independently of this label.

Lossless round trips apply to the current contract. Readers must validate the actual structure, meanings of declared fields and required encodings before exposing an object. Reject incompatible input without trying older interpretations or migrating the data. A valid integrity check and a matching `v0.1` label do not establish compatibility across releases. Published snapshots remain immutable.

## Purposes

| Purpose | Contract |
| --- | --- |
| Archive (default) | Preserve the complete mathematical object in a portable, lossless representation. The destination may choose a different working layout. |
| Checkpoint | Preserve the same information and allow reuse of a compatible layout and performance profile for fast restart. Retain any recorded hints as data even if the destination needs a new execution plan. |

Support individual objects and collections. Report unsupported contracts or encodings explicitly.

Restoring a checkpoint uses the [destination process's runtime](runtime.md#lifetime-and-scope). Validate saved layout and performance hints against the restored objects, available resources and current numerical policy before reuse. The planner chooses the working layout automatically. Decode the payload using its verified encoding. Restoration leaves process settings, live object profiles and existing measurement history intact. Account for the restoration itself as work in the destination process.

## Checkpoint completion

**Synchronous saving is the default.** The call completes publication or reports the failure before returning. The caller can explicitly choose [background checkpointing](api/datasets.md#checkpoint-completion) to overlap publication with later simulation steps.

Both modes capture one consistent state across all selected roots, shared indices, metadata and buffer revisions. In background mode Wishbone secures that state before returning control. The simulation can then modify or release its working objects. A membership edit at step 101, for example, must leave the positions, velocities and particle identities captured at step 100 intact.

The writer may retain compatible immutable regions directly. Account for any retained buffers, private copies and temporary space across all outstanding saves under the memory budget. Apply the [runtime's memory policy](runtime.md#temporary-memory-pressure) before acceptance. Wait if independent work can release sufficient capacity. Otherwise, if capture cannot fit, return `Resources` immediately. Never fall back silently to a synchronous save or weaken snapshot isolation.

Both modes apply the same [publication rules](integrity.md#publishing-a-snapshot). Only a fully published revision can yield a receipt, serve as a restart point or supply shared parts to a later save. A failed or interrupted write leaves earlier published revisions available. Report [background errors](api/runtime.md#background-errors) immediately, including after handle release. Waiting retrieves the outcome and never initiates another capture.

## Reconstructing a dataset

A manifest describes a saved snapshot. It identifies the root objects and the exact revisions of the objects, index sets, mappings and data buffers they reference. The manifest can reside with the data or separately. The contract leaves file boundaries and physical placement open.

1. Give each shared object or index set a persistent identity. Distinguish that identity from the revision of its contents and from the location of its bytes.
2. Reuse immutable parts across snapshots. When values change, write a new revision for the affected parts and retain every revision still referenced by a saved snapshot.
3. Apply the [export integrity policy](integrity.md) to the manifest and every referenced part before publishing the snapshot as complete. An interrupted save must leave the previous completed snapshot usable.
4. Authenticate the manifest and verify the exact data required by the requested objects. Check identities, revisions and consistency before exposing an object. Report a missing or mismatched dependency with the affected object and reference. Never substitute a newer revision, invent missing values or silently ignore an unknown required field.

For example, a simulation stores a mesh, particle identities and masses once. Each checkpoint adds the positions and velocities for its time step and references the exact shared data it uses. If the mesh changes at step 101, step 100 must still resolve to the previous mesh. Restoring step 100 requires its manifest and all data reachable from it. No other time step needs to be replayed. An export of the complete native snapshot must include all those dependencies.

## What must survive a round trip

- Preserve logical shape and component grouping. Record the [mathematical domain and component dtype](api/README.md#domain-and-dtype) independently, even for an empty object. Preserve the [exact encoding](../README.md#component-dtypes), including the original width of pointer-sized integers. Record byte order. Preserve component bits, including signed zeros and NaN payloads.
- Preserve [index sets, identities and mappings](indexing.md). For a custom indexer, store a reconstructible rule or an equivalent complete mapping. If neither is available, report that a lossless save is unavailable.
- Preserve the mathematical form, axis roles and required index correspondences independently of layout and compression. For each family, preserve its membership axes, active indices in logical order and member type, including when empty. Families sharing an index set can have different active members.
- Preserve the matrix's [active declarations](api/objects.md#declaring-matrix-properties) at capture time independently of the encoding. Validate them against the restored values and axes before exposing the matrix. Reject an inconsistent declaration. Keep `General` when no special properties were declared, even for a matrix saved as one triangle.
- Record [how to reconstruct omitted entries](storage.md#reconstructing-omitted-entries) as part of the encoding. Reject a packed payload with a missing or inconsistent reconstruction rule. Never guess the rule from a mathematical declaration or the shape. Future edits to a writable copy follow the usual [matrix rules](api/objects.md#editing-a-matrix).
- Preserve [declared graph directionality and arity](graphs.md#graph-type) even when there are no edges. Retain identities, incidences, roles, attributes, isolated vertices and zero-weight edges. Preserve all declared metadata and relationships between objects.
- Record shared identities once and refer to them from related objects. Never merge independent sets merely because their labels match. Memory addresses, live borrows and executable callbacks have no persistent meaning.

For example, masses in particle order $A,B$ and velocities in order $B,A$ share the particle set. Restoring the collection must preserve both orders and still pair the mass of $A$ with the velocity of $A$. An unrelated detector set labelled $A,B$ must remain distinct.

## Direct buffer access

**Zero-copy** means Wishbone uses compatible payload bytes in place without an intermediate payload copy. Count numerical values and bulk index data as payload. Measure metadata work, validation and bytes transferred to or from the destination separately. The guarantee covers Wishbone's own data path. The operating system and storage device can incur additional transfer costs.

### Saving

1. Describe the object and its buffer regions with lengths, offsets, alignment, encodings and logical mappings. Use a stable description independent of the in-memory layout of Rust objects.
2. Borrow each compatible region directly for output. A writer can submit several regions together using [vectored writes](https://doc.rust-lang.org/std/io/trait.Write.html#method.write_vectored). Keep sparse indices, values and separate component arrays in their existing buffers when the encoding supports them. Avoid flattening the object into a second contiguous allocation.
3. Hold a consistent snapshot until the writer finishes consuming the bytes. A concurrent edit must never change the contents of a pending save. If retaining the original bytes is impossible, account for the snapshot copy.
4. Write only the selected data. A view must never expose unrelated elements, unused capacity or uninitialized padding. Report incomplete writes as failures.

For repeated checkpoints, reuse the transfer plan while its assumptions hold. Recheck bindings after storage replacement and refresh changed lengths or mappings. Saving a tensor must preserve its working layout and the validity of existing views. Include recurring checkpoint costs in the [layout cost estimate](runtime.md#optimization).

### Restoring

Validate the schema, object relationships, dimensions, byte ranges, alignment, encoding, axis correspondences and structural consistency before granting the corresponding access. Reject truncated or inconsistent data. A verified, compatible immutable buffer or stable read-only file mapping can back a borrowed tensor directly. Keep the verified bytes alive and protected from changes for the entire borrow.

Published bytes are always read-only. For mutation, obtain independent writable storage for the affected data before the first edit. Unchanged regions may continue sharing verified immutable storage. Report deferred copies where they occur.

### When conversion is necessary

Handle each buffer independently. Byte-order changes, unsuitable alignment, compressed bytes or a different working layout can require conversion. Decode directly into the destination where possible. Otherwise use bounded chunks and reuse temporary space. Leave unaffected buffers on the direct path. Never silently convert dtype or precision.

Preserve [structural compression](storage.md#sparse-and-structured-layouts) when the encoding supports it. Choose additional lossless byte compression automatically when its expected transfer savings justify its encoding and decoding costs. Native saves must preserve every component bit. A caller seeking a lossy representation must explicitly request a separate transformation with a numerical error policy.

## Performance checks

Use [runtime statistics](runtime.md#serialization-costs) to compare compatible direct transfers, conversion and compression under the same completion conditions. Separate preparation from recurring checkpoint costs.

| Case | Expected behavior |
| --- | --- |
| One million three-component vectors with 64-bit components in three compatible buffers | Write the 24,000,000 value bytes directly from the three buffers. Reuse all three on a compatible read-only restore. Expect zero payload bytes copied by Wishbone in either direction. |
| A compatible sparse tensor | Preserve the background, indices and exceptional values without expanding to dense storage. |
| [Two matrices with identical packed entries](storage.md#reconstructing-omitted-entries) and different reconstruction rules | Restore each in full. Check that the lower entries are 2 and 0 respectively, even when both were declared `General`. |
| The same symmetric matrix saved in full and as one triangle | Restore both for writing. Verify that `Symmetric` survives either encoding. Repeat the [matrix edits](objects.md#checking-a-matrix-edit) and check that a symmetry-breaking edit clears the declaration in both. Reopen each original snapshot and verify the original entries and declaration. |
| One buffer requires conversion | Convert that buffer alone. Verify the remaining buffers stay on the direct path. |
| Repeated checkpoints during a stable simulation | Check both completion modes. Preserve the working layout. Measure simulation pause, time to verified publication, copied bytes and peak live memory including outstanding saves. |
| Background write still pending when the next step changes membership and values in several families | Restore the captured step with the original identities and values across all roots. Verify that the live simulation kept its edits. |
| Earlier independent work temporarily holds memory needed for a background checkpoint | Wait for capacity before acceptance. Verify one consistent capture, no skipped submission and the delay included once in the simulation pause. |
| A background checkpoint cannot fit even after independent releases | Return `Resources` immediately without accepting pending work, mutating the sources or changing a published revision. |
| Two checkpoints share an unchanged mesh | Write the mesh once and restore either snapshot by its own manifest. Changing the mesh later leaves both snapshots intact. |
| A referenced part is missing or has the wrong revision | Identify the failed reference. Do not expose an incomplete object as a successful restoration. |

## External tools

Wishbone's core saves and restores its own objects. Conversion to third-party formats belongs in optional tools built on the native reader. Those tools can translate the information their destination supports and must disclose any loss before conversion. Publish each derived export separately under the same no-edit rule. A derived file cannot replace a part of the original snapshot. Native reconstruction remains independent of external format libraries.

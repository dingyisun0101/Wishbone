# Native serialization

**Wishbone converts numerical objects to and from a lossless, immutable representation in memory.** A complete dataset contains everything needed to reconstruct its objects. Its parts can share buffers. The caller decides whether and how to persist or transmit them.

## Serialization module contract

The module owns conversion between Rust objects and their serialized representation in both directions. It has no knowledge of the producer or consumer. The [serialization API](api/datasets.md) accepts named roots and metadata. Serialization produces a snapshot with a manifest and identified payload regions. Deserialization takes an existing snapshot or caller-supplied parts, validates the requested data and returns usable Wishbone objects. Both directions operate on data alone. The API accepts no path, stream, storage handle or callback for fetching or delivering bytes.

| Responsibility | Owner |
| --- | --- |
| Mathematical meaning, identities, declarations and relationships | Source objects |
| Stable buffers, lifetime and memory reservations | Storage and Runtime |
| Consistent capture, encoding, compression, [integrity checks](integrity.md) and reconstruction | Serialization |
| Locating, reading, writing and protecting external data, scheduling transfers, retries, publication and durability | Caller or external persistence service |

## Data contract during development

Until Wishbone 1.0, every native archive and checkpoint carries the data contract label `v0.1`. Revise the contract in place even for breaking changes. Only the current definition is supported. Snapshot identities and object revisions distinguish encoded data independently of this label.

Lossless round trips apply to the current contract. Readers must validate the actual structure, meanings of declared fields and required encodings before exposing an object. Reject incompatible input without trying older interpretations or migrating the data. A valid integrity check and a matching `v0.1` label do not establish compatibility across releases. Serialized snapshots remain immutable.

## Purposes

| Purpose | Contract |
| --- | --- |
| `Purpose::ARCHIVE` (default) | Preserve the complete mathematical object in a portable, lossless representation. The runtime may choose a different working layout during reconstruction. |
| `Purpose::CHECKPOINT` | Preserve the same information and allow reuse of a compatible layout and performance profile for fast restart. Retain any recorded hints as data even if the runtime needs a new execution plan. |

Support individual objects and collections. Report unsupported contracts or encodings explicitly.

During deserialization, validate any encoded layout and performance hints against the reconstructed objects, available resources and current numerical policy before reuse. The [runtime](runtime.md#lifetime-and-scope) selects a working layout automatically. Deserialization preserves process settings, live object profiles and existing measurement history.

## Current implementation

An [unordered pair set](api/distance-pairs.md) retains its visible axis even when no pair qualifies. Each pair occupies two little-endian unsigned 64-bit offsets into this axis. The offsets are zero-based in the representation. Decoding checks order, bounds, distinct endpoints and uniqueness, then resolves labels in the same namespace as the other selected roots.

Capture a [random stream](api/randomness.md) alongside its axes and numerical state to resume a sequential computation. The stream records its resolved seed, ordered purpose path, generator, version, next draw or exhaustion, and axis bindings. Restoration maps the bindings into the same index namespace as the other roots. The cache of generator counters can be rebuilt and is omitted. The caller supplies the law and its parameters for the next request.

The CPU implementation encodes a canonical JSON manifest and an immutable region per distinct root plus independent regions for numerical graph attributes on little-endian systems. SHA-256 covers each exact region and the manifest. The manifest records the contract label, snapshot identity, purpose, caller metadata, root names, component types, logical axes, active keys, declarations, layout, region lengths and digests. The decoder checks the supplied digest before interpreting the manifest, then validates all required parts. An explicit [subset import](api/datasets.md#deserialization) checks and retains just the requested roots and their dependencies. Only supply a digest obtained from a trusted source.

Compatible uncompressed dense regions retain an immutable shared allocation. A live write to a shared dense buffer first acquires a private copy. Passing `(Purpose::CHECKPOINT, &previous)` to `serialize` reuses checksums of unchanged shared regions. Uniform storage encodes one scalar. Sparse storage encodes its background and ordered exceptions. Each exception has a zero-based 64-bit offset and one value. A selected view packages only its visible entries and the logical mapping back to its source axes. The same mapping survives an independent reshape. External byte regions decode into typed buffers on the first typed request. Calls to `get` and `take` check the requested interpretation and validate matrix declarations before supplying that object.

Standalone `Index`, `IndexSet`, `Axis` and `Indexer` roots share the same reconstructed set identities as numerical objects. Indexer regions encode the complete checked relation in source order, so restoration needs no caller function. Direct position-preserving rules use an empty region. Graph roots retain their declared directionality, arity, entity identities and incidence positions. Each attribute is checked with its graph and bound to a Rust tensor when the caller supplies its typed key. `Snapshot::describe` reports the dependency names, and `verify` checks each requested graph together with its attributes.

Repeated references to one object share a single primary region. The manifest binds each additional name directly to that primary root. The decoder rejects collisions, dangling references and chains of aliases. A subset may request an alias without exposing the primary name. Verification counts each distinct object and its dependencies once.

Numerical component bytes are little-endian. Compatible dense captures can retain the allocation directly. Sparse positions and component bytes use the same byte order on every host. The [packet codec](../../src/snapshot/codec.rs) considers additional compression only for dense archive payloads of at least 4 KiB. It probes neighboring scalar bit patterns, measures the packet length and requires at least one eighth savings with sufficient free numerical memory. Each header stores one less than the number of scalars in the low seven bits. A set high bit introduces one repeated scalar. A clear high bit introduces the indicated number of literals. The decoder checks packet boundaries and the entire expanded length before allocation. Checkpoints keep the direct encoding.

[Byte-level tests](../../tests/codec.rs) check signed zero, NaN payloads, integrity rejection and sharing. Execution on a big-endian host remains unverified. A matrix family carries a sparse list of declarations in canonical membership order. Restore rejects duplicate positions, unknown flags, out-of-range members and declarations inconsistent with the values.

## Snapshot capture

Both purposes capture one consistent state across all selected roots, shared indices, metadata and buffer revisions. `Purpose::CHECKPOINT` describes the information useful for a restart. It carries no scheduling or durability policy.

A successful `serialize` returns a complete snapshot whose parts remain usable independently of later edits or release of the source objects. Share compatible immutable buffers. When a live object changes, keep its earlier revision intact and make only the affected regions private as needed. Include retained memory and temporary space in the [runtime budget](runtime.md#temporary-memory-pressure). On failure return the error directly, preserve all sources and expose no incomplete result.

## Reconstructing a dataset

1. Give each shared object or index set a persistent identity. Distinguish it from the revision of its contents and the location of its bytes.
2. Describe every dependency by identity and exact revision. Reuse unchanged immutable parts across snapshots. Keep all referenced parts alive, including after an earlier snapshot is dropped.
3. Bind the encoded regions to their manifest under the [integrity contract](integrity.md). Keep paths, credentials and retrieval instructions outside the representation.
4. For the selected roots, verify all required parts, identities, revisions and relationships before exposing any object. Identify a missing or mismatched dependency directly. Never substitute a newer revision, invent missing values or silently ignore an unknown required field.

For example, two checkpoints can share an unmodified mesh while holding different particle positions. A later mesh edit leaves both snapshots intact. To reconstruct either step the caller supplies its manifest and the parts reachable from that manifest. No earlier simulation step is replayed.

## What must survive a round trip

- Preserve logical shape and component grouping. Record the [mathematical domain and component dtype](api/README.md#domain-and-dtype) independently, even for an empty object. Preserve the [exact encoding](../readme/dtype.md#component-dtypes), including the original width of pointer-sized integers. Record byte order. Preserve component bits, including signed zeros and NaN payloads.
- Preserve [index sets, identities and mappings](indexing.md). For a custom indexer, store a reconstructible rule or an equivalent complete mapping. If neither is available, report that lossless serialization is unavailable.
- Preserve the mathematical form, axis roles and required index correspondences independently of layout and compression. For each family, preserve its membership axes, active indices in logical order and member type, including when empty. Families sharing an index set can have different active members.
- Preserve the matrix's [active declarations](api/objects.md#declaring-matrix-properties) at capture time independently of the encoding. Validate them against the restored values and axes before exposing the matrix. Reject an inconsistent declaration. Keep `Property::GENERAL` when no special properties were declared, even for a matrix encoded as one triangle. For [structured matrix properties](api/structured-matrices.md), preserve each declaration separately. Restore `ZERO_DIAGONAL` only when explicitly active at capture, even if a surviving `SKEW_SYMMETRIC` declaration implies it.
- Record [how to reconstruct omitted entries](storage.md#reconstructing-omitted-entries) as part of the encoding. Reject a packed payload with a missing or inconsistent reconstruction rule. Never guess the rule from a mathematical declaration or the shape. Future edits to a writable copy follow the usual [matrix rules](api/objects.md#editing-a-matrix).
- For next-stage [`CountedAssignment`](api/histograms.md#grouping-across-axes), retain the assignments, the ordered category axis including unused categories, the count dtype and the selected membership axes. Restore the same groups and counts even for empty axes. Check the capacity of each group and reject any supplied counts that disagree with the assignments, even when the totals match.
- For [`UnorderedPairs`](api/distance-pairs.md#result-type), retain the visible axis, including isolated members, and every unordered pair exactly once. Restore the axis order, identities and canonical pair order without rerunning the search. Reject self-pairs, duplicates in either orientation and endpoints outside the retained axis.
- Preserve [declared graph directionality and arity](graphs.md#graph-type) even when there are no edges. Retain identities, incidences, roles, attributes, isolated vertices and zero-weight edges. Preserve all declared metadata and relationships between objects.
- For an [`EndpointMap`](api/edge-lookup.md#unique-matches), preserve the complete graph and the ordered or unordered comparison even when the map is empty. Reject a missing comparison or a collision on restore. Restore an ordinary graph as a graph regardless of whether its current endpoint lists happen to be unique.
- Record shared identities once and refer to them from related objects. Never merge independent sets merely because their labels match. Memory addresses, live borrows and executable callbacks have no persistent meaning.

For example, masses in particle order $A,B$ and velocities in order $B,A$ share the particle set. Restoring the collection must preserve both orders and still pair the mass of $A$ with the velocity of $A$. An unrelated detector set labelled $A,B$ must remain distinct.

## Direct buffer access

**Zero-copy** means Wishbone uses compatible payload regions in place without an intermediate payload copy. Numerical values and bulk index data count as payload. Measure metadata preparation, integrity checks and any conversion separately. External transfer costs belong to the caller.

### Encoding

1. Describe each region by its length, offset, alignment, encoding and logical mapping. Keep the representation independent of Rust's in-memory object layout.
2. Retain compatible immutable buffers directly. Sparse indices, values and separate components can remain in distinct regions. Never require a second contiguous allocation for the entire dataset.
3. Expose only the selected data. A view must never expose unrelated entries, unused capacity, uninitialized padding or live process addresses. Pack only the affected regions if necessary.

For repeated serialization, reuse compatible metadata and unchanged verified regions. Recheck lengths and mappings after storage replacement. Preserve the working layout and existing views. Include recurring serialization costs in the [layout cost estimate](runtime.md#optimization).

### Decoding

Validate the schema, object relationships, dimensions, byte ranges, alignment, encoding, axis correspondences and structural consistency before returning the requested objects. Reject truncated or inconsistent data. A compatible verified region can back a read-only object directly if its bytes remain protected and alive for the entire access.

Keep the snapshot immutable. Obtain independent writable storage for the affected data before the first edit. Unchanged regions may continue sharing verified immutable storage. Report deferred copies where they occur.

### When conversion is necessary

Handle each buffer independently. Byte-order changes, unsuitable alignment, compressed bytes or a different working layout can require conversion. Decode directly into the destination where possible. Otherwise use bounded chunks and reuse temporary space. Leave unaffected buffers on the direct path. Never silently convert dtype or precision.

Preserve [structural compression](storage.md#sparse-and-structured-layouts) when the encoding supports it. Choose additional lossless byte compression automatically when the expected savings in size and memory justify the encoding and decoding costs. Native encodings must preserve every component bit. A caller seeking a lossy representation must explicitly request a separate transformation with a numerical error policy.

## Performance checks

Use [runtime statistics](runtime.md#serialization-costs) to compare direct access, conversion and compression on the same input. Separate preparation from recurring checkpoint costs.

| Case | Expected behavior |
| --- | --- |
| One million three-component vectors with 64-bit components in three compatible buffers | Expose the 24,000,000 value bytes directly in three regions. Reuse all three on a compatible read-only restore. Expect zero payload bytes copied by Wishbone in either direction. |
| A compatible sparse tensor | Preserve the background, indices and exceptional values without expanding to dense storage. |
| [Two matrices with identical packed entries](storage.md#reconstructing-omitted-entries) and different reconstruction rules | Restore each in full. Check that the lower entries are 2 and 0 respectively, even when both were declared `Property::GENERAL`. |
| The same symmetric matrix encoded in full and as one triangle | Restore both for writing. Verify that `Property::SYMMETRIC` survives either encoding. Repeat the [matrix edits](objects.md#checking-a-matrix-edit) and check that a symmetry-breaking edit clears the declaration in both. Deserialize each original snapshot again and verify the original entries and declaration. |
| One buffer requires conversion | Convert that buffer alone. Verify the remaining buffers stay on the direct path. |
| Repeated serialization during a stable simulation | Preserve the working layout. Measure capture, verification, reconstruction, copied bytes and peak live memory including retained snapshots. |
| The next step changes membership and values in several families | Deserialize the earlier step with the original identities and values across all roots. Verify the live simulation kept its edits. |
| Independent work temporarily holds memory needed for encoding | Wait for capacity and include the delay once in elapsed time. |
| A snapshot cannot fit even after independent releases | Return `Resources` immediately. Preserve the sources and all earlier snapshots. |
| Two checkpoints share an unchanged mesh | Share its encoded regions and reconstruct either snapshot independently. Drop the first snapshot and check the second still resolves every dependency. |
| A referenced part is missing or has the wrong revision | Identify the failed reference. Never return a partial group. |

## External tools

The serialized regions can be kept together or separately. A consumer can use them in memory, transmit them or save them. A producer supplies the representation for decoding. [Protecting external copies](integrity.md#external-responsibilities) and converting to third-party formats are separate responsibilities.

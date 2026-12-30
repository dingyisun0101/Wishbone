# Snapshot integrity and immutability

**Manual edits are forbidden.** Wishbone exposes immutable serialized data. To correct a value, [deserialize](api/datasets.md#deserialization) a working copy, edit the object and serialize a new snapshot. Keep the original revision intact. There is no in-place editor, verification bypass or operation that accepts manual changes by recalculating checksums.

## Encoding checks

1. Compute a SHA-256 checksum over the exact encoded bytes of each chunk, including any compression. Reuse checksums only for previously verified immutable regions that remain unchanged.
2. Bind the snapshot identity, [contract label](serialization.md#data-contract-during-development), object identities, revisions, encodings, lengths, ordered chunk references and checksums in the manifest. Account for every encoded region, including headers and padding. Reject ambiguous references, gaps in coverage and unexpected trailing data.
3. Return the digest of the exact manifest bytes with the immutable manifest and payload regions. Reusing a region must preserve its identity and exact revision.

## Verification boundary

For an existing snapshot, retain its verified identity and immutable buffers. When reconstructing [supplied parts](api/datasets.md#deserialization), check the manifest against the supplied expected digest before using its references. The decoder receives only values. It never contacts a registry or decides whom to trust.

Verify the chunks required by each requested object against the manifest's lengths, order and checksums. A complete verification covers all referenced parts. Successful verification of a subset covers only that subset and its dependencies. Disabling statistics never disables verification.

Keep verified bytes stable throughout use. Reuse a previous check only for the same protected bytes. If the caller cannot provide stable immutable regions, take an independent copy and verify those bytes before exposure. Preserve direct access on compatible regions.

Report a failed check directly with the affected snapshot, object and part where known. Return no partial group. Never fetch a replacement, substitute another revision or rewrite the input. The caller can supply another verified copy of the exact revision.

## External responsibilities

A component that persists or transports a snapshot is responsible for protecting its authoritative copy from edits and for independently establishing the expected digest for that snapshot. Checksums alone cannot establish who produced the data. Authenticating its origin, managing credentials, enforcing storage permissions and ensuring durability are outside Wishbone.

## Verification cases

| Condition | Required outcome |
| --- | --- |
| A working object changes after capture | The snapshot retains the original component bits and declarations. |
| A supplied chunk changes, is reordered or is truncated | Reject the affected object before access. |
| Metadata and local checksums change together | Reject the manifest against the independently supplied digest. |
| A different valid manifest is supplied with the expected digest of the original snapshot | Reject the digest mismatch. |
| A shared mesh fails verification | Reject every requested group that depends on that revision. |
| Two snapshots reference an unchanged, protected mesh | Reuse its checksums without copying or rescanning the mesh. |

Use an established implementation of [SHA-256](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) for the checksums and manifest digest.

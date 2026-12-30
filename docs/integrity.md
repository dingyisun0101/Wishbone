# Export integrity and immutability

**Manual edits are forbidden.** Every published native archive and checkpoint is immutable. The rule covers the manifest, metadata, index sets, mappings, graph relationships, values and shared parts. It applies even when [runtime statistics](runtime.md#collection-modes) are disabled.

To correct data, restore a verified object, make the change through Wishbone and publish a new revision. Keep the previous revision intact. Wishbone provides no in-place editor, verification bypass or operation that accepts a manually altered export by recalculating its checksums.

## Publishing a snapshot

1. **Require write protection.** The destination must be able to prevent in-place edits of every published revision for its lifetime. Check this capability before writing. If the destination cannot enforce it, refuse publication. A filename convention or a read-only flag that an editor can remove is insufficient.
2. **Checksum the stored bytes.** Compute a SHA-256 checksum for each chunk as it is encoded. Cover the exact bytes that will be read back, including any compression. Reuse checksums only for previously verified, immutable revisions.
3. **Bind all parts to the manifest.** Include the snapshot identity, [data contract label](serialization.md#data-contract-during-development), object identities, revisions, encodings, lengths, ordered chunk references and their checksums. Cover every stored region, including headers and padding. Reject gaps in coverage, unexpected trailing data and ambiguous references.
4. **Authenticate the manifest.** Bind the snapshot identity to the SHA-256 digest of the exact manifest bytes. Record that binding in a protected registry outside the dataset or provide a digital signature verifiable with an independently trusted key. Keep signing credentials outside the dataset. A key or digest supplied solely by the export cannot establish trust.
5. **Publish only when complete.** Confirm that every part and the manifest are protected and the trusted binding is available. A failure must leave the last completed snapshot usable. Each new snapshot receives its own identity.

The destination enforces write protection. The reader verifies that the bytes presented under a snapshot identity are the authorized bytes. An external program can still modify an unprotected copy. Such a copy must pass the same independent verification before use.

Apply these steps to [synchronous and background checkpoints](serialization.md#checkpoint-completion) alike. A pending save cannot authorize a restore. Issue a receipt only after successful verification and publication, even if the simulation resumed earlier.

## Reading and recovery

Authenticate the manifest against the requested snapshot before following its references. The reader's trusted configuration determines the authorized source of verification. Reject missing trust information, a mismatched identity or digest, an invalid signature or an unsupported integrity scheme. Never silently switch to another trust source after a verification failure.

Verify the chunks required by a requested object before exposing its data. Check them against the authenticated lengths, order and checksums. A complete dataset verification must cover every referenced part. An object loaded successfully from a subset of the dataset establishes integrity only for the parts checked.

Keep the verified bytes stable throughout use. A direct mapping is eligible only when the backing revision cannot change during access. If that guarantee is unavailable on an imported copy, read into independent storage and verify those bytes before use. Reuse prior verification only while the same verified bytes remain protected. A fresh read from storage requires a fresh integrity check, which a trusted storage layer may perform on access.

On failure, identify the snapshot and affected part or chunk where known. Do not return partial objects or overwrite the failing evidence. Recovery requires a verified copy of the exact revision or an explicitly requested different snapshot.

## Verification cases

| Condition | Required outcome |
| --- | --- |
| Attempt to edit a published data file or manifest | Storage denies the edit. Corrections require a new revision. |
| Destination cannot enforce immutability | Publication fails without changing previous snapshots. |
| A background write fails verification after the simulation resumes | Report the [background error](api/runtime.md#background-errors) immediately, including when no caller is waiting. No receipt is issued. The incomplete revision cannot be opened and the previous checkpoint remains usable. |
| A copied chunk changes, is reordered or is truncated | Reject the affected object before access. |
| Metadata and local checksums change together | Reject the manifest against the independent trust record. |
| A different valid snapshot appears under the requested name | Reject the snapshot identity mismatch. |
| A shared mesh fails verification | Reject every requested object that depends on that revision. |
| Two checkpoints reference an unchanged, protected mesh | Reuse the checksums when saving the second checkpoint without copying or rescanning the mesh. |

## Reference points

Use established implementations of [secure hashes](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) and [digital signatures](https://csrc.nist.gov/pubs/fips/186-5/final). [Linux fs-verity](https://docs.kernel.org/filesystems/fsverity.html) illustrates read-only file protection and verification of mapped reads. [Object Lock](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock.html) illustrates protection of specific object versions. A backend must meet the contract for the full lifetime of a published revision.

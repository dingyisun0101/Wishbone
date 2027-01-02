# Storage over a tensor's lifetime

A tensor retains its mathematical identity while Wishbone manages its representation. The caller can use the same tensor throughout construction, preparation and repeated computation.

## Storage module contract

Storage owns the representation of a sequence of [typed entries](scalar.md). A caller can use [standalone storage](api/values.md#standalone-storage) directly. For tensor operations, the tensor supplies logical extents, resolved coordinates or traversal, access permissions and any validated structural facts useful for layout selection. [Index](indexing.md#index-module-contract) resolves identities. Storage needs no knowledge of particle labels, graph vertices or the backend executing a calculation.

| Participant | Information exchanged for one operation |
| --- | --- |
| Requesting object | Supplies the operation, logical region, traversal order, domain, dtype and permitted changes. |
| Storage | Describes available arrangements, permitted access, conversion costs and memory needs. For example, a dense region has extents and strides. Uniform storage can supply a background value and extent. |
| Kernels | Declare which arrangements they accept, how they access inputs and destinations, which numerical guarantees they meet and how much workspace they require. |
| Planner | Selects a compatible layout and an eligible kernel for each required calculation using the [observed workload](runtime.md#optimization). |
| Runtime | Accounts for live and temporary memory, coordinates access and records the outcome and cost. |

Direct buffer access stays internal. Storage supplies the selected access for the duration of the operation. A kernel can traverse a compatible region directly without a storage call for every element. An adapter constructs any backend-specific views within that lifetime. [Serialization](serialization.md#snapshot-capture) can retain immutable buffer revisions beyond a calculation. Later writes must preserve the captured state. The public [logical iterator](api/values.md#logical-iteration) can traverse compressed data without exposing these buffers.

### What the planner retains

Retain the logical operations and permissions the caller requested. A particular kernel's input restrictions apply only when considering that kernel. A layout remains eligible if every required operation has at least one compatible execution path. Different operations can use different kernels on the same representation.

Consider an $N\times3$ particle array with $N>1$, stored as successive rows of $x,y,z$.

| Request | Consequence |
| --- | --- |
| Sum the $x$ coordinates | A compatible reduction can read every third entry. A kernel that accepts only contiguous input is ineligible for this direct traversal. |
| Update each particle and repeat the sum | Both operations can retain the row layout. Compare their combined recurring cost with other feasible layouts. |
| Edit the $x$ coordinates through a writable column view | Update the selected entries and preserve $y$ and $z$. A strided implementation may keep the row layout. |
| Request a calculation whose only eligible kernel needs contiguous columns | If necessary, change layout internally while preserving support for the update and reduction. If no compatible plan fits, report the failure and preserve the object. |

An unsuccessful operation cannot impose a new constraint on future operations. A replacement invalidates affected physical bindings. Recheck them before reuse while keeping valid [logical correspondences](indexing.md#reusing-a-mapping).

## Initial selection

Choose the first representation from the logical shape, index sets, domain, component dtype, initial values, validated structural facts and known access requirements. Use information already available at creation, including compatible layout hints from a restored checkpoint. When a tensor becomes a matrix, [validated properties](objects.md#matrix-properties) can make additional representations eligible. The planner selects among them automatically. Reuse compatible storage unless the expected benefit justifies conversion.

| Initial state | Possible storage |
| --- | --- |
| No logical entries, for example a $0\times 3$ family | Shape, indices, domain and dtype without an element buffer |
| A million logical entries all equal to zero | One stored zero and a description of its extent |
| A common background value and a few differing entries | The background value and the exceptions at their indices |
| A supplied diagonal operator | Its diagonal and the logical shape |
| General numerical data | A compatible dense, sparse or structured representation |

An empty index set and a nonempty tensor with no stored exceptions have different meanings. An empty tensor has no entry to read. A uniform tensor has a value at every valid index.

## Adapting to requests

1. Retain the requirements discovered as requests arrive. Consider all known operations on the tensor together.
2. When the current layout cannot serve a request, choose a layout and compatible kernels for the entire known workload. Apply the [shared memory rules](runtime.md#temporary-memory-pressure) to peak usage during conversion. Perform the required change automatically as part of that request.
3. When the current layout remains compatible, reuse it by default. The [per-tensor operation profile](runtime.md#choosing-a-layout-for-one-tensor) can justify an optimization when a recurring pattern first becomes clear or when the workload changes materially.
4. Keep the selected layout for the stable workload. Repeating a known sequence must never cause a cycle of conversions or rebuild a complete alternative representation on each call. Kernels may use [bounded working blocks](#working-blocks).

The final representation is relative to the workload. It may remain sparse throughout. There is no required sequence of intermediate layouts. Optimize for projected sustained performance within the memory budget and numerical contract. Reuse the selected layout on repeated calls.

Preserve values, domain, dtype, shape, [index identities and mappings](indexing.md#what-remains-stable) through each storage change. Refresh affected internal bindings without invalidating live borrows. If no compatible representation fits, requirements conflict or conversion fails, report the failure and leave the tensor and its previously supported operations intact.

## Working blocks

A numerical kernel may pack a block of entries into temporary memory, use it immediately and reuse the space for the next block. The working memory is bounded by the kernel's block sizes and the number of active workers. Include all simultaneously live workspaces in the memory budget. The tensor keeps its original storage, index mappings and identity.

For example, matrix multiplication may visit every entry in blocks. With fixed block sizes and worker count, increasing the matrix dimensions increases the number of blocks processed while the workspace bound stays fixed. A small matrix can fit in a single block.

Rebuilding an entire matrix in a different order before every multiplication violates the stable layout guarantee, even if the kernel splits the copy across several allocations and releases them on return. Charge all [packing and workspace costs](runtime.md#kernel-workspace) to the operation.

For a dense family of matrix products, reserve the full output before execution. An idle allocation with the same element type and count may be reused. Library products overwrite every entry. Ordered accumulation must start from zero even if the allocation held a prior result. Keep each output private until every member succeeds. Retaining a result or a view keeps its allocation out of the idle pool.

## Example of a changing workload

Consider one million masses initialized to the same value. One possible history follows.

| Request | Storage behavior |
| --- | --- |
| Read one mass or replace all masses with a constant | Keep uniform storage. |
| Change 100 individual masses | Keep the common mass and store each exceptional value at its own index. |
| Sum the masses repeatedly | Reuse the sparse representation if a compatible reduction meets the numerical contract. |
| Iterate over the masses in logical order | Emit the background value and the 100 exceptions in their correct positions. Traversal alone requires no dense buffer. |
| Change nearly every mass to a distinct value | A dense representation can become preferable. Preserve support for individual edits, sums and traversal. |
| Alternate edits, sums, uniform fills and iteration | Reuse a compatible layout. Avoid rebuilding sparse and dense representations on alternating calls. |

The same iteration visits one million values in each representation. Its logical order stays fixed across layout changes.

## Sparse and structured layouts

Before selecting a compressed layout, the planner needs evidence that omitted entries can be reconstructed exactly. Equal mathematical values can have different component bits. For example, if reflecting one triangle would change a signed zero, use storage that preserves both entries exactly.

The storage layer can consider a uniform value, a full buffer, coordinate lists, compressed sparse rows or columns, sparse blocks, packed diagonals, a packed triangle or a combination of these. The physical format describes where entries reside. The [mathematical properties](objects.md#matrix-properties) apply to the complete logical matrix.

Sparse storage can use any common background value. Store the actual exceptional values directly. Reconstructing them by adding rounded differences could change their values. Preserve signed zeros and exceptional floating-point values as required by the numerical contract. Never discard a small value based on an implicit tolerance. A computation may skip background entries only when doing so preserves its specified result.

For [graphs](graphs.md), preserve the distinction between an absent edge and a present edge of weight zero. The background value of a numerical tensor alone cannot encode this distinction.

### Reconstructing omitted entries

For a packed triangle, record the stored side, order, index correspondence and rule for recovering omitted values. The rule can copy the corresponding entry, take its complex conjugate or supply an exact background value. Choose a rule only when the input supports it, including the required component bits. The format name alone supplies no such evidence.

For example, the upper triangle $(1,2,3)$ can occur in both of these matrices.

$$
S=\begin{pmatrix}1&2\\2&3\end{pmatrix},\qquad
U=\begin{pmatrix}1&2\\0&3\end{pmatrix}.
$$

For $S$, recover the lower entry by reflection. For $U$, recover it as zero. Writing 7 to the upper off-diagonal entry leaves the lower entry equal to 2 in $S$ and 0 in $U$. The first edit requires additional storage if the only way to recover the lower entry was reflection. The second can keep its packed representation.

For packed diagonals, record which offsets are present and how to recover other entries. The same format can store just the main diagonal or several diagonals of a banded matrix.

### Expanding structured storage

When an edit breaks a pattern that storage relies on, automatically expand to a denser compatible representation during that operation. For example, storage holding a single diagonal can add another offset. A matrix stored as one triangle can expand to a full buffer. Choose the representation for the [whole workload](#adapting-to-requests). If the current layout already supports the result, reuse it.

For a symmetric matrix with $A_{12}=A_{21}=2$, one stored value may supply both entries. Writing $A_{12}=7$ must preserve the original 2 at $A_{21}$. Recover omitted entries from the pre-edit values. Preserve every untouched component bit, including signed zeros and NaN payloads. If the caller later restores symmetry, keep support for independent writes under the [runtime rules for independent edits](runtime.md#independent-matrix-edits). The same rules apply to a [checked assignment](objects.md#checking-a-matrix-edit), a calculation using `SAME_OBJ` and an edit through a view.

Before a kernel writes directly to a buffer, ensure its writes cannot affect unselected logical entries. If a required expansion fails, return the error from the triggering operation before applying any part of the edit.

## Verifying the design

Start with the [initial particle positions](implementation-plan.md#first-working-calculation) stored in row order $(1,2,3,4,5,6)$. Offer two direct reduction kernels. One accepts strided columns and the other requires contiguous input. With the row layout fixed, the planner must select the strided reduction and return $1+4=5$ for the sum of $x$. Reading the first two adjacent entries would give $1+2=3$.

Repeat with an internal fixture whose columns are contiguous in order $x,y,z$. The buffer contains $(1,4,2,5,3,6)$. Both kernels can now read $x$ directly. The caller makes the same request and must still receive 5. Check the [alternating workload](runtime.md#checking-that-alternating-operations-reuse-one-layout) independently from each starting layout.

Check [logical iteration](api/values.md#logical-iteration) on empty, uniform, sparse and dense stores. Compare each yielded scalar with a read at the same logical position, including signed zeros and NaN payloads. For a large uniform store, use a budget that fits the compressed data and iterator but cannot fit a dense copy. Iteration must still visit every entry in order.

Test a required conversion with enough space for the final representation but insufficient space for the old buffers and conversion workspace to coexist with it. If no safe conversion fits even after independent work releases its buffers, expect `Resources` immediately. Confirm that the old values, identity and previously supported operations remain available. Repeat with a concurrent operation that can independently release enough temporary space. Expect one conversion after the wait.

Use [runtime statistics](runtime.md#investigating-layout-changes) to separate initial allocation, preparation and conversions from recurring costs. Include allocation and movement in the cost of the request that triggers them. Compare the same repeated calculation against a suitable fixed layout using the same numerical contract and memory budget. Check throughput and peak memory alongside the count of conversions. A stable layout can still have expensive access patterns.

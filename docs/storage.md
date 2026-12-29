# Storage over a tensor's lifetime

A tensor retains its mathematical identity while Wishbone manages its representation. The caller can use the same tensor throughout construction, preparation and repeated computation.

## Initial selection

Choose the first representation from the logical shape, index sets, component dtype, initial values, declared constraints and any known access requirements. Use information already available at creation. A prepared workload can start directly in the layout selected for the run.

| Initial state | Possible storage |
| --- | --- |
| No logical entries, for example a $0\times 3$ family | Shape, indices and dtype without an element buffer |
| A million logical entries all equal to zero | One stored zero and a description of its extent |
| A common background value and a few differing entries | The background value and the exceptions at their indices |
| A supplied diagonal operator | Its diagonal and the logical shape |
| General numerical data | A compatible dense, sparse or structured representation |

An empty index set and a nonempty tensor with no stored exceptions have different meanings. An empty tensor has no entry to read. A uniform tensor has a value at every valid index.

## Adapting to requests

1. For a prepared run, consider the known operations together. For standalone calls, retain the requirements discovered as requests arrive.
2. When the current layout cannot serve a request, choose a layout and compatible kernels for the entire known workload. Perform the required change automatically as part of that request. Account for the memory needed during conversion.
3. When the current layout remains compatible, reuse it by default. The [per-tensor operation profile](runtime.md#choosing-a-layout-for-one-tensor) can justify an optimization during preparation, when a recurring pattern first becomes clear or when the workload changes materially.
4. Keep the selected layout for the stable workload. Repeating a known sequence must never cause a cycle of conversions or rebuild a complete alternative representation on each call. Kernels may use [bounded working blocks](#working-blocks).

The final representation is relative to the workload. It may remain sparse throughout. There is no required sequence of intermediate layouts. Optimize for projected sustained performance within the memory budget and numerical contract. Reuse the prepared choice in the repeated calculation.

Preserve values, dtype, shape, [index identities and mappings](indexing.md#what-remains-stable) through each storage change. Refresh affected internal bindings without invalidating live borrows. If no compatible representation fits, requirements conflict or conversion fails, report the failure and leave the tensor and its previously supported operations intact.

## Working blocks

A numerical kernel may pack a block of entries into temporary memory, use it immediately and reuse the space for the next block. The working memory is bounded by the kernel's block sizes and the number of active workers. Include all simultaneously live workspaces in the memory budget. The tensor keeps its original storage, index mappings and identity.

For example, matrix multiplication may visit every entry in blocks. With fixed block sizes and worker count, increasing the matrix dimensions increases the number of blocks processed while the workspace bound stays fixed. A small matrix can fit in a single block.

Rebuilding an entire matrix in a different order before every multiplication violates the stable layout guarantee, even if the kernel splits the copy across several allocations and releases them on return. Charge all [packing and workspace costs](runtime.md#kernel-workspace) to the operation.

## Example of a changing workload

Consider one million masses initialized to the same value. One possible history follows.

| Request | Storage behavior |
| --- | --- |
| Read one mass or replace all masses with a constant | Keep uniform storage. |
| Change 100 individual masses | Keep the common mass and store each exceptional value at its own index. |
| Sum the masses repeatedly | Reuse the sparse representation if a compatible reduction meets the numerical contract. |
| Request all masses as a contiguous writable slice | Materialize a contiguous buffer before granting access if needed. |
| Alternate individual edits, sums, uniform fills and contiguous access | Use the same compatible buffer throughout. A uniform fill must preserve support for the next writable slice. |

If the caller stops after the reductions, the request for a contiguous buffer never arises. If writable contiguous access is known during preparation, Wishbone can skip the intermediate representations.

## Sparse and structured layouts

The storage layer can consider uniform, dense, coordinate, compressed sparse row or column, block sparse, diagonal, banded, triangular, symmetric, Hermitian and hybrid layouts. These are implementation candidates. They do not require separate public tensor types.

Sparse storage can use any common background value. Store the actual exceptional values directly. Reconstructing them by adding rounded differences could change their values. Preserve signed zeros and exceptional floating-point values as required by the numerical contract. Never discard a small value based on an implicit tolerance. A computation may skip background entries only when doing so preserves its specified result.

For [graphs](graphs.md), preserve the distinction between an absent edge and a present edge of weight zero. The background value of a numerical tensor alone cannot encode this distinction.

### Observed structure and declared constraints

Suppose a matrix happens to be symmetric and Wishbone stores one triangle. Changing $A_{12}$ on an unrestricted matrix must leave $A_{21}$ unchanged. Adapt the layout if needed. If the caller instead declared a symmetric matrix, its mathematical contract couples the entries, so setting $A_{12}$ also sets $A_{21}$. Storage may exploit a pattern but can never impose a mathematical constraint.

## Verifying the design

Use [runtime statistics](runtime.md#investigating-layout-changes) to separate initial allocation, preparation and conversions from recurring costs. Include allocation and movement in the cost of the request that triggers them. Compare the same repeated calculation against a suitable fixed layout using the same numerical contract and memory budget. Check throughput and peak memory alongside the count of conversions. A stable layout can still have expensive access patterns.

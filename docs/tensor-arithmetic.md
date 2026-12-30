# Tensor arithmetic and contraction

[Index identity](indexing.md) determines which entries correspond. The operation determines which indices remain free, which are summed over and which are introduced. Use explicit methods for mathematical operations. Each operation preserves the [component dtype contract](../README.md#component-dtypes). No operation implicitly casts an operand.

## Pairing entries

Apply these rules to each pair of axes the operation associates.

| Relationship | Rule |
| --- | --- |
| Same index set, same active members in the same logical order | Pair corresponding entries directly. |
| Same index set, same active members in different orders | Align automatically by the shared identities when the correspondence is unique. |
| Same index set, different active members | Reject whole-axis pairing. Select the matching members explicitly or update membership before pairing. |
| Different declared sets, even of equal size | Reject direct pairing. The caller can supply an explicit correspondence. |
| Partially overlapping sets | Require an explicit selection of the participating members. |
| Both axes unlabelled and of equal length | Pair by canonical position. |
| Ambiguous correspondence, including a labelled axis paired with an unlabelled one | Require an explicit mapping. |

Use an alignment map for as long as the index correspondence stays valid. An automatic change of physical layout preserves the correspondence. After a [membership edit](objects.md#changing-membership), check the active identities and order again before reusing the map, even when the axis length stays the same. Account for map construction during preparation and for the cost of indirect access each time it occurs.

## Operations

Each operand keeps its [fixed order and shape](indexing.md#mathematical-conventions). Count the free indices in the result to determine its order. For operands of orders $p$ and $q$, the tensor product has order $p+q$. Contracting $k$ disjoint pairs between them leaves $p+q-2k$ free indices. A trace removes two indices from one operand. Reducing over $k$ distinct axes removes $k$ indices. With no free indices left, return a scalar.

| Operation | Effect on entries |
| --- | --- |
| Addition or subtraction | Combine corresponding entries and retain their indices. |
| Scalar multiplication | Multiply each entry by the scalar. |
| Componentwise multiplication | Multiply corresponding entries and retain their indices. |
| Tensor product | Form all pairs of entries and retain the indices of both factors. |
| Contraction | Pair specified indices and sum their products over their common range. |
| Trace | Identify two indices of one tensor and sum the corresponding diagonal entries. |
| Reduction | Apply the requested reduction along specified indices. |
| Broadcasting | Explicitly specify the additional indices over which an operand repeats. Scalar multiplication already specifies this behavior. |

For example, a contraction over $j$ gives

$$
C^{i}{}_{k} = \sum_{j\in J} A^{i}{}_{j} B^{j}{}_{k}.
$$

Only $j$ is summed. Matrix multiplication uses one such pair. Double contraction uses two pairs. The occurrence of a label in both operands alone never requests a sum.

## Particle momentum

For a particle label $a$ and spatial component $i$, let $p^i(a)=m(a)v^i(a)$. Align the particle indices and explicitly broadcast mass over $i$. Both $a$ and $i$ remain free. For one component, take masses in the order $A,B$ with values $2,3$ and velocities in the order $B,A$ with values $10,20$. The result is $p^i(A)=40$ and $p^i(B)=30$.

Wishbone performs the requested numerical operations. NSwan or another caller interprets variance, metrics, physical units, coordinate systems, changes of basis and Einstein summation. Raising or lowering an index requires the caller to supply the corresponding operation.

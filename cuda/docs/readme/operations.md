# Operations and precision

[Wishbone CUDA](../../README.md) · [All memos](README.md)

Choose a mathematical operation, domain and dtype first. Then check the placement contract for that combination. A GPU implementation of one method on a tensor gives no guarantee about another method on the same object.

| Workload | Check before requesting a GPU |
| --- | --- |
| Dense products and reductions | Shape, pairing, component precision, reduction order and workspace all matter. Automatic placement estimates costs for eligible cases. |
| Local array formulas | Request GPU explicitly and check formula limits. A complete result returns to the host. |
| Full complex Fourier transform | Use F32 or F64, cuFFT and explicit device execution with bitwise mode off. The real half-spectrum path runs on CPU. |
| Pair geometry | The F64 nearest-image batch can run on device. Network laws and assembly still use the host. |
| Indexed sampling | Check the law, dtype and address rules. Address preparation runs on CPU. |

Conversion and data movement cover more encodings than arithmetic. For example, an F128 transfer can succeed even though a general F128 arithmetic request has no device kernel. An explicit conversion changes the numerical experiment. Record it if you choose one.

Compare values against a CPU reference with a stated tolerance or an applicable bitwise contract. Keep the same normalization, ordering and boundary conditions.

[CUDA execution](../../../docs/contracts/api/runtime.md#cuda-execution) · [Immediate operations](../../../docs/contracts/immediate.md)

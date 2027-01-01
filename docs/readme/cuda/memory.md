# Device memory and transfers

[CUDA in Wishbone](README.md) · [All user memos](../README.md)

A matrix used for many products may be worth keeping on the device. When the same unchanged input generation recurs, a later call can reuse its upload. Changing the input invalidates that assumption, even when its mathematical identity survives through `SAME_OBJ`.

## Read a transfer trace

In the [mixed example](../../../examples/mixed.rs), record the device and the upload and download counts for the rotation on each pass. The first rotation can pay for both inputs. The next rotation can reuse inputs. Each output is available to the next host operation. Zero upload bytes alone tell you nothing about download cost.

## Account for peak space

Allow room for inputs, outputs and simultaneous temporary storage, including library workspace. Inspect the numerical capacity and retained allocation through `runtime.gpu_usage()?`. Keep separate headroom for driver state and other processes. A unit quota and a VRAM quota constrain different resources. A unit count can round down to a supported hardware partition.

If the full problem exceeds capacity, consider independent batches. A stencil requires boundary data for adjacent batches. Splitting a reduction may change its floating-point grouping. Verify both before comparing time.

[Runtime limits](../../contracts/api/runtime.md#placement-and-limits) · [Timing a workload](performance.md)

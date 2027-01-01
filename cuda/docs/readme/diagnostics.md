# Diagnosing failures

[Wishbone CUDA](../../README.md) · [All memos](README.md)

Find the first failing boundary with a small input of the same domain and dtype.

| Symptom | First check |
| --- | --- |
| Startup fails | Check feature selection, visible devices, driver, unit partitions and per-device memory limits. Start the runtime once per process. |
| One operation fails | Inspect its returned error. Check the required library, dtype, shape, bitwise policy and workspace. A required operation with no device kernel can report `NoKernel`. |
| A successful operation has no trace | Enable `NORMAL` and `TRACE` before taking the baseline statistics snapshot. Inspect a short interval so its events still fit in the trace. |
| An automatic call ran on CPU | Check admitted GPUs, eligible shapes and projected transfer cost. Repeat with explicit placement to test kernel availability. |
| Later steps slow down | Compare changes in input generations, upload bytes, result size and memory pressure between intervals. |

Keep the smallest reproducer with the exact dependency versions, enabled features, device model and resource limits. Return to the default critical threshold for production timing.

[Setup](setup.md) · [Runtime observations](../../../docs/readme/runtime.md)

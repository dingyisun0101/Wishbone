# Complex component arithmetic on CPU

[Results](results.csv) · [All 990 observations](samples.jsonl.gz) · [Earlier comparison](../47a33c5/README.md)

## Multiplication and scaling

These are median microseconds per operation on 1,048,579 entries. Each measurement has eleven samples with 71 recurring steps. The earlier binary at `60e3755` used interleaved SIMD lanes. The new binary at `93a9c52` can separate the real and imaginary parts of a group in registers while writing a fresh result. The stored representation stays interleaved. The number of workers is a ceiling.

| Operation | Earlier CPU 1 | CPU 1 | Earlier CPU 12 | CPU 12 | Automatic 12 | Direct Rust 12 | ndarray 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F32 product | 1,407.1 | 731.2 | 159.0 | 102.8 | 103.5 | 59.7 | 445.6 |
| F64 product | 1,691.4 | 1,709.7 | 335.8 | 299.2 | 306.2 | 263.3 | 1,470.2 |
| F32 scale | 1,348.4 | 435.3 | 154.2 | 74.6 | 75.4 | 89.4 | 269.7 |
| F64 scale | 1,281.5 | 1,305.8 | 226.8 | 180.0 | 170.2 | 106.8 | 862.7 |

F32 scaling with twelve workers beat the direct Rust loop on this host. The direct Rust reference won the other three parallel comparisons. F64 retained the interleaved path with one worker. Both serial F64 medians were slightly slower in the new build. Addition and measurements at 65,539 entries are also in the archive.

## Bitwise checks

The optimized regression test in [complex_pairs.rs](../../../tests/complex_pairs.rs) uses 32,771 entries and compares the bytes of the real and imaginary parts. A trial that selected the group width by worker count in bitwise mode failed at offset 32,768 on F64. That entry lay inside the SIMD group with one schedule and in the scalar tail with the other. The imaginary components were both NaNs with different payloads.

Bitwise mode now keeps that boundary independent of scheduling. The test uses different quiet NaN payloads in the two operands, including opposite signs. It passed in release mode with the default features and with CUDA enabled. The ordinary execution checks also compare the finite inputs, signed zeros and tail values with one worker and with the active pool.

## Reproduction

The December 30, 2026 runs used the [same host](../1a12319/README.md) with twelve logical processors, a host memory ceiling of 11.25 GiB and a limit of 50 GPU units for automatic execution. Automatic placement used the CPU here. Wishbone collected summary statistics. Direct references disabled collection. Each sample verified its first and last result separately from recurring timing.

```sh
cargo test --release --locked --test complex_pairs
cargo test --release --locked --features cuda --test complex_pairs
cargo bench --locked --features cuda --bench compare -- --measure complexmulf32 large cpu 12 71 11 summary
cargo bench --locked --features cuda --bench compare -- --measure complexmulf32 large rust 12 71 11 disabled
```

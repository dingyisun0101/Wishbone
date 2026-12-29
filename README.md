# Wishbone

Wishbone is a Rust project for storing and operating on typed numerical data. It is designed for independent use and as the numerical backend for NSwan.

**Status** — Design and contract review. Implementation has not started.

## Mathematical domains and machine types

The mathematical domain and the machine dtype are independent choices. NSwan or another caller defines the mathematical meaning of a value. Wishbone handles its concrete representation. A machine dtype specifies how a component is represented.

## Component dtypes

Wishbone's planned scalar layer covers unsigned integers (`u`), signed integers (`i`) and floating-point components (`f`). The numeric suffix gives the bit width of **one component**.

| Bits per component | Unsigned | Signed | Floating point |
| --- | --- | --- | --- |
| 8 | `u8` | `i8` | `f8` with an explicit format, such as E4M3FN or E5M2 |
| 16 | `u16` | `i16` | `f16` (binary16), `bf16` (bfloat16) |
| 32 | `u32` | `i32` | `f32` (binary32) |
| 64 | `u64` | `i64` | `f64` (binary64) |
| 128 | `u128` | `i128` | `f128` (binary128) |
| Pointer width | `usize` | `isize` | — |

The table defines the design scope. [Rust's native numeric types](https://doc.rust-lang.org/reference/types/numeric.html) cover only part of it. Each backend must report which operations it supports for each dtype. Conversions require explicit selection.

Serialization records the component family, actual bit width and exact encoding. This distinguishes [8-bit floating-point formats](https://onnx.ai/onnx/technical/float8.html) and preserves the original width of pointer-sized integers across machines.

## Logical values and layout

The caller chooses how components form a logical value.

| Example | Component dtype | Components per value |
| --- | --- | --- |
| Population count | `u64` | One |
| Signed displacement in lattice sites | `i32` | One |
| Real amplitude | `f32` | One |
| Complex amplitude in Cartesian form | `f32` | Two |

An array of 100 complex values still has 100 logical elements. Storage can interleave the components or group them by component. A layout change must preserve the logical shape, component dtype and values.

## Planned layers

Each layer can be used independently of the layers above it.

| Layer | Responsibility |
| --- | --- |
| 0 · Scalar | Concrete machine dtypes, scalar operations and explicit conversions |
| 1 · Storage | Allocation, automatic layout selection, lossless compression and validated serialization |
| 2 · Tensor | Logical shape, indexing, views and operations over multidimensional data |
| 3 · Tensor-based concepts | Vectors, matrices and other wrappers that share tensor storage |

## Implementation choice

The implementation remains open. Compare custom storage and kernels, ndarray, and a hybrid using borrowed views where compatible. Verify the same numerical behavior first. Measure preparation costs separately from sustained throughput, memory use and recurring conversions.

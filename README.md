# Wishbone

Wishbone is a Rust project for storing and operating on typed numerical data. It is designed for independent use and as the numerical backend for NSwan.

**Status** — Design and contract review. Implementation has not started.

## Mathematical domains and machine types

The mathematical domain and the machine dtype are independent choices. NSwan or another caller defines the mathematical meaning of a value. Wishbone handles its concrete representation. A machine dtype specifies how a component is represented.

For example, both real and complex values can use either of two floating-point component types.

| Mathematical domain | `f32` components | `f64` components |
| --- | --- | --- |
| Real | One `f32` | One `f64` |
| Complex, in Cartesian form | Two `f32` components | Two `f64` components |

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

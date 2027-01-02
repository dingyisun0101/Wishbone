# Choosing a mathematical object

[Wishbone](../../README.md) · [All memos](README.md)

An ensemble of *n* three-dimensional positions has 3*n* components. The best representation depends on what the next operation means.

```mermaid
flowchart TD
    A{"What does the data describe?"}
    A -->|One value| S["Scalar"]
    A -->|Relations| G["Graph"]
    A -->|Indexed components| B{"Can membership change?"}
    B -->|Yes| F["Family of fixed-shape members"]
    B -->|No| C{"What do the axes mean?"}
    C -->|One component axis| V["Vector"]
    C -->|Rows and columns| M["Matrix"]
    C -->|General fixed axes| T["Tensor"]
```

| Operation you intend | Object | What remains fixed |
| --- | --- | --- |
| Choose Δt | `Scalar<Real, F64>` | One real value at the selected precision |
| Rotate a position | `Vector<Real, F64>` | Its component axis |
| Apply a linear transformation | `Matrix<Real, F64>` | Its row and column axes |
| Update a grid of measurements | `Tensor<Real, F64, 3>` | Its three defining axes |
| Admit or remove particles | `Family<Vector<Real, F64>>` | Each member's vector axis |
| Record which pairs interact | `Graph` | The graph's declared endpoint and direction rules |

## One rectangular shape, two meanings

Use a matrix when rows and columns participate in a linear map. Use a family when each row is an independent particle with an identity and a vector value. A family can change membership. A tensor keeps its defining axes for its lifetime. Reshaping into different axes gives a new object.

A particle entering the system usually needs entries in several fields. Prepare matching membership changes together so that a force calculation cannot see a position without its corresponding mass.

## Relations between particles

Use a graph to preserve the endpoints and identities of connections. Mapping a graph to a matrix requires choices about loops and multiple edges. Summing the weights of parallel edges loses their separate identities. Keep the graph if the next calculation needs to break one particular connection.

[Object rules](../contracts/objects.md) · [Graphs and projections](../contracts/graphs.md) · [Tensor calculations](../catalog/calculate-tensor.md)

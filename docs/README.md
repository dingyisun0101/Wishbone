# Wishbone visual guide

[Wishbone](../README.md) · [Wishbone Physics](../physics/README.md) · [Numerical API](catalog/README.md) · [Physics API](../physics/docs/catalog.md)

## Find the right operation

| Question | Diagram or plot |
| --- | --- |
| Does an operation already exist? | [Read the API catalog](catalog/README.md) |
| Is this a tensor, a family or a graph? | [Choose the mathematical object](readme/objects.md) |
| How do two fields agree when their rows come in different orders? | [Match particle identities](readme/indices.md#align-measurements-before-combining-them) |
| Should this step preserve the original object? | [Choose the destination](readme/result-in.md) |
| Should I map entries, join two calculations or schedule a batch? | [Parallel calculations](../README.md#parallel-calculations) |

## Follow a calculation

| Question | Diagram or plot |
| --- | --- |
| Who can change the worker budget, and when can I reassign workers? | [Runtime ownership and a reduction in progress](readme/runtime.md#share-the-worker-budget) |
| Which processor runs this operation? | [Placement](readme/execution.md) and [backend admission](contracts/architecture.md#dispatch-and-planning) |
| What should the host do while a device step is pending? | [Submit and collect a CUDA step](readme/cuda/realtime.md#keep-the-host-responsive) |
| What belongs in storage? | [Capture and verify a checkpoint](readme/snapshots.md#who-handles-the-files) |
| When does startup cost pay off? | [Worked example](readme/performance.md#a-timing-worksheet) |
| How close were the measured timings to the references? | [All 21 large workloads](readme/performance.md#reading-the-sustained-comparison), [CUDA readback latency](readme/cuda/realtime.md#measure-the-time-to-a-usable-result) and [model timings](../physics/README.md#performance-measurements) |

## Follow a physical model

| Question | Diagram or plot |
| --- | --- |
| Where is my model defined? | [Choose a Physics module](../physics/README.md#choose-a-model-and-its-imports) |
| When is a coupled update safe to record? | [Propose and commit a state](../physics/docs/readme/state.md) |
| How does the integrator affect the next position and velocity? | [Unit oscillator errors](../physics/docs/readme/integrators.md) |
| How much velocity survives a thermal bath step? | [Damping and noise variance](../physics/docs/readme/stochastic.md) |
| Can a greedy choice prevent two bonds from forming? | [Compare two matchings](../physics/docs/readme/networks.md#resolve-one-event-boundary) |
| What happens if a proposal fails halfway through a sweep? | [Sequential categorical updates](../physics/docs/readme/discrete.md#sequential-sweeps) |
| Can I resume the trajectory from these records? | [Check the restart boundary](../physics/docs/readme/restart.md) |

## Drawing and maintaining figures

**Mermaid is the project standard for flowcharts and sequence diagrams in both crates.** Put the editable source in a fenced `mermaid` block beside the explanation. Use `flowchart` for a choice or dependency and `sequenceDiagram` when the order of events matters. Keep each diagram focused on one question. Label branches with their conditions and show where failures leave the state. Check the rendering at reading width after editing.

For numerical relationships, use a plot with units, labels, a short interpretation and useful alternative text. Link measurements to their exact revision and source tables. Identify worked examples and analytical curves separately from measurements. Keep the surrounding explanation usable in plain text. In the two root READMEs, enclose repository visuals in the existing `repository-only` markers so the generated registry guides remain readable in clients without Mermaid support.

The [figure generator](../tools/doc_figures.py) uses only the Python standard library. Run these commands from the repository root.

```sh
python3 tools/doc_figures.py
python3 tools/doc_figures.py --check
python3 tools/user_docs.py --check
```

Edit figure definitions in the generator. Preserve archived measurement files. The [documentation tests](../benches/test_doc_figures.py) check reproducibility and embedding as part of the [development profile](../benches/README.md).

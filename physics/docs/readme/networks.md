# Evolving networks

[Wishbone Physics](../../README.md) · [All memos](README.md)

Suppose particles 1 and 2 separate, meet again and form a new connection. Their endpoint numbers are unchanged. The new bond needs a fresh lifetime ID. Use `pairing_key` to associate corresponding events in paired experiments. Preserve retired IDs when restarting.

## Resolve one event boundary

1. Build proposed retirements and formations against the same input network. Each F64 bond records its law, endpoints, orientation, image rule and optional distance window.
2. `Network::resolve` frees retired capacity before considering formations. Priority selection favors higher-ranked candidates. Maximum cardinality aims to accept as many compatible candidates as possible. With unit capacity on a path of four sites, taking the middle edge first can exclude both outer edges.
3. Inspect `Changes`. Its impulse callback sees the original motion for each event, with retirements first. Commit the updated motion and topology in one transition.

The middle bond has highest priority. Solid edges are accepted bonds. Dotted edges are candidates that cannot fit the remaining capacity.

```mermaid
flowchart TB
    subgraph priority["Priority · one bond"]
        A1["1"] -.- B1["2"]
        B1 === C1["3"]
        C1 -.- D1["4"]
    end
    subgraph cardinality["Maximum cardinality · two bonds"]
        A2["1"] === B2["2"]
        B2 -.- C2["3"]
        C2 === D2["4"]
    end
```

## Crossing a periodic face

`ImageRule::Nearest` recomputes the shortest displacement. `Continuous` follows a relative winding. Keep the crossing counts and use `after_crossings` to update the offsets. Wrapping only the coordinates loses the history needed for a stretched connection.

An execution request to `totals` places the nearest-image batch. Winding updates, law evaluation and accumulation stay on the CPU.

[Network](../catalog.md#network) · [Changes](../catalog.md#changes) · [Restart](restart.md)

//! A change in physical representation belongs to the triggering operation.
use wishbone::{
    Category, Result,
    prelude::*,
    runtime::*,
    storage::{Exceptions, Layout, Storage},
};

#[test]
fn observed_layouts_are_committed_and_costs_are_separate() -> Result<()> {
    let config = RuntimeConfig {
        collection: Collection::TRACE,
        ..Runtime::DEFAULT.log_from(NORMAL)
    };
    let rt = Runtime::setup(config)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let mut s = Storage::new(16, Fill(zero))?;
    let id = s.describe().id;
    let before = rt.statistics();
    for i in 1..=16 {
        s.write_entry(i, one)?;
    }
    let interval = rt.statistics().since(&before)?;
    let changes: Vec<_> = interval.events().filter_map(|e| e.layouts).collect();
    assert_eq!(changes.len(), 2);
    let [a, b] = [changes[0], changes[1]];
    assert_eq!((a.from, a.to), (Layout::Uniform, Layout::Sparse));
    assert_eq!((b.from, b.to), (Layout::Sparse, Layout::Dense));
    let (owner, op, _, r) = interval.operations().next().unwrap();
    assert_eq!((owner, op, r.calls), (Some(id), "write_entry", 16));
    assert_eq!((r.layout_changes, r.fused_changes), (2, 0));
    assert_eq!(r.layout_elapsed, a.elapsed + b.elapsed);
    assert!(r.layout_elapsed <= r.elapsed);
    assert_eq!(r.layout_output_bytes, a.output_bytes + b.output_bytes);
    assert_eq!(b.output_bytes, 128);
    let dense = rt.statistics();
    for i in 1..=16 {
        s.write_entry(i, zero)?;
    }
    assert_eq!(s.describe().layout, Layout::Dense);
    let steady = rt.statistics().since(&dense)?;
    assert!(
        steady
            .operations()
            .all(|(_, _, _, r)| r.layout_changes == 0)
    );
    s.fill(one)?;
    assert_eq!(
        rt.statistics().events().last().unwrap().layouts.unwrap().to,
        Layout::Uniform
    );

    let mut t = Tensor::new(
        [Axis::new(16, None, None)?],
        Exceptions(zero, vec![(1, one)]),
    )?;
    (&mut t)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&zero)?
        .finish();
    let fused = rt.statistics().events().last().unwrap().layouts.unwrap();
    assert_eq!((fused.from, fused.to), (Layout::Sparse, Layout::Uniform));
    assert_eq!((fused.count, fused.fused), (1, 1));
    assert!(fused.elapsed.is_zero());
    rt.configure(RuntimeConfig {
        memory_budget: 1,
        ..config
    })?;
    assert_eq!(
        s.write_entry(1, zero).unwrap_err().category,
        Category::Resources
    );
    let failed = rt.statistics();
    let event = failed.events().last().unwrap();
    assert!(event.failure.is_some() && event.layouts.is_none());
    assert_eq!(s.describe().layout, Layout::Uniform);
    Ok(())
}

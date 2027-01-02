//! Retiring a temporary owner preserves every operation in process and interval totals.
use wishbone::runtime::statistics::*;
use wishbone::{Result, prelude::*, runtime::*, storage::Storage};
#[test]
fn only_recent_completed_owners_keep_detail() -> Result<()> {
    let rt = RuntimeConfig::default().log_from(NORMAL).start()?;
    let x = scalar!(Real, I32, 1);
    let mut live = Tensor::new([Axis::new(1, None)], Fill(x))?;
    let live_id = live.describe().storage.id;
    live.read_component(Flat(1))?;
    let old = Storage::new(1, Fill(x))?;
    let old_id = old.describe().id;
    old.read_entry(1)?;
    let before = rt.statistics();
    old.read_entry(1)?;
    drop(old);
    for _ in 0..257 {
        let t = Storage::new(1, Fill(x))?;
        t.read_entry(1)?;
    }
    (&mut live)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&x)?
        .finish();
    live.read_component(Flat(1))?;
    let after = rt.statistics();
    let delta = after.since(&before)?;
    let reads = |s: &Statistics| {
        s.operations()
            .filter(|(_, op, _, _)| matches!(*op, "read_entry" | "read_component"))
            .map(|(_, _, _, r)| r.calls)
            .sum::<u64>()
    };
    assert_eq!(
        (reads(&before), reads(&after), reads(&delta)),
        (2, 261, 259)
    );
    assert_eq!(after.folded(), 2);
    assert_eq!(delta.folded(), 2);
    assert!(before.operations().any(|(id, _, _, _)| id == Some(old_id)));
    assert!(!after.operations().any(|(id, _, _, _)| id == Some(old_id)));
    assert_eq!(
        after
            .operations()
            .filter(|(id, op, _, _)| id.is_some() && matches!(*op, "read_entry" | "read_component"))
            .count(),
        257
    );
    assert!(
        after
            .operations()
            .any(|(id, op, _, r)| id == Some(live_id) && op == "read_component" && r.calls == 2)
    );
    assert!(after.operations().any(|(id, op, _, r)| id == Some(live_id)
        && op == "scalar_multiplication"
        && r.calls == 1));
    // Dropping the live owner may fold another record but adds no operation.
    drop(live);
    let empty = rt.statistics().since(&after)?;
    assert_eq!(empty.folded(), 1);
    assert_eq!(empty.operations().count(), 0);

    // A single retirement can have several rows. Completed owners stay
    // individually queryable until the same 256-owner boundary, including
    // across simultaneous readers holding independent snapshots.
    let mut many = Tensor::new([Axis::new(1, None)], Fill(x))?;
    let id = many.describe().storage.id;
    many.read_component(Flat(1))?;
    (&mut many)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&x)?
        .finish();
    let active = rt.statistics();
    many.read_component(Flat(1))?;
    drop(many);
    let completed = rt.statistics();
    let interval = completed.since(&active)?;
    assert_eq!(
        interval
            .operations()
            .filter(|(o, _, _, _)| *o == Some(id))
            .count(),
        1
    );
    assert_eq!(
        completed
            .operations()
            .filter(|(o, _, _, _)| *o == Some(id))
            .count(),
        2
    );
    for _ in 0..256 {
        let t = Storage::new(1, Fill(x))?;
        t.read_entry(1)?;
    }
    let folded = rt.statistics();
    assert!(!folded.operations().any(|(o, _, _, _)| o == Some(id)));
    let delta = folded.since(&active)?;
    assert_eq!(
        delta
            .operations()
            .filter(|(_, op, _, _)| *op == "read_component")
            .map(|(_, _, _, s)| s.calls)
            .sum::<u64>(),
        1
    );
    assert!(
        !delta
            .operations()
            .any(|(_, op, _, _)| op == "scalar_multiplication")
    );
    assert_eq!(
        completed
            .operations()
            .filter(|(o, _, _, _)| *o == Some(id))
            .count(),
        2
    );
    Ok(())
}

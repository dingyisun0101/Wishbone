//! Advance two particles, with velocity rows in the opposite order from position rows.
//! Run with `cargo run --example particles`.
use wishbone::{Result, prelude::*, runtime::*};

type Field = Family<Vector<Real, F64>>;

fn main() -> Result<()> {
    let runtime = Runtime::setup(RuntimeConfig::default().log_from(NORMAL))?;
    let particles = IndexSet::new(["A", "B"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let ab = Axis::new(
        2,
        Some((&particles, vec![a.clone(), b.clone()])),
        Some("particle"),
    )?;
    let ba = Axis::new(
        2,
        Some((&particles, vec![b.clone(), a.clone()])),
        Some("particle"),
    )?;
    let xyz = Axis::new(3, None, Some("component"))?;

    let mut positions: Field = Family::new(
        ab,
        xyz.clone(),
        Values([
            scalar!(Real, F64, 1.0)?,
            scalar!(Real, F64, 2.0)?,
            scalar!(Real, F64, 3.0)?,
            scalar!(Real, F64, 4.0)?,
            scalar!(Real, F64, 5.0)?,
            scalar!(Real, F64, 6.0)?,
        ]),
    )?;
    let velocities: Field = Family::new(
        ba,
        xyz,
        Values([
            scalar!(Real, F64, 0.0)?,
            scalar!(Real, F64, -2.0)?,
            scalar!(Real, F64, 4.0)?,
            scalar!(Real, F64, 2.0)?,
            scalar!(Real, F64, 0.0)?,
            scalar!(Real, F64, -2.0)?,
        ]),
    )?;
    let dt = scalar!(Real, F64, 0.5)?;

    let start = runtime.statistics();
    let displacement = (&velocities)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&dt)?
        .finish();
    (&mut positions)
        .result_in(SAME_OBJ)
        .componentwise_addition(&displacement, Pairing::ALIGNED)?
        .finish();
    let step = runtime.statistics().since(&start)?;

    let two = scalar!(Real, F64, 2.0)?;
    let four = scalar!(Real, F64, 4.0)?;
    for (index, expected) in [
        (a, [two, two, two]),
        (b, [four, four, scalar!(Real, F64, 8.0)?]),
    ] {
        let position = positions.borrow_member(ByIndex([&index]), Access::READ)?;
        for (i, component) in expected.into_iter().enumerate() {
            assert_eq!(position.read_component(Flat(i + 1))?, component);
        }
    }
    println!("Verified positions A = (2, 2, 2) and B = (4, 4, 8)");
    for (_, operation, dtype, report) in step.operations() {
        println!(
            "{operation} on {} {dtype} entries used {} new payload bytes and {} layout changes",
            report.entries, report.reserved_bytes, report.layout_changes
        );
    }
    Ok(())
}

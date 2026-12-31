//! Budget checks use tiny allocations. Never wait for a caller to release a snapshot.
use wishbone::{
    Category, Result,
    prelude::*,
    runtime::*,
    serialization::*,
    storage::{Exceptions, Layout, Storage},
};
#[test]
fn retained_payloads_and_sparse_work() -> Result<()> {
    let rt = Runtime::setup(RuntimeConfig {
        memory_budget: 64,
        ..Runtime::DEFAULT.log_from(NORMAL)
    })?;
    let x = scalar!(Real, F64, 2.0)?;
    let mut t = Tensor::new([Axis::new(8, None, None)?], Values([x; 8]))?;
    let snap = Dataset::new([("x", &t)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    assert_eq!(rt.memory_usage(), (64, 64));
    assert_eq!(
        t.write_component(Flat(1), scalar!(Real, F64, 1.0)?)
            .unwrap_err()
            .category,
        Category::Resources
    );
    assert_eq!(
        (&mut t)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&x)
            .unwrap_err()
            .category,
        Category::Resources
    );
    assert_eq!(t.read_component(Flat(1))?, x);
    assert_eq!(rt.memory_usage(), (64, 64));
    assert!(Storage::new(1, Values([x])).is_err());
    assert!(
        rt.configure(RuntimeConfig {
            memory_budget: 63,
            ..Runtime::DEFAULT.log_from(NORMAL)
        })
        .is_err()
    );
    drop(snap);
    let rhs = Tensor::new([Axis::new(8, None, None)?], Fill(x))?;
    let start = rt.statistics();
    (&mut t)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&x)?
        .componentwise_subtraction(&rhs, Pairing::ALIGNED)?
        .componentwise_multiplication(&rhs, Pairing::ALIGNED)?
        .finish();
    let period = rt.statistics().since(&start)?;
    assert_eq!(period.operations().count(), 3);
    assert!(
        period
            .operations()
            .all(|(_, _, _, s)| s.reserved_bytes == 0)
    );
    assert_eq!(t.read_component(Flat(8))?, scalar!(Real, F64, 4.0)?);
    assert_eq!(rt.memory_usage(), (64, 64));
    t.write_component(Flat(1), scalar!(Real, F64, 1.0)?)?;
    drop(t);
    assert_eq!(rt.memory_usage().0, 0);
    // Five F64 entries fit exactly twice. A second padded four-lane
    // allocation would exceed the budget even though the actual result fits.
    rt.configure(RuntimeConfig {
        memory_budget: 80,
        ..Runtime::DEFAULT.log_from(NORMAL)
    })?;
    {
        let odd = Tensor::new([Axis::new(5, None, None)?], Values([x; 5]))?;
        let scaled = (&odd)
            .result_in(NEW_OBJ)
            .scalar_multiplication(&x)?
            .finish();
        assert_eq!(rt.memory_usage().0, 80);
        assert_eq!(scaled.read_component(Flat(5))?, scalar!(Real, F64, 4.0)?);
    }
    rt.configure(RuntimeConfig {
        memory_budget: 64,
        ..Runtime::DEFAULT.log_from(NORMAL)
    })?;
    let large = Axis::new(4096, None, None)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let a = Tensor::new([large.clone()], Fill(x))?;
    let b = Tensor::new([large], Exceptions(zero, vec![(4000, x)]))?;
    let wide = (&a).result_in(NEW_OBJ).scalar_multiplication(&x)?.finish();
    assert_eq!(wide.describe().storage.layout, Layout::Uniform);
    let sparse = (&b).result_in(NEW_OBJ).scalar_multiplication(&x)?.finish();
    assert_eq!(sparse.describe().storage.layout, Layout::Sparse);
    assert_eq!(sparse.read_component(Flat(4000))?, scalar!(Real, F64, 4.0)?);
    assert!(rt.memory_usage().0 <= 64);
    let sum = (&b)
        .result_in(NEW_OBJ)
        .componentwise_addition(&b, Pairing::ALIGNED)?
        .finish();
    assert_eq!(sum.describe().storage.layout, Layout::Sparse);
    assert_eq!(sum.read_component(Flat(4000))?, scalar!(Real, F64, 4.0)?);
    assert_eq!(sum.read_component(Flat(3999))?, zero);
    let diff = (&b)
        .result_in(NEW_OBJ)
        .componentwise_subtraction(&b, Pairing::ALIGNED)?
        .finish();
    assert_eq!(diff.describe().storage.layout, Layout::Uniform);
    assert_eq!(rt.memory_usage().0, 64);
    Ok(())
}

//! Physics consumers can use the numerical subjects through one dependency.
use wishbone_physics::{
    discrete as physics_discrete, mechanics,
    prelude::*,
    wishbone::{analysis, discrete},
};
#[test]
fn qualified_conventions() -> wishbone_physics::wishbone::Result<()> {
    let _ = analysis::Variance::Sample;
    let _ = random::Variance(scalar!(Real, F64, 1.0));
    let _ = discrete::Boundary::PERIODIC;
    let _ = mechanics::Boundary::<F64>::Open;
    let _ = physics_discrete::Reduction::Sum;
    let _: Option<physics_discrete::Categorical> = None;
    let _: Option<Reduction> = None;
    let _: Option<Quantity<F64>> = None;
    initialize();
    assert_eq!(parallel::map([3, 2], Ok)?, [3, 2]);
    Ok(())
}

#[test]
fn failed_sweep_restores_repeated_sites_on_unwind() -> wishbone_physics::wishbone::Result<()> {
    use physics_discrete::{Categorical, Change};
    use wishbone_physics::wishbone::statistics::Assignments;
    // This test target shares a process. The application starts the runtime exactly once.
    initialize();
    let labels = IndexSet::new(["a", "b", "c"])?;
    let axis = Axis::new(&labels, None);
    let family = Family::<Index, 1>::new(
        Axis::new(1, None),
        [],
        Assignments(&axis, Values([labels.index("a")?])),
    )?;
    let mut state = Categorical::new(family, 7)?;
    let mut changes = [labels.index("b")?, labels.index("c")?].into_iter();
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (&mut state)
            .result_in(SAME_OBJ)
            .sweep(|_, step| {
                assert_eq!(step, 7);
                let label = changes.next().expect("stop after two changes");
                Ok(Some(Change::Assign { site: 1, label }))
            })
            .unwrap()
            .finish();
    }));
    assert!(failure.is_err());
    assert_eq!(state.clock(), (7, 0));
    assert_eq!(
        state.population().assignments().borrow_member(Flat(1))?,
        &labels.index("a")?
    );
    assert_eq!(
        state
            .population()
            .borrow_histogram()
            .read_component(Canonical([1]))?,
        scalar!(Real, U64, 1)
    );
    Ok(())
}
fn initialize() {
    static START: std::sync::Once = std::sync::Once::new();
    START.call_once(|| {
        Runtime::DEFAULT.start().unwrap();
    });
}

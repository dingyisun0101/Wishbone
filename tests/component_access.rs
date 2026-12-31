//! Typed component access follows visible axes and preserves the identity of the owner.
use wishbone::{Reason, Result, indexing::mapping::Mapped, prelude::*, runtime::*};

#[test]
fn addresses_borrows_and_independent_slices() -> Result<()> {
    let rt = Runtime::DEFAULT.log_from(NORMAL).collect(TRACE).start()?;
    // Integer labels need not be positions. A displacement can overflow,
    // hit the wrong member, or hit the same key in an unrelated set.
    for keys in [[-3_i64, -2, -1], [0, 2, 1], [i64::MIN, 1, i64::MAX]] {
        let labels = IndexSet::new(keys)?;
        let axis = Axis::new(3, Some((&labels, labels.members().to_vec())), None)?;
        let values = [
            scalar!(Real, I32, 1)?,
            scalar!(Real, I32, 2)?,
            scalar!(Real, I32, 3)?,
        ];
        let data = Tensor::new([axis], Values(values))?;
        for (id, expected) in labels.members().iter().zip(values) {
            assert_eq!(data.read_component(ByIndex([id]))?, expected);
        }
        let foreign = IndexSet::new(keys)?;
        assert!(
            data.read_component(ByIndex([&foreign.members()[1]]))
                .is_err()
        );
    }
    let ids = IndexSet::new(["A", "B", "C"])?;
    let (a, b, c) = (ids.index("A")?, ids.index("B")?, ids.index("C")?);
    let other = IndexSet::new(["B"])?.index("B")?;
    let particles = Axis::new(
        2,
        Some((&ids, vec![b.clone(), a.clone()])),
        Some("particle"),
    )?;
    let components = Axis::new(2, None, Some("component"))?;
    let zero = scalar!(Complex, F64, 0.0, 0.0)?;
    let v = scalar!(Complex, F64, 2.0, -3.0)?;
    let mut x: Family<Vector<Complex, F64>> =
        Family::new(particles.clone(), components.clone(), Fill(zero))?;
    let id = x.describe().storage.id;
    let target = ByAxis([Identity(&b), Position(2)]);
    let start = rt.statistics();
    x.write_component(target, v)?;
    assert_eq!(x.read_component(target)?, v);
    assert_eq!(x.read_component(Canonical([1, 2]))?, v);
    assert_eq!(x.read_component(Flat(2))?, v);
    for invalid in [&c, &other] {
        let e = x
            .write_component(ByAxis([Identity(invalid), Position(2)]), zero)
            .unwrap_err();
        assert_eq!(
            (e.operation, e.reason),
            ("write_component", Reason::Missing)
        );
    }
    let e = x
        .read_component(ByAxis([Identity(&b), Position(0)]))
        .unwrap_err();
    assert_eq!(
        (e.operation, e.reason),
        ("read_component", Reason::OutOfRange)
    );
    assert_eq!(x.read_component(target)?, v);
    let interval = rt.statistics().since(&start)?;
    assert!(interval.events().all(|event| event.object == Some(id)));
    assert_eq!(
        interval
            .events()
            .filter(|event| event.failure.is_some())
            .count(),
        3
    );
    let mut member = (&mut x).borrow_member(ByIndex([&b]), Access::WRITE)?;
    assert_eq!(member.read_component(Canonical([2]))?, v);
    member.write_component(Flat(1), v)?;
    assert_eq!(x.read_component(Canonical([1, 1]))?, v);
    let sample = x.borrow_member(ByAxis([Identity(&b)]), Access::READ)?;
    assert_eq!(sample.read_component(ByAxis([Position(2)]))?, v);
    let mut matrix = Matrix::new(
        particles.clone(),
        particles.clone(),
        Values([v, zero, zero, v]),
        Property::DIAGONAL,
    )?;
    let map = matrix.as_tensor().indexer([2, 1])?;
    matrix.write_component(Mapped(&map, [&a, &b]), v)?;
    assert_eq!(matrix.read_component(ByIndex([&b, &a]))?, v);
    assert_eq!(matrix.describe().properties, Property::GENERAL);
    let mut t = Tensor::new([particles, components], Values([zero, v, v, zero]))?;
    let selection = Selection([
        AxisSelection::members([Identity(&a), Identity(&b)]),
        AxisSelection::ALL,
    ]);
    let copy: Tensor<_, _, 2> = (&t)
        .result_in(NEW_OBJ)
        .extract_slice(selection.clone())?
        .finish();
    let mut view: ViewMut<_, _, 2> = (&mut t).borrow_slice(selection.clone(), Access::WRITE)?;
    assert_eq!(view.read_component(Canonical([2, 2]))?, v);
    view.write_component(target, zero)?;
    assert_eq!(t.read_component(Flat(2))?, zero);
    assert_eq!(copy.read_component(target)?, v);
    let bad = Selection([AxisSelection::fix(0), AxisSelection::ALL]);
    assert_eq!(
        t.borrow_slice::<View<_, _, 1>>(bad.clone(), Access::READ)
            .unwrap_err()
            .operation,
        "borrow_slice"
    );
    assert_eq!(
        t.write_slice(bad.clone(), &v, Conflict::REJECT)
            .unwrap_err()
            .operation,
        "write_slice"
    );
    assert_eq!(
        (&t).result_in(NEW_OBJ)
            .extract_slice::<Tensor<_, _, 1>>(bad)
            .unwrap_err()
            .operation,
        "extract_slice"
    );
    Ok(())
}

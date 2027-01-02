//! Index both orientations without changing numerical storage or retaining
//! auxiliary memory after a mutation or under pressure.
use wishbone::{Result, prelude::*, runtime::*, storage::Exceptions};

#[test]
fn sparse_index_obeys_budget_and_owner_lifetime() -> Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(4);
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(workers))
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    let initial = rt.statistics().config();
    let n = 8195;
    let axis = Axis::new(n, None);
    let zero = scalar!(Real, F64, 0.0);
    let one = scalar!(Real, F64, 1.0);
    let two = scalar!(Real, F64, 2.0);
    let three = scalar!(Real, F64, 3.0);
    let mut terms = Vec::with_capacity(n + 1);
    // Empty last row. The transpose has distinct empty and multi-term rows.
    for i in 0..n - 1 {
        terms.push((i * n + i + 1, one));
    }
    terms.push((2, two));
    terms.push((n, three));
    let mut matrix = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(zero, terms),
        Property::GENERAL,
    )?;
    let v = Vector::new(axis, Values(vec![one; n]))?;
    let live = rt.memory_usage().0;
    let check = |m: &Matrix<Real, F64>, edited: bool| -> Result<()> {
        let first = if edited {
            scalar!(Real, F64, 5.0)
        } else {
            scalar!(Real, F64, 6.0)
        };
        let a = m
            .result_in(NEW_OBJ)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(a.read_component(Flat(1))?, first);
        assert_eq!(a.read_component(Flat(n))?, zero);
        drop(a);
        let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
        let b = (&t)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(b.read_component(Flat(1))?, if edited { zero } else { one });
        assert_eq!(b.read_component(Flat(2))?, three);
        assert_eq!(b.read_component(Flat(n))?, three);
        Ok(())
    };
    check(&matrix, false)?;
    let retained = rt.memory_usage().0;
    assert!(retained > live);
    check(&matrix, false)?;
    assert_eq!(rt.memory_usage().0, retained);
    rt.configure(initial.limit(RAM, bytes(live + n * 8)))?;
    assert_eq!(rt.memory_usage().0, live);
    check(&matrix, false)?;
    assert_eq!(rt.memory_usage().0, live);
    rt.configure(initial)?;
    check(&matrix, false)?;
    assert_eq!(rt.memory_usage().0, retained);
    matrix.write_component(Flat(1), zero)?;
    assert_eq!(rt.memory_usage().0, live);
    check(&matrix, true)?;
    drop(matrix);
    drop(v);
    assert_eq!(rt.memory_usage().0, 0);

    // Smaller operators only acquire a row plan after repeated use.
    let n = 512;
    let axis = Axis::new(n, None);
    let terms = (0..n)
        .flat_map(|i| (1..=8).map(move |j| (i * n + j, one)))
        .collect();
    let mut small = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(zero, terms),
        Property::GENERAL,
    )?;
    let rhs = Vector::new(axis, Values(vec![one; n]))?;
    let initial = rt.memory_usage().0;
    for i in 0..24 {
        let y = (&small)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&rhs, Pairing::ALIGNED)?
            .finish();
        assert_eq!(y.read_component(Flat(n))?, scalar!(Real, F64, 8.));
        drop(y);
        if i == 0 {
            assert_eq!(rt.memory_usage().0, initial);
        }
    }
    assert!(rt.memory_usage().0 > initial);
    small.write_component(Flat(1), two)?;
    assert_eq!(rt.memory_usage().0, initial);
    let y = (&small)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&rhs, Pairing::ALIGNED)?
        .finish();
    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, F64, 9.));
    drop(y);
    assert_eq!(rt.memory_usage().0, initial);
    Ok(())
}

//! Nonzero coordinates can jump across many empty rows or output blocks.
use wishbone::prelude::*;
#[test]
fn sparse_gaps_and_complex_transpose() -> Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(4);
    let rt = Runtime::DEFAULT
        .execute_on(CPU)
        .limit(CPU, threads(workers))
        .collect(TRACE)
        .bitwise(true)
        .start()?;
    let n = 65_539;
    let r = Axis::new(n, None, None)?;
    let c = Axis::new(3, None, None)?;
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let a = scalar!(Complex, F64, 1.0, 0.0)?;
    let b = scalar!(Complex, F64, 2.0, 1.0)?;
    let entries = [
        (1, b),
        (2, i),
        (3, a),
        (4096 * 3, i),
        (4096 * 3 + 1, a),
        ((n - 1) * 3 + 2, b),
        (n * 3, a),
    ];
    let m = Matrix::new(
        r.clone(),
        c.clone(),
        Exceptions(z, entries.to_vec()),
        Property::GENERAL,
    )?;
    let x = Vector::new(c, Values([a, i, b]))?;
    let y = (&m).result_in(NEW_OBJ).multiply(&x, ALIGNED)?.finish();
    let event = rt.statistics().events().last().unwrap().clone();
    assert_eq!(event.parallel, workers > 1);
    assert_eq!(y.read(Address::flat(1))?, scalar!(Complex, F64, 3.0, 2.0)?);
    assert_eq!(
        y.read(Address::flat(4096))?,
        scalar!(Complex, F64, -1.0, 2.0)?
    );
    assert_eq!(y.read(Address::flat(4097))?, a);
    assert_eq!(y.read(Address::flat(n - 1))?, z);
    assert_eq!(y.read(Address::flat(n))?, scalar!(Complex, F64, 1.0, 3.0)?);
    let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let ones = Vector::new(r, Values(vec![a; n]))?;
    let v = (&t).result_in(NEW_OBJ).multiply(&ones, ALIGNED)?.finish();
    assert_eq!(v.read(Address::flat(1))?, scalar!(Complex, F64, 3.0, 1.0)?);
    assert_eq!(v.read(Address::flat(2))?, scalar!(Complex, F64, 2.0, 2.0)?);
    assert_eq!(v.read(Address::flat(3))?, b);
    Ok(())
}

//! Nonzero coordinates can jump across many empty rows or output blocks.
use wishbone::{Reason, Result, prelude::*, runtime::*, storage::Exceptions};
#[test]
fn sparse_gaps_and_complex_transpose() -> Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(4);
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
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
    let y = (&m)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&x, Pairing::ALIGNED)?
        .finish();
    let event = rt.statistics().events().last().unwrap().clone();
    assert_eq!(event.parallel, workers > 1);
    assert_eq!(y.read_component(Flat(1))?, scalar!(Complex, F64, 3.0, 2.0)?);
    assert_eq!(
        y.read_component(Flat(4096))?,
        scalar!(Complex, F64, -1.0, 2.0)?
    );
    assert_eq!(y.read_component(Flat(4097))?, a);
    assert_eq!(y.read_component(Flat(n - 1))?, z);
    assert_eq!(y.read_component(Flat(n))?, scalar!(Complex, F64, 1.0, 3.0)?);
    let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let ones = Vector::new(r, Values(vec![a; n]))?;
    let v = (&t)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&ones, Pairing::ALIGNED)?
        .finish();
    assert_eq!(v.read_component(Flat(1))?, scalar!(Complex, F64, 3.0, 1.0)?);
    assert_eq!(v.read_component(Flat(2))?, scalar!(Complex, F64, 2.0, 2.0)?);
    assert_eq!(v.read_component(Flat(3))?, b);
    check_empty_operator()?;
    check_implicit_zero()
}

fn check_empty_operator() -> Result<()> {
    let n = 100_000;
    let axis = Axis::new(n, None, None)?;
    let zero = scalar!(Real, I32, 0)?;
    let one = scalar!(Real, I32, 1)?;
    let mut matrix = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(zero, vec![(n * n, one)]),
        Property::GENERAL,
    )?;
    let x = Vector::new(axis.clone(), Fill(one))?;
    matrix.write_component(Flat(n * n), zero)?;
    let empty = Matrix::new(axis.clone(), axis, Fill(zero), Property::GENERAL)?;
    for op in [&matrix, &empty] {
        let y = op
            .result_in(NEW_OBJ)
            .matrix_multiplication(&x, Pairing::ALIGNED)?
            .finish();
        assert_eq!(y.read_component(Flat(n))?, zero);
    }
    Ok(())
}

// A zero which is absent from storage still contributes 0 * infinity.
// Mutations must invalidate finite and nonfinite results alike.
fn check_implicit_zero() -> Result<()> {
    let row = Axis::new(1, None, None)?;
    let pair = Axis::new(2, None, None)?;
    let z = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let infinity = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let m = Matrix::new(
        row.clone(),
        pair.clone(),
        Exceptions(z, vec![(1, one)]),
        Property::GENERAL,
    )?;
    let mut vector = Vector::new(pair, Values([one, one]))?;
    for second in [one, infinity, one] {
        vector.write_component(Flat(2), second)?;
        for _ in 0..2 {
            let result = (&m)
                .result_in(NEW_OBJ)
                .matrix_multiplication(&vector, Pairing::ALIGNED);
            if second == infinity {
                let e = result.unwrap_err();
                assert_eq!(e.reason, Reason::UndefinedProduct);
                assert_eq!(e.coordinate, [1, 2]);
            } else {
                assert_eq!(result?.finish().read_component(Flat(1))?, one);
            }
        }
    }
    let data = Tensor::new([Axis::new(3, None, None)?], Values([one, one, infinity]))?;
    for start in [1, 2, 1] {
        let window: View<_, _, 1> = data.borrow_slice(
            Selection([AxisSelection::range(start, start + 1, 1)]),
            Access::READ,
        )?;
        let part = Vector::borrow(window, [Role::COMPONENT])?;
        let result = (&m)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&part, Pairing::ALIGNED);
        if start == 2 {
            assert_eq!(result.unwrap_err().reason, Reason::UndefinedProduct);
        } else {
            assert_eq!(result?.finish().read_component(Flat(1))?, one);
        }
    }
    let view: View<_, _, 1> = data.borrow_slice(Selection([AxisSelection::ALL]), Access::READ)?;
    let whole = Vector::borrow(view, [Role::COMPONENT])?;
    let wide = Matrix::new(
        row,
        Axis::new(3, None, None)?,
        Exceptions(z, vec![(1, one)]),
        Property::GENERAL,
    )?;
    let e = (&wide)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&whole, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(e.reason, Reason::UndefinedProduct);
    assert_eq!(e.coordinate, [1, 3]);
    Ok(())
}

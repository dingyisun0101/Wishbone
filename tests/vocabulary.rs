//! Mathematical operations keep their public names in results, errors and traces.
use wishbone::{Reason, Result, prelude::*, runtime::*};

#[test]
fn arithmetic_distinguishes_scalar_componentwise_and_matrix_operations() -> Result<()> {
    let runtime = Runtime::DEFAULT.log_from(NORMAL).collect(TRACE).start()?;
    let one = scalar!(Real, I8, 1)?;
    let two = scalar!(Real, I8, 2)?;
    let four = scalar!(Real, I8, 4)?;
    let axis = Axis::new(2, None, None)?;
    let a = Matrix::new(
        axis.clone(),
        axis,
        Values([one, two, two, one]),
        Property::GENERAL,
    )?;
    let before = runtime.statistics();
    let k = (&one)
        .result_in(NEW_OBJ)
        .scalar_addition(&one)?
        .scalar_multiplication(&two)?
        .scalar_subtraction(&two)?
        .scalar_division(&two)?
        .finish();
    assert_eq!(k, one);

    let b = (&a)
        .result_in(NEW_OBJ)
        .componentwise_addition(&a, Pairing::ALIGNED)?
        .componentwise_subtraction(&a, Pairing::ALIGNED)?
        .componentwise_multiplication(&a, Pairing::ALIGNED)?
        .finish();
    let c = (&b)
        .result_in(NEW_OBJ)
        .componentwise_division(&a, Pairing::ALIGNED)?
        .scalar_multiplication(&two)?
        .scalar_division(&two)?
        .matrix_multiplication(&a, Pairing::ALIGNED)?
        .finish();

    let names = runtime
        .statistics()
        .since(&before)?
        .events()
        .map(|event| event.operation)
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        [
            "scalar_addition",
            "scalar_multiplication",
            "scalar_subtraction",
            "scalar_division",
            "componentwise_addition",
            "componentwise_subtraction",
            "componentwise_multiplication",
            "componentwise_division",
            "scalar_multiplication",
            "scalar_division",
            "matrix_multiplication",
        ]
    );

    assert_eq!(b.read_component(Flat(2))?, four);
    assert_eq!(c.read_component(Flat(1))?, scalar!(Real, I8, 5)?);
    assert_eq!(a.read_component(Flat(1))?, one);

    let mut x = Tensor::new(
        [Axis::new(2, None, None)?],
        Values([one, scalar!(Real, I8, 127)?]),
    )?;
    let increment = Tensor::new([Axis::new(2, None, None)?], Fill(one))?;
    let err = (&mut x)
        .result_in(SAME_OBJ)
        .componentwise_addition(&increment, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(err.operation, "componentwise_addition");
    assert_eq!(err.reason, Reason::Overflow);
    assert_eq!(
        runtime.statistics().events().last().unwrap().operation,
        err.operation
    );
    assert_eq!(x.read_component(Flat(1))?, one);
    Ok(())
}

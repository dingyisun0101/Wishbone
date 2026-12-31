//! Compressed representations and refusal of partial updates.
use wishbone::{
    Reason, Result,
    prelude::*,
    runtime::*,
    storage::{Exceptions, Layout, Storage},
};
#[test]
fn storage_and_tensor_errors() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let zero = scalar!(Real, I8, 0)?;
    let two = scalar!(Real, I8, 2)?;
    let mut x = Storage::new(1024, Fill(zero))?;
    assert_eq!(x.describe().layout, Layout::Uniform);
    x.write_entry(10, two)?;
    assert_eq!(x.describe().layout, Layout::Sparse);
    let y = (&x).result_in(NEW_OBJ).copy()?.finish();
    x.write_entry(10, zero)?;
    assert_eq!(y.read_entry(10)?, two);
    assert_eq!(x.read_entry(10)?, zero);
    assert!(x.read_entry(0).is_err());
    assert!(Storage::new(2, Exceptions(zero, vec![(2, two), (2, two)])).is_err());
    let mut values = Tensor::new(
        [Axis::new(3, None, None)?],
        Values([
            scalar!(Real, I8, 120)?,
            scalar!(Real, I8, 20)?,
            scalar!(Real, I8, -20)?,
        ]),
    )?;
    let error = (&values)
        .result_in(NEW_OBJ)
        .reduce::<Scalar<Real, I8>>(Reduction::SUM, [1])
        .unwrap_err();
    assert_eq!(error.reason, Reason::Overflow);
    assert_eq!(error.coordinate, [2]);
    let wide: Scalar<Real, I64> = (&values)
        .result_in(NEW_OBJ)
        .convert(I64)?
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(wide, scalar!(Real, I64, 120)?);
    let id = values.describe().storage.id;
    let e = (&mut values)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&two)
        .unwrap_err();
    assert_eq!(
        (e.operation, e.coordinate),
        ("scalar_multiplication", vec![1])
    );
    let failed = values.result_in(SAME_OBJ).convert(U8).unwrap_err();
    assert_eq!(failed.error.coordinate, [3]);
    assert_eq!(
        failed.input.read_component(Flat(3))?,
        scalar!(Real, I8, -20)?
    );
    let converted = failed.input.result_in(SAME_OBJ).convert(F32)?.finish();
    assert_eq!(converted.describe().storage.id, id);
    assert_eq!(
        converted.read_component(Flat(1))?,
        scalar!(Real, F32, 120.0)?
    );
    Ok(())
}

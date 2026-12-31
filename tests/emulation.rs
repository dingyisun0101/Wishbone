//! Per-method rounding, special values and reporting of actual software kernels.
use wishbone::{Result, prelude::*, runtime::*};
#[test]
fn short_component_arithmetic() -> Result<()> {
    let rt = Runtime::setup(RuntimeConfig {
        collection: Collection::TRACE,
        ..Runtime::DEFAULT.log_from(NORMAL)
    })?;
    let one = scalar!(Real,F16,bits 0x3c00)?;
    let half_ulp = scalar!(Real,F16,bits 0x1000)?;
    let before = rt.statistics();
    let sum = (&one)
        .result_in(NEW_OBJ)
        .scalar_addition(&half_ulp)?
        .scalar_addition(&half_ulp)?
        .finish();
    assert_eq!(sum, one);
    let period = rt.statistics().since(&before)?;
    assert_eq!(period.operations().next().unwrap().3.emulated, 2);
    assert!(
        period
            .events()
            .all(|event| event.emulated && event.dtype == "F16")
    );
    let max = scalar!(Real,F16,bits 0x7bff)?;
    let two = scalar!(Real,F16,bits 0x4000)?;
    let inf = (&max)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(inf, scalar!(Real,F16,bits 0x7c00)?);
    let smallest = scalar!(Real,F16,bits 1)?;
    assert_eq!(
        (&smallest)
            .result_in(NEW_OBJ)
            .scalar_division(&two)?
            .finish(),
        scalar!(Real,F16,bits 0)?
    );
    let bf = scalar!(Real,BF16,bits 0x3f80)?;
    assert_eq!(
        (&bf).result_in(NEW_OBJ).scalar_addition(&bf)?.finish(),
        scalar!(Real,BF16,bits 0x4000)?
    );
    let eight = scalar!(Real,F8E5M2,bits 0x3c)?;
    assert_eq!(
        (&eight)
            .result_in(NEW_OBJ)
            .scalar_addition(&eight)?
            .finish(),
        scalar!(Real,F8E5M2,bits 0x40)?
    );
    let negzero = scalar!(Real,F16,bits 0x8000)?;
    assert_eq!(negzero, scalar!(Real,F16,bits 0)?);
    let nan = scalar!(Real,F16,bits 0x7e01)?;
    assert_ne!(nan, nan);
    let values = Tensor::new([Axis::new(2, None, None)?], Values([two, one]))?;
    let min: Scalar<Real, F16> = (&values)
        .result_in(NEW_OBJ)
        .reduce(Reduction::MINIMUM, [1])?
        .finish();
    assert_eq!(min, one);
    assert!(!rt.statistics().events().last().unwrap().emulated);
    Ok(())
}

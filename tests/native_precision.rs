use wishbone::{Reason, Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn explicit_changes_match_scalar_bits_and_preserve_the_first_failure() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .collect(TRACE)
        .start()?;
    let cases = [
        scalar!(Real, F64, 16777217.0)?,
        scalar!(Real, F64, -0.0)?,
        scalar!(Real,F64,bits 0x47efffffe0000000)?, // largest F32
        scalar!(Real,F64,bits 0x3690000000000000)?, // halfway to the smallest subnormal
        scalar!(Real,F64,bits 0xb690000000000001)?,
        scalar!(Real,F64,bits 0x7ff0000000000000)?,
        scalar!(Real,F64,bits 0xfff0000000000001)?,
        scalar!(Real,F64,bits 0x7ff9000000000001)?,
        scalar!(Real, F64, 0.1)?,
    ];
    let n = 83;
    let x = Tensor::new(
        [Axis::new(n, None, None)?],
        Values(cases.iter().copied().cycle().take(n).collect::<Vec<_>>()),
    )?;
    let out = (&x).result_in(NEW_OBJ).convert(F32)?.finish();
    assert!(rt.statistics().events().last().unwrap().simd);
    let restored = (&out).result_in(NEW_OBJ).convert(F64)?.finish();
    assert!(rt.statistics().events().last().unwrap().simd);
    for i in 0..n {
        let y = (&cases[i % cases.len()])
            .result_in(NEW_OBJ)
            .convert(F32)?
            .finish();
        let z = (&y).result_in(NEW_OBJ).convert(F64)?.finish();
        assert_eq!(y.as_bytes(), out.read_component(Flat(i + 1))?.as_bytes());
        assert_eq!(
            z.as_bytes(),
            restored.read_component(Flat(i + 1))?.as_bytes()
        );
    }
    let small = scalar!(Complex, F64, 0.1, -0.0)?;
    let high = scalar!(Complex,F64,bits 0x3ff0000000000000,0x47efffffe0000001)?;
    let mut data = vec![small; 257 * 257];
    for i in [2, 32769, 65536, 257 * 257 - 1] {
        data[i] = high;
    }
    let axis = Axis::new(257, None, None)?;
    let input = Tensor::new([axis.clone(), axis], Values(data))?;
    let id = input.describe().storage.id;
    let failed = input.result_in(SAME_OBJ).convert(F32).unwrap_err();
    assert_eq!(failed.error.reason, Reason::OutOfRange);
    assert_eq!(failed.error.coordinate, [1, 3]);
    let mut input = failed.input;
    assert_eq!(input.describe().storage.id, id);
    for i in [2, 32769, 65536, 257 * 257 - 1] {
        assert_eq!(input.read_component(Flat(i + 1))?, high);
        input.write_component(Flat(i + 1), small)?;
    }
    let converted = input.result_in(SAME_OBJ).convert(F32).unwrap().finish();
    assert_eq!(converted.describe().storage.id, id);
    let scalar = (&small).result_in(NEW_OBJ).convert(F32)?.finish();
    for i in [1, 8, 257 * 257] {
        assert_eq!(
            converted.read_component(Flat(i))?.as_bytes(),
            scalar.as_bytes()
        );
    }
    Ok(())
}

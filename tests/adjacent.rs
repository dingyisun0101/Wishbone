//! Exercise large simultaneous updates in caller-selected Rayon pools.
use wishbone::{
    Result, discrete::Boundary, prelude::*, runtime::*, serialization::*, types::DType,
};

fn data(x: &dyn Capture) -> Result<Vec<u8>> {
    Ok(Dataset::new([("t", x)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?
        .parts()
        .regions["t"]
        .bytes()
        .to_vec())
}

fn check<T: DType>(
    rt: &wishbone::runtime::RuntimeOwner,
    n: usize,
    entries: [Scalar<Real, T>; 7],
    k: Scalar<Real, T>,
    h: Scalar<Real, T>,
) -> Result<()> {
    let policy = rt.statistics().config();
    let mut x = Tensor::new(
        [Axis::new(n, None)],
        Values(entries.into_iter().cycle().take(n).collect::<Vec<_>>()),
    )?;
    let id = x.describe().storage.id;
    let kernel = Tensor::new([Axis::new(3, None)], Values([k, entries[3], h]))?;

    // NEW_OBJ evaluates into independent storage. An in-place update must
    // preserve every component bit, including signed zeros at the boundary.
    let reference = (&x)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PRESERVE], |v| {
            v.offset([1])
                .scalar_addition(v.offset([-1]))
                .scalar_multiplication(&k)
        })?
        .finish();
    (&mut x)
        .result_in(SAME_OBJ)
        .stencil([Boundary::PRESERVE], |v| {
            v.offset([1])
                .scalar_addition(v.offset([-1]))
                .scalar_multiplication(&k)
        })?
        .finish();
    assert_eq!(data(&x)?, data(&reference)?);
    drop(reference);
    let expected = (&x)
        .result_in(NEW_OBJ)
        .convolution(&kernel, [(1, Boundary::PRESERVE)])?
        .finish();
    let want = data(&expected)?;
    drop(expected);

    // Leave only the two live allocations and no room for another field.
    let limit = x.describe().storage.bytes + kernel.describe().storage.bytes;
    rt.configure(RuntimeConfig {
        memory_budget: limit,
        ..policy
    })?;
    (&mut x)
        .result_in(SAME_OBJ)
        .convolution(&kernel, [(1, Boundary::PRESERVE)])?
        .finish();
    rt.configure(policy)?;
    assert_eq!(x.describe().storage.id, id);
    assert_eq!(data(&x)?, want);

    // Retaining a snapshot disallows writing into its allocation.
    let snap = Dataset::new([("t", &x)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    (&mut x)
        .result_in(SAME_OBJ)
        .convolution(&kernel, [(1, Boundary::PRESERVE)])?
        .finish();
    assert_eq!(snap.parts().regions["t"].bytes(), want);
    assert_ne!(data(&x)?, want);
    Ok(())
}

#[test]
fn centered_updates_are_simultaneous() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .bitwise(true)
        .start()?;
    macro_rules! exercise {
        ($t:ident, $n:expr) => {
            check(rt, $n, [
                scalar!(Real, $t, -0.0), scalar!(Real, $t, 0.3125),
                scalar!(Real, $t, -13.75), scalar!(Real, $t, 0.0),
                scalar!(Real, $t, bits 1), scalar!(Real, $t, 0.1),
                scalar!(Real, $t, 1.75),
            ], scalar!(Real, $t, -0.375), scalar!(Real, $t, 0.8125))?
        };
    }
    exercise!(F64, 655_373);
    exercise!(F32, 1_310_731);
    Ok(())
}

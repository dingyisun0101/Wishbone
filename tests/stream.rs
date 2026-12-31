//! Check the same field through independent public paths at packet and worker boundaries.
use wishbone::{Category, Result, discrete::*, prelude::*, runtime::*, serialization::*};

fn bytes(x: &dyn Capture) -> Result<Vec<u8>> {
    Ok(Dataset::new([("x", x)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?
        .parts()
        .regions["x"]
        .bytes()
        .to_vec())
}

#[test]
fn contiguous_results_survive_reuse_and_overlap() -> Result<()> {
    let threads_available = std::thread::available_parallelism().unwrap().get().min(12);
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(threads_available))
        .execute_on(CPU)
        .collect(TRACE)
        .bitwise(true)
        .start()?;

    macro_rules! check {
        ($ty:ident, $n:expr) => {{
            let n = $n;
            let values = [
                scalar!(Real, $ty, 5.25)?,
                scalar!(Real, $ty, -0.0)?,
                scalar!(Real, $ty, 0.0)?,
                scalar!(Real, $ty, bits 1)?,
                scalar!(Real, $ty, -2.75)?,
            ];
            let v = values.into_iter().cycle().take(n).collect::<Vec<_>>();
            let mut x = Tensor::new([Axis::new(n, None, None)?], Values(v))?;
            let mut expected = (&x).result_in(NEW_OBJ).copy()?.finish();
            let k = scalar!(Real, $ty, -0.375)?;
            let range = |start| Selection([AxisSelection::range(start, start + n - 3, 1)]);
            for _ in 0..5 {
                let a: View<_, _, 1> = (&x).borrow_slice(range(1), Access::READ)?;
                let b: View<_, _, 1> = (&x).borrow_slice(range(3), Access::READ)?;
                let out = (&a)
                    .result_in(NEW_OBJ)
                    .componentwise_addition(&b, Pairing::ALIGNED)?
                    .scalar_multiplication(&k)?
                    .finish();
                let snapshot = Dataset::new([("out", &out)], Metadata::new())?
                    .serialize(Purpose::CHECKPOINT)?;
                x.write_slice(range(2), &out, Conflict::REJECT)?;
                drop(out);
                (&mut expected)
                    .result_in(SAME_OBJ)
                    .stencil([Boundary::PRESERVE], |x| {
                        x.offset([-1]).scalar_addition(x.offset([1])).scalar_multiplication(&k)
                    })?
                    .finish();
                assert_eq!(bytes(&x)?, bytes(&expected)?);
                let a: View<_, _, 1> = (&x).borrow_slice(range(1), Access::READ)?;
                let b: View<_, _, 1> = (&x).borrow_slice(range(3), Access::READ)?;
                let actual = (&a).result_in(NEW_OBJ).componentwise_subtraction(&b, Pairing::ALIGNED)?.finish();
                let left = (&a).result_in(NEW_OBJ).copy()?.finish();
                let right = (&b).result_in(NEW_OBJ).copy()?.finish();
                let want = (&left).result_in(NEW_OBJ).componentwise_subtraction(&right, Pairing::ALIGNED)?.finish();
                assert_eq!(bytes(&actual)?,bytes(&want)?);
                assert_eq!(snapshot.verify(Roots::ALL)?.objects, 1);
            }
        }};
    }
    check!(F32, 4_099);
    check!(F32, 65_541);
    check!(F64, 32_771);
    check!(F64, 131_075);
    check!(F64, 655_373);
    let history = rt.statistics();
    assert!(history.events().all(|e| e.workers <= threads_available));
    if threads_available > 1 {
        for operation in [
            "componentwise_addition",
            "scalar_multiplication",
            "write_slice",
            "stencil",
        ] {
            assert!(
                history
                    .operations()
                    .any(|(_, name, _, stats)| name == operation && stats.parallel > 0)
            );
        }
    }
    // Dropping every logical owner leaves only reclaimable spares.
    let config = history.config();
    rt.configure(RuntimeConfig {
        memory_budget: 64,
        ..config
    })?;
    assert_eq!(rt.memory_usage().0, 0);
    let small = scalar!(Real, F64, 1.0)?;
    let error = Tensor::new([Axis::new(9, None, None)?], Values([small; 9])).unwrap_err();
    assert_eq!(error.category, Category::Resources);
    Ok(())
}

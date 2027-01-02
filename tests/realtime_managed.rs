//! One managed process, with separate grants to check ownership and admission.
#![cfg(feature = "realtime")]
use wishbone::{Category, Result, prelude::*, realtime::*, runtime::*};

#[test]
fn plans_are_bound_to_their_grant_and_release_memory() -> Result<()> {
    let host = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(2))
        .start_managed()?;
    let request = Runtime::DEFAULT.limit(CPU, threads(1)).limit(RAM, mib(1));
    let a = host.grant(request, ())?;
    let b = host.grant(request, ())?;
    let one = scalar!(Real, F32, 1.);
    let mut field = a.run(|| Tensor::new([Axis::new(4, None)], Fill(one)))?;
    let builder = a.run(|| (&field).result_in(NEW_OBJ).prepare_realtime())?;
    b.run(|| {
        assert_eq!(
            builder
                .map(|_| panic!("wrong grant invoked the builder"))
                .err()
                .unwrap()
                .category,
            Category::Configuration
        );
        Ok(())
    })?;
    assert_eq!(a.memory_usage().0, 0);
    let mut step = a.run(|| {
        (&mut field)
            .result_in(SAME_OBJ)
            .prepare_realtime()?
            .map(|x| x.scalar_addition(&one))
    })?;
    assert!(a.memory_usage().0 > 2 * 4 * size_of::<Scalar<Real, F32>>());
    assert_eq!(step.execute(), Err(StepError::WrongScope));
    b.run(|| {
        assert_eq!(step.execute(), Err(StepError::WrongScope));
        assert_eq!(
            step.read_component(Canonical([1])),
            Err(StepError::WrongScope)
        );
        assert_eq!(
            step.write_component(Canonical([1]), one),
            Err(StepError::WrongScope)
        );
        Ok(())
    })?;
    assert_eq!(b.memory_usage().0, 0);
    a.run(|| {
        assert_eq!(step.read_component(Canonical([1])), Ok(one));
        step.execute().unwrap();
        assert_eq!(
            step.statistics(),
            StepStatistics {
                completed: 1,
                busy: 0,
                failed: 2
            }
        );
        Ok(())
    })?;
    a.run(|| {
        step.execute().unwrap();
        assert_eq!(
            step.finish().read_component(Flat(1))?,
            scalar!(Real, F32, 3.)
        );
        Ok(())
    })?;
    assert_eq!(a.memory_usage().0, 4 * size_of::<Scalar<Real, F32>>());
    drop(field);
    assert_eq!(a.memory_usage().0, 0);

    // The output alone fits. Densifying the uniform input must fail cleanly.
    a.run(|| {
        let mut input = Tensor::new([Axis::new(150_000, None)], Fill(one))?;
        let before = input.describe();
        let builder = (&mut input).result_in(SAME_OBJ).prepare_realtime()?;
        assert_eq!(
            builder.map(|x| x).err().unwrap().category,
            Category::Resources
        );
        assert_eq!(input.describe().storage.layout, before.storage.layout);
        assert_eq!(input.read_component(Flat(150_000))?, one);
        assert_eq!(a.memory_usage().0, 0);
        Ok(())
    })?;
    let outstanding = a.run(|| {
        (&Tensor::new([Axis::new(2, None)], Fill(one))?)
            .result_in(NEW_OBJ)
            .prepare_realtime()?
            .map(|x| x)
    })?;
    drop(a);
    assert!(host.grant(request, ()).is_err());
    drop(outstanding);
    host.grant(request, ())?;
    Ok(())
}

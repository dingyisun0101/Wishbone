//! A managed grant wider than the compact team must keep the task binding.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn wide_grant_streams_more_than_one_cache_block() -> Result<()> {
    let count = std::thread::available_parallelism().unwrap().get().min(12);
    let config = Runtime::DEFAULT
        .execute_on(CPU)
        .limit(CPU, threads(count))
        .limit(RAM, mib(32));
    let host = config.start_managed()?;
    let grant = host.grant(config, ())?;
    grant.run(|| {
        let one = scalar!(Real, F64, 1.);
        let two = scalar!(Real, F64, 2.);
        let n = 131_075;
        let mut field = Tensor::new([Axis::new(n, None)], Fill(one))?;
        for _ in 0..2 {
            (&mut field)
                .result_in(SAME_OBJ)
                .map(|x| x.scalar_multiplication(&two).scalar_addition(&one))?
                .finish();
        }
        for i in 1..=n {
            assert_eq!(field.read_component(Flat(i))?, scalar!(Real, F64, 7.));
        }
        Ok(())
    })?;
    drop(grant);
    host.grant(config, ())?;
    Ok(())
}

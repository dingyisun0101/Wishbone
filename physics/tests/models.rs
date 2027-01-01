mod scenarios;
use wishbone::{Result, prelude::*};
#[test]
fn reference_models() -> Result<()> {
    Runtime::DEFAULT.start()?;
    scenarios::mechanical()?;
    scenarios::integrators()?;
    scenarios::fields()?;
    scenarios::stochastic()?;
    scenarios::network()?;
    scenarios::discrete()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA device"]
fn device_chain() -> Result<()> {
    use wishbone::runtime::*;
    Runtime::DEFAULT
        .execute_on(AUTOMATIC)
        .limit(CPU, threads(4))
        .limit(RAM, gib(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(2)))
        .start()?;
    scenarios::chain_on(Execution::Gpu)
}

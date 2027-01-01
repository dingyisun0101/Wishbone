#[path = "../benches/catalog/analysis.rs"]
mod checks;
use wishbone::{Result, prelude::*};
#[test]
fn analytic_references() -> Result<()> {
    Runtime::DEFAULT.start()?;
    checks::statistics()?;
    checks::solvers()?;
    checks::transition()?;
    checks::spatial()?;
    checks::pairs()?;
    checks::declarations()?;
    checks::fourier()
}

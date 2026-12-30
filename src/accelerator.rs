//! Accelerator discovery, admission and numerical execution.
use crate::{Device, Execution, Limits, Result, policy::unsupported};

pub(crate) fn devices() -> Result<Vec<Device>> {
    Ok(Vec::new())
}
pub(crate) fn validate(limits: Limits, target: Execution) -> Result<()> {
    if target.required() || limits.gpu_requested() {
        Err(unsupported("no eligible GPU"))
    } else {
        Ok(())
    }
}
pub(crate) fn enter(
    placement: Option<Execution>,
    operation: &'static str,
) -> Result<crate::policy::Scope> {
    if placement.is_some_and(Execution::required) {
        return Err(unsupported("no eligible GPU").during(operation));
    }
    Ok(crate::policy::Scope::enter(placement))
}

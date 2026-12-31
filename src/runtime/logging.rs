//! Which completed requests qualify for diagnostics, independent of storage
//! format, numerical planning and the error returned to the caller.
use super::{Collection, RuntimeConfig, tracking::Sample};

/// Increasing severity of a runtime observation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// A successful request with no exceptional runtime activity.
    Normal,
    /// A successful layout change, memory wait, kernel trial or emulated operation.
    Important,
    /// A request returned an error.
    #[default]
    Critical,
}

/// Include all operation diagnostics.
pub const NORMAL: Severity = Severity::Normal;
/// Include significant runtime activity and failures.
pub const IMPORTANT: Severity = Severity::Important;
/// Include failures only. This is the default.
pub const CRITICAL: Severity = Severity::Critical;

impl RuntimeConfig {
    /// Record only requests at or above this severity. This applies to
    /// both summaries and traces. Disabled collection still records nothing.
    pub const fn log_from(mut self, minimum: Severity) -> Self {
        self.minimum_severity = minimum;
        self
    }

    pub(super) fn restricted(&self) -> bool {
        self.collection == Collection::DISABLED || self.minimum_severity > NORMAL
    }
}

impl Sample {
    pub(super) fn severity(&self, failed: bool) -> Severity {
        if failed {
            CRITICAL
        } else if self.layouts.is_some()
            || !self.memory_wait.is_zero()
            || self.path.trials != 0
            || self.path.emulated
        {
            IMPORTANT
        } else {
            NORMAL
        }
    }
}

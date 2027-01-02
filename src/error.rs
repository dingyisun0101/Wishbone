//! Errors surface at the step that failed. Ownership recovery is typed.
use std::fmt;

/// Checked result of an operation that borrows or creates its arguments.
pub type Result<T> = std::result::Result<T, Error>;

/// Broad failure class for callers that do not need the precise cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Category {
    /// Accelerator driver, stream or device failure.
    Device,
    /// Process setup or policy.
    Configuration,
    /// A calculation cannot produce the requested value.
    Arithmetic,
    /// A component has no value in the target range.
    Conversion,
    /// Requested operation has no eligible implementation.
    Unsupported,
    /// Shape or tensor order mismatch.
    Shape,
    /// Index identity, position or pairing failure.
    Index,
    /// Ambiguous update.
    Conflict,
    /// Insufficient memory or unrepresentable allocation size.
    Resources,
    /// Incompatible measurement windows.
    Statistics,
    /// Invalid mathematical declaration.
    Constraint,
    /// A projection would discard information without explicit permission.
    InformationLoss,
    /// Incompatible static and recorded types.
    Type,
    /// Malformed serialized data.
    Format,
    /// A required region or checksum failed verification.
    Integrity,
    /// Insufficient access rights.
    Access,
}

/// Stable machine-readable cause within a category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    /// A device or its driver rejected or failed a submitted request.
    Driver,
    /// No successful process setup.
    NotInitialized,
    /// A runtime already owns the process.
    AlreadyInitialized,
    /// Invalid configuration value.
    InvalidPolicy,
    /// Integer result outside the declared range.
    Overflow,
    /// A real or complex divisor is zero, including either sign of zero.
    DivisionByZero,
    /// An evaluated arithmetic operation has no value for these operands.
    UndefinedProduct,
    /// Integer division would truncate a remainder.
    NonIntegral,
    /// The input is outside the target range.
    OutOfRange,
    /// This operation has no compatible implementation.
    NoKernel,
    /// A size or number of axes does not agree.
    Mismatch,
    /// An identity or position is absent.
    Missing,
    /// An identity or position occurs more than once.
    Duplicate,
    /// The memory budget or allocator cannot satisfy a request.
    Capacity,
    /// An observation interval runs backwards.
    Reversed,
    /// Supplied bytes do not match a protected digest.
    Digest,
}

/// Structured cause and logical location. Coordinates are one-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    /// Name of the public operation.
    pub operation: &'static str,
    /// Broad class of failure.
    pub category: Category,
    /// Specific cause.
    pub reason: Reason,
    /// Relevant shape, dtype or input description.
    pub detail: String,
    /// Logical position of the failing entry when known.
    pub coordinate: Vec<usize>,
    /// Position in an underlying owner for a view failure.
    pub owner_coordinate: Vec<usize>,
    /// All failed parallel branches, in one-based input order. Empty for a single operation.
    pub branches: Box<[(usize, Error)]>,
}
impl Error {
    pub(crate) fn new(
        op: &'static str,
        category: Category,
        reason: Reason,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            operation: op,
            category,
            reason,
            detail: detail.into(),
            coordinate: Vec::new(),
            owner_coordinate: Vec::new(),
            branches: Box::default(),
        }
    }
    pub(crate) fn capacity(op: &'static str) -> Self {
        Self::new(
            op,
            Category::Resources,
            Reason::Capacity,
            "allocation or memory limit",
        )
    }
    pub(crate) fn at(mut self, p: Vec<usize>) -> Self {
        self.coordinate = p;
        self
    }
    pub(crate) fn during(mut self, op: &'static str) -> Self {
        self.operation = op;
        self
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} failed ({:?}, {:?}) {}",
            self.operation, self.category, self.reason, self.detail
        )?;
        for (i, cause) in &self.branches {
            write!(f, " [branch {i}] {cause}")?;
        }
        if !self.coordinate.is_empty() {
            write!(f, " at {:?}", self.coordinate)?;
        }
        Ok(())
    }
}
impl std::error::Error for Error {}

/// Failed consuming operation. Recover the original typed input before retrying.
#[derive(Debug)]
pub struct Failed<T> {
    /// State immediately before the failed step.
    pub input: T,
    /// Diagnostic from that step.
    pub error: Box<Error>,
}
impl<T> From<Failed<T>> for Error {
    fn from(f: Failed<T>) -> Self {
        *f.error
    }
}
impl<T> fmt::Display for Failed<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}
impl<T: fmt::Debug> std::error::Error for Failed<T> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

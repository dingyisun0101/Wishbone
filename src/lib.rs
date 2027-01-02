//! Typed numerical objects with explicit result identity.
//! Use [prelude] for ordinary calculations. Scalar values and indices can be
//! prepared before setup. Start one [runtime::Runtime] for managed work such
//! as tensor allocation, sampling or explicit processor selection.
//!
//! Specialist names require an import from their owning module.
//! ```compile_fail
//! use wishbone::{prelude::*, graph::*, serialization::*, runtime::*};
//! let _: Option<Projection> = None;
//! ```
//! ```compile_fail
//! use wishbone::prelude::*;
//! let x = scalar!(Real, F64, 1.0);
//! let _ = x.scalar_addition(&x);
//! ```
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod accelerator;
mod address;
mod adjacency;
pub mod analysis;
mod contraction;
mod conversion;
mod cpu;
mod destination;
mod determinant;
mod dtype;
mod encoding;
mod error;
mod family;
mod family_math;
pub mod geometry;
pub mod graph;
mod incidence;
mod index;
mod initialization;
mod local;
mod mapping;
#[cfg(wishbone_measure)]
#[doc(hidden)]
pub mod measurement;
mod memory;
mod neighborhood;
mod norm;
mod objects;
mod policy;
pub mod random;
#[cfg(feature = "realtime")]
pub mod realtime;
pub mod runtime;
mod scalar;
mod selection;
mod slices;
mod snapshot;
pub mod spatial;
pub mod statistics;
pub mod storage;
mod tensor;
mod unary;
mod value_math;
mod view;
mod workers;

pub use error::{Category, Error, Failed, Reason, Result};

/// Shared mathematical language, dtype markers and receiver traits.
/// Importing this module never starts the runtime or selects an execution policy.
pub mod prelude {
    pub use crate::address::{ByAxis, ByIndex, Canonical, Flat, Identity, Position};
    pub use crate::contraction::ContractPair;
    pub use crate::destination::{NEW_OBJ, ResultIn, SAME_OBJ};
    pub use crate::dtype::{
        BF16, F8E4M3FN, F8E5M2, F16, F32, F64, F128, I8, I16, I32, I64, I128, Isize, U8, U16, U32,
        U64, U128, Usize,
    };
    pub use crate::family::{Family, FamilyAccess};
    pub use crate::index::{Axis, Index, IndexSet};
    pub use crate::initialization::Formula;
    pub use crate::objects::{
        Conjugation, InnerProduct, Matrix, Property, Role, Transpose, Vector,
    };
    pub use crate::random;
    pub use crate::runtime::{Runtime, parallel};
    pub use crate::scalar;
    pub use crate::scalar::{Complex, Real, Scalar};
    pub use crate::selection::{AxisSelection, Member, Selection};
    pub use crate::slices::{Block, Column, Row, SliceAccess};
    pub use crate::storage::{Fill, Values};
    pub use crate::tensor::{Pairing, Reduction, Tensor};
    pub use crate::view::{Conflict, Structure, TensorSource, View, ViewMut};
}

/// Generic bounds, descriptions and expression types for typed library interfaces.
pub mod types {
    pub use crate::destination::{Calculation, State, Sweep};
    pub use crate::dtype::DType;
    pub use crate::encoding::Format;
    pub use crate::family::{Change, FamilyBacking, FamilyContents};
    pub use crate::index::{AxisInfo, IndexInfo};
    pub use crate::initialization::{Equality, FormulaValue, IndexFormula, Operand, Symbol};
    pub use crate::mapping::IndexerInfo;
    pub use crate::neighborhood::{Predicate, Relation, Side, Term, Visit};
    pub use crate::objects::MatrixInfo;
    pub use crate::scalar::Domain;
    pub use crate::tensor::TensorInfo;
    pub use crate::view::EntryMut;
}

/// Identity keys and addressing, independent of storage.
pub mod indexing {
    pub use crate::address::{Address, Coordinate};
    pub use crate::index::{AxisSource, Key};
    pub use crate::mapping::AxisRef;
    /// User-defined and derived correspondences between logical axes.
    pub mod mapping {
        pub use crate::address::Mapped;
        pub use crate::mapping::{Indexer, Mapping};
    }
}

/// Local formulas and extension rules on discrete axes.
pub mod discrete {
    pub use crate::local::{Boundary, Expression, Neighborhood};
}

/// Immutable captures and typed reconstruction, independent of persistence.
pub mod serialization {
    pub use crate::snapshot::{
        Capture, Compression, Dataset, Form as ObjectForm, Metadata, Purpose, Restore, Restored,
        RootInfo, Roots, Snapshot, SnapshotInfo,
    };
    /// Integrity evidence attached to immutable serialized data.
    pub mod integrity {
        pub use crate::snapshot::{ManifestDigest, Verification};
    }
    /// Interchange of immutable manifest and payload buffers.
    pub mod region {
        pub use crate::snapshot::{ImmutableRegion, Parts};
    }
}

// Use the same mathematical types internally, without publishing a parallel root API.
pub(crate) use discrete::*;
pub(crate) use graph::projection::*;
pub(crate) use graph::*;
pub(crate) use indexing::mapping::*;
pub(crate) use indexing::*;
pub(crate) use prelude::*;
pub(crate) use runtime::*;
pub(crate) use serialization::*;
pub(crate) use storage::{Exceptions, Initial, Layout, Storage, StorageInfo};
pub(crate) use types::*;

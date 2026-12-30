//! Wishbone provides typed arithmetic with explicit result identity.
//! Set up one runtime per process before constructing numerical objects.
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod accelerator;
pub use accelerator::GpuUsage;
mod policy;
mod workers;
pub use policy::*;
/// Mathematical objects, typed policy constants and operation traits.
pub mod prelude {
    pub use crate::*;
}
mod cpu;
mod destination;
mod error;
mod geometry;
mod local;
mod memory;
pub use local::{Boundary, Expression, Neighborhood};
mod norm;
mod runtime;
mod unary;

pub use destination::{Calculation, NEW_OBJ, ResultIn, SAME_OBJ};
pub use error::{Category, Error, Failed, Reason, Result};
pub use runtime::{
    Collection, Event, LayoutChanges, ObjectId, Record, Runtime, RuntimeConfig, Statistics,
};
mod dtype;
mod encoding;
mod scalar;
pub use dtype::{
    BF16, DType, F8E4M3FN, F8E5M2, F16, F32, F64, F128, I8, I16, I32, I64, I128, Isize, U8, U16,
    U32, U64, U128, Usize,
};
pub use encoding::Format;
pub use scalar::{Complex, Domain, Real, Scalar};
mod index;
mod storage;
pub use index::{Axis, Index, IndexSet, Key};
mod address;
pub use address::{
    Address, ByAxis, ByIndex, Canonical, Coordinate, Flat, Identity, Mapped, Position,
};
mod mapping;
pub use mapping::{AxisRef, Indexer, Mapping};
pub use storage::{Exceptions, Fill, Initial, Layout, Storage, StorageInfo, Values};
mod contraction;
mod conversion;
pub use contraction::ContractPair;
mod tensor;
pub use tensor::{Pairing, Reduction, Tensor, TensorInfo};
mod snapshot;
pub use snapshot::{
    Capture, Dataset, Form as ObjectForm, ImmutableRegion, ManifestDigest, Metadata, Parts,
    Purpose, Restore, Restored, RootInfo, Roots, Snapshot, SnapshotInfo, Verification,
};
mod adjacency;
pub use adjacency::{
    Adjacency, AdjacencyAxes, EdgeIds, LoopCount, Loss, ProjectedMatrix, Projection,
};
mod graph;
mod incidence;
pub use graph::{
    AttributeAccess, AttributeKey, Binary, Directed, Edge, Endpoint, Entity, Fidelity, Graph,
    GraphRecords, Hyper, Incidence, Interpretation, Mixed, Occurrences, Representation, RoleFilter,
    Traversal, Undirected,
};
pub use incidence::{EndpointMatrices, Endpoints, IncidenceForm, IncidenceMatrix};
mod family;
mod family_math;
pub use family::{Change, Family, FamilyAccess};
mod determinant;
mod objects;
pub use objects::{
    Conjugation, InnerProduct, Matrix, MatrixInfo, Property, Role, Transpose, Vector,
};
mod selection;
mod slices;
pub use slices::{Block, Column, Row, SliceAccess};
mod view;
pub use selection::{AxisSelection, Member, Selection};
pub use view::{Access, Conflict, EntryMut, Structure, TensorSource, View, ViewMut};

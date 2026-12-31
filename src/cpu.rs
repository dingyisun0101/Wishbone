//! CPU schedule for independent outputs and fixed floating-point blocks.
//! Checked reductions preserve their canonical logical evaluation order.
pub(crate) mod axes;
pub(crate) mod batch;
pub(crate) mod complex;
pub(crate) mod convert;
mod dense;
pub(crate) mod formula;
pub(crate) mod norm;
pub(crate) mod products;
pub(crate) mod reduce_one;
pub(crate) mod reduction;
mod rows;
mod schedule;
pub(crate) mod sparse;
pub(crate) mod stream;
pub(crate) mod transpose;
use crate::storage::buffer;
pub(crate) use dense::{dense, dense_output};
pub(crate) use rows::update_rows;
pub(crate) use schedule::{GRAIN, blocks, generate, groups, groups_with_cost, parallel};

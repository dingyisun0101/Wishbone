//! Reports are evaluated on immutable observations. They never change the
//! collection mode, acquire the runtime lock or reset a process counter.
use super::{Collection, ObjectId, Record, Statistics, diagnostics::Event};
use crate::{Category, Error, Reason, Result};
use std::{collections::BTreeMap, time::Duration};

/// Measurements to select from a statistics snapshot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Report {
    /// All observed calculations.
    OPERATIONS,
    /// Operations with committed representation changes.
    LAYOUTS,
    /// Operations with numerical reservations or memory waits.
    WORKSPACE,
    /// Capture, verification and reconstruction.
    SERIALIZATION,
    /// Individual retained trace events in completion order.
    EVENTS,
}

/// Each filter must match. An empty slice includes every observed request.
#[derive(Clone, Copy, Debug)]
pub enum ReportFilter<'a> {
    /// Logical owner, even after layout changes.
    Object(ObjectId),
    /// Exact operation name.
    Operation(&'a str),
    /// Exact dtype name.
    DType(&'a str),
    /// Restrict to successful calls. Requires individual outcomes.
    Succeeded,
    /// Restrict to failed calls. Requires individual outcomes.
    Failed,
}

/// Sort aggregate rows in descending order. Equal keys keep logical order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReportOrder {
    /// Owner, operation and dtype.
    LOGICAL,
    /// Individual events only.
    COMPLETION,
    /// Call count.
    COUNT,
    /// Total wall time.
    TOTAL,
    /// Mean wall time.
    MEAN,
    /// Longest call, requiring the complete trace.
    MAXIMUM,
    /// Bytes reserved, or output bytes for layout changes.
    BYTES,
}

/// One aggregate with the same accounting as Statistics::operations.
#[derive(Debug)]
pub struct SummaryRow {
    /// Owner when retained.
    pub object: Option<ObjectId>,
    /// Mathematical operation or runtime action.
    pub operation: &'static str,
    /// Requested numerical representation.
    pub dtype: &'static str,
    /// Totals over the selected calls.
    pub record: Record,
    /// Available when aggregating individual calls.
    pub maximum: Option<Duration>,
}

/// Aggregate results or references into an immutable trace.
#[derive(Debug)]
pub enum ReportRows<'a> {
    /// One entry per owner, operation and dtype.
    Summary(Vec<SummaryRow>),
    /// Dropped events are counted before filtering.
    Events {
        /// Retained matching events.
        events: Vec<&'a Event>,
        /// Events lost to the trace bound.
        dropped: u64,
        /// Whether some operations may be missing, including summary-only periods.
        incomplete: bool,
    },
}

fn unavailable(detail: &'static str) -> Error {
    Error::new("report", Category::Statistics, Reason::Mismatch, detail)
}

impl Event {
    fn record(&self) -> Record {
        Record {
            trials: self.trials,
            trial_cost: self.trial_cost,
            calls: 1,
            important: (self.severity == super::IMPORTANT).into(),
            failures: self.failure.is_some().into(),
            elapsed: self.elapsed,
            entries: self.entries as u128,
            memory_wait: self.memory_wait,
            emulated: self.emulated.into(),
            parallel: self.parallel.into(),
            simd: self.simd.into(),
            gpu: self.device.is_some().into(),
            faer: self.faer.into(),
            blas: self.blas.into(),
            upload_bytes: self.upload_bytes,
            download_bytes: self.download_bytes,
            reserved_bytes: self.reserved_bytes,
            layout_changes: self.layouts.map_or(0, |x| x.count),
            fused_changes: self.layouts.map_or(0, |x| x.fused),
            layout_output_bytes: self.layouts.map_or(0, |x| x.output_bytes),
            layout_elapsed: self.layouts.map_or(Duration::ZERO, |x| x.elapsed),
        }
    }
}
impl Statistics {
    /// Apply filters after selecting an interval with Statistics::since.
    /// Outcome filters and maxima need individual observations. Partial
    /// traces remain available as events with explicit coverage information.
    pub fn report(
        &self,
        subject: Report,
        filters: &[ReportFilter<'_>],
        order: ReportOrder,
    ) -> Result<ReportRows<'_>> {
        if (subject == Report::EVENTS) != (order == ReportOrder::COMPLETION) {
            return Err(unavailable("completion order applies only to events"));
        }
        let matches = |id, op, dt, failure| {
            filters.iter().all(|f| match f {
                ReportFilter::Object(x) => id == Some(*x),
                ReportFilter::Operation(x) => op == *x,
                ReportFilter::DType(x) => dt == *x,
                ReportFilter::Succeeded => failure == Some(false),
                ReportFilter::Failed => failure == Some(true),
            })
        };
        let events = || {
            self.events()
                .filter(|e| matches(e.object, e.operation, e.dtype, Some(e.failure.is_some())))
        };
        let trace_needed = subject == Report::EVENTS
            || order == ReportOrder::MAXIMUM
            || filters
                .iter()
                .any(|f| matches!(f, ReportFilter::Succeeded | ReportFilter::Failed));
        let mut rows = Vec::new();
        if trace_needed {
            let calls: u64 = self.operations().map(|(_, _, _, r)| r.calls).sum();
            let incomplete =
                self.incomplete() || self.dropped() != 0 || self.events().count() as u64 != calls;
            if subject == Report::EVENTS {
                if self.config().collection != Collection::TRACE && self.events().next().is_none() {
                    return Err(unavailable(
                        "individual observations require trace collection",
                    ));
                }
                return Ok(ReportRows::Events {
                    events: events().collect(),
                    dropped: self.dropped(),
                    incomplete,
                });
            }
            if incomplete {
                return Err(unavailable(
                    "outcome filters and maxima require a complete trace",
                ));
            }
            let mut groups = BTreeMap::new();
            for e in events() {
                let (record, max) = groups
                    .entry((e.object, e.operation, e.dtype))
                    .or_insert((Record::default(), Duration::ZERO));
                record.accumulate(&e.record());
                *max = (*max).max(e.elapsed);
            }
            for ((object, operation, dtype), (record, max)) in groups {
                rows.push(SummaryRow {
                    object,
                    operation,
                    dtype,
                    record,
                    maximum: Some(max),
                });
            }
        } else {
            for (object, operation, dtype, record) in self.operations() {
                if matches(object, operation, dtype, None) {
                    rows.push(SummaryRow {
                        object,
                        operation,
                        dtype,
                        record: record.clone(),
                        maximum: None,
                    });
                }
            }
        }
        rows.retain(|r| match subject {
            Report::LAYOUTS => r.record.layout_changes > 0,
            Report::WORKSPACE => r.record.reserved_bytes > 0 || !r.record.memory_wait.is_zero(),
            Report::SERIALIZATION => matches!(r.operation, "serialize" | "deserialize" | "verify"),
            _ => true,
        });
        rows.sort_by(|a, b| match order {
            ReportOrder::COUNT => b.record.calls.cmp(&a.record.calls),
            ReportOrder::TOTAL => b.record.elapsed.cmp(&a.record.elapsed),
            ReportOrder::MEAN => (b.record.elapsed.as_secs_f64() / b.record.calls as f64)
                .total_cmp(&(a.record.elapsed.as_secs_f64() / a.record.calls as f64)),
            ReportOrder::MAXIMUM => b.maximum.cmp(&a.maximum),
            ReportOrder::BYTES if subject == Report::LAYOUTS => b
                .record
                .layout_output_bytes
                .cmp(&a.record.layout_output_bytes),
            ReportOrder::BYTES => b.record.reserved_bytes.cmp(&a.record.reserved_bytes),
            _ => std::cmp::Ordering::Equal,
        });
        Ok(ReportRows::Summary(rows))
    }
}

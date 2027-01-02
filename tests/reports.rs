use wishbone::runtime::statistics::*;
use wishbone::{Category, Result, prelude::*, runtime::*};
#[test]
fn observations_keep_their_coverage() -> Result<()> {
    let config = RuntimeConfig {
        collection: TRACE,
        trace_capacity: 8,
        ..Runtime::DEFAULT.log_from(NORMAL)
    };
    let rt = config.start()?;
    let x = scalar!(Real, I8, 4);
    let z = scalar!(Real, I8, 0);
    let start = rt.statistics();
    (&x).result_in(NEW_OBJ).scalar_division(&x)?.finish();
    assert!((&x).result_in(NEW_OBJ).scalar_division(&z).is_err());
    (&x).result_in(NEW_OBJ).scalar_addition(&z)?.finish();
    let interval = rt.statistics().since(&start)?;
    let filter = ReportFilter::Operation("scalar_division");
    let ReportRows::Summary(all) = interval.report(Report::OPERATIONS, &[], ReportOrder::COUNT)?
    else {
        unreachable!()
    };
    assert_eq!(
        (all.len(), all[0].record.calls, all[0].record.failures),
        (2, 2, 1)
    );
    let ReportRows::Summary(by_time) =
        interval.report(Report::OPERATIONS, &[filter], ReportOrder::MAXIMUM)?
    else {
        unreachable!()
    };
    assert_eq!(by_time[0].record, all[0].record);
    assert!(by_time[0].maximum.is_some());
    let ReportRows::Events {
        events,
        dropped,
        incomplete,
    } = interval.report(
        Report::EVENTS,
        &[filter, ReportFilter::Failed],
        ReportOrder::COMPLETION,
    )?
    else {
        unreachable!()
    };
    assert_eq!((events.len(), dropped, incomplete), (1, 0, false));
    assert_eq!(events[0].failure, Some(wishbone::Reason::DivisionByZero));
    rt.configure(RuntimeConfig {
        trace_capacity: 1,
        ..config
    })?;
    let partial = rt.statistics();
    assert!(partial.dropped() > 0);
    assert_eq!(
        partial
            .report(
                Report::OPERATIONS,
                &[ReportFilter::Failed],
                ReportOrder::LOGICAL
            )
            .unwrap_err()
            .category,
        Category::Statistics
    );
    rt.configure(RuntimeConfig {
        collection: SUMMARY,
        ..config
    })?;
    let before = rt.statistics();
    (&x).result_in(NEW_OBJ).scalar_addition(&z)?.finish();
    let summary = rt.statistics().since(&before)?;
    assert!(
        summary
            .report(Report::EVENTS, &[], ReportOrder::COMPLETION)
            .is_err()
    );
    assert!(
        summary
            .report(Report::OPERATIONS, &[], ReportOrder::MAXIMUM)
            .is_err()
    );
    let ReportRows::Summary(rows) = summary.report(Report::OPERATIONS, &[], ReportOrder::TOTAL)?
    else {
        unreachable!()
    };
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].maximum, None);
    Ok(())
}

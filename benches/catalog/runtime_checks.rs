use super::*;
use wishbone::runtime::statistics::*;
use wishbone::{
    Reason,
    serialization::{region::ImmutableRegion, *},
};

pub fn config() -> RuntimeConfig {
    let cpu = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .limit(CPU, threads(1))
        .limit(RAM, mib(128));
    if std::env::args().any(|a| a == "--device") {
        limited(cpu)
    } else {
        cpu
    }
}

fn limited(cfg: RuntimeConfig) -> RuntimeConfig {
    cfg.limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(8)))
}

fn policy(rt: &RuntimeOwner) {
    case!("RuntimeConfig.log_from NORMAL IMPORTANT CRITICAL", {
        assert_eq!(Runtime::DEFAULT.minimum_severity, Severity::Critical);
        assert_eq!(CRITICAL, Severity::Critical);
        assert_eq!(IMPORTANT, Severity::Important);
        assert_eq!(NORMAL, Severity::Normal);
        assert_eq!(config().log_from(IMPORTANT).minimum_severity, IMPORTANT);
        assert!(black_box(NORMAL) < IMPORTANT && black_box(IMPORTANT) < CRITICAL);
    });
    case!(
        concat!(
            "Runtime.DEFAULT Runtime.current RuntimeOwner.configure Runtime.cpu_threads ",
            "RuntimeConfig.execute_on RuntimeConfig.limit RuntimeConfig.collect RuntimeConfig.bitwise ",
            "RuntimeConfig.trace_capacity CPU RAM GPU VRAM ctor.Cpu ctor.Gpu ctor.Ram ctor.Vram ",
            "SUMMARY DISABLED AUTOMATIC bytes devices threads percent units gib mib per_device",
        ),
        {
            assert_eq!(Runtime::current()?.cpu_threads(), rt.cpu_threads());
            let cfg = config().collect(SUMMARY).bitwise(true).trace_capacity(16);
            assert_eq!(
                cfg,
                config()
                    .limit(RAM, bytes(128 << 20))
                    .collect(SUMMARY)
                    .bitwise(true)
                    .trace_capacity(16)
            );
            let explicit = cfg
                .limit(Cpu, threads(1))
                .limit(Ram, mib(128))
                .limit(Gpu, devices(1))
                .limit(Gpu, percent(70))
                .limit(Vram, per_device(gib(8)));
            assert_eq!(explicit, limited(cfg));
            let quiet = limited(cfg)
                .execute_on(AUTOMATIC)
                .collect(DISABLED)
                .limit(GPU, units(1));
            assert_eq!(black_box(quiet).execution, AUTOMATIC);
            assert_eq!(quiet.collection, Collection::DISABLED);
            rt.configure(cfg)?;
            assert_eq!(rt.cpu_threads(), 1);
            assert!(rt.statistics().config().bitwise);
            rt.configure(config())?;
        }
    );
    case!("Runtime.devices Runtime.gpu_usage", {
        let discovered = Runtime::devices()?;
        let admitted = Runtime::current()?.gpu_usage()?;
        assert!(admitted.len() <= discovered.len());
    });
    if std::env::args().any(|a| a == "--device") {
        let detected = Runtime::devices().unwrap();
        let first = *detected
            .first()
            .expect("hardware catalog run requires an accelerator");
        case!(
            "Device.ordinal Device.units Device.memory Execution.device Execution.Device",
            {
                let d = black_box(first);
                assert_eq!(d.ordinal(), 0);
                assert!(d.units() > 0 && d.memory() > 0);
                assert_eq!(Execution::device(d), Execution::Device(first));
            }
        );
    }
    case!("Result.Ok Result.Err SAME_OBJ", {
        let mut v = real!(2.);
        let ok = (&mut v).result_in(SAME_OBJ).scalar_division(&real!(1.));
        match ok {
            Result::Ok(c) => c.finish(),
            Result::Err(e) => panic!("{e:?}"),
        }
        let fail = (&mut v).result_in(SAME_OBJ).scalar_division(&real!(0.));
        assert_eq!(fail.unwrap_err().reason, Reason::DivisionByZero);
        assert_eq!(v, real!(2.));
    });
}

fn statistics(rt: &RuntimeOwner) {
    case!(
        concat!(
            "Runtime.statistics Runtime.memory_usage TRACE Statistics.config Statistics.incomplete ",
            "Statistics.dropped Statistics.events Statistics.folded Statistics.operations ",
            "Statistics.since Statistics.report ReportFilter.Object ReportFilter.Operation ",
            "ReportFilter.DType ReportRows.Summary",
        ),
        {
            assert_eq!(Runtime::current()?.cpu_threads(), rt.cpu_threads());
            rt.configure(config().collect(TRACE).trace_capacity(32))?;
            let mut v = V::new(axis(), Values([real!(1.), real!(2.), real!(3.)]))?;
            let info = v.describe().storage;
            let before = rt.statistics();
            (&mut v)
                .result_in(SAME_OBJ)
                .scalar_multiplication(&real!(1.))?
                .finish();
            let after = rt.statistics().since(&before)?;
            assert_eq!(after.config().collection, TRACE);
            assert!(!after.incomplete());
            assert_eq!(after.dropped(), 0);
            assert_eq!(after.folded(), 0);
            assert_eq!(after.events().next().unwrap().severity, NORMAL);
            assert!(
                after
                    .operations()
                    .all(|(_, _, _, record)| record.important == 0 && record.failures == 0)
            );
            assert!(after.operations().count() > 0);
            let filters = [
                ReportFilter::Object(info.id),
                ReportFilter::Operation("scalar_multiplication"),
                ReportFilter::DType(info.dtype),
            ];
            let ReportRows::Summary(rows) =
                after.report(Report::OPERATIONS, &filters, ReportOrder::COUNT)?
            else {
                panic!("summary required")
            };
            assert_eq!(rows.len(), 1);
            let (now, peak) = rt.memory_usage();
            assert!(peak >= now && now > 0);
            rt.configure(config())?;
        }
    );
}

fn snapshot() {
    case!(
        concat!(
            "Dataset.new Dataset.serialize Snapshot.describe Snapshot.verify Snapshot.parts ",
            "Snapshot.from_parts Snapshot.deserialize Roots.Named Restored.get Restored.take ",
            "ImmutableRegion.new ImmutableRegion.bytes ImmutableRegion.shares_storage",
        ),
        {
            let input = Vector::new(axis(), Values([real!(1.), real!(3.), real!(2.)]))?;
            let snap = Dataset::new([("v", &input)], Metadata::new())?
                .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?;
            assert_eq!(snap.describe().roots.len(), 1);
            assert_eq!(snap.verify(Roots::Named(&["v"]))?.bytes, 24);
            let mut parts = snap.parts();
            let region = parts.regions.get_mut("v").unwrap();
            assert!(region.shares_storage(&region.clone()));
            *region = ImmutableRegion::new(region.bytes().to_vec());
            let mut copy =
                Snapshot::from_parts(parts)?.deserialize(Roots::ALL, Restore::WORKING)?;
            assert_eq!(copy.get::<V>("v")?.read_component(Flat(2))?, real!(3.));
            assert_eq!(copy.take::<V>("v")?.read_component(Flat(1))?, real!(1.));
            assert!(copy.get::<V>("v").is_err());
        }
    );
}

pub fn check(rt: &RuntimeOwner) {
    case!(
        "RuntimeOwner.resources Runtime.resources ResourceControl.resize Adjustment.is_complete Adjustment.wait Statistics.allocations Statistics.allocation_events join map",
        {
            let before = rt.statistics();
            let same = rt.resources().resize(CPU, threads(1))?;
            assert!(same.is_complete());
            same.wait()?;
            assert_eq!(Runtime::current()?.resources().limit, 1);
            assert!(rt.resources().resize(CPU, threads(0)).is_err());
            let delta = rt.statistics().since(&before)?;
            assert_eq!(delta.allocations().failures, 1);
            assert_eq!(delta.allocation_events().count(), 0);
            assert_eq!(
                parallel::join(|| Ok(1), || parallel::map(2..4, Ok))?,
                (1, vec![2, 3])
            );
        }
    );
    policy(rt);
    statistics(rt);
    snapshot();
}

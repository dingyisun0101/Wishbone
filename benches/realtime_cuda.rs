//! Host-visible latency of a repeated CUDA stencil, including worker wakeup.
//! Print CSV for reproducible statistics. No driver or GPU timer is used.
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};
use wishbone::{discrete::Boundary, prelude::*, realtime::*, runtime::*};
#[path = "../tests/fixtures/heap.rs"]
mod heap;

const N: usize = 65_536;
const SAMPLES: usize = 4096;
type ScalarValue = Scalar<Real, F64>;
type Field = Tensor<Real, F64, 1>;
type Trial = Result<(u64, u64), StepError<1>>;

fn field(n: usize) -> Field {
    Tensor::new([Axis::new(n, None)], Fill(scalar!(Real, F64, 1.))).unwrap()
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos().try_into().unwrap()
}

fn summarize(
    name: &str,
    metric: &str,
    mut values: Vec<u64>,
    deadline: u64,
    setup: u64,
    bytes: usize,
    other: usize,
) {
    let busy = SAMPLES - values.len();
    let first = values[0];
    values.sort_unstable();
    let percentile = |per_thousand: usize| values[(values.len() * per_thousand).div_ceil(1000) - 1];
    let late = values.iter().filter(|&&n| n > deadline).count();
    println!(
        "{name},{metric},{setup},{bytes},{},{first},{},{},{},{},{deadline},{late},{busy},{other}",
        values.len(),
        percentile(500),
        percentile(990),
        percentile(999),
        values.last().unwrap()
    );
}

fn measure(
    name: &str,
    deadline: u64,
    setup: u64,
    bytes: usize,
    mut step: impl FnMut(ScalarValue) -> Trial,
    compete: bool,
) {
    let mut calls = Vec::with_capacity(SAMPLES);
    let mut total = Vec::with_capacity(SAMPLES);
    let stop = AtomicBool::new(false);
    let other = std::thread::scope(|scope| {
        let background = compete.then(|| {
            let (ready, started) = mpsc::sync_channel(0);
            let stop = &stop;
            let handle = scope.spawn(move || {
                let mut y = field(N * 4);
                let mut count = 0;
                while !stop.load(Ordering::Acquire) {
                    (&mut y)
                        .result_in(SAME_OBJ)
                        .execute_on(GPU)
                        .map(|x| x.additive_inverse())
                        .unwrap()
                        .finish();
                    count += 1;
                    if count == 1 {
                        ready.send(()).unwrap();
                    }
                }
                count
            });
            started.recv().expect("competing GPU work failed to start");
            handle
        });
        // Stop background work even if an assertion unwinds this measurement.
        struct End<'a>(&'a AtomicBool);
        impl Drop for End<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let end = End(&stop);
        for j in 0..SAMPLES {
            let value = if j % 2 == 0 {
                scalar!(Real, F64, 2.)
            } else {
                scalar!(Real, F64, 1.)
            };
            match heap::no_heap(|| step(value)) {
                Ok((call, latency)) => {
                    calls.push(call);
                    total.push(latency);
                }
                Err(StepError::Busy) => continue,
                Err(e) => panic!("unexpected execution failure {e:?}"),
            }
        }
        drop(end);
        background.map_or(0, |t| t.join().unwrap())
    });
    assert!(!calls.is_empty());
    summarize(name, "submit", calls, deadline, setup, bytes, other);
    summarize(name, "step", total, deadline, setup, bytes, other);
}

fn run(rt: &Runtime, name: &str, deadline: u64, selected: bool, compete: bool) {
    let mut x = field(N);
    let half = scalar!(Real, F64, 0.5);
    let probe = Canonical([N - 1]);
    let before = rt.gpu_usage().unwrap()[0].allocated;
    let start = Instant::now();
    let plan = (&mut x)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()
        .unwrap()
        .stencil([Boundary::PRESERVE], |v| {
            v.offset([-1])
                .scalar_addition(v.offset([1]))
                .scalar_multiplication(&half)
        })
        .unwrap();
    macro_rules! exercise {
        ($plan:expr) => {{
            let mut p = $plan;
            let setup = elapsed(start);
            let bytes = rt.gpu_usage().unwrap()[0].allocated - before;
            measure(
                name,
                deadline,
                setup,
                bytes,
                |input| {
                    let start = Instant::now();
                    p.write_component(Canonical([1]), input)?;
                    let submitted = Instant::now();
                    p.submit()?;
                    let call = elapsed(submitted);
                    while p.try_complete()? == Pending {
                        assert!(start.elapsed() < Duration::from_secs(5));
                        std::hint::spin_loop();
                    }
                    let output = p.read_component(probe)?;
                    let latency = elapsed(start);
                    // The boundary disturbance cannot reach this probe within SAMPLES steps.
                    assert_eq!(output, scalar!(Real, F64, 1.));
                    Ok((call, latency))
                },
                compete,
            );
            p
        }};
    }
    let completed = if selected {
        let observed = exercise!(plan.observe_components([probe]).unwrap());
        let completed = observed.statistics().completed;
        observed.finish().unwrap();
        completed
    } else {
        let plan = exercise!(plan);
        let completed = plan.statistics().completed;
        plan.finish();
        completed
    };
    if completed == SAMPLES as u64 {
        // At even steps the disturbance on odd steps can reach component
        // three, but not component two. Check the committed state too.
        let one = scalar!(Real, F64, 1.);
        assert_eq!(x.read_component(Canonical([2])).unwrap(), one);
        assert_ne!(x.read_component(Canonical([3])).unwrap(), one);
    }
}

fn main() {
    let deadline = std::env::var("WISHBONE_DEADLINE_NS").map_or(1_000_000, |s| {
        s.parse().expect("positive deadline in nanoseconds")
    });
    assert!(deadline > 0);
    let rt = Runtime::DEFAULT
        .limit(CPU, threads(4))
        .limit(RAM, mib(512))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(mib(512)))
        .start()
        .unwrap();
    let gpu = rt.gpu_usage().unwrap()[0];
    assert!(gpu.units * 100 <= gpu.device.units() * 70);
    eprintln!(
        "{} / {} SMs, {N} real F64 components",
        gpu.units,
        gpu.device.units()
    );
    println!(
        "case,metric,setup_ns,device_bytes,completed,first_ns,p50_ns,p99_ns,p999_ns,max_ns,deadline_ns,late,busy,competing_steps"
    );
    run(rt, "full", deadline, false, false);
    run(rt, "selected", deadline, true, false);
    run(rt, "selected_shared", deadline, true, true);
}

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

// Independent host recurrence on just the causal cone of component two.
// At step j only the first SAMPLES + 2 - j entries can affect the probe.
// Build before timing. The near probe changes on every accepted step.
fn reference() -> Vec<(ScalarValue, ScalarValue)> {
    let mut old = vec![1.0_f64; SAMPLES + 2];
    let mut next = old.clone();
    let mut cases = Vec::with_capacity(SAMPLES);
    for j in 0..SAMPLES {
        let input = if j % 2 == 0 { 2. } else { 1. };
        old[0] = input;
        for i in 1..=SAMPLES - j {
            next[i] = 0.5 * (old[i - 1] + old[i + 1]);
        }
        assert_ne!(next[1], old[1]);
        cases.push((scalar!(Real, F64, input), scalar!(Real, F64, next[1])));
        std::mem::swap(&mut old, &mut next);
    }
    cases
}

fn measure(
    name: &str,
    deadline: u64,
    setup: u64,
    bytes: usize,
    mut step: impl FnMut(ScalarValue, ScalarValue) -> Trial,
    compete: bool,
) -> (usize, ScalarValue) {
    let cases = reference();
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
        for _ in 0..SAMPLES {
            // A busy submission leaves the reference at the last committed step.
            let (value, expected) = cases[calls.len()];
            match heap::no_heap(|| step(value, expected)) {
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
    let count = calls.len();
    summarize(name, "submit", calls, deadline, setup, bytes, other);
    summarize(name, "step", total, deadline, setup, bytes, other);
    (count, cases[count - 1].1)
}

fn run(rt: &Runtime, name: &str, deadline: u64, selected: bool, compete: bool) {
    let mut x = field(N);
    let half = scalar!(Real, F64, 0.5);
    let probe = Canonical([2]);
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
            let (count, expected) = measure(
                name,
                deadline,
                setup,
                bytes,
                |input, expected| {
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
                    assert_eq!(output, expected);
                    Ok((call, latency))
                },
                compete,
            );
            assert_eq!(p.statistics().completed, count as u64);
            (p, expected)
        }};
    }
    let expected = if selected {
        let (observed, expected) = exercise!(plan.observe_components([probe]).unwrap());
        observed.finish().unwrap();
        expected
    } else {
        let (plan, expected) = exercise!(plan);
        plan.finish();
        expected
    };
    assert_eq!(x.read_component(probe).unwrap(), expected);
    assert_eq!(
        x.read_component(Canonical([N - 1])).unwrap(),
        scalar!(Real, F64, 1.)
    );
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

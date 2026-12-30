//! Default to untimed reference checks. Timings require an explicit selection.
#[path = "support/algebra.rs"]
mod algebra;
#[path = "support/models.rs"]
mod models;
#[path = "support/runner.rs"]
mod runner;

use runner::{Backend, Case, Size, Trial};
use wishbone::{Collection, Result, Runtime, RuntimeConfig};

fn execute(trial: &Trial) -> Result<()> {
    match trial.case {
        Case::Add => algebra::add(trial),
        Case::Dot => algebra::dot(trial),
        Case::Dense | Case::Strided => algebra::multiply(trial),
        Case::Sparse => algebra::sparse(trial),
        Case::Contract => algebra::contract(trial),
        Case::Particles => models::particles(trial),
        Case::Field => models::field(trial),
        Case::Graph => models::graph(trial),
        Case::Checkpoint => models::checkpoint(trial),
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench" && a != "--test")
        .collect();
    let options = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (trials, workers, collection) = match options.as_slice() {
        [] | ["--check"] => {
            let trials = Case::ALL
                .into_iter()
                .flat_map(|case| {
                    case.backends().iter().map(move |&backend| Trial {
                        case,
                        backend,
                        size: Size::Small,
                        measure: None,
                    })
                })
                .collect::<Vec<_>>();
            (trials, 2, Collection::SUMMARY)
        }
        [
            "--measure",
            case,
            size,
            backend,
            workers,
            steps,
            samples,
            stats,
        ] => {
            if cfg!(debug_assertions) {
                return Err("use cargo bench for measurements".into());
            }
            let case = Case::parse(case)?;
            let backend = Backend::parse(backend)?;
            let size = Size::parse(size)?;
            if matches!(size, Size::Stream) && case != Case::Add {
                return Err("stream size is available only for add".into());
            }
            let workers: usize = workers.parse()?;
            let steps: usize = steps.parse()?;
            let samples: usize = samples.parse()?;
            if !case.backends().contains(&backend) {
                return Err("no equivalent implementation for this case".into());
            }
            if workers == 0
                || steps == 0
                || !(3..=101).contains(&samples)
                || steps > 1_000_000
                || workers > std::thread::available_parallelism()?.get()
            {
                return Err(
                    "use an available worker count, 1..=1000000 steps and 3..=101 samples".into(),
                );
            }
            if backend != Backend::Wishbone && workers != 1 {
                return Err("direct references are single-threaded".into());
            }
            let collection = match *stats {
                "summary" if backend == Backend::Wishbone => Collection::SUMMARY,
                "disabled" => Collection::DISABLED,
                _ => {
                    return Err(
                        "use summary or disabled for Wishbone and disabled for references".into(),
                    );
                }
            };
            (
                vec![Trial {
                    case,
                    backend,
                    size,
                    measure: Some((steps, samples)),
                }],
                workers,
                collection,
            )
        }
        _ => {
            return Err(
                "expected --check or --measure CASE SIZE BACKEND WORKERS STEPS SAMPLES STATS"
                    .into(),
            );
        }
    };
    Runtime::setup(RuntimeConfig {
        collection,
        bitwise: true,
        ..Default::default()
    })?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    for trial in trials {
        pool.install(|| execute(&trial))?;
    }
    Ok(())
}

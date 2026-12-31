//! Default to untimed reference checks. Timings require an explicit selection.
#[path = "support/algebra.rs"]
mod algebra;
#[path = "support/batched.rs"]
mod batched;
#[path = "reference/checkpoint.rs"]
mod checkpoint_reference;
#[path = "support/complex_dot.rs"]
mod complex_dot;
#[path = "support/complex_pairs.rs"]
mod complex_pairs;
#[path = "support/complex_reductions.rs"]
mod complex_reductions;
#[path = "support/formats.rs"]
mod formats;
#[path = "support/models.rs"]
mod models;
#[path = "support/movement.rs"]
mod movement;
#[path = "support/operators.rs"]
mod operators;
#[path = "support/runner.rs"]
mod runner;
#[path = "support/transpose.rs"]
mod transposes;

use runner::{Backend, Case, Profile, Size, Trial};
use wishbone::{Result, prelude::*, runtime::*};

fn execute(trial: &Trial) -> Result<()> {
    match trial.case {
        Case::Transpose | Case::Adjoint => transposes::run(trial),
        Case::BatchF64 | Case::BatchComplexF32 | Case::BatchMvF64 | Case::BatchMvComplexF32 => {
            batched::run(trial)
        }
        Case::Add => algebra::add(trial),
        Case::Scale => algebra::scale(trial),
        Case::Sum => algebra::sum(trial),
        Case::Min | Case::Max | Case::Product => algebra::reduce(trial),
        Case::ComplexDotF32 | Case::ComplexDotF64 => complex_dot::run(trial),
        Case::ComplexSumF32
        | Case::ComplexSumF64
        | Case::ComplexProductF32
        | Case::ComplexProductF64
        | Case::ComplexNormF32
        | Case::ComplexNormF64 => complex_reductions::run(trial),
        Case::ComplexAddF32
        | Case::ComplexAddF64
        | Case::ComplexMulF32
        | Case::ComplexMulF64
        | Case::ComplexScaleF32
        | Case::ComplexScaleF64 => complex_pairs::run(trial),
        Case::Dot => algebra::dot(trial),
        Case::DenseF32 | Case::ComplexF32 | Case::ComplexF64 => formats::run(trial),
        Case::Dense | Case::Strided | Case::Family => algebra::multiply(trial),
        Case::Norm | Case::Normalize => algebra::norm(trial),
        Case::MemberDot => algebra::member_products::<1>(trial),
        Case::Cross => algebra::member_products::<3>(trial),
        Case::Sparse => algebra::sparse(trial),
        Case::Contract => algebra::contract(trial),
        Case::Convert => movement::convert(trial),
        Case::Gather => movement::gather(trial),
        Case::AxisSum | Case::AxisMin | Case::AxisMax | Case::AxisProduct => {
            movement::outer_axes(trial)
        }
        Case::MixedSum => movement::mixed_sum(trial),
        Case::Particles => models::particles(trial),
        Case::Field | Case::Stencil | Case::Convolution => models::field(trial),
        Case::Map => models::map(trial),
        Case::Graph => models::graph(trial),
        Case::Checkpoint => models::checkpoint(trial),
    }
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let entry = std::time::Instant::now();
    let args: Vec<_> = std::env::args()
        .skip(1)
        .filter(|a| a != "--bench" && a != "--test")
        .collect();
    let options = args.iter().map(String::as_str).collect::<Vec<_>>();
    let (trials, workers, collection, minimum) = match options.as_slice() {
        [] | ["--check"] => {
            let trials = Case::ALL
                .into_iter()
                .flat_map(|case| {
                    case.backends().iter().map(move |&backend| Trial {
                        case,
                        profile: Profile::Ordered,
                        backend,
                        size: Size::Small,
                        measure: None,
                    })
                })
                .chain(
                    [Profile::Faer, Profile::RustCsr, Profile::RustStencil].map(|profile| Trial {
                        case: Case::Sparse,
                        profile,
                        backend: Backend::Wishbone,
                        size: Size::Small,
                        measure: None,
                    }),
                )
                .chain(
                    [
                        Case::DenseF32,
                        Case::BatchF64,
                        Case::BatchComplexF32,
                        Case::BatchMvF64,
                        Case::BatchMvComplexF32,
                        Case::ComplexF32,
                        Case::ComplexF64,
                        Case::ComplexDotF32,
                        Case::ComplexDotF64,
                        Case::ComplexSumF32,
                        Case::ComplexSumF64,
                        Case::ComplexNormF32,
                        Case::ComplexNormF64,
                    ]
                    .map(|case| Trial {
                        case,
                        profile: Profile::Faer,
                        backend: Backend::Wishbone,
                        size: Size::Small,
                        measure: None,
                    }),
                )
                .chain([Case::Transpose, Case::Adjoint].map(|case| Trial {
                    case,
                    profile: Profile::Transpose,
                    backend: Backend::Rust,
                    size: Size::Small,
                    measure: None,
                }))
                .collect::<Vec<_>>();
            (trials, 2, Collection::SUMMARY, NORMAL)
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
            let (backend, profile) = match *backend {
                "faer"
                    if matches!(
                        case,
                        Case::Dense
                            | Case::DenseF32
                            | Case::BatchF64
                            | Case::BatchComplexF32
                            | Case::BatchMvF64
                            | Case::BatchMvComplexF32
                            | Case::ComplexF32
                            | Case::ComplexF64
                            | Case::ComplexDotF32
                            | Case::ComplexDotF64
                            | Case::ComplexSumF32
                            | Case::ComplexSumF64
                            | Case::ComplexNormF32
                            | Case::ComplexNormF64
                            | Case::Strided
                            | Case::Family
                            | Case::Sparse
                            | Case::Norm
                            | Case::Normalize
                            | Case::Contract
                    ) =>
                {
                    (Backend::Wishbone, Profile::Faer)
                }
                "transpose" if matches!(case, Case::Transpose | Case::Adjoint) => {
                    (Backend::Rust, Profile::Transpose)
                }
                "rust-stencil" if case == Case::Sparse => (Backend::Wishbone, Profile::RustStencil),
                "rust-csr" if case == Case::Sparse => (Backend::Wishbone, Profile::RustCsr),
                "cusparse" | "cusparse-pinned"
                    if cfg!(feature = "cuda") && case == Case::Sparse =>
                {
                    (
                        Backend::Wishbone,
                        if *backend == "cusparse-pinned" {
                            Profile::CuSparsePinned
                        } else {
                            Profile::CuSparse
                        },
                    )
                }
                "cpu" => (Backend::Wishbone, Profile::Cpu),
                "gpu" => (Backend::Wishbone, Profile::Gpu),
                "automatic" => (Backend::Wishbone, Profile::Automatic),
                "gpu-ordered" => (Backend::Wishbone, Profile::GpuOrdered),
                "cublas" | "cublas-reuse" | "cublas-pinned"
                    if cfg!(feature = "cuda")
                        && matches!(
                            case,
                            Case::Dense
                                | Case::DenseF32
                                | Case::BatchF64
                                | Case::BatchComplexF32
                                | Case::BatchMvF64
                                | Case::BatchMvComplexF32
                                | Case::ComplexF32
                                | Case::ComplexF64
                                | Case::ComplexDotF32
                                | Case::ComplexDotF64
                                | Case::ComplexNormF32
                                | Case::ComplexNormF64
                                | Case::Strided
                                | Case::Family
                                | Case::Dot
                                | Case::Norm
                                | Case::Contract
                        ) =>
                {
                    (
                        Backend::Wishbone,
                        if *backend == "cublas" {
                            Profile::CuBlas
                        } else if *backend == "cublas-pinned" {
                            Profile::CuBlasPinned
                        } else {
                            Profile::CuBlasReuse
                        },
                    )
                }
                name => (Backend::parse(name)?, Profile::Ordered),
            };
            if matches!(profile, Profile::Gpu | Profile::GpuOrdered)
                && matches!(case, Case::Graph | Case::Checkpoint)
            {
                return Err("no equivalent GPU implementation in the harness".into());
            }
            let size = Size::parse(size)?;
            if let Size::Matrix(r, c) = size {
                match case {
                    Case::Transpose | Case::Adjoint => {}
                    Case::BatchF64 | Case::BatchComplexF32 | Case::BatchMvF64 | Case::BatchMvComplexF32 if r.saturating_mul(c).saturating_mul(c) <= 16_777_216 => {}
                    _=>return Err("use ROWSxCOLUMNS for transpose or adjoint, or COUNTxSIDE for square batches up to 16777216 entries".into()),
                }
            }
            if matches!(size, Size::Rows(_))
                && !matches!(
                    case,
                    Case::Sparse | Case::Field | Case::Stencil | Case::Convolution | Case::Map
                )
            {
                return Err("use rows=N with sparse or one-dimensional field cases".into());
            }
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
            if matches!(
                profile,
                Profile::Faer | Profile::RustCsr | Profile::RustStencil
            ) && *stats != "disabled"
            {
                return Err("use disabled statistics for the direct CPU reference".into());
            }
            if matches!(
                profile,
                Profile::CuBlas
                    | Profile::CuBlasReuse
                    | Profile::CuBlasPinned
                    | Profile::CuSparse
                    | Profile::CuSparsePinned
            ) && (workers != 1 || *stats != "disabled")
            {
                return Err(
                    "use one host worker and disabled statistics for the direct GPU reference"
                        .into(),
                );
            }
            let partitioned = backend == Backend::Rust
                && !matches!(profile, Profile::Transpose)
                && matches!(
                    case,
                    Case::Map
                        | Case::Field
                        | Case::Stencil
                        | Case::Convolution
                        | Case::ComplexDotF32
                        | Case::ComplexDotF64
                        | Case::ComplexSumF32
                        | Case::ComplexSumF64
                        | Case::ComplexProductF32
                        | Case::ComplexProductF64
                        | Case::ComplexNormF32
                        | Case::ComplexNormF64
                        | Case::ComplexAddF32
                        | Case::ComplexAddF64
                        | Case::ComplexMulF32
                        | Case::ComplexMulF64
                        | Case::ComplexScaleF32
                        | Case::ComplexScaleF64
                        | Case::BatchF64
                        | Case::BatchComplexF32
                        | Case::BatchMvF64
                        | Case::BatchMvComplexF32
                        | Case::Transpose
                        | Case::Adjoint
                        | Case::AxisSum
                        | Case::AxisProduct
                        | Case::AxisMin
                        | Case::AxisMax
                        | Case::MixedSum
                );
            if backend != Backend::Wishbone && !partitioned && workers != 1 {
                return Err("this direct reference is single-threaded".into());
            }
            let (collection, minimum) = match *stats {
                "summary" if backend == Backend::Wishbone => (SUMMARY, NORMAL),
                "critical" if backend == Backend::Wishbone => (SUMMARY, CRITICAL),
                "trace" if backend == Backend::Wishbone => (TRACE, NORMAL),
                "disabled" => (DISABLED, NORMAL),
                _ => {
                    return Err(
                        "use critical, summary, trace or disabled for Wishbone and disabled for references"
                            .into(),
                    );
                }
            };
            (
                vec![Trial {
                    case,
                    backend,
                    size,
                    profile,
                    measure: Some((steps, samples)),
                }],
                workers,
                collection,
                minimum,
            )
        }
        _ => {
            return Err(
                "expected --check or --measure CASE SIZE BACKEND WORKERS STEPS SAMPLES STATS"
                    .into(),
            );
        }
    };
    let profile = trials[0].profile;
    let startup = entry.elapsed().as_nanos();
    let initializing = std::time::Instant::now();
    let config = Runtime::DEFAULT
        .collect(collection)
        .log_from(minimum)
        .bitwise(matches!(profile, Profile::Ordered | Profile::GpuOrdered));
    let bounded = matches!(
        profile,
        Profile::Gpu | Profile::GpuOrdered | Profile::Automatic | Profile::Cpu
    );
    if !cfg!(feature = "cuda") && matches!(profile, Profile::Automatic) {
        config
            .limit(CPU, threads(workers))
            .execute_on(AUTOMATIC)
            .start()?;
    } else if matches!(
        profile,
        Profile::Gpu | Profile::GpuOrdered | Profile::Automatic
    ) {
        config
            .limit(CPU, threads(workers))
            .limit(GPU, devices(1))
            .limit(GPU, percent(70))
            .limit(RAM, gib(8))
            .limit(VRAM, per_device(gib(8)))
            .execute_on(if matches!(profile, Profile::Automatic) {
                AUTOMATIC
            } else {
                Execution::Gpu
            })
            .start()?;
    } else if bounded {
        config
            .limit(CPU, threads(workers))
            .execute_on(CPU)
            .start()?;
    } else {
        config.execute_on(CPU).start()?;
    }
    runner::STARTUP
        .set((startup, initializing.elapsed().as_nanos()))
        .unwrap();
    // A runtime-managed pool owns its team. Entering from a second pool
    // adds an unrelated worker waiting for each submitted dispatch.
    if bounded {
        for trial in trials {
            execute(&trial)?;
        }
        return Ok(());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    for trial in trials {
        pool.install(|| execute(&trial))?;
    }
    Ok(())
}

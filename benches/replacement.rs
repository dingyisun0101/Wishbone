//! Independent end-to-end replay. The caller owns the recurrence and the files.
use std::{hint::black_box, time::Instant};
use wishbone::{
    Result, graph::*, prelude::*, random::generator::Generator, random::*, runtime::*,
    serialization::*, statistics::*,
};
const N: usize = 8193;
type Field = Family<Scalar<Real, F64>, 1>;
fn report(name: &str, step: usize, time: Instant) {
    println!("wishbone,{name},{step},{}", time.elapsed().as_nanos())
}
fn axis(s: &IndexSet) -> Result<Axis> {
    Axis::new(s.members().len(), Some((s, s.members().to_vec())), None)
}
fn check(data: &[u8], x: &dyn Capture, k: usize) -> Result<()> {
    let parts = Dataset::new([("field", x)], Metadata::new())?
        .serialize((Purpose::CHECKPOINT, Compression::UNCOMPRESSED))?
        .parts();
    let actual = parts.regions["field"].bytes();
    let expected = &data[k * N * 8..(k + 1) * N * 8];
    if actual != expected {
        let pos = actual
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len());
        panic!("diverged at step {k}, component {}", pos / 8 + 1)
    }
    Ok(())
}
fn main() -> Result<()> {
    let threads_requested = std::env::args().nth(2).unwrap().parse().unwrap();
    let rt = Runtime::DEFAULT
        .limit(CPU, threads(threads_requested))
        .limit(RAM, gib(8))
        .execute_on(CPU)
        .bitwise(true)
        .start()?;
    if std::env::args().nth(1).as_deref() == Some("--checkpoint") {
        return checkpoint(rt);
    }
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    assert_eq!(data.len(), 130 * N * 8);
    let prep = Instant::now();
    let nodes = IndexSet::new(0..N as i64)?;
    let links = IndexSet::new(0..N as i64)?;
    let edges = (0..N)
        .map(|i| Edge {
            index: links.members()[i].clone(),
            endpoints: [i, (i + 1) % N]
                .map(|j| (nodes.members()[j].clone(), Endpoint::Undirected))
                .to_vec(),
        })
        .collect::<Vec<_>>();
    let g = Graph::<Undirected, Binary>::from_edges(nodes.clone(), edges.iter().cloned())?;
    let mut x: Field = Family::new(
        axis(&nodes)?,
        [],
        Values(
            (0..N)
                .map(|i| Scalar::<Real, F64>::__literal([(i % 37) as f64 / 64.]).unwrap())
                .collect::<Vec<_>>(),
        ),
    )?;
    let minus_quarter = scalar!(Real, F64, -0.25)?;
    report("prepare_ring", 0, prep);
    for step in 0..65 {
        let now = Instant::now();
        let terms: Field = (&g)
            .result_in(NEW_OBJ)
            .map_edges(|pair| {
                pair.endpoint_value(Position(1), &x)
                    .scalar_subtraction(pair.endpoint_value(Position(2), &x))
                    .scalar_multiplication(&minus_quarter)
            })?
            .finish();
        (&mut x)
            .result_in(SAME_OBJ)
            .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
                let y = visit.edge_value(&terms);
                visit
                    .receiver_endpoint_position()
                    .equal(&Position(1))
                    .choose(sum.scalar_addition(&y), sum.scalar_subtraction(&y))
            })?
            .finish();
        report("ring", step, now);
        check(&data, &x, step)?;
    }
    let mut y = Vector::new(
        Axis::new(N, None, None)?,
        Values(
            (1..=N)
                .map(|i| x.read_component(Flat(i)).unwrap())
                .collect::<Vec<_>>(),
        ),
    )?;
    let mut rng = RandomStream::new(Generator::INDEXED_SPLITMIX64.seeded(Seed::fixed(731)))?;
    let half = scalar!(Real, F64, 0.5)?;
    let law = Uniform(
        Included(scalar!(Real, F64, 0.)?),
        Excluded(scalar!(Real, F64, 1.)?),
    );
    let la = Axis::new(N, None, None)?;
    for step in 0..65 {
        if step == 32 {
            let now = Instant::now();
            let snapshot =
                Dataset::new([("y", &y as &dyn Capture), ("rng", &rng)], Metadata::new())?
                    .serialize(Purpose::CHECKPOINT)?;
            report("capture", step, now);
            let now = Instant::now();
            let mut roots = Snapshot::from_parts(snapshot.parts())?
                .deserialize(Roots::ALL, Restore::WORKING)?;
            rng = roots.take("rng")?;
            y = roots.take("y")?;
            report("restore", step, now);
        }
        let now = Instant::now();
        let u = Vector::new(
            la.clone(),
            Random(
                &rng,
                Draw::at(step as u64).coordinates(43u64, Items(0, 1)),
                law,
            ),
        )?;
        (&mut y)
            .result_in(SAME_OBJ)
            .componentwise_addition(&u, Pairing::ALIGNED)?
            .scalar_multiplication(&half)?
            .finish();
        report("stochastic", step, now);
        check(&data, &y, step + 65)?;
    }
    let now = Instant::now();
    let lookup = EndpointMap::new(g, EndpointOrder::ORDERED)?;
    report("prepare_lookup", 0, now);
    let labels = IndexSet::new(0..16i64)?;
    let cat = axis(&labels)?;
    let now = Instant::now();
    let assignments: Family<Index, 1> = Family::new(
        la,
        [],
        Assignments(
            &cat,
            Values((0..N).map(|i| labels.members()[i % 16].clone())),
        ),
    )?;
    let mut h = CountedAssignment::new(assignments, U32, [1])?;
    report("prepare_counts", 0, now);
    let mut ordinals: Vec<_> = (0..N).map(|i| i % 16).collect();
    for step in 0..12 {
        let now = Instant::now();
        for i in 0..N {
            let p = (i * 997) % N;
            black_box(h.replace_member(Flat(p + 1), &labels.members()[(p + step + 1) % 16])?);
        }
        report("replacements", step, now);
        let now = Instant::now();
        let mut counts = [0u32; 16];
        for (i, p) in ordinals.iter_mut().enumerate() {
            *p = (i + step + 1) % 16;
            counts[*p] += 1
        }
        println!("direct,recount,{step},{}", now.elapsed().as_nanos());
        for (i, c) in counts.into_iter().enumerate() {
            assert_eq!(
                h.borrow_histogram().read_component(Canonical([i + 1]))?,
                Scalar::__literal([c])?
            );
        }
        let now = Instant::now();
        for i in 0..256 {
            let e = &edges[(i * 193 + step) % N];
            let found = lookup.edge_at(&e.endpoints)?;
            assert_eq!(found.as_ref(), Some(&e.index));
            black_box(found);
        }
        report("lookup_256", step, now);
        let now = Instant::now();
        for i in 0..256 {
            let e = &edges[(i * 193 + step) % N];
            let found = black_box(&edges)
                .iter()
                .find(|x| x.endpoints == e.endpoints)
                .unwrap();
            assert_eq!(found.index, e.index);
            black_box(found);
        }
        println!("direct,scan_256,{step},{}", now.elapsed().as_nanos());
    }
    eprintln!("workers={threads_requested} memory={:?}", rt.memory_usage());
    Ok(())
}

/// Diagnostic split of the checked checkpoint workload. Supplying a separate
/// byte vector models a caller-owned import. File I/O is outside Wishbone.
fn checkpoint(rt: &Runtime) -> Result<()> {
    use wishbone::serialization::region::ImmutableRegion;
    let factor = scalar!(Real, F64, 2.)?;
    let real = |i: usize| {
        Scalar::<Real, F64>::__literal([f64::from(i32::try_from(i % 73).unwrap())]).unwrap()
    };
    println!(
        "n,mode,sample,capture_ns,supply_ns,verify_ns,rebuild_ns,update_ns,shares_input,shares_import,peak_bytes"
    );
    for n in [13, 8195, 262147] {
        let x = Tensor::new(
            [Axis::new(n, None, None)?],
            Values((0..n).map(real).collect::<Vec<_>>()),
        )?;
        let capture = |t: &Tensor<Real, F64, 1>| {
            Dataset::new([("x", t)], Metadata::new())?.serialize(Purpose::CHECKPOINT)
        };
        let source = capture(&x)?.parts();
        for sample in 0..=11 {
            for imported in [sample % 2 == 0, sample % 2 != 0] {
                let start = Instant::now();
                let mut parts = capture(&x)?.parts();
                let capture_ns = start.elapsed().as_nanos();
                let shares_input = parts.regions["x"].shares_storage(&source.regions["x"]);
                assert!(shares_input);
                let supply_ns = if imported {
                    let start = Instant::now();
                    let owned = parts.regions["x"].bytes().to_vec();
                    parts
                        .regions
                        .insert("x".into(), ImmutableRegion::new(owned));
                    start.elapsed().as_nanos()
                } else {
                    0
                };
                let supplied = parts.regions["x"].clone();
                let start = Instant::now();
                let checked = Snapshot::from_parts(parts)?;
                let verify_ns = start.elapsed().as_nanos();
                let start = Instant::now();
                let mut y = checked
                    .deserialize(Roots::ALL, Restore::WORKING)?
                    .take::<Tensor<Real, F64, 1>>("x")?;
                let rebuild_ns = start.elapsed().as_nanos();
                let readback = capture(&y)?.parts();
                let shares_import = readback.regions["x"].shares_storage(&supplied);
                assert_eq!(readback.regions["x"].bytes(), source.regions["x"].bytes());
                drop(readback);
                drop(supplied);
                drop(checked);
                let start = Instant::now();
                (&mut y)
                    .result_in(SAME_OBJ)
                    .scalar_multiplication(&factor)?
                    .finish();
                let update_ns = start.elapsed().as_nanos();
                let result = capture(&y)?.parts();
                let data = result.regions["x"].bytes();
                assert_eq!(data.len(), n * 8);
                for (i, &pair) in data.as_chunks::<8>().0.iter().enumerate() {
                    assert_eq!(
                        pair,
                        (f64::from(i32::try_from(i % 73).unwrap()) * 2.).to_le_bytes()
                    );
                }
                let mode = if imported { "supplied" } else { "shared" };
                let peak = rt.memory_usage().1;
                println!(
                    "{n},{mode},{sample},{capture_ns},{supply_ns},{verify_ns},{rebuild_ns},{update_ns},{shares_input},{shares_import},{peak}"
                );
            }
        }
    }
    Ok(())
}

//! Stateful calculations restart from identical deterministic inputs per sample.
//! Reference evaluation and result inspection happen outside the timed work.
use crate::runner::*;
use ndarray::{Array1, Array2, Axis as NdAxis, s};
use rayon::prelude::*;
use wishbone::{Result, discrete::*, graph::*, prelude::*, runtime::*, serialization::*};

type Particles = Family<Vector<Real, F64>>;

/// Advance labelled positions from velocities stored in reverse order.
/// The native and ndarray loops know the fixed reversal in advance.
pub fn particles(t: &Trial) -> Result<()> {
    let n = t.extent([5, 16_387, 262_147]);
    let shape = [n, 3];
    let check = |step: usize, position: &dyn Fn(usize) -> f64, sums: [f64; 3]| {
        let mut expected = [0.0; 3];
        for p in 0..n {
            for (j, acc) in expected.iter_mut().enumerate() {
                let x = value(p * 3 + j) + 0.5 * (step as f64) * value((n - 1 - p) * 3 + j);
                assert_eq!(position(3 * p + j), x);
                *acc += x;
            }
        }
        assert_eq!(sums, expected);
    };
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || Ok((native(3 * n), native(3 * n))),
            |(positions, velocity)| {
                let mut total = [0.0; 3];
                for (x, v) in positions
                    .as_chunks_mut::<3>()
                    .0
                    .iter_mut()
                    .zip(velocity.as_chunks::<3>().0.iter().rev())
                {
                    for j in 0..3 {
                        x[j] += v[j] * 0.5;
                        total[j] += x[j];
                    }
                }
                Ok(total)
            },
            |(x, _), sums, i| {
                check(i, &|j| x[j], sums);
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &shape,
            || {
                let array = || Array2::from_shape_vec((n, 3), native(3 * n)).unwrap();
                Ok((array(), array()))
            },
            |(x, v)| {
                x.scaled_add(0.5, &v.slice(s![..;-1,..]));
                Ok(x.sum_axis(NdAxis(0)))
            },
            |(x, _), sums, i| {
                check(i, &|j| x[[j / 3, j % 3]], [sums[0], sums[1], sums[2]]);
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || {
                let set = IndexSet::new(0..i64::try_from(n).unwrap())?;
                let x = Axis::new(n, Some((&set, set.members().to_vec())), Some("particle"))?;
                let v = Axis::new(
                    n,
                    Some((&set, set.members().iter().rev().cloned().collect())),
                    Some("particle"),
                )?;
                let xyz = Axis::new(3, None, Some("component"))?;
                let family =
                    |members| Particles::new(members, xyz.clone(), Values(numbers(3 * n)?));
                Ok((family(x)?, family(v)?, scalar!(Real, F64, 0.5)?))
            },
            |(x, v, dt)| {
                let displacement = (&*v).result_in(NEW_OBJ).scalar_multiplication(dt)?.finish();
                (&mut *x)
                    .result_in(SAME_OBJ)
                    .componentwise_addition(&displacement, Pairing::ALIGNED)?
                    .finish();
                let sums: Vector<Real, F64> = (&*x)
                    .result_in(NEW_OBJ)
                    .reduce(Reduction::SUM, ["particle"])?
                    .finish();
                Ok(sums)
            },
            |(x, _, _), sums, i| {
                let sums = std::array::from_fn(|j| real(sums.read_component(Flat(j + 1)).unwrap()));
                let positions = (&x.as_tensor())
                    .result_in(NEW_OBJ)
                    .execute_on(CPU)
                    .copy()?
                    .finish()
                    .into_storage()
                    .0;
                check(i, &|j| real(positions.read_entry(j + 1).unwrap()), sums);
                Ok(())
            },
        ),
    }
}

/// Synchronous one-dimensional stencil with endpoints held at zero.
pub fn field(t: &Trial) -> Result<()> {
    let combine = |a: f64, b: f64| {
        if t.case == Case::Convolution {
            b * 0.5 + a * 0.5
        } else {
            (a + b) * 0.5
        }
    };
    let n = t.extent([9, 8195, 131_075]);
    let initial = || {
        let mut x = native(n);
        x[0] = 0.;
        x[n - 1] = 0.;
        x
    };
    let reference = |step: usize| {
        let mut x = initial();
        for _ in 0..step {
            let mut old = x[0];
            for i in 1..n - 1 {
                let next = combine(old, x[i + 1]);
                old = x[i];
                x[i] = next;
            }
        }
        x
    };
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok((initial(), vec![0.; n])),
            |(x, next)| {
                let fill = |(j, out): (usize, &mut [f64])| {
                    let start = j * 4096;
                    let left = &x[start..][..out.len()];
                    let right = &x[start + 2..][..out.len()];
                    for ((dst, &a), &b) in out.iter_mut().zip(left).zip(right) {
                        *dst = combine(a, b);
                    }
                };
                if rayon::current_num_threads() > 1 {
                    next[1..n - 1]
                        .par_chunks_mut(4096)
                        .enumerate()
                        .for_each(fill);
                } else {
                    fill((0, &mut next[1..n - 1]));
                }
                std::mem::swap(x, next);
                Ok(())
            },
            |(x, _), (), i| {
                assert_eq!(*x, reference(i));
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok((Array1::from(initial()), Array1::zeros(n))),
            |(x, next)| {
                ndarray::Zip::from(next.slice_mut(s![1..n - 1]))
                    .and(x.slice(s![..n - 2]))
                    .and(x.slice(s![2..]))
                    .for_each(|a, &l, &r| *a = combine(l, r));
                std::mem::swap(x, next);
                Ok(())
            },
            |(x, _), (), i| {
                assert!(x.iter().copied().eq(reference(i)));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                let mut v = numbers(n)?;
                v[0] = scalar!(Real, F64, 0.0)?;
                v[n - 1] = v[0];
                let half = scalar!(Real, F64, 0.5)?;
                let kernel = if t.case == Case::Convolution {
                    Some(Tensor::new([axis(3)?], Values([half, v[0], half]))?)
                } else {
                    None
                };
                Ok((Tensor::new([axis(n)?], Values(v))?, half, kernel))
            },
            |(x, half, kernel)| {
                if t.case == Case::Stencil {
                    (&mut *x)
                        .result_in(SAME_OBJ)
                        .stencil([Boundary::PRESERVE], |x| {
                            x.offset([-1])
                                .scalar_addition(x.offset([1]))
                                .scalar_multiplication(&*half)
                        })?
                        .finish();
                    return Ok(());
                }
                if let Some(k) = kernel {
                    (&mut *x)
                        .result_in(SAME_OBJ)
                        .convolution(k, [(1, Boundary::PRESERVE)])?
                        .finish();
                    return Ok(());
                }
                let range = |start| Selection([AxisSelection::range(start, start + n - 3, 1)]);
                let a: View<_, _, 1> = (&*x).borrow_slice(range(1), Access::READ)?;
                let b: View<_, _, 1> = (&*x).borrow_slice(range(3), Access::READ)?;
                let out = (&a)
                    .result_in(NEW_OBJ)
                    .componentwise_addition(&b, Pairing::ALIGNED)?
                    .scalar_multiplication(half)?
                    .finish();
                x.write_slice(range(2), &out, Conflict::REJECT)
            },
            |(x, _, _), (), i| {
                verify(
                    x.result_in(NEW_OBJ).execute_on(CPU).copy()?.finish(),
                    &reference(i),
                );
                Ok(())
            },
        ),
    }
}

/// A reflection is an involution. Both odd and even trajectories have
/// independent, exact references without convergence to a constant.
pub fn map(t: &Trial) -> Result<()> {
    let n = t.extent([9, 8195, 131_075]);
    let expected = |i: usize| {
        native(n)
            .into_iter()
            .map(|v| if i % 2 == 1 { 0.25 - v } else { v })
            .collect::<Vec<_>>()
    };
    match t.backend {
        Backend::Rust => t.run(
            &[n],
            || Ok(native(n)),
            |x| {
                let fill = |chunk: &mut [f64]| {
                    for v in chunk {
                        *v = 0.25 - *v;
                    }
                };
                if rayon::current_num_threads() > 1 {
                    x.par_chunks_mut(4096).for_each(fill);
                } else {
                    fill(x);
                }
                Ok(())
            },
            |x, (), i| {
                assert_eq!(*x, expected(i));
                Ok(())
            },
        ),
        Backend::Ndarray => t.run(
            &[n],
            || Ok(Array1::from(native(n))),
            |x| {
                x.mapv_inplace(|v| 0.25 - v);
                Ok(())
            },
            |x, (), i| {
                assert!(x.iter().copied().eq(expected(i)));
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &[n],
            || {
                Ok((
                    Tensor::new([axis(n)?], Values(numbers(n)?))?,
                    scalar!(Real, F64, -1.0)?,
                    scalar!(Real, F64, 0.25)?,
                ))
            },
            |(x, k, b)| {
                (&mut *x)
                    .result_in(SAME_OBJ)
                    .map(|v| v.scalar_multiplication(&*k).scalar_addition(&*b))?
                    .finish();
                Ok(())
            },
            |(x, _, _), (), i| {
                verify(
                    x.result_in(NEW_OBJ).execute_on(CPU).copy()?.finish(),
                    &expected(i),
                );
                Ok(())
            },
        ),
    }
}

/// A repeated connection and a zero-weight loop in each independent group
/// of three vertices. Query every incidence of B in the final group.
pub fn graph(t: &Trial) -> Result<()> {
    let n = t.extent([2, 1024, 16_384]);
    let target = 3 * n - 2;
    let shape = [3 * n, 3 * n, 6 * n];
    let expected = [
        (3 * n - 3, 2.),
        (3 * n - 2, -2.),
        (3 * n - 1, 0.),
        (3 * n - 1, 0.),
    ];
    match t.backend {
        Backend::Rust => t.run(
            &shape,
            || {
                let mut records = Vec::with_capacity(6 * n);
                let mut weights = Vec::with_capacity(3 * n);
                for g in 0..n {
                    let a = g * 3;
                    weights.extend([2., -2., 0.]);
                    records.extend([
                        (a, a),
                        (a + 1, a),
                        (a, a + 1),
                        (a + 1, a + 1),
                        (a + 1, a + 2),
                        (a + 1, a + 2),
                    ]);
                }
                Ok((records, weights))
            },
            |(records, weights)| {
                Ok(records
                    .iter()
                    .filter(|&&(v, _)| v == target)
                    .map(|&(_, e)| (e, weights[e]))
                    .collect::<Vec<_>>())
            },
            |_, out, _| {
                assert_eq!(out, expected);
                Ok(())
            },
        ),
        Backend::Wishbone => t.run(
            &shape,
            || {
                let vertices = IndexSet::new(0..i64::try_from(3 * n).unwrap())?;
                let edges = IndexSet::new(0..i64::try_from(3 * n).unwrap())?;
                let mut list = Vec::with_capacity(3 * n);
                let mut labels = Vec::with_capacity(3 * n);
                let v = vertices.members();
                for g in 0..n {
                    let a = g * 3;
                    labels.extend([
                        scalar!(Real, F64, 2.0)?,
                        scalar!(Real, F64, -2.0)?,
                        scalar!(Real, F64, 0.0)?,
                    ]);
                    for j in 0..3 {
                        list.push((
                            edges.members()[a + j].clone(),
                            v[a + usize::from(j == 2)].clone(),
                            v[a + 1].clone(),
                        ));
                    }
                }
                let query = v[target].clone();
                let mut graph = Graph::<Directed, Binary>::from_edges(vertices, list)?;
                let key = AttributeKey::<Real, F64, 1>::new("weight")?;
                let weights = Tensor::new(
                    [Axis::new(
                        3 * n,
                        Some((&edges, edges.members().to_vec())),
                        None,
                    )?],
                    Values(labels),
                )?;
                graph.edit(|r| r.set_attribute(Entity::Edges, key, weights))?;
                Ok((graph, key, query))
            },
            |(graph, key, query)| {
                let weights = (&*graph).attribute(Entity::Edges, *key, Access::READ)?;
                graph
                    .incidences(query, RoleFilter::ALL)?
                    .into_iter()
                    .map(|r| {
                        let w = weights.read_component(ByIndex([&r.edge]))?;
                        Ok((r.edge.clone(), w))
                    })
                    .collect::<Result<Vec<_>>>()
            },
            |(graph, _, _), out, _| {
                assert_eq!(out.len(), expected.len());
                for ((edge, value), (e, w)) in out.into_iter().zip(expected) {
                    assert_eq!(&edge, &graph.records().edges.members()[e]);
                    assert_eq!(real(value), w);
                }
                Ok(())
            },
        ),
        Backend::Ndarray => unreachable!(),
    }
}

/// One in-memory checkpoint, external-parts verification, restoration and first
/// computation. A bare memory copy would omit identity and integrity checks.
pub fn checkpoint(t: &Trial) -> Result<()> {
    let n = t.extent([13, 8195, 262_147]);
    if t.backend == Backend::Rust {
        use crate::checkpoint_reference::Checkpoint;
        use std::sync::Arc;
        return t.run(
            &[n],
            || Ok((Arc::new(native(n)), 2.0)),
            |(x, factor)| {
                let snapshot = Checkpoint::capture(x);
                let mut restored = snapshot.clone().restore().expect("verified checkpoint");
                for v in Arc::make_mut(&mut restored) {
                    *v *= *factor;
                }
                Ok(restored)
            },
            |(input, _), out, _| {
                assert!(!Arc::ptr_eq(input, &out));
                assert_eq!(out.len(), n);
                for i in 0..n {
                    assert_eq!(input[i].to_bits(), value(i).to_bits());
                    assert_eq!(out[i].to_bits(), (value(i) * 2.).to_bits());
                }
                Ok(())
            },
        );
    }
    t.run(
        &[n],
        || {
            Ok((
                Tensor::new([axis(n)?], Values(numbers(n)?))?,
                scalar!(Real, F64, 2.0)?,
            ))
        },
        |(x, factor)| {
            let snapshot =
                Dataset::new([("field", x)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
            let checked = Snapshot::from_parts(snapshot.parts())?;
            let mut data = checked.deserialize(Roots::ALL, Restore::WORKING)?;
            let mut restored = data.take::<Tensor<Real, F64, 1>>("field")?;
            (&mut restored)
                .result_in(SAME_OBJ)
                .scalar_multiplication(factor)?
                .finish();
            Ok(restored)
        },
        |_, out, _| {
            verify(out, &(0..n).map(|i| value(i) * 2.).collect::<Vec<_>>());
            Ok(())
        },
    )
}

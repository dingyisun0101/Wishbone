//! Compare complete mixed-axis reductions across revisions. An independent
//! scan maps each source entry to its output in forward canonical order.
use super::{Engine, Format, Op, Plan, Precision, devices};
use crate::{InputId, Target};
use std::time::Instant;
use zerocopy::IntoBytes;

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn measure_axis_reductions() {
    let device = devices().unwrap()[0];
    let mut engine = Engine::new(0, device.units * 7 / 10, 512 << 20).unwrap();
    for axes in [
        &[(3, true), (131075, false), (4, true)][..],
        &[(4, true), (65539, false), (7, true)],
        &[(16, true), (8193, false), (16, true)],
        &[(3, true), (8193, false), (64, true)],
        &[(3, true), (4099, false), (127, true)],
        &[
            (2, true),
            (3, true),
            (257, false),
            (509, false),
            (2, true),
            (2, true),
        ],
        &[(256, true), (512, false), (8, true)],
        &[(257, false), (17, true), (263, false)],
        &[(2, false), (257, true), (4099, false)],
        &[(4099, false), (128, true), (3, false)],
        &[(1024, true), (1027, false)],
        &[(4099, false), (257, true)],
        &[(4, true), (11, false), (19, true), (2049, false)],
        &[(7, false), (11, true), (1027, false), (17, true)],
        &[(3, true), (16, false), (7, true), (521, false), (8, true)],
    ] {
        let mut sizes = [1usize; 2];
        for &(n, r) in axes {
            sizes[usize::from(r)] *= n;
        }
        let [rows, inner] = sizes;
        let name = axes
            .iter()
            .map(|(n, r)| format!("{n}{}", if *r { 'R' } else { 'F' }))
            .collect::<Vec<_>>()
            .join("x");
        let groups: Vec<_> = (0..rows * inner)
            .map(|i| {
                let mut g = 0;
                let mut step = rows * inner;
                for &(n, r) in axes {
                    step /= n;
                    if !r {
                        g = g * n + (i / step) % n;
                    }
                }
                g
            })
            .collect();
        for op in [Op::Sum, Op::ReduceProduct, Op::Min, Op::Max] {
            let p = Plan {
                format: Format {
                    component: Precision::F64,
                    complex: false,
                },
                op,
                rows,
                inner,
                cols: 1,
                batches: 1,
                library: false,
            };
            let data: Vec<f64> = (0..rows * inner)
                .map(|i| {
                    let v = (i * 13 + i / 23) % 1009;
                    if op == Op::ReduceProduct {
                        if v < 437 { -1. } else { 1. }
                    } else {
                        v as f64 - 321.
                    }
                })
                .collect();
            let mut expected = vec![
                match op {
                    Op::Sum => 0.,
                    Op::ReduceProduct => 1.,
                    Op::Min => f64::INFINITY,
                    _ => f64::NEG_INFINITY,
                };
                rows
            ];
            for (&g, &v) in groups.iter().zip(&data) {
                let s = expected[g];
                expected[g] = match op {
                    Op::Sum => s + v,
                    Op::ReduceProduct => s * v,
                    Op::Min => s.min(v),
                    _ => s.max(v),
                };
            }
            let key = InputId::fresh();
            let mut block = engine.pinned(rows * 8).unwrap();
            let count = if inner > 256 { 11 } else { 31 };
            for round in 0..=9 {
                let t = Instant::now();
                for i in 0..count {
                    let mut out = block.typed::<f64>().unwrap();
                    let (bytes, _) = engine
                        .reduce_axes(
                            p,
                            data.as_bytes(),
                            Target::Locked(&mut out),
                            Some(key.clone()),
                            axes,
                        )
                        .unwrap();
                    assert_eq!(
                        bytes,
                        if round == 0 && i == 0 {
                            data.len() * 8
                        } else {
                            0
                        }
                    );
                    if i + 1 == count {
                        let ns = t.elapsed().as_nanos() / count;
                        assert_eq!(&*out, &expected);
                        if round != 0 {
                            println!("reduce,{op:?},{name},{rows},{inner},{round},{count},{ns}");
                        }
                    }
                    block = out.recycle();
                }
            }
        }
    }
}

// Each shape runs both schedules on the same stream and allocation.
// The last two grids test different dimensions from the tuning sweeps.
#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_axis_schedules() {
    let device = devices().unwrap()[0];
    let mut last = 0;
    for units in [device.units * 7 / 10, device.units / 5] {
        let mut engine = Engine::new(0, units, 512 << 20).unwrap();
        if last == engine.units() {
            continue;
        }
        last = engine.units();
        for (set, rows, counts, widths) in [
            (
                "tune",
                &[129, 513, 1025, 2049, 4099, 8193, 16385][..],
                &[64, 128, 192, 256, 384, 512, 768, 1024, 2048][..],
                &[1, 4, 16][..],
            ),
            (
                "refine",
                &[317, 1543, 3323, 7901],
                &[42, 84, 210, 294, 588, 1008],
                &[1, 3, 7, 21],
            ),
            (
                "check",
                &[769, 2329, 6339, 12773],
                &[48, 96, 240, 432, 720, 1296],
                &[1, 6, 8, 16, 24],
            ),
            (
                "odd",
                &[769, 2329, 6339, 12773],
                &[45, 105, 255, 465, 735, 1035],
                &[1, 5, 15],
            ),
        ] {
            for &n in rows {
                for &k in counts {
                    if n * k > 4_300_000 {
                        continue;
                    }
                    for &width in widths.iter().chain([&k]) {
                        for op in [Op::Sum, Op::ReduceProduct, Op::Min, Op::Max] {
                            let plan = Plan {
                                format: Format {
                                    component: Precision::F32,
                                    complex: false,
                                },
                                op,
                                rows: n,
                                inner: k,
                                cols: 1,
                                batches: 1,
                                library: true,
                            };
                            sample::<f32>(&mut engine, plan, width, set);
                            sample::<f64>(
                                &mut engine,
                                Plan {
                                    format: Format {
                                        component: Precision::F64,
                                        complex: false,
                                    },
                                    ..plan
                                },
                                width,
                                set,
                            );
                        }
                    }
                }
            }
        }
    }
}

fn sample<F>(engine: &mut Engine, plan: Plan, width: usize, set: &str)
where
    F: From<i16> + Into<f64> + Copy + zerocopy::FromBytes + IntoBytes + zerocopy::Immutable,
{
    let Plan {
        op,
        rows: n,
        inner: k,
        ..
    } = plan;
    let axes = [(k / width, true), (n, false), (width, true)];
    let units = engine.units();
    let use_tree = super::Axes::new(plan, &axes).unwrap().use_tree(plan, units);
    // Every intermediate integer is exactly representable in both precisions.
    let mut expected = vec![
        match op {
            Op::Sum => 0,
            Op::ReduceProduct => 1,
            Op::Min => i32::MAX,
            _ => i32::MIN,
        };
        n
    ];
    let mut data = Vec::with_capacity(n * k);
    for _ in 0..k / width {
        for y in &mut expected {
            for _ in 0..width {
                let i = data.len();
                let v = ((i * 13 + i / 23) % 1009) as i16;
                let term = if op == Op::ReduceProduct {
                    if v < 437 { -1 } else { 1 }
                } else {
                    v - 321
                };
                data.push(F::from(term));
                let x = i32::from(term);
                *y = match op {
                    Op::Sum => *y + x,
                    Op::ReduceProduct => *y * x,
                    Op::Min => (*y).min(x),
                    _ => (*y).max(x),
                };
            }
        }
    }
    let key = InputId::fresh();
    let mut block = engine.pinned(n * size_of::<F>()).unwrap();
    let count = 7;
    for round in 0..=6 {
        let mut elapsed = [0; 2];
        for slot in [round % 2, 1 - round % 2] {
            engine.force_mapped_tree = Some(slot == 1);
            let t = Instant::now();
            for i in 0..count {
                let mut out = block.typed::<F>().unwrap();
                let (bytes, _) = engine
                    .reduce_axes(
                        plan,
                        data.as_bytes(),
                        Target::Locked(&mut out),
                        Some(key.clone()),
                        &axes,
                    )
                    .unwrap();
                assert_eq!(
                    bytes,
                    if round == 0 && slot == 0 && i == 0 {
                        data.len() * size_of::<F>()
                    } else {
                        0
                    }
                );
                if i + 1 == count {
                    elapsed[slot] = t.elapsed().as_nanos() / count;
                    assert!(
                        out.iter()
                            .copied()
                            .map(Into::<f64>::into)
                            .eq(expected.iter().copied().map(f64::from)),
                        "{units} {op:?} n={n} k={k} width={width} schedule={slot}"
                    );
                }
                block = out.recycle();
            }
        }
        if round != 0 {
            println!(
                "axes,{units},{:?},{op:?},{n},{k},{width},{round},{count},{},{},{set},{use_tree}",
                plan.format.component, elapsed[0], elapsed[1]
            );
        }
    }
}

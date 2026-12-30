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
    let mut engine = Engine::new(0, device.units * 2 / 5, 512 << 20).unwrap();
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

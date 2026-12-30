//! Compare the direct cuBLAS routines with the ordered product. Each
//! complete submission includes the same synchronous, page-locked readback.
use super::{Engine, Format, Op, Plan, Precision, devices};
use crate::{InputId, Target};
use std::{fmt::Debug, sync::Arc, time::Instant};
use zerocopy::{FromBytes, Immutable, IntoBytes};

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_products() {
    let units = devices().unwrap()[0].units;
    let mut engine = Engine::new(0, units * 2 / 5, 512 << 20).unwrap();
    for rows in [1024, 4099, 16384, 32771, 65536, 65539, 131075] {
        for (cols, widths) in [
            (1, &[1, 4, 12, 16, 32, 64, 128, 256][..]),
            (2, &[12, 32, 128][..]),
            (4, &[12, 32, 128][..]),
            (8, &[12, 32, 128][..]),
        ] {
            for &inner in widths {
                if rows * inner > 20_000_000 || rows * cols > 600_000 {
                    continue;
                }
                let plan = Plan {
                    format: Format {
                        component: Precision::F32,
                        complex: false,
                    },
                    op: Op::Product,
                    rows,
                    inner,
                    cols,
                    batches: 1,
                    library: true,
                };
                measure::<f32>(&mut engine, plan);
                let mut double = plan;
                double.format.component = Precision::F64;
                measure::<f64>(&mut engine, double);
            }
        }
    }
}

fn measure<T>(engine: &mut Engine, mut p: Plan)
where
    T: Copy + Debug + FromBytes + IntoBytes + Immutable + From<i16> + PartialEq,
{
    let Plan {
        rows, inner, cols, ..
    } = p;
    // The exact integer oracle has 17 different rows. No floating
    // reduction order, including FMA, can affect these answers.
    let a = |i| (i % 17usize) as i16 - 8;
    let b = |i| (i % 11usize) as i16 - 5;
    let x: Vec<T> = (0..rows * inner).map(|i| a(i).into()).collect();
    let y: Vec<T> = (0..inner * cols).map(|i| b(i).into()).collect();
    let expected: Vec<T> = (0..17 * cols)
        .map(|i| {
            (0..inner)
                .map(|k| a(i / cols * inner + k) * b(k * cols + i % cols))
                .sum::<i16>()
                .into()
        })
        .collect();
    let expected: Vec<T> = expected.iter().copied().cycle().take(rows * cols).collect();
    let ids = std::array::from_fn(|_| {
        Some(InputId {
            generation: Arc::new(()),
            region: [0; 4],
        })
    });
    let mut block = engine.pinned(rows * cols * size_of::<T>()).unwrap();
    let paths = if cols == 1 { 3 } else { 2 };
    let count = (32_000_000 / (rows * inner + rows * cols)).clamp(8, 64);
    for round in 0..=9 {
        let mut ns = [0; 3];
        for offset in 0..paths {
            let path = (round + offset) % paths;
            p.library = path != 0;
            engine.force_gemm = path == 1;
            let start = Instant::now();
            for iter in 0..count {
                let mut out = block.typed::<T>().unwrap();
                let (used, upload) = engine
                    .run_cached(
                        p,
                        x.as_bytes(),
                        y.as_bytes(),
                        Target::Locked(&mut out),
                        ids.clone(),
                    )
                    .unwrap();
                assert_eq!(used, p.library);
                if round != 0 || iter != 0 {
                    assert_eq!(upload, 0);
                }
                if iter + 1 == count {
                    ns[path] = start.elapsed().as_nanos() / count as u128;
                    assert_eq!(&*out, &expected);
                }
                block = out.recycle();
            }
        }
        if round != 0 {
            println!(
                "product,{:?},{rows},{inner},{cols},{round},{count},{},{},{}",
                p.format.component, ns[0], ns[1], ns[2]
            );
        }
    }
}

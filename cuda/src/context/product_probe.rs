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
                measure::<f32>(&mut engine, plan, false);
                let mut double = plan;
                double.format.component = Precision::F64;
                measure::<f64>(&mut engine, double, false);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_ordered_products() {
    let units = devices().unwrap()[0].units;
    let mut engine = Engine::new(0, units * 2 / 5, 512 << 20).unwrap();
    println!("ratio,{}", devices().unwrap()[0].fp32_to_fp64);
    for (rows, inner, cols) in [
        (2, 2, 2),
        (3, 3, 3),
        (4, 4, 4),
        (8, 8, 8),
        (16, 16, 16),
        (64, 65, 64),
        (2, 1025, 2),
        (16, 16, 32),
        (31, 33, 63),
        (64, 64, 64),
        (128, 128, 128),
        (192, 192, 192),
        (256, 256, 256),
        (257, 257, 257),
        (384, 384, 384),
        (385, 386, 386),
        (512, 512, 512),
        (768, 768, 768),
        (33, 256, 2049),
        (2049, 256, 33),
        (4099, 128, 64),
        (4096, 256, 128),
        (257, 16, 512),
        (1024, 32, 512),
        (512, 65, 513),
        (1024, 512, 256),
        (512, 768, 64),
        (256, 512, 1024),
        (768, 256, 768),
        (1024, 1024, 1024),
        (64, 512, 64),
        (128, 512, 128),
        (32, 1024, 32),
        (256, 1024, 256),
        (4096, 1024, 64),
        (64, 1024, 4096),
        (1024, 1024, 512),
        (1024, 2048, 256),
        (256, 4096, 256),
        (64, 8192, 128),
        (32, 4096, 2048),
        (32, 32, 16384),
        (16384, 32, 32),
        (512, 512, 16),
        (32, 512, 32),
        (256, 512, 32),
        (64, 128, 512),
        (65, 256, 1025),
        (64, 64, 1024),
        (192, 256, 384),
        (128, 96, 1024),
        (255, 513, 255),
    ] {
        let mut p = Plan {
            format: Format {
                component: Precision::F32,
                complex: false,
            },
            op: Op::Product,
            rows,
            inner,
            cols,
            batches: 1,
            library: false,
        };
        measure::<f32>(&mut engine, p, true);
        p.format.component = Precision::F64;
        measure::<f64>(&mut engine, p, true);
    }
}

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_complex_products() {
    let units = devices().unwrap()[0].units;
    for limit in [units * 2 / 5, units / 5] {
        let mut engine = Engine::new(0, limit, 512 << 20).unwrap();
        println!("units,{}", engine.units());
        let shapes = [
            (3, 3, 3),
            (16, 16, 16),
            (31, 33, 63),
            (32, 32, 32),
            (64, 64, 64),
            (64, 65, 64),
            (96, 96, 96),
            (128, 128, 128),
            (128, 129, 131),
            (192, 192, 192),
            (256, 256, 256),
            (257, 257, 257),
            (384, 384, 384),
            (384, 385, 387),
            (512, 512, 512),
            (768, 768, 768),
            (33, 256, 2049),
            (2049, 256, 33),
            (4099, 128, 64),
            (257, 16, 512),
            (1024, 32, 512),
            (512, 65, 513),
            (1024, 512, 256),
            (512, 768, 64),
            (256, 512, 1024),
            (64, 512, 64),
            (128, 512, 128),
            (32, 1024, 32),
            (256, 1024, 256),
            (256, 4096, 256),
            (512, 512, 16),
            (256, 512, 32),
            (64, 128, 512),
            (65, 256, 1025),
            (64, 64, 1024),
            (192, 256, 384),
            (128, 96, 1024),
            (255, 513, 255),
            // Validation shapes kept separate from initial calibration.
            // Include aligned squares, narrow sides and partial tiles.
            (5, 7, 9),
            (15, 97, 32),
            (32, 96, 127),
            (63, 63, 65),
            (63, 95, 77),
            (80, 80, 80),
            (96, 97, 101),
            (104, 152, 120),
            (112, 112, 112),
            (127, 129, 131),
            (128, 256, 128),
            (128, 1024, 128),
            (129, 257, 129),
            (144, 144, 144),
            (160, 160, 160),
            (180, 360, 180),
            (192, 288, 192),
            (224, 224, 224),
            (241, 319, 241),
            (272, 288, 304),
            (320, 320, 320),
            (352, 512, 128),
            (383, 383, 383),
            (400, 400, 400),
            (511, 257, 513),
            (640, 640, 640),
            (32, 192, 512),
            (512, 192, 32),
            (31, 256, 256),
            (256, 256, 31),
            (128, 64, 640),
            (97, 768, 384),
            (384, 768, 97),
            (2048, 256, 64),
            (72, 312, 768),
            (48, 256, 48),
            (64, 2048, 64),
            (256, 2048, 96),
        ];
        // A further grid for checking the revised selector. Vary the
        // output count independently from the contraction length.
        let grid = [24, 56, 100, 136, 208, 288].into_iter().flat_map(|h| {
            [
                (h, 3 * h / 2 + 1, 2 * h - 1),
                (h, 384, h),
                (h + 3, 512, h - 1),
                (h, 1025, h),
                (4 * h, 64, h / 2),
                (2 * h, 250, h / 2),
            ]
        });
        for (rows, inner, cols) in shapes.into_iter().chain(grid) {
            let mut p = Plan {
                format: Format {
                    component: Precision::F32,
                    complex: true,
                },
                op: Op::Product,
                rows,
                inner,
                cols,
                batches: 1,
                library: false,
            };
            measure::<f32>(&mut engine, p, true);
            p.format.component = Precision::F64;
            measure::<f64>(&mut engine, p, true);
        }
    }
}

fn measure<T>(engine: &mut Engine, mut p: Plan, tiles: bool)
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
    let parts = if p.format.complex { 2 } else { 1 };
    let len = rows * cols * parts;
    let x: Vec<T> = (0..rows * inner * parts).map(|i| a(i).into()).collect();
    let y: Vec<T> = (0..inner * cols * parts).map(|i| b(i).into()).collect();
    let expected: Vec<T> = (0..17 * cols * parts)
        .map(|i| {
            let cell = i / parts;
            let sum = (0..inner)
                .map(|k| {
                    let u = (cell / cols * inner + k) * parts;
                    let v = (k * cols + cell % cols) * parts;
                    i32::from(if parts == 1 {
                        a(u) * b(v)
                    } else if i.is_multiple_of(2) {
                        a(u) * b(v) - a(u + 1) * b(v + 1)
                    } else {
                        a(u) * b(v + 1) + a(u + 1) * b(v)
                    })
                })
                .sum::<i32>();
            i16::try_from(sum).unwrap().into()
        })
        .collect();
    let expected: Vec<T> = expected.iter().copied().cycle().take(len).collect();
    let ids = std::array::from_fn(|_| {
        Some(InputId {
            generation: Arc::new(()),
            region: [0; 4],
        })
    });
    let mut block = engine.pinned(len * size_of::<T>()).unwrap();
    let paths = if cols == 1 || tiles { 3 } else { 2 };
    let count = if p.format.complex {
        (120_000_000 / (rows * inner * cols)).clamp(1, 48)
    } else if tiles {
        (500_000_000 / (rows * inner * cols)).clamp(3, 48)
    } else {
        (32_000_000 / (rows * inner + rows * cols)).clamp(8, 64)
    };
    for round in 0..=9 {
        let mut ns = [0; 3];
        for offset in 0..paths {
            let path = (round + offset) % paths;
            p.library = if tiles { path == 1 } else { path != 0 };
            engine.force_tiles = tiles.then_some(path == 2);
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

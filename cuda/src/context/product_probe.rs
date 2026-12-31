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
    let mut engine = Engine::new(0, units * 7 / 10, 512 << 20).unwrap();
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
    let mut engine = Engine::new(0, units * 7 / 10, 512 << 20).unwrap();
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
    for limit in [units * 7 / 10, units / 5] {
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

/// Compare matched matrix pairs at fixed and irregular dimensions. Vary
/// both the number of members and the GPU allocation.
#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_batched_products() {
    let units = devices().unwrap()[0].units;
    for limit in [units * 7 / 10, units / 5] {
        let mut engine = Engine::new(0, limit, 512 << 20).unwrap();
        let regular = [2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
            .into_iter()
            .map(|s| ((131072 / (s * s)).max(3) + 1, s, s, s));
        for (batches, rows, inner, cols) in regular.chain([
            (3, 3, 3, 3),
            (65, 3, 3, 3),
            (32771, 3, 3, 3),
            (256, 3, 4, 3),
            (3, 8, 8, 8),
            (33, 8, 8, 8),
            (33, 16, 16, 16),
            (17, 32, 32, 32),
            (31, 7, 23, 9),
            (512, 11, 12, 16),
            (257, 15, 17, 19),
            (2, 32, 64, 32),
            (115, 17, 129, 63),
            (57, 65, 33, 35),
            (4, 64, 64, 64),
            (33, 96, 97, 99),
            (8, 128, 128, 128),
            (11, 32, 256, 256),
            (11, 256, 256, 32),
            (17, 48, 512, 63),
            (3, 256, 64, 256),
            (3, 127, 256, 129),
            (2, 256, 256, 256),
            // Additional shapes for checking the selection rule.
            (129, 2, 7, 4),
            (131071, 2, 2, 2),
            (2049, 9, 9, 9),
            (59, 21, 17, 31),
            (113, 32, 48, 64),
            (33, 48, 64, 48),
            (32, 72, 71, 69),
            (25, 111, 112, 97),
            (6, 101, 63, 103),
            (7, 160, 160, 160),
            (11, 65, 193, 96),
            (3, 192, 128, 255),
            (13, 95, 257, 99),
            (45, 31, 65, 33),
            (4, 17, 29, 63),
            (2, 256, 97, 32),
            // Separate validation grid, chosen after fitting the policy.
            (17, 21, 151, 59),
            (41, 24, 128, 55),
            (33, 16, 159, 48),
            (57, 12, 33, 35),
            (19, 23, 87, 31),
            (4, 127, 119, 32),
            (7, 128, 33, 29),
            (2, 111, 97, 99),
            (96, 8, 13, 11),
            (1027, 6, 5, 6),
            (2047, 4, 4, 4),
            (3, 33, 48, 35),
            (2, 65, 95, 67),
            (16, 112, 112, 111),
            (5, 129, 127, 129),
            (9, 192, 96, 121),
        ]) {
            for complex in [false, true] {
                let mut p = Plan {
                    format: Format {
                        component: Precision::F32,
                        complex,
                    },
                    op: Op::Product,
                    rows,
                    inner,
                    cols,
                    batches,
                    library: true,
                };
                let tiles = rows >= 32 && cols >= 32 && inner >= 32;
                measure::<f32>(&mut engine, p, tiles);
                p.format.component = Precision::F64;
                measure::<f64>(&mut engine, p, tiles);
            }
        }
    }
}

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_matrix_vectors() {
    let units = devices().unwrap()[0].units;
    for limit in [units * 7 / 10, units / 5] {
        let mut engine = Engine::new(0, limit, 512 << 20).unwrap();
        let sizes = [
            2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
        ];
        let large = sizes
            .into_iter()
            .map(|s| ((1_048_576 / (s * s)).max(2) + 1, s, s));
        let small = sizes
            .into_iter()
            .map(|s| ((65_536 / (s * s)).max(2) + 1, s, s));
        for (batches, rows, inner) in large.chain(small).chain([
            (5, 3, 4),
            (32771, 3, 3),
            (513, 48, 49),
            (65537, 3, 5),
            (2049, 6, 97),
            (2049, 65, 3),
            (64, 31, 512),
            (64, 512, 31),
            (8, 97, 1024),
            (8, 1024, 97),
            (4, 64, 2048),
            (4, 2048, 64),
            (511, 4, 256),
            (23, 144, 321),
            (32771, 8, 8),
            // Check the row-length cutoffs on additional rectangular cases.
            (2, 3, 4),
            (61, 23, 9),
            (170, 11, 12),
            (33, 91, 91),
            (69, 16, 13),
            (27, 7, 15),
            (807, 17, 17),
            (151, 93, 24),
            (13457, 3, 8),
            (2107, 18, 5),
            (711, 28, 25),
            (151, 63, 47),
            (8191, 16, 8),
            (1103, 7, 128),
            (13, 1023, 31),
            (851, 16, 32),
        ]) {
            for complex in [false, true] {
                let mut plan = Plan {
                    format: Format {
                        component: Precision::F32,
                        complex,
                    },
                    op: Op::Product,
                    rows,
                    inner,
                    cols: 1,
                    batches,
                    library: true,
                };
                measure::<f32>(&mut engine, plan, false);
                plan.format.component = Precision::F64;
                measure::<f64>(&mut engine, plan, false);
            }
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
    let batches = p.batches;
    let len = batches * rows * cols * parts;
    let x: Vec<T> = (0..batches * rows * inner * parts)
        .map(|i| a(i).into())
        .collect();
    let y: Vec<T> = (0..batches * inner * cols * parts)
        .map(|i| b(i).into())
        .collect();
    // The right matrix repeats after eleven members. Combine that
    // period with the seventeen possible left rows to check every cell.
    let period = 17 * cols * parts;
    let expected: Vec<T> = (0..batches.min(11) * period)
        .map(|i| {
            let batch = i / period;
            let cell = (i % period) / parts;
            let sum = (0..inner)
                .map(|k| {
                    let u = (cell / cols * inner + k) * parts;
                    let v = ((batch * inner + k) * cols + cell % cols) * parts;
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
    let expected: Vec<T> = (0..len)
        .map(|i| {
            let batch = i / (rows * cols * parts);
            expected[(batch % 11) * period + i % period]
        })
        .collect();
    let ids = std::array::from_fn(|_| {
        Some(InputId {
            generation: Arc::new(()),
            region: [0; 4],
        })
    });
    let mut block = engine.pinned(len * size_of::<T>()).unwrap();
    let paths = if (cols == 1 && batches == 1) || tiles {
        3
    } else {
        2
    };
    let count = if batches > 1 {
        (8_388_608 / (len * size_of::<T>())).clamp(1, 19)
    } else if p.format.complex {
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
        if round != 0 && batches > 1 {
            println!(
                "batch,{},{:?},{},{batches},{rows},{inner},{cols},{round},{count},{},{},{}",
                engine.units(),
                p.format.component,
                p.format.complex,
                ns[0],
                ns[1],
                ns[2]
            );
        } else if round != 0 {
            println!(
                "product,{:?},{rows},{inner},{cols},{round},{count},{},{},{}",
                p.format.component, ns[0], ns[1], ns[2]
            );
        }
    }
}

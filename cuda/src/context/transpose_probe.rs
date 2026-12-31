//! Paired transpose and adjoint paths on the same resident input.
//! The timed region includes the full download to pinned memory.
use super::{Engine, Format, Op, Plan, Precision, devices};
use crate::{InputId, Target};
use std::{sync::Arc, time::Instant};

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_transposes() {
    let units = devices().unwrap()[0].units;
    for limit in [units * 7 / 10, units / 5] {
        let mut engine = Engine::new(0, limit, 512 << 20).unwrap();
        println!("units,{}", engine.units());
        for (rows, inner, batches) in [
            (3, 4, 8192),
            (16, 16, 512),
            (31, 33, 256),
            (32, 32, 1024),
            (33, 65, 512),
            (63, 63, 1),
            (64, 64, 1),
            (129, 131, 1),
            (256, 256, 1),
            (257, 259, 1),
            (511, 513, 1),
            (512, 512, 1),
            (768, 768, 1),
            (1024, 1024, 1),
            (1025, 1027, 1),
            (1025, 1027, 2),
            (2048, 2048, 1),
            (16, 65536, 1),
            (65536, 16, 1),
            (32, 32768, 1),
            (32768, 32, 1),
            (128, 8192, 1),
            (8192, 128, 1),
            (255, 4097, 1),
            (4097, 255, 1),
        ] {
            for component in [Precision::F32, Precision::F64] {
                for complex in [false, true] {
                    measure(
                        &mut engine,
                        Plan {
                            format: Format { component, complex },
                            op: if complex { Op::Adjoint } else { Op::Transpose },
                            rows,
                            inner,
                            cols: 1,
                            batches,
                            library: false,
                        },
                    );
                }
            }
        }
    }
}

fn measure(engine: &mut Engine, plan: Plan) {
    let Plan {
        rows,
        inner: cols,
        batches,
        format,
        ..
    } = plan;
    let width = format.width();
    let len = rows * cols * batches * width;
    // Exercise arbitrary component bits, including non-finite encodings.
    let input = (0..len)
        .map(|i| (i ^ i.wrapping_mul(31) ^ (i >> 11) ^ (i >> 17)) as u8)
        .collect::<Vec<_>>();
    let mut expected = vec![0u8; len];
    for (src, dst) in input
        .chunks_exact(rows * cols * width)
        .zip(expected.chunks_exact_mut(rows * cols * width))
    {
        for (i, cell) in dst.chunks_exact_mut(width).enumerate() {
            let j = (i % rows * cols + i / rows) * width;
            cell.copy_from_slice(&src[j..j + width]);
            if format.complex {
                cell[width - 1] ^= 128;
            }
        }
    }
    let keys = [
        Some(InputId {
            generation: Arc::new(()),
            region: [0; 4],
        }),
        None,
    ];
    let mut block = engine.pinned(len).unwrap();
    let count = ((4 << 20) / len).clamp(1, 48);
    for round in 0..=11 {
        let mut times = [0; 2];
        for order in 0..2 {
            let tiled = (round + order) % 2;
            engine.force_tiles = Some(tiled != 0);
            let start = Instant::now();
            for step in 0..count {
                let mut y = block.typed::<u8>().unwrap();
                let (blas, upload) = engine
                    .run_cached(plan, &input, &[], Target::Locked(&mut y), keys.clone())
                    .unwrap();
                assert!(!blas);
                if round != 0 || step != 0 {
                    assert_eq!(upload, 0);
                }
                if step + 1 == count {
                    times[tiled] = start.elapsed().as_nanos() / count as u128;
                    if *y != *expected {
                        let slot = y.iter().zip(&expected).position(|(a, b)| a != b).unwrap()
                            / width
                            * width;
                        panic!(
                            "{plan:?} tiled {tiled} mismatch at byte {slot}, got {:02x?}, expected {:02x?}",
                            &y[slot..slot + width],
                            &expected[slot..slot + width]
                        );
                    }
                }
                block = y.recycle();
            }
        }
        if round != 0 {
            println!(
                "transpose,{:?},{},{rows},{cols},{batches},{round},{count},{},{}",
                format.component, format.complex, times[0], times[1]
            );
        }
    }
}

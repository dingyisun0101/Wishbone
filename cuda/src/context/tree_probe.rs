//! A/B comparison of scalar reduction trees on the same resident input.
//! A bitwise mismatch invalidates the comparison.
use super::{Engine, Format, Op, Plan, Precision, devices};
use crate::{InputId, Target};
use std::time::Instant;
use zerocopy::IntoBytes;

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_scalar_trees() {
    let units = devices().unwrap()[0].units;
    for limit in [units * 7 / 10, units / 5] {
        let mut engine = Engine::new(0, limit, 512 << 20).unwrap();
        for component in [Precision::F32, Precision::F64] {
            for complex in [false, true] {
                let format = Format { component, complex };
                for n in [
                    256, 257, 4095, 4096, 4097, 65_539, 262_144, 262_147, 1_048_579, 2_097_179,
                ] {
                    for op in [Op::Sum, Op::ColumnSum, Op::ReduceProduct, Op::Inner] {
                        compare(&mut engine, format, n, op);
                    }
                    if complex {
                        compare(&mut engine, format, n, Op::InnerLeft);
                        compare(&mut engine, format, n, Op::InnerRight);
                    }
                }
            }
        }
    }
}
fn compare(engine: &mut Engine, format: Format, n: usize, op: Op) {
    let plan = Plan {
        format,
        op,
        rows: 1,
        inner: n,
        cols: 1,
        batches: 1,
        library: false,
    };
    let parts = if format.complex { 2 } else { 1 };
    let values = |i: usize| {
        let value = (((i * 17) ^ (i / 7) ^ (i / 11)) % 113) as f64 - 56.;
        if op == Op::ReduceProduct {
            let real = if i.is_multiple_of(parts) { 1. } else { 0. };
            real + value / 131072.
        } else {
            value / 71.
        }
    };
    let x = match format.component {
        Precision::F32 => (0..n * parts)
            .map(|i| values(i) as f32)
            .collect::<Vec<_>>()
            .as_bytes()
            .to_vec(),
        Precision::F64 => (0..n * parts)
            .map(values)
            .collect::<Vec<_>>()
            .as_bytes()
            .to_vec(),
        _ => unreachable!(),
    };
    let y = if matches!(op, Op::Inner | Op::InnerLeft | Op::InnerRight) {
        let mut y = x.clone();
        y.rotate_left(13 * format.width());
        y
    } else {
        Vec::new()
    };
    let keys = [Some(InputId::fresh()), (!y.is_empty()).then(InputId::fresh)];
    let mut block = engine.pinned(format.width()).unwrap();
    let steps = if n < 4096 {
        17
    } else if n > 1_048_579 {
        31
    } else {
        61
    };
    let mut reference = None;
    for round in 0..=11 {
        let mut elapsed = [0u128; 2];
        for order in 0..2 {
            let i = (order + round) % 2;
            engine.force_scalar_tree = Some(i != 0);
            let start = Instant::now();
            for step in 0..steps {
                let mut out = block.typed::<u8>().unwrap();
                let (blas, uploaded) = engine
                    .run_cached(plan, &x, &y, Target::Locked(&mut out), keys.clone())
                    .unwrap();
                assert!(!blas);
                if round != 0 || step != 0 {
                    assert_eq!(uploaded, 0);
                }
                if step + 1 == steps {
                    elapsed[i] = start.elapsed().as_nanos() / steps;
                    assert_eq!(
                        reference.get_or_insert_with(|| out.to_vec()).as_slice(),
                        &*out,
                        "{plan:?}"
                    );
                }
                block = out.recycle();
            }
        }
        if round > 0 {
            println!(
                "tree,{},{:?},{},{:?},{n},{steps},{round},{},{}",
                engine.units(),
                format.component,
                format.complex,
                op,
                elapsed[0],
                elapsed[1]
            );
        }
    }
}

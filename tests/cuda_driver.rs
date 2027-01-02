//! Direct checks of driver calls under a bounded hardware partition.
#![cfg(feature = "cuda")]
use wishbone_cuda::*;
use zerocopy::IntoBytes;

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn driver() {
    let device = devices().unwrap()[0];
    let mut e = Engine::new(0, device.units * 7 / 10, 512 << 20).unwrap();
    let format = Format {
        component: Precision::F64,
        complex: false,
    };
    let mut p = Plan {
        format,
        op: Op::Add,
        rows: 2,
        inner: 3,
        cols: 2,
        batches: 1,
        library: true,
    };
    let a = [1f64, 2., 3., 4., 5., 6.];
    let b = [-1f64, 0., 1., 2., 3., 4.];
    let mut z = [0f64; 6];
    assert!(
        !e.run(p, a.as_bytes(), b.as_bytes(), z.as_mut_bytes())
            .unwrap()
    );
    assert_eq!(z, [0., 2., 4., 6., 8., 10.]);
    p.op = Op::Product;
    let mut c = [0f64; 4];
    assert!(
        e.run(p, a.as_bytes(), b.as_bytes(), c.as_mut_bytes())
            .unwrap()
    );
    assert_eq!(c, [10., 16., 19., 34.]);
    // cuBLAS sees a transposed rectangular matrix. Conjugating that
    // transpose would reverse the imaginary coefficients in both rows.
    macro_rules! check_column {
        ($t:ty, $precision:ident) => {{
            let product = Plan {
                format: Format {
                    component: Precision::$precision,
                    complex: true,
                },
                cols: 1,
                ..p
            };
            let matrix: [[$t; 2]; 6] =
                [[1., 1.], [2., 0.], [0., 0.], [0., 0.], [0., -1.], [3., 0.]];
            let vector: [[$t; 2]; 3] = [[2., 0.], [0., 1.], [1., 1.]];
            let mut out = [[0. as $t; 2]; 2];
            assert!(
                e.run(
                    product,
                    matrix.as_bytes(),
                    vector.as_bytes(),
                    out.as_mut_bytes()
                )
                .unwrap()
            );
            assert_eq!(out, [[2., 4.], [4., 3.]]);
        }};
    }
    check_column!(f32, F32);
    check_column!(f64, F64);
    p.library = false;
    let mut custom = [0f64; 4];
    assert!(
        !e.run(p, a.as_bytes(), b.as_bytes(), custom.as_mut_bytes())
            .unwrap()
    );
    assert_eq!(custom, c);
    let ids = std::array::from_fn(|_| {
        Some(InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        })
    });
    let mut z = [0f64; 4];
    let sizes = [a.as_bytes().len(), b.as_bytes().len()];
    assert_eq!(
        e.resident(p, sizes, z.as_mut_bytes(), ids.clone()).unwrap(),
        None
    );
    assert_eq!(z, [0.; 4]);
    let mut fresh = Vec::<f64>::with_capacity(4);
    assert!(matches!(
        e.resident(p, sizes, (&mut fresh, 3), ids.clone()),
        Err(Failure::Invalid)
    ));
    assert!(fresh.is_empty());
    assert_eq!(
        e.resident(p, sizes, (&mut fresh, 4), ids.clone()).unwrap(),
        None
    );
    assert!(fresh.is_empty());
    let (_, uploaded) = e
        .run_cached(p, a.as_bytes(), b.as_bytes(), z.as_mut_bytes(), ids.clone())
        .unwrap();
    assert_eq!(uploaded, 96);
    z.fill(-1.);
    assert_eq!(
        e.resident(p, sizes, z.as_mut_bytes(), ids.clone()).unwrap(),
        Some(false)
    );
    assert_eq!(z, c);
    let original = fresh.as_ptr();
    assert_eq!(
        e.resident(p, sizes, (&mut fresh, 4), ids.clone()).unwrap(),
        Some(false)
    );
    assert_eq!(fresh.as_ptr(), original);
    assert_eq!(fresh, c);
    assert!(matches!(
        e.resident(p, sizes, (&mut fresh, 4), ids.clone()),
        Err(Failure::Invalid)
    ));
    assert_eq!(fresh, c);
    let mut shifted = ids;
    shifted[1].as_mut().unwrap().region[0] = 1;
    assert_eq!(
        e.resident(p, sizes, z.as_mut_bytes(), shifted).unwrap(),
        None
    );
    assert_eq!(z, c);
    let bad = Plan {
        format: Format {
            component: Precision::Integer {
                bits: 8,
                signed: true,
            },
            complex: false,
        },
        op: Op::Add,
        ..p
    };
    let mut result = Vec::<i8>::with_capacity(6);
    assert!(matches!(
        e.run_cached(bad, &[127; 6], &[1; 6], (&mut result, 6), [None, None]),
        Err(Failure::Arithmetic { index: 0, .. })
    ));
    assert!(result.is_empty());
    e.run_cached(bad, &[40; 6], &[2; 6], (&mut result, 6), [None, None])
        .unwrap();
    assert_eq!(result, [42; 6]);
    let binary = Encoding::Binary {
        exponent: 11,
        fraction: 52,
        finite_only: false,
    };
    for route in [
        Gather::Positions(&[0, 6]),
        Gather::Strides(&[[2, 6]]),
        Gather::Strides(&[[u32::MAX, 0], [u32::MAX, 0], [5, 0]]),
        Gather::Strides(&[[0, 0]]),
    ] {
        assert!(matches!(
            e.gather(binary, binary, a.as_bytes(), c.as_mut_bytes(), 1, route),
            Err(Failure::Invalid)
        ));
        assert_eq!(c, [10., 16., 19., 34.]);
    }
    e.gather(
        binary,
        binary,
        a.as_bytes(),
        c.as_mut_bytes(),
        2,
        Gather::Positions(&[2, 0]),
    )
    .unwrap();
    assert_eq!(c, [5., 6., 1., 2.]);
    p.op = Op::Add;
    let mut result = [0.; 6];
    let (_, _, generation) = e
        .run_retained(
            p,
            a.as_bytes(),
            b.as_bytes(),
            result.as_mut_bytes(),
            [None, None],
        )
        .unwrap();
    let mut scaled = [0f64; 6];
    p.op = Op::Multiply;
    let (_, uploaded) = e
        .run_cached(
            p,
            result.as_bytes(),
            [2f64].as_bytes(),
            scaled.as_mut_bytes(),
            [Some(generation), None],
        )
        .unwrap();
    assert_eq!(uploaded, 8);
    assert_eq!(scaled, [0., 4., 8., 12., 16., 20.]);
    // A conversion in a disjoint interval preserves a pending output.
    let (_, _, generation) = e
        .run_retained(
            p,
            a.as_bytes(),
            [2f64].as_bytes(),
            result.as_mut_bytes(),
            [None, None],
        )
        .unwrap();
    e.convert(binary, binary, b.as_bytes(), scaled.as_mut_bytes())
        .unwrap();
    let (_, uploaded) = e
        .run_cached(
            p,
            result.as_bytes(),
            [2f64].as_bytes(),
            scaled.as_mut_bytes(),
            [Some(generation), None],
        )
        .unwrap();
    assert_eq!(uploaded, 8);
    assert_eq!(scaled, [4., 8., 12., 16., 20., 24.]);
    p.op = Op::Add;
    let left = InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    let mut order: std::sync::Arc<[usize]> = [2, 0, 1].into();
    let (_, upload, right) = e
        .run_aligned(
            p,
            a.as_bytes(),
            b.as_bytes(),
            result.as_mut_bytes(),
            [Some(left.clone()), None],
            Some(&order),
        )
        .unwrap();
    assert_eq!(upload, 96 + 24);
    assert_eq!(result, [4., 6., 2., 4., 6., 8.]);
    let (_, upload, _) = e
        .run_aligned(
            p,
            a.as_bytes(),
            result.as_bytes(),
            scaled.as_mut_bytes(),
            [Some(left.clone()), Some(right.clone())],
            Some(&order),
        )
        .unwrap();
    assert_eq!(upload, 0);
    assert_eq!(scaled, [7., 10., 7., 10., 7., 10.]);
    // Copy-on-write changes the identity of a shared correspondence.
    std::sync::Arc::make_mut(&mut order)[1] = 3;
    assert!(matches!(
        e.run_aligned(
            p,
            a.as_bytes(),
            result.as_bytes(),
            scaled.as_mut_bytes(),
            [Some(left), Some(right)],
            Some(&order)
        ),
        Err(Failure::Invalid)
    ));
    assert_eq!(scaled, [7., 10., 7., 10., 7., 10.]);
    let mut bad = [0f64; 3];
    assert!(matches!(
        e.run(p, a.as_bytes(), b.as_bytes(), bad.as_mut_bytes()),
        Err(Failure::Invalid)
    ));

    check_blas_norm(&mut e);
    check_norm_range(&mut e);
    let norm = check_norms(&mut e);
    check_scalar_download(&mut e);
    check_fused_products(&mut e);
    check_signs(&mut e);
    let mapped = check_mapped_trees(&mut e);
    let bits = check_trees(&mut e);
    let extra = check_extrema_and_products(&mut e);
    let first_units = e.units();
    drop(e);
    let mut half = Engine::new(0, first_units / 2, 512 << 20).unwrap();
    eprintln!(
        "verified fixed reductions on {first_units} and {} units",
        half.units()
    );
    check_fused_products(&mut half);
    check_signs(&mut half);
    assert_eq!(mapped, check_mapped_trees(&mut half));
    assert_eq!(bits, check_trees(&mut half));
    assert_eq!(extra, check_extrema_and_products(&mut half));
    assert_eq!(norm, check_norms(&mut half));
    drop(half);
    check_tiny_tree(device.units * 7 / 10);
    check_windows(device.units * 7 / 10);
    check_gather_eviction(device.units * 7 / 10, binary, format);
    check_host_result(device.units * 7 / 10);
    check_paired_sparse(device.units * 7 / 10, format);
    // Five 256-byte aligned regions plus one status word fit exactly one
    // orientation of this CSR but cannot retain the other one as well.
    let mut tiny = Engine::new(0, device.units * 7 / 10, 1288).unwrap();
    let id = InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    let op = Operator {
        generation: id,
        format,
        rows: 2,
        columns: 2,
        nnz: 2,
    };
    let input = [2f64, 3.];
    let mut out = [0f64; 2];
    for mode in [
        SparseMode::Ordered,
        SparseMode::OrderedTranspose,
        SparseMode::Ordered,
    ] {
        let transposed = mode == SparseMode::OrderedTranspose;
        let data = if transposed { [4f64, 1.] } else { [1f64, 4.] };
        let csr = Csr {
            offsets: &[0, 1, 2],
            indices: &[1, 0],
            values: data.as_bytes(),
        };
        tiny.spmv(
            op.clone(),
            Some(csr),
            mode,
            input.as_bytes(),
            out.as_mut_bytes(),
            None,
        )
        .unwrap();
        assert_eq!(out, if transposed { [12., 2.] } else { [3., 8.] });
        assert!(tiny.has_operator(&op, mode));
        assert!(!tiny.has_operator(
            &op,
            if transposed {
                SparseMode::Ordered
            } else {
                SparseMode::OrderedTranspose
            }
        ));
    }
    let bad = Csr {
        offsets: &[0, 1, 2],
        indices: &[0, 2],
        values: input.as_bytes(),
    };
    assert!(matches!(
        tiny.spmv(
            op,
            Some(bad),
            SparseMode::Ordered,
            input.as_bytes(),
            out.as_mut_bytes(),
            None
        ),
        Err(Failure::Invalid)
    ));
    assert_eq!(out, [3., 8.]);
}

fn check_gather_eviction(units: usize, binary: Encoding, format: Format) {
    // Three aligned slots and one status word. The position map makes
    // it impossible to keep the earlier multiplication result.
    let mut engine = Engine::new(0, units, 776).unwrap();
    let p = Plan {
        op: Op::Multiply,
        format,
        rows: 2,
        inner: 3,
        cols: 2,
        batches: 1,
        library: false,
    };
    let x = [1., 2., 3., 4., 5., 6.];
    let mut result = [0f64; 6];
    let mut output = [0f64; 6];
    let (_, _, generation) = engine
        .run_retained(
            p,
            x.as_bytes(),
            [2f64].as_bytes(),
            result.as_mut_bytes(),
            [None, None],
        )
        .unwrap();
    engine
        .gather(
            binary,
            binary,
            x.as_bytes(),
            output.as_mut_bytes(),
            1,
            Gather::Positions(&[5, 4, 3, 2, 1, 0]),
        )
        .unwrap();
    assert_eq!(output, [6., 5., 4., 3., 2., 1.]);
    let (_, uploaded) = engine
        .run_cached(
            p,
            result.as_bytes(),
            [2f64].as_bytes(),
            output.as_mut_bytes(),
            [Some(generation), None],
        )
        .unwrap();
    assert_eq!(uploaded, 56);
    assert_eq!(output, [4., 8., 12., 16., 20., 24.]);
}

/// Reuse one page across different inputs and both reduction paths.
/// Invalid input must leave the output inaccessible even after recycling.
fn check_scalar_download(engine: &mut Engine) {
    assert!(matches!(engine.mapped_scalar(9), Err(Failure::Invalid)));
    let mut block = engine.mapped_scalar(8).unwrap();
    let x = [2f64, -3., 4.];
    for (library, y, expected) in [
        (true, [1f64, 2., 3.], 8.),
        (false, [1., 2., 0.], -4.),
        (true, [2., 0., -1.], 0.),
    ] {
        let plan = Plan {
            op: Op::Inner,
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            rows: 1,
            inner: x.len(),
            cols: 1,
            batches: 1,
            library,
        };
        let mut result = block.typed::<f64>().unwrap();
        assert!(matches!(
            engine.run_cached(
                plan,
                x.as_bytes(),
                y[1..].as_bytes(),
                Target::Locked(&mut result),
                [None, None]
            ),
            Err(Failure::Invalid)
        ));
        assert!(result.is_empty());
        let (used, _) = engine
            .run_cached(
                plan,
                x.as_bytes(),
                y.as_bytes(),
                Target::Locked(&mut result),
                [None, None],
            )
            .unwrap();
        assert_eq!(used, library);
        assert_eq!(&*result, &[expected]);
        block = result.recycle();
    }
}

// Non-integral terms detect changes to rounding or reduction order.
// Change the operands while reusing the same output page. Then use the
// retained result on the device without uploading its host copy.
fn check_vector_pages(engine: &mut Engine) {
    let (rows, batches) = (37, 227);
    let n = rows * batches;
    let mut page = engine.pinned(n * 8).unwrap();
    for k in [16, 17, 47, 48, 49, 63, 64] {
        let plan = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Product,
            rows,
            inner: k,
            cols: 1,
            batches,
            library: false,
        };
        let x: Vec<_> = (0..n * k).map(|i| ((i % 31) as f64 - 13.) / 11.).collect();
        let y: Vec<_> = (0..batches * k)
            .map(|i| ((i % 17) as f64 - 9.) / 7.)
            .collect();
        let expected: Vec<_> = x
            .chunks_exact(k)
            .enumerate()
            .map(|(i, row)| {
                let start = i / rows * k;
                row.iter()
                    .zip(&y[start..start + k])
                    .fold(0f64, |s, (a, b)| s + a * b)
            })
            .collect();
        let mut out = page.typed::<f64>().unwrap();
        let (blas, _, generation) = engine
            .run_aligned(
                plan,
                x.as_bytes(),
                y.as_bytes(),
                Target::Locked(&mut out),
                [None, None],
                None,
            )
            .unwrap();
        assert!(!blas);
        assert_eq!(out.as_bytes(), expected.as_bytes());
        let mut copy = vec![0f64; n];
        let (_, uploaded) = engine
            .run_cached(
                Plan {
                    op: Op::Multiply,
                    inner: batches,
                    batches: 1,
                    ..plan
                },
                out.as_bytes(),
                [1f64].as_bytes(),
                copy.as_mut_bytes(),
                [Some(generation), None],
            )
            .unwrap();
        assert_eq!(uploaded, 8);
        assert_eq!(copy.as_bytes(), expected.as_bytes());
        page = out.recycle();
        copy.fill(f64::NAN);
        engine
            .run(plan, x.as_bytes(), y.as_bytes(), copy.as_mut_bytes())
            .unwrap();
        assert_eq!(copy.as_bytes(), expected.as_bytes());
    }
}

fn check_host_result(units: usize) {
    let mut engine = Engine::new(0, units, 8 << 20).unwrap();
    check_vector_pages(&mut engine);
    assert!(matches!(engine.pinned(0), Err(Failure::Invalid)));
    assert!(matches!(
        engine.pinned(9).unwrap().typed::<f64>(),
        Err(Failure::Invalid)
    ));
    let mut output = engine.pinned(16).unwrap().typed::<f64>().unwrap();
    let x = [2f64, 5.];
    let y = [4f64, -1.];
    let plan = Plan {
        op: Op::Multiply,
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        rows: 2,
        inner: 1,
        cols: 1,
        batches: 1,
        library: false,
    };
    assert!(matches!(
        engine.run_cached(
            Plan { rows: 1, ..plan },
            x[..1].as_bytes(),
            y[..1].as_bytes(),
            Target::Locked(&mut output),
            [None, None]
        ),
        Err(Failure::Invalid)
    ));
    assert!(output.is_empty());
    engine
        .run_cached(
            plan,
            x.as_bytes(),
            y.as_bytes(),
            Target::Locked(&mut output),
            [None, None],
        )
        .unwrap();
    assert_eq!(&*output, &[8., -5.]);
    assert!(matches!(
        engine.zero(Target::Locked(&mut output)),
        Err(Failure::Invalid)
    ));
    // A pinned product may enqueue the readback on its producing stream.
    // Every completed call must expose only this generation, even when
    // the same allocation is immediately recycled and the inputs change.
    let matrix = [1f64, 2., 3., 4.];
    let product = Plan {
        op: Op::Product,
        inner: 2,
        library: true,
        ..plan
    };
    for i in 0..32 {
        output = output.recycle().typed::<f64>().unwrap();
        let n = f64::from(i);
        let vector = [n, -1.];
        let (used_blas, _) = engine
            .run_cached(
                product,
                matrix.as_bytes(),
                vector.as_bytes(),
                Target::Locked(&mut output),
                [None, None],
            )
            .unwrap();
        assert_eq!(used_blas, Engine::has_blas());
        assert_eq!(&*output, &[n - 2., 3. * n - 4.]);
    }
    let mut output = output.recycle().typed::<u32>().unwrap();
    assert!(output.is_empty());
    engine.zero(Target::Locked(&mut output)).unwrap();
    drop(engine);
    std::thread::spawn(move || {
        assert_eq!(&*output, &[0u32; 4]);
        output[1] = 3;
        assert_eq!(output[1], 3);
    })
    .join()
    .unwrap();
}

fn check_paired_sparse(units: usize, format: Format) {
    // Eight aligned regions plus status exactly accommodate two operators.
    let mut engine = Engine::new(0, units, 2056).unwrap();
    let key = || InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    let op = Operator {
        generation: key(),
        format,
        rows: 2,
        columns: 2,
        nnz: 2,
    };
    let vector = key();
    let x = [2f64, 3.];
    let mut y = [0f64; 2];
    for (i, mode) in [
        SparseMode::OrderedTranspose,
        SparseMode::Ordered,
        SparseMode::OrderedTranspose,
        SparseMode::Ordered,
    ]
    .into_iter()
    .enumerate()
    {
        let transposed = mode == SparseMode::OrderedTranspose;
        let values = if transposed { [4f64, 1.] } else { [1f64, 4.] };
        let csr = (i < 2).then_some(Csr {
            offsets: &[0, 1, 2],
            indices: &[1, 0],
            values: values.as_bytes(),
        });
        let sent = engine
            .spmv(
                op.clone(),
                csr,
                mode,
                x.as_bytes(),
                y.as_mut_bytes(),
                Some(vector.clone()),
            )
            .unwrap();
        assert_eq!(y, if transposed { [12., 2.] } else { [3., 8.] });
        assert_eq!(sent, [52, 36, 0, 0][i]);
    }
}

fn check_windows(units: usize) {
    let mut e = Engine::new(0, units, 520).unwrap();
    let plan = Plan {
        op: Op::Subtract,
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        rows: 3,
        inner: 1,
        cols: 1,
        batches: 1,
        library: false,
    };
    let source = [1f32, 2., 4., 8., 16.];
    let id = InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    let mut z = [-1f32; 3];
    for (op, offsets) in [
        (Op::Subtract, [0, 3]),
        (Op::Subtract, [1, 2]),
        (Op::Subtract, [0, usize::MAX]),
        (Op::Subtract, [0, 1]),
        (Op::Copy, [2, 0]),
    ] {
        assert!(matches!(
            e.run_windows(
                Plan { op, ..plan },
                source.as_bytes(),
                offsets,
                z.as_mut_bytes(),
                id.clone(),
                None
            ),
            Err(Failure::Invalid)
        ));
        assert_eq!(z, [-1.; 3]);
    }
    for (start, len) in [(1, 0), (3, 3), (usize::MAX, 1), (0, usize::MAX)] {
        let copied = Copied {
            generation: id.generation.clone(),
            origin: 0,
            start,
            len,
        };
        assert!(matches!(
            e.run_windows(
                plan,
                source.as_bytes(),
                [2, 0],
                z.as_mut_bytes(),
                id.clone(),
                Some(copied)
            ),
            Err(Failure::Invalid)
        ));
        assert_eq!(z, [-1.; 3]);
    }
    let (_, bytes, previous) = e
        .run_windows(
            plan,
            source.as_bytes(),
            [2, 0],
            z.as_mut_bytes(),
            id.clone(),
            None,
        )
        .unwrap();
    assert_eq!(bytes, 20);
    assert_eq!(z, [3., 6., 12.]);
    let (_, bytes, _) = e
        .run_windows(plan, source.as_bytes(), [0, 2], z.as_mut_bytes(), id, None)
        .unwrap();
    assert_eq!(bytes, 0);
    assert_eq!(z, [-3., -6., -12.]);
    // No space to keep the old interval. Recover from the exact host data.
    let next = [1f32, 3., 6., 12., 16.];
    let copied = Copied {
        generation: previous.generation,
        origin: 0,
        start: 1,
        len: 3,
    };
    let unique = InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    let (_, bytes, _) = e
        .run_windows(
            plan,
            next.as_bytes(),
            [0, 2],
            z.as_mut_bytes(),
            unique,
            Some(copied),
        )
        .unwrap();
    assert_eq!(bytes, 20);
    assert_eq!(z, [-5., -9., -10.]);
    assert_eq!(e.allocated(), 520);
}

// A separate product rounded to the component width would give zero.
// The last term of the final partial tile is the fused cancellation.
fn check_fused_products(engine: &mut Engine) {
    macro_rules! exercise {
        ($t:ty, $precision:ident, $power:expr) => {{
            for (rows, inner, cols) in [(31, 33, 47), (257, 67, 259)] {
                let batches = 2;
                let p = Plan {
                    format: Format {
                        component: Precision::$precision,
                        complex: false,
                    },
                    op: Op::Product,
                    rows,
                    inner,
                    cols,
                    batches,
                    library: false,
                };
                let delta = (2.0 as $t).powi(-$power);
                let mut left = vec![0 as $t; batches * rows * inner];
                let mut right = vec![0 as $t; batches * inner * cols];
                let mut answer = vec![0 as $t; batches * rows * cols];
                for batch in 0..batches {
                    for row in 0..rows {
                        let sign = if (row + batch) % 2 == 0 { 1. } else { -1. };
                        let start = (batch * rows + row) * inner;
                        left[start] = -sign;
                        left[start + inner - 1] = sign * (1. + delta);
                        for col in 0..cols {
                            let factor = if (col + batch) % 3 == 0 { 1. } else { 2. };
                            right[batch * inner * cols + col] = factor;
                            right[((batch + 1) * inner - 1) * cols + col] = factor * (1. - delta);
                            answer[(batch * rows + row) * cols + col] =
                                -sign * factor * delta * delta;
                        }
                    }
                }
                let mut result = vec![0 as $t; answer.len()];
                assert!(
                    !engine
                        .run(p, left.as_bytes(), right.as_bytes(), result.as_mut_bytes())
                        .unwrap()
                );
                assert_eq!(result, answer);

                // Cancel in both components. The last left operand
                // is real in batch zero and imaginary in batch one.
                let mut x = vec![[0 as $t; 2]; left.len()];
                let mut y = vec![[0 as $t; 2]; right.len()];
                for batch in 0..batches {
                    let component = batch % 2;
                    for row in 0..rows {
                        let start = (batch * rows + row) * inner;
                        x[start] = [left[start]; 2];
                        x[start + inner - 1][component] = left[start + inner - 1];
                    }
                    for col in 0..cols {
                        let start = batch * inner * cols + col;
                        let last = start + (inner - 1) * cols;
                        y[start][0] = right[start];
                        y[last] = [right[last]; 2];
                        if component == 1 {
                            y[last][1] = -right[last];
                        }
                    }
                }
                let mut z = vec![[0 as $t; 2]; answer.len()];
                let mut p = p;
                p.format.complex = true;
                assert!(
                    !engine
                        .run(p, x.as_bytes(), y.as_bytes(), z.as_mut_bytes())
                        .unwrap()
                );
                for (value, expected) in z.iter().zip(answer) {
                    assert_eq!(*value, [expected; 2]);
                }
            }
        }};
    }
    exercise!(f32, F32, 13);
    exercise!(f64, F64, 27);
}

fn check_mapped_lanes(engine: &mut Engine) {
    // Each octal digit contributes its two low bits to the group, and
    // its high bit to the term. This exercises three independent gaps.
    let axes = [(2, true), (4, false)].repeat(4);
    let plan = Plan {
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        op: Op::Sum,
        rows: 256,
        inner: 16,
        cols: 1,
        batches: 1,
        library: false,
    };
    let mut data = (0..4096).map(|i| (i % 23) as f32 - 7.).collect::<Vec<_>>();
    let mut expected = [0f32; 256];
    for (i, &x) in data.iter().enumerate() {
        let g = (0..4).rev().fold(0, |g, d| 4 * g + ((i >> (3 * d)) & 3));
        expected[g] += x;
    }
    let mut out = [0f32; 256];
    engine
        .reduce_axes(plan, data.as_bytes(), out.as_mut_bytes(), None, &axes)
        .unwrap();
    assert_eq!(out, expected);
    for op in [Op::Min, Op::Max] {
        data.fill(0.);
        data[0] = -0.;
        data[5] = -0.;
        let p = Plan { op, ..plan };
        engine
            .reduce_axes(p, data.as_bytes(), out.as_mut_bytes(), None, &axes)
            .unwrap();
        assert_eq!(out[0].to_bits(), (-0f32).to_bits());
        assert_eq!(out[1].to_bits(), 0);
        data[0] = f32::NAN;
        data[6] = f32::NAN;
        out.fill(5.);
        assert!(matches!(
            engine.reduce_axes(p, data.as_bytes(), out.as_mut_bytes(), None, &axes),
            Err(Failure::Arithmetic { index: 4, code: 4 })
        ));
        assert_eq!(out, [5.; 256]);
    }
    let mut values = vec![[1f32, 0.]; 4096];
    values[0] = [0., 1.];
    let mut z = [[0f32; 2]; 256];
    for op in [Op::Sum, Op::ReduceProduct] {
        let p = Plan {
            op,
            format: Format {
                complex: true,
                ..plan.format
            },
            ..plan
        };
        engine
            .reduce_axes(p, values.as_bytes(), z.as_mut_bytes(), None, &axes)
            .unwrap();
        assert_eq!(z[0], if op == Op::Sum { [15., 1.] } else { [0., 1.] });
        assert_eq!(z[255], if op == Op::Sum { [16., 0.] } else { [1., 0.] });
    }
}

fn check_mapped_trees(engine: &mut Engine) -> [u64; 3] {
    check_mapped_lanes(engine);
    // More than two gaps for both counters takes the general index loop.
    // In each octal digit the high bit belongs to the output index.
    let alternating = [(2, false), (4, true)].repeat(4);
    let input: Vec<f32> = (0..4096).map(|i| (i % 19) as f32).collect();
    let mut expected = [0f32; 16];
    for (i, &x) in input.iter().enumerate() {
        let g = (0..4)
            .rev()
            .fold(0, |v, d| 2 * v + ((i >> (3 * d + 2)) & 1));
        expected[g] += x;
    }
    let mut actual = [0f32; 16];
    let plan = Plan {
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        op: Op::Sum,
        rows: 16,
        inner: 256,
        cols: 1,
        batches: 1,
        library: false,
    };
    engine
        .reduce_axes(
            plan,
            input.as_bytes(),
            actual.as_mut_bytes(),
            None,
            &alternating,
        )
        .unwrap();
    assert_eq!(actual, expected);

    // Long strided groups require a second launch over compact partials.
    let n = 8193;
    let axes = [(n, true), (3, false)];
    let mut data = vec![1f64; n * 3];
    let mut out = [0.; 3];
    let mut reduce = |op: Op, values: &[f64], out: &mut [f64; 3]| {
        let plan = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op,
            rows: 3,
            inner: n,
            cols: 1,
            batches: 1,
            library: false,
        };
        engine
            .reduce_axes(plan, values.as_bytes(), out.as_mut_bytes(), None, &axes)
            .map(|_| ())
    };
    data[1] = -1.;
    data[(n - 1) * 3 + 2] = 2.;
    reduce(Op::Sum, &data, &mut out).unwrap();
    assert_eq!(out, [n as f64, n as f64 - 2., n as f64 + 1.]);
    reduce(Op::ReduceProduct, &data, &mut out).unwrap();
    assert_eq!(out, [1., -1., 2.]);
    data.fill(0.);
    data[1] = -0.;
    data[257 * 3] = -0.;
    for op in [Op::Min, Op::Max] {
        reduce(op, &data, &mut out).unwrap();
        assert_eq!(out.map(f64::to_bits), [0, (-0f64).to_bits(), 0]);
        data[2] = f64::NAN;
        data[7] = f64::NAN;
        // The first group's error in flat order is a failed comparison
        // against the seed at 2, at the next entry in that group (5).
        assert!(matches!(
            reduce(op, &data, &mut out),
            Err(Failure::Arithmetic { index: 5, code: 4 })
        ));
        data[2] = 0.;
        data[7] = 0.;
    }
    data.fill(1.);
    data[0] = 1e25;
    data[3] = -1e25;
    reduce(Op::Sum, &data, &mut out).unwrap();
    out.map(f64::to_bits)
}

fn check_trees(engine: &mut Engine) -> u32 {
    for n in [255usize, 256, 4096, 4097, 8193, 1_048_579] {
        let mut p = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Inner,
            rows: 1,
            inner: n,
            cols: 1,
            batches: 1,
            library: false,
        };
        let a: Vec<_> = (0..n).map(|i| (i % 31) as f64 - 13.).collect();
        let b: Vec<_> = (0..n).map(|i| (i % 15) as f64 - 2.).collect();
        let exact = a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>();
        for op in [Op::Inner, Op::Product] {
            p.op = op;
            let mut d = [0f64];
            assert!(
                !engine
                    .run(p, a.as_bytes(), b.as_bytes(), d.as_mut_bytes())
                    .unwrap()
            );
            assert_eq!(d, [exact]);
        }
        if n > 10000 {
            continue;
        }
        let grouped: Vec<_> = a.iter().flat_map(|x| [*x, 1., -*x]).collect();
        p.op = Op::ColumnSum;
        p.rows = 3;
        let mut sum = [0f64; 3];
        engine
            .run(p, grouped.as_bytes(), &[], sum.as_mut_bytes())
            .unwrap();
        let s = a.iter().sum::<f64>();
        assert_eq!(sum, [s, n as f64, -s]);
        let complex: Vec<_> = a.iter().zip(&b).map(|(&x, &y)| [x, y]).collect();
        let rhs = vec![[2f64, 3.]; n];
        let t = b.iter().sum::<f64>();
        p.rows = 1;
        p.format.complex = true;
        for (op, expected) in [
            (Op::InnerLeft, [2. * s + 3. * t, 3. * s - 2. * t]),
            (Op::InnerRight, [2. * s + 3. * t, 2. * t - 3. * s]),
            (Op::Product, [2. * s - 3. * t, 3. * s + 2. * t]),
        ] {
            p.op = op;
            let mut z = [0f64; 2];
            engine
                .run(p, complex.as_bytes(), rhs.as_bytes(), z.as_mut_bytes())
                .unwrap();
            assert_eq!(z, expected);
        }
    }
    // The order is observable for these cancellation-prone terms.
    let a: Vec<_> = [1e20f32, 1., -1e20, -3., 7.]
        .into_iter()
        .cycle()
        .take(18005)
        .collect();
    let p = Plan {
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        op: Op::Sum,
        rows: 1,
        inner: a.len(),
        cols: 1,
        batches: 1,
        library: false,
    };
    let mut reference = None;
    for _ in 0..10 {
        let mut z = [0f32];
        engine.run(p, a.as_bytes(), &[], z.as_mut_bytes()).unwrap();
        assert_eq!(z[0].to_bits(), *reference.get_or_insert(z[0].to_bits()));
    }
    reference.unwrap()
}
fn check_extrema_and_products(engine: &mut Engine) -> u32 {
    let mut plan = Plan {
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        op: Op::Min,
        rows: 3,
        inner: 1,
        cols: 1,
        batches: 1,
        library: false,
    };
    for n in [255, 256, 257, 4096, 4097, 8193, 1_048_579] {
        plan.inner = n;
        for op in [Op::Min, Op::Max] {
            plan.op = op;
            let filler = if op == Op::Min {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            let mut x = vec![filler; 3 * n];
            // The earlier zero can be in a later lane than its equal.
            x[193] = -0.;
            x[n - 1] = 0.;
            x[n + 71] = 0.;
            x[2 * n - 3] = -0.;
            let mut z = [11f64; 3];
            engine
                .run(plan, x.as_bytes(), &[], z.as_mut_bytes())
                .unwrap();
            assert_eq!(z.map(f64::to_bits), [-0f64, 0., filler].map(f64::to_bits));
            x[n] = f64::NAN;
            x[2 * n + 7] = f64::NAN;
            let mut preserved = [9f64; 3];
            assert!(
                matches!(engine.run(plan,x.as_bytes(),&[],preserved.as_mut_bytes()),
                Err(Failure::Arithmetic {index, code:4}) if index == n+1)
            );
            assert_eq!(preserved, [9.; 3]);
            x[n - 3] = f64::NAN;
            assert!(
                matches!(engine.run(plan,x.as_bytes(),&[],preserved.as_mut_bytes()),
                Err(Failure::Arithmetic {index, code:4}) if index == n-3)
            );
        }
        plan.op = Op::ReduceProduct;
        let mut x = vec![1f64; 3 * n];
        x[0] = -2.;
        x[n - 1] = 0.5;
        x[n + 1] = -0.;
        x[3 * n - 1] = 4.;
        let mut z = [0f64; 3];
        engine
            .run(plan, x.as_bytes(), &[], z.as_mut_bytes())
            .unwrap();
        assert_eq!(z.map(f64::to_bits), [-1f64, -0., 4.].map(f64::to_bits));
        if n <= 8193 {
            let mut v = vec![[1f64, 0.]; n];
            v[3] = [2., 3.];
            v[n - 1] = [-1., 2.];
            let mut z = [0f64; 2];
            let format = Format {
                complex: true,
                ..plan.format
            };
            engine
                .run(
                    Plan {
                        format,
                        rows: 1,
                        ..plan
                    },
                    v.as_bytes(),
                    &[],
                    z.as_mut_bytes(),
                )
                .unwrap();
            assert_eq!(z, [-8., 1.]);
        }
    }
    let x = [1.00001f32, 0.99999, -1.00002, 0.99998]
        .into_iter()
        .cycle()
        .take(20311)
        .collect::<Vec<_>>();
    plan.format.component = Precision::F32;
    plan.inner = x.len();
    plan.rows = 1;
    let mut z = [0f32];
    engine
        .run(plan, x.as_bytes(), &[], z.as_mut_bytes())
        .unwrap();
    assert!((z[0].abs() - 1.).abs() < 0.001);
    z[0].to_bits()
}

fn check_tiny_tree(units: usize) {
    let n = 8193usize;
    let x = vec![1f64; n];
    let capacity = (n * 8).next_multiple_of(256) + 256 + 8;
    let mut engine = Engine::new(0, units, capacity).unwrap();
    let p = Plan {
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        op: Op::Sum,
        rows: 1,
        inner: n,
        cols: 1,
        batches: 1,
        library: false,
    };
    let mut z = [0f64];
    engine.run(p, x.as_bytes(), &[], z.as_mut_bytes()).unwrap();
    assert_eq!(z, [n as f64]);
    assert_eq!(engine.allocated(), capacity);
    engine
        .run(
            Plan { op: Op::Norm, ..p },
            x.as_bytes(),
            &[],
            z.as_mut_bytes(),
        )
        .unwrap();
    assert_eq!(z, [(n as f64).sqrt()]);
    assert_eq!(engine.allocated(), capacity);
    for op in [Op::Min, Op::Max, Op::ReduceProduct] {
        engine
            .run(Plan { op, ..p }, x.as_bytes(), &[], z.as_mut_bytes())
            .unwrap();
        assert_eq!(z, [1.0]);
        assert_eq!(engine.allocated(), capacity);
    }
}

fn check_norms(engine: &mut Engine) -> Vec<u64> {
    let mut bits = Vec::new();
    for n in [256usize, 257, 2048, 2049, 8193, 1_048_579] {
        let p = Plan {
            format: Format {
                component: Precision::F64,
                complex: true,
            },
            op: Op::Norm,
            rows: 2,
            inner: n,
            cols: 1,
            batches: 1,
            library: false,
        };
        let mut x = vec![[3.0f64, -4.]; 2 * n];
        x[n..].fill([0., 0.]);
        x[n + 1] = [1.0e300, 1.0e-300];
        let mut z = [0f64; 2];
        engine.run(p, x.as_bytes(), &[], z.as_mut_bytes()).unwrap();
        assert_eq!(z, [((25 * n) as f64).sqrt(), 1.0e300]);
        bits.extend(z.map(f64::to_bits));
        let mut result = Vec::<[f64; 2]>::with_capacity(2 * n);
        engine
            .run_cached(
                Plan {
                    op: Op::Normalize,
                    ..p
                },
                x.as_bytes(),
                &[],
                (&mut result, 2 * n),
                [None, None],
            )
            .unwrap();
        assert_eq!(result[n + 1], [1., 0.]);
        assert!(result[..n].iter().all(|v| *v == [3. / z[0], -4. / z[0]]));
        bits.extend(result[0].map(f64::to_bits));
    }
    let n = 8195;
    let p = Plan {
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        op: Op::Norm,
        rows: 5,
        inner: n,
        cols: 1,
        batches: 1,
        library: false,
    };
    let mut x = vec![0f32; n * 5];
    x[0] = f32::MAX;
    x[n] = f32::from_bits(1);
    x[2 * n] = f32::NAN;
    x[3 * n] = f32::NAN;
    x[4 * n - 1] = f32::INFINITY;
    let mut z = [0f32; 5];
    engine.run(p, x.as_bytes(), &[], z.as_mut_bytes()).unwrap();
    assert_eq!(z[0], f32::MAX);
    assert_eq!(z[1].to_bits(), 1);
    assert!(z[2].is_nan());
    assert_eq!(z[3], f32::INFINITY);
    assert_eq!(z[4], 0.);
    let mut result = Vec::<f32>::with_capacity(n * 5);
    assert!(matches!(
        engine.run_cached(
            Plan {
                op: Op::Normalize,
                ..p
            },
            x.as_bytes(),
            &[],
            (&mut result, 5 * n),
            [None, None]
        ),
        Err(Failure::Arithmetic { index: 2, code: 5 })
    ));
    assert!(result.is_empty());
    bits
}

// Powers at both ends of the exponent field and two terms in distant
// tiles. Each 3-4-5 triangle has a representable exact length.
fn check_norm_range(engine: &mut Engine) {
    let n = 8193;
    let p = Plan {
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        op: Op::Norm,
        rows: 1,
        inner: n,
        cols: 1,
        batches: 1,
        library: false,
    };
    let mut x = vec![0f64; n];
    for k in [f64::from_bits(1), f64::MIN_POSITIVE, 1.0, 2f64.powi(1018)] {
        x[0] = -3. * k;
        x[n - 1] = 4. * k;
        let mut actual = [0f64];
        engine
            .run(p, x.as_bytes(), &[], actual.as_mut_bytes())
            .unwrap();
        assert_eq!(actual, [5. * k]);
    }
    for i in [0, n - 1] {
        x[i] = 0.;
    }
    x[0] = f64::MAX;
    let mut actual = [0f64];
    engine
        .run(p, x.as_bytes(), &[], actual.as_mut_bytes())
        .unwrap();
    assert_eq!(actual, [f64::MAX]);

    // Use twice the precision for the independent reference sum of squares.
    let p = Plan {
        format: Format {
            component: Precision::F32,
            complex: false,
        },
        ..p
    };
    let x: Vec<f32> = (0..n)
        .map(|i| ((i % 15) as f32 - 7.) * 2f32.powi((i % 233) as i32 - 119))
        .collect();
    let expected = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    let mut actual = [0f32];
    engine
        .run(p, x.as_bytes(), &[], actual.as_mut_bytes())
        .unwrap();
    assert!((f64::from(actual[0]) / expected - 1.).abs() < 4. * f64::from(f32::EPSILON));
}

fn check_blas_norm(e: &mut Engine) {
    let n = 8193;
    let p = Plan {
        format: Format {
            component: Precision::F64,
            complex: false,
        },
        op: Op::Norm,
        rows: 1,
        inner: n,
        cols: 1,
        batches: 1,
        library: true,
    };
    let mut v = vec![0f64; n];
    v[0] = 3.;
    v[n - 1] = 4.;
    let mut z = [0f64];
    assert!(e.run(p, v.as_bytes(), &[], z.as_mut_bytes()).unwrap());
    assert_eq!(z, [5.]);
}

// Include signed zeros, subnormals and both kinds of NaN. A conjugate
// transpose changes exactly the imaginary sign bit in addition to the
// permutation, even on the boundary of a shared-memory tile.
fn check_signs(engine: &mut Engine) {
    macro_rules! check {
        ($precision:ident,$word:ty,$snan:expr,$qnan:expr) => {{
            let sign: $word = 1 << (<$word>::BITS - 1);
            let cases = [
                0,
                sign,
                1,
                sign | 1,
                $snan,
                $qnan,
                sign | $snan,
                sign | $qnan,
            ];
            for (rows, inner, batches) in [(3, 5, 2), (257, 259, 2)] {
                let n = rows * inner * batches;
                let input = (0..n)
                    .map(|i| [cases[i % 8], cases[(i + 3) % 8]])
                    .collect::<Vec<_>>();
                for op in [Op::Transpose, Op::Adjoint, Op::Conjugate, Op::Negate] {
                    let plan = Plan {
                        op,
                        format: Format {
                            component: Precision::$precision,
                            complex: true,
                        },
                        rows,
                        inner,
                        cols: 1,
                        batches,
                        library: false,
                    };
                    let mut out = vec![[0 as $word; 2]; n];
                    engine
                        .run(plan, input.as_bytes(), &[], out.as_mut_bytes())
                        .unwrap();
                    for (i, &v) in out.iter().enumerate() {
                        let pos = if matches!(op, Op::Adjoint | Op::Transpose) {
                            let first = i / (rows * inner) * rows * inner;
                            first + (i % rows) * inner + (i / rows) % inner
                        } else {
                            i
                        };
                        let [re, im] = input[pos];
                        let a = if op == Op::Negate { re ^ sign } else { re };
                        let b = if op == Op::Transpose { im } else { im ^ sign };
                        assert_eq!(v, [a, b], "{plan:?} at {i}");
                    }
                }
            }
        }};
    }
    check!(F32, u32, 0x7f80_0007, 0x7fc0_00aa);
    check!(F64, u64, 0x7ff0_0000_0000_0007, 0x7ff8_0000_0000_00aa);
}

//! Real hardware qualification. The ordinary suite remains usable on CPU hosts.
#![cfg(feature = "cuda")]
use wishbone::{
    Category, Reason, Result,
    prelude::*,
    runtime::*,
    serialization::*,
    storage::{Exceptions, Layout},
};
#[test]
#[ignore = "requires CUDA hardware and driver"]
fn cuda_conformance() -> Result<()> {
    let devices_list = Runtime::devices()?;
    assert!(!devices_list.is_empty());
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(4))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(8)))
        .limit(RAM, gib(8))
        .collect(TRACE)
        .execute_on(GPU)
        .start()?;
    let usage = rt.gpu_usage()?;
    eprintln!("admitted {usage:?}");
    assert_eq!(usage.len(), 1);
    assert!(usage[0].units > 0 && usage[0].units * 100 <= devices_list[0].units() * 70);
    assert_eq!(usage[0].capacity, 8 << 30);
    let (z, one, two, three, four, five) = (
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
        scalar!(Real, F64, 4.0)?,
        scalar!(Real, F64, 5.0)?,
    );
    let a = Axis::new(2, None, None)?;
    let three_axis = Axis::new(3, None, None)?;
    let source = Tensor::new(
        [a.clone(), three_axis.clone()],
        Values([z, one, two, three, four, five]),
    )?;
    let changed = (&source)
        .result_in(NEW_OBJ)
        .permute([2, 1])?
        .flatten()?
        .reshape([a.clone(), three_axis.clone()])?
        .finish();
    for (i, x) in [z, three, one, four, two, five].into_iter().enumerate() {
        assert_eq!(changed.read_component(Flat(i + 1))?, x);
    }
    let picked: Tensor<_, _, 1> = (&source)
        .result_in(NEW_OBJ)
        .extract_slice(Selection([
            AxisSelection::fix(2),
            AxisSelection::range(3, 1, -1),
        ]))?
        .finish();
    assert_eq!(picked.read_component(Flat(1))?, five);
    let row = (&picked)
        .result_in(NEW_OBJ)
        .broadcast([a.clone(), picked.describe().axes[0].clone()], [2])?
        .finish();
    assert_eq!(row.read_component(Flat(6))?, three);
    let scalar: Scalar<_, _> = (&source)
        .result_in(NEW_OBJ)
        .extract_slice(Selection([AxisSelection::fix(2), AxisSelection::fix(2)]))?
        .finish();
    assert_eq!(scalar, four);
    let good = scalar!(Complex, I16, 1, -2)?;
    let bad = scalar!(Complex, I16, 3, -160)?;
    let complex = Tensor::new([a.clone(), a.clone()], Values([good, bad, good, good]))?;
    let view = complex.permute([2, 1], Access::READ)?;
    let owned = (&view).result_in(NEW_OBJ).copy()?.finish();
    assert_eq!(owned.read_component(Flat(3))?, bad);
    let failure = (&view).result_in(NEW_OBJ).convert(I8).unwrap_err();
    assert_eq!(failure.coordinate, [2, 1]);
    assert_eq!(failure.owner_coordinate, [1, 2]);
    let mut chained = (&source)
        .result_in(NEW_OBJ)
        .componentwise_addition(&source, Pairing::ALIGNED)?
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 8);
    assert_eq!(chained.read_component(Flat(3))?, scalar!(Real, F64, 8.0)?);
    (&mut chained)
        .result_in(SAME_OBJ)
        .componentwise_addition(&source, Pairing::ALIGNED)?
        .componentwise_addition(&source, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(chained.read_component(Flat(3))?, scalar!(Real, F64, 12.0)?);
    chained.write_component(Flat(3), one)?;
    (&mut chained)
        .result_in(SAME_OBJ)
        .componentwise_addition(&source, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 48);
    assert_eq!(chained.read_component(Flat(3))?, three);
    let summed: Tensor<Real, F64, 1> = (&chained)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(summed.read_component(Flat(3))?, scalar!(Real, F64, 38.0)?);
    check_reduction_locations(rt)?;
    check_overlapping_views(rt)?;
    check_window_assignment(rt)?;
    check_contraction_locations()?;
    check_narrow_products(rt)?;
    check_shared_matrix(rt)?;
    check_member_products(rt)?;
    check_member_readback(rt)?;
    check_conversion_cache(rt)?;
    check_reduction_chain(rt)?;
    check_long_norms(rt)?;
    check_determinants()?;
    check_short(rt)?;
    check_storage_encodings()?;
    let m = Matrix::new(
        a.clone(),
        a.clone(),
        Values([one, two, three, four]),
        Property::GENERAL,
    )?;
    let before = rt.statistics();
    let result = (&m)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&m, Pairing::ALIGNED)?
        .finish();
    let last = rt
        .statistics()
        .since(&before)?
        .events()
        .last()
        .unwrap()
        .clone();
    assert!(
        !last.blas && last.device == Some(usage[0].device),
        "{last:?}"
    );
    assert_eq!((last.upload_bytes, last.download_bytes), (64, 32));
    assert_eq!(result.read_component(Flat(4))?, scalar!(Real, F64, 22.0)?);
    let repeated = (&m)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&m, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(repeated.read_component(Flat(4))?, scalar!(Real, F64, 22.0)?);
    let cube = (&repeated)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&m, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(cube.read_component(Flat(4))?, scalar!(Real, F64, 118.0)?);
    let t = (&m)
        .result_in(NEW_OBJ)
        .transpose(Transpose::PLAIN)?
        .finish();
    assert_eq!(t.read_component(Flat(2))?, three);
    let d = (&m).result_in(NEW_OBJ).diagonal(Pairing::ALIGNED)?.finish();
    assert_eq!(d.read_component(Flat(2))?, four);
    assert_eq!(
        (&m).result_in(NEW_OBJ).trace(Pairing::ALIGNED)?.finish(),
        five
    );
    // A longer inner dimension with a modest number of output entries
    // still calls cuBLAS. Check residency and full result delivery there too.
    let side = Axis::new(32, None, None)?;
    let width = Axis::new(1024, None, None)?;
    let left = Matrix::new(
        side.clone(),
        width.clone(),
        Values(vec![one; 32 * 1024]),
        Property::GENERAL,
    )?;
    let right = Matrix::new(width, side, Values(vec![two; 32 * 1024]), Property::GENERAL)?;
    for expected_upload in [2 * 32 * 1024 * 8, 0] {
        let result = (&left)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&right, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(
            event.blas && event.device == Some(usage[0].device),
            "{event:?}"
        );
        assert_eq!(
            (event.upload_bytes, event.download_bytes),
            (expected_upload, 32 * 32 * 8)
        );
        for i in 1..=32 * 32 {
            assert_eq!(result.read_component(Flat(i))?, scalar!(Real, F64, 2048.0)?);
        }
    }
    drop((left, right));
    let mut v = Vector::new(a.clone(), Values([three, four]))?;
    let mut mutable = Vector::new(a.clone(), Values([one, two]))?;
    let dot = |x: &Vector<Real, F64>| -> Result<_> {
        Ok(x.result_in(NEW_OBJ)
            .inner_product(&v, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
            .finish())
    };
    assert_eq!(dot(&mutable)?, scalar!(Real, F64, 11.0)?);
    assert_eq!(dot(&mutable)?, scalar!(Real, F64, 11.0)?);
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    mutable.write_component(Flat(1), two)?;
    assert_eq!(dot(&mutable)?, scalar!(Real, F64, 14.0)?);
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 16);
    (&mut mutable)
        .result_in(SAME_OBJ)
        .execute_on(CPU)
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(dot(&mutable)?, scalar!(Real, F64, 28.0)?);
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 16);
    let start = rt.statistics();
    let w = (&v)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .componentwise_addition(&v, Pairing::ALIGNED)?
        .scalar_multiplication(&two)?
        .finish();
    let stats = rt.statistics().since(&start)?;
    assert_eq!(stats.events().count(), 2);
    assert!(stats.events().all(|e| e.device.is_none()));
    assert_eq!(w.read_component(Flat(2))?, scalar!(Real, F64, 16.0)?);
    let w = (&v)
        .result_in(NEW_OBJ)
        .componentwise_addition(&v, Pairing::ALIGNED)?
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(
        rt.statistics()
            .since(&start)?
            .events()
            .filter(|e| e.device.is_some())
            .count(),
        2
    );
    assert_eq!(w.read_component(Flat(2))?, scalar!(Real, F64, 16.0)?);
    assert_eq!((&v).result_in(NEW_OBJ).euclidean_norm()?.finish(), five);
    let ip = (&v)
        .result_in(NEW_OBJ)
        .inner_product(&v, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
        .finish();
    assert_eq!(ip, scalar!(Real, F64, 25.0)?);
    let op = (&v)
        .result_in(NEW_OBJ)
        .outer_product(&v, Conjugation::NEITHER)?
        .finish();
    assert_eq!(op.read_component(Flat(2))?, scalar!(Real, F64, 12.0)?);
    (&mut v)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&m, Pairing::ALIGNED)?
        .finish();
    assert_eq!(v.read_component(Flat(1))?, scalar!(Real, F64, 11.0)?);
    let mut f: Family<Vector<Real, F64>> =
        Family::new(a.clone(), a.clone(), Values([three, four, z, z]))?;
    let err = (&mut f)
        .result_in(SAME_OBJ)
        .memberwise_l2_normalization()
        .unwrap_err();
    assert_eq!((err.reason, err.coordinate), (Reason::OutOfRange, vec![2]));
    assert_eq!(f.read_component(Flat(1))?, three);
    let dots: Family<Scalar<Real, F64>, 1> = (&f)
        .result_in(NEW_OBJ)
        .inner_product(&f, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
        .finish();
    assert_eq!(dots.read_component(Flat(1))?, ip);
    (&mut f)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&m, Pairing::ALIGNED)?
        .finish();
    let transform = rt.statistics().events().last().unwrap().clone();
    assert!(transform.device.is_some() && !transform.blas);
    assert_eq!(f.read_component(Flat(2))?, ip);
    let t = Tensor::new([a.clone(), a], Values([one, two, three, four]))?;
    let d: Tensor<Real, F64, 1> = (&t)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(d.read_component(Flat(1))?, four);
    let sum: Scalar<Real, F64> = (&t)
        .result_in(NEW_OBJ)
        .tensor_contraction(&t, [(2, 2), (1, 1)])?
        .finish();
    assert_eq!(sum, scalar!(Real, F64, 30.0)?);
    let many = Tensor::new(
        [Axis::new(1025, None, None)?, Axis::new(3, None, None)?],
        Values(vec![two; 3075]),
    )?;
    let sum: Tensor<Real, F64, 1> = (&many)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(sum.read_component(Flat(3))?, scalar!(Real, F64, 2050.0)?);
    let c = scalar!(Complex, F32, 1.0, 2.0)?;
    assert_eq!(
        (&c).result_in(NEW_OBJ).scalar_multiplication(&c)?.finish(),
        scalar!(Complex, F32, -3.0, 4.0)?
    );
    let axis = Axis::new(2, None, None)?;
    let i = scalar!(Complex, F32, 0.0, 1.0)?;
    let e = scalar!(Complex, F32, 1.0, 0.0)?;
    let x = Vector::new(axis.clone(), Values([e, c]))?;
    let y = Vector::new(axis.clone(), Values([i, e]))?;
    for side in [InnerProduct::LEFT, InnerProduct::RIGHT] {
        let reference = (&x)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .inner_product(&y, Pairing::ALIGNED, side)?
            .finish();
        let device = (&x)
            .result_in(NEW_OBJ)
            .inner_product(&y, Pairing::ALIGNED, side)?
            .finish();
        assert!(rt.statistics().events().last().unwrap().blas);
        assert_eq!(device, reference);
    }
    let b = Matrix::new(axis.clone(), axis, Values([e, c, i, e]), Property::GENERAL)?;
    let device = (&b)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&b, Pairing::ALIGNED)?
        .finish();
    let event = rt.statistics().events().last().unwrap().clone();
    assert!(event.device.is_some() && !event.blas);
    check_complex_matrix(rt)?;
    check_complex_dot_placement(rt)?;
    check_batched_placement(rt)?;
    check_matrix_vectors(rt)?;
    check_vector_reuse(rt)?;
    let reference = (&b)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .matrix_multiplication(&b, Pairing::ALIGNED)?
        .finish();
    for i in 1..=4 {
        assert_eq!(
            device.read_component(Flat(i))?,
            reference.read_component(Flat(i))?
        );
    }
    macro_rules! integer {
        ($t:ty,$max:literal) => {
            let a = scalar!(Real, $t, 3)?;
            let b = scalar!(Real, $t, 2)?;
            assert_eq!(
                (&a).result_in(NEW_OBJ).scalar_multiplication(&b)?.finish(),
                scalar!(Real, $t, 6)?
            );
            let mut v = Vector::new(
                Axis::new(3, None, None)?,
                Values([b, scalar!(Real, $t, $max)?, a]),
            )?;
            let e = (&mut v)
                .result_in(SAME_OBJ)
                .scalar_multiplication(&b)
                .unwrap_err();
            assert_eq!((e.reason, e.coordinate), (Reason::Overflow, vec![2]));
            assert_eq!(v.read_component(Flat(1))?, b);
            assert_eq!(
                (&a).result_in(NEW_OBJ)
                    .scalar_division(&b)
                    .unwrap_err()
                    .reason,
                Reason::NonIntegral
            );
            assert_eq!(
                (&a).result_in(NEW_OBJ)
                    .scalar_division(&scalar!(Real, $t, 0)?)
                    .unwrap_err()
                    .reason,
                Reason::DivisionByZero
            );
        };
    }
    integer!(I8, 127);
    integer!(U8, 255);
    integer!(I16, 32767);
    integer!(U16, 65535);
    integer!(I32, 2147483647);
    integer!(U32, 4294967295);
    integer!(I64, 9223372036854775807);
    integer!(U64, 18446744073709551615);
    integer!(I128, 170141183460469231731687303715884105727);
    integer!(U128, 340282366920938463463374607431768211455);
    let c = scalar!(Complex, I32, 3, -4)?;
    assert_eq!(
        (&c).result_in(NEW_OBJ).scalar_multiplication(&c)?.finish(),
        scalar!(Complex, I32, -7, -24)?
    );
    let v = scalar!(Real, I8, 127)?;
    let fail = v
        .result_in(SAME_OBJ)
        .scalar_addition(&scalar!(Real, I8, 1)?)
        .unwrap_err();
    assert_eq!(fail.error.reason, Reason::Overflow);
    assert_eq!(fail.input, v);
    let low = scalar!(Real, I8, 2)?;
    let t = Tensor::new(
        [Axis::new(2, None, None)?, Axis::new(2, None, None)?],
        Values([low, low, v, low]),
    )?;
    let id = t.describe().storage.id;
    let failed = t
        .result_in(SAME_OBJ)
        .scalar_multiplication(&low)
        .unwrap_err();
    assert_eq!(failed.error.coordinate, [2, 1]);
    assert_eq!(failed.input.describe().storage.id, id);
    assert_eq!(failed.input.read_component(Flat(1))?, low);
    let min = scalar!(Real, I64, -9223372036854775808)?;
    assert_eq!(
        (&min)
            .result_in(NEW_OBJ)
            .additive_inverse()
            .unwrap_err()
            .reason,
        Reason::Overflow
    );
    macro_rules! parity {
        ($input:expr,$target:expr) => {{
            let scalar = $input;
            let cpu = (&scalar)
                .result_in(NEW_OBJ)
                .execute_on(CPU)
                .convert($target)
                .map(|x| x.finish())
                .map_err(|e| e.reason);
            let gpu = (&scalar)
                .result_in(NEW_OBJ)
                .convert($target)
                .map(|x| x.finish())
                .map_err(|e| e.reason);
            match (cpu, gpu) {
                (Ok(x), Ok(y)) => {
                    use zerocopy::IntoBytes;
                    assert_eq!(x.as_bytes(), y.as_bytes(), "{scalar:?}");
                }
                (Err(x), Err(y)) => assert_eq!(x, y),
                (x, y) => panic!("conversion mismatch {scalar:?} {x:?} {y:?}"),
            }
        }};
    }
    for x in [
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, -0.0)?,
        scalar!(Real, F64, 2.5)?,
        scalar!(Real, F64, -3.5)?,
        scalar!(Real, F64, 255.25)?,
        scalar!(Real,F64,bits 1)?,
        scalar!(Real,F64,bits 0x7ff0000000000000)?,
        scalar!(Real,F64,bits 0xfffa00000000000f)?,
        scalar!(Real,F64,bits 0x7fefffffffffffff)?,
    ] {
        parity!(x, F32);
        parity!(x, F16);
        parity!(x, BF16);
        parity!(x, F8E4M3FN);
        parity!(x, F8E5M2);
        parity!(x, F128);
        parity!(x, U8);
        parity!(x, I16);
        parity!(x, I128);
    }
    parity!(
        scalar!(Real,U128,bits 0xffffffffffffffffffffffffffffffff)?,
        F128
    );
    parity!(
        scalar!(Real,I128,bits 0x80000000000000000000000000000000)?,
        F32
    );
    parity!(
        scalar!(Complex,F128,bits 0x3fff0000000000000000000000000001,0x80000000000000000000000000000000)?,
        F64
    );
    let compressed = Tensor::new(
        [Axis::new(1000000, None, None)?],
        Exceptions(z, vec![(63, five)]),
    )?;
    let compact = (&compressed).result_in(NEW_OBJ).convert(I16)?.finish();
    assert_eq!(compact.describe().storage.layout, Layout::Sparse);
    assert_eq!(compact.read_component(Flat(63))?, scalar!(Real, I16, 5)?);
    let mut copy = (&compact).result_in(NEW_OBJ).copy()?.finish();
    copy.write_component(Flat(63), scalar!(Real, I16, 999)?)?;
    let failure = copy.result_in(SAME_OBJ).convert(I8).unwrap_err();
    assert_eq!(failure.error.category, Category::Conversion);
    assert_eq!(failure.error.coordinate, [63]);
    assert_eq!(
        failure.input.read_component(Flat(63))?,
        scalar!(Real, I16, 999)?
    );
    assert_eq!(compact.read_component(Flat(63))?, scalar!(Real, I16, 5)?);
    let r = Axis::new(2, None, None)?;
    let col = Axis::new(3, None, None)?;
    let sparse = Matrix::new(
        r.clone(),
        col.clone(),
        Exceptions(z, vec![(1, one), (3, two), (5, three)]),
        Property::GENERAL,
    )?;
    let right = Vector::new(col, Values([one, two, three]))?;
    let left = Vector::new(r, Values([two, four]))?;
    let y = (&sparse)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&right, Pairing::ALIGNED)?
        .finish();
    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, F64, 7.0)?);
    assert_eq!(y.read_component(Flat(2))?, scalar!(Real, F64, 6.0)?);
    let tr = Matrix::borrow(
        sparse.as_tensor(),
        [Role::COLUMN, Role::ROW],
        Property::GENERAL,
    )?;
    let z = (&tr)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&left, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 16);
    assert_eq!(z.read_component(Flat(1))?, two);
    assert_eq!(z.read_component(Flat(2))?, scalar!(Real, F64, 12.0)?);
    assert_eq!(z.read_component(Flat(3))?, four);
    let again = (&tr)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&left, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(again.read_component(Flat(2))?, scalar!(Real, F64, 12.0)?);
    let mut left = left;
    left.write_component(Flat(1), one)?;
    let next = (&tr)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&left, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 16);
    assert_eq!(next.read_component(Flat(3))?, two);
    check_sparse(rt)?;
    check_pinned_outputs(rt)?;
    check_mixed_sparse(rt)?;
    check_zero_operator(rt)?;
    check_partial_placement(rt)?;
    check_complex_reduction_placement(rt)?;
    // Automatic placement may change between calculations, and never
    // replays one request. A cold dot pays more to upload than to run locally.
    let axis = Axis::new(1 << 20, None, None)?;
    let mut large = Vector::new(axis, Values(vec![one; 1 << 20]))?;
    let start = rt.statistics();
    for _ in 0..7 {
        let r = (&large)
            .result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .inner_product(&large, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
            .finish();
        assert_eq!(r, scalar!(Real, F64, 1048576.0)?);
    }
    let interval = rt.statistics().since(&start)?;
    assert_eq!(interval.events().count(), 7);
    assert_eq!(interval.events().next().unwrap().device, None);
    let last = interval.events().last().unwrap();
    assert_eq!(last.device, Some(usage[0].device));
    assert_eq!(last.upload_bytes, 0);
    // A different reduction can reuse the resident generation immediately.
    let start = rt.statistics();
    let length = (&large)
        .result_in(NEW_OBJ)
        .execute_on(AUTOMATIC)
        .euclidean_norm()?
        .finish();
    let total: Scalar<Real, F64> = (&large.as_tensor())
        .result_in(NEW_OBJ)
        .execute_on(AUTOMATIC)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(length, scalar!(Real, F64, 1024.0)?);
    assert_eq!(total, scalar!(Real, F64, 1048576.0)?);
    let interval = rt.statistics().since(&start)?;
    for op in ["euclidean_norm", "reduce"] {
        let event = interval.events().find(|e| e.operation == op).unwrap();
        assert_eq!(event.device, Some(usage[0].device));
        assert_eq!(event.upload_bytes, 0);
    }
    // Editing one entry invalidates both the residence and the reuse history.
    large.write_component(Flat(1), two)?;
    let changed: Scalar<Real, F64> = (&large.as_tensor())
        .result_in(NEW_OBJ)
        .execute_on(AUTOMATIC)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().device, None);
    assert_eq!(changed, scalar!(Real, F64, 1048577.0)?);
    // Concurrent local overrides share one immutable input and must not
    // affect the placement of a different thread or the process default.
    let device = usage[0].device;
    let start = rt.statistics();
    let barrier = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        for placement in [
            Execution::from(CPU),
            Execution::device(device),
            Execution::from(GPU),
            Execution::from(CPU),
        ] {
            let input = &large;
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                for _ in 0..4 {
                    let total: Scalar<Real, F64> = (&input.as_tensor())
                        .result_in(NEW_OBJ)
                        .execute_on(placement)
                        .reduce(Reduction::SUM, [1])
                        .unwrap()
                        .finish();
                    assert_eq!(total, changed);
                }
            });
        }
    });
    let interval = rt.statistics().since(&start)?;
    let calls = interval
        .events()
        .filter(|e| e.operation == "reduce")
        .collect::<Vec<_>>();
    assert_eq!(calls.len(), 16);
    assert_eq!(calls.iter().filter(|e| e.device == Some(device)).count(), 8);
    assert_eq!(calls.iter().filter(|e| e.device.is_none()).count(), 8);
    assert_eq!(interval.config().execution, Execution::from(GPU));

    // A typed column extraction is strided and keeps its singleton axis.
    let m = Matrix::new(
        Axis::new(3, None, None)?,
        Axis::new(3, None, None)?,
        Values([one, two, three, two, four, five, three, five, one]),
        Property::SYMMETRIC,
    )?;
    let sub = (&m)
        .result_in(NEW_OBJ)
        .extract_slice(Block(2..=3, 2..=3))?
        .finish();
    assert_eq!(sub.describe().properties, Property::SYMMETRIC);
    let column = (&sub)
        .result_in(NEW_OBJ)
        .extract_slice(Column(Position(1)))?
        .finish();
    let event = rt.statistics().events().last().unwrap().clone();
    assert_eq!(
        (event.operation, event.device),
        ("extract_slice", Some(device))
    );
    assert_eq!(column.describe().tensor.shape, [2, 1]);
    assert_eq!(column.read_component(Flat(1))?, four);
    assert_eq!(column.read_component(Flat(2))?, five);
    Ok(())
}

fn check_overlapping_views(rt: &Runtime) -> Result<()> {
    let one = scalar!(Real, I16, 1)?;
    let two = scalar!(Real, I16, 2)?;
    let four = scalar!(Real, I16, 4)?;
    let eight = scalar!(Real, I16, 8)?;
    let mut x = Tensor::new(
        [Axis::new(6, None, None)?],
        Values([one, one, two, four, eight, eight]),
    )?;
    let range = |start| Selection([AxisSelection::range(start, start + 2, 1)]);
    for pass in 0..2 {
        let a: View<_, _, 1> = x.borrow_slice(range(2), Access::READ)?;
        let b: View<_, _, 1> = x.borrow_slice(range(3), Access::READ)?;
        let out = (&b)
            .result_in(NEW_OBJ)
            .componentwise_division(&a, Pairing::ALIGNED)?
            .finish();
        let last = rt.statistics().events().last().unwrap().clone();
        assert_eq!((last.upload_bytes, last.download_bytes), (8, 6));
        assert_eq!(
            out.read_component(Flat(1))?,
            if pass == 0 { two } else { one }
        );
        assert_eq!(out.read_component(Flat(3))?, two);
        let sub = (&a)
            .result_in(NEW_OBJ)
            .componentwise_subtraction(&b, Pairing::ALIGNED)?
            .finish();
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
        assert_eq!(sub.read_component(Flat(3))?, scalar!(Real, I16, -4)?);
        let square = (&a)
            .result_in(NEW_OBJ)
            .componentwise_multiplication(&a, Pairing::ALIGNED)?
            .finish();
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 6);
        assert_eq!(square.read_component(Flat(3))?, scalar!(Real, I16, 16)?);
        x.write_component(Flat(2), two)?;
    }
    x.write_component(Flat(4), scalar!(Real, I16, 0)?)?;
    let left: View<_, _, 1> = x.borrow_slice(range(3), Access::READ)?;
    let right: View<_, _, 1> = x.borrow_slice(range(2), Access::READ)?;
    let failure = (&left)
        .result_in(NEW_OBJ)
        .componentwise_division(&right, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(failure.reason, Reason::DivisionByZero);
    assert_eq!(failure.coordinate, [3]);
    assert_eq!(failure.owner_coordinate, [5]);
    Ok(())
}

fn check_window_assignment(rt: &Runtime) -> Result<()> {
    const N: usize = 8195;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let half = scalar!(Real, F64, 0.5)?;
    let mut numbers = vec![zero; N];
    numbers[0] = one;
    numbers[N - 1] = scalar!(Real, F64, 2.0)?;
    let mut x = Tensor::new([Axis::new(N, None, None)?], Values(numbers))?;
    let range = |start| Selection([AxisSelection::range(start, start + N - 3, 1)]);
    for step in 0..5 {
        if step == 3 {
            // An unrelated host edit retires the last assignment's provenance.
            x.write_component(Flat(3), one)?;
        }
        let a: View<_, _, 1> = x.borrow_slice(range(1), Access::READ)?;
        let b: View<_, _, 1> = x.borrow_slice(range(3), Access::READ)?;
        let sum = (&a)
            .result_in(NEW_OBJ)
            .componentwise_addition(&b, Pairing::ALIGNED)?;
        let bytes = rt.statistics().events().last().unwrap().upload_bytes;
        assert_eq!(
            bytes,
            if step == 0 || step == 3 {
                N as u128 * 8
            } else {
                16
            }
        );
        let out = sum.scalar_multiplication(&half)?.finish();
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 8);
        x.write_slice(range(2), &out, Conflict::REJECT)?;
        if step == 3 {
            assert_eq!(x.read_component(Flat(2))?, one);
        }
    }
    assert_eq!(x.read_component(Flat(N - 5))?, scalar!(Real, F64, 0.0625)?);
    Ok(())
}

fn check_determinants() -> Result<()> {
    let pair = Axis::new(2, None, None)?;
    let axis = Axis::new(3, None, None)?;
    let (z, a, b, c, d) = (
        scalar!(Real, I16, 0)?,
        scalar!(Real, I16, 1)?,
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, 3)?,
        scalar!(Real, I16, 4)?,
    );
    let input = [z, b, a, b, z, a, a, c, d];
    let m = Matrix::new(axis.clone(), axis.clone(), Values(input), Property::GENERAL)?;
    assert_eq!(
        (&m).result_in(NEW_OBJ).determinant()?.finish(),
        scalar!(Real, I16, -8)?
    );
    let tensor = (&m.as_tensor()).result_in(NEW_OBJ).convert(F64)?.finish();
    let float = Matrix::from_tensor(tensor, [Role::ROW, Role::COLUMN], Property::GENERAL).unwrap();
    assert_eq!(
        (&float).result_in(NEW_OBJ).determinant()?.finish(),
        (&float)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .determinant()?
            .finish()
    );
    let batch: Family<Matrix<Real, I16>, 3> = Family::new(
        pair.clone(),
        [axis.clone(), axis.clone()],
        Values([z, b, a, b, z, a, a, c, d, b, z, a, z, b, a, a, c, d]),
    )?;
    let det: Family<Scalar<Real, I16>, 1> = (&batch).result_in(NEW_OBJ).determinant()?.finish();
    assert_eq!(det.read_component(Flat(1))?, scalar!(Real, I16, -8)?);
    assert_eq!(det.read_component(Flat(2))?, scalar!(Real, I16, 8)?);
    let big = scalar!(Real, I16, 300)?;
    let fail = Matrix::new(
        axis.clone(),
        axis.clone(),
        Values([big, z, z, z, big, z, z, z, a]),
        Property::GENERAL,
    )?;
    let err = (&fail).result_in(NEW_OBJ).determinant().unwrap_err();
    assert_eq!((err.reason, err.coordinate), (Reason::Overflow, vec![2, 2]));
    assert_eq!(fail.read_component(Flat(5))?, big);
    let mixed: Family<Matrix<Real, I16>, 3> = Family::new(
        pair.clone(),
        [pair.clone(), pair.clone()],
        Values([a, b, c, d, big, z, z, big]),
    )?;
    let err = (&mixed).result_in(NEW_OBJ).determinant::<1>().unwrap_err();
    assert_eq!((err.reason, err.coordinate), (Reason::Overflow, vec![2]));
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let a = scalar!(Complex, F64, 1.0, 0.0)?;
    let b = scalar!(Complex, F64, 2.0, 0.0)?;
    let m = Matrix::new(
        axis.clone(),
        axis,
        Values([i, z, a, z, b, z, a, z, i]),
        Property::GENERAL,
    )?;
    assert_eq!(
        (&m).result_in(NEW_OBJ).determinant()?.finish(),
        scalar!(Complex, F64, -4.0, 0.0)?
    );
    let empty = Axis::new(0, None, None)?;
    let m = Matrix::new(empty.clone(), empty, Fill(z), Property::GENERAL)?;
    assert_eq!((&m).result_in(NEW_OBJ).determinant()?.finish(), a);
    Ok(())
}

fn check_short(rt: &Runtime) -> Result<()> {
    use zerocopy::IntoBytes;
    let one = scalar!(Real,F16,bits 0x3c00)?;
    let half_ulp = scalar!(Real,F16,bits 0x1000)?;
    let sum = (&one)
        .result_in(NEW_OBJ)
        .scalar_addition(&half_ulp)?
        .scalar_addition(&half_ulp)?
        .finish();
    assert_eq!(sum, one);
    let last = rt.statistics().events().last().unwrap().clone();
    assert!(last.emulated && last.device.is_some());
    let max = scalar!(Real,F16,bits 0x7bff)?;
    let two = scalar!(Real,F16,bits 0x4000)?;
    assert_eq!(
        (&max)
            .result_in(NEW_OBJ)
            .scalar_multiplication(&two)?
            .finish(),
        scalar!(Real,F16,bits 0x7c00)?
    );
    let small = scalar!(Real,F16,bits 1)?;
    assert_eq!(
        (&small).result_in(NEW_OBJ).scalar_division(&two)?.finish(),
        scalar!(Real,F16,bits 0)?
    );
    let imag = scalar!(Complex,BF16,bits 0x3f80,0xc040)?;
    let u = scalar!(Complex,BF16,bits 0x4020,0x3fc0)?;
    let x = (&imag)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&u)?
        .scalar_division(&imag)?
        .finish();
    let y = (&imag)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .scalar_multiplication(&u)?
        .scalar_division(&imag)?
        .finish();
    assert_eq!(x.as_bytes(), y.as_bytes());
    // Exhaust every finite E5M2 input pair, including both signs of zero.
    let mut left = Vec::new();
    let mut right = Vec::new();
    for a in (0..256).filter(|x| x & 127 < 124) {
        for b in (0..256).filter(|x| x & 127 < 124) {
            left.push(Scalar::<Real, F8E5M2>::__bits([a])?);
            right.push(Scalar::<Real, F8E5M2>::__bits([b])?);
        }
    }
    let n = left.len();
    let axis = Axis::new(n, None, None)?;
    let a = Tensor::new([axis.clone()], Values(left))?;
    let mut b = Tensor::new([axis], Values(right))?;
    macro_rules! check {
        ($op:ident) => {{
            let x = (&a).result_in(NEW_OBJ).$op(&b, Pairing::ALIGNED)?.finish();
            let y = (&a)
                .result_in(NEW_OBJ)
                .execute_on(CPU)
                .$op(&b, Pairing::ALIGNED)?
                .finish();
            for i in 1..=n {
                let gpu = x.read_component(Flat(i))?;
                let cpu = y.read_component(Flat(i))?;
                assert_eq!(gpu.as_bytes(), cpu.as_bytes(), "{} at {i}", stringify!($op));
            }
        }};
    }
    check!(componentwise_addition);
    check!(componentwise_subtraction);
    check!(componentwise_multiplication);
    // Both signs of zero remain covered by the other operations. For
    // division check the first invalid pair and compare all valid pairs.
    for placement in [Execution::from(CPU), Execution::from(GPU)] {
        let e = (&a)
            .result_in(NEW_OBJ)
            .execute_on(placement)
            .componentwise_division(&b, Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!((e.reason, e.coordinate), (Reason::DivisionByZero, vec![1]));
    }
    for i in 1..=n {
        if matches!(b.read_component(Flat(i))?.as_bytes(), [0] | [128]) {
            b.write_component(Flat(i), scalar!(Real,F8E5M2,bits 0x3c)?)?;
        }
    }
    check!(componentwise_division);
    Ok(())
}

fn check_zero_operator(rt: &Runtime) -> Result<()> {
    let n = 100_000;
    let axis = Axis::new(n, None, None)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let mut edited = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(zero, vec![(n * n, one)]),
        Property::GENERAL,
    )?;
    let v = Vector::new(axis.clone(), Fill(one))?;
    edited.write_component(Flat(n * n), zero)?;
    let blank = Matrix::new(axis.clone(), axis, Fill(zero), Property::GENERAL)?;
    for matrix in [&edited, &blank] {
        let y = matrix
            .result_in(NEW_OBJ)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.device.is_some());
        assert_eq!(
            (event.upload_bytes, event.download_bytes),
            (0, (n * 8) as u128)
        );
        assert_eq!(y.read_component(Flat(n))?, zero);
        assert_eq!(y.read_component(Flat(1))?, zero);
    }
    Ok(())
}

fn check_pinned_outputs(rt: &Runtime) -> Result<()> {
    let config = rt.statistics().config();
    rt.configure(config.limit(RAM, mib(64)))?;
    let n = 8193;
    let size = n * 8;
    let one = scalar!(Real, F64, 1.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let x = Tensor::new([Axis::new(n, None, None)?], Values(vec![one; n]))?;
    let base = rt.memory_usage().0;
    let mut y = (&x)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(rt.memory_usage().0, base + size);
    let snapshot = Dataset::new([("y", &y)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    y.write_component(Flat(n), one)?;
    assert_eq!(y.read_component(Flat(n))?, one);
    drop(y);
    for _ in 0..5 {
        let mut z = (&x)
            .result_in(NEW_OBJ)
            .scalar_multiplication(&one)?
            .finish();
        z.write_component(Flat(1), two)?;
        assert_eq!(z.read_component(Flat(1))?, two);
        drop(z);
        // One idle allocation and one live in the snapshot.
        assert_eq!(rt.memory_usage().0, base + 2 * size);
    }
    rt.configure(config.limit(RAM, bytes(base + size)))?;
    assert_eq!(rt.memory_usage().0, base + size);
    assert!(
        rt.configure(config.limit(RAM, bytes(base + size - 1)))
            .is_err()
    );
    rt.configure(config)?;
    let restored = snapshot.deserialize(Roots::ALL, Restore::READ)?;
    let old = restored.get::<Tensor<Real, F64, 1>>("y")?;
    assert_eq!(old.read_component(Flat(n))?, two);
    assert_eq!(old.read_component(Flat(1))?, two);
    drop(restored);
    drop(snapshot);
    rt.configure(config.limit(RAM, bytes(base)))?;
    assert_eq!(rt.memory_usage().0, base);
    rt.configure(config.limit(RAM, bytes(base + size)))?;
    let regular = (&x)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(regular.read_component(Flat(n))?, two);
    drop(regular);
    assert_eq!(rt.memory_usage().0, base);
    rt.configure(config)?;
    // Keep the newest four sizes, including a repeated size, then
    // reclaim them all when a normal host allocation needs the space.
    let mut recent = Vec::new();
    for count in [n, n + 1, n + 2, n + 3, n + 1, n + 4, n + 5] {
        let input = Tensor::new([Axis::new(count, None, None)?], Values(vec![one; count]))?;
        let out = (&input)
            .result_in(NEW_OBJ)
            .scalar_multiplication(&two)?
            .finish();
        assert_eq!(out.read_component(Flat(count))?, two);
        drop((out, input));
        recent.retain(|&i| i != count);
        recent.push(count);
        if recent.len() > 4 {
            recent.remove(0);
        }
        assert_eq!(rt.memory_usage().0, base + recent.iter().sum::<usize>() * 8);
    }
    rt.configure(config.limit(RAM, mib(32)))?;
    // Trigger reclamation through an ordinary claim without changing policy.
    let current = rt.memory_usage().0;
    drop(
        (&x).result_in(NEW_OBJ)
            .scalar_multiplication(&one)?
            .finish(),
    );
    assert_eq!(rt.memory_usage().0, current + size);
    let extra = (32 * 1024 * 1024 - current) / 8;
    let host = Tensor::new([Axis::new(extra, None, None)?], Values(vec![one; extra]))?;
    assert_eq!(rt.memory_usage().0, current + extra * 8);
    drop(host);
    assert_eq!(rt.memory_usage().0, current);
    rt.configure(config)?;
    Ok(())
}

fn check_mixed_sparse(rt: &Runtime) -> Result<()> {
    let n = 8193;
    let z = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let axis = Axis::new(n, None, None)?;
    let terms: Vec<_> = (0..n).map(|i| (i * n + (i + 1) % n + 1, two)).collect();
    let m = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(z, terms),
        Property::GENERAL,
    )?;
    let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let mut values = vec![z; n];
    values[0] = one;
    let v = Vector::new(axis, Values(values))?;
    let config = rt.statistics().config();
    let run = |target: Execution| -> Result<()> {
        let direct = (&m)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(direct.read_component(Flat(n))?, two);
        assert_eq!(direct.read_component(Flat(2))?, z);
        drop(direct);
        let reverse = (&t)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(reverse.read_component(Flat(n))?, z);
        assert_eq!(reverse.read_component(Flat(2))?, two);
        Ok(())
    };
    // Clear idle host pages from unrelated earlier operations.
    rt.configure(config.limit(RAM, mib(64)))?;
    rt.configure(config)?;
    let base = rt.memory_usage().0;
    run(CPU.into())?;
    let cached = rt.memory_usage().0;
    assert!(cached > base);
    // Only enough additional RAM for one output vector. Both the library
    // path and the two ordered uploads must reuse the CPU's packed rows.
    for policy in [false, true] {
        rt.configure(config.bitwise(policy).limit(RAM, bytes(cached + n * 8)))?;
        run(GPU.into())?;
        // The final vector can be idle in the page pool. Evict it before
        // checking that both packed operators are still accounted for.
        rt.configure(config.bitwise(policy).limit(RAM, bytes(cached)))?;
        assert_eq!(rt.memory_usage().0, cached);
    }
    rt.configure(config)?;
    Ok(())
}

fn check_sparse(rt: &Runtime) -> Result<()> {
    let r = Axis::new(2, None, None)?;
    let c = Axis::new(3, None, None)?;
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let x = scalar!(Complex, F64, 1.0, 2.0)?;
    let m = Matrix::new(
        r.clone(),
        c.clone(),
        Exceptions(z, vec![(1, i), (3, x), (5, i)]),
        Property::GENERAL,
    )?;
    let v = Vector::new(c.clone(), Values([x, i, i]))?;
    let y = (&m)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&v, Pairing::ALIGNED)?
        .finish();
    assert!(rt.statistics().events().last().unwrap().blas);
    assert_eq!(
        y.read_component(Flat(1))?,
        scalar!(Complex, F64, -4.0, 2.0)?
    );
    assert_eq!(
        y.read_component(Flat(2))?,
        scalar!(Complex, F64, -1.0, 0.0)?
    );
    let v = Vector::new(r.clone(), Values([x, i]))?;
    let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let y = (&t)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&v, Pairing::ALIGNED)?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 32);
    let ordinary = rt.statistics().config();
    rt.configure(RuntimeConfig {
        bitwise: true,
        ..ordinary
    })?;
    let ordered = (&t)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&v, Pairing::ALIGNED)?
        .finish();
    assert!(!rt.statistics().events().last().unwrap().blas);
    for j in 1..=3 {
        assert_eq!(ordered.read_component(Flat(j))?, y.read_component(Flat(j))?);
    }
    // The first orientation reserves enough room for both small operators.
    // Switching back should change only the input vector.
    let right = Vector::new(c.clone(), Values([x, i, i]))?;
    for _ in 0..3 {
        let direct = (&m)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&right, Pairing::ALIGNED)?
            .finish();
        assert_eq!(
            direct.read_component(Flat(1))?,
            scalar!(Complex, F64, -4.0, 2.0)?
        );
        let back = (&t)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 32);
        assert_eq!(back.read_component(Flat(3))?, y.read_component(Flat(3))?);
    }
    rt.configure(ordinary)?;
    let z = scalar!(Real, I8, 0)?;
    let big = scalar!(Real, I8, 127)?;
    let one = scalar!(Real, I8, 1)?;
    let two = scalar!(Real, I8, 2)?;
    let m = Matrix::new(
        r.clone(),
        c,
        Exceptions(z, vec![(1, big), (2, big), (4, big)]),
        Property::GENERAL,
    )?;
    let t = Matrix::borrow(m.as_tensor(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let v = Vector::new(r, Values([one, one]))?;
    let err = (&t)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&v, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!((err.reason, err.coordinate), (Reason::Overflow, vec![1, 2]));
    // More than 2^31 logical entries and only two stored coefficients. A
    // dense expansion cannot fit the runtime's RAM or VRAM budget.
    let n = 100_000;
    let axis = Axis::new(n, None, None)?;
    let huge = Matrix::new(
        axis.clone(),
        axis.clone(),
        Exceptions(z, vec![(2, two), (n * n, one)]),
        Property::GENERAL,
    )?;
    let v = Vector::new(axis, Values(vec![two; n]))?;
    let result = (&huge)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&v, Pairing::ALIGNED)?
        .finish();
    assert!(rt.statistics().events().last().unwrap().upload_bytes < 1_000_000);
    assert_eq!(result.read_component(Flat(1))?, scalar!(Real, I8, 4)?);
    assert_eq!(result.read_component(Flat(2))?, z);
    assert_eq!(result.read_component(Flat(n))?, two);
    Ok(())
}

fn check_reduction_locations(rt: &Runtime) -> Result<()> {
    let n = 65_539;
    let mut long = vec![scalar!(Real, F32, 1.0)?; 2 * n];
    long[16] = scalar!(Real, F32, 2.0)?;
    long[n] = scalar!(Real, F32, -0.5)?;
    let mut singleton = Tensor::new(
        [
            Axis::new(2, None, None)?,
            Axis::new(1, None, None)?,
            Axis::new(n, None, None)?,
        ],
        Values(long),
    )?;
    for target in [Execution::from(CPU), Execution::from(GPU)] {
        for (op, expected) in [
            (Reduction::MINIMUM, scalar!(Real, F32, -0.5)?),
            (Reduction::MAXIMUM, scalar!(Real, F32, 2.0)?),
            (Reduction::PRODUCT, scalar!(Real, F32, -1.0)?),
        ] {
            let out: Tensor<Real, F32, 1> = (&singleton)
                .result_in(NEW_OBJ)
                .execute_on(target)
                .reduce(op, [3, 1])?
                .finish();
            assert_eq!(out.read_component(Flat(1))?, expected);
        }
    }
    singleton.write_component(Canonical([2, 1, 153]), scalar!(Real,F32,bits 0x7fc00001)?)?;
    for target in [Execution::from(CPU), Execution::from(GPU)] {
        let error = (&singleton)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .reduce::<Tensor<Real, F32, 1>>(Reduction::MINIMUM, [1, 3])
            .unwrap_err();
        assert_eq!(error.coordinate, [2, 1, 153]);
    }
    let a = Axis::new(2, None, None)?;
    let b = Axis::new(3, None, None)?;
    let big = scalar!(Real, I8, 120)?;
    let small = scalar!(Real, I8, 4)?;
    let middle = scalar!(Real, I8, 6)?;
    // Column two fails first, even though column one also fails later.
    let x = Tensor::new(
        [b.clone(), a.clone()],
        Values([big, big, small, big, middle, small]),
    )?;
    let v = x.permute([2, 1], Access::READ)?;
    let nan = scalar!(Real,F32,bits 0x7fc00001)?;
    let zero = scalar!(Real, F32, 0.0)?;
    let unordered = Tensor::new(
        [b.clone(), a.clone()],
        Values([zero, nan, zero, zero, nan, zero]),
    )?;
    for target in [Execution::from(CPU), Execution::from(GPU)] {
        let error = (&x)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .reduce::<Tensor<Real, I8, 1>>(Reduction::SUM, [1])
            .unwrap_err();
        assert_eq!(
            (error.reason, error.coordinate),
            (Reason::Overflow, vec![2, 2])
        );
        let error = (&v)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .reduce::<Tensor<Real, I8, 1>>(Reduction::SUM, [2])
            .unwrap_err();
        assert_eq!(
            (error.reason, error.coordinate),
            (Reason::Overflow, vec![1, 3])
        );
        assert_eq!(error.owner_coordinate, [3, 1]);
        for op in [Reduction::MINIMUM, Reduction::MAXIMUM] {
            let error = (&unordered)
                .result_in(NEW_OBJ)
                .execute_on(target)
                .reduce::<Tensor<Real, F32, 1>>(op, [1])
                .unwrap_err();
            assert_eq!(
                (error.reason, error.coordinate),
                (Reason::NoKernel, vec![2, 2])
            );
        }
    }
    let interleaved = Tensor::new(
        [a.clone(), b.clone(), a.clone()],
        Values([
            big, small, big, big, small, small, small, middle, small, small, big, big,
        ]),
    )?;
    for target in [Execution::from(CPU), Execution::from(GPU)] {
        let error = (&interleaved)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .reduce::<Tensor<Real, I8, 1>>(Reduction::SUM, [3, 1])
            .unwrap_err();
        assert_eq!(
            (error.reason, error.coordinate),
            (Reason::Overflow, vec![1, 2, 2])
        );
    }
    let one = scalar!(Real, I8, 1)?;
    let two = scalar!(Real, I8, 2)?;
    let data = Tensor::new(
        [a.clone(), b, a],
        Values([one, two, two, one, one, one, two, one, one, two, one, two]),
    )?;
    for (j, op) in [
        Reduction::SUM,
        Reduction::PRODUCT,
        Reduction::MINIMUM,
        Reduction::MAXIMUM,
    ]
    .into_iter()
    .enumerate()
    {
        let reference = (&data)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .reduce::<Tensor<Real, I8, 1>>(op, [1, 3])?
            .finish();
        let device = (&data)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .reduce::<Tensor<Real, I8, 1>>(op, [3, 1])?
            .finish();
        assert_eq!(
            rt.statistics().events().last().unwrap().upload_bytes,
            if j == 0 { 12 } else { 0 }
        );
        for i in 1..=3 {
            assert_eq!(
                device.read_component(Flat(i))?,
                reference.read_component(Flat(i))?
            );
        }
    }
    Ok(())
}

fn check_narrow_products(rt: &Runtime) -> Result<()> {
    let rows = 4099;
    let a = Axis::new(rows, None, None)?;
    let b = Axis::new(3, None, None)?;
    let c = Axis::new(4, None, None)?;
    let one = scalar!(Real, F64, 1.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let mut values = vec![one; rows * 12];
    for i in 0..rows {
        values[12 * i + i % 12] = two;
    }
    let input = Tensor::new([a, b.clone(), c.clone()], Values(values))?;
    let mut rhs = [one; 12];
    rhs[3] = two;
    let weights = Tensor::new([c, b], Values(rhs))?;
    let execute = |target| -> Result<Tensor<Real, F64, 1>> {
        Ok((&input)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .tensor_contraction(&weights, [(2, 2), (3, 1)])?
            .finish())
    };
    let reference = execute(Execution::from(CPU))?;
    let result = execute(Execution::from(GPU))?;
    let event = rt.statistics().events().last().unwrap().clone();
    assert!(event.device.is_some() && !event.blas);
    assert_eq!(event.upload_bytes, ((rows + 1) * 12 * 8) as u128);
    let repeated = execute(Execution::from(GPU))?;
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    for i in 1..=rows {
        assert_eq!(
            result.read_component(Flat(i))?,
            reference.read_component(Flat(i))?
        );
        assert_eq!(
            repeated.read_component(Flat(i))?,
            reference.read_component(Flat(i))?
        );
    }
    // The same square input is used with two different orders.
    let axis = Axis::new(2, None, None)?;
    let square = Tensor::new([axis.clone(), axis], Values([one, two, one, one]))?;
    for (pairs, answer) in [
        ([(1, 1), (2, 2)], scalar!(Real, F64, 7.0)?),
        ([(1, 2), (2, 1)], scalar!(Real, F64, 6.0)?),
        ([(2, 1), (1, 2)], scalar!(Real, F64, 6.0)?),
    ] {
        let sum: Scalar<Real, F64> = (&square)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .tensor_contraction(&square, pairs)?
            .finish();
        assert_eq!(sum, answer);
    }
    Ok(())
}

fn check_contraction_locations() -> Result<()> {
    let a = Axis::new(2, None, None)?;
    let large = scalar!(Real, I8, 120)?;
    let two = scalar!(Real, I8, 2)?;
    let z = scalar!(Real, I8, 0)?;
    let one = scalar!(Real, I8, 1)?;
    let x = Tensor::new(
        [a.clone(), a.clone(), a.clone()],
        Values([one, one, one, one, large, one, one, large]),
    )?;
    let rhs = Tensor::new([a.clone(), a.clone()], Values([one, two, one, two]))?;
    let trace = Matrix::new(
        a.clone(),
        a.clone(),
        Values([large, z, z, large]),
        Property::GENERAL,
    )?;
    let input: Family<Matrix<Real, I8>, 3> = Family::new(
        a.clone(),
        [a.clone(), a.clone()],
        Values([one, z, z, one, one, z, z, large]),
    )?;
    let other: Family<Matrix<Real, I8>, 3> = Family::new(
        a.clone(),
        [a.clone(), a],
        Values([two, z, z, two, two, z, z, two]),
    )?;
    for target in [Execution::from(CPU), Execution::from(GPU)] {
        let e = (&x)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .tensor_contraction::<Tensor<Real, I8, 3>, 2>(&rhs, [(1, 1)])
            .unwrap_err();
        assert_eq!((e.reason, e.coordinate), (Reason::Overflow, vec![2, 1, 1]));
        let e = (&x)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .tensor_product::<Tensor<Real, I8, 5>, 2>(&rhs)
            .unwrap_err();
        assert_eq!((e.reason, e.coordinate), (Reason::Overflow, vec![2, 1, 1]));
        let e = (&trace)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .trace(Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!((e.reason, e.coordinate), (Reason::Overflow, vec![2, 2]));
        let e = (&input)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .matrix_multiplication::<_, 3, 3>(&other, Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!((e.reason, e.coordinate), (Reason::Overflow, vec![2, 2, 2]));
    }
    Ok(())
}

fn check_storage_encodings() -> Result<()> {
    use zerocopy::IntoBytes;
    let axis = Axis::new(2, None, None)?;
    // Each non-NaN pair, including both zero orders and the largest
    // finite exponent, in both directions of the comparison.
    let finite: Vec<_> = (0..=255u128)
        .filter(|b| b & 127 != 127)
        .map(|b| Scalar::<Real, F8E4M3FN>::__bits([b]))
        .collect::<Result<_>>()?;
    let mut rows = Vec::new();
    for &x in &finite {
        for &y in &finite {
            rows.extend([x, y]);
        }
    }
    let n = rows.len() / 2;
    let values = Tensor::new([Axis::new(n, None, None)?, axis.clone()], Values(rows))?;
    for op in [Reduction::MINIMUM, Reduction::MAXIMUM] {
        let cpu = (&values)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .reduce::<Tensor<Real, F8E4M3FN, 1>>(op, [2])?
            .finish();
        let gpu = (&values)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .reduce::<Tensor<Real, F8E4M3FN, 1>>(op, [2])?
            .finish();
        for i in 1..=n {
            assert_eq!(
                cpu.read_component(Flat(i))?.as_bytes(),
                gpu.read_component(Flat(i))?.as_bytes()
            );
        }
    }
    let z = scalar!(Complex,F8E4M3FN,bits 0x80,0xff)?;
    assert_eq!(
        (&z).result_in(NEW_OBJ)
            .additive_inverse()?
            .finish()
            .as_bytes(),
        &[0x00, 0x7f]
    );
    let z = scalar!(Complex,F128,bits 0xffff8000000000000000000000000001,0x80000000000000000000000000000000)?;
    let b = scalar!(Complex,F128,bits 0x40000000000000000000000000000001,1)?;
    let matrix = Matrix::new(
        axis.clone(),
        axis.clone(),
        Values([z, z, b, b]),
        Property::GENERAL,
    )?;
    let adjoint = (&matrix)
        .result_in(NEW_OBJ)
        .transpose(Transpose::CONJUGATE)?
        .finish();
    let diagonal = (&adjoint)
        .result_in(NEW_OBJ)
        .diagonal(Pairing::ALIGNED)?
        .finish();
    let expected = (&z)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .complex_conjugate()?
        .finish();
    assert_eq!(
        diagonal.read_component(Flat(1))?.as_bytes(),
        expected.as_bytes()
    );
    assert_eq!(
        adjoint.read_component(Flat(2))?.as_bytes(),
        (&b).result_in(NEW_OBJ)
            .execute_on(CPU)
            .complex_conjugate()?
            .finish()
            .as_bytes()
    );
    let x = scalar!(Real,F128,bits 0x3fff0000000000000000000000000001)?;
    let y = scalar!(Real,F128,bits 0x3fff0000000000000000000000000000)?;
    let inf = scalar!(Real,F128,bits 0x7fff0000000000000000000000000000)?;
    let signed = (&x).result_in(NEW_OBJ).additive_inverse()?.finish();
    let t = Tensor::new([axis.clone(), axis.clone()], Values([x, inf, y, signed]))?;
    let min = (&t)
        .result_in(NEW_OBJ)
        .reduce::<Tensor<Real, F128, 1>>(Reduction::MINIMUM, [1])?
        .finish();
    assert_eq!(min.read_component(Flat(1))?, y);
    assert_eq!(min.read_component(Flat(2))?, signed);
    let nan = scalar!(Real,F128,bits 0x7fff0000000000000000000000000001)?;
    let t = Tensor::new([axis], Values([x, nan]))?;
    let failure = (&t)
        .result_in(NEW_OBJ)
        .reduce::<Scalar<Real, F128>>(Reduction::MAXIMUM, [1])
        .unwrap_err();
    assert_eq!(
        (failure.reason, failure.coordinate),
        (Reason::NoKernel, vec![2])
    );
    let mut keep = x;
    assert_eq!(
        (&mut keep)
            .result_in(SAME_OBJ)
            .scalar_addition(&y)
            .unwrap_err()
            .reason,
        Reason::NoKernel
    );
    assert_eq!(keep, x);
    Ok(())
}

fn check_shared_matrix(rt: &Runtime) -> Result<()> {
    let pair = Axis::new(2, None, None)?;
    let rows = Axis::new(3, None, None)?;
    let one = scalar!(Complex, F64, 1.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let q = scalar!(Complex, F64, -1.0, 2.0)?;
    let a = Matrix::new(
        rows,
        pair.clone(),
        Values([one, i, q, one, i, q]),
        Property::GENERAL,
    )?;
    let vectors: Family<Vector<Complex, F64>> =
        Family::new(pair.clone(), pair.clone(), Values([q, i, one, q]))?;
    let reference = (&vectors)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .matrix_vector_product(&a, Pairing::ALIGNED)?
        .finish();
    let config = rt.statistics().config();
    for ordered in [false, true] {
        rt.configure(config.bitwise(ordered))?;
        let actual = (&vectors)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .matrix_vector_product(&a, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        assert_eq!(event.blas, !ordered);
        assert_eq!(event.upload_bytes, if ordered { 0 } else { 160 });
        for p in 1..=6 {
            assert_eq!(
                actual.read_component(Flat(p))?,
                reference.read_component(Flat(p))?
            );
        }
    }
    rt.configure(config)?;
    let zero = scalar!(Real, I8, 0)?;
    let a = Matrix::new(
        pair.clone(),
        pair.clone(),
        Values([zero, zero, zero, scalar!(Real, I8, 2)?]),
        Property::GENERAL,
    )?;
    let hi = scalar!(Real, I8, 120)?;
    let mut vectors: Family<Vector<Real, I8>> =
        Family::new(pair.clone(), pair, Values([hi, zero, zero, hi]))?;
    let failure = (&mut vectors)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&a, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(
        (failure.reason, failure.coordinate),
        (Reason::Overflow, vec![2, 2])
    );
    assert_eq!(vectors.read_component(Flat(1))?, hi);
    Ok(())
}

fn check_reduction_chain(rt: &Runtime) -> Result<()> {
    let n = 8193;
    let a = Axis::new(3, None, None)?;
    let b = Axis::new(n, None, None)?;
    let c = Axis::new(4, None, None)?;
    let one = scalar!(Real, F64, 1.0)?;
    let input = Tensor::new([a, b, c], Values(vec![one; n * 12]))?;
    for axes in [[1, 3], [1, 2], [2, 3]] {
        let out: Tensor<Real, F64, 1> = (&input)
            .result_in(NEW_OBJ)
            .reduce(Reduction::SUM, axes)?
            .finish();
        let sum: Scalar<Real, F64> = (&out)
            .result_in(NEW_OBJ)
            .reduce(Reduction::SUM, [1])?
            .finish();
        assert_eq!(sum, scalar!(Real, F64, 98316.0)?);
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    }
    Ok(())
}

fn check_conversion_cache(rt: &Runtime) -> Result<()> {
    use zerocopy::IntoBytes;
    let inputs = [
        scalar!(Real, F64, -0.0)?,
        scalar!(Real, F64, 16777217.0)?,
        scalar!(Real,F64,bits 0x47efffffe0000000)?,
        scalar!(Real,F64,bits 0xb690000000000001)?,
        scalar!(Real,F64,bits 0x7ff0000000000000)?,
        scalar!(Real,F64,bits 0xfff0000000000001)?,
        scalar!(Real,F64,bits 0x7ff9000000000001)?,
        scalar!(Real, F64, 0.1)?,
    ];
    let axis = Axis::new(inputs.len(), None, None)?;
    let mut x = Tensor::new([axis], Values(inputs))?;
    let reference = (&x)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .convert(F32)?
        .finish();
    let wide = (&reference)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .convert(F64)?
        .finish();
    for i in 0..2 {
        let y = (&x).result_in(NEW_OBJ).convert(F32)?.finish();
        assert_eq!(
            rt.statistics().events().last().unwrap().upload_bytes,
            if i == 0 { 64 } else { 0 }
        );
        let z = (&y).result_in(NEW_OBJ).convert(F64)?.finish();
        assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
        for p in 1..=8 {
            let a = Flat(p);
            assert_eq!(
                y.read_component(a)?.as_bytes(),
                reference.read_component(a)?.as_bytes()
            );
            assert_eq!(
                z.read_component(a)?.as_bytes(),
                wide.read_component(a)?.as_bytes()
            );
        }
    }
    let high = scalar!(Real,F64,bits 0x47efffffe0000001)?;
    x.write_component(Flat(4), high)?;
    let failure = x.result_in(SAME_OBJ).convert(F32).unwrap_err();
    assert_eq!(failure.error.reason, Reason::OutOfRange);
    assert_eq!(failure.error.coordinate, [4]);
    assert_eq!(failure.input.read_component(Flat(4))?, high);
    Ok(())
}

fn check_member_readback(rt: &Runtime) -> Result<()> {
    let n = 8193;
    let members = Axis::new(n, None, None)?;
    let xyz = Axis::new(3, None, None)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let mut x: Family<Vector<Real, F64>> = Family::new(
        members.clone(),
        xyz.clone(),
        Values([two, zero, zero].repeat(n)),
    )?;
    let y: Family<Vector<Real, F64>> =
        Family::new(members, xyz, Values([zero, one, zero].repeat(n)))?;
    let id = x.describe().storage.id;
    (&mut x)
        .result_in(SAME_OBJ)
        .cross_product(&y, Pairing::ALIGNED)?
        .finish();
    assert_eq!(x.read_component(Flat(3 * n))?, two);
    (&mut x)
        .result_in(SAME_OBJ)
        .memberwise_l2_normalization()?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(x.describe().storage.id, id);
    assert_eq!(x.read_component(Flat(3 * n))?, one);
    let sizes: Family<Scalar<Real, F64>, 1> =
        (&x).result_in(NEW_OBJ).memberwise_l2_norm()?.finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    let sum: Scalar<Real, F64> = (&sizes.into_tensor())
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(rt.statistics().events().last().unwrap().upload_bytes, 0);
    assert_eq!(sum, scalar!(Real, F64, 8193.0)?);
    Ok(())
}

fn check_member_products(rt: &Runtime) -> Result<()> {
    let set = IndexSet::new(["a", "b"])?;
    let members = Axis::new(2, Some((&set, set.members().to_vec())), None)?;
    let xyz = Axis::new(3, None, None)?;
    let [z, one, two, three] = [
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
    ];
    let a: Family<Vector<Real, F64>> =
        Family::new(members.clone(), xyz.clone(), Values([one, z, z, z, one, z]))?;
    let mut b: Family<Vector<Real, F64>> = Family::new(
        members.clone(),
        xyz.clone(),
        Values([one, two, z, z, z, three]),
    )?;
    let upload = || rt.statistics().events().last().unwrap().upload_bytes;
    for pass in 0..3 {
        if pass == 2 {
            b.write_component(Flat(1), three)?;
        }
        let dots: Family<Scalar<Real, F64>, 1> = (&a)
            .result_in(NEW_OBJ)
            .inner_product(&b, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
            .finish();
        assert_eq!(upload(), [96, 0, 48][pass]);
        assert_eq!(
            dots.read_component(Flat(1))?,
            if pass == 2 { three } else { one }
        );
        assert_eq!(dots.read_component(Flat(2))?, z);
        let cross = (&a)
            .result_in(NEW_OBJ)
            .cross_product(&b, Pairing::ALIGNED)?
            .finish();
        assert_eq!(upload(), 0);
        assert_eq!(cross.read_component(Flat(3))?, two);
        assert_eq!(cross.read_component(Flat(4))?, three);
        let outer: Family<Matrix<Real, F64>, 3> = (&a)
            .result_in(NEW_OBJ)
            .outer_product(&b, Conjugation::NEITHER)?
            .finish();
        assert_eq!(upload(), 0);
        assert_eq!(outer.read_component(Canonical([2, 2, 3]))?, three);
        if pass == 2 {
            for _ in 0..2 {
                let product: Family<Vector<Real, F64>> = (&outer)
                    .result_in(NEW_OBJ)
                    .matrix_multiplication(&b, Pairing::ALIGNED)?
                    .finish();
                assert_eq!(upload(), 0);
                assert_eq!(
                    product.read_component(Canonical([2, 2]))?,
                    scalar!(Real, F64, 9.0)?
                );
            }
        }
    }
    // Identical dimensions can conceal a different member order. A
    // materialized gather cannot be cached under the original generation.
    let reversed = Axis::new(
        2,
        Some((&set, set.members().iter().rev().cloned().collect())),
        None,
    )?;
    let time = Axis::new(2, None, None)?;
    let rows: Family<Vector<Real, F64>, 3> = Family::new(
        [time, members],
        xyz.clone(),
        Values([one, z, z, z, one, z, z, z, one, one, z, z]),
    )?;
    let alternate: Family<Vector<Real, F64>> =
        Family::new(reversed, xyz, Values([z, three, z, two, z, one]))?;
    for placement in [Execution::from(CPU), Execution::from(GPU)] {
        let dots: Family<Scalar<Real, F64>, 2> = (&rows)
            .result_in(NEW_OBJ)
            .execute_on(placement)
            .inner_product(&alternate, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
            .finish();
        for (i, x) in [two, three, one, z].into_iter().enumerate() {
            assert_eq!(dots.read_component(Flat(i + 1))?, x);
        }
        let cross = (&rows)
            .result_in(NEW_OBJ)
            .execute_on(placement)
            .cross_product(&alternate, Pairing::ALIGNED)?
            .finish();
        assert_eq!(cross.read_component(Canonical([2, 1, 2]))?, two);
        assert_eq!(cross.read_component(Canonical([2, 2, 3]))?, three);
    }
    Ok(())
}

fn check_long_norms(rt: &Runtime) -> Result<()> {
    let n = 8193;
    let z = scalar!(Real, F64, 0.0)?;
    let a = scalar!(Real, F64, 3.0)?;
    let b = scalar!(Real, F64, 4.0)?;
    let tiny = scalar!(Real,F64,bits 1)?;
    let inf = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let nan = scalar!(Real,F64,bits 0x7ff8000000000001)?;
    for (first, last, expected) in [(tiny, z, tiny), (nan, inf, inf)] {
        let mut values = vec![z; n];
        values[0] = first;
        values[n - 1] = last;
        let x = Vector::new(Axis::new(n, None, None)?, Values(values))?;
        assert_eq!((&x).result_in(NEW_OBJ).euclidean_norm()?.finish(), expected);
        assert!(!rt.statistics().events().last().unwrap().blas);
    }
    let mut v = vec![z; n * 4];
    v[0] = a;
    v[n - 1] = b;
    v[n] = a;
    let pair = Axis::new(2, None, None)?;
    let mut vectors: Family<Vector<Real, F64>, 3> =
        Family::new([pair.clone(), pair], Axis::new(n, None, None)?, Values(v))?;
    let sizes: Family<Scalar<Real, F64>, 2> =
        (&vectors).result_in(NEW_OBJ).memberwise_l2_norm()?.finish();
    assert_eq!(sizes.read_component(Flat(1))?, scalar!(Real, F64, 5.0)?);
    let err = (&mut vectors)
        .result_in(SAME_OBJ)
        .memberwise_l2_normalization()
        .unwrap_err();
    assert_eq!(
        (err.reason, err.coordinate),
        (Reason::OutOfRange, vec![2, 1])
    );
    assert_eq!(vectors.read_component(Flat(1))?, a);
    assert_eq!(vectors.read_component(Flat(n))?, b);
    for i in [2 * n + 1, 3 * n + 1] {
        vectors.write_component(Flat(i), a)?;
    }
    (&mut vectors)
        .result_in(SAME_OBJ)
        .memberwise_l2_normalization()?
        .finish();
    assert!(rt.statistics().events().last().unwrap().device.is_some());
    assert_eq!(vectors.read_component(Flat(1))?, scalar!(Real, F64, 0.6)?);
    assert_eq!(vectors.read_component(Flat(n))?, scalar!(Real, F64, 0.8)?);
    assert_eq!(
        vectors.read_component(Flat(2 * n + 1))?,
        scalar!(Real, F64, 1.0)?
    );
    Ok(())
}

fn check_complex_reduction_placement(rt: &Runtime) -> Result<()> {
    let n = 1 << 20;
    let i = scalar!(Complex, F32, 0.0, 1.0)?;
    let one = scalar!(Complex, F32, 1.0, 0.0)?;
    let mut x = Vector::new(Axis::new(n, None, None)?, Values(vec![i; n]))?;
    let reduce = |v: &Vector<Complex, F32>, op| -> Result<_> {
        Ok((&v.as_tensor())
            .result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .reduce::<Scalar<_, _>>(op, [1])?
            .finish())
    };
    let mut moved = false;
    for step in 0..19 {
        assert_eq!(
            reduce(&x, Reduction::SUM)?,
            scalar!(Complex, F32, 0.0, 1048576.0)?
        );
        let event = rt.statistics().events().last().unwrap().clone();
        if step == 0 {
            assert!(event.device.is_none() && event.faer);
        }
        if event.device.is_some() {
            assert_eq!(event.upload_bytes, if moved { 0 } else { 8 << 20 });
            assert_eq!(event.download_bytes, 8);
            moved = true;
        }
    }
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(moved);
    }
    // The same input can remain resident through three different
    // reductions, including the change to a real output for the norm.
    assert_eq!(reduce(&x, Reduction::PRODUCT)?, one);
    if moved {
        let log = rt.statistics();
        let event = log.events().last().unwrap();
        assert!(event.device.is_some() && event.upload_bytes == 0);
    }
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .euclidean_norm()?
            .finish(),
        scalar!(Real, F32, 1024.0)?
    );
    if moved {
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.device.is_some());
        assert_eq!((event.upload_bytes, event.download_bytes), (0, 4));
    }
    let config = rt.statistics().config();
    rt.configure(config.bitwise(true))?;
    assert_eq!(reduce(&x, Reduction::PRODUCT)?, one);
    assert!(rt.statistics().events().last().unwrap().device.is_none());
    rt.configure(config)?;
    x.write_component(Flat(1), one)?;
    assert_eq!(
        reduce(&x, Reduction::PRODUCT)?,
        scalar!(Complex, F32, 0.0, -1.0)?
    );
    assert!(rt.statistics().events().last().unwrap().device.is_none());
    Ok(())
}

fn check_partial_placement(rt: &Runtime) -> Result<()> {
    let one = scalar!(Real, F64, 1.0)?;
    let mut x = Tensor::new(
        [
            Axis::new(16, None, None)?,
            Axis::new(8193, None, None)?,
            Axis::new(16, None, None)?,
        ],
        Values(vec![one; 16 * 8193 * 16]),
    )?;
    let calculate = |x: &Tensor<Real, F64, 3>| -> Result<Tensor<Real, F64, 1>> {
        Ok(x.result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .reduce(Reduction::SUM, [3, 1])?
            .finish())
    };
    let mut moved = false;
    for step in 0..9 {
        let y = calculate(&x)?;
        let log = rt.statistics();
        let event = log.events().last().unwrap();
        if step == 0 {
            assert!(event.device.is_none());
        }
        if event.device.is_some() {
            assert_eq!(
                event.upload_bytes,
                if moved { 0 } else { 16 * 8193 * 16 * 8 }
            );
            moved = true;
            assert_eq!(event.download_bytes, 8193 * 8);
        }
        assert_eq!(y.read_component(Flat(8193))?, scalar!(Real, F64, 256.0)?);
    }
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(moved);
    }
    x.write_component(Flat(1), scalar!(Real, F64, 2.0)?)?;
    let changed = calculate(&x)?;
    assert!(rt.statistics().events().last().unwrap().device.is_none());
    assert_eq!(changed.read_component(Flat(1))?, scalar!(Real, F64, 257.0)?);
    let config = rt.statistics().config();
    rt.configure(config.bitwise(true))?;
    for _ in 0..9 {
        let _result = calculate(&x)?;
        assert!(rt.statistics().events().last().unwrap().device.is_none());
    }
    rt.configure(config)?;
    Ok(())
}

fn check_complex_dot_placement(rt: &Runtime) -> Result<()> {
    let n = 262_147;
    let axis = Axis::new(n, None, None)?;
    let a = scalar!(Complex, F64, 1.0, 2.0)?;
    let b = scalar!(Complex, F64, 2.0, 1.0)?;
    let mut x = Vector::new(axis.clone(), Values(vec![a; n]))?;
    let y = Vector::new(axis, Values(vec![b; n]))?;
    let dot = |x: &Vector<Complex, F64>, side| -> Result<_> {
        Ok(x.result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .inner_product(&y, Pairing::ALIGNED, side)?
            .finish())
    };
    let mut moved = false;
    for i in 0..19 {
        let z = dot(&x, InnerProduct::LEFT)?;
        let log = rt.statistics();
        let event = log.events().last().unwrap();
        if i == 0 {
            assert!(event.faer && event.device.is_none());
        }
        if event.device.is_some() {
            assert!(event.blas);
            assert_eq!(
                event.upload_bytes,
                if moved { 0 } else { 2 * n as u128 * 16 }
            );
            assert_eq!(event.download_bytes, 16);
            moved = true;
        }
        assert_eq!(z, scalar!(Complex, F64, 1048588.0, -786441.0)?);
    }
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(moved);
    }
    // Changing convention resets the prediction but both inputs are resident.
    assert_eq!(
        dot(&x, InnerProduct::RIGHT)?,
        scalar!(Complex, F64, 1048588.0, 786441.0)?
    );
    if moved {
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.blas && event.upload_bytes == 0);
    }
    let config = rt.statistics().config();
    rt.configure(config.bitwise(true))?;
    assert_eq!(
        dot(&x, InnerProduct::LEFT)?,
        scalar!(Complex, F64, 1048588.0, -786441.0)?
    );
    assert!(rt.statistics().events().last().unwrap().faer);
    rt.configure(config)?;
    x.write_component(Flat(1), b)?;
    assert_eq!(
        dot(&x, InnerProduct::LEFT)?,
        scalar!(Complex, F64, 1048589.0, -786438.0)?
    );
    assert!(rt.statistics().events().last().unwrap().device.is_none());
    Ok(())
}

fn check_vector_reuse(rt: &Runtime) -> Result<()> {
    let count = 65;
    let side = 128;
    let members = Axis::new(count, None, None)?;
    let axis = Axis::new(side, None, None)?;
    let a = scalar!(Complex, F32, 1.0, 2.0)?;
    let b = scalar!(Complex, F32, 2.0, 1.0)?;
    let expected = scalar!(Complex, F32, 0.0, 640.0)?;
    let x: Family<Matrix<Complex, F32>, 3> = Family::new(
        members.clone(),
        [axis.clone(), axis.clone()],
        Values(vec![a; count * side * side]),
    )?;
    let y: Family<Vector<Complex, F32>> =
        Family::new(members, axis, Values(vec![b; count * side]))?;
    let mut moved = false;
    for i in 0..66 {
        let z = if i % 2 == 0 {
            (&x).result_in(NEW_OBJ)
                .execute_on(AUTOMATIC)
                .matrix_multiplication::<_, 2, 2>(&y, Pairing::ALIGNED)?
                .finish()
        } else {
            (&y).result_in(NEW_OBJ)
                .execute_on(AUTOMATIC)
                .matrix_vector_product(&x, Pairing::ALIGNED)?
                .finish()
        };
        let event = rt.statistics().events().last().unwrap().clone();
        if i == 0 {
            assert!(event.faer && event.device.is_none());
        }
        if event.device.is_some() {
            assert!(event.blas);
            assert_eq!(
                event.upload_bytes,
                if moved {
                    0
                } else {
                    (count * (side + 1) * side * 8) as u128
                }
            );
            assert_eq!(event.download_bytes, (count * side * 8) as u128);
            moved = true;
        } else {
            assert!(!moved);
        }
        assert_eq!(z.read_component(Canonical([count, side]))?, expected);
    }
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(moved);
    }
    Ok(())
}

fn check_matrix_vectors(rt: &Runtime) -> Result<()> {
    let a = scalar!(Complex, F32, 1.0, 2.0)?;
    let b = scalar!(Complex, F32, 2.0, 1.0)?;
    let zero = scalar!(Complex, F32, 0.0, 0.0)?;
    for (count, m, k, blas) in [(101, 3, 4, false), (31, 48, 49, true)] {
        let members = Axis::new(count, None, None)?;
        let cols = Axis::new(k, None, None)?;
        let x: Family<Matrix<Complex, F32>, 3> = Family::new(
            members.clone(),
            [Axis::new(m, None, None)?, cols.clone()],
            Values(vec![a; count * m * k]),
        )?;
        let values = (0..count * k)
            .map(|i| if i / k % 2 == 0 { b } else { zero })
            .collect::<Vec<_>>();
        let y: Family<Vector<Complex, F32>> = Family::new(members, cols, Values(values))?;
        let reference = (&x)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .matrix_multiplication::<_, 2, 2>(&y, Pairing::ALIGNED)?
            .finish();
        let product = (&x)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .matrix_multiplication::<_, 2, 2>(&y, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.device.is_some() && event.blas == blas);
        assert_eq!(event.upload_bytes, (count * (m + 1) * k * 8) as u128);
        let reverse = (&y)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .matrix_vector_product(&x, Pairing::ALIGNED)?
            .finish();
        let second = rt.statistics().events().last().unwrap().clone();
        assert_eq!(second.upload_bytes, 0);
        assert_eq!(second.blas, blas);
        for i in 1..=count * m {
            let v = reference.read_component(Flat(i))?;
            assert_eq!(product.read_component(Flat(i))?, v);
            assert_eq!(reverse.read_component(Flat(i))?, v);
        }
    }
    Ok(())
}

fn check_batched_placement(rt: &Runtime) -> Result<()> {
    let [count, m, k, n] = [17, 96, 97, 99];
    let members = Axis::new(count, None, None)?;
    let inner = Axis::new(k, None, None)?;
    let a = scalar!(Complex, F32, 1.0, 2.0)?;
    let b = scalar!(Complex, F32, 2.0, 1.0)?;
    let x: Family<Matrix<Complex, F32>, 3> = Family::new(
        members.clone(),
        [Axis::new(m, None, None)?, inner.clone()],
        Values(vec![a; count * m * k]),
    )?;
    let y: Family<Matrix<Complex, F32>, 3> = Family::new(
        members,
        [inner, Axis::new(n, None, None)?],
        Values(vec![b; count * k * n]),
    )?;
    let product = || -> Result<_> {
        let z: Family<Matrix<Complex, F32>, 3> = (&x)
            .result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .matrix_multiplication(&y, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        let expected = scalar!(Complex, F32, 0.0, 485.0)?;
        assert_eq!(z.read_component(Flat(1))?, expected);
        assert_eq!(z.read_component(Canonical([count, m, n]))?, expected);
        Ok(event)
    };
    let first = product()?;
    assert!(first.faer && first.device.is_none());
    let mut moved = false;
    for _ in 0..4 {
        let event = product()?;
        if event.device.is_some() {
            assert!(!event.blas);
            assert_eq!(
                event.upload_bytes,
                if moved {
                    0
                } else {
                    (count * (m + n) * k * 8) as u128
                }
            );
            assert_eq!(event.download_bytes, (count * m * n * 8) as u128);
            moved = true;
        }
    }
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(moved);
    }
    let config = rt.statistics().config();
    rt.configure(config.bitwise(true))?;
    let fixed = product()?;
    assert!(fixed.device.is_none() && !fixed.faer);
    rt.configure(config)?;
    Ok(())
}

fn check_complex_matrix(rt: &Runtime) -> Result<()> {
    let side = Axis::new(128, None, None)?;
    let inner = Axis::new(129, None, None)?;
    let a = scalar!(Complex, F32, 2.0, -1.0)?;
    let b = scalar!(Complex, F32, 3.0, 4.0)?;
    let mut left = Matrix::new(
        side.clone(),
        inner.clone(),
        Values(vec![a; 128 * 129]),
        Property::GENERAL,
    )?;
    let right = Matrix::new(inner, side, Values(vec![b; 129 * 128]), Property::GENERAL)?;
    for upload in [2 * 128 * 129 * 8, 0] {
        let product = (&left)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&right, Pairing::ALIGNED)?
            .finish();
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.device.is_some() && event.blas);
        assert_eq!(
            (event.upload_bytes, event.download_bytes),
            (upload, 128 * 128 * 8)
        );
        for i in 1..=128 * 128 {
            assert_eq!(
                product.read_component(Flat(i))?,
                scalar!(Complex, F32, 1290.0, 645.0)?
            );
        }
    }

    let product = |matrix: &Matrix<Complex, F32>| -> Result<_> {
        Ok(matrix
            .result_in(NEW_OBJ)
            .execute_on(AUTOMATIC)
            .matrix_multiplication(&right, Pairing::ALIGNED)?
            .finish())
    };
    // Both inputs are resident after the explicit calls above.
    let cached = product(&left)?;
    let event = rt.statistics().events().last().unwrap().clone();
    if rt.gpu_usage()?[0].units >= 24 {
        assert!(event.device.is_some() && event.blas);
    }
    assert_eq!(event.upload_bytes, 0);
    assert_eq!(
        cached.read_component(Flat(1))?,
        scalar!(Complex, F32, 1290.0, 645.0)?
    );
    left.write_component(Flat(1), scalar!(Complex, F32, 0.0, 0.0)?)?;
    for step in 0..3 {
        let changed = product(&left)?;
        let event = rt.statistics().events().last().unwrap().clone();
        if rt.gpu_usage()?[0].units >= 24 {
            assert!(event.device.is_some() && event.blas);
            assert_eq!(
                event.upload_bytes,
                if step == 0 { 128 * 129 * 8 } else { 0 }
            );
        }
        assert_eq!(
            changed.read_component(Flat(1))?,
            scalar!(Complex, F32, 1280.0, 640.0)?
        );
        assert_eq!(
            changed.read_component(Flat(129))?,
            scalar!(Complex, F32, 1290.0, 645.0)?
        );
    }
    Ok(())
}

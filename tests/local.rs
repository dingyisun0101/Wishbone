//! Run the same value, identity and failure checks on both placements.
use wishbone::{Category, Reason, Result, discrete::*, prelude::*, runtime::*, serialization::*};

fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}
fn exercise() -> Result<()> {
    let z = scalar!(Real, I8, 0)?;
    let a = scalar!(Real, I8, 1)?;
    let b = scalar!(Real, I8, 2)?;
    let c = scalar!(Real, I8, 3)?;
    let d = scalar!(Real, I8, 4)?;
    let five = scalar!(Real, I8, 5)?;
    let six = scalar!(Real, I8, 6)?;
    let seven = scalar!(Real, I8, 7)?;
    let eight = scalar!(Real, I8, 8)?;
    let ten = scalar!(Real, I8, 10)?;
    let mut x = Tensor::new([axis(4)?], Values([a, b, c, d]))?;
    let k = Tensor::new([axis(3)?], Values([a, z, b]))?;
    for (boundary, period) in [
        (
            Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS,
            &[a, b, c, d, c, b][..],
        ),
        (
            Boundary::REFLECT_WITH_REPEATED_ENDPOINTS,
            &[a, b, c, d, d, c, b, a][..],
        ),
        (Boundary::PERIODIC, &[a, b, c, d][..]),
    ] {
        for delta in [isize::MIN, -13, -2, -1, 0, 1, 2, 13, isize::MAX] {
            let y = (&x)
                .result_in(NEW_OBJ)
                .stencil([boundary], |v| v.offset([delta]))?
                .finish();
            for j in 0..4 {
                let index = (j as i128 + delta as i128).rem_euclid(period.len() as i128);
                assert_eq!(y.read_component(Flat(j + 1))?, period[index as usize]);
            }
        }
    }
    let field = Tensor::new([axis(2)?, axis(3)?], Values([a, b, c, d, five, six]))?;
    let mixed = (&field)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PERIODIC, Boundary::CLAMP], |v| v.offset([-1, 1]))?
        .finish();
    assert_eq!(mixed.read_component(Canonical([1, 3]))?, six);
    let impulse = Tensor::new([axis(3)?, axis(3)?], Values([z, z, a, z, z, z, z, z, z]))?;
    let convolved = (&field)
        .result_in(NEW_OBJ)
        .convolution(&impulse, [(2, Boundary::CLAMP), (1, Boundary::PERIODIC)])?
        .finish();
    for k in 1..=6 {
        assert_eq!(
            convolved.read_component(Flat(k))?,
            mixed.read_component(Flat(k))?
        );
    }
    let preserved = (&field)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PRESERVE, Boundary::ZERO], |v| v.offset([-1, -1]))?
        .finish();
    assert_eq!(preserved.read_component(Flat(1))?, a);
    assert_eq!(preserved.read_component(Flat(4))?, z);
    let singleton = Tensor::new([axis(1)?], Values([a]))?;
    for rule in [
        Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS,
        Boundary::REFLECT_WITH_REPEATED_ENDPOINTS,
        Boundary::CLAMP,
    ] {
        assert_eq!(
            (&singleton)
                .result_in(NEW_OBJ)
                .stencil([rule], |v| v.offset([isize::MIN]))?
                .finish()
                .read_component(Flat(1))?,
            a
        );
    }
    // (k*x)[i] = x[i+1] + 2*x[i-1]. Correlation reverses the terms.
    for (edge, expected) in [
        (Boundary::PERIODIC, [ten, five, eight, seven]),
        (Boundary::PRESERVE, [a, five, eight, d]),
        (Boundary::ZERO, [b, five, eight, six]),
    ] {
        let y = (&x)
            .result_in(NEW_OBJ)
            .convolution(&k, [(1, edge)])?
            .finish();
        assert_ne!(y.describe().storage.id, x.describe().storage.id);
        for (i, value) in expected.into_iter().enumerate() {
            assert_eq!(y.read_component(Flat(i + 1))?, value);
        }
    }
    let id = x.describe().storage.id;
    let mut builds = 0;
    (&mut x)
        .result_in(SAME_OBJ)
        .stencil([Boundary::PERIODIC], |n| {
            builds += 1;
            n.offset([-5])
                .scalar_multiplication(n.offset([5]))
                .scalar_subtraction(n.offset([0]))
        })?
        .map(|u| u.scalar_addition(&a))?
        .finish();
    assert_eq!(builds, 1);
    assert_eq!(x.describe().storage.id, id);
    for (i, value) in [eight, b, six, z].into_iter().enumerate() {
        assert_eq!(x.read_component(Flat(i + 1))?, value);
    }
    let mut grid = Tensor::new(
        [axis(2)?, Axis::new(3, None, Some("space"))?],
        Values([a, b, c, b, c, d]),
    )?;
    let y = (&grid)
        .result_in(NEW_OBJ)
        .convolution(&k, [("space", Boundary::ZERO)])?
        .finish();
    assert_eq!(y.read_component(Flat(5))?, scalar!(Real, I8, 8)?);
    let corner = Tensor::new([axis(3)?, axis(3)?], Values([z, z, z, z, z, z, z, a, z]))?;
    let corner_out = (&grid)
        .result_in(NEW_OBJ)
        .convolution(&corner, [(2, Boundary::PERIODIC), (1, Boundary::PERIODIC)])?
        .finish();
    assert_eq!(corner_out.read_component(Flat(1))?, c);
    let err = (&mut grid)
        .result_in(SAME_OBJ)
        .convolution(&corner, [(2, Boundary::ZERO), (2, Boundary::ZERO)])
        .unwrap_err();
    assert_eq!(err.reason, Reason::Duplicate);
    let even = Tensor::new([axis(2)?], Values([z, a]))?;
    let err = (&mut grid)
        .result_in(SAME_OBJ)
        .convolution(&even, [(1, Boundary::ZERO)])
        .unwrap_err();
    assert_eq!(err.reason, Reason::Mismatch);
    let mut col: ViewMut<_, _, 1> = (&mut grid).borrow_slice(
        Selection([AxisSelection::ALL, AxisSelection::fix(2)]),
        Access::WRITE,
    )?;
    let err = (&mut col)
        .result_in(SAME_OBJ)
        .map(|v| v.scalar_division(&b))
        .unwrap_err();
    assert_eq!(err.reason, Reason::NonIntegral);
    assert_eq!(
        (err.coordinate, err.owner_coordinate),
        (vec![2], vec![2, 2])
    );
    assert_eq!(col.read_component(Flat(1))?, b);
    (&mut col)
        .result_in(SAME_OBJ)
        .stencil([Boundary::PERIODIC], |n| n.offset([1]))?
        .finish();
    assert_eq!(grid.read_component(Flat(2))?, c);
    assert_eq!(grid.read_component(Flat(5))?, b);
    assert_eq!(grid.read_component(Flat(6))?, d);
    let big = scalar!(Real, I8, 127)?;
    let mut v = Vector::new(axis(3)?, Values([z, b, big]))?;
    let err = (&mut v)
        .result_in(SAME_OBJ)
        .map(|u| u.scalar_multiplication(&u))
        .unwrap_err();
    assert_eq!(err.reason, Reason::Overflow);
    assert_eq!(err.coordinate, [3]);
    assert_eq!(v.as_tensor().read_component(Flat(2))?, b);
    let mut family: Family<Vector<Real, I8>> =
        Family::new(axis(2)?, axis(3)?, Values([a, b, c, b, c, d]))?;
    (&mut family)
        .result_in(SAME_OBJ)
        .convolution(&k, [(2, Boundary::PERIODIC)])?
        .finish();
    assert_eq!(family.read_component(Canonical([1, 1]))?, eight);
    assert_eq!(
        family.read_component(Canonical([2, 1]))?,
        scalar!(Real, I8, 11)?
    );
    let mut matrix = Matrix::new(axis(2)?, axis(2)?, Values([a, z, z, b]), Property::DIAGONAL)?;
    (&mut matrix)
        .result_in(SAME_OBJ)
        .map(|v| v.scalar_addition(&a))?
        .finish();
    assert_eq!(matrix.describe().properties, Property::GENERAL);
    let empty = Tensor::new([axis(0)?], Fill(a))?;
    let empty = (&empty)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PERIODIC], |n| n.offset([isize::MIN]))?
        .finish();
    assert_eq!(empty.describe().shape, [0]);
    let uniform = Tensor::new([axis(3)?], Fill(a))?;
    let outside = (&uniform)
        .result_in(NEW_OBJ)
        .stencil([Boundary::ZERO], |n| n.offset([isize::MIN]))?
        .finish();
    assert_eq!(outside.read_component(Flat(2))?, z);
    let preserved = (&uniform)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PRESERVE], |n| {
            n.offset([isize::MAX]).scalar_division(&z)
        })?
        .finish();
    assert_eq!(preserved.read_component(Flat(2))?, a);
    let scalar = scalar!(Complex, F32, 2.0, 3.0)?;
    let complex = Tensor::new([axis(2)?], Values([scalar, scalar]))?;
    let y = (&complex)
        .result_in(NEW_OBJ)
        .map(|x| x.scalar_multiplication(x.complex_conjugate()))?
        .finish();
    assert_eq!(
        y.read_component(Flat(1))?,
        scalar!(Complex, F32, 13.0, 0.0)?
    );
    let half = scalar!(Real, F64, 0.5)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let huge = scalar!(Real, F64, bits 0x7fef_ffff_ffff_ffff)?;
    let values = Tensor::new([axis(7)?], Values([huge; 7]))?;
    let weights = Tensor::new([axis(3)?], Values([half, zero, half]))?;
    let sum = (&values)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PRESERVE], |n| {
            n.offset([-1])
                .scalar_addition(n.offset([1]))
                .scalar_multiplication(&half)
        })?
        .finish();
    let weighted = (&values)
        .result_in(NEW_OBJ)
        .convolution(&weights, [(1, Boundary::PRESERVE)])?
        .finish();
    for i in 2..=6 {
        assert_ne!(sum.read_component(Flat(i))?, huge);
        assert_eq!(weighted.read_component(Flat(i))?, huge);
    }
    let one = scalar!(Real,F16,bits 0x3c00)?;
    let two = scalar!(Real,F16,bits 0x4000)?;
    let short = Tensor::new([axis(4)?], Values([one; 4]))?;
    let y = (&short)
        .result_in(NEW_OBJ)
        .map(|v| v.scalar_addition(&one))?
        .finish();
    assert_eq!(y.read_component(Flat(1))?, two);
    let u = scalar!(Real, U128, 1)?;
    let huge = Tensor::new([axis(2)?], Values([u, u]))?;
    let y = (&huge)
        .result_in(NEW_OBJ)
        .map(|v| v.scalar_addition(&u))?
        .finish();
    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, U128, 2)?);
    packets_and_edges()
}

fn packets_and_edges() -> Result<()> {
    // Include crosses of row, packet and parallel work boundaries.
    let width = 137;
    let rows = 37;
    let a = scalar!(Real, F32, 1.0)?;
    let b = scalar!(Real, F32, 2.0)?;
    let c = scalar!(Real, F32, 3.0)?;
    let d = scalar!(Real, F32, 4.0)?;
    let values: Vec<_> = (0..width * rows).map(|i| [a, b, c, d][i % 4]).collect();
    let t = Tensor::new([axis(rows)?, axis(width)?], Values(values))?;
    let out = (&t)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PERIODIC; 2], |x| {
            x.offset([-1, 2])
                .scalar_addition(x.offset([1, -1]))
                .scalar_multiplication(x.offset([0, 0]))
                .scalar_division(&b)
                .additive_inverse()
                .complex_conjugate()
        })?
        .finish();
    let result = out.into_storage().0;
    let number = |i: usize| (i % 4 + 1) as f32;
    let expected: Vec<_> = (0..rows * width)
        .map(|i| {
            let (r, s) = (i / width, i % width);
            let left = number((r + rows - 1) % rows * width + (s + 2) % width);
            let right = number((r + 1) % rows * width + (s + width - 1) % width);
            -(left + right) * number(i) / 2.0
        })
        .collect();
    use zerocopy::IntoBytes;
    let actual: Vec<_> = result.iter().collect();
    assert_eq!(actual.as_bytes(), expected.as_bytes());
    Ok(())
}
#[test]
fn local_cpu() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(2))
        .execute_on(CPU)
        .collect(TRACE)
        .start()?;
    exercise()?;
    let a = scalar!(Real, F64, 1.0)?;
    let mut t = Tensor::new([axis(8)?], Values([a; 8]))?;
    let snap = Dataset::new([("t", &t)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    (&mut t)
        .result_in(SAME_OBJ)
        .map(|v| v.scalar_addition(&a))?
        .map(|v| v.scalar_addition(&a))?
        .finish();
    let before = rt.statistics();
    (&mut t)
        .result_in(SAME_OBJ)
        .map(|v| v.scalar_addition(&a))?
        .finish();
    assert!(
        rt.statistics()
            .since(&before)?
            .operations()
            .all(|(_, _, _, r)| r.reserved_bytes == 0)
    );
    assert_eq!(snap.verify(Roots::ALL)?.objects, 1);
    drop(snap);
    rt.configure(RuntimeConfig {
        memory_budget: 64,
        ..rt.statistics().config()
    })?;
    assert_eq!(rt.memory_usage().0, 64);
    let two = scalar!(Real, F64, 2.0)?;
    (&mut t)
        .result_in(SAME_OBJ)
        .map(|x| x.scalar_multiplication(&two).scalar_addition(&a))?
        .finish();
    let err = (&mut t)
        .result_in(SAME_OBJ)
        .stencil([Boundary::ZERO], |n| n.offset([1]))
        .unwrap_err();
    assert_eq!(err.category, Category::Resources);
    assert_eq!(t.read_component(Flat(4))?, scalar!(Real, F64, 9.0)?);
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA hardware and driver"]
fn local_cuda() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(4))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(8)))
        .limit(RAM, gib(8))
        .execute_on(GPU)
        .collect(TRACE)
        .start()?;
    exercise()?;
    for op in ["map", "stencil", "convolution"] {
        assert!(
            rt.statistics()
                .events()
                .any(|e| e.operation == op && e.device.is_some())
        );
    }
    Ok(())
}

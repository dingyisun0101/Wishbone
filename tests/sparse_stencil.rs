//! Mixed boundary rows, cancellation, a partial SIMD group, both orientations
//! and changing a single coefficient in a previously reusable row pattern.
use wishbone::{Result, prelude::*, runtime::*, storage::Exceptions};
use zerocopy::IntoBytes;

#[test]
fn repeated_diagonals_obey_canonical_order_and_edits() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(
            CPU,
            threads(std::thread::available_parallelism().unwrap().get().min(4)),
        )
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    // Same dimensions exercise direct sliced input for F32 and, on a
    // multi-worker host, parallel groups for the larger F64 footprint.
    let n = 65_531usize;
    let axis = Axis::new(n, None, None)?;
    macro_rules! check {
        ($dtype:ident, $native:ty) => {{
            let zero = scalar!(Real, $dtype, 0.0)?;
            let minus_zero = scalar!(Real, $dtype, -0.0)?;
            let small = scalar!(Real, $dtype, 1.0)?;
            let large = scalar!(Real, $dtype, 1.0e20)?;
            let other = scalar!(Real, $dtype, -1.0e20)?;
            let input = [small, minus_zero, zero, small, small, small, large, small];
            let values = (0..n).map(|i| input[i % input.len()]).collect::<Vec<_>>();
            let v = Vector::new(axis.clone(), Values(values.clone()))?;
            let native = |x: Scalar<Real, $dtype>| {
                <$native>::from_ne_bytes(x.as_bytes().try_into().unwrap())
            };
            let mut terms = Vec::new();
            for r in 0..n {
                if r > 0 {
                    terms.push((r * n + r - 1, large));
                }
                terms.push((r * n + r, small));
                if r + 1 < n {
                    terms.push((r * n + r + 1, other));
                }
            }
            // Repeated two-term products must overwrite every output, even
            // when both vector results have the same length.
            let pair = Matrix::new(
                axis.clone(),
                axis.clone(),
                Exceptions(
                    zero,
                    terms
                        .iter()
                        .filter(|(p, _)| p / n != p % n)
                        .map(|&(p, v)| (p + 1, v))
                        .collect::<Vec<_>>(),
                ),
                Property::GENERAL,
            )?;
            let flipped = Vector::new(
                axis.clone(),
                Values(values.iter().rev().copied().collect::<Vec<_>>()),
            )?;
            for pass in 0..3 {
                let a = (&pair)
                    .result_in(NEW_OBJ)
                    .matrix_multiplication(&v, Pairing::ALIGNED)?
                    .finish();
                let b = (&pair)
                    .result_in(NEW_OBJ)
                    .matrix_multiplication(&flipped, Pairing::ALIGNED)?
                    .finish();
                if pass > 0 {
                    let stats = rt.statistics();
                    for event in stats.events().collect::<Vec<_>>().iter().rev().take(2) {
                        assert_eq!(event.reserved_bytes, 0);
                        assert!(event.simd);
                    }
                }
                for (result, reverse) in [(&a, false), (&b, true)] {
                    let input = |i: usize| native(values[if reverse { n - 1 - i } else { i }]);
                    for i in [0, 1, 2, 5, n / 2, n - 3, n - 2, n - 1] {
                        let mut expected = 0.0 as $native;
                        if i > 0 {
                            expected += native(large) * input(i - 1);
                        }
                        if i + 1 < n {
                            expected += native(other) * input(i + 1);
                        }
                        assert_eq!(
                            native(result.read_component(Flat(i + 1))?).to_bits(),
                            expected.to_bits()
                        );
                    }
                }
            }
            let mut m = Matrix::new(
                axis.clone(),
                axis.clone(),
                Exceptions(
                    zero,
                    terms.iter().map(|&(p, v)| (p + 1, v)).collect::<Vec<_>>(),
                ),
                Property::GENERAL,
            )?;
            let middle = n / 2 * n + n / 2;
            for edited in [false, true] {
                if edited {
                    m.write_component(Flat(middle + 1), other)?;
                    terms.iter_mut().find(|(i, _)| *i == middle).unwrap().1 = other;
                }
                for transpose in [false, true] {
                    let roles = if transpose {
                        [Role::COLUMN, Role::ROW]
                    } else {
                        [Role::ROW, Role::COLUMN]
                    };
                    let a = Matrix::borrow(m.as_tensor(), roles, Property::GENERAL)?;
                    let y = (&a)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(&v, Pairing::ALIGNED)?
                        .finish();
                    assert_eq!(rt.statistics().events().last().unwrap().simd, !edited);
                    let mut expected = vec![0.0 as $native; n];
                    for &(p, weight) in &terms {
                        let (i, j) = if transpose {
                            (p % n, p / n)
                        } else {
                            (p / n, p % n)
                        };
                        expected[i] += native(weight) * native(values[j]);
                    }
                    for (i, want) in expected.into_iter().enumerate() {
                        assert_eq!(
                            native(y.read_component(Flat(i + 1))?).to_bits(),
                            want.to_bits(),
                            "row {i}, transpose={transpose}, edited={edited}"
                        );
                    }
                }
            }
        }};
    }
    check!(F32, f32);
    check!(F64, f64);
    // Each row has the same number of entries and exactly the same weights.
    // Shifting only the middle row breaks the fixed-displacement assumption.
    let m = 4099usize;
    let rows = Axis::new(m, None, None)?;
    let cols = Axis::new(m + 6, None, None)?;
    let one = scalar!(Real, F64, 1.0)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let x = Vector::new(
        cols.clone(),
        Values(
            (0..m + 6)
                .map(|i| if i % 2 == 0 { one } else { two })
                .collect::<Vec<_>>(),
        ),
    )?;
    for shift in [0, 1] {
        let pos = |i: usize| i + usize::from(i == m / 2) * shift;
        let mut terms = Vec::with_capacity(m * 5);
        for i in 0..m {
            for j in 0..5 {
                terms.push((i * (m + 6) + pos(i) + j + 1, one));
            }
        }
        let a = Matrix::new(
            rows.clone(),
            cols.clone(),
            Exceptions(zero, terms),
            Property::GENERAL,
        )?;
        let y = (&a)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&x, Pairing::ALIGNED)?
            .finish();
        assert_eq!(rt.statistics().events().last().unwrap().simd, shift == 0);
        for i in 0..m {
            let want = if pos(i).is_multiple_of(2) {
                scalar!(Real, F64, 7.0)?
            } else {
                scalar!(Real, F64, 8.0)?
            };
            assert_eq!(y.read_component(Flat(i + 1))?, want);
        }
    }
    Ok(())
}

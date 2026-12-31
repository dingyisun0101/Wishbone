//! Contiguous runs of free indices keep the original order on every output.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn middle_axes_and_affine_steps() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .collect(TRACE)
        .bitwise(true)
        .execute_on(CPU)
        .start()?;
    let axis = |n| Axis::new(n, None, None);
    let high = scalar!(Complex, F64, 1.0e20, -1.0e20)?;
    let neg = scalar!(Complex, F64, -1.0e20, 1.0e20)?;
    let small = scalar!(Complex, F64, 1.0, 2.0)?;
    let zero = scalar!(Complex, F64, 0.0, 0.0)?;
    let n = 4099;
    for k in [2, 4, 7] {
        let mut data = vec![zero; 3 * 2 * n * k];
        for i in 0..2 * n {
            data[i * k] = high;
            data[i * k + 1] = small;
            data[(2 * n + i) * k] = neg;
            if i % 2 == 0 {
                data[(4 * n + i) * k] = small;
            }
        }
        let t = Tensor::new([axis(3)?, axis(2)?, axis(n)?, axis(k)?], Values(data))?;
        let out: Tensor<_, _, 2> = (&t)
            .result_in(NEW_OBJ)
            .reduce(Reduction::SUM, [4, 1])?
            .finish();
        assert_eq!(
            rt.statistics().events().last().unwrap().parallel,
            rt.cpu_threads() > 1
        );
        for i in 0..2 * n {
            assert_eq!(
                out.read_component(Flat(i + 1))?,
                if i % 2 == 0 { small } else { zero }
            );
        }
    }

    // Small and large outputs cross the serial cutoff. Exercise the
    // specialized slab counts and the arbitrary-length fallback.
    for slabs in 1..=5 {
        for width in [11, 9001] {
            let src = Tensor::new(
                [axis(slabs)?, axis(width)?, axis(4)?],
                Values(
                    (0..slabs * width * 4)
                        .map(|i| {
                            if i % 4 == 0 && (i / 4) % width % 2 == 0 {
                                small
                            } else {
                                zero
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
            )?;
            let out: Tensor<_, _, 1> = (&src)
                .result_in(NEW_OBJ)
                .reduce(Reduction::SUM, [1, 3])?
                .finish();
            let mut expected = zero;
            for _ in 0..slabs {
                expected = (&expected)
                    .result_in(NEW_OBJ)
                    .scalar_addition(&small)?
                    .finish();
            }
            for i in [1, 2, width - 1, width] {
                assert_eq!(
                    out.read_component(Flat(i))?,
                    if i % 2 == 0 { zero } else { expected }
                );
            }
        }
    }
    let table = [high, neg, small, zero, small, high, neg];
    let source = Tensor::new(
        [axis(13)?, axis(6)?],
        Values(table.iter().copied().cycle().take(78).collect::<Vec<_>>()),
    )?;
    for last in [4, 6] {
        // An early end to each row breaks the progression across rows.
        let out: Tensor<_, _, 2> = (&source)
            .result_in(NEW_OBJ)
            .extract_slice(Selection([
                AxisSelection::ALL,
                AxisSelection::range(2, last, 2),
            ]))?
            .finish();
        for i in 0..13 {
            for j in 0..last / 2 {
                assert_eq!(
                    out.read_component(Canonical([i + 1, j + 1]))?,
                    table[(6 * i + 1 + 2 * j) % table.len()]
                );
            }
        }
    }
    // Nonzero origin, one untouched end element, and a partial final group.
    let n = 65_555;
    let src = Tensor::new(
        [axis(n)?],
        Values(table.iter().copied().cycle().take(n).collect::<Vec<_>>()),
    )?;
    for step in [1, 2, 3, 7] {
        let result: Tensor<_, _, 1> = (&src)
            .result_in(NEW_OBJ)
            .extract_slice(Selection([AxisSelection::range(2, n - 1, step)]))?
            .finish();
        for (i, position) in (1..n - 1)
            .step_by(usize::try_from(step).unwrap())
            .enumerate()
        {
            assert_eq!(
                result.read_component(Flat(i + 1))?,
                table[position % table.len()]
            );
        }
    }
    Ok(())
}

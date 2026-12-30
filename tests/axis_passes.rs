//! Contiguous runs of free indices keep the original order on every output.
use wishbone::prelude::*;

#[test]
fn middle_axes_and_affine_steps() -> Result<()> {
    let rt = Runtime::DEFAULT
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
                out.read(Address::flat(i + 1))?,
                if i % 2 == 0 { small } else { zero }
            );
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
            .select(Selection([
                AxisSelection::ALL,
                AxisSelection::range(2, last, 2),
            ]))?
            .finish();
        for i in 0..13 {
            for j in 0..last / 2 {
                assert_eq!(
                    out.read(Address::canonical([i + 1, j + 1]))?,
                    table[(6 * i + 1 + 2 * j) % table.len()]
                );
            }
        }
    }
    Ok(())
}

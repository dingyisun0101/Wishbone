//! Check dense reductions against one forward scan, independent of how
//! retained and reduced axes alternate or which axis order was requested.
use wishbone::{Reason, Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}

fn scan<const F: usize>(
    x: &Tensor<Real, F64, 5>,
    shape: [usize; 5],
    mask: usize,
    values: &[f64],
) -> Result<()> {
    let select = |i: usize| mask & (1 << i) != 0;
    let count: usize = shape
        .iter()
        .enumerate()
        .filter(|(i, _)| !select(*i))
        .map(|(_, n)| *n)
        .product();
    let reduced: Vec<_> = (0..5).filter(|&i| select(i)).map(|i| i + 1).rev().collect();
    for (kind, seed) in [
        (Reduction::SUM, 0.0),
        (Reduction::PRODUCT, 1.0),
        (Reduction::MINIMUM, f64::INFINITY),
        (Reduction::MAXIMUM, f64::NEG_INFINITY),
    ] {
        let mut expected = vec![seed; count];
        for (index, &v) in values.iter().enumerate() {
            let mut stride = values.len();
            let mut j = 0;
            for (i, n) in shape.iter().copied().enumerate() {
                stride /= n;
                if !select(i) {
                    j = j * n + index / stride % n;
                }
            }
            let a = expected[j];
            expected[j] = match kind {
                Reduction::SUM => a + v,
                Reduction::PRODUCT => a * v,
                Reduction::MINIMUM if v < a => v,
                Reduction::MAXIMUM if v > a => v,
                _ => a,
            };
        }
        let y = x
            .result_in(NEW_OBJ)
            .reduce::<Tensor<Real, F64, F>>(kind, reduced.clone())?
            .finish();
        for (i, v) in expected.into_iter().enumerate() {
            let got = y.read_component(Flat(i + 1))?;
            assert_eq!(
                got.as_bytes(),
                v.to_ne_bytes(),
                "{kind:?}, {shape:?}, axes {reduced:?}, output {i}"
            );
        }
    }
    Ok(())
}

#[test]
fn alternating_axes_preserve_group_order_ties_and_error_positions() -> Result<()> {
    let runtime = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    let table = [
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, -0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, -2.0)?,
        scalar!(Real, F64, 0.25)?,
        scalar!(Real, F64, 1.5)?,
    ];
    for shape in [
        [2, 3, 1, 4, 5],
        [1, 4, 3, 1, 8],
        [3, 1, 4, 2, 1],
        [2, 3, 2, 5, 7],
    ] {
        let len = shape.iter().product::<usize>();
        let data = (0..len)
            .map(|i| table[(i * 13 + i / 7) % table.len()])
            .collect::<Vec<_>>();
        let raw = data
            .iter()
            .map(|x| f64::from_ne_bytes(x.as_bytes().try_into().unwrap()))
            .collect::<Vec<_>>();
        let [a, b, c, d, e] = shape;
        let x = Tensor::new(
            [axis(a)?, axis(b)?, axis(c)?, axis(d)?, axis(e)?],
            Values(data),
        )?;
        for mask in 1usize..31 {
            match mask.count_ones() {
                1 => scan::<4>(&x, shape, mask, &raw)?,
                2 => scan::<3>(&x, shape, mask, &raw)?,
                3 => scan::<2>(&x, shape, mask, &raw)?,
                _ => scan::<1>(&x, shape, mask, &raw)?,
            }
        }
    }
    let n = 8195;
    let nan = scalar!(Real,F32,bits 0x7fc00003)?;
    let neg = scalar!(Real, F32, -0.0)?;
    let pos = scalar!(Real, F32, 0.0)?;
    for kind in [Reduction::MINIMUM, Reduction::MAXIMUM] {
        let singles = Tensor::new([axis(2)?, axis(1)?], Values([nan, neg]))?;
        let y = (&singles)
            .result_in(NEW_OBJ)
            .reduce::<Tensor<_, _, 1>>(kind, [2])?
            .finish();
        assert_eq!(y.read_component(Flat(1))?.as_bytes(), nan.as_bytes());
        for (first, failure) in [(0, 2), (2, 3)] {
            let mut data = vec![pos; 3 * n * 4];
            data[4 * (n - 2) + first] = nan;
            data[n * 4] = nan; // output one fails later in the input scan
            let x = Tensor::new([axis(3)?, axis(n)?, axis(4)?], Values(data))?;
            let e = (&x)
                .result_in(NEW_OBJ)
                .reduce::<Tensor<_, _, 1>>(kind, [1, 3])
                .unwrap_err();
            assert_eq!(e.coordinate, [1, n - 1, failure]);
            assert_eq!(e.reason, Reason::NoKernel);
        }
        let mut data = vec![pos; 3 * n * 4];
        for i in 0..n {
            if i % 2 == 0 {
                data[i * 4] = neg;
            }
        }
        let x = Tensor::new([axis(3)?, axis(n)?, axis(4)?], Values(data))?;
        let y = (&x)
            .result_in(NEW_OBJ)
            .reduce::<Tensor<_, _, 1>>(kind, [3, 1])?
            .finish();
        assert_eq!(
            runtime.statistics().events().last().unwrap().parallel,
            rayon::current_num_threads() > 1
        );
        for i in 0..n {
            assert_eq!(
                y.read_component(Flat(i + 1))?.as_bytes(),
                (if i % 2 == 0 { neg } else { pos }).as_bytes()
            );
        }
    }
    grouped_outputs(runtime)?;
    edits_and_slices()?;
    complex_products()
}

fn edits_and_slices() -> Result<()> {
    let finite = scalar!(Real, F64, 0.125)?;
    let nan = scalar!(Real,F64,bits 0x7ff8000000000012)?;
    let inf = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let mut x = Tensor::new([axis(5)?, axis(4)?], Values(vec![finite; 20]))?;
    let maximum = |x: &Tensor<Real, F64, 2>| {
        x.result_in(NEW_OBJ)
            .reduce::<Tensor<_, _, 1>>(Reduction::MAXIMUM, [2])
    };
    assert_eq!(maximum(&x)?.finish().read_component(Flat(1))?, finite);
    x.write_component(Flat(16), nan)?;
    assert_eq!(maximum(&x).unwrap_err().coordinate, [4, 4]);
    let part: View<_, _, 2> = x.borrow_slice(
        Selection([AxisSelection::range(1, 3, 1), AxisSelection::ALL]),
        Access::READ,
    )?;
    assert_eq!(
        (&part)
            .result_in(NEW_OBJ)
            .reduce::<Tensor<_, _, 1>>(Reduction::MAXIMUM, [2])?
            .finish()
            .read_component(Flat(3))?,
        finite
    );
    x.write_component(Flat(16), inf)?;
    assert_eq!(maximum(&x)?.finish().read_component(Flat(4))?, inf);
    Ok(())
}

fn complex_products() -> Result<()> {
    let a = scalar!(Complex, F64, 1.0, 0.25)?;
    let b = scalar!(Complex, F64, 0.5, -1.0)?;
    let c = scalar!(Complex, F64, 0.3, 0.6)?;
    let values = [a, b, c]
        .into_iter()
        .cycle()
        .take(2 * 7 * 3 * 5)
        .collect::<Vec<_>>();
    let x = Tensor::new(
        [axis(2)?, axis(7)?, axis(3)?, axis(5)?],
        Values(values.clone()),
    )?;
    let out = (&x)
        .result_in(NEW_OBJ)
        .reduce::<Tensor<_, _, 2>>(Reduction::PRODUCT, [3, 1])?
        .finish();
    for i in 0..7 {
        for j in 0..5 {
            let mut acc = scalar!(Complex, F64, 1.0, 0.0)?;
            for p in 0..2 {
                for q in 0..3 {
                    let v = &values[((p * 7 + i) * 3 + q) * 5 + j];
                    acc = (&acc).result_in(NEW_OBJ).scalar_multiplication(v)?.finish();
                }
            }
            assert_eq!(
                out.read_component(Flat(i * 5 + j + 1))?.as_bytes(),
                acc.as_bytes()
            );
        }
    }
    Ok(())
}

// Check the four-output parallel groups and every possible scalar tail.
// The exact-budget run must work without rounding up the destination.
fn grouped_outputs(rt: &Runtime) -> Result<()> {
    let config = rt.statistics().config();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let table = [
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 1e16)?,
        scalar!(Real, F64, -1e16)?,
        scalar!(Real, F64, -0.0)?,
    ];
    for slabs in 1..=4 {
        let n = 8192 + slabs - 1;
        let len = slabs * n * 4;
        let data = (0..len)
            .map(|i| {
                let phase = (i / 4 + i / (4 * n)) % 4;
                table[(i + phase) % 4]
            })
            .collect::<Vec<_>>();
        let mut expected = vec![0.0f64; n];
        for (i, v) in data.iter().enumerate() {
            expected[(i / 4) % n] += f64::from_ne_bytes(v.as_bytes().try_into().unwrap());
        }
        let x = Tensor::new([axis(slabs)?, axis(n)?, axis(4)?], Values(data))?;
        for padding in [3, 0] {
            rt.configure(RuntimeConfig {
                memory_budget: (len + n + padding) * 8,
                ..config
            })?;
            let y = pool.install(|| {
                (&x).result_in(NEW_OBJ)
                    .reduce::<Tensor<_, _, 1>>(Reduction::SUM, [3, 1])
                    .map(|y| y.finish())
            })?;
            assert!(rt.statistics().events().last().unwrap().parallel);
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(y.read_component(Flat(i + 1))?.as_bytes(), v.to_ne_bytes());
            }
        }
        drop(x);
        rt.configure(config)?;
    }
    Ok(())
}

//! Reordering the leading axis must preserve each complete component row.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn reverse_and_nearly_reverse_correspondences() -> Result<()> {
    Runtime::DEFAULT
        .limit(
            CPU,
            threads(std::thread::available_parallelism().unwrap().get().min(4)),
        )
        .execute_on(CPU)
        .bitwise(true)
        .start()?;
    let n = 32_771;
    let set = IndexSet::new((0..n).map(|i| i.to_string()))?;
    let axis = |order: &[usize]| {
        let members = order.iter().map(|&i| set.members()[i].clone()).collect();
        Axis::new(n, Some((&set, members)), None)
    };
    let left = axis(&(0..n).collect::<Vec<_>>())?;
    let mut order: Vec<_> = (0..n).rev().collect();
    macro_rules! check {
        ($ty:ident) => {{
            let one = scalar!(Real, $ty, 1.0)?;
            let two = scalar!(Real, $ty, 2.0)?;
            let three = scalar!(Real, $ty, 3.0)?;
            let zero = scalar!(Real, $ty, 0.0)?;
            let row = axis(&order)?;
            for width in 1..=4 {
                let column = Axis::new(width, None, None)?;
                let data: Vec<_> = [one, two, three, zero, one]
                    .into_iter()
                    .cycle()
                    .take(n * width)
                    .collect();
                let mut dst = Tensor::new([left.clone(), column.clone()], Values(data.clone()))?;
                let values: Vec<_> = order
                    .iter()
                    .flat_map(|&i| data[i * width..(i + 1) * width].iter().copied())
                    .collect();
                let src = Tensor::new([row.clone(), column], Values(values))?;
                let id = dst.describe().storage.id;
                (&mut dst)
                    .result_in(SAME_OBJ)
                    .componentwise_subtraction(&src, Pairing::ALIGNED)?
                    .finish();
                for i in [0, 1, 2, n / 2, n - 1] {
                    for j in 0..width {
                        assert_eq!(dst.read_component(Canonical([i + 1, j + 1]))?, zero);
                    }
                }
                (&mut dst)
                    .result_in(SAME_OBJ)
                    .componentwise_addition(&src, Pairing::ALIGNED)?
                    .finish();
                assert_eq!(dst.describe().storage.id, id);
                assert!(dst.into_storage().0.iter().eq(data));
            }
        }};
    }
    for _ in 0..2 {
        check!(F32);
        check!(F64);
        // Retain the same endpoints while breaking the regular interior.
        order.swap(1, 2);
    }
    Ok(())
}

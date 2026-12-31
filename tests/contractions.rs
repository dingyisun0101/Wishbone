//! Free and contracted axes have different destination and alignment rules.
use wishbone::{Result, prelude::*, runtime::*};
#[test]
fn contract_permuted_and_rotated_inputs() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let (a, b, c, d, z, m) = (
        scalar!(Real, I16, 1)?,
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, 3)?,
        scalar!(Real, I16, 4)?,
        scalar!(Real, I16, 0)?,
        scalar!(Real, I16, -1)?,
    );
    let set = IndexSet::new(["x", "y"])?;
    let axis = Axis::new(2, Some((&set, set.members().to_vec())), None)?;
    let mut t = Tensor::new([axis.clone(), axis.clone()], Values([a, b, c, d]))?;
    let rev = t.borrow_slice::<View<'_, _, _, 2>>(
        Selection([AxisSelection::members([2, 1]), AxisSelection::ALL]),
        Access::READ,
    )?;
    let sum: Scalar<Real, I16> = (&t)
        .result_in(NEW_OBJ)
        .tensor_contraction(&rev, [(1, 1), (2, 2)])?
        .finish();
    assert_eq!(sum, scalar!(Real, I16, 30)?);
    let trace: Scalar<Real, I16> = (&t)
        .result_in(NEW_OBJ)
        .trace((1, 2), Pairing::ALIGNED)?
        .finish();
    assert_eq!(trace, scalar!(Real, I16, 5)?);
    let rot = Tensor::new([axis.clone(), axis.clone()], Values([z, a, m, z]))?;
    let result: Tensor<Real, I16, 2> = (&t)
        .result_in(NEW_OBJ)
        .tensor_contraction(&rot, [(2, 1)])?
        .finish();
    let id = t.describe().storage.id;
    let wrong = Tensor::new(
        [axis.clone(), Axis::new(2, None, None)?],
        Values([z, a, m, z]),
    )?;
    assert!(
        (&mut t)
            .result_in(SAME_OBJ)
            .tensor_contraction(&wrong, [(2, 1)])
            .is_err()
    );
    assert_eq!(t.read_component(Flat(1))?, a);
    (&mut t)
        .result_in(SAME_OBJ)
        .tensor_contraction(&rot, [(2, 1)])?
        .finish();
    assert_eq!(t.describe().storage.id, id);
    for (i, v) in [scalar!(Real, I16, -2)?, a, scalar!(Real, I16, -4)?, c]
        .into_iter()
        .enumerate()
    {
        assert_eq!(t.read_component(Flat(i + 1))?, v);
        assert_eq!(result.read_component(Flat(i + 1))?, v);
    }
    let mut single = (&mut t).borrow_slice::<ViewMut<'_, _, _, 2>>(
        Selection([AxisSelection::members([1]), AxisSelection::ALL]),
        Access::WRITE,
    )?;
    (&mut single)
        .result_in(SAME_OBJ)
        .tensor_contraction(&rot, [(2, 1)])?
        .finish();
    assert_eq!(t.read_component(Flat(1))?, m);
    assert_eq!(t.read_component(Flat(3))?, scalar!(Real, I16, -4)?);
    let empty = Axis::new(0, None, None)?;
    let lhs = Tensor::new([axis.clone(), empty.clone()], Fill(a))?;
    let rhs = Tensor::new([empty, axis], Fill(a))?;
    let product: Tensor<Real, I16, 2> = (&lhs)
        .result_in(NEW_OBJ)
        .tensor_contraction(&rhs, [(2, 1)])?
        .finish();
    assert_eq!(product.into_storage().0.iter().collect::<Vec<_>>(), [z; 4]);
    Ok(())
}

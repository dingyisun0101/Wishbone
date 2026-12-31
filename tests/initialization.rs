//! Consumer checks for independent, lazily evaluated formula constructors.
use wishbone::{Category, Result, discrete::Expression, prelude::*};
#[test]
fn labelled_and_positional_construction() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let [a, b, z] = [
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, -1)?,
        scalar!(Real, I16, 0)?,
    ];
    let set = IndexSet::new(["A", "B"])?;
    let axis = Axis::new(2, Some((&set, set.members().to_vec())), None)?;
    let reversed = Axis::new(
        2,
        Some((&set, set.members().iter().rev().cloned().collect())),
        None,
    )?;
    let mut calls = 0;
    let t: Tensor<Real, I16, 2> = Tensor::new(
        [axis.clone(), reversed.clone()],
        Formula(|[i, j]| {
            calls += 1;
            i.equal(&j).choose(&a, &b)
        }),
    )?;
    assert_eq!(calls, 1);
    for (n, expected) in [b, a, a, b].into_iter().enumerate() {
        assert_eq!(t.read_component(Flat(n + 1))?, expected);
    }
    let id = set.index("A")?;
    let vector = Vector::new(
        reversed,
        Formula(|[i]| i.equal(&Identity(&id)).choose(&a, &b)),
    )?;
    assert_eq!(vector.read_component(Flat(2))?, a);
    let positional = Axis::new(3, None, None)?;
    let v = Vector::new(
        positional.clone(),
        Formula(|[i]| i.equal(&Position(2)).choose(&a, &b)),
    )?;
    assert_eq!(v.read_component(Flat(2))?, a);
    let matrix = Matrix::new(
        positional.clone(),
        positional.clone(),
        Formula(|[i, j]| i.equal(&j).choose(&a, &z)),
        Property::DIAGONAL,
    )?;
    assert_eq!(matrix.read_component(Flat(9))?, a);
    assert!(
        Matrix::new(
            positional.clone(),
            positional.clone(),
            Formula(|[i, j]| i.equal(&j).choose(&a, &b)),
            Property::DIAGONAL
        )
        .is_err()
    );
    let bad = Expression::from(&a).scalar_division(&z);
    let empty = Axis::new(0, None, None)?;
    let t: Tensor<Real, I16, 2> = Tensor::new(
        [empty.clone(), empty.clone()],
        Formula(|[i, j]| {
            calls += 1;
            i.equal(&j).choose(&a, bad.clone())
        }),
    )?;
    assert_eq!(calls, 2);
    assert_eq!(t.describe().shape, [0, 0]);
    let bad_axes = Tensor::<Real, I16, 2>::new(
        [empty.clone(), axis.clone()],
        Formula(|[i, j]| i.equal(&j).choose(&a, &b)),
    );
    assert_eq!(bad_axes.unwrap_err().category, Category::Index);
    let unknown = IndexSet::new(["A", "B"])?;
    assert!(
        Vector::new(
            axis,
            Formula(|[i]| i.equal(&Identity(&unknown.members()[0])).choose(&a, &b))
        )
        .is_err()
    );
    assert!(Vector::new(empty, Formula(|[i]| i.equal(&Position(1)).choose(&a, &b))).is_err());
    let large = Axis::new(65539, None, None)?;
    let f: Family<Vector<Real, I16>, 2> = Family::new(
        large.clone(),
        positional,
        Formula(|[i, j]| i.equal(&j).choose(&a, &b)),
    )?;
    assert_eq!(f.read_component(Canonical([3, 3]))?, a);
    let all = Vector::new(
        large.clone(),
        Formula(|[i]| i.equal(&i).choose(&a, bad.clone())),
    )?;
    assert_eq!(all.read_component(Flat(65539))?, a);
    let err = Vector::new(large, Formula(|[i]| i.equal(&Position(1)).choose(&a, bad))).unwrap_err();
    assert_eq!(err.coordinate, [2]);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an admitted CUDA partition"]
fn required_device_rejects_unavailable_initializer() -> Result<()> {
    use wishbone::runtime::*;
    Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(RAM, gib(8))
        .limit(VRAM, per_device(gib(8)))
        .execute_on(GPU)
        .start()?;
    let a = scalar!(Real, I16, 1)?;
    let err = Vector::new(
        Axis::new(2, None, None)?,
        Formula(|[i]| i.equal(&i).choose(&a, &a)),
    )
    .unwrap_err();
    assert_eq!(err.category, Category::Unsupported);
    Ok(())
}

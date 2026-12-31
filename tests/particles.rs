//! Hand-checked particle calculation. A wrong correspondence also yields the same totals.
use wishbone::{Category, Result, indexing::mapping::Mapped, prelude::*, runtime::*};
#[test]
fn reordered_and_aligned_particle_steps() -> Result<()> {
    let rt = Runtime::setup(RuntimeConfig::default().log_from(NORMAL))?;
    let particles = IndexSet::new(["A", "B", "C"])?;
    let components = IndexSet::new(["x", "y", "z"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let p = Axis::new(
        2,
        Some((&particles, vec![a.clone(), b.clone()])),
        Some("particle"),
    )?;
    let reverse = Axis::new(
        2,
        Some((&particles, vec![b.clone(), a.clone()])),
        Some("particle"),
    )?;
    let c = Axis::new(
        3,
        Some((&components, components.members().to_vec())),
        Some("component"),
    )?;
    let [
        zero,
        one,
        two,
        three,
        four,
        five,
        six,
        eight,
        ten,
        minus_two,
    ] = [
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
        scalar!(Real, F64, 4.0)?,
        scalar!(Real, F64, 5.0)?,
        scalar!(Real, F64, 6.0)?,
        scalar!(Real, F64, 8.0)?,
        scalar!(Real, F64, 10.0)?,
        scalar!(Real, F64, -2.0)?,
    ];
    let dt = scalar!(Real, F64, 0.5)?;
    for (axis, v) in [
        (reverse, [zero, minus_two, four, two, zero, minus_two]),
        (p.clone(), [two, zero, minus_two, zero, minus_two, four]),
    ] {
        let mut r = Tensor::new(
            [p.clone(), c.clone()],
            Values([one, two, three, four, five, six]),
        )?;
        let v = Tensor::new([axis, c.clone()], Values(v))?;
        let id = r.describe().storage.id;
        let start = rt.statistics();
        let dr = (&v).result_in(NEW_OBJ).scalar_multiplication(&dt)?.finish();
        (&mut r)
            .result_in(SAME_OBJ)
            .componentwise_addition(&dr, Pairing::ALIGNED)?
            .finish();
        let sums: Tensor<Real, F64, 1> = (&r)
            .result_in(NEW_OBJ)
            .reduce(Reduction::SUM, [1])?
            .finish();
        let period = rt.statistics().since(&start)?;
        assert_eq!(period.operations().count(), 3);
        assert!(
            period
                .operations()
                .all(|(_, _, _, r)| r.calls == 1 && r.entries == 6)
        );
        let (_, _, _, add) = period
            .operations()
            .find(|(owner, op, _, _)| *owner == Some(id) && *op == "componentwise_addition")
            .unwrap();
        assert_eq!(add.reserved_bytes, 0);
        assert_eq!(id, r.describe().storage.id);
        assert_ne!(dr.describe().storage.id, v.describe().storage.id);
        for (i, value) in [two, two, two, four, four, eight].into_iter().enumerate() {
            assert_eq!(r.read_component(Flat(i + 1))?, value);
        }
        for (i, value) in [six, six, ten].into_iter().enumerate() {
            assert_eq!(sums.read_component(Flat(i + 1))?, value);
        }
        let bx = [b.clone(), components.index("x")?];
        assert_eq!(
            r.indexer(["particle", "component"])?.resolve(bx.clone())?,
            [2, 1]
        );
        assert_eq!(r.indexer(["particle", "component"])?.inverse([2, 1])?, bx);
        assert_eq!(r.read_component(ByIndex(bx.each_ref()))?, four);
        assert_eq!(
            r.read_component(Mapped(
                &r.indexer(["particle", "component"])?,
                bx.each_ref()
            ))?,
            four
        );
        assert!(
            r.read_component(ByIndex([&particles.index("C")?, &components.index("x")?]))
                .is_err()
        );
        let other = IndexSet::new(["A", "B"])?;
        let fake = Tensor::new(
            [
                Axis::new(2, Some((&other, other.members().to_vec())), None)?,
                c.clone(),
            ],
            Fill(one),
        )?;
        let err = (&mut r)
            .result_in(SAME_OBJ)
            .componentwise_addition(&fake, Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!(err.category, Category::Index);
        assert_eq!(r.read_component(Canonical([2, 1]))?, four);
        (&mut r)
            .result_in(SAME_OBJ)
            .componentwise_addition(&dr, Pairing::ALIGNED)?
            .finish();
        assert_eq!(
            r.into_storage().0.iter().collect::<Vec<_>>(),
            [three, two, one, four, three, ten]
        );
    }
    Ok(())
}

//! Exact mass arithmetic, category identities and cursor safety.
use wishbone::{Result, prelude::*, random::*, serialization::*};
#[test]
fn finite() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let z = scalar!(Real, U128, 0)?;
    let one = scalar!(Real, U128, 1)?;
    let max = scalar!(Real, U128, 340282366920938463463374607431768211455)?;
    let ids = IndexSet::new(["red", "green", "blue"])?;
    let names = ids.members();
    let forward = Axis::new(3, Some((&ids, names.to_vec())), None)?;
    let reverse = Axis::new(3, Some((&ids, names.iter().rev().cloned().collect())), None)?;
    let v = Vector::new(forward.clone(), Values([max, z, z]))?;
    let mut weights = IntegerWeights::new(&v)?;
    assert!(matches!(weights.item_at_mass_order(max)?,Member::Identity(id) if id==names[0]));
    assert!(
        (&mut weights)
            .result_in(SAME_OBJ)
            .weight_replacement(2, one)
            .is_err()
    );
    assert_eq!(weights.describe().total, max);
    (&mut weights)
        .result_in(SAME_OBJ)
        .weight_transfer(&names[0], &names[2], one)?
        .finish();
    assert!(matches!(weights.item_at_mass_order(max)?,Member::Identity(id) if id==names[2]));
    assert_eq!(weights.describe().total, max);
    let mut stream = RandomStream::new(Seed::fixed(731))?;
    assert_eq!(
        Index::new(Random(
            &stream,
            Draw::at(4),
            Categorical(weights.excluding(1)?, Outcome::IDENTITY)
        ))?,
        names[2]
    );
    let single = IntegerWeights::new(&v)?;
    assert!(
        Index::new(Random(
            &mut stream,
            Draw::NEXT,
            Categorical(single.excluding(1)?, Outcome::IDENTITY)
        ))
        .is_err()
    );
    assert_eq!(stream.describe().cursor, Some(0));
    let snap = Dataset::new([("weights", &weights as &dyn Capture)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?;
    let mut state =
        Snapshot::from_parts(snap.parts())?.deserialize(Roots::ALL, Restore::WORKING)?;
    let restored: IntegerWeights<U128> = state.take("weights")?;
    assert_eq!(restored.describe().total, max);
    assert_eq!(restored.describe().capacity, max);
    let a = scalar!(Real, F64, 0.25)?;
    let b = scalar!(Real, F64, 0.75)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let probs = Vector::new(forward.clone(), Values([a, zero, b]))?;
    let reversed = Vector::new(reverse.clone(), Values([b, zero, a]))?;
    let m = Axis::new(1024, None, None)?;
    let l: Family<Index, 1> = Family::new(
        m.clone(),
        [],
        Random(&stream, Draw::at(0), Categorical(&probs, Outcome::IDENTITY)),
    )?;
    let r: Family<Index, 1> = Family::new(
        m.clone(),
        [],
        Random(
            &stream,
            Draw::at(0),
            Categorical(&reversed, Outcome::IDENTITY),
        ),
    )?;
    let pos: Vector<Real, U8> = Vector::new(
        m.clone(),
        Random(&stream, Draw::at(0), Categorical(&probs, Outcome::POSITION)),
    )?;
    let vals = Vector::new(reverse, Values([one, max, z]))?;
    let choices = Vector::new(
        m.clone(),
        Random(&stream, Draw::at(0), Choice(&vals, RelativeWeights(&probs))),
    )?;
    let mut reds = 0;
    for i in 1..=1024 {
        let id = l.borrow_member(Flat(i), Access::READ)?;
        assert_eq!(id, r.borrow_member(Flat(i), Access::READ)?);
        let red = id == &names[0];
        reds += usize::from(red);
        assert_ne!(id, &names[1]);
        assert_eq!(
            pos.read_component(Flat(i))?,
            if red {
                scalar!(Real, U8, 1)?
            } else {
                scalar!(Real, U8, 3)?
            }
        );
        assert_eq!(choices.read_component(Flat(i))?, if red { z } else { one });
    }
    assert!((185..330).contains(&reds));
    let q = Vector::new(
        forward.clone(),
        LargestRemainder(&probs, scalar!(Real, U8, 10)?),
    )?;
    assert_eq!(q.read_component(Flat(1))?, scalar!(Real, U8, 3)?);
    assert_eq!(q.read_component(Flat(3))?, scalar!(Real, U8, 7)?);
    let bad = Vector::new(forward, Values([b, b, b]))?;
    assert!(
        Vector::<Real, U8>::new(
            m,
            Random(
                &mut stream,
                Draw::NEXT,
                Categorical(&bad, Outcome::POSITION)
            )
        )
        .is_err()
    );
    assert_eq!(stream.describe().cursor, Some(0));
    Ok(())
}

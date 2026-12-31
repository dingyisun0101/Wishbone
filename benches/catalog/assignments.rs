use super::*;
use wishbone::{random::*, statistics::*, types::Change};

pub fn check() {
    let members = IndexSet::new([1, 2, 3]).unwrap();
    let site = Axis::new(
        2,
        Some((&members, members.members()[..2].to_vec())),
        Some("site"),
    )
    .unwrap();
    let id = members.index(3).unwrap();
    let labels = IndexSet::new(["a", "b"]).unwrap();
    let classes = Axis::new(2, Some((&labels, labels.members().to_vec())), None).unwrap();
    let a = labels.index("a").unwrap();
    let b = labels.index("b").unwrap();
    let make = || {
        Family::<Index, 1>::new(
            site.clone(),
            [],
            Assignments(&classes, Values([a.clone(), b.clone()])),
        )
    };
    case!(
        concat!(
            "Family.assignment_axes Family.borrow_member Family.replace_member ",
            "Family.index.extract_slice ctor.Assignments",
        ),
        {
            let mut f = make()?;
            assert_eq!(f.assignment_axes().1, &classes);
            let part = (&f)
                .result_in(NEW_OBJ)
                .extract_slice::<1>(Selection([AxisSelection::members([2, 1])]))?
                .finish();
            assert_eq!(part.borrow_member(Flat(1), Access::READ)?, &b);
            assert!(f.replace_member(Flat(2), &a)?.is_some());
            assert_eq!(f.borrow_member(Flat(2), Access::READ)?, &a);
        }
    );
    case!(
        concat!(
            "CountedAssignment.new CountedAssignment.assignments CountedAssignment.borrow_histogram ",
            "CountedAssignment.replace_member Histogram.axes Histogram.read_component",
        ),
        {
            let mut h = CountedAssignment::new(make()?, U8, [1])?;
            h.replace_member(Flat(1), &b)?;
            assert_eq!(h.assignments().borrow_member(Flat(1), Access::READ)?, &b);
            assert_eq!(h.borrow_histogram().axes().1, &classes);
            assert_eq!(
                h.borrow_histogram().read_component(Canonical([2]))?,
                scalar!(Real, U8, 2)?
            );
        }
    );
    case!(
        "CountedAssignment.new.convert CountedAssignment.transfer.convert",
        {
            let h = CountedAssignment::new(make()?, U8, [1])?;
            let wide = (&h).result_in(NEW_OBJ).convert(U16)?.finish();
            assert_eq!(
                wide.borrow_histogram().read_component(Canonical([1]))?,
                scalar!(Real, U16, 1)?
            );
            let small = wide.result_in(SAME_OBJ).convert(U8)?.finish();
            assert_eq!(
                small.borrow_histogram().read_component(Canonical([1]))?,
                scalar!(Real, U8, 1)?
            );
        }
    );
    case!(
        "Change.new Change.and Change.assignments Change.counted Family.edit_membership",
        {
            let mut x: Family<S, 1> = Family::new(site.clone(), [], Fill(real!(1.)))?;
            let mut f = make()?;
            let mut h = CountedAssignment::new(make()?, U8, [1])?;
            let rows = || vec![(id.clone(), vec![a.clone()])];
            let edit = Change::new(&mut x, 1, vec![(id.clone(), vec![real!(3.)])], vec![])
                .and(Change::assignments(&mut f, 1, rows(), vec![]))
                .and(Change::counted(&mut h, 1, rows(), vec![]));
            Family::edit_membership(edit)?;
            assert_eq!(x.read_component(Flat(3))?, real!(3.));
            assert_eq!(f.borrow_member(Flat(3), Access::READ)?, &a);
            assert_eq!(
                h.borrow_histogram().read_component(Canonical([1]))?,
                scalar!(Real, U8, 2)?
            );
        }
    );
    case!(
        concat!(
            "IntegerWeights.new IntegerWeights.bounded IntegerWeights.describe ",
            "IntegerWeights.item_at_mass_order IntegerWeights.excluding ",
            "IntegerWeights.slot.weight_transfer IntegerWeights.slot.weight_replacement Index.new ",
            "Outcome.IDENTITY ctor.Categorical",
        ),
        {
            let one = scalar!(Real, U128, 1)?;
            let two = scalar!(Real, U128, 2)?;
            let v = Vector::new(classes.clone(), Values([two, one]))?;
            let mut w = IntegerWeights::new(&v)?.bounded(scalar!(Real, U128, 4)?)?;
            (&mut w)
                .result_in(SAME_OBJ)
                .weight_transfer(1, 2, one)?
                .weight_replacement(2, one)?
                .finish();
            assert_eq!(w.describe().total, two);
            assert!(matches!(w.item_at_mass_order(two)?,Member::Identity(x) if x==b));
            let root = RandomStream::new(Seed::fixed(7))?;
            assert_eq!(
                Index::new(Random(
                    &root,
                    Draw::at(4),
                    Categorical(w.excluding(1)?, Outcome::IDENTITY)
                ))?,
                b
            );
        }
    );
    case!(
        "ctor.LargestRemainder ctor.RelativeWeights ctor.Choice Outcome.POSITION",
        {
            let p = Vector::new(classes.clone(), Values([real!(0.), real!(1.)]))?;
            let counts = Vector::new(classes.clone(), LargestRemainder(&p, scalar!(Real, U8, 7)?))?;
            let root = RandomStream::new(Seed::fixed(9))?;
            let draw = Vector::new(
                axis(),
                Random(&root, Draw::at(0), Choice(&counts, RelativeWeights(&p))),
            )?;
            assert_eq!(draw.read_component(Flat(1))?, scalar!(Real, U8, 7)?);
            let index: Vector<Real, U8> = Vector::new(
                axis(),
                Random(&root, Draw::at(0), Categorical(&p, Outcome::POSITION)),
            )?;
            assert_eq!(index.read_component(Flat(1))?, scalar!(Real, U8, 2)?);
        }
    );
}

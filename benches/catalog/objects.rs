use super::*;
use wishbone::{
    discrete::Boundary,
    indexing::{
        AxisRef, Coordinate, Key,
        mapping::{Indexer, Mapped, Mapping},
    },
    storage::{Exceptions, Initial, Storage},
    types::{DType, Domain, EntryMut, Format},
};

fn storage() {
    case!(
        concat!(
            "Storage.new Storage.describe Storage.write_entry Storage.read_entry Storage.fill ",
            "Storage.iter Storage.new.copy ctor.Fill NEW_OBJ",
        ),
        {
            let mut x = Storage::new(4, Fill(real!(2.)))?;
            let id = x.describe().id;
            x.write_entry(2, real!(3.))?;
            assert_eq!(x.read_entry(2)?, real!(3.));
            let y = (&x).result_in(NEW_OBJ).copy()?.finish();
            x.fill(real!(1.))?;
            assert_eq!(x.iter().collect::<Vec<_>>(), [real!(1.); 4]);
            assert_ne!(y.describe().id, id);
            assert_eq!(y.read_entry(2)?, real!(3.));
        }
    );
    case!(
        concat!(
            "Initial.Fill Initial.Values Initial.Exceptions Initial.Storage ctor.Exceptions ",
            "ctor.Values Tensor.into_storage",
        ),
        {
            let a = real!(1.);
            let b = real!(2.);
            let s = Storage::new(3, Exceptions(a, vec![(2, b)]))?;
            for init in [
                Initial::Fill(a),
                Initial::Values(vec![a; 3]),
                Initial::Exceptions(a, vec![(3, b)]),
                Initial::Storage(s),
            ] {
                let x = Vector::new(axis(), init)?;
                assert_eq!(x.into_tensor().into_storage().0.read_entry(1)?, a);
            }
            assert_eq!(
                Vector::new(axis(), Values([b, a, b]))?.read_component(Flat(2))?,
                a
            );
        }
    );
    case!("Formula Symbol.equal Equality.choose prelude.scalar!", {
        let a = wishbone::prelude::scalar!(Real, F64, 1.)?;
        let z = real!(0.);
        let t = Tensor::new(
            [axis(), axis()],
            Formula(|[i, j]| i.equal(&j).choose(&a, &z)),
        )?;
        assert_eq!(t.read_component(Canonical([2, 2]))?, a);
        assert_eq!(t.read_component(Canonical([2, 3]))?, z);
    });
    case!(
        concat!(
            "DType.describe DType.NAME DType.FORMAT Format.bits Format.Signed Format.Unsigned ",
            "Domain.COUNT Domain.array ctor.Real ctor.Complex ctor.I8 ctor.I16 ctor.I32 ctor.I64 ",
            "ctor.I128 ctor.Isize ctor.U8 ctor.U16 ctor.U32 ctor.U64 ctor.U128 ctor.Usize ",
            "ctor.F8E4M3FN ctor.F8E5M2 ctor.F16 ctor.BF16 ctor.F32 ctor.F64 ctor.F128",
        ),
        {
            macro_rules! format {
            ($($dtype:ident),*) => {$(assert_eq!($dtype.describe(),$dtype::FORMAT);
                assert_eq!($dtype.describe().bits() as usize,8*size_of::<Scalar<Real,$dtype>>());
                assert!(!black_box($dtype::NAME).is_empty());)*}
        }
            format!(
                I8,
                I16,
                I32,
                I64,
                I128,
                Isize,
                U8,
                U16,
                U32,
                U64,
                U128,
                Usize,
                F8E4M3FN,
                F8E5M2,
                F16,
                BF16,
                F32,
                F64,
                F128
            );
            assert_eq!(I32.describe(), Format::Signed(32));
            assert_eq!(U16.describe(), Format::Unsigned(16));
            assert_eq!(Complex::array(|i| i), [0, 1]);
            assert_eq!(Real::COUNT, 1);
        }
    );
}

fn mapping() {
    case!(
        concat!(
            "IndexSet.new IndexSet.members IndexSet.index Index.describe Axis.new Axis.describe ",
            "Key.Label Key.Integer Key.Tuple",
        ),
        {
            let name = Key::Tuple(vec![Key::Integer(3), Key::Label("x".into())]);
            let ids = IndexSet::new([name.clone()])?;
            let id = ids.index(name.clone())?;
            assert_eq!(id.describe().1, &name);
            let a = Axis::new(1, Some((&ids, ids.members().to_vec())), Some("point"))?;
            assert_eq!(a.describe(), (1, Some(ids.members()), Some("point")));
        }
    );
    let ids = IndexSet::new(["x", "y", "z"]).unwrap();
    let a = Axis::new(3, Some((&ids, ids.members().to_vec())), Some("point")).unwrap();
    let y = ids.index("y").unwrap();
    case!(
        "Indexer.new Indexer.describe Indexer.resolve Indexer.inverse Indexer.compose Mapping.table",
        {
            let rev = Indexer::new([a.clone()], [a.clone()], Mapping::table([[3], [2], [1]]))?;
            assert!(rev.describe().2);
            let x = ids.index("x")?;
            assert_eq!(rev.resolve([x.clone()])?, [3]);
            assert_eq!(rev.inverse([3])?[0], x);
            assert_eq!(rev.compose(&rev)?.resolve([x])?, [1]);
        }
    );
    case!(
        concat!(
            "Tensor.indexer TensorSource.indexer TensorSource.as_view TensorSource.broadcast ",
            "ctor.Mapped AxisRef.Position AxisRef.Role ctor.ByAxis ctor.ByIndex Coordinate.Position ",
            "Coordinate.Identity Member.Position Member.Identity",
        ),
        {
            let t = Tensor::new([a.clone()], Values([real!(1.), real!(2.), real!(3.)]))?;
            let view = t.as_view();
            let keys = t.indexer([AxisRef::Position(1)])?;
            let other = view.indexer([AxisRef::Role("point".into())])?;
            assert_eq!(t.read_component(ByIndex([&y]))?, real!(2.));
            assert_eq!(t.read_component(Mapped(&keys, [&y]))?, real!(2.));
            assert_eq!(view.read_component(Mapped(&other, [&y]))?, real!(2.));
            let repeated = view.broadcast([a.clone(), axis()], [1])?;
            assert_eq!(
                repeated
                    .read_component(ByAxis([Coordinate::Identity(&y), Coordinate::Position(3)]))?,
                real!(2.)
            );
            let s = Selection([AxisSelection::members([
                Member::Identity(y.clone()),
                Member::Position(1),
            ])]);
            let cut: View<_, _, 1> = t.borrow_slice(s, Access::READ)?;
            assert_eq!(cut.read_component(Flat(1))?, real!(2.));
        }
    );
    case!("Pairing.correspondence Pairing.ALIGNED", {
        let v = Vector::new(axis(), Values([real!(1.), real!(2.), real!(3.)]))?;
        let swap = Pairing::correspondence(vec![(1, vec![3, 2, 1])]);
        let out = (&v)
            .result_in(NEW_OBJ)
            .componentwise_addition(&v, swap)?
            .componentwise_subtraction(&v, Pairing::ALIGNED)?
            .finish();
        assert_eq!(out.read_component(Flat(1))?, real!(3.));
    });
}

fn tensor_views() {
    case!(
        concat!(
            "Tensor.new Tensor.write_slice Tensor.write_component Tensor.read_component ",
            "Tensor.describe Tensor.is_finite ctor.Canonical ctor.Flat ctor.Selection AxisSelection.range ",
            "AxisSelection.members",
        ),
        {
            let mut t = Tensor::new([axis(), axis()], Fill(real!(1.)))?;
            let pick = Selection([
                AxisSelection::range(1, 3, 2),
                AxisSelection::members([3, 1]),
            ]);
            t.write_slice(pick, &real!(2.), Conflict::REJECT)?;
            t.write_component(Canonical([1, 1]), real!(3.))?;
            assert_eq!(t.describe().shape, [3, 3]);
            assert!(t.is_finite()?);
            let bad = Tensor::new([axis()], Fill(Scalar::<Real, F64>::__literal([f64::NAN])?))?;
            assert!(!bad.is_finite()?);
            assert_eq!(t.read_component(Flat(1))?, real!(3.));
            assert_eq!(t.read_component(Flat(2))?, real!(1.));
            assert_eq!(t.read_component(Flat(3))?, real!(2.));
        }
    );
    case!(
        concat!(
            "Structure.permute Structure.reshape Structure.flatten Structure.borrow_slice Access.READ ",
            "Access.WRITE ctor.Access AxisSelection.fix AxisSelection.ALL View.describe ",
            "View.read_component ViewMut.describe ViewMut.read_component ViewMut.write_slice ",
            "ViewMut.write_component EntryMut.read_component EntryMut.write_component",
        ),
        {
            let mut t = tensor();
            let mut v = (&mut t).permute([2, 1], Access::WRITE)?;
            assert_eq!(v.describe().shape, [3, 3]);
            v.write_slice(
                Selection([AxisSelection::fix(1), AxisSelection::ALL]),
                &real!(3.),
                Conflict::REJECT,
            )?;
            v.write_component(Flat(1), real!(4.))?;
            assert_eq!(v.read_component(Flat(1))?, real!(4.));
            let mut e: EntryMut<_, _> = (&mut v).borrow_slice(
                Selection([AxisSelection::fix(1), AxisSelection::fix(2)]),
                Access::WRITE,
            )?;
            assert_eq!(e.read_component()?, real!(3.));
            e.write_component(real!(5.))?;
            let flat = t.flatten(Access::READ)?;
            let u = flat.reshape([axis(), axis()], Access::READ)?;
            assert_eq!(u.describe().shape, [3, 3]);
            assert_eq!(u.read_component(Canonical([2, 1]))?, real!(5.));
        }
    );
    case!(
        concat!(
            "Neighborhood.offset Boundary.CLAMP Boundary.PERIODIC Boundary.PRESERVE ",
            "Boundary.REFLECT_WITHOUT_REPEATING_ENDPOINTS Boundary.REFLECT_WITH_REPEATED_ENDPOINTS ",
            "Boundary.ZERO",
        ),
        {
            let field = Tensor::new([axis()], Values([real!(1.), real!(2.), real!(3.)]))?;
            for (rule, answer) in [
                (Boundary::ZERO, real!(0.)),
                (Boundary::CLAMP, real!(1.)),
                (Boundary::PERIODIC, real!(3.)),
                (Boundary::PRESERVE, real!(1.)),
                (Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS, real!(2.)),
                (Boundary::REFLECT_WITH_REPEATED_ENDPOINTS, real!(1.)),
            ] {
                let r = (&field)
                    .result_in(NEW_OBJ)
                    .stencil([rule], |u| u.offset([-1]))?
                    .finish();
                assert_eq!(r.read_component(Flat(1))?, answer);
            }
        }
    );
}

macro_rules! write_check {
    ($obj:ident, $s:expr) => {{
        $obj.write_slice($s, &real!(1.), Conflict::REJECT)?;
        $obj.write_component(Flat(1), real!(3.))?;
        assert_eq!($obj.read_component(Flat(1))?, real!(3.));
        assert_eq!($obj.read_component(Flat(2))?, real!(1.));
    }};
}

fn wrappers() {
    case!(
        concat!(
            "Vector.new Vector.into_tensor Vector.from_tensor Vector.borrow Vector.as_tensor ",
            "Vector.describe Vector.read_component Vector.write_slice Vector.write_component ",
            "Vector.view.write_slice Vector.view.write_component",
        ),
        {
            let mut v = V::from_tensor(vector().into_tensor(), [Role::COMPONENT]).unwrap();
            assert_eq!(v.describe().shape, [3]);
            write_check!(v, 1..=2);
            let mut t = v.into_tensor();
            let mut w = Vector::borrow((&mut t).permute([1], Access::WRITE)?, [Role::COMPONENT])?;
            write_check!(w, 1..=3);
            assert_eq!(w.as_tensor().read_component(Flat(3))?, real!(1.));
        }
    );
    case!(
        concat!(
            "Matrix.new Matrix.into_tensor Matrix.from_tensor Matrix.borrow Matrix.as_tensor ",
            "Matrix.describe Matrix.read_component Matrix.write_slice Matrix.write_component ",
            "Matrix.view.write_slice Matrix.view.write_component ctor.Block ctor.Column ctor.Row ",
            "SliceAccess.borrow_slice",
        ),
        {
            let mut m = M::from_tensor(matrix().into_tensor(), ROLES, Property::GENERAL).unwrap();
            write_check!(m, Block(1..=2, 1..=2));
            assert_eq!(m.describe().tensor.shape, [3, 3]);
            assert_eq!(
                m.borrow_slice(Column(Position(1)), Access::READ)?
                    .describe()
                    .tensor
                    .shape,
                [3, 1]
            );
            assert_eq!(
                m.borrow_slice(Row(Position(1)), Access::READ)?
                    .describe()
                    .tensor
                    .shape,
                [1, 3]
            );
            let mut t = m.into_tensor();
            let mut w = Matrix::borrow(
                (&mut t).permute([1, 2], Access::WRITE)?,
                ROLES,
                Property::GENERAL,
            )?;
            write_check!(w, Block(1..=3, 1..=3));
            assert_eq!(w.as_tensor().read_component(Flat(3))?, real!(1.));
        }
    );
    case!(
        concat!(
            "Property.GENERAL Property.DIAGONAL Property.UPPER_TRIANGULAR Property.LOWER_TRIANGULAR ",
            "Property.SYMMETRIC Property.HERMITIAN Property.ZERO_DIAGONAL Property.SKEW_SYMMETRIC ",
            "Property.contains Matrix.declare_properties",
        ),
        {
            let mut m = Matrix::new(axis(), axis(), Fill(real!(0.)), Property::GENERAL)?;
            for p in [
                Property::DIAGONAL,
                Property::UPPER_TRIANGULAR,
                Property::LOWER_TRIANGULAR,
                Property::SYMMETRIC,
                Property::HERMITIAN,
                Property::ZERO_DIAGONAL,
                Property::SKEW_SYMMETRIC,
            ] {
                m.declare_properties(p)?;
                assert!(m.describe().properties.contains(p));
            }
        }
    );
    case!(
        concat!(
            "Family.new Family.from_tensor Family.into_tensor Family.borrow Family.as_tensor ",
            "Family.describe Family.read_component Family.write_slice Family.write_component ",
            "Family.view.write_slice Family.view.write_component",
        ),
        {
            let mut f = F::from_tensor(family().into_tensor(), MEMBERS).unwrap();
            assert_eq!(f.describe().shape, [3, 3]);
            write_check!(f, Selection([AxisSelection::ALL, AxisSelection::ALL]));
            let mut t = f.into_tensor();
            let mut w = F::borrow((&mut t).permute([1, 2], Access::WRITE)?, MEMBERS)?;
            write_check!(w, Selection([AxisSelection::ALL, AxisSelection::ALL]));
            assert_eq!(w.as_tensor().read_component(Flat(3))?, real!(1.));
        }
    );
    case!(
        "Family.from_members FamilyAccess.borrow_member FamilyAccess.borrow_members",
        {
            let mut f = F::from_members(axis(), &[vector(), vector(), vector()])?;
            (&mut f)
                .borrow_member(Canonical([3]), Access::WRITE)?
                .write_component(Flat(1), real!(7.))?;
            let g: Family<V, 2, View<_, _, 2>> =
                f.borrow_members(Selection([AxisSelection::members([3, 2])]), Access::READ)?;
            assert_eq!(g.read_component(Flat(1))?, real!(7.));
        }
    );
}

pub fn check() {
    storage();
    mapping();
    tensor_views();
    wrappers();
}

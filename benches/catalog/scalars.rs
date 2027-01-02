use super::*;

// Compare all three paths against the same known answer. Zero and one make
// transcendental checks exact across the supported floating implementations.
macro_rules! scalar_case {
    ($x:expr, $op:ident($($arg:expr),*), $expected:expr) => {{
        let x = black_box($x);
        let expected = $expected;
        case!(concat!("Scalar.slot.",stringify!($op)), {
            assert_eq!((&x).result_in(NEW_OBJ).$op($($arg),*)?.finish(), expected);
        });
        case!(concat!("Scalar.transfer.",stringify!($op)), {
            assert_eq!(x.result_in(SAME_OBJ).$op($($arg),*).unwrap().finish(), expected);
        });
        let values = Tensor::new([axis()],Fill(x)).unwrap();
        case!(concat!("Expression.",stringify!($op)), {
            let r = (&values).result_in(NEW_OBJ).map(|u| u.$op($($arg),*))?.finish();
            assert_eq!(r.read_component(Flat(2))?,expected);
        });
    }};
}

pub fn check() {
    let z = real!(0.);
    let a = real!(1.);
    let b = real!(2.);
    let c = real!(3.);
    scalar_case!(a, scalar_addition(&b), c);
    scalar_case!(c, scalar_subtraction(&b), a);
    scalar_case!(b, scalar_multiplication(&b), real!(4.));
    scalar_case!(b, scalar_division(&b), a);
    scalar_case!(b, additive_inverse(), real!(-2.));
    scalar_case!(a, complex_conjugate(), a);
    scalar_case!(b, power(&c), real!(8.));
    scalar_case!(real!(4.), square_root(), b);
    scalar_case!(z, exponential(), a);
    scalar_case!(a, natural_logarithm(), z);
    scalar_case!(z, sine(), z);
    scalar_case!(z, cosine(), a);
    scalar_case!(real!(-2.), magnitude(), b);
    scalar_case!(real!(-2.), squared_magnitude(), real!(4.));
    scalar_case!(
        scalar!(Real, I32, 9),
        integer_square_root(),
        scalar!(Real, I32, 3)
    );
    scalar_case!(c, hypotenuse(&real!(4.)), real!(5.));
    scalar_case!(a, minimum(&b), a);
    scalar_case!(a, maximum(&b), b);
    scalar_case!(c, clamp(&z, &b), b);
    scalar_case!(c, periodic_representative(&z, &b), a);
    scalar_case!(c, reflection_into_interval(&z, &b), a);
    scalar_case!(real!(1.25), floor(), a);
    scalar_case!(real!(1.25), ceiling(), b);
    scalar_case!(real!(1.25), round(), a);
    scalar_case!(a, next_down(), real!(0.9999999999999999));
    scalar_case!(a, next_up(), real!(1.0000000000000002));
    scalar_case!(
        scalar!(Real, I32, -3),
        euclidean_remainder(&scalar!(Real, I32, 2)),
        scalar!(Real, I32, 1)
    );

    let x = scalar!(Complex, F64, 3., 4.);
    let v = Tensor::new([axis()], Fill(x)).unwrap();
    case!("Scalar.complex.magnitude Expression.complex.magnitude", {
        assert_eq!((&x).result_in(NEW_OBJ).magnitude()?.finish(), real!(5.));
        assert_eq!(
            (&v).result_in(NEW_OBJ)
                .map(|i| i.magnitude())?
                .finish()
                .read_component(Flat(1))?,
            real!(5.)
        );
    });
    case!(
        "Scalar.complex.squared_magnitude Expression.complex.squared_magnitude",
        {
            assert_eq!(
                (&x).result_in(NEW_OBJ).squared_magnitude()?.finish(),
                real!(25.)
            );
            assert_eq!(
                (&v).result_in(NEW_OBJ)
                    .map(|i| i.squared_magnitude())?
                    .finish()
                    .read_component(Flat(1))?,
                real!(25.)
            );
        }
    );
    case!("Scalar.native", {
        let bits = 0x7ff8_1234_0000_0001u64;
        assert_eq!(scalar!(Real, F64, bits bits).native().to_bits(), bits);
        assert_eq!(scalar!(Real, I32, -7).native(), -7);
    });
    case!(
        "Scalar.new Scalar.components Scalar.is_finite scalar! Scalar.has_odd_reflection_count",
        {
            let p = Scalar::<Complex, F64>::new([c, real!(4.)]);
            assert_eq!(p.components(), [c, real!(4.)]);
            assert!(p.is_finite());
            assert!(c.has_odd_reflection_count(&z, &b)?);
            let components = [3.0_f64, 4.0];
            assert_eq!(
                p,
                wishbone::scalar!(Complex, F64, components[0], components[1])
            );
            assert_eq!(c, scalar!(Real, F64, bits components[0].to_bits()));
            assert_eq!(Scalar::<Real, F64>::new([c]), c);
        }
    );
    case!(
        "Scalar.new.copy Calculation.execute_on ResultIn.result_in Calculation.owned.finish",
        {
            assert_eq!((&b).result_in(NEW_OBJ).execute_on(CPU).copy()?.finish(), b);
        }
    );
    case!("Scalar.new.convert", {
        assert_eq!(
            (&b).result_in(NEW_OBJ).convert(F32)?.finish(),
            scalar!(Real, F32, 2.)
        );
    });
    case!("Scalar.transfer.convert Calculation.transfer.finish", {
        assert_eq!(
            b.result_in(SAME_OBJ).convert(F32).unwrap().finish(),
            scalar!(Real, F32, 2.)
        );
    });
    case!("Calculation.mut.finish", {
        let mut v = b;
        (&mut v).result_in(SAME_OBJ).scalar_addition(&a)?.finish();
        assert_eq!(v, c);
    });
}

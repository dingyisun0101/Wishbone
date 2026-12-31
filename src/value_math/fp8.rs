//! Cross-check all finite real FP8 inputs against tests/fixtures/fp8.py.
use super::*;
use crate::{F8E4M3FN, F8E5M2};

fn exhaustive<T: DType>(maximum: u8, data: &[u8]) {
    let values: Vec<_> = (0..=maximum)
        .chain(128..=128 + maximum)
        .map(|code| Scalar::<Real, T> {
            parts: [T::decode(u128::from(code))],
        })
        .collect();
    let mut bytes = data.iter().copied();
    let mut check =
        |f: Function, x: Scalar<Real, T>, y: Scalar<Real, T>, value: Result<Scalar<Real, T>>| {
            let expected = match bytes.next().unwrap() {
                0xff => Err(Reason::OutOfRange),
                0x7f => Err(Reason::Overflow),
                b => Ok(u128::from(b)),
            };
            assert_eq!(
                value.map(|v| T::bits(v.parts[0])).map_err(|e| e.reason),
                expected,
                "{} {f:?} {x:?} {y:?}",
                T::NAME
            );
        };
    for &x in &values {
        for op in [
            Function::Exp,
            Function::Log,
            Function::Sin,
            Function::Cos,
            Function::Root,
            Function::Magnitude,
            Function::SquaredMagnitude,
        ] {
            check(op, x, x, op.evaluate(&[x]));
        }
        for &y in &values {
            let z = Scalar::<Complex, T> {
                parts: [x.parts[0], y.parts[0]],
            };
            check(Function::Power, x, y, Function::Power.evaluate(&[x, y]));
            let norm = modulus(z, false);
            let hypot = Function::Hypotenuse.evaluate(&[x, y]);
            assert_eq!(
                hypot
                    .as_ref()
                    .map(|v| T::bits(v.parts[0]))
                    .map_err(|e| e.reason),
                norm.as_ref()
                    .map(|v| T::bits(v.parts[0]))
                    .map_err(|e| e.reason)
            );
            check(Function::Hypotenuse, x, y, norm);
            check(Function::SquaredMagnitude, x, y, modulus(z, true));
            for part in complex_root(&z).unwrap().parts {
                check(Function::Root, x, y, Ok(Scalar { parts: [part] }));
            }
        }
    }
    assert_eq!(bytes.next(), None);
}

#[test]
fn all_finite_e4m3fn() {
    exhaustive::<F8E4M3FN>(126, include_bytes!("../../tests/fixtures/e4m3fn.u8"));
}
#[test]
fn all_finite_e5m2() {
    exhaustive::<F8E5M2>(123, include_bytes!("../../tests/fixtures/e5m2.u8"));
}

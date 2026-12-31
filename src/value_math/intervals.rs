//! Check native reductions against the arbitrary-precision path, including
//! both signs at zero, exact crossings and periods outside the native range.
use super::{interval, interval_exact};
use crate::{F32, F64};

#[test]
fn native_positions_and_parity_match_exact_dyadics() {
    macro_rules! verify {
        ($ty:ty,$native:ty,$bits:ty) => {{
            let check = |x: $native, a: $native, b: $native| {
                for reflect in [true, false] {
                    let fast = interval::<$ty>(x, a, b, reflect)
                        .map(|(v, odd)| (v.to_bits(), odd))
                        .map_err(|e| e.reason);
                    let exact = interval_exact::<$ty>(x, a, b, reflect)
                        .map(|(v, odd)| (v.to_bits(), odd))
                        .map_err(|e| e.reason);
                    assert_eq!(fast, exact, "{x:?} in [{a:?},{b:?}], reflection={reflect}");
                }
            };
            for a in [0., -0.] {
                for b in [
                    <$native>::from_bits(1),
                    <$native>::MIN_POSITIVE,
                    0.25,
                    1.,
                    13.,
                    <$native>::MAX,
                ] {
                    for x in [
                        -0.,
                        0.,
                        <$native>::from_bits(1),
                        b,
                        b.next_down(),
                        b.next_up(),
                        b + b,
                        3. * b,
                        (<$native>::MAX),
                        <$native>::INFINITY,
                        <$native>::NAN,
                    ] {
                        check(x, a, b);
                        check(-x, a, b);
                    }
                }
            }
            let mut state = 48517_u64;
            let mut sample = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                <$native>::from_bits((state >> (64 - <$bits>::BITS)) as $bits)
            };
            for _ in 0..16384 {
                let x = sample();
                let b = sample().abs();
                check(x, 0., b);
                check(x, -b, b);
            }
        }};
    }
    verify!(F32, f32, u32);
    verify!(F64, f64, u64);
}

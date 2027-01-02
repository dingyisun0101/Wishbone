use wishbone::prelude::*;

#[test]
fn native_components_round_trip_before_setup() {
    for bits in [0_u64, 1 << 63, 1, 0x7ff8_0123_4567_89ab] {
        let value = f64::from_bits(bits);
        assert_eq!(scalar!(Real, F64, value).native().to_bits(), bits);
    }
    for bits in [0_u32, 1 << 31, 1, 0x7fc0_4321] {
        let value = f32::from_bits(bits);
        assert_eq!(scalar!(Real, F32, value).native().to_bits(), bits);
    }
    macro_rules! extremes {
        ($($dtype:ident => $word:ty),+) => {$(
            for value in [<$word>::MIN, <$word>::MAX] {
                let restored: $word = scalar!(Real, $dtype, value).native();
                assert_eq!(restored, value);
            }
        )+}
    }
    extremes!(I8 => i8, I16 => i16, I32 => i32, I64 => i64, I128 => i128, Isize => isize,
              U8 => u8, U16 => u16, U32 => u32, U64 => u64, U128 => u128, Usize => usize);
    let seed = 9_007_199_254_740_993_u64;
    assert_eq!(scalar!(Real, U64, seed).native(), seed);
    let amplitude = scalar!(Complex, F32, -0.0, f32::from_bits(0x7fc0_4321));
    let parts: [f32; 2] = amplitude.components().map(|v| v.native());
    assert_eq!(parts.map(f32::to_bits), [0x8000_0000, 0x7fc0_4321]);
    assert!(Runtime::current().is_err());
}

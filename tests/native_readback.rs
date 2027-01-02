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
    assert_eq!(scalar!(Real, I128, i128::MIN).native(), i128::MIN);
    assert_eq!(scalar!(Real, U64, u64::MAX).native(), u64::MAX);
    assert!(Runtime::current().is_err());
}

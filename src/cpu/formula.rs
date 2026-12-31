//! Dispatch validated real formulas to the native SIMD width without a
//! CPU-specific build. Keep the written multiplication and addition order.
use crate::Result;
use pulp::{Arch, Simd, WithSimd};

#[derive(Clone, Copy)]
pub(crate) enum Form<F> {
    Sum,
    Difference,
    ScaledSum(F),
    WeightedSum(F, F),
    ProductOffset(F),
    Affine(F, F),
}

struct Kernel<'a, F> {
    form: Form<F>,
    left: &'a [F],
    right: &'a [F],
    out: &'a mut [F],
}

macro_rules! formula {
    ($name:ident, $float:ty, $lane:ident, $lanes:ident, $read:ident, $write:ident,
     $add:ident, $sub:ident, $mul:ident, $splat:ident) => {
        impl WithSimd for Kernel<'_, $float> {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: Simd>(self, s: S) {
                let (x, xt) = S::$read(self.left);
                let (y, yt) = S::$read(self.right);
                let (dest, tail) = S::$write(self.out);
                let form = self.form;
                #[inline(always)]
                fn eval<V: Simd>(s: V, form: Form<$float>, x: V::$lane, y: V::$lane) -> V::$lane {
                    match form {
                        Form::Sum => s.$add(x, y),
                        Form::Difference => s.$sub(x, y),
                        Form::ScaledSum(k) => s.$mul(s.$add(x, y), s.$splat(k)),
                        Form::WeightedSum(k, h) => {
                            s.$add(s.$mul(x, s.$splat(k)), s.$mul(y, s.$splat(h)))
                        }
                        Form::ProductOffset(k) => s.$add(s.$mul(x, y), s.$splat(k)),
                        Form::Affine(k, h) => s.$add(s.$mul(x, s.$splat(k)), s.$splat(h)),
                    }
                }
                for ((d, &a), &b) in dest.iter_mut().zip(x).zip(y) {
                    *d = eval(s, form, a, b);
                }
                for ((d, &a), &b) in tail.iter_mut().zip(xt).zip(yt) {
                    *d = eval(pulp::Scalar, form, a, b);
                }
            }
        }
        pub(crate) fn $name(
            a: &[$float],
            b: &[$float],
            out: &mut [$float],
            form: Form<$float>,
        ) -> Result<()> {
            struct Width;
            impl WithSimd for Width {
                type Output = usize;
                #[inline(always)]
                fn with_simd<S: Simd>(self, _: S) -> usize {
                    S::$lanes
                }
            }
            let arch = Arch::new();
            let width = arch.dispatch(Width);
            super::stream::sweep(out, width > 1 && out.len() >= width, |start, dst| {
                arch.dispatch(Kernel {
                    form,
                    left: &a[start..start + dst.len()],
                    right: &b[start..start + dst.len()],
                    out: dst,
                })
            })
        }
    };
}
formula!(
    single,
    f32,
    f32s,
    F32_LANES,
    as_simd_f32s,
    as_mut_simd_f32s,
    add_f32s,
    sub_f32s,
    mul_f32s,
    splat_f32s
);
formula!(
    double,
    f64,
    f64s,
    F64_LANES,
    as_simd_f64s,
    as_mut_simd_f64s,
    add_f64s,
    sub_f64s,
    mul_f64s,
    splat_f64s
);

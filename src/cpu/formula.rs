//! Dispatch validated real formulas to the native SIMD width without a
//! CPU-specific build. Keep the written multiplication and addition order.
use crate::Result;
use pulp::{Arch, Simd, WithSimd};

#[derive(Clone, Copy)]
pub(crate) enum Form<F> {
    Sum,
    Difference,
    ScaledSum(F),
    ScalarProduct(F),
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

struct Neighbors<'a, F> {
    left: F,
    right: F,
    data: &'a mut [F],
    form: Form<F>,
    reverse: bool,
}

struct Width<F>(std::marker::PhantomData<F>);
macro_rules! formula {
    ($name:ident, $adjacent:ident, $float:ty, $lane:ident, $lanes:ident, $read:ident, $write:ident,
     $add:ident, $sub:ident, $mul:ident, $splat:ident) => {
        impl WithSimd for Width<$float> {
            type Output = usize;
            #[inline(always)]
            fn with_simd<S: Simd>(self, _: S) -> usize {
                S::$lanes
            }
        }
        impl Form<$float> {
            #[inline(always)]
            fn eval<V: Simd>(self, s: V, x: V::$lane, y: V::$lane) -> V::$lane {
                match self {
                    Form::Sum => s.$add(x, y),
                    Form::ScalarProduct(k) => s.$mul(x, s.$splat(k)),
                    Form::Difference => s.$sub(x, y),
                    Form::ScaledSum(k) => s.$mul(s.$add(x, y), s.$splat(k)),
                    Form::WeightedSum(k, h) => {
                        s.$add(s.$mul(x, s.$splat(k)), s.$mul(y, s.$splat(h)))
                    }
                    Form::ProductOffset(k) => s.$add(s.$mul(x, y), s.$splat(k)),
                    Form::Affine(k, h) => s.$add(s.$mul(x, s.$splat(k)), s.$splat(h)),
                }
            }
        }
        impl WithSimd for Neighbors<'_, $float> {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: Simd>(self, s: S) {
                let Self {
                    left,
                    right,
                    data,
                    form,
                    reverse,
                } = self;
                let scalar = |a, b| {
                    if reverse {
                        form.eval(pulp::Scalar, b, a)
                    } else {
                        form.eval(pulp::Scalar, a, b)
                    }
                };
                let n = data.len();
                if n == 1 {
                    data[0] = scalar(left, right);
                    return;
                }
                let first = scalar(left, data[1]);
                let last = scalar(data[n - 2], right);
                let width = S::$lanes;
                let mut i = 0;
                let mut pending = None;
                // The last input of one packet is still a neighbor for
                // the next packet. Delay each store until that read.
                while i + width + 2 <= n {
                    let a = S::$read(&data[i..]).0[0];
                    let b = S::$read(&data[i + 2..]).0[0];
                    let next = if reverse {
                        form.eval(s, b, a)
                    } else {
                        form.eval(s, a, b)
                    };
                    if let Some(v) = pending.replace(next) {
                        S::$write(&mut data[i + 1 - width..]).0[0] = v;
                    }
                    i += width;
                }
                let mut prev = data[i];
                for j in i + 1..n - 1 {
                    let old = data[j];
                    data[j] = scalar(prev, data[j + 1]);
                    prev = old;
                }
                if let Some(v) = pending {
                    S::$write(&mut data[i + 1 - width..]).0[0] = v;
                }
                data[0] = first;
                data[n - 1] = last;
            }
        }
        pub(crate) fn $adjacent(
            data: &mut [$float],
            form: Form<$float>,
            reverse: bool,
        ) -> Result<bool> {
            let arch = Arch::new();
            super::stream::neighbors(
                data,
                arch.dispatch(Width::<$float>(std::marker::PhantomData)) > 1,
                |left, data, right| {
                    arch.dispatch(Neighbors {
                        left,
                        right,
                        data,
                        form,
                        reverse,
                    });
                },
            )
        }
        impl WithSimd for Kernel<'_, $float> {
            type Output = ();
            #[inline(always)]
            fn with_simd<S: Simd>(self, s: S) {
                let (x, xt) = S::$read(self.left);
                let (y, yt) = S::$read(self.right);
                let (dest, tail) = S::$write(self.out);
                let form = self.form;
                for ((d, &a), &b) in dest.iter_mut().zip(x).zip(y) {
                    *d = form.eval(s, a, b);
                }
                for ((d, &a), &b) in tail.iter_mut().zip(xt).zip(yt) {
                    *d = form.eval(pulp::Scalar, a, b);
                }
            }
        }
        pub(crate) fn $name(
            a: &[$float],
            b: &[$float],
            out: &mut [$float],
            form: Form<$float>,
        ) -> Result<()> {
            let arch = Arch::new();
            let width = arch.dispatch(Width::<$float>(std::marker::PhantomData));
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
    neighbors_single,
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
    neighbors_double,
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

#[test]
fn every_delayed_store_and_tail_reads_the_original_values() {
    let arch = Arch::new();
    for n in 1..=131 {
        let source: Vec<f64> = (0..n + 2).map(|i| f64::from(i) * 0.125 - 2.5).collect();
        for reverse in [true, false] {
            let expected: Vec<_> = source
                .windows(3)
                .map(|row| {
                    let (a, b) = if reverse {
                        (row[2], row[0])
                    } else {
                        (row[0], row[2])
                    };
                    a * -0.25 + b * 0.375
                })
                .collect();
            let mut data = source[1..source.len() - 1].to_vec();
            arch.dispatch(Neighbors {
                left: source[0],
                right: source[source.len() - 1],
                data: &mut data,
                form: Form::WeightedSum(-0.25, 0.375),
                reverse,
            });
            assert_eq!(data, expected);
        }
    }
}

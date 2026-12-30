//! Preserve interleaved native complex values in SIMD registers.
use crate::{Domain, Result, Scalar, dtype::Op};
use zerocopy::{FromBytes, IntoBytes};

macro_rules! native {
    ($module:ident,$dtype:ident,$lanes:ty,$entries:literal) => {
        pub(crate) mod $module {
            use super::*;
            use crate::$dtype;
            type Batch<D> = [Scalar<D, $dtype>; $entries];
            type Lanes = $lanes;

            #[derive(Clone, Copy)]
            struct Pairs(Lanes);
            impl Pairs {
                #[inline(always)]
                fn load<D: Domain>(row: &Batch<D>) -> Self {
                    Self(bytemuck::pod_read_unaligned(row.as_bytes()))
                }
                #[inline(always)]
                fn splat<D: Domain>(value: Scalar<D, $dtype>) -> Self {
                    Self(Lanes::from_array(std::array::from_fn(|j| {
                        value.parts.as_ref()[j % 2]
                    })))
                }
                #[inline(always)]
                fn apply(self, op: Op, b: Self) -> Self {
                    Self(match op {
                        Op::Add => self.0 + b.0,
                        Op::Subtract => self.0 - b.0,
                        Op::Multiply => {
                            // Keep (re,im) together. A real lane uses subtraction
                            // and an imaginary lane uses addition, in scalar order.
                            let x = self.0.to_array();
                            let y = b.0.to_array();
                            let re = Lanes::from_array(std::array::from_fn(|i| x[i & !1]));
                            let im = Lanes::from_array(std::array::from_fn(|i| x[i | 1]));
                            let swap = Lanes::from_array(std::array::from_fn(|i| y[i ^ 1]));
                            let a = re * b.0;
                            let c = im * swap;
                            let sub = (a - c).to_array();
                            let add = (a + c).to_array();
                            Lanes::from_array(std::array::from_fn(|i| {
                                if i % 2 == 0 { sub[i] } else { add[i] }
                            }))
                        }
                        Op::Divide => unreachable!("scaled complex division stays scalar"),
                    })
                }
                #[inline(always)]
                fn store<D: Domain>(self) -> Batch<D> {
                    Batch::read_from_bytes(bytemuck::bytes_of(&self.0))
                        .expect("native complex batch")
                }
            }
            pub(crate) fn fresh<D: Domain>(
                x: &[Scalar<D, $dtype>],
                y: &[Scalar<D, $dtype>],
                op: Op,
            ) -> Result<Option<Vec<Scalar<D, $dtype>>>> {
                if matches!(op, Op::Divide) {
                    return Ok(None);
                }
                let a = x.as_chunks::<$entries>().0;
                if let [scalar] = y {
                    let b = Pairs::splat(*scalar);
                    return crate::cpu::groups::<_, $entries>(x.len(), true, |i| {
                        Pairs::load(&a[i]).apply(op, b).store()
                    });
                }
                let b = y.as_chunks::<$entries>().0;
                crate::cpu::groups::<_, $entries>(x.len(), true, |i| {
                    Pairs::load(&a[i]).apply(op, Pairs::load(&b[i])).store()
                })
            }

            pub(crate) fn update<D: Domain>(
                x: &mut [Scalar<D, $dtype>],
                y: &[Scalar<D, $dtype>],
                op: Op,
                scale: Option<Scalar<D, $dtype>>,
            ) -> usize {
                if matches!(op, Op::Divide) {
                    return 0;
                }
                let rows = x.as_chunks_mut::<$entries>().0;
                if let Some(factor) = scale {
                    let k = Pairs::splat(factor);
                    for (a, b) in rows.iter_mut().zip(y.as_chunks::<$entries>().0) {
                        let term = k.apply(Op::Multiply, Pairs::load(b));
                        *a = Pairs::load(a).apply(Op::Add, term).store();
                    }
                } else if let [scalar] = y {
                    let b = Pairs::splat(*scalar);
                    for a in rows.iter_mut() {
                        *a = Pairs::load(a).apply(op, b).store();
                    }
                } else {
                    for (a, b) in rows.iter_mut().zip(y.as_chunks::<$entries>().0) {
                        *a = Pairs::load(a).apply(op, Pairs::load(b)).store();
                    }
                }
                rows.len() * $entries
            }
        }
    };
}
native!(single, F32, wide::f32x8, 4);
native!(double, F64, wide::f64x4, 2);

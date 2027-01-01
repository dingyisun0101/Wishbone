//! Statically selected component kernels. Raw representations stay inside this module.
use crate::{Category, Error, Format, Reason, Result};
use crate::{Domain, Scalar};
use std::fmt::Debug;

#[derive(Debug, Clone, Copy)]
pub enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
}
impl Op {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Add => "scalar_addition",
            Self::Subtract => "scalar_subtraction",
            Self::Multiply => "scalar_multiplication",
            Self::Divide => "scalar_division",
        }
    }
}
/// Internal component storage and kernel entry points. Sealed by module privacy.
pub trait Kernel {
    type Word: Copy
        + Default
        + Debug
        + PartialEq
        + PartialOrd
        + Send
        + Sync
        + zerocopy::IntoBytes
        + zerocopy::FromBytes
        + zerocopy::Immutable
        + 'static;
    /// Unsigned word of exactly the encoded component width.
    type Bits: Copy
        + Debug
        + PartialEq
        + Send
        + Sync
        + zerocopy::IntoBytes
        + zerocopy::FromBytes
        + zerocopy::Immutable;
    fn from_bits(word: Self::Bits) -> Self::Word;
    const ONE: Self::Word;
    // Native floating kernels can use SIMD after validating the operand domain.
    const NATIVE_FLOAT: bool = false;
    fn bits(v: Self::Word) -> u128;
    fn decode(v: u128) -> Self::Word;
    fn apply(op: Op, x: Self::Word, y: Self::Word) -> Result<Self::Word>;
    /// Norms operate in the declared component dtype. Unsupported dtypes do
    /// not silently enter a floating-point kernel.
    fn hypot(_: Self::Word, _: Self::Word) -> Result<Self::Word>
    where
        Self: DType,
    {
        Err(Error::new(
            "norm",
            Category::Unsupported,
            Reason::NoKernel,
            Self::NAME,
        ))
    }
    /// A scaled native complex quotient, if available for these components.
    fn complex_quotient(
        _: Self::Word,
        _: Self::Word,
        _: Self::Word,
        _: Self::Word,
    ) -> Option<[Self::Word; 2]> {
        None
    }
    fn fresh<D: Domain>(
        _: &[Scalar<D, Self>],
        _: &[Scalar<D, Self>],
        _: Op,
    ) -> Result<Option<Vec<Scalar<D, Self>>>>
    where
        Self: DType,
    {
        Ok(None)
    }
    /// Return the length of the prefix computed by full SIMD lanes. With a
    /// multiplier, add the scaled right row using two distinct operations.
    fn vector<D: Domain>(
        _: &mut [Scalar<D, Self>],
        _: &[Scalar<D, Self>],
        _: Op,
        _: Option<Scalar<D, Self>>,
    ) -> usize
    where
        Self: DType,
    {
        0
    }
}
/// A concrete component dtype. Only the crate's encoding markers implement this trait.
pub trait DType: Kernel + Copy + Debug + PartialEq + Send + Sync + 'static {
    /// Unambiguous encoding name for reports.
    const NAME: &'static str;
    /// Component format, including width for pointer-sized integers.
    const FORMAT: Format;
    /// Inspect this encoding independently of a numerical object.
    fn describe(self) -> Format {
        Self::FORMAT
    }
}
macro_rules! marker {
    ($name:ident,$format:expr) => {
        #[doc=concat!("Component type ",stringify!($name),".")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name;
        impl DType for $name {
            const NAME: &'static str = stringify!($name);
            const FORMAT: Format = $format;
        }
    };
}
macro_rules! integers{
    ($($name:ident:$word:ty,$bits:ty,$family:ident);*)=>{$(
        marker!($name,Format::$family(<$word>::BITS));
        impl Kernel for $name{
            type Word=$word;
            type Bits=$bits;
            fn from_bits(word: $bits) -> $word { <$word>::from_ne_bytes(word.to_ne_bytes()) }
            const ONE:$word=1;
            fn bits(v:$word)->u128{(v as $bits) as u128}
            fn decode(v:u128)->$word{v as $word}
            fn apply(op:Op,x:$word,y:$word)->Result<$word>{
                let err=|reason|Error::new(op.name(),Category::Arithmetic,reason,Self::NAME);
                match op{
                    Op::Add=>x.checked_add(y),
                    Op::Subtract=>x.checked_sub(y),
                    Op::Multiply=>x.checked_mul(y),
                    Op::Divide if y==0=>return Err(err(Reason::DivisionByZero)),
                    Op::Divide if x.checked_rem(y).is_some_and(|r|r!=0)=>return Err(err(Reason::NonIntegral)),
                    Op::Divide=>x.checked_div(y),
                }.ok_or_else(||err(Reason::Overflow))
            }
        }
    )*}
}
integers!(U8:u8,u8,Unsigned;U16:u16,u16,Unsigned;U32:u32,u32,Unsigned;U64:u64,u64,Unsigned;U128:u128,u128,Unsigned;Usize:usize,usize,Unsigned;
I8:i8,u8,Signed;I16:i16,u16,Signed;I32:i32,u32,Signed;I64:i64,u64,Signed;I128:i128,u128,Signed;Isize:isize,usize,Signed);

macro_rules! floating {
    ($name:ident,$word:ty,$raw:ty,$e:literal,$f:literal,$lane:ty,$width:literal,$complex:ident) => {
        marker!(
            $name,
            Format::Binary {
                exponent: $e,
                fraction: $f,
                finite_only: false
            }
        );
        impl Kernel for $name {
            type Word = $word;
            type Bits = $raw;
            fn from_bits(word: $raw) -> $word { <$word>::from_bits(word) }
            const ONE: $word = 1.0;
            const NATIVE_FLOAT: bool = true;
            fn hypot(a:$word,b:$word)->Result<$word>{Ok(a.hypot(b))}
            fn complex_quotient(a:$word,b:$word,c:$word,d:$word)->Option<[$word;2]>{
                let scale=c.abs().max(d.abs());
                if scale==0.0 || ![a,b,c,d].into_iter().all(<$word>::is_finite){return None}
                // Bound the squared denominator to [1,2]. Scale large numerators
                // before forming the two sums to avoid an intermediate overflow.
                let (u,v)=(c/scale,d/scale);
                let den=u*u+v*v;
                // Raise tiny numerators before multiplying by u or v. Otherwise
                // a subnormal product can vanish even when the quotient is normal.
                let magnitude=a.abs().max(b.abs());
                if scale<1.0 && magnitude <= (<$word>::MAX/4.0)*scale {
                    let (x,y)=(a/scale,b/scale);
                    return Some([(x*u+y*v)/den,(y*u-x*v)/den]);
                }
                let large=magnitude> <$word>::MAX/2.0;
                let (x,y)=if large {(a*0.5,b*0.5)} else {(a,b)};
                let quotient=|p:$word|{
                    let q=if scale<1.0 {p/den/scale} else {p/scale/den};
                    if large {q*2.0} else {q}
                };
                Some([quotient(x*u+y*v),quotient(y*u-x*v)])
            }
            fn fresh<D:Domain>(left:&[Scalar<D,Self>],right:&[Scalar<D,Self>],op:Op)
                -> Result<Option<Vec<Scalar<D,Self>>>>{
                if D::COUNT==2 {return crate::cpu::complex::$complex::fresh(left,right,op);}
                let read=|src:&[Scalar<D,Self>],i:usize|{
                    let row=&src.as_chunks::<$width>().0[i];
                    <$lane>::from_array(std::array::from_fn(|j|row[j].parts.as_ref()[0]))
                };
                let write = |v:$lane| v.to_array().map(|x|Scalar{parts:D::array(|_|x)});
                // A single read and broadcast per call. Keep operator selection
                // outside the hot loop when scaling a fresh result.
                if let ([k], Op::Multiply) = (right, op) {
                    let factor = <$lane>::splat(k.parts.as_ref()[0]);
                    return crate::cpu::groups::<_,$width>(left.len(),true,move |i| {
                        write(read(left, i) * factor)
                    });
                }
                crate::cpu::groups::<_,$width>(left.len(),true,|i|{
                    let a=read(left,i);
                    let b=if right.len()==1{<$lane>::splat(right[0].parts.as_ref()[0])}else{read(right,i)};
                    let c=match op{
                        Op::Add=>a+b,Op::Subtract=>a-b,Op::Multiply=>a*b,Op::Divide=>a/b
                    };
                    write(c)
                })
            }
            fn vector<D:Domain>(x:&mut [Scalar<D,Self>],y:&[Scalar<D,Self>],op:Op,scale:Option<Scalar<D,Self>>) -> usize {
                if D::COUNT==2 {return crate::cpu::complex::$complex::update(x,y,op,scale);}
                if x.len()<$width {return 0;}
                let rows=x.as_chunks_mut::<$width>().0;
                let read=|src:&[Scalar<D,Self>;$width]| <$lane>::from_array(std::array::from_fn(|j|src[j].parts.as_ref()[0]));
                let write=|dst:&mut [Scalar<D,Self>;$width],v:$lane| {
                    for (target,value) in dst.iter_mut().zip(v.to_array()){
                        target.parts.as_mut()[0]=value;
                    }
                };
                let binary=|a:$lane,b:$lane|match op{
                    Op::Add=>a+b,Op::Subtract=>a-b,Op::Multiply=>a*b,Op::Divide=>a/b
                };
                if let Some(k)=scale {
                    let factor=<$lane>::splat(k.parts.as_ref()[0]);
                    for (row,src) in rows.iter_mut().zip(y.as_chunks::<$width>().0){
                        write(row,read(row)+factor*read(src));
                    }
                }else if y.len()==1 {
                    let b=<$lane>::splat(y[0].parts.as_ref()[0]);
                    for row in rows.iter_mut(){write(row,binary(read(row),b));}
                }else{
                    for (row,src) in rows.iter_mut().zip(y.as_chunks::<$width>().0){
                        write(row,binary(read(row),read(src)));
                    }
                }
                rows.len()*$width
            }
            fn bits(v: $word) -> u128 {
                v.to_bits() as u128
            }
            fn decode(v: u128) -> $word {
                <$word>::from_bits(v as $raw)
            }
            fn apply(op: Op, x: $word, y: $word) -> Result<$word> {
                Ok(match op {
                    Op::Add => x + y,
                    Op::Subtract => x - y,
                    Op::Multiply => x * y,
                    Op::Divide => x / y,
                })
            }
        }
    };
}
floating!(F32, f32, u32, 8, 23, wide::f32x8, 8, single);
floating!(F64, f64, u64, 11, 52, wide::f64x4, 4, double);

/// Emulate one elementary operation on the short IEEE formats. Their largest significand
/// has 11 bits and their exponent range fits binary64 even for products of subnormals.
/// Decode exactly, compute one operation, then round back before the next operation.
/// This kernel is never used for binary128 or a finite-only format.
fn short_float(format: Format, op: Op, x: u128, y: u128) -> Result<u128> {
    use crate::encoding::convert;
    crate::runtime::used_emulation();
    let unpack = |bits| convert(bits, format, F64::FORMAT).map(|n| f64::from_bits(n as u64));
    let result = F64::apply(op, unpack(x)?, unpack(y)?)?;
    let Format::Binary {
        exponent, fraction, ..
    } = format
    else {
        unreachable!()
    };
    let inf = ((1u128 << exponent) - 1) << fraction;
    let maximum = unpack(inf - 1)?;
    if result.is_finite() && result.abs() > maximum {
        // Arithmetic overflows to infinity at the upper midpoint. Explicit conversion
        // instead rejects every out-of-range finite source before rounding.
        let spacing = maximum - unpack(inf - 2)?;
        let sign = u128::from(result.is_sign_negative()) << (format.bits() - 1);
        return Ok(sign
            | if result.abs() - maximum < spacing * 0.5 {
                inf - 1
            } else {
                inf
            });
    }
    convert(result.to_bits() as u128, F64::FORMAT, format)
}

// These encodings always allow bit-exact storage. Unsupported arithmetic fails explicitly.
macro_rules! encoded {
    ($name:ident,$raw:ty,$e:literal,$f:literal,$finite:literal) => {
        marker!(
            $name,
            Format::Binary {
                exponent: $e,
                fraction: $f,
                finite_only: $finite
            }
        );
        impl Kernel for $name {
            type Word = $raw;
            type Bits = $raw;
            fn from_bits(word: $raw) -> $raw {
                word
            }
            const ONE: $raw = ((1 << ($e - 1)) - 1) << $f;
            fn bits(v: $raw) -> u128 {
                v as u128
            }
            fn decode(v: u128) -> $raw {
                v as $raw
            }
            fn apply(op: Op, x: $raw, y: $raw) -> Result<$raw> {
                if !$finite && $e <= 8 {
                    return short_float(Self::FORMAT, op, Self::bits(x), Self::bits(y))
                        .map(Self::decode);
                }
                Err(Error::new(
                    op.name(),
                    Category::Unsupported,
                    Reason::NoKernel,
                    Self::NAME,
                ))
            }
        }
    };
}
encoded!(F8E4M3FN, u8, 4, 3, true);
encoded!(F8E5M2, u8, 5, 2, false);
encoded!(F16, u16, 5, 10, false);
encoded!(BF16, u16, 8, 7, false);
encoded!(F128, u128, 15, 112, false);

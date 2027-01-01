// Scalar ordering inside each dot product is independent of the grid size.
// One output per lane except normalize, which uses one lane per member.
using U = unsigned int;
using Error = unsigned long long;
#if EXPONENT
#include "short.cu"
#else
using W=Raw;
#endif
struct Value {
    W re;
#if COMPLEX
    W im;
#endif
};
// In a mixed-axis reduction, interleave the group and term digits to
// address the original logical tensor. The host validates both products.
struct Counter { U step; U gaps[15][2]; };
struct Axes { Counter group,term; };
__device__ __forceinline__ U offset(const Counter& c,U i) {
    U at=i*c.step;
    // Most tensors traverse at most two gaps per counter. Keep the
    // longer loop off this path and bound the compiled kernel size.
    #pragma unroll
    for (int g=0;g<2;g++) {
        const U period=c.gaps[g][0];
        if (!period) return at;
        at+=(i/period)*c.gaps[g][1];
    }
    #pragma unroll 1
    for (int g=2;c.gaps[g][0];g++) {
        at+=(i/c.gaps[g][0])*c.gaps[g][1];
    }
    return at;
}
__device__ __forceinline__ U position(const Axes& axes,U group,U term){
    return offset(axes.group,group)+offset(axes.term,term);
}
// The linear descriptor has no step. A tree always has at least two
// terms, so a mapped tree necessarily has a nonzero term stride.
__device__ __forceinline__ U tree_position(const Axes* axes,U group,U term,U k) {
    return axes && axes->term.step ? position(*axes,group,term) : group*k+term;
}
#if ENCODED
#include "encoded.cu"
#else
__device__ Value scalar(W real) {
    Value v={}; v.re=real; return v;
}
#if INTEGER
#include "integer.cu"
#else
// Match host arithmetic failures before a result can be returned.
__device__ bool infinite_component(W x) {
#if EXPONENT
    return (x.raw & (sign_bit - 1)) == infinity;
#else
    return isinf(x);
#endif
}
__device__ U domain_failure(U op, Value a, Value b) {
    if (op == 3 && b.re == W(0)
#if COMPLEX
        && b.im == W(0)
#endif
    ) return 2;
    if (op != 2) return 0;
    bool az = a.re == W(0), bz = b.re == W(0);
    bool ai = infinite_component(a.re), bi = infinite_component(b.re);
#if COMPLEX
    az |= a.im == W(0); bz |= b.im == W(0);
    ai |= infinite_component(a.im); bi |= infinite_component(b.im);
#endif
    return (az && bi) || (bz && ai) ? 6 : 0;
}
// Sign-only transforms preserve every payload bit, even for a
// signaling NaN. A floating negation can canonicalize a NaN.
#if EXPONENT
__device__ W flip_sign(W x) { return -x; }
#else
__device__ float flip_sign(float x) {
    return __uint_as_float(__float_as_uint(x) ^ 0x80000000u);
}
__device__ double flip_sign(double x) {
    return __longlong_as_double(__double_as_longlong(x) ^ 0x8000000000000000ull);
}
#endif
__device__ Value conjv(Value a) {
#if COMPLEX
    a.im=flip_sign(a.im);
#endif
    return a;
}
__device__ Value neg(Value a) {
    a.re=flip_sign(a.re);
    return conjv(a);
}
__device__ Value add(Value a,Value b) {
    a.re+=b.re;
#if COMPLEX
    a.im+=b.im;
#endif
    return a;
}
__device__ Value sub(Value a,Value b) {
    a.re-=b.re;
#if COMPLEX
    a.im-=b.im;
#endif
    return a;
}
__device__ Value mul(Value a,Value b) {
#if COMPLEX
    return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};
#else
    return {a.re*b.re};
#endif
}
__device__ Value divide(Value a,Value b) {
#if COMPLEX
#if EXPONENT
    W d=b.re*b.re+b.im*b.im;
    return {(a.re*b.re+a.im*b.im)/d,(a.im*b.re-a.re*b.im)/d};
#else
    const W s=fmax(fabs(b.re),fabs(b.im));
    if (s==0 || !isfinite(a.re) || !isfinite(a.im) || !isfinite(b.re) || !isfinite(b.im)) {
        W d=b.re*b.re+b.im*b.im;
        return {(a.re*b.re+a.im*b.im)/d,(a.im*b.re-a.re*b.im)/d};
    }
    const W u=b.re/s,v=b.im/s,d=u*u+v*v;
    const W m=fmax(fabs(a.re),fabs(a.im));
    const W mx=sizeof(W)==4 ? W(3.4028234663852886e38) : W(1.7976931348623157e308);
    if(s<1 && m<=(mx/W(4))*s) {
        W x=a.re/s,y=a.im/s;
        return {(x*u+y*v)/d,(y*u-x*v)/d};
    }
    const W f=m>mx/W(2) ? 2 : 1;
    const W x=a.re/f,y=a.im/f;
    W p=x*u+y*v,q=y*u-x*v;
    return s<1 ? Value{(p/d/s)*f,(q/d/s)*f}:Value{(p/s/d)*f,(q/s/d)*f};
#endif
#else
    return {a.re/b.re};
#endif
}
#endif
#include "local.cu"
#include "sampling.cu"
#include "determinant.cu"
#include "norm.cu"
#include "cartesian.cu"
#if !INTEGER && !EXPONENT
#include "extrema.cu"
#include "reduction.cu"
#include "product.cu"
#include "transpose.cu"
#endif
extern "C" __global__ void calculate(Value* a, const Value* b, Value* out, Error* fail,
                                    U n, U ny, U rows, U k, U cols, U op, const Axes axes, const Error* row_map, U width) {
#if INTEGER
    Arithmetic ar;
#elif !EXPONENT
    if ((op>=110 && op<=125) || op==312 || op==313) {
        reduction_tree(a,b,out,fail,rows,k,cols,op,nullptr);
        return;
    }
#endif
    if(op==26 && k>=3){
        determinant(a,out,fail,k);
        return;
    }
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
#ifdef WISHBONE_CARTESIAN
    if (op==30) {
        if(i>=rows)return;
        const U dim=cols-1;
        double r=0.0;
        for (U j=0;j<dim;++j) {
            const double x=a[i*k+j].re,y=a[i*k+dim+j].re,p=b[j].re;
            const double d=p==0.0 ? __dsub_rn(y,x) : wishbone_geometry_v1::nearest(x,y,p);
            out[i*cols+j].re=d;
            r=wishbone_distance_v1::combine(r,d);
        }
        out[i*cols+dim].re=r;
        return;
    }
#endif
    if(op<=3) {
        U j=ny==1?0:i;
        if(width)j=U(row_map[i/width])*width+(i%width);
        Value x=a[i],y=b[j];
#if !INTEGER
        U code=domain_failure(op,x,y);
        if(code){atomicMin(fail,(Error(i)<<8)|code);return;}
#endif
        out[i]=op==0?add(x,y):op==1?sub(x,y):op==2?mul(x,y):divide(x,y);
    }else if(op<=6) {
        out[i]=op==4?neg(a[i]):op==5?conjv(a[i]):a[i];
    }else if(op==7 || op==27) {
        U row=i/cols,col=i%cols,base=(row/rows)*k*cols;
        Value sum=scalar(0);
        const U start=(op==27?row%rows:row)*k;
        for(U j=0;j<k;j++){
#if !INTEGER && !EXPONENT
            if (cols > 1) {
                sum = multiply_add(a[start+j], b[base+j*cols+col], sum);
                continue;
            }
#endif
            sum=add(sum,mul(a[start+j],b[base+j*cols+col]));
#if INTEGER
            // The first failed output, then its first failed term. Both
            // indices are below 2^31 and the checked codes occupy two bits.
            if(ar.code){
                if(op==27)atomicMin(fail,(Error(i)<<8)|ar.code);
                else atomicMin(fail,(Error(i)<<33)|(Error(j)<<2)|ar.code);
                return;
            }
#endif
        }
        out[i]=sum;
    }else if(op<=9) {
        U batch=i/(rows*k);
        Value v=a[batch*rows*k+(i%rows)*k+((i/rows)%k)];
        out[i]=op==9?conjv(v):v;
    }else if(op<=13 || op>=210) {
        const bool mapped=op>=210;
        const U what=mapped?op-200:op;
        Value v=what==11?scalar(1):scalar(0);
        for(U j=0;j<k;j++){
            const U p=mapped?position(axes,i,j):i*k+j;
            Value x=a[p];
            if(what==10)v=add(v,x);
            else if(what==11)v=mul(v,x);
            else if(!j)v=x;
#if !INTEGER
            else if(isnan(x.re)||isnan(v.re)){atomicMin(fail,(Error(p)<<8)|4);return;}
#endif
            else if(what==12?x.re<v.re:x.re>v.re)v=x;
#if INTEGER
            if(ar.code){atomicMin(fail,(Error(p)<<8)|ar.code);return;}
#endif
        }
        out[i]=v;
#if !INTEGER && !EXPONENT
    }else if(op<=15) {
        if(op==15 && i>=n/k)return;
        W norm=0;
        for(U j=0;j<k;j++){
            Value x=a[i*k+j];
            norm=hypot(norm,x.re);
#if COMPLEX
            norm=hypot(norm,x.im);
#endif
        }
        if(op==14){reinterpret_cast<W*>(out)[i]=norm;return;}
        if(norm==0 || !isfinite(norm)){atomicMin(fail,(Error(i)<<8)|5);return;}
        for(U j=0;j<k;j++){
            Value x=a[i*k+j];x.re/=norm;
#if COMPLEX
            x.im/=norm;
#endif
            out[i*k+j]=x;
        }
#endif
    }else if(op<=18) {
        Value v=scalar(0);
        for(U j=0;j<k;j++){
            Value x=a[i*k+j],y=b[i*k+j];
            v=add(v,mul(op==17?conjv(x):x,op==18?conjv(y):y));
        }
        out[i]=v;
    }else if(op<=21){
        U row=i/cols;
        Value x=a[row],y=b[(row/rows)*cols+i%cols];
        out[i]=mul(op==20?conjv(x):x,op==21?conjv(y):y);
    }else if(op==22){
        U base=(i/3)*3, p=base+(i+1)%3,q=base+(i+2)%3;
        out[i]=sub(mul(a[p],b[q]),mul(a[q],b[p]));
    }else if(op==23){
        Value v=scalar(0);
        for(U j=0;j<k;j++)v=add(v,a[(i*k+j)*k+j]);
        out[i]=v;
    }else if(op==26) {
        if(k==1){out[i]=a[i];return;}
        const Value first=mul(a[4*i],a[4*i+3]);
        const Value second=mul(a[4*i+1],a[4*i+2]);
        out[i]=sub(first,second);
#if INTEGER
        if(ar.code)atomicMin(fail,(Error(4*i)<<8)|ar.code);
#endif
        return;
    }else if(op==24) {
        out[i]=a[i*k+i%k];
    }else {
        Value v=scalar(0);
        for(U j=0;j<k;j++){
            const U p=j*rows+i;
            v=add(v,a[p]);
#if INTEGER
            if(ar.code){atomicMin(fail,(Error(p)<<8)|ar.code);return;}
#endif
        }
        out[i]=v;
    }
#if INTEGER
    if(ar.code)atomicMin(fail,(Error(i)<<8)|ar.code);
#endif
}

// CSR arrives in logical row order. nnz and both dimensions fit signed
// 32-bit indices. A flat matrix coordinate and two status bits fit in u64.
extern "C" __global__ void ordered_csr(const U* offsets,const U* indices,
        const Value* values,const Value* x,Value* out,Error* fail,U rows,U cols){
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows)return;
#if INTEGER
    Arithmetic ar;
#endif
    Value sum=scalar(0);
    for(U j=offsets[i];j<offsets[i+1];j++){
        const U col=indices[j];
        sum=add(sum,mul(values[j],x[col]));
#if INTEGER
        if(ar.code){
            atomicMin(fail,((Error(i)*cols+col)<<2)|ar.code);
            return;
        }
#endif
    }
    out[i]=sum;
}
#endif

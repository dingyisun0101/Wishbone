// Checked operations in exactly one component dtype. Guard the operation
// before evaluating it so signed overflow never reaches the CUDA compiler.
struct Arithmetic {
    U code=0;
    __device__ W failure(U reason) {
        if (!code) code=reason;
        return W(0);
    }
    static constexpr UW sign=UW(1)<<(sizeof(W)*8-1);
    static constexpr W high=SIGNED ? W(sign-1) : W(~UW(0));
    static constexpr W low=SIGNED ? W(-high-1) : W(0);

    __device__ W plus(W a,W b) {
#if SIGNED
        if ((b>0 && a>high-b) || (b<0 && a<low-b)) return failure(1);
#else
        if (a>high-b) return failure(1);
#endif
        return W(a+b);
    }
    __device__ W minus(W a,W b) {
#if SIGNED
        if ((b>0 && a<low+b) || (b<0 && a>high+b)) return failure(1);
#else
        if (a<b) return failure(1);
#endif
        return W(a-b);
    }
    __device__ W times(W a,W b) {
#if SIGNED
        UW x=a<0 ? UW(UW(0)-UW(a)) : UW(a);
        UW y=b<0 ? UW(UW(0)-UW(b)) : UW(b);
        UW limit=(a<0)!=(b<0) ? sign : UW(high);
        if (y && x>limit/y) return failure(1);
#else
        if (b && a>high/b) return failure(1);
#endif
        return W(a*b);
    }
    __device__ W quotient(W a,W b) {
        if (!b) return failure(2);
#if SIGNED
        if (a==low && b==W(-1)) return failure(1);
#endif
        if (a%b) return failure(3);
        return W(a/b);
    }
    __device__ Value conjugate(Value a) {
#if COMPLEX
        a.im=minus(0,a.im);
#endif
        return a;
    }
    __device__ Value negate(Value a) {
        a.re=minus(0,a.re);
        return conjugate(a);
    }
    __device__ Value sum(Value a,Value b) {
        a.re=plus(a.re,b.re);
#if COMPLEX
        a.im=plus(a.im,b.im);
#endif
        return a;
    }
    __device__ Value difference(Value a,Value b) {
        a.re=minus(a.re,b.re);
#if COMPLEX
        a.im=minus(a.im,b.im);
#endif
        return a;
    }
    __device__ Value product(Value a,Value b) {
#if COMPLEX
        const W ac=times(a.re,b.re), bd=times(a.im,b.im);
        const W re=minus(ac,bd);
        const W ad=times(a.re,b.im), bc=times(a.im,b.re);
        return {re,plus(ad,bc)};
#else
        return {times(a.re,b.re)};
#endif
    }
    __device__ Value divide_by(Value a,Value b) {
#if COMPLEX
        const W cc=times(b.re,b.re), dd=times(b.im,b.im);
        const W norm=plus(cc,dd);
        const W ac=times(a.re,b.re), bd=times(a.im,b.im);
        const W re=quotient(plus(ac,bd),norm);
        const W bc=times(a.im,b.re), ad=times(a.re,b.im);
        return {re,quotient(minus(bc,ad),norm)};
#else
        return {quotient(a.re,b.re)};
#endif
    }
};
#define add ar.sum
#define sub ar.difference
#define mul ar.product
#define divide ar.divide_by
#define conjv ar.conjugate
#define neg ar.negate

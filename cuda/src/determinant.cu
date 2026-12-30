// Ordered elimination on a private device copy. Each matrix occupies one
// block. The row search and product retain the host's pivot and sign rules.
__device__ bool zero_value(Value v) {
    return v.re==0
#if COMPLEX
        && v.im==0
#endif
        ;
}
#if !INTEGER
__device__ Error pivot_bits(W x) {
#if EXPONENT
    return x.raw & (sign_bit-1);
#else
    if constexpr(sizeof(W)==4) return __float_as_uint(float(x))&0x7fffffffU;
    return Error(__double_as_longlong(double(x)))&0x7fffffffffffffffull;
#endif
}
__device__ Error pivot_size(Value v) {
    Error m=pivot_bits(v.re);
#if COMPLEX
    Error imag=pivot_bits(v.im);
    if(imag>m)m=imag;
#endif
    return m;
}
#endif
__device__ void determinant(Value* input,Value* out,Error* fail,U n) {
    const U batch=blockIdx.x, lane=threadIdx.x, base=batch*n*n;
    Value* a=input+base;
    __shared__ U pivot;
    __shared__ Value diagonal;
#if INTEGER
    Arithmetic ar;
    Value previous=scalar(1);
#else
    Value product=scalar(1);
#endif
    bool odd=false;
    for(U p=0;p<n-1;p++){
        if(lane==0) {
            U best=p;
            for(U i=p+1;i<n;i++){
#if INTEGER
                if(!zero_value(a[best*n+p]))break;
                if(!zero_value(a[i*n+p])){best=i;break;}
#else
                if(pivot_size(a[i*n+p])>pivot_size(a[best*n+p]))best=i;
#endif
            }
            pivot=best;
            diagonal=a[best*n+p];
        }
        __syncthreads();
        if(zero_value(diagonal)){
            if(lane==0)out[batch]=scalar(0);
            return;
        }
        if(pivot!=p){
            for(U j=p+lane;j<n;j+=blockDim.x){
                Value t=a[p*n+j];
                a[p*n+j]=a[pivot*n+j];
                a[pivot*n+j]=t;
            }
            odd=!odd;
        }
        __syncthreads();
        const U side=n-p-1;
#if !INTEGER
        if(lane==0)product=mul(product,diagonal);
#endif
        for(U index=lane;index<side*side;index+=blockDim.x) {
            const U i=p+1+index/side,j=p+1+index%side;
            const Value cell=a[i*n+j],upper=a[p*n+j],lower=a[i*n+p];
#if INTEGER
            const Value first=mul(diagonal,cell);
            const Value second=mul(upper,lower);
            const Value numerator=sub(first,second);
            a[i*n+j]=p ? divide(numerator,previous) : numerator;
            if(ar.code){
                atomicMin(fail,(Error(base+i*n+j)<<8)|ar.code);
                break;
            }
#else
            if(!zero_value(lower)) a[i*n+j]=sub(cell,mul(divide(lower,diagonal),upper));
#endif
        }
#if INTEGER
        previous=diagonal;
        if(__syncthreads_or(ar.code!=0))return;
#else
        __syncthreads();
#endif
    }
    if(lane==0) {
        Value v=a[n*n-1];
#if !INTEGER
        v=mul(product,v);
#endif
        out[batch]=odd ? sub(scalar(0),v) : v;
#if INTEGER
        if(ar.code)atomicMin(fail,(Error(base)<<8)|ar.code);
#endif
    }
}

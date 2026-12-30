// Selection and sign changes on E4M3FN and binary128. No intermediate
// floating representation, including for NaNs, signed zeros or subnormals.
constexpr W sign=W(1)<<(sizeof(W)*8-1);
constexpr W magnitude=sign-1;
__device__ bool unordered(W v){
    // E4M3FN has one NaN per sign. Binary128 has 112 explicit fraction bits.
    return sizeof(W)==1 ? (v&magnitude)==magnitude : (v&magnitude)>(sign-(W(1)<<(sizeof(W)==1?0:112)));
}
__device__ bool less(W a,W b){
    if(((a|b)&magnitude)==0)return false;
    const W ka=(a&sign)?W(~a):W(a|sign);
    const W kb=(b&sign)?W(~b):W(b|sign);
    return ka<kb;
}
extern "C" __global__ void calculate(Value* a,const Value*,Value* out,Error* fail,
    U n,U,U rows,U k,U,U op,const Axes axes,const Error*,U){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(op==12 || op==13 || op==212 || op==213){
        const bool mapped=op>=200;
        const bool minimum=op==12 || op==212;
        Value best=a[mapped?position(axes,i,0):i*k];
        for(U j=1;j<k;j++){
            const U p=mapped?position(axes,i,j):i*k+j;
            const Value next=a[p];
            if(unordered(next.re)||unordered(best.re)){
                atomicMin(fail,(Error(p)<<8)|4);
                return;
            }
            if(minimum?less(next.re,best.re):less(best.re,next.re))best=next;
        }
        out[i]=best;
        return;
    }
    U p=i;
    if(op==8 || op==9)p=(i/(rows*k))*rows*k+(i%rows)*k+((i/rows)%k);
    else if(op==24)p=i*k+i%k;
    Value v=a[p];
    if(op==4)v.re^=sign;
#if COMPLEX
    if(op==4 || op==5 || op==9)v.im^=sign;
#endif
    out[i]=v;
}

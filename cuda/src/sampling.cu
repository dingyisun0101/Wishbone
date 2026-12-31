// Version 1. Word order, rejection and midpoint grids mirror random/engine.rs
// and random/laws.rs. The host prepares addresses independently of placement.
#if !EXPONENT && !COMPLEX
struct PhiloxWords {
    U a,b,c,x,y;
    Error next;
    U block[4];
    __device__ U word(){
        const U lane=U(next)&3;
        if(!lane){
            U p=a,q=b,r=c,s=U(next>>2),k=x,l=y;
            #pragma unroll
            for(U round=0;round<10;++round){
                Error A=Error(p)*0xd2511f53u,B=Error(r)*0xcd9e8d57u;
                p=U(B>>32)^q^k; q=U(B);
                r=U(A>>32)^s^l; s=U(A);
                k+=0x9e3779b9u; l+=0xbb67ae85u;
            }
            block[0]=p; block[1]=q; block[2]=r; block[3]=s;
        }
        ++next;
        return block[lane];
    }
    __device__ Error bits(U width){
        if(width==0)return 0;
        Error n=word();
        if(width>32)n|=Error(word())<<32;
        return n&(~Error(0)>>(64-width));
    }
};
// The descriptor holds the Philox key, law number and two validated parameters.
extern "C" __global__ void sample_indexed(const U* pos,const Error* params,Value* out,Error* fail,U n){
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    pos+=3ull*i;
    PhiloxWords w={pos[0],pos[1],pos[2],U(params[0]),U(params[0]>>32),0,{}};
    const Error law=params[1],a=params[2],b=params[3];
    W value=0;
    if(law==2 && b<=64){
        value=W(w.bits(U(b))<a);
    }else if(law==1){
        const U width=b ? U(64-__clzll(b)) : 0;
        Error k;
        do{
            if(w.next+(width+31)/32>(1ull<<34)){
                atomicMin(fail,(Error(i)<<8)|1ull); return;
            }
            k=w.bits(width);
        }while(k>b);
#if INTEGER
        value=W(a+k);
#else
        value=W(a+k)*(sizeof(W)==4 ? W(0x1p-24) : W(0x1p-53));
#endif
#if !INTEGER
    }else if(law==3){
        const W mu=sizeof(W)==4 ? W(__uint_as_float(U(a))) : W(__longlong_as_double(a));
        const W sigma=sizeof(W)==4 ? W(__uint_as_float(U(b))) : W(__longlong_as_double(b));
        if(!sigma)value=mu;
        else{
            const U precision=sizeof(W)==4 ? 23 : 52;
            const W step=sizeof(W)==4 ? W(0x1p-23) : W(0x1p-52);
            const W u=(W(w.bits(precision))+W(0.5))*step;
            const W v=(W(w.bits(precision))+W(0.5))*step;
            const W z=sqrt(W(-2)*log(u))*cos(W(0x1.921fb54442d18p+2)*v);
            value=mu+sigma*z;
            if(!isfinite(value)){atomicMin(fail,(Error(i)<<8)|1ull);return;}
        }
#endif
    }else{atomicMin(fail,(Error(i)<<8)|1ull);return;}
    out[i].re=value;
}
#endif

// A sign, unsigned significand and power of two suffice for all component
// encodings. Conversion rounds once, including ties and subnormal results.
using U=unsigned int;
using Q=unsigned __int128;
using Byte=unsigned char;
struct Format {
    U bits, e, f;
    bool negative_allowed, finite;
    __device__ Format(U word):
        bits(word&255),e((word>>8)&255),f((word>>16)&255),
        negative_allowed(word&(1u<<24)),finite(word&(1u<<25)){}
};
__device__ Q mask(U n) { return ~Q(0)>>(128-n); }
__device__ int zeros(Q x) {
    return (x>>64)!=0 ? __clzll(x>>64) : 64+__clzll((unsigned long long)x);
}
__device__ bool above(Q x,int p,Q y,int q) {
    const int i=zeros(x),j=zeros(y);
    return p-i>q-j || (p-i==q-j && (x<<i)>(y<<j));
}
__device__ Q nearest(Q x,int power) {
    if(power>=0)return x<<power;
    U shift=-power;
    if(shift>128)return 0;
    const Q hi=shift==128?0:(x>>shift);
    const Q lo=x&mask(shift),halfway=Q(1)<<(shift-1);
    return hi+Q(lo>halfway || (lo==halfway && (hi&1)));
}
__device__ bool convert(Q v,Format a,Format b,Q& out) {
    bool negative=a.negative_allowed && (v>>(a.bits-1));
    Q x=v;
    int p=0;
    bool inf=false,nan_value=false;
    if(!a.e){
        if(negative)x=(-v)&mask(a.bits);
    }else{
        const U exp=U(v>>a.f)&U(mask(a.e));
        const Q frac=v&mask(a.f);
        if(exp==mask(a.e) && (!a.finite || frac==mask(a.f))){
            inf=frac==0;
            nan_value=frac!=0;
        }
        x=frac|(Q(exp!=0)<<a.f);
        p=int(exp?exp:1)-((1<<(a.e-1))-1)-int(a.f);
    }
    if(!b.e){
        if(inf||nan_value)return false;
        if(!x){out=0;return true;}
        if(!b.negative_allowed && negative)return false;
        const Q limit=!b.negative_allowed ? mask(b.bits) :
            (negative? Q(1)<<(b.bits-1) : mask(b.bits-1));
        if(above(x,p,limit,0))return false;
        Q value=nearest(x,p);
        out=negative?(-value)&mask(b.bits):value;
        return true;
    }
    const Q sign=Q(negative)<<(b.bits-1);
    const Q top=mask(b.e)<<b.f;
    if(inf){out=sign|top;return !b.finite;}
    if(nan_value){out=sign|top|(b.finite?mask(b.f):Q(1)<<(b.f-1));return true;}
    if(!x){out=sign;return true;}
    const int bias=(1<<(b.e-1))-1;
    const int max_exp=int(mask(b.e))-int(!b.finite)-bias;
    if(above(x,p,mask(b.f+1)-Q(b.finite),max_exp-int(b.f)))return false;
    const int e=max(127-zeros(x)+p,1-bias);
    const Q sig=nearest(x,p+int(b.f)-e);
    out=sign|((Q(e+bias-1)<<b.f)+sig);
    return true;
}
extern "C" __global__ void calculate(const Byte* src,Byte* dst,unsigned long long* failure,
                                     U n,U from,U to,const U* index,U rank,U parts) {
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    Format a(from),b(to);
    const U in=a.bits/8, out=b.bits/8;
    const auto base=(unsigned long long)i;
    auto source=base;
    if(index){
        U pos=i/parts;
        if(!rank) source=index[pos];
        else {
            source=0;
            for(U axis=0;axis<rank;axis++){
                const U extent=index[2ull*axis];
                source+=(unsigned long long)(pos%extent)*index[2ull*axis+1];
                pos/=extent;
            }
        }
        source=source*parts+i%parts;
    }
    // The driver aligns all data intervals. A gather of matching
    // encodings copies bits, including zero signs and NaN payloads.
    using U64 = unsigned long long;
    if (from == to) {
        if (in == 8) { reinterpret_cast<U64*>(dst)[base] = reinterpret_cast<const U64*>(src)[source]; return; }
        if (in == 4) { reinterpret_cast<U*>(dst)[base] = reinterpret_cast<const U*>(src)[source]; return; }
    }
    // Native instructions cover finite in-range components. The generic
    // converter below handles nonfinite values and rejects overflow before
    // rounding, even just above the largest finite binary32 value.
    if (a.e == 11 && b.e == 8 && b.f == 23) {
        const double value = reinterpret_cast<const double*>(src)[source];
        if (fabs(value) <= 0x1.fffffep127) {
            reinterpret_cast<float*>(dst)[base] = __double2float_rn(value);
            return;
        }
    }
    if (a.e == 8 && a.f == 23 && b.e == 11) {
        const float value = reinterpret_cast<const float*>(src)[source];
        if (!isnan(value)) {
            reinterpret_cast<double*>(dst)[base] = static_cast<double>(value);
            return;
        }
    }
    Q v=0,z=0;
    for(U j=0;j<in;j++)v|=Q(src[source*in+j])<<(8*j);
    if(from==to)z=v;
    else if(!convert(v,a,b,z)){
        atomicMin(failure,base);
        return;
    }
    for(U j=0;j<out;j++)dst[base*out+j]=Byte(z>>(8*j));
}

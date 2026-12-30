// The original payload stays in its declared encoding. Arithmetic follows
// the host's one elementary operation, one round-to-nearest-even contract.
// All finite short operands, including subnormals, decode exactly in binary64.
constexpr U bias=(1U<<(EXPONENT-1))-1;
constexpr U hidden=1U<<FRACTION;
constexpr U sign_bit=1U<<(EXPONENT+FRACTION);
constexpr U infinity=sign_bit-hidden;

__device__ double power2(int exponent) {
    return __longlong_as_double((long long)(exponent+1023)<<52);
}
__device__ double unpack(Raw raw) {
    const U mag=raw&(sign_bit-1);
    const U exp=mag>>FRACTION;
    const U f=mag&(hidden-1);
    double d;
    if(mag>=infinity) d=__longlong_as_double(0x7ff0000000000000ull | (f?1ull<<51:0));
    else d=double(exp?hidden+f:f)*power2(int(exp?exp:1)-int(bias)-FRACTION);
    return raw&sign_bit ? -d : d;
}
__device__ Raw pack(double d) {
    const Error bits=__double_as_longlong(d);
    const U sign=(bits>>63) ? sign_bit : 0;
    const int exp=int((bits>>52)&2047)-1023;
    if(exp>int(bias))return Raw(sign|infinity|(isnan(d)?hidden/2:0));
    const int normal=max(exp,1-int(bias));
    const U significand=__double2uint_rn(fabs(d)*power2(FRACTION-normal));
    // Rounding the top significand can carry into the exponent, including
    // from a subnormal to the least normal value or into infinity.
    return Raw(sign | (U(normal+int(bias)-1)*hidden+significand));
}

struct Small {
    Raw raw;
    __device__ Small()=default;
    __device__ Small(int x):raw(pack(double(x))){}
    __device__ static Small from_bits(Raw v) {
        Small result;
        result.raw=v;
        return result;
    }
    __device__ Small operator-()const{return from_bits(raw^sign_bit);}
    __device__ Small operator+(Small b)const{return from_bits(pack(unpack(raw)+unpack(b.raw)));}
    __device__ Small operator-(Small b)const{return from_bits(pack(unpack(raw)-unpack(b.raw)));}
    __device__ Small operator*(Small b)const{return from_bits(pack(unpack(raw)*unpack(b.raw)));}
    __device__ Small operator/(Small b)const{return from_bits(pack(unpack(raw)/unpack(b.raw)));}
    __device__ void operator+=(Small b){*this=*this+b;}
    __device__ void operator-=(Small b){*this=*this-b;}
    __device__ bool operator==(Small b)const{return unpack(raw)==unpack(b.raw);}
    __device__ bool operator<(Small b)const{return unpack(raw)<unpack(b.raw);}
    __device__ bool operator>(Small b)const{return unpack(raw)>unpack(b.raw);}
};
static_assert(sizeof(Small)==sizeof(Raw),"short component width");
__device__ bool isnan(Small x){return (x.raw&(sign_bit-1))>infinity;}
using W=Small;

#pragma once
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#ifdef __CUDACC__
#define NRT_HD __host__ __device__
#else
#define NRT_HD
#endif
namespace flash::dsp {
struct Biquad {
    float b0,b1,b2,a1,a2;
};
struct Delay { float z1=0,z2=0; };
struct Config {
    Biquad hp,lp;
    float alpha, threshold, floor;
    unsigned refractory;
};
struct State { Delay hp,lp; float power=0; unsigned hold=0; };
struct Sample { float signal, power; unsigned spike; };
// RBJ bilinear-transform Butterworth section (Q = 1/sqrt(2)).
inline Biquad design(float fs,float fc,bool highpass) {
    if (!(std::isfinite(fs)&&std::isfinite(fc)&&fs>0&&fc>0&&fc<fs/2))
        throw std::invalid_argument("invalid cutoff");
    constexpr double pi=3.14159265358979323846;
    const double w=2*pi*fc/fs,c=std::cos(w),a=std::sin(w)/std::sqrt(2.0),d=1+a;
    const double b=highpass?(1+c)/2:(1-c)/2;
    return {float(b/d),float((highpass?-2:2)*b/d),float(b/d),float(-2*c/d),float((1-a)/d)};
}
inline Config config(float fs=30000,float low=300,float high=3000) {
    if (!(low<high)) throw std::invalid_argument("invalid passband");
    return {design(fs,low,true),design(fs,high,false),float(-std::expm1(-1.0/(fs*.05))),5.f,1e-4f,unsigned(std::ceil(fs*.001))};
}
NRT_HD inline float section(float x,Biquad b,Delay& d) {
    const float y=b.b0*x+d.z1;
    d.z1=b.b1*x-b.a1*y+d.z2;
    d.z2=b.b2*x-b.a2*y;
    return y;
}
// Threshold against previous noise power; winsorize the noise estimator to limit spike bias.
NRT_HD inline Sample step(float x,const Config& c,State& s) {
    const float y=section(section(x,c.hp,s.hp),c.lp,s.lp);
    const float base=s.power>c.floor?s.power:c.floor;
    const float square=y*y;
    const unsigned spike=(s.hold==0 && y<0 && square>c.threshold*c.threshold*base);
    if (s.hold) --s.hold;
    if (spike) s.hold=c.refractory;
    const float clip=9.f*base;
    s.power=base+c.alpha*((square<clip?square:clip)-base);
    return {y,s.power,spike};
}
// Input and output are time-major [sample][channel]. State survives frame boundaries.
class Frontend {
    Config cfg_; std::vector<State> state_;
public:
    explicit Frontend(std::size_t channels,Config cfg=config()):cfg_(cfg),state_(channels) {
        if (!channels) throw std::invalid_argument("zero channels");
    }
    void process(const float* in,Sample* out,std::size_t frames) {
        for(std::size_t t=0;t<frames;++t) for(std::size_t ch=0;ch<state_.size();++ch) {
            const auto i=t*state_.size()+ch;
            out[i]=step(in[i],cfg_,state_[ch]);
        }
    }
};
} // namespace flash::dsp
#undef NRT_HD

#include "dsp.hpp"
#include "runtime.hpp"
#include <chrono>
#include <iostream>
#include <random>
int main(int argc,char** argv) {
    using namespace flash::dsp;
    const size_t repeats=argc>1?std::stoull(argv[1]):2000;
    if (!repeats || repeats>1000000) return 1;
    constexpr size_t channels=1024, samples=32;
    std::vector<float> x(channels*samples);
    std::vector<Sample> y(x.size());
    std::mt19937 rng(42); std::normal_distribution<float> noise(0,.1f);
    for(auto& v:x) v=noise(rng);
    for(size_t c=0;c<channels;c+=37) x[12*channels+c]-=3.f;
    Frontend dsp(channels);
    for(int i=0;i<100;++i) dsp.process(x.data(),y.data(),samples);
    std::vector<double> timings; timings.reserve(repeats);
    unsigned long long events=0;
    for(size_t i=0;i<repeats;++i) {
        auto start=std::chrono::steady_clock::now();
        dsp.process(x.data(),y.data(),samples);
        auto end=std::chrono::steady_clock::now();
        timings.push_back(std::chrono::duration<double,std::micro>(end-start).count());
        for(auto s:y) events+=s.spike;
    }
    std::cout<<"metric,value\nchannels,"<<channels<<"\nsamples_per_channel,"<<samples<<"\niterations,"<<repeats<<"\n";
    for(double p:{.5,.99,.999}) std::cout<<"cpu_dsp_p"<<p*100<<"_us,"<<flash::quantile(timings,p)<<'\n';
    std::cout<<"events,"<<events<<'\n';
}

#include "dsp.hpp"
#include <iostream>
#include <random>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed: " #x << '\n'; return 1; } } while(false)
int main() {
    using namespace flash::dsp;
    constexpr size_t n=30000, ch=3;
    std::vector<float> x(n*ch);
    for(size_t t=0;t<n;++t) {
        for(size_t k=0;k<ch;++k) x[t*ch+k]=std::sin(6.28318530718*(k==0?30:k==1?1000:10000)*t/30000.);
    }
    std::vector<Sample> a(x.size()),b(x.size());
    Frontend whole(ch),split(ch); whole.process(x.data(),a.data(),n);
    split.process(x.data(),b.data(),123); split.process(x.data()+123*ch,b.data()+123*ch,n-123);
    double energy[ch]={};
    for(size_t i=0;i<x.size();++i) {
        CHECK(a[i].signal==b[i].signal && a[i].power==b[i].power && a[i].spike==b[i].spike);
        if(i/ch>1000) energy[i%ch]+=a[i].signal*a[i].signal;
    }
    CHECK(energy[1]>100*energy[0] && energy[1]>100*energy[2]);
    Config c=config(); c.hp=c.lp={1,0,0,0,0}; c.refractory=3;
    State s; CHECK(step(-10,c,s).spike==1);
    for(int i=0;i<3;++i) CHECK(step(-10,c,s).spike==0);
    CHECK(step(-10,c,s).spike==1);
    State zero; for(int i=0;i<10000;++i) CHECK(step(0,config(),zero).spike==0);
    bool invalid=false; try { config(30000,3000,300); } catch(const std::invalid_argument&) { invalid=true; } CHECK(invalid);
    std::cout<<"DSP tests passed: streaming invariance, frequency response, refractory period, silence, validation\n";
}

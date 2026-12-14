#include "runtime.hpp"
#include <iostream>
#define CHECK(x) do { if (!(x)) { std::cerr << "failed: " #x << '\n'; return 1; } } while (false)
int main() {
    using namespace flash;
    Ring<int> r(2); r.push(1); r.push(2); r.push(3);
    CHECK(r.size()==2 && r.recent(0)==3 && r.recent(1)==2);
    bool caught=false; try { r.recent(2); } catch (const std::out_of_range&) { caught=true; } CHECK(caught);
    Weights w{}; w[2]=3; CHECK(project({{2,2}},w)==6);
    Shadow s(w); Frame f{{2,2}}; s.adapt(f,10,.5f);
    CHECK(s.version()==1 && s.decode(f)>6 && s.decode(f)<10);
    std::vector<Job> jobs{{0,0,100,5},{1,0,4,2}};
    auto fifo=schedule(jobs,Policy::fifo), edf=schedule(jobs,Policy::edf);
    CHECK(fifo[1].missed && !edf[0].missed && edf[0].id==1);
    CHECK(quantile({1,2,3,4},.5)==2 && quantile({1,2,3,4},.9999)==4);
    CHECK(schedule({},Policy::edf).empty());
    std::cout << "runtime tests passed\n";
}

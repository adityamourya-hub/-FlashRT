#include "runtime.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <string>

int main(int argc, char** argv) {
    using namespace flash;
    const std::size_t n = argc > 1 ? std::stoull(argv[1]) : 100000;
    if (!n || n > 10000000) { std::cerr << "frames must be in [1, 10000000]\n"; return 1; }
    std::mt19937 rng(42);
    std::bernoulli_distribution spike(.05), burst(.005);
    std::normal_distribution<float> amp(0, 1);
    Weights truth{}, initial{};
    for (auto& w : truth) w = amp(rng) * .1f;
    Shadow shadow(initial);
    Ring<float> history(256);
    Frame f; f.reserve(channels);
    std::vector<double> timings; timings.reserve(n);
    std::vector<Job> jobs; jobs.reserve(n);
    double adaptive_loss = 0, static_loss = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == n / 2) for (auto& w : truth) w += amp(rng) * .05f;
        f.clear();
        for (std::size_t c = 0; c < channels; ++c) if (spike(rng))
            f.push_back({static_cast<std::uint16_t>(c), amp(rng) * (burst(rng) ? 20.f : 1.f)});
        const auto t0 = std::chrono::steady_clock::now();
        const float y = shadow.decode(f); history.push(y);
        const auto t1 = std::chrono::steady_clock::now();
        timings.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        const float target = project(f, truth);
        adaptive_loss += (target-y)*(target-y);
        static_loss += target*target;
        shadow.adapt(f, target, .3f);
        // Deliberately synthetic contention: alternating deadline classes in bursts.
        const std::uint64_t release = (i/16)*15000;
        jobs.push_back({i, release, release + (i%4==0 ? 3000 : 15000), 500 + rng()%650});
    }
    std::cout << "metric,value\nframes," << n << "\n";
    for (auto p : {.5, .99, .9999}) std::cout << "cpu_projection_p" << p*100 << "_us," << quantile(timings,p) << '\n';
    std::cout << "adaptive_mse," << adaptive_loss/n << "\nstatic_mse," << static_loss/n << '\n';
    for (auto policy : {Policy::fifo, Policy::edf}) {
        auto out = schedule(jobs, policy);
        std::vector<double> lat; lat.reserve(n); std::size_t misses = 0;
        for (auto o : out) { lat.push_back(o.latency); misses += o.missed; }
        auto name = policy == Policy::fifo ? "fifo" : "edf";
        std::cout << name << "_sim_p99.99_us," << quantile(lat,.9999) << '\n'
                  << name << "_sim_miss_ratio," << double(misses)/n << '\n';
    }
}

#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>

namespace flash {
constexpr std::size_t channels = 1024;
struct Spike { std::uint16_t channel; float value; };
using Frame = std::vector<Spike>;
using Weights = std::array<float, channels>;

// All slots are allocated before the stream starts. The caller owns synchronization.
template<class T> class Ring {
    std::vector<T> slots_;
    std::size_t head_ = 0, size_ = 0;
public:
    explicit Ring(std::size_t capacity): slots_(capacity) {
        if (!capacity) throw std::invalid_argument("zero capacity");
    }
    void push(const T& item) {
        slots_[head_] = item;
        head_ = (head_ + 1) % slots_.size();
        size_ = std::min(size_ + 1, slots_.size());
    }
    const T& recent(std::size_t offset) const {
        if (offset >= size_) throw std::out_of_range("history");
        return slots_[(head_ + slots_.size() - 1 - offset) % slots_.size()];
    }
    std::size_t size() const { return size_; }
};

inline float project(const Frame& frame, const Weights& weights) {
    float y = 0;
    for (const auto& s : frame) {
        if (s.channel >= channels) throw std::out_of_range("channel");
        y += s.value * weights[s.channel];
    }
    return y;
}

// A small, serialized reference for publication semantics. Not lock-free.
class Shadow {
    std::array<Weights, 2> buffers_{};
    unsigned active_ = 0;
    std::uint64_t version_ = 0;
    mutable std::mutex mutex_;
public:
    explicit Shadow(const Weights& w) { buffers_[0] = buffers_[1] = w; }
    float decode(const Frame& f) const {
        std::lock_guard lock(mutex_);
        return project(f, buffers_[active_]);
    }
    void adapt(const Frame& f, float target, float rate) {
        std::lock_guard lock(mutex_);
        const auto next = 1 - active_;
        buffers_[next] = buffers_[active_];
        const float error = target - project(f, buffers_[active_]);
        float norm = 1e-3f;
        for (const auto& s : f) norm += s.value * s.value;
        for (const auto& s : f) buffers_[next][s.channel] += rate * error * s.value / norm;
        active_ = next;
        ++version_;
    }
    std::uint64_t version() const { std::lock_guard lock(mutex_); return version_; }
};

struct Job { std::uint64_t id, release, deadline, service; };
struct Outcome { std::uint64_t id, latency; bool missed; };
enum class Policy { fifo, edf };
// Non-preemptive, single-server discrete-event reference; time units are microseconds.
inline std::vector<Outcome> schedule(std::vector<Job> jobs, Policy policy) {
    for (const auto& j : jobs) if (j.deadline < j.release || !j.service)
        throw std::invalid_argument("invalid job");
    std::sort(jobs.begin(), jobs.end(), [](auto a, auto b) {
        return a.release == b.release ? a.id < b.id : a.release < b.release;
    });
    auto order = [policy](const Job& a, const Job& b) {
        const auto ka = policy == Policy::edf ? a.deadline : a.release;
        const auto kb = policy == Policy::edf ? b.deadline : b.release;
        return ka == kb ? a.id > b.id : ka > kb;
    };
    std::priority_queue<Job, std::vector<Job>, decltype(order)> ready(order);
    std::vector<Outcome> out; out.reserve(jobs.size());
    std::size_t i = 0; std::uint64_t now = 0;
    while (i < jobs.size() || !ready.empty()) {
        if (ready.empty() && i < jobs.size()) now = std::max(now, jobs[i].release);
        while (i < jobs.size() && jobs[i].release <= now) ready.push(jobs[i++]);
        auto j = ready.top(); ready.pop();
        if (j.service > std::numeric_limits<std::uint64_t>::max() - now)
            throw std::overflow_error("clock overflow");
        now += j.service;
        out.push_back({j.id, now - j.release, now > j.deadline});
    }
    return out;
}
inline double quantile(std::vector<double> values, double p) {
    if (values.empty() || !(p > 0 && p <= 1)) throw std::invalid_argument("quantile");
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(std::ceil(p * values.size())) - 1];
}
} // namespace flash

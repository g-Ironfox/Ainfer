#include "ainfer/kernels.h"
#include "ainfer/quant.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace ainfer {
ThreadPool::ThreadPool(size_t threads) {
    if (threads < 1 || threads > 256) throw std::invalid_argument("threads must be between 1 and 256");
    workers_.reserve(threads-1);
    try { for (size_t i = 1; i < threads; ++i) workers_.emplace_back([this,i] { worker(i); }); }
    catch (...) {
        { std::lock_guard lock(mutex_); stop_ = true; }
        start_.notify_all(); for (auto& w : workers_) w.join(); throw;
    }
}
ThreadPool::~ThreadPool() {
    { std::lock_guard lock(mutex_); stop_ = true; }
    start_.notify_all(); for (auto& w : workers_) w.join();
}
void ThreadPool::worker(size_t id) {
    size_t seen = 0;
    for (;;) {
        std::unique_lock lock(mutex_);
        start_.wait(lock, [&] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_; auto n = count_; auto job = job_; auto total = size();
        lock.unlock(); job(n*id/total, n*(id+1)/total); lock.lock();
        if (--remaining_ == 0) done_.notify_one();
    }
}
void ThreadPool::parallel_for(size_t count, std::function<void(size_t, size_t)> fn) {
    if (workers_.empty() || count < size()) { fn(0,count); return; }
    {
        std::lock_guard lock(mutex_);
        count_ = count; job_ = fn; remaining_ = workers_.size(); ++epoch_;
    }
    start_.notify_all(); fn(0,count/size());
    std::unique_lock lock(mutex_); done_.wait(lock,[&] { return remaining_ == 0; });
    job_ = {};
}
void matvec(const Tensor& w, std::span<const float> x, std::span<float> y, ThreadPool& pool) {
    if (w.shape.size() != 2 || w.shape[0] != x.size() || w.shape[1] != y.size()) throw std::invalid_argument("matvec shape mismatch: " + w.name);
    pool.parallel_for(y.size(),[&](size_t b,size_t e) { for (size_t r = b; r < e; ++r) y[r] = dot_row(w,r,x.data()); });
}
void rms_norm(std::span<const float> x, std::span<const float> w, float eps, std::span<float> y) {
    if (x.empty() || w.size() != x.size() || y.size() != x.size()) throw std::invalid_argument("rms_norm shape mismatch");
    double square_sum = 0;
    for (float v : x) square_sum += double(v)*v;
    float scale = 1.0f / std::sqrt(float(square_sum / double(x.size())) + eps);
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * w[i];
}
void rope(std::span<float> x, size_t heads, size_t dim, size_t rot, size_t pos, double base) {
    if (x.size() != heads*dim || !rot || rot > dim || rot%2 || base <= 0) throw std::invalid_argument("rope shape mismatch");
    for (size_t j = 0; j < rot; j += 2) {
        double angle = double(pos) * std::pow(base, -double(j)/double(rot));
        float c = float(std::cos(angle)), s = float(std::sin(angle));
        for (size_t h = 0; h < heads; ++h) {
            size_t i = h*dim+j; float a = x[i], b = x[i+1];
            x[i] = a*c-b*s; x[i+1] = a*s+b*c;
        }
    }
}
void softmax(std::span<float> x) {
    if (x.empty()) throw std::invalid_argument("empty softmax");
    float maximum = *std::max_element(x.begin(),x.end());
    double sum = 0;
    for (float& v : x) { v = std::exp(v-maximum); sum += v; }
    for (float& v : x) v /= float(sum);
}
void attention(std::span<const float> q, std::span<const float> k, std::span<const float> v,
               size_t heads, size_t kv_heads, size_t dim, size_t tokens,
               std::span<float> out, ThreadPool& pool) {
    size_t width = kv_heads*dim;
    if (!heads || !kv_heads || heads%kv_heads || !dim || !tokens || q.size()!=heads*dim || out.size()!=q.size() || k.size()!=tokens*width || v.size()!=k.size()) throw std::invalid_argument("attention shape mismatch");
    pool.parallel_for(heads,[&](size_t b,size_t e) {
        std::vector<float> scores(tokens);
        float scale = 1.0f/std::sqrt(float(dim));
        for (size_t h = b; h < e; ++h) {
            size_t kh = h/(heads/kv_heads);
            for (size_t t = 0; t < tokens; ++t) {
                float sum = 0;
                for (size_t j = 0; j < dim; ++j) sum += q[h*dim+j] * k[t*width+kh*dim+j];
                scores[t] = sum*scale;
            }
            softmax(scores);
            auto dest = out.subspan(h*dim,dim); std::fill(dest.begin(),dest.end(),0.0f);
            for (size_t t = 0; t < tokens; ++t) {
                const float* value = v.data()+t*width+kh*dim;
                for (size_t j = 0; j < dim; ++j) dest[j] += scores[t]*value[j];
            }
        }
    });
}
} // namespace ainfer

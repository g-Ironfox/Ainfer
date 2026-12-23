#pragma once
#include "ainfer/gguf.h"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <span>
#include <thread>
#include <vector>
namespace ainfer {
class ThreadPool {
public:
    explicit ThreadPool(size_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;
    void parallel_for(size_t count, std::function<void(size_t, size_t)> fn);
    size_t size() const { return workers_.size() + 1; }
private:
    void worker(size_t id);
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::function<void(size_t, size_t)> job_;
    size_t count_ = 0, remaining_ = 0, epoch_ = 0;
    bool stop_ = false;
};
struct MatVecOutput {
    const Tensor* weight = nullptr;
    std::span<float> output;
};
struct BatchMatVecOutput {
    const Tensor* weight = nullptr;
    std::span<float> output; // token-major: [batch, output_rows]
};
void matvec(const Tensor& weight, std::span<const float> input, std::span<float> output, ThreadPool& pool);
// Run several output projections with one thread-pool dispatch. All tasks share input.
void matvec_fused(std::span<const MatVecOutput> tasks, std::span<const float> input, ThreadPool& pool);
void quantize_int8(std::span<const float> input, std::span<int8_t> quantized, std::span<float> scales,
                   std::span<int32_t> sum16 = {});
void matvec_int8_quantized(const Tensor& weight, std::span<const int8_t> quantized, std::span<const float> scales,
                           std::span<const int32_t> sum16, std::span<float> output, ThreadPool& pool);
void matmul_int8_quantized_batch_fused(std::span<const BatchMatVecOutput> tasks,
    size_t batch, size_t input_width, std::span<const int8_t> quantized,
    std::span<const float> scales, std::span<const int32_t> sum16, ThreadPool& pool);
// Quantize a float batch into caller-owned scratch and immediately run its fused
// INT8 projections. Scratch uses compact [batch, input_width] packing.
void matmul_int8_batch_fused(std::span<const BatchMatVecOutput> tasks,
    size_t batch, size_t input_width, std::span<const float> input,
    std::span<int8_t> quantized, std::span<float> scales,
    std::span<int32_t> sum16, ThreadPool& pool);
void matvec_int8_quantized_fused(std::span<const MatVecOutput> tasks,
                                  std::span<const int8_t> quantized, std::span<const float> scales,
                                  std::span<const int32_t> sum16, ThreadPool& pool, size_t rows_per_tile = 2);
inline void matvec_int8_quantized(const Tensor& weight, std::span<const int8_t> quantized,
                                  std::span<const float> scales, std::span<float> output, ThreadPool& pool) {
    matvec_int8_quantized(weight, quantized, scales, {}, output, pool);
}
void matvec_int8(const Tensor& weight, std::span<const float> input, std::span<float> output, ThreadPool& pool);
void rms_norm(std::span<const float> x, std::span<const float> weight, float eps, std::span<float> y);
// GGUF Nanbeige Q/K rows have been permuted into adjacent-pair RoPE order.
void rope(std::span<float> x, size_t heads, size_t head_dim, size_t rot_dim, size_t position, double base);
void softmax(std::span<float> x);
struct AttentionDetails {
    std::vector<float> raw_scores, probabilities;
    double score_ms=0, softmax_ms=0, weighted_sum_ms=0;
};
void attention(std::span<const float> q, std::span<const float> keys, std::span<const float> values,
               size_t heads, size_t kv_heads, size_t head_dim, size_t tokens,
               std::span<float> out, ThreadPool& pool, AttentionDetails* details = nullptr,
               std::span<float> score_scratch = {});
} // namespace ainfer

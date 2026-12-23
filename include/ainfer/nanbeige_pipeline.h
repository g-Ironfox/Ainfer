#pragma once
#include "ainfer/pipeline.h"
#include "ainfer/kernels.h"
#include <fstream>
namespace ainfer {
struct ModelConfig {
    size_t hidden, layers, loops, heads, kv_heads, head_dim, rope_dim, intermediate, vocab;
    size_t trained_context;
    float eps;
    double rope_base;
    bool skip_loop_norm;
};

ModelConfig read_config(const Gguf& file);
class NanbeigePipeline final : public InferencePipeline {
public:
    NanbeigePipeline(const Gguf& file, size_t context, size_t threads, const std::filesystem::path& trace = {});
    const PipelineInfo& info() const override { return info_; }
    const ModelConfig& config() const { return cfg_; }
    size_t position() const override { return position_; }
    size_t context() const override { return context_; }
    size_t kv_bytes() const override;
    void reset() override;
    void set_profile(Profile* profile) override;
    void configure(const PipelineOptions& options) override;
    void set_int8_matvec(bool enabled) { int8_matvec_ = enabled; }
    void set_int8_rows_per_tile(size_t rows) { if (rows != 2 && rows != 4) throw std::invalid_argument("INT8 rows per tile must be 2 or 4"); int8_rows_per_tile_ = rows; }
    void set_explain(Explain* explanation) override { explain_ = explanation; }
    // Every token updates all logical-layer caches. Only the last prompt token needs logits.
    const std::vector<float>& forward(int token, bool compute_logits = true) override;
    bool supports_batched_prefill() const override;
    const std::vector<float>& forward_batch(std::span<const int> tokens) override;
private:
    struct Layer {
        const Tensor *q, *k, *v, *o, *gate, *up, *down;
        std::vector<float> attn_norm, ffn_norm;
    };
    struct Cache { std::vector<float> keys, values; };
    void trace(const char* name, int layer, std::span<const float> values);
    const Gguf& file_;
    ModelConfig cfg_;
    PipelineInfo info_;
    size_t context_, position_ = 0;
    ThreadPool pool_;
    std::vector<Layer> layers_;
    std::vector<Cache> caches_;
    std::vector<float> output_norm_;
    const Tensor *embedding_, *output_;
    std::vector<float> x_, norm_, q_, k_, v_, attn_, projection_, gate_, up_, logits_;
    std::vector<int8_t> int8_quant_;
    std::vector<float> int8_scales_;
    // Sum of every 16 quantized activation values; reused by Q4_K/Q6_K zero-point correction.
    std::vector<int32_t> int8_sum16_;
    const float* int8_cached_input_ = nullptr;
    size_t int8_cached_size_ = 0;
    bool int8_cache_valid_ = false;
    std::ofstream trace_;
    Profile* profile_ = nullptr;
    bool int8_matvec_ = false;
    size_t int8_rows_per_tile_ = 2;
    Explain* explain_ = nullptr; // Caller owns the logger; arithmetic stays identical.
};
using Model = NanbeigePipeline; // Source compatibility for existing Nanbeige tests/tools.
} // namespace ainfer

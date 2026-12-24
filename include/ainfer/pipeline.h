#pragma once
#include "ainfer/gguf.h"
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace ainfer {
class Explain;
class Profile;
struct PipelineInfo {
    std::string architecture;
    size_t hidden = 0, layers = 0, loops = 1, heads = 0, kv_heads = 0, head_dim = 0, vocab = 0;
    size_t trained_context = 0;
};
struct PipelineOptions {
    bool int8_matvec = false;
    size_t int8_rows_per_tile = 2;
    bool demand_paging = false;
};
enum class PipelineFamily { nanbeige, qwen35, minicpm5_moe, lfm2moe, unsupported };
PipelineFamily detect_pipeline_family(const Gguf& file);
class InferencePipeline {
public:
    virtual ~InferencePipeline() = default;
    virtual const PipelineInfo& info() const = 0;
    virtual size_t position() const = 0;
    virtual size_t context() const = 0;
    virtual size_t kv_bytes() const = 0;
    virtual void reset() = 0;
    virtual void set_profile(Profile* profile) = 0;
    virtual void configure(const PipelineOptions& options) = 0;
    virtual void set_explain(Explain* explanation) = 0;
    virtual const std::vector<float>& forward(int token, bool compute_logits = true) = 0;
    virtual bool supports_batched_prefill() const = 0;
    virtual const std::vector<float>& forward_batch(std::span<const int> tokens) = 0;
};
std::unique_ptr<InferencePipeline> create_pipeline(const Gguf& file, size_t context, size_t threads,
                                                   const std::filesystem::path& trace = {});
} // namespace ainfer

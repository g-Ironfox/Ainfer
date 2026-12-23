#pragma once
#include "ainfer/pipeline.h"
#include "ainfer/kernels.h"
#include <fstream>
namespace ainfer {
struct Qwen35Config {
    size_t hidden=0, layers=0, heads=0, kv_heads=0, head_dim=0, rope_dim=0;
    size_t intermediate=0, vocab=0, trained_context=0;
    size_t ssm_conv_kernel=0, ssm_state_size=0, ssm_group_count=0, ssm_time_step_rank=0, ssm_inner_size=0;
    size_t full_attention_interval=0;
    float eps=0;
    double rope_base=0;
};
Qwen35Config read_qwen35_config(const Gguf& file);
class Qwen35Pipeline final : public InferencePipeline {
public:
    Qwen35Pipeline(const Gguf& file,size_t context,size_t threads,const std::filesystem::path& trace={});
    const PipelineInfo& info() const override { return info_; }
    size_t position() const override { return position_; }
    size_t context() const override { return context_; }
    size_t kv_bytes() const override;
    void reset() override;
    void set_profile(Profile* profile) override;
    void configure(const PipelineOptions& options) override;
    void set_explain(Explain* explanation) override { explain_=explanation; }
    const std::vector<float>& forward(int token,bool compute_logits=true) override;
    bool supports_batched_prefill() const override { return true; }
    const std::vector<float>& forward_batch(std::span<const int>) override;
private:
    struct Layer {
        bool linear=false;
        const Tensor *attn_norm=nullptr,*post_norm=nullptr,*ffn_gate=nullptr,*ffn_up=nullptr,*ffn_down=nullptr;
        const Tensor *q=nullptr,*k=nullptr,*v=nullptr,*o=nullptr,*q_norm=nullptr,*k_norm=nullptr;
        const Tensor *qkv=nullptr,*gate=nullptr,*alpha=nullptr,*beta=nullptr,*conv=nullptr,*dt_bias=nullptr,*a_log=nullptr,*ssm_norm=nullptr,*ssm_out=nullptr;
        std::vector<float> attn_w,post_w,q_norm_w,k_norm_w,ssm_norm_w;
        std::vector<float> keys,values,conv_history,recurrent;
    };
    void project(const Tensor& weight,std::span<const float> input,std::span<float> output);
    void project_fused(std::span<const MatVecOutput> tasks,std::span<const float> input);
    void quantize_input(std::span<const float> input);
    void trace(const char* stage,size_t layer,std::span<const float> values);
    const Gguf& file_;
    Qwen35Config cfg_;
    PipelineInfo info_;
    size_t context_=0,position_=0;
    ThreadPool pool_;
    const Tensor *embedding_=nullptr,*output_=nullptr;
    std::vector<Layer> layers_;
    std::vector<float> output_norm_,x_,norm_,projection_,q_,k_,v_,attn_,gate_values_,up_,logits_;
    // Per-head attention score storage, sized once to the full context window.
    std::vector<float> attention_scores_;
    // Forward scratch is allocated once and reused for every token/layer.  Qwen3.5
    // decode is single-threaded at the pipeline level, so these buffers are safe to
    // share across layers and avoid repeated heap allocation in forward().
    std::vector<float> ssm_qkv_,ssm_z_,ssm_alpha_,ssm_beta_,ssm_activated_;
    std::vector<float> ssm_y_,ssm_predicted_,ssm_delta_,full_qg_;
    // Position-major [context, rotary_dim/2] lookup tables shared by all full-attention layers.
    std::vector<float> rope_cos_,rope_sin_;
    std::ofstream trace_;
    Profile* profile_=nullptr;
    Explain* explain_=nullptr;
    bool int8_matvec_=false;
    size_t int8_rows_per_tile_=2;
    std::vector<int8_t> int8_quant_;
    std::vector<float> int8_scales_;
    std::vector<int32_t> int8_sum16_;
    // Batch-prefill quantization workspace, retained across forward_batch calls.
    std::vector<int8_t> int8_batch_quant_;
    std::vector<float> int8_batch_scales_;
    std::vector<int32_t> int8_batch_sum16_;
    // forward_batch() workspaces. resize() retains capacity across prefill calls;
    // token-state buffers grow with the requested prompt batch, tile buffers cap at 16.
    std::vector<float> batch_states_,batch_next_states_;
    std::vector<float> batch_normalized_,batch_qg_,batch_q_,batch_k_,batch_v_,batch_attn_;
    std::vector<float> batch_projected_,batch_gate_,batch_up_;
    std::vector<float> batch_ssm_qkv_,batch_ssm_z_,batch_ssm_alpha_,batch_ssm_beta_;
    std::vector<float> batch_ssm_activated_,batch_ssm_y_,batch_predicted_,batch_delta_;
};
} // namespace ainfer

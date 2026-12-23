#pragma once
#include "ainfer/pipeline.h"
#include "ainfer/kernels.h"
#include <fstream>
namespace ainfer {
class MiniCPM5Pipeline final : public InferencePipeline {
public:
    MiniCPM5Pipeline(const Gguf&, size_t context, size_t threads, const std::filesystem::path& trace = {});
    const PipelineInfo& info() const override { return info_; }
    size_t position() const override { return position_; }
    size_t context() const override { return context_; }
    size_t kv_bytes() const override;
    void reset() override;
    void set_profile(Profile*) override;
    void configure(const PipelineOptions&) override;
    void set_explain(Explain* e) override { explain_ = e; }
    const std::vector<float>& forward(int token, bool compute_logits = true) override;
    bool supports_batched_prefill() const override { return false; }
    const std::vector<float>& forward_batch(std::span<const int>) override;
private:
    struct Layer {
        const Tensor *q_gate=nullptr,*k=nullptr,*v=nullptr,*o=nullptr;
        const Tensor *dense_gate=nullptr,*dense_up=nullptr,*dense_down=nullptr;
        const Tensor *router=nullptr,*exp_gate=nullptr,*exp_up=nullptr,*exp_down=nullptr;
        const Tensor *shared_gate=nullptr,*shared_up=nullptr,*shared_down=nullptr,*router_bias=nullptr;
        std::vector<float> attn_norm, ffn_norm;
        std::vector<float> keys, values;
    };
    const Gguf& file_; PipelineInfo info_{}; size_t context_=0, position_=0; ThreadPool pool_;
    size_t hidden_=0,layers_count_=0,heads_=0,kv_heads_=0,head_dim_=0,ff_=0,vocab_=0,experts_=0,top_k_=0,expert_ff_=0;
    float eps_=1e-6f; double rope_base_=5000000.0, expert_scale_=1.0f; bool expert_norm_=true;
    const Tensor *embedding_=nullptr,*output_=nullptr; std::vector<float> output_norm_;
    std::vector<Layer> layers_; std::vector<float> x_,norm_,q_gate_,q_,k_,v_,attn_,projection_,gate_,up_,ffn_out_,logits_,router_;
    std::vector<float> expert_gate_,expert_up_,expert_out_,shared_gate_,shared_up_,shared_out_;
    std::vector<int8_t> int8_quant_,expert_int8_quant_; std::vector<float> int8_scales_,expert_int8_scales_; std::vector<int32_t> int8_sum16_,expert_int8_sum16_;
    std::vector<float> selected_gate_,selected_up_,selected_out_;
    std::vector<int8_t> selected_int8_quant_; std::vector<float> selected_int8_scales_; std::vector<int32_t> selected_int8_sum16_;
    std::ofstream trace_; Profile* profile_=nullptr; Explain* explain_=nullptr; bool int8_matvec_=false, demand_paging_=false;
    void trace(const char*,int,std::span<const float>);
    const Tensor* checked(const std::string&,std::initializer_list<uint64_t>) const;
    std::vector<float> norm_weight(const std::string&,size_t) const;
    void matvec(const Tensor&,std::span<const float>,std::span<float>);
    void moe(const Layer&,std::span<const float>,int layer);
};
}

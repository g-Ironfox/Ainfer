#pragma once
#include "ainfer/pipeline.h"
#include "ainfer/kernels.h"
#include <fstream>

namespace ainfer {
class Lfm2MoePipeline final : public InferencePipeline {
public:
    Lfm2MoePipeline(const Gguf&, size_t context, size_t threads, const std::filesystem::path& trace = {});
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
        bool attention=false, dense=false;
        const Tensor *conv=nullptr,*conv_in=nullptr,*conv_out=nullptr;
        const Tensor *q=nullptr,*k=nullptr,*v=nullptr,*o=nullptr,*q_norm_tensor=nullptr,*k_norm_tensor=nullptr;
        const Tensor *dense_gate=nullptr,*dense_up=nullptr,*dense_down=nullptr;
        const Tensor *router=nullptr,*router_bias=nullptr,*exp_gate=nullptr,*exp_up=nullptr,*exp_down=nullptr;
        std::vector<float> attn_norm,ffn_norm,q_norm,k_norm,keys,values,conv_state,conv_weights;
    };
    const Gguf& file_; PipelineInfo info_{}; size_t context_=0,position_=0; ThreadPool pool_;
    size_t hidden_=0,layers_count_=0,heads_=0,kv_heads_=0,head_dim_=0,ff_=0,vocab_=0,experts_=0,top_k_=0,expert_ff_=0,conv_kernel_=0,dense_layers_=0;
    float eps_=1e-5f; double rope_base_=5000000.0, routed_scale_=1.0; bool normalize_topk_=true;
    const Tensor *embedding_=nullptr,*output_=nullptr; std::vector<float> output_norm_;
    std::vector<Layer> layers_;
    std::vector<float> x_,norm_,proj3_,q_,k_,v_,attn_,projection_,gate_,up_,ffn_out_,logits_,router_,conv_mid_,conv_out_;
    std::vector<int> expert_ids_; std::vector<float> expert_weights_,selected_gate_,selected_up_,selected_out_;
    std::vector<int8_t> int8_quant_; std::vector<float> int8_scales_; std::vector<int32_t> int8_sum16_;
    std::ofstream trace_; Profile* profile_=nullptr; Explain* explain_=nullptr; bool int8_matvec_=false,demand_paging_=false; size_t int8_rows_per_tile_=2;
    const Tensor* checked(const std::string&,std::initializer_list<uint64_t>) const;
    std::vector<float> norm_weight(const std::string&,size_t) const;
    void matvec(const Tensor&,std::span<const float>,std::span<float>);
    void matvec_fused(std::span<const MatVecOutput>,std::span<const float>);
    void conv_forward(Layer&,std::span<const float>);
    void moe(const Layer&,std::span<const float>);
    void trace(const char*,int,std::span<const float>);
};
}

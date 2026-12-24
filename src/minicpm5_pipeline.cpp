#include <array>
#include "ainfer/minicpm5_pipeline.h"
#include "ainfer/quant.h"
#include "ainfer/profile.h"
#include "ainfer/explain.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <stdexcept>
namespace ainfer {
namespace {
const Tensor* require_tensor(const Gguf& f,const std::string& n,std::initializer_list<uint64_t> shape) {
    const auto& t=f.tensor(n);
    if(t.shape.size()!=shape.size() || !std::equal(t.shape.begin(),t.shape.end(),shape.begin()))
        throw std::runtime_error("unexpected shape for "+n);
    return &t;
}
void rope_half(std::span<float> x, size_t heads, size_t dim, size_t pos, double base) {
    if (dim % 2) throw std::invalid_argument("MiniCPM5 head dimension must be even");
    const size_t half=dim/2;
    for(size_t h=0;h<heads;++h) for(size_t i=0;i<half;++i) {
        const double angle=double(pos)*std::pow(base,-2.0*double(i)/double(dim));
        const float c=float(std::cos(angle)), sn=float(std::sin(angle));
        float a=x[h*dim+i], b=x[h*dim+half+i];
        x[h*dim+i]=a*c-b*sn; x[h*dim+half+i]=a*sn+b*c;
    }
}

std::vector<float> load_norm(const Gguf& f,const std::string& n,size_t size) {
    const auto* t=require_tensor(f,n,{size}); std::vector<float> v(size); dequantize_row(*t,0,v.data()); return v;
}
}
MiniCPM5Pipeline::MiniCPM5Pipeline(const Gguf& f,size_t context,size_t threads,const std::filesystem::path& trace_path)
    :file_(f),context_(context),pool_(threads) {
    const auto arch=f.get("general.architecture").text(); if(arch!="minicpm5_moe") throw std::runtime_error("not a minicpm5_moe model");
    auto n=[&](const char* key){return size_t(f.get(std::string("minicpm5_moe.")+key).unsigned_value());};
    hidden_=n("embedding_length"); layers_count_=n("block_count"); heads_=n("attention.head_count"); kv_heads_=n("attention.head_count_kv");
    head_dim_=n("attention.key_length"); ff_=n("feed_forward_length"); experts_=n("expert_count"); top_k_=n("expert_used_count"); expert_ff_=n("expert_feed_forward_length");
    vocab_=size_t(f.tensor("output.weight").shape.at(1)); eps_=float(f.get("minicpm5_moe.attention.layer_norm_rms_epsilon").number());
    rope_base_=f.get("minicpm5_moe.rope.freq_base").number(); expert_scale_=float(f.get("minicpm5_moe.expert_weights_scale").number()); expert_norm_=f.get("minicpm5_moe.expert_weights_norm").boolean();
    const size_t trained=size_t(f.get("minicpm5_moe.context_length").unsigned_value());
    info_={arch,hidden_,layers_count_,1,heads_,kv_heads_,head_dim_,vocab_,trained};
    if(!context_ || context_>trained || context_>32768) throw std::invalid_argument("context must be within model limit and 1..32768");
    embedding_=checked("token_embd.weight",{hidden_,vocab_}); output_=checked("output.weight",{hidden_,vocab_}); output_norm_=norm_weight("output_norm.weight",hidden_);
    for(size_t i=0;i<layers_count_;++i) {
        auto p="blk."+std::to_string(i)+"."; Layer l;
        l.q_gate=checked(p+"attn_gate.weight",{hidden_,heads_*head_dim_}); l.k=checked(p+"attn_k.weight",{hidden_,kv_heads_*head_dim_}); l.v=checked(p+"attn_v.weight",{hidden_,kv_heads_*head_dim_}); l.o=checked(p+"attn_output.weight",{heads_*head_dim_,hidden_});
        l.attn_norm=norm_weight(p+"attn_norm.weight",hidden_); l.ffn_norm=norm_weight(p+"ffn_norm.weight",hidden_);
        if(i==0) { l.dense_gate=checked(p+"ffn_gate.weight",{hidden_,ff_}); l.dense_up=checked(p+"ffn_up.weight",{hidden_,ff_}); l.dense_down=checked(p+"ffn_down.weight",{ff_,hidden_}); }
        else { l.router=checked(p+"ffn_gate_inp.weight",{hidden_,experts_}); l.router_bias=checked(p+"exp_probs_b.bias",{experts_}); l.exp_gate=checked(p+"ffn_gate_exps.weight",{hidden_,expert_ff_,experts_}); l.exp_up=checked(p+"ffn_up_exps.weight",{hidden_,expert_ff_,experts_}); l.exp_down=checked(p+"ffn_down_exps.weight",{expert_ff_,hidden_,experts_}); l.shared_gate=checked(p+"ffn_gate_shexp.weight",{hidden_,expert_ff_}); l.shared_up=checked(p+"ffn_up_shexp.weight",{hidden_,expert_ff_}); l.shared_down=checked(p+"ffn_down_shexp.weight",{expert_ff_,hidden_}); }
        l.keys.resize(context_*kv_heads_*head_dim_); l.values.resize(context_*kv_heads_*head_dim_); layers_.push_back(std::move(l));
    }
    const size_t qwidth=heads_*head_dim_,kvwidth=kv_heads_*head_dim_;
    x_.resize(hidden_); norm_.resize(hidden_); q_gate_.resize(qwidth); q_.resize(qwidth); k_.resize(kvwidth); v_.resize(kvwidth); attn_.resize(qwidth); projection_.resize(hidden_); gate_.resize(ff_); up_.resize(ff_); ffn_out_.resize(hidden_); logits_.resize(vocab_); router_.resize(experts_);
    expert_gate_.resize(expert_ff_); expert_up_.resize(expert_ff_); expert_out_.resize(hidden_); shared_gate_.resize(expert_ff_); shared_up_.resize(expert_ff_); shared_out_.resize(hidden_);
    selected_gate_.resize(top_k_*expert_ff_); selected_up_.resize(top_k_*expert_ff_); selected_out_.resize(top_k_*hidden_);
    selected_int8_quant_.resize(top_k_*expert_ff_); selected_int8_scales_.resize(top_k_*expert_ff_/32); selected_int8_sum16_.resize(top_k_*expert_ff_/16);
    const size_t int8_width=std::max({hidden_,heads_*head_dim_,kv_heads_*head_dim_,ff_,expert_ff_,experts_}); int8_quant_.resize(int8_width); int8_scales_.resize(int8_width/32); int8_sum16_.resize(int8_width/16); expert_int8_quant_.resize(expert_ff_); expert_int8_scales_.resize(expert_ff_/32); expert_int8_sum16_.resize(expert_ff_/16);
    if(!trace_path.empty()){trace_.open(trace_path);if(!trace_)throw std::runtime_error("cannot open trace file");trace_<<"position,layer,stage,rms,max_abs,first_0,first_1,first_2,first_3\n"<<std::setprecision(9);}
}
const Tensor* MiniCPM5Pipeline::checked(const std::string& n,std::initializer_list<uint64_t> s) const{return require_tensor(file_,n,s);}
std::vector<float> MiniCPM5Pipeline::norm_weight(const std::string& n,size_t size) const{return load_norm(file_,n,size);}
size_t MiniCPM5Pipeline::kv_bytes() const { size_t b=0;for(const auto& l:layers_)b+=(l.keys.capacity()+l.values.capacity())*sizeof(float);return b; }
void MiniCPM5Pipeline::reset(){position_=0;for(auto&l:layers_){std::fill(l.keys.begin(),l.keys.end(),0);std::fill(l.values.begin(),l.values.end(),0);}}
void MiniCPM5Pipeline::configure(const PipelineOptions& o){int8_matvec_=o.int8_matvec; demand_paging_=o.demand_paging && profile_==nullptr;}
void MiniCPM5Pipeline::set_profile(Profile* p){profile_=p;if(!p)return;p->memory("model file mapping",file_.file_bytes(),"只读 GGUF 文件映射；按需分页模式下仅访问页驻留");p->memory("KV cache",kv_bytes(),"FP32 attention K/V cache");p->memory("activation buffers",uint64_t((x_.capacity()+norm_.capacity()+q_gate_.capacity()+q_.capacity()+k_.capacity()+v_.capacity()+attn_.capacity()+projection_.capacity()+ffn_out_.capacity()+logits_.capacity()+router_.capacity()+expert_gate_.capacity()+expert_up_.capacity()+expert_out_.capacity()+shared_gate_.capacity()+shared_up_.capacity()+shared_out_.capacity())*sizeof(float)+int8_quant_.capacity()*sizeof(int8_t)+int8_scales_.capacity()*sizeof(float)+int8_sum16_.capacity()*sizeof(int32_t)+expert_int8_quant_.capacity()*sizeof(int8_t)+expert_int8_scales_.capacity()*sizeof(float)+expert_int8_sum16_.capacity()*sizeof(int32_t)+(selected_gate_.capacity()+selected_up_.capacity()+selected_out_.capacity())*sizeof(float)+selected_int8_quant_.capacity()*sizeof(int8_t)+selected_int8_scales_.capacity()*sizeof(float)+selected_int8_sum16_.capacity()*sizeof(int32_t)),"持久激活缓冲");}
void MiniCPM5Pipeline::trace(const char* name,int layer,std::span<const float> v){if(!trace_.is_open())return;double ss=0;float ma=0;for(float x:v){if(!std::isfinite(x))throw std::runtime_error(std::string("non-finite activation in ")+name);ss+=double(x)*x;ma=std::max(ma,std::abs(x));}trace_<<position_<<','<<layer<<','<<name<<','<<std::sqrt(ss/std::max<size_t>(1,v.size()))<<','<<ma;for(size_t i=0;i<4;++i)trace_<<','<<(i<v.size()?v[i]:0);trace_<<'\n';}
void MiniCPM5Pipeline::matvec(const Tensor& t,std::span<const float> in,std::span<float> out){
    const size_t rows=t.elements()/size_t(t.shape.at(0)); if(out.size()!=rows)throw std::invalid_argument("matvec output size mismatch");
    if(int8_matvec_) {
        if(in.empty() || in.size()%32) throw std::invalid_argument("MiniCPM5 INT8 matvec requires input width divisible by 32");
        quantize_int8(in,std::span<int8_t>(int8_quant_.data(),in.size()),std::span<float>(int8_scales_.data(),in.size()/32),std::span<int32_t>(int8_sum16_.data(),in.size()/16));
        matvec_int8_quantized(t,std::span<const int8_t>(int8_quant_.data(),in.size()),std::span<const float>(int8_scales_.data(),in.size()/32),std::span<const int32_t>(int8_sum16_.data(),in.size()/16),out,pool_);
        return;
    }
    pool_.parallel_for(rows,[&](size_t a,size_t b){for(size_t r=a;r<b;++r)out[r]=dot_row(t,r,in.data());});
}
void MiniCPM5Pipeline::moe(const Layer& l,std::span<const float> in,int layer) {
    auto stage = [&](const char* name, auto&& fn) {
        if (profile_) profile_->measure(name, int64_t(position_), layer, {}, fn, true);
        else fn();
    };
    std::vector<int> ids;
    std::vector<float> w;
    stage("moe_router", [&] {
        matvec(*l.router,in,router_);
        if(l.router_bias->type!=0) throw std::runtime_error("MiniCPM5 router bias must be F32");
        const auto* bias=reinterpret_cast<const float*>(l.router_bias->data);
        for(size_t i=0;i<experts_;++i) router_[i]=1.0f/(1.0f+std::exp(-router_[i]))+bias[i];
        ids.resize(experts_); std::iota(ids.begin(),ids.end(),0);
        std::partial_sort(ids.begin(),ids.begin()+top_k_,ids.end(),[&](int a,int b){return router_[a]>router_[b];});
        float sum=0; w.resize(top_k_);
        for(size_t j=0;j<top_k_;++j){w[j]=router_[ids[j]];sum+=w[j];}
        if(expert_norm_)for(float&v:w)v/=sum+1e-20f;
        for(float&v:w)v*=expert_scale_;
    });
    stage("moe_shared", [&] {
        matvec(*l.shared_gate,in,shared_gate_);
        matvec(*l.shared_up,in,shared_up_);
        for(size_t j=0;j<expert_ff_;++j)shared_gate_[j]=shared_gate_[j]/(1+std::exp(-shared_gate_[j]))*shared_up_[j];
        matvec(*l.shared_down,shared_gate_,shared_out_);
        std::copy(shared_out_.begin(),shared_out_.end(),ffn_out_.begin());
    });
    stage("moe_selected", [&] {
        auto selected_stage = [&](const char* name, auto&& fn) {
            if (profile_) profile_->measure_wall(name,int64_t(position_),layer,fn,true);
            else fn();
        };
        // Batch all selected experts' gate/up projections into one pool dispatch.
        const bool use_int8 = int8_matvec_;
        if (use_int8 && (in.empty() || in.size()%32 || expert_ff_%32))
            throw std::invalid_argument("MiniCPM5 INT8 MoE requires widths divisible by 32");
        auto expert_view = [](const Tensor& tensor,size_t expert,size_t rows) {
            Tensor view;
            view.name=tensor.name; view.type=tensor.type;
            const size_t row_bytes=tensor.row_bytes();
            const size_t expert_bytes=rows*row_bytes;
            view.shape={tensor.shape[0],uint64_t(rows)};
            view.data=tensor.data+expert*expert_bytes;
            view.offset=tensor.offset+expert*expert_bytes;
            view.bytes=expert_bytes;
            return view;
        };
        selected_stage("moe_selected_input_quant", [&] {
            if (use_int8) {
                quantize_int8(in,
                    std::span<int8_t>(int8_quant_.data(),in.size()),
                    std::span<float>(int8_scales_.data(),in.size()/32),
                    std::span<int32_t>(int8_sum16_.data(),in.size()/16));
            }
        });
        std::vector<Tensor> gate_views,up_views;
        std::vector<MatVecOutput> gate_up_tasks;
        selected_stage("moe_selected_gate_up", [&] {
            gate_views.reserve(top_k_); up_views.reserve(top_k_); gate_up_tasks.reserve(top_k_*2);
            for(size_t ei=0;ei<top_k_;++ei) {
                const size_t expert=size_t(ids[ei]), base=ei*expert_ff_;
                gate_views.push_back(expert_view(*l.exp_gate,expert,expert_ff_));
                up_views.push_back(expert_view(*l.exp_up,expert,expert_ff_));
                gate_up_tasks.push_back({&gate_views.back(),std::span<float>(selected_gate_).subspan(base,expert_ff_)});
                gate_up_tasks.push_back({&up_views.back(),std::span<float>(selected_up_).subspan(base,expert_ff_)});
            }
            if (use_int8) {
                matvec_int8_quantized_fused(gate_up_tasks,
                    std::span<const int8_t>(int8_quant_.data(),in.size()),
                    std::span<const float>(int8_scales_.data(),in.size()/32),
                    std::span<const int32_t>(int8_sum16_.data(),in.size()/16),pool_);
            } else {
                matvec_fused(gate_up_tasks,in,pool_);
            }
        });

        std::vector<Tensor> down_views;
        selected_stage("moe_selected_swiglu_quant", [&] {
            down_views.reserve(top_k_);
            for(size_t ei=0;ei<top_k_;++ei) {
                const size_t expert=size_t(ids[ei]), base=ei*expert_ff_;
                auto gate=std::span<float>(selected_gate_).subspan(base,expert_ff_);
                auto up=std::span<const float>(selected_up_).subspan(base,expert_ff_);
                for(size_t j=0;j<expert_ff_;++j) gate[j]=gate[j]/(1+std::exp(-gate[j]))*up[j];
                if (use_int8) {
                    quantize_int8(gate,
                        std::span<int8_t>(selected_int8_quant_).subspan(base,expert_ff_),
                        std::span<float>(selected_int8_scales_).subspan(ei*(expert_ff_/32),expert_ff_/32),
                        std::span<int32_t>(selected_int8_sum16_).subspan(ei*(expert_ff_/16),expert_ff_/16));
                }
                down_views.push_back(expert_view(*l.exp_down,expert,hidden_));
            }
        });
        selected_stage("moe_selected_down", [&] {
            pool_.parallel_for(top_k_*hidden_,[&](size_t begin,size_t end) {
                for(size_t task=begin;task<end;++task) {
                    const size_t ei=task/hidden_, row=task%hidden_;
                    if (use_int8) {
                        selected_out_[task]=dot_row_int8(down_views[ei],row,
                            selected_int8_quant_.data()+ei*expert_ff_,
                            selected_int8_scales_.data()+ei*(expert_ff_/32),
                            selected_int8_sum16_.data()+ei*(expert_ff_/16));
                    } else {
                        selected_out_[task]=dot_row(down_views[ei],row,
                            selected_gate_.data()+ei*expert_ff_);
                    }
                }
            });
        });
        selected_stage("moe_selected_combine", [&] {
            for(size_t ei=0;ei<top_k_;++ei)
                for(size_t j=0;j<hidden_;++j)
                    ffn_out_[j]+=w[ei]*selected_out_[ei*hidden_+j];
        });
    });
}
const std::vector<float>& MiniCPM5Pipeline::forward(int token,bool compute_logits){
    if(token<0||size_t(token)>=vocab_) throw std::out_of_range("input token");
    if(position_>=context_) throw std::out_of_range("context exhausted");
    const size_t qwidth=heads_*head_dim_,kvwidth=kv_heads_*head_dim_;
    dequantize_row(*embedding_,size_t(token),x_.data());
    for(size_t li=0;li<layers_count_;++li){
        auto& l=layers_[li];
        auto stage = [&](const char* name, auto&& fn) {
            if (profile_) profile_->measure(name, int64_t(position_), int(li), {}, fn, true);
            else fn();
        };
        stage("attn_norm", [&]{ rms_norm(x_,l.attn_norm,eps_,norm_); });
        stage("attn_qkv", [&]{
            matvec(*l.q_gate,norm_,q_gate_);
            std::copy(q_gate_.begin(),q_gate_.end(),q_.begin());
            matvec(*l.k,norm_,k_);
            matvec(*l.v,norm_,v_);
            rope_half(q_,heads_,head_dim_,position_,rope_base_);
            rope_half(k_,kv_heads_,head_dim_,position_,rope_base_);
            std::copy(k_.begin(),k_.end(),l.keys.begin()+position_*kvwidth);
            std::copy(v_.begin(),v_.end(),l.values.begin()+position_*kvwidth);
        });
        stage("attn_compute", [&]{
            attention(q_,std::span<const float>(l.keys.data(),(position_+1)*kvwidth),
                      std::span<const float>(l.values.data(),(position_+1)*kvwidth),
                      heads_,kv_heads_,head_dim_,position_+1,attn_,pool_);
            const size_t gateoff=qwidth/2;
            for(size_t j=0;j<qwidth;++j)attn_[j]*=1.0f/(1.0f+std::exp(-q_gate_[gateoff+j]));
        });
        stage("attn_output", [&]{
            matvec(*l.o,attn_,projection_);
            for(size_t j=0;j<hidden_;++j)x_[j]+=projection_[j];
        });
        stage("ffn_norm", [&]{ rms_norm(x_,l.ffn_norm,eps_,norm_); });
        if(li==0) {
            stage("ffn_dense", [&]{
                matvec(*l.dense_gate,norm_,gate_);
                matvec(*l.dense_up,norm_,up_);
                for(size_t j=0;j<ff_;++j)gate_[j]=gate_[j]/(1+std::exp(-gate_[j]))*up_[j];
                matvec(*l.dense_down,gate_,ffn_out_);
            });
        } else {
            stage("ffn_moe", [&]{ moe(l,norm_,int(li)); });
        }
        stage("ffn_residual", [&]{ for(size_t j=0;j<hidden_;++j)x_[j]+=ffn_out_[j]; });
        trace("layer",int(li),x_);
        if(demand_paging_)file_.trim_resident_pages();
    }
    ++position_;
    if(compute_logits) {
        if (profile_) profile_->measure("output_logits", int64_t(position_-1), -1, {}, [&] {
            rms_norm(x_,output_norm_,eps_,norm_);
            matvec(*output_,norm_,logits_);
        }, true);
        else {
            rms_norm(x_,output_norm_,eps_,norm_);
            matvec(*output_,norm_,logits_);
        }
    }
    return logits_;
}
const std::vector<float>& MiniCPM5Pipeline::forward_batch(std::span<const int>){throw std::logic_error("MiniCPM5 does not support batched prefill");}
}

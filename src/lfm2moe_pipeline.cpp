#include "ainfer/lfm2moe_pipeline.h"
#include "ainfer/quant.h"
#include "ainfer/profile.h"
#include "ainfer/explain.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace ainfer {
namespace {
size_t dim(const Gguf& f,const std::string& key,size_t fallback=0) {
    const auto* v=f.find("lfm2moe."+key);
    if(!v) { if(fallback)return fallback; throw std::runtime_error("missing LFM2-MoE metadata: "+key); }
    auto n=v->unsigned_value(); if(!n || n>10000000)throw std::runtime_error("invalid LFM2-MoE metadata: "+key); return size_t(n);
}
void rope_neox(std::span<float> x,size_t heads,size_t dim,size_t pos,double base) {
    const size_t half=dim/2;
    for(size_t h=0;h<heads;++h) for(size_t i=0;i<half;++i) {
        const double angle=double(pos)*std::pow(base,-2.0*double(i)/double(dim));
        const float c=float(std::cos(angle)),s=float(std::sin(angle));
        float a=x[h*dim+i],b=x[h*dim+half+i];
        x[h*dim+i]=a*c-b*s; x[h*dim+half+i]=a*s+b*c;
    }
}
void rms_head(std::span<float> x,std::span<const float> weight,float eps) {
    double sum=0; for(float a:x)sum+=double(a)*a;
    float scale=1.0f/std::sqrt(float(sum/double(x.size()))+eps);
    for(size_t i=0;i<x.size();++i)x[i]*=scale*weight[i];
}
float sigmoid(float x){return 1.0f/(1.0f+std::exp(-x));}
bool lfm_int8_weight(const Tensor& t) {
    // Quantizing the attention/shortconv projections can perturb later top-k
    // expert choices. Keep those projections FP32; the large routed expert
    // matrices and tied vocabulary projection retain most of the speed benefit.
    return t.type==12||t.type==14 ?
        (t.name.find("_exps.weight")!=std::string::npos || t.name=="token_embd.weight") : false;
}
}
Lfm2MoePipeline::Lfm2MoePipeline(const Gguf& f,size_t context,size_t threads,const std::filesystem::path& trace_path)
    :file_(f),context_(context),pool_(threads) {
    if(f.get("general.architecture").text()!="lfm2moe")throw std::runtime_error("not an lfm2moe model");
    hidden_=dim(f,"embedding_length"); layers_count_=dim(f,"block_count"); heads_=dim(f,"attention.head_count");
    ff_=dim(f,"feed_forward_length"); experts_=dim(f,"expert_count"); top_k_=dim(f,"expert_used_count");
    expert_ff_=dim(f,"expert_feed_forward_length"); dense_layers_=dim(f,"leading_dense_block_count",0);
    conv_kernel_=dim(f,"shortconv.l_cache"); vocab_=dim(f,"vocab_size");
    eps_=float(f.get("lfm2moe.attention.layer_norm_rms_epsilon").number()); rope_base_=f.get("lfm2moe.rope.freq_base").number();
    if(!heads_ || hidden_%heads_ || conv_kernel_<2 || dense_layers_>layers_count_ || top_k_>experts_)
        throw std::runtime_error("unsupported LFM2-MoE dimensions");
    head_dim_=hidden_/heads_; kv_heads_=0;
    for(size_t i=0;i<layers_count_;++i) { const auto p="blk."+std::to_string(i)+"."; if(f.tensors().contains(p+"attn_k.weight")) { const auto& t=f.tensor(p+"attn_k.weight"); if(t.shape.size()!=2||t.shape[0]!=hidden_||t.shape[1]%head_dim_)throw std::runtime_error("invalid LFM2-MoE K projection shape"); kv_heads_=size_t(t.shape[1])/head_dim_; break; } }
    if(!kv_heads_ || heads_%kv_heads_)throw std::runtime_error("invalid LFM2-MoE KV head count");
    const size_t trained=dim(f,"context_length");
    if(!context_||context_>trained||context_>32768)throw std::invalid_argument("context must be within LFM2-MoE limit and 1..32768");
    info_={"lfm2moe",hidden_,layers_count_,1,heads_,kv_heads_,head_dim_,vocab_,trained};
    embedding_=checked("token_embd.weight",{hidden_,vocab_}); output_=embedding_;
    output_norm_=norm_weight("token_embd_norm.weight",hidden_);
    layers_.reserve(layers_count_);
    for(size_t i=0;i<layers_count_;++i) {
        const auto p="blk."+std::to_string(i)+"."; Layer l;
        l.attn_norm=norm_weight(p+"attn_norm.weight",hidden_); l.ffn_norm=norm_weight(p+"ffn_norm.weight",hidden_);
        l.dense=i<dense_layers_;
        if(f.tensors().contains(p+"shortconv.in_proj.weight")) {
            l.conv=checked(p+"shortconv.conv.weight",{conv_kernel_,hidden_});
            l.conv_in=checked(p+"shortconv.in_proj.weight",{hidden_,3*hidden_});
            l.conv_out=checked(p+"shortconv.out_proj.weight",{hidden_,hidden_});
            l.conv_state.resize((conv_kernel_-1)*hidden_);
            l.conv_weights.resize(hidden_*conv_kernel_);
            for(size_t c=0;c<hidden_;++c)dequantize_row(*l.conv,c,l.conv_weights.data()+c*conv_kernel_);
        } else {
            l.attention=true;
            l.q=checked(p+"attn_q.weight",{hidden_,heads_*head_dim_});
            l.k=checked(p+"attn_k.weight",{hidden_,kv_heads_*head_dim_}); l.v=checked(p+"attn_v.weight",{hidden_,kv_heads_*head_dim_});
            l.o=checked(p+"attn_output.weight",{heads_*head_dim_,hidden_});
            l.q_norm_tensor=checked(p+"attn_q_norm.weight",{head_dim_}); l.k_norm_tensor=checked(p+"attn_k_norm.weight",{head_dim_});
            l.q_norm=norm_weight(p+"attn_q_norm.weight",head_dim_); l.k_norm=norm_weight(p+"attn_k_norm.weight",head_dim_);
            l.keys.resize(context_*kv_heads_*head_dim_); l.values.resize(context_*kv_heads_*head_dim_);
        }
        if(l.dense) {
            l.dense_gate=checked(p+"ffn_gate.weight",{hidden_,ff_}); l.dense_up=checked(p+"ffn_up.weight",{hidden_,ff_}); l.dense_down=checked(p+"ffn_down.weight",{ff_,hidden_});
        } else {
            l.router=checked(p+"ffn_gate_inp.weight",{hidden_,experts_}); l.router_bias=checked(p+"exp_probs_b.bias",{experts_});
            l.exp_gate=checked(p+"ffn_gate_exps.weight",{hidden_,expert_ff_,experts_}); l.exp_up=checked(p+"ffn_up_exps.weight",{hidden_,expert_ff_,experts_});
            l.exp_down=checked(p+"ffn_down_exps.weight",{expert_ff_,hidden_,experts_});
        }
        layers_.push_back(std::move(l));
    }
    x_.resize(hidden_); norm_.resize(hidden_); proj3_.resize(3*hidden_); q_.resize(heads_*head_dim_); k_.resize(kv_heads_*head_dim_); v_.resize(kv_heads_*head_dim_);
    attn_.resize(heads_*head_dim_); projection_.resize(hidden_); gate_.resize(std::max(ff_,expert_ff_)); up_.resize(std::max(ff_,expert_ff_)); ffn_out_.resize(hidden_);
    logits_.resize(vocab_); router_.resize(experts_); conv_mid_.resize(hidden_); conv_out_.resize(hidden_);
    selected_gate_.resize(top_k_*expert_ff_); selected_up_.resize(top_k_*expert_ff_); selected_out_.resize(top_k_*hidden_);
    const size_t int8_width=std::max({hidden_,heads_*head_dim_,kv_heads_*head_dim_,ff_,expert_ff_});
    int8_quant_.resize(int8_width); int8_scales_.resize((int8_width+31)/32); int8_sum16_.resize((int8_width+15)/16);

    if(!trace_path.empty()) { trace_.open(trace_path); if(!trace_)throw std::runtime_error("cannot open LFM2-MoE trace"); trace_<<"position,layer,stage,index,value\n"; }
}
const Tensor* Lfm2MoePipeline::checked(const std::string& n,std::initializer_list<uint64_t> shape) const {
    const auto& t=file_.tensor(n); if(t.shape.size()!=shape.size()||!std::equal(t.shape.begin(),t.shape.end(),shape.begin()))throw std::runtime_error("unexpected LFM2-MoE tensor shape: "+n); return &t;
}
std::vector<float> Lfm2MoePipeline::norm_weight(const std::string& n,size_t size) const { auto*t=checked(n,{size});std::vector<float> v(size);dequantize_row(*t,0,v.data());return v; }
void Lfm2MoePipeline::matvec(const Tensor& t,std::span<const float> in,std::span<float> out) {
    const size_t rows=size_t(t.shape.at(1)); if(t.shape.at(0)!=in.size()||rows!=out.size())throw std::invalid_argument("LFM2-MoE matvec shape mismatch");
    if(int8_matvec_&&lfm_int8_weight(t)&&!in.empty()&&in.size()%32==0) {
        quantize_int8(in,std::span<int8_t>(int8_quant_.data(),in.size()),
            std::span<float>(int8_scales_.data(),in.size()/32),std::span<int32_t>(int8_sum16_.data(),in.size()/16));
        matvec_int8_quantized(t,std::span<const int8_t>(int8_quant_.data(),in.size()),
            std::span<const float>(int8_scales_.data(),in.size()/32),std::span<const int32_t>(int8_sum16_.data(),in.size()/16),out,pool_);
        return;
    }
    pool_.parallel_for(rows,[&](size_t a,size_t b){for(size_t r=a;r<b;++r)out[r]=dot_row(t,r,in.data());});
}
void Lfm2MoePipeline::matvec_fused(std::span<const MatVecOutput> tasks,std::span<const float> in) {
    if(tasks.empty())return;
    bool use_int8=int8_matvec_&&!in.empty()&&in.size()%32==0;
    for(const auto& task:tasks)use_int8=use_int8&&task.weight&&lfm_int8_weight(*task.weight);
    if(!use_int8){ainfer::matvec_fused(tasks,in,pool_);return;}
    quantize_int8(in,std::span<int8_t>(int8_quant_.data(),in.size()),
        std::span<float>(int8_scales_.data(),in.size()/32),std::span<int32_t>(int8_sum16_.data(),in.size()/16));
    matvec_int8_quantized_fused(tasks,std::span<const int8_t>(int8_quant_.data(),in.size()),
        std::span<const float>(int8_scales_.data(),in.size()/32),std::span<const int32_t>(int8_sum16_.data(),in.size()/16),pool_,int8_rows_per_tile_);
}
void Lfm2MoePipeline::conv_forward(Layer& l,std::span<const float> in) {
    matvec(*l.conv_in,in,proj3_); const size_t h=hidden_,history=conv_kernel_-1;
    for(size_t c=0;c<h;++c) {
        const float b=proj3_[c], gate=proj3_[h+c], current=b*gate; // B * x
        float y=0;
        for(size_t tap=0;tap<conv_kernel_;++tap) {
            const float sample=tap<history?l.conv_state[tap*h+c]:current;
            y+=sample*l.conv_weights[c*conv_kernel_+tap];
        }
        conv_out_[c]=proj3_[2*h+c]*y;
    }
    // Keep the newest K-1 B*x inputs in chronological order.
    if(history>1)std::move(l.conv_state.begin()+h,l.conv_state.end(),l.conv_state.begin());
    std::copy(proj3_.begin(),proj3_.begin()+h,l.conv_state.begin()+(history-1)*h);
    matvec(*l.conv_out,conv_out_,projection_);
}
void Lfm2MoePipeline::moe(const Layer& l,std::span<const float> in) {
    matvec(*l.router,in,router_); const auto* bias=reinterpret_cast<const float*>(l.router_bias->data);
    std::vector<float> scores(experts_); for(size_t e=0;e<experts_;++e)scores[e]=sigmoid(router_[e]);
    expert_ids_.resize(experts_);std::iota(expert_ids_.begin(),expert_ids_.end(),0);
    std::partial_sort(expert_ids_.begin(),expert_ids_.begin()+top_k_,expert_ids_.end(),[&](int a,int b){return scores[size_t(a)]+bias[size_t(a)]>scores[size_t(b)]+bias[size_t(b)];});
    expert_weights_.resize(top_k_);float sum=0;for(size_t i=0;i<top_k_;++i){expert_weights_[i]=scores[size_t(expert_ids_[i])];sum+=expert_weights_[i];}
    if(normalize_topk_) for(float& w:expert_weights_) w/=sum+1e-6f;
    for(float& w:expert_weights_) w*=float(routed_scale_);
    auto view=[&](const Tensor& t,size_t expert,size_t rows){Tensor v=t;const size_t rb=t.row_bytes(),bytes=rows*rb;v.shape={t.shape[0],uint64_t(rows)};v.data=t.data+expert*bytes;v.bytes=bytes;v.offset+=expert*bytes;return v;};
    std::vector<Tensor> gates,ups,downs;gates.reserve(top_k_);ups.reserve(top_k_);downs.reserve(top_k_);
    for(size_t i=0;i<top_k_;++i){size_t e=size_t(expert_ids_[i]);gates.push_back(view(*l.exp_gate,e,expert_ff_));ups.push_back(view(*l.exp_up,e,expert_ff_));downs.push_back(view(*l.exp_down,e,hidden_));}
    std::vector<MatVecOutput> tasks;tasks.reserve(top_k_*2);for(size_t i=0;i<top_k_;++i){tasks.push_back({&gates[i],std::span<float>(selected_gate_).subspan(i*expert_ff_,expert_ff_)});tasks.push_back({&ups[i],std::span<float>(selected_up_).subspan(i*expert_ff_,expert_ff_)});}matvec_fused(tasks,in);
    for(size_t i=0;i<top_k_;++i){auto g=std::span<float>(selected_gate_).subspan(i*expert_ff_,expert_ff_);auto u=std::span<const float>(selected_up_).subspan(i*expert_ff_,expert_ff_);for(size_t j=0;j<expert_ff_;++j)g[j]=g[j]*sigmoid(g[j])*u[j];matvec(downs[i],g,std::span<float>(selected_out_).subspan(i*hidden_,hidden_));}
    std::fill(ffn_out_.begin(),ffn_out_.end(),0);for(size_t i=0;i<top_k_;++i)for(size_t j=0;j<hidden_;++j)ffn_out_[j]+=expert_weights_[i]*selected_out_[i*hidden_+j];
}
size_t Lfm2MoePipeline::kv_bytes() const {size_t n=0;for(const auto& l:layers_)n+=(l.keys.capacity()+l.values.capacity()+l.conv_state.capacity())*sizeof(float);return n;}
void Lfm2MoePipeline::reset(){position_=0;for(auto& l:layers_){std::fill(l.keys.begin(),l.keys.end(),0);std::fill(l.values.begin(),l.values.end(),0);std::fill(l.conv_state.begin(),l.conv_state.end(),0);}}
void Lfm2MoePipeline::set_profile(Profile* p){
    profile_=p; if(!p)return;
    p->memory("model file mapping",file_.file_bytes(),"read-only mapped GGUF weights");
    p->memory("KV and shortconv cache",kv_bytes(),"FP32 attention K/V plus causal shortconv state");
    p->memory("INT8 activation workspace",int8_quant_.capacity()*sizeof(int8_t)+int8_scales_.capacity()*sizeof(float)+int8_sum16_.capacity()*sizeof(int32_t),"reused dynamic quantization buffers");
}
void Lfm2MoePipeline::configure(const PipelineOptions& o){
    if(o.int8_rows_per_tile!=2&&o.int8_rows_per_tile!=4)throw std::invalid_argument("INT8 rows per tile must be 2 or 4");
    int8_matvec_=o.int8_matvec;int8_rows_per_tile_=o.int8_rows_per_tile;demand_paging_=o.demand_paging&&profile_==nullptr;
}
void Lfm2MoePipeline::trace(const char* stage,int layer,std::span<const float> v){if(!trace_)return;for(size_t i=0;i<std::min<size_t>(v.size(),16);++i)trace_<<position_<<','<<layer<<','<<stage<<','<<i<<','<<v[i]<<'\n';}
const std::vector<float>& Lfm2MoePipeline::forward(int token,bool compute_logits) {
    if(token<0||size_t(token)>=vocab_) throw std::out_of_range("input token");
    if(position_>=context_) throw std::out_of_range("context exhausted");
    dequantize_row(*embedding_,size_t(token),x_.data());
    for(size_t li=0;li<layers_count_;++li) {
        auto& l=layers_[li]; auto run=[&](const char* n,auto&& fn){if(profile_)profile_->measure(n,int64_t(position_),int(li),{},fn,true);else fn();};
        run("operator_norm",[&]{rms_norm(x_,l.attn_norm,eps_,norm_);});
        if(l.attention) {
            run("attention_projection",[&]{matvec(*l.q,norm_,q_);matvec(*l.k,norm_,k_);matvec(*l.v,norm_,v_);for(size_t h=0;h<heads_;++h)rms_head(std::span<float>(q_).subspan(h*head_dim_,head_dim_),l.q_norm,eps_);for(size_t h=0;h<kv_heads_;++h)rms_head(std::span<float>(k_).subspan(h*head_dim_,head_dim_),l.k_norm,eps_);rope_neox(q_,heads_,head_dim_,position_,rope_base_);rope_neox(k_,kv_heads_,head_dim_,position_,rope_base_);const size_t width=kv_heads_*head_dim_;std::copy(k_.begin(),k_.end(),l.keys.begin()+position_*width);std::copy(v_.begin(),v_.end(),l.values.begin()+position_*width);});
            run("attention",[&]{attention(q_,std::span<const float>(l.keys.data(),(position_+1)*kv_heads_*head_dim_),std::span<const float>(l.values.data(),(position_+1)*kv_heads_*head_dim_),heads_,kv_heads_,head_dim_,position_+1,attn_,pool_);matvec(*l.o,attn_,projection_);});
        } else run("shortconv",[&]{conv_forward(l,norm_);});
        run("operator_residual",[&]{for(size_t j=0;j<hidden_;++j)x_[j]+=projection_[j];});
        run("ffn_norm",[&]{rms_norm(x_,l.ffn_norm,eps_,norm_);});
        if(l.dense)run("dense_swiglu",[&]{matvec(*l.dense_gate,norm_,gate_);matvec(*l.dense_up,norm_,up_);for(size_t j=0;j<ff_;++j)gate_[j]=gate_[j]*sigmoid(gate_[j])*up_[j];matvec(*l.dense_down,std::span<const float>(gate_).first(ff_),ffn_out_);});
        else run("moe",[&]{moe(l,norm_);});
        run("ffn_residual",[&]{for(size_t j=0;j<hidden_;++j)x_[j]+=ffn_out_[j];});trace("layer",int(li),x_);if(demand_paging_)file_.trim_resident_pages();
    }
    ++position_;
    if(compute_logits){auto fn=[&]{rms_norm(x_,output_norm_,eps_,norm_);matvec(*output_,norm_,logits_);};if(profile_)profile_->measure("output_logits",int64_t(position_-1),-1,{},fn,true);else fn();}
    return logits_;
}
const std::vector<float>& Lfm2MoePipeline::forward_batch(std::span<const int>){throw std::logic_error("LFM2-MoE does not support batched prefill");}
}

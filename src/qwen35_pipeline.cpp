#include "ainfer/qwen35_pipeline.h"
#include "ainfer/quant.h"
#include "ainfer/profile.h"
#include "ainfer/explain.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#if defined(__AVX2__) || defined(_M_AVX2)
#include <immintrin.h>
#endif
namespace ainfer {
namespace {
size_t read_dim(const Gguf& f,const std::string& key) {
    auto v=f.get("qwen35."+key).unsigned_value();
    if (!v || v>10000000) throw std::runtime_error("invalid Qwen3.5 dimension: "+key);
    return size_t(v);
}
const Tensor* checked(const Gguf& f,const std::string& name,std::vector<uint64_t> shape) {
    const auto& t=f.tensor(name);
    if (t.shape!=shape) throw std::runtime_error("unexpected Qwen3.5 tensor shape: "+name);
    return &t;
}
std::vector<float> norm_weight(const Gguf& f,const std::string& name,size_t n) {
    const auto* t=checked(f,name,{n});
    std::vector<float> result(n); dequantize_row(*t,0,result.data()); return result;
}
float sigmoid(float x) { return 1.0f/(1.0f+std::exp(-x)); }
float silu(float x) { return x*sigmoid(x); }
float softplus(float x) { return x>20.0f ? x : std::log1p(std::exp(x)); }
// DeltaNet state rows are contiguous in key_dim. Keep a portable scalar path,
// and process eight FP32 elements at a time when the translation unit targets AVX2.
float decay_dot(float* state,const float* key,size_t n,float decay) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const __m256 vd=_mm256_set1_ps(decay);
    __m256 acc=_mm256_setzero_ps();
    size_t i=0;
    for(;i+8<=n;i+=8) {
        const __m256 s=_mm256_mul_ps(_mm256_loadu_ps(state+i),vd);
        _mm256_storeu_ps(state+i,s);
        acc=_mm256_add_ps(acc,_mm256_mul_ps(s,_mm256_loadu_ps(key+i)));
    }
    alignas(32) float lanes[8]; _mm256_store_ps(lanes,acc);
    float sum=lanes[0]+lanes[1]+lanes[2]+lanes[3]+lanes[4]+lanes[5]+lanes[6]+lanes[7];
    for(;i<n;++i) { state[i]*=decay; sum+=state[i]*key[i]; }
    return sum;
#else
    float sum=0.0f;
    for(size_t i=0;i<n;++i) { state[i]*=decay; sum+=state[i]*key[i]; }
    return sum;
#endif
}
float update_and_query(float* state,const float* key,const float* query,size_t n,float delta) {
#if defined(__AVX2__) || defined(_M_AVX2)
    const __m256 vd=_mm256_set1_ps(delta);
    __m256 acc=_mm256_setzero_ps();
    size_t i=0;
    for(;i+8<=n;i+=8) {
        const __m256 updated=_mm256_add_ps(_mm256_loadu_ps(state+i),_mm256_mul_ps(vd,_mm256_loadu_ps(key+i)));
        _mm256_storeu_ps(state+i,updated);
        acc=_mm256_add_ps(acc,_mm256_mul_ps(updated,_mm256_loadu_ps(query+i)));
    }
    alignas(32) float lanes[8]; _mm256_store_ps(lanes,acc);
    float sum=lanes[0]+lanes[1]+lanes[2]+lanes[3]+lanes[4]+lanes[5]+lanes[6]+lanes[7];
    for(;i<n;++i) { state[i]+=delta*key[i]; sum+=state[i]*query[i]; }
    return sum;
#else
    float sum=0.0f;
    for(size_t i=0;i<n;++i) { state[i]+=delta*key[i]; sum+=state[i]*query[i]; }
    return sum;
#endif
}
void rms(std::span<const float> x,std::span<const float> w,float eps,std::span<float> out) {
    double sum=0; for(float a:x) sum+=double(a)*a;
    const float scale=1.0f/std::sqrt(float(sum/double(x.size()))+eps);
    for(size_t i=0;i<x.size();++i)out[i]=x[i]*scale*w[i];
}
void rotate_qwen(std::span<float> x,size_t heads,size_t dim,size_t rotary,
                 std::span<const float> cosine,std::span<const float> sine) {
    const size_t pairs=rotary/2;
    if(x.size()!=heads*dim || rotary>dim || rotary%2 || cosine.size()<pairs || sine.size()<pairs)
        throw std::invalid_argument("Qwen3.5 RoPE shape mismatch");
    // GGML RoPE uses the interleaved pair layout: (0,1), (2,3), ... .
    for(size_t h=0;h<heads;++h)for(size_t pair=0;pair<pairs;++pair) {
        const size_t j=pair*2, i=h*dim+j;
        const float c=cosine[pair],s=sine[pair];
        const float a=x[i],b=x[i+1];
        x[i]=a*c-b*s; x[i+1]=a*s+b*c;
    }
}
void unit_norm(std::span<float> x,size_t heads,size_t width,float eps) {
    for(size_t h=0;h<heads;++h) {
        float* p=x.data()+h*width; double sum=0;
        for(size_t i=0;i<width;++i)sum+=double(p[i])*p[i];
        const float scale=1.0f/std::sqrt(float(sum)+eps);
        for(size_t i=0;i<width;++i)p[i]*=scale;
    }
}
}
Qwen35Config read_qwen35_config(const Gguf& f) {
    if(f.get("general.architecture").text()!="qwen35")throw std::runtime_error("not a Qwen3.5 GGUF");
    Qwen35Config c{};
    c.hidden=read_dim(f,"embedding_length"); c.layers=read_dim(f,"block_count");
    c.heads=read_dim(f,"attention.head_count"); c.kv_heads=read_dim(f,"attention.head_count_kv");
    c.head_dim=read_dim(f,"attention.key_length"); c.rope_dim=read_dim(f,"rope.dimension_count");
    c.intermediate=read_dim(f,"feed_forward_length"); c.vocab=f.get("tokenizer.ggml.tokens").array().size();
    c.trained_context=read_dim(f,"context_length"); c.ssm_conv_kernel=read_dim(f,"ssm.conv_kernel");
    c.ssm_state_size=read_dim(f,"ssm.state_size"); c.ssm_group_count=read_dim(f,"ssm.group_count");
    c.ssm_time_step_rank=read_dim(f,"ssm.time_step_rank"); c.ssm_inner_size=read_dim(f,"ssm.inner_size");
    c.full_attention_interval=read_dim(f,"full_attention_interval");
    c.eps=float(f.get("qwen35.attention.layer_norm_rms_epsilon").number());
    c.rope_base=f.get("qwen35.rope.freq_base").number();
    if(c.layers>256 || c.heads%c.kv_heads || c.rope_dim>c.head_dim || c.rope_dim%2 ||
       c.ssm_state_size==0 || c.ssm_inner_size%(2*c.ssm_state_size*c.ssm_group_count)!=0 ||
       !(c.eps>0) || !std::isfinite(c.eps) || !(c.rope_base>0) || !std::isfinite(c.rope_base))
        throw std::runtime_error("unsupported Qwen3.5 configuration");
    return c;
}
Qwen35Pipeline::Qwen35Pipeline(const Gguf& f,size_t context,size_t threads,const std::filesystem::path& trace_path)
    :file_(f),cfg_(read_qwen35_config(f)),context_(context),pool_(threads) {
    if(!context_ || context_>cfg_.trained_context || context_>32768)
        throw std::invalid_argument("context must be within Qwen3.5 limit and 1..32768");
    info_={"qwen35",cfg_.hidden,cfg_.layers,1,cfg_.heads,cfg_.kv_heads,cfg_.head_dim,cfg_.vocab,cfg_.trained_context};
    const size_t rope_pairs=cfg_.rope_dim/2;
    rope_cos_.resize(context_*rope_pairs);
    rope_sin_.resize(context_*rope_pairs);
    for(size_t pos=0;pos<context_;++pos)for(size_t pair=0;pair<rope_pairs;++pair) {
        const double frequency=std::pow(cfg_.rope_base,-double(pair*2)/double(cfg_.rope_dim));
        const double angle=double(pos)*frequency;
        rope_cos_[pos*rope_pairs+pair]=float(std::cos(angle));
        rope_sin_[pos*rope_pairs+pair]=float(std::sin(angle));
    }
    const size_t h=cfg_.hidden, qwidth=cfg_.heads*cfg_.head_dim, kvwidth=cfg_.kv_heads*cfg_.head_dim;
    embedding_=checked(f,"token_embd.weight",{h,cfg_.vocab});
    // This GGUF ties the vocabulary output matrix to token_embd.weight.
    output_=embedding_;
    output_norm_=norm_weight(f,"output_norm.weight",h);
    layers_.reserve(cfg_.layers);
    for(size_t i=0;i<cfg_.layers;++i) {
        const auto p="blk."+std::to_string(i)+"."; Layer l;
        l.attn_norm=checked(f,p+"attn_norm.weight",{h});
        l.post_norm=checked(f,p+"post_attention_norm.weight",{h});
        l.ffn_gate=checked(f,p+"ffn_gate.weight",{h,cfg_.intermediate});
        l.ffn_up=checked(f,p+"ffn_up.weight",{h,cfg_.intermediate});
        l.ffn_down=checked(f,p+"ffn_down.weight",{cfg_.intermediate,h});
        l.attn_w=norm_weight(f,p+"attn_norm.weight",h);
        l.post_w=norm_weight(f,p+"post_attention_norm.weight",h);
        if(f.tensors().contains(p+"ssm_a")) {
            l.linear=true;
            const size_t key_width=cfg_.ssm_group_count*cfg_.ssm_state_size;
            const size_t value_heads=cfg_.ssm_inner_size/cfg_.ssm_state_size;
            l.qkv=checked(f,p+"attn_qkv.weight",{h,2*key_width+cfg_.ssm_inner_size});
            l.gate=checked(f,p+"attn_gate.weight",{h,cfg_.ssm_inner_size});
            l.alpha=checked(f,p+"ssm_alpha.weight",{h,value_heads});
            l.beta=checked(f,p+"ssm_beta.weight",{h,value_heads});
            l.conv=checked(f,p+"ssm_conv1d.weight",{cfg_.ssm_conv_kernel,2*key_width+cfg_.ssm_inner_size});
            l.dt_bias=checked(f,p+"ssm_dt.bias",{value_heads});
            l.a_log=checked(f,p+"ssm_a",{value_heads});
            l.ssm_norm=checked(f,p+"ssm_norm.weight",{cfg_.ssm_state_size});
            l.ssm_out=checked(f,p+"ssm_out.weight",{cfg_.ssm_inner_size,h});
            l.ssm_norm_w=norm_weight(f,p+"ssm_norm.weight",cfg_.ssm_state_size);
            const size_t channels=2*key_width+cfg_.ssm_inner_size;
            l.conv_history.resize(channels*(cfg_.ssm_conv_kernel-1));
            l.recurrent.resize(value_heads*cfg_.ssm_state_size*cfg_.ssm_state_size);
        } else {
            l.q=checked(f,p+"attn_q.weight",{h,2*qwidth});
            l.k=checked(f,p+"attn_k.weight",{h,kvwidth});
            l.v=checked(f,p+"attn_v.weight",{h,kvwidth});
            l.o=checked(f,p+"attn_output.weight",{qwidth,h});
            l.q_norm=checked(f,p+"attn_q_norm.weight",{cfg_.head_dim});
            l.k_norm=checked(f,p+"attn_k_norm.weight",{cfg_.head_dim});
            l.q_norm_w=norm_weight(f,p+"attn_q_norm.weight",cfg_.head_dim);
            l.k_norm_w=norm_weight(f,p+"attn_k_norm.weight",cfg_.head_dim);
            l.keys.resize(context_*kvwidth); l.values.resize(context_*kvwidth);
        }
        layers_.push_back(std::move(l));
    }
    x_.resize(h); norm_.resize(h); projection_.resize(h); q_.resize(qwidth*2);
    k_.resize(kvwidth); v_.resize(kvwidth); attn_.resize(qwidth); gate_values_.resize(cfg_.intermediate);
    attention_scores_.resize(cfg_.heads*context_);
    up_.resize(cfg_.intermediate); logits_.resize(cfg_.vocab);
    // Allocate all per-forward scratch once.  These vectors are reused across
    // layers/tokens; only their contents change during forward().
    const size_t key_width=cfg_.ssm_group_count*cfg_.ssm_state_size;
    const size_t value_heads=cfg_.ssm_inner_size/cfg_.ssm_state_size;
    const size_t ssm_total=2*key_width+cfg_.ssm_inner_size;
    ssm_qkv_.resize(ssm_total);
    ssm_z_.resize(cfg_.ssm_inner_size);
    ssm_alpha_.resize(value_heads);
    ssm_beta_.resize(value_heads);
    ssm_activated_.resize(ssm_total);
    ssm_y_.resize(cfg_.ssm_inner_size);
    ssm_predicted_.resize(cfg_.ssm_state_size);
    ssm_delta_.resize(cfg_.ssm_state_size);
    full_qg_.resize(qwidth*2);
    const size_t int8_width=std::max({cfg_.hidden,cfg_.intermediate,cfg_.heads*cfg_.head_dim,cfg_.ssm_inner_size});
    int8_quant_.resize(int8_width);
    int8_scales_.resize((int8_width+31)/32);
    int8_sum16_.resize((int8_width+15)/16);
    constexpr size_t batch_tile=16;
    int8_batch_quant_.resize(batch_tile*int8_width);
    int8_batch_scales_.resize(batch_tile*((int8_width+31)/32));
    int8_batch_sum16_.resize(batch_tile*((int8_width+15)/16));
    if(!trace_path.empty()) {
        trace_.open(trace_path); if(!trace_)throw std::runtime_error("cannot open trace file");
        trace_<<"position,layer,stage,rms,max_abs,first_0,first_1,first_2,first_3\n"<<std::setprecision(9);
    }
}
size_t Qwen35Pipeline::kv_bytes() const {
    size_t bytes=0; for(const auto& l:layers_)bytes+=(l.keys.capacity()+l.values.capacity())*sizeof(float); return bytes;
}
void Qwen35Pipeline::reset() {
    position_=0;
    for(auto& l:layers_) {
        std::fill(l.keys.begin(),l.keys.end(),0.0f); std::fill(l.values.begin(),l.values.end(),0.0f);
        std::fill(l.conv_history.begin(),l.conv_history.end(),0.0f);
        std::fill(l.recurrent.begin(),l.recurrent.end(),0.0f);
    }
}
void Qwen35Pipeline::configure(const PipelineOptions& options) {
    if(options.int8_rows_per_tile!=2 && options.int8_rows_per_tile!=4)
        throw std::invalid_argument("INT8 rows per tile must be 2 or 4");
    int8_matvec_=options.int8_matvec;
    int8_rows_per_tile_=options.int8_rows_per_tile;
}
void Qwen35Pipeline::set_profile(Profile* profile) {
    profile_=profile; if(!profile_)return;
    profile_->memory("model file mapping",file_.file_bytes(),"read-only mapped GGUF weights");
    profile_->memory("attention KV cache",kv_bytes(),"Qwen3.5 full-attention blocks only");
    profile_->memory("attention score scratch",attention_scores_.capacity()*sizeof(float),"reused per-head score workspace");
    profile_->memory("RoPE sin/cos lookup",(rope_cos_.capacity()+rope_sin_.capacity())*sizeof(float),
                     "precomputed position-major rotary factors");
    uint64_t recurrent=0,conv=0;
    for(const auto& l:layers_){recurrent+=l.recurrent.capacity()*sizeof(float);conv+=l.conv_history.capacity()*sizeof(float);}
    profile_->memory("DeltaNet recurrent state",recurrent,"FP32 per-value-head matrix state");
    profile_->memory("DeltaNet convolution history",conv,"FP32 causal convolution history");
    profile_->memory("INT8 activation workspace",int8_quant_.capacity()*sizeof(int8_t)+int8_scales_.capacity()*sizeof(float)+int8_sum16_.capacity()*sizeof(int32_t)+int8_batch_quant_.capacity()*sizeof(int8_t)+int8_batch_scales_.capacity()*sizeof(float)+int8_batch_sum16_.capacity()*sizeof(int32_t),"reused single-token and batch quantization buffers");
}
void Qwen35Pipeline::quantize_input(std::span<const float> input) {
    if(input.size()>int8_quant_.size()) throw std::invalid_argument("Qwen3.5 INT8 input is wider than the workspace");
    quantize_int8(input,std::span<int8_t>(int8_quant_.data(),input.size()),
        std::span<float>(int8_scales_.data(),(input.size()+31)/32),
        std::span<int32_t>(int8_sum16_.data(),(input.size()+15)/16));
}
void Qwen35Pipeline::project(const Tensor& weight,std::span<const float> input,std::span<float> output) {
    if(!int8_matvec_ || (weight.type!=12 && weight.type!=14)) {
        matvec(weight,input,output,pool_);
        return;
    }
    quantize_input(input);
    matvec_int8_quantized(weight,std::span<const int8_t>(int8_quant_.data(),input.size()),
        std::span<const float>(int8_scales_.data(),(input.size()+31)/32),
        std::span<const int32_t>(int8_sum16_.data(),(input.size()+15)/16),output,pool_);
}
void Qwen35Pipeline::project_fused(std::span<const MatVecOutput> tasks,std::span<const float> input) {
    if(tasks.empty()) throw std::invalid_argument("Qwen3.5 fused projection requires tasks");
    bool quantized=int8_matvec_;
    for(const auto& task:tasks) {
        if(!task.weight) throw std::invalid_argument("null Qwen3.5 fused projection weight");
        quantized = quantized && (task.weight->type==12 || task.weight->type==14);
    }
    if(!quantized) {
        matvec_fused(tasks,input,pool_);
        return;
    }
    quantize_input(input);
    matvec_int8_quantized_fused(tasks,std::span<const int8_t>(int8_quant_.data(),input.size()),
        std::span<const float>(int8_scales_.data(),(input.size()+31)/32),
        std::span<const int32_t>(int8_sum16_.data(),(input.size()+15)/16),pool_,int8_rows_per_tile_);
}
void Qwen35Pipeline::trace(const char* stage,size_t layer,std::span<const float> values) {
    if(!trace_)return;
    double ss=0;float peak=0;for(float x:values){ss+=double(x)*x;peak=std::max(peak,std::abs(x));}
    trace_<<position_<<','<<layer<<','<<stage<<','<<std::sqrt(ss/double(values.size()))<<','<<peak;
    for(size_t i=0;i<4;++i)trace_<<','<<(i<values.size()?values[i]:0.0f);
    trace_<<'\n';
}
const std::vector<float>& Qwen35Pipeline::forward_batch(std::span<const int> tokens) {
    constexpr size_t tile=16;
    if(tokens.empty()) throw std::invalid_argument("Qwen3.5 batch prefill requires at least one token");
    if(tokens.size()>context_-position_) throw std::out_of_range("batched prefill exceeds context");
    for(int token:tokens)
        if(token<0 || size_t(token)>=cfg_.vocab) throw std::out_of_range("input token");
    if(profile_ || explain_ || trace_.is_open())
        throw std::logic_error("Qwen3.5 batch prefill does not support diagnostics");

    const size_t batch_total=tokens.size(), hidden=cfg_.hidden;
    const size_t qwidth=cfg_.heads*cfg_.head_dim, kvwidth=cfg_.kv_heads*cfg_.head_dim;
    const size_t ff=cfg_.intermediate, key_width=cfg_.ssm_group_count*cfg_.ssm_state_size;
    const size_t value_heads=cfg_.ssm_inner_size/cfg_.ssm_state_size;
    const size_t ssm_total=2*key_width+cfg_.ssm_inner_size;
    const size_t max_batch=std::min(tile,batch_total);
    // Keep batch scratch on the pipeline so repeated prefill calls only resize
    // already-owned vectors. The state pair scales with the requested token count;
    // all layer/tile intermediates are bounded by the 16-token tile.
    auto& states=batch_states_; states.resize(batch_total*hidden);
    auto& next_states=batch_next_states_; next_states.resize(batch_total*hidden);
    auto& normalized=batch_normalized_; normalized.resize(max_batch*hidden);
    auto& qg=batch_qg_; qg.resize(max_batch*2*qwidth);
    auto& q=batch_q_; q.resize(max_batch*qwidth);
    auto& k=batch_k_; k.resize(max_batch*kvwidth);
    auto& v=batch_v_; v.resize(max_batch*kvwidth);
    auto& attn=batch_attn_; attn.resize(max_batch*qwidth);
    auto& projected=batch_projected_; projected.resize(max_batch*hidden);
    auto& gate=batch_gate_; gate.resize(max_batch*ff);
    auto& up=batch_up_; up.resize(max_batch*ff);
    auto& ssm_qkv=batch_ssm_qkv_; ssm_qkv.resize(max_batch*ssm_total);
    auto& ssm_z=batch_ssm_z_; ssm_z.resize(max_batch*cfg_.ssm_inner_size);
    auto& ssm_alpha=batch_ssm_alpha_; ssm_alpha.resize(max_batch*value_heads);
    auto& ssm_beta=batch_ssm_beta_; ssm_beta.resize(max_batch*value_heads);
    auto& ssm_activated=batch_ssm_activated_; ssm_activated.resize(max_batch*ssm_total);
    auto& ssm_y=batch_ssm_y_; ssm_y.resize(max_batch*cfg_.ssm_inner_size);
    auto& predicted=batch_predicted_; predicted.resize(value_heads*cfg_.ssm_state_size);
    auto& delta=batch_delta_; delta.resize(value_heads*cfg_.ssm_state_size);
    for(size_t b=0;b<batch_total;++b)
        dequantize_row(*embedding_,size_t(tokens[b]),states.data()+b*hidden);

    auto project_batch=[&](std::span<const BatchMatVecOutput> tasks,
                           std::span<const float> input,size_t width,size_t batch) {
        bool supported=int8_matvec_&&width%256==0;
        for(const auto& task:tasks)
            supported=supported&&task.weight&&(task.weight->type==12||task.weight->type==14);
        if(!supported) {
            for(size_t b=0;b<batch;++b) {
                std::array<MatVecOutput,4> one{};
                if(tasks.size()>one.size()) throw std::logic_error("too many Qwen3.5 batch projections");
                for(size_t t=0;t<tasks.size();++t) {
                    const size_t rows=tasks[t].weight->shape.at(1);
                    one[t]={tasks[t].weight,tasks[t].output.subspan(b*rows,rows)};
                }
                project_fused(std::span<const MatVecOutput>(one.data(),tasks.size()),input.subspan(b*width,width));
            }
            return;
        }
        matmul_int8_batch_fused(tasks,batch,width,input,
            std::span<int8_t>(int8_batch_quant_.data(),batch*width),
            std::span<float>(int8_batch_scales_.data(),batch*(width/32)),
            std::span<int32_t>(int8_batch_sum16_.data(),batch*(width/16)),pool_);
    };

    for(size_t li=0;li<layers_.size();++li) {
        auto& layer=layers_[li];
        for(size_t first=0;first<batch_total;first+=tile) {
            const size_t count=std::min(tile,batch_total-first);
            const size_t abs_first=position_+first;
            auto state_in=std::span<const float>(states.data()+first*hidden,count*hidden);
            auto norm_out=std::span<float>(normalized.data(),count*hidden);
            for(size_t b=0;b<count;++b)
                rms(state_in.subspan(b*hidden,hidden),layer.attn_w,cfg_.eps,norm_out.subspan(b*hidden,hidden));
            auto state_out=std::span<float>(next_states.data()+first*hidden,count*hidden);
            if(layer.linear) {
                std::array<BatchMatVecOutput,4> tasks{{
                    {layer.qkv,std::span<float>(ssm_qkv.data(),count*ssm_total)},
                    {layer.gate,std::span<float>(ssm_z.data(),count*cfg_.ssm_inner_size)},
                    {layer.alpha,std::span<float>(ssm_alpha.data(),count*value_heads)},
                    {layer.beta,std::span<float>(ssm_beta.data(),count*value_heads)}}};
                project_batch(tasks,norm_out,hidden,count);
                const size_t history=cfg_.ssm_conv_kernel-1;
                const float* convw=reinterpret_cast<const float*>(layer.conv->data);
                for(size_t b=0;b<count;++b) {
                    const float* raw=ssm_qkv.data()+b*ssm_total;
                    float* activated=ssm_activated.data()+b*ssm_total;
                    for(size_t c=0;c<ssm_total;++c) {
                        float sum=0.0f;
                        float* hist=layer.conv_history.data()+c*history;
                        for(size_t tap=0;tap<history;++tap) sum+=hist[tap]*convw[c*cfg_.ssm_conv_kernel+tap];
                        sum+=raw[c]*convw[c*cfg_.ssm_conv_kernel+history];
                        activated[c]=silu(sum);
                        for(size_t tap=0;tap+1<history;++tap) hist[tap]=hist[tap+1];
                        hist[history-1]=raw[c];
                    }
                    auto qb=std::span<float>(activated,key_width);
                    auto kb=std::span<float>(activated+key_width,key_width);
                    auto vb=std::span<float>(activated+2*key_width,cfg_.ssm_inner_size);
                    unit_norm(qb,cfg_.ssm_group_count,cfg_.ssm_state_size,cfg_.eps);
                    unit_norm(kb,cfg_.ssm_group_count,cfg_.ssm_state_size,cfg_.eps);
                    const float qscale=1.0f/std::sqrt(float(cfg_.ssm_state_size));
                    for(float& value:qb)value*=qscale;
                    const float* alog=reinterpret_cast<const float*>(layer.a_log->data);
                    const float* dt=reinterpret_cast<const float*>(layer.dt_bias->data);
                    float* y=ssm_y.data()+b*cfg_.ssm_inner_size;
                    const float* z=ssm_z.data()+b*cfg_.ssm_inner_size;
                    for(size_t vh=0;vh<value_heads;++vh) {
                        const size_t kh=vh%cfg_.ssm_group_count;
                        const float decay=std::exp(alog[vh]*softplus(ssm_alpha[b*value_heads+vh]+dt[vh]));
                        const float beta=sigmoid(ssm_beta[b*value_heads+vh]);
                        float* state=layer.recurrent.data()+vh*cfg_.ssm_state_size*cfg_.ssm_state_size;
                        const float* khvec=kb.data()+kh*cfg_.ssm_state_size;
                        const float* qhvec=qb.data()+kh*cfg_.ssm_state_size;
                        const float* vhvec=vb.data()+vh*cfg_.ssm_state_size;
                        for(size_t value=0;value<cfg_.ssm_state_size;++value) {
                            float* row=state+value*cfg_.ssm_state_size;
                            const float prediction=decay_dot(row,khvec,cfg_.ssm_state_size,decay);
                            predicted[vh*cfg_.ssm_state_size+value]=prediction;
                            delta[vh*cfg_.ssm_state_size+value]=(vhvec[value]-prediction)*beta;
                        }
                        for(size_t value=0;value<cfg_.ssm_state_size;++value) {
                            float* row=state+value*cfg_.ssm_state_size;
                            const float update=delta[vh*cfg_.ssm_state_size+value];
                            y[vh*cfg_.ssm_state_size+value]=update_and_query(row,khvec,qhvec,cfg_.ssm_state_size,update);
                        }
                        double ss=0.0;
                        for(size_t j=0;j<cfg_.ssm_state_size;++j) ss+=double(y[vh*cfg_.ssm_state_size+j])*y[vh*cfg_.ssm_state_size+j];
                        const float scale=1.0f/std::sqrt(float(ss/double(cfg_.ssm_state_size))+cfg_.eps);
                        for(size_t j=0;j<cfg_.ssm_state_size;++j) {
                            const size_t ix=vh*cfg_.ssm_state_size+j;
                            y[ix]=y[ix]*scale*layer.ssm_norm_w[j]*silu(z[ix]);
                        }
                    }
                }
                std::array<BatchMatVecOutput,1> out_task{{
                    {layer.ssm_out,std::span<float>(projected.data(),count*hidden)}}};
                project_batch(out_task,std::span<const float>(ssm_y.data(),count*cfg_.ssm_inner_size),cfg_.ssm_inner_size,count);
            } else {
                std::array<BatchMatVecOutput,3> tasks{{
                    {layer.q,std::span<float>(qg.data(),count*2*qwidth)},
                    {layer.k,std::span<float>(k.data(),count*kvwidth)},
                    {layer.v,std::span<float>(v.data(),count*kvwidth)}}};
                project_batch(tasks,norm_out,hidden,count);
                for(size_t b=0;b<count;++b) {
                    float* qb=q.data()+b*qwidth;
                    float* kb=k.data()+b*kvwidth;
                    const float* qgb=qg.data()+b*2*qwidth;
                    for(size_t h=0;h<cfg_.heads;++h) {
                        float* head=qb+h*cfg_.head_dim;
                        std::copy_n(qgb+h*2*cfg_.head_dim,cfg_.head_dim,head);
                        rms(std::span<const float>(head,cfg_.head_dim),layer.q_norm_w,cfg_.eps,std::span<float>(head,cfg_.head_dim));
                    }
                    for(size_t h=0;h<cfg_.kv_heads;++h) {
                        float* head=kb+h*cfg_.head_dim;
                        rms(std::span<const float>(head,cfg_.head_dim),layer.k_norm_w,cfg_.eps,std::span<float>(head,cfg_.head_dim));
                    }
                    const auto cos=std::span<const float>(rope_cos_.data()+(abs_first+b)*(cfg_.rope_dim/2),cfg_.rope_dim/2);
                    const auto sin=std::span<const float>(rope_sin_.data()+(abs_first+b)*(cfg_.rope_dim/2),cfg_.rope_dim/2);
                    rotate_qwen(std::span<float>(qb,qwidth),cfg_.heads,cfg_.head_dim,cfg_.rope_dim,cos,sin);
                    rotate_qwen(std::span<float>(kb,kvwidth),cfg_.kv_heads,cfg_.head_dim,cfg_.rope_dim,cos,sin);
                    std::copy_n(kb,kvwidth,layer.keys.data()+(abs_first+b)*kvwidth);
                    std::copy_n(v.data()+b*kvwidth,kvwidth,layer.values.data()+(abs_first+b)*kvwidth);
                }
                for(size_t b=0;b<count;++b) {
                    const size_t live=(abs_first+b+1)*kvwidth;
                    attention(std::span<const float>(q.data()+b*qwidth,qwidth),
                        std::span<const float>(layer.keys.data(),live),std::span<const float>(layer.values.data(),live),
                        cfg_.heads,cfg_.kv_heads,cfg_.head_dim,abs_first+b+1,
                        std::span<float>(attn.data()+b*qwidth,qwidth),pool_,nullptr,
                        std::span<float>(attention_scores_.data(),cfg_.heads*(position_+b+1)));
                    const float* qgb=qg.data()+b*2*qwidth;
                    for(size_t h=0;h<cfg_.heads;++h)for(size_t j=0;j<cfg_.head_dim;++j) {
                        const size_t ix=h*cfg_.head_dim+j;
                        attn[b*qwidth+ix]*=sigmoid(qgb[h*2*cfg_.head_dim+cfg_.head_dim+j]);
                    }
                }
                std::array<BatchMatVecOutput,1> out_task{{
                    {layer.o,std::span<float>(projected.data(),count*hidden)}}};
                project_batch(out_task,std::span<const float>(attn.data(),count*qwidth),qwidth,count);
            }
            for(size_t i=0;i<count*hidden;++i) state_out[i]=state_in[i]+projected[i];
            for(size_t b=0;b<count;++b)
                rms(std::span<const float>(state_out.data()+b*hidden,hidden),layer.post_w,cfg_.eps,norm_out.subspan(b*hidden,hidden));
            std::array<BatchMatVecOutput,2> gu_tasks{{
                {layer.ffn_gate,std::span<float>(gate.data(),count*ff)},
                {layer.ffn_up,std::span<float>(up.data(),count*ff)}}};
            project_batch(gu_tasks,norm_out,hidden,count);
            for(size_t i=0;i<count*ff;++i) gate[i]=silu(gate[i])*up[i];
            std::array<BatchMatVecOutput,1> down_task{{
                {layer.ffn_down,std::span<float>(projected.data(),count*hidden)}}};
            project_batch(down_task,std::span<const float>(gate.data(),count*ff),ff,count);
            for(size_t i=0;i<count*hidden;++i) state_out[i]+=projected[i];
        }
        states.swap(next_states);
    }
    const float* final_state=states.data()+(batch_total-1)*hidden;
    rms(std::span<const float>(final_state,hidden),output_norm_,cfg_.eps,norm_);
    project(*output_,norm_,logits_);
    for(float value:logits_) if(!std::isfinite(value)) throw std::runtime_error("non-finite Qwen3.5 logits");
    position_+=batch_total;
    return logits_;
}
const std::vector<float>& Qwen35Pipeline::forward(int token,bool compute_logits) {
    if(token<0 || size_t(token)>=cfg_.vocab)throw std::out_of_range("input token");
    if(position_>=context_)throw std::out_of_range("context exhausted");
    auto run=[&] {
        dequantize_row(*embedding_,size_t(token),x_.data());
        const size_t qwidth=cfg_.heads*cfg_.head_dim,kvwidth=cfg_.kv_heads*cfg_.head_dim;
        const size_t key_width=cfg_.ssm_group_count*cfg_.ssm_state_size;
        const size_t value_heads=cfg_.ssm_inner_size/cfg_.ssm_state_size;
        for(size_t li=0;li<layers_.size();++li) {
            auto& l=layers_[li];
            rms(x_,l.attn_w,cfg_.eps,norm_);
            if(l.linear) {
                const size_t total=2*key_width+cfg_.ssm_inner_size;
                auto& qkv=ssm_qkv_;
                auto& z=ssm_z_;
                auto& alpha=ssm_alpha_;
                auto& beta=ssm_beta_;
                std::array<MatVecOutput,4> tasks{{{l.qkv,qkv},{l.gate,z},{l.alpha,alpha},{l.beta,beta}}};
                project_fused(tasks,norm_);
                const size_t history=cfg_.ssm_conv_kernel-1;
                auto& activated=ssm_activated_;
                const float* convw=reinterpret_cast<const float*>(l.conv->data);
                for(size_t c=0;c<total;++c) {
                    float sum=0;const float* hist=l.conv_history.data()+c*history;
                    for(size_t tap=0;tap<history;++tap)sum+=hist[tap]*convw[c*cfg_.ssm_conv_kernel+tap];
                    sum+=qkv[c]*convw[c*cfg_.ssm_conv_kernel+history];
                    activated[c]=silu(sum);
                    for(size_t tap=0;tap+1<history;++tap)l.conv_history[c*history+tap]=hist[tap+1];
                    l.conv_history[c*history+history-1]=qkv[c];
                }
                auto q=std::span<float>(activated.data(),key_width);
                auto k=std::span<float>(activated.data()+key_width,key_width);
                auto v=std::span<float>(activated.data()+2*key_width,cfg_.ssm_inner_size);
                unit_norm(q,cfg_.ssm_group_count,cfg_.ssm_state_size,cfg_.eps);
                unit_norm(k,cfg_.ssm_group_count,cfg_.ssm_state_size,cfg_.eps);
                const float q_scale=1.0f/std::sqrt(float(cfg_.ssm_state_size));
                for(float& value:q)value*=q_scale;
                const float* alog=reinterpret_cast<const float*>(l.a_log->data);
                const float* dt=reinterpret_cast<const float*>(l.dt_bias->data);
                auto& y=ssm_y_;
                auto& predicted=ssm_predicted_;
                auto& delta=ssm_delta_;
                for(size_t vh=0;vh<value_heads;++vh) {
                    const size_t kh=vh%cfg_.ssm_group_count;
                    // GGUF stores ssm_a as the already transformed negative decay
                    // coefficient (-exp(A_log)). The recurrent kernel is therefore
                    // exp(ssm_a * softplus(alpha + dt_bias)).
                    const float decay=std::exp(alog[vh]*softplus(alpha[vh]+dt[vh]));
                    const float b=sigmoid(beta[vh]);
                    float* state=l.recurrent.data()+vh*cfg_.ssm_state_size*cfg_.ssm_state_size;
                    const float* khvec=k.data()+kh*cfg_.ssm_state_size;
                    const float* qhvec=q.data()+kh*cfg_.ssm_state_size;
                    const float* vhvec=v.data()+vh*cfg_.ssm_state_size;
                    // State is [value_dim, key_dim], matching ggml's
                    // [head_v_dim, head_k_dim, n_head_v] view.
                    for(size_t value=0;value<cfg_.ssm_state_size;++value) {
                        float* row=state+value*cfg_.ssm_state_size;
                        const float prediction=decay_dot(row,khvec,cfg_.ssm_state_size,decay);
                        predicted[value]=prediction;
                        delta[value]=(vhvec[value]-prediction)*b;
                    }
                    // Apply the rank-1 delta and immediately accumulate the
                    // query read in the same state pass. The prediction above
                    // must complete first (delta couples every key), but this
                    // fuses two full state traversals into one.
                    for(size_t value=0;value<cfg_.ssm_state_size;++value) {
                        float* row=state+value*cfg_.ssm_state_size;
                        const float update=delta[value];
                        y[vh*cfg_.ssm_state_size+value]=update_and_query(row,khvec,qhvec,cfg_.ssm_state_size,update);
                    }
                    double ss=0;for(size_t j=0;j<cfg_.ssm_state_size;++j)ss+=double(y[vh*cfg_.ssm_state_size+j])*y[vh*cfg_.ssm_state_size+j];
                    float scale=1.0f/std::sqrt(float(ss/double(cfg_.ssm_state_size))+cfg_.eps);
                    for(size_t j=0;j<cfg_.ssm_state_size;++j) {
                        const size_t ix=vh*cfg_.ssm_state_size+j;
                        y[ix]=y[ix]*scale*l.ssm_norm_w[j]*silu(z[ix]);
                    }
                }
                project(*l.ssm_out,y,projection_);
                for(size_t i=0;i<cfg_.hidden;++i)x_[i]+=projection_[i];
            } else {
                auto& qg=full_qg_;
                std::array<MatVecOutput,3> tasks{{{l.q,qg},{l.k,k_},{l.v,v_}}};
                project_fused(tasks,norm_);
                // attn_q is laid out per head as [Q_head, gate_head], not
                // [all Q, all gates]. This is the ggml view used by qwen35.cpp.
                for(size_t h=0;h<cfg_.heads;++h)
                    std::copy_n(qg.data()+h*2*cfg_.head_dim,cfg_.head_dim,q_.data()+h*cfg_.head_dim);
                auto query=std::span<float>(q_.data(),qwidth);
                for(size_t h=0;h<cfg_.heads;++h)rms(std::span<const float>(query.data()+h*cfg_.head_dim,cfg_.head_dim),l.q_norm_w,cfg_.eps,std::span<float>(query.data()+h*cfg_.head_dim,cfg_.head_dim));
                for(size_t h=0;h<cfg_.kv_heads;++h)rms(std::span<const float>(k_.data()+h*cfg_.head_dim,cfg_.head_dim),l.k_norm_w,cfg_.eps,std::span<float>(k_.data()+h*cfg_.head_dim,cfg_.head_dim));
                rotate_qwen(query,cfg_.heads,cfg_.head_dim,cfg_.rope_dim,
                    std::span<const float>(rope_cos_.data()+position_*(cfg_.rope_dim/2),cfg_.rope_dim/2),
                    std::span<const float>(rope_sin_.data()+position_*(cfg_.rope_dim/2),cfg_.rope_dim/2));
                rotate_qwen(k_,cfg_.kv_heads,cfg_.head_dim,cfg_.rope_dim,
                    std::span<const float>(rope_cos_.data()+position_*(cfg_.rope_dim/2),cfg_.rope_dim/2),
                    std::span<const float>(rope_sin_.data()+position_*(cfg_.rope_dim/2),cfg_.rope_dim/2));
                std::copy(k_.begin(),k_.end(),l.keys.begin()+position_*kvwidth);
                std::copy(v_.begin(),v_.end(),l.values.begin()+position_*kvwidth);
                attention(query,std::span<const float>(l.keys.data(),(position_+1)*kvwidth),
                    std::span<const float>(l.values.data(),(position_+1)*kvwidth),cfg_.heads,cfg_.kv_heads,cfg_.head_dim,position_+1,attn_,pool_,nullptr,
                    std::span<float>(attention_scores_.data(),cfg_.heads*(position_+1)));
                for(size_t h=0;h<cfg_.heads;++h) for(size_t j=0;j<cfg_.head_dim;++j) attn_[h*cfg_.head_dim+j]*=sigmoid(qg[h*2*cfg_.head_dim+cfg_.head_dim+j]);
                project(*l.o,attn_,projection_);
                for(size_t i=0;i<cfg_.hidden;++i)x_[i]+=projection_[i];
            }
            rms(x_,l.post_w,cfg_.eps,norm_);
            std::array<MatVecOutput,2> ffn_tasks{{{l.ffn_gate,gate_values_},{l.ffn_up,up_}}};
            project_fused(ffn_tasks,norm_);
            for(size_t i=0;i<cfg_.intermediate;++i)gate_values_[i]=silu(gate_values_[i])*up_[i];
            project(*l.ffn_down,gate_values_,projection_);
            for(size_t i=0;i<cfg_.hidden;++i)x_[i]+=projection_[i];
            trace("block",li,x_);
        }
        if(compute_logits) {
            rms(x_,output_norm_,cfg_.eps,norm_); project(*output_,norm_,logits_);
            for(float value:logits_)if(!std::isfinite(value))throw std::runtime_error("non-finite Qwen3.5 logits");
        }
        ++position_;
    };
    if(profile_)profile_->measure("qwen35_forward",int64_t(position_),-1,Traffic{},run,true);else run();
    return logits_;
}
} // namespace ainfer

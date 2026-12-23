#include "ainfer/nanbeige_pipeline.h"
#include "ainfer/quant.h"
#include "ainfer/explain.h"
#include "ainfer/profile.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <stdexcept>
namespace ainfer {
ModelConfig read_config(const Gguf& f) {
    if (f.get("general.architecture").text() != "nanbeige") throw std::runtime_error("this engine currently supports the nanbeige architecture");
    auto n = [&](const char* s) { auto v = f.get(std::string("nanbeige.")+s).unsigned_value(); if (!v || v>10000000) throw std::runtime_error(std::string("invalid model dimension: ")+s); return size_t(v); };
    ModelConfig c{};
    c.hidden=n("embedding_length"); c.layers=n("block_count"); c.loops=n("num_loops");
    c.heads=n("attention.head_count"); c.kv_heads=n("attention.head_count_kv");
    c.head_dim=n("attention.key_length"); c.rope_dim=n("rope.dimension_count");
    c.intermediate=n("feed_forward_length"); c.vocab=n("vocab_size"); c.trained_context=n("context_length");
    c.eps=float(f.get("nanbeige.attention.layer_norm_rms_epsilon").number());
    c.rope_base=f.get("nanbeige.rope.freq_base").number();
    c.skip_loop_norm=f.get("nanbeige.skip_loop_final_norm").boolean();
    if (n("attention.value_length")!=c.head_dim || c.heads%c.kv_heads || c.rope_dim>c.head_dim || c.rope_dim%2 || c.layers>256 || c.loops>16 || c.heads>1024 || c.head_dim>4096 || c.hidden>65536 || c.intermediate>262144 || c.vocab>2000000 || !(c.eps>0) || !std::isfinite(c.eps) || !(c.rope_base>0) || !std::isfinite(c.rope_base)) throw std::runtime_error("unsupported model configuration");
    if (f.find("nanbeige.rope.scaling.type")) throw std::runtime_error("RoPE scaling is not implemented");
    return c;
}
namespace {
const Tensor* check(const Gguf& f,const std::string& name,std::vector<uint64_t> shape) {
    auto& t=f.tensor(name); if (t.shape!=shape) throw std::runtime_error("unexpected tensor shape: "+name); return &t;
}
std::vector<float> norm_weight(const Gguf& f,const std::string& name,size_t n) {
    auto t=check(f,name,{n}); std::vector<float> out(n); dequantize_row(*t,0,out.data()); return out;
}
}
NanbeigePipeline::NanbeigePipeline(const Gguf& f,size_t context,size_t threads,const std::filesystem::path& trace_path)
    :file_(f),cfg_(read_config(f)),context_(context),pool_(threads) {
    info_={"nanbeige",cfg_.hidden,cfg_.layers,cfg_.loops,cfg_.heads,cfg_.kv_heads,cfg_.head_dim,cfg_.vocab,cfg_.trained_context};
    if (!context_ || context_>cfg_.trained_context || context_>32768) throw std::invalid_argument("context must be within model limit and 1..32768");
    const size_t h=cfg_.hidden, d=cfg_.head_dim, q=cfg_.heads*d, kv=cfg_.kv_heads*d, ff=cfg_.intermediate;
    const uint64_t bytes=uint64_t(cfg_.layers)*cfg_.loops*context_*kv*2*sizeof(float);
    if (bytes>uint64_t(8)*1024*1024*1024) throw std::runtime_error("KV cache exceeds 8 GiB; choose a smaller context");
    embedding_=check(f,"token_embd.weight",{h,cfg_.vocab});
    output_=check(f,"output.weight",{h,cfg_.vocab});
    output_norm_=norm_weight(f,"output_norm.weight",h);
    for (size_t i=0;i<cfg_.layers;++i) {
        auto p="blk."+std::to_string(i)+".";
        Layer l{};
        l.q=check(f,p+"attn_q.weight",{h,q}); l.k=check(f,p+"attn_k.weight",{h,kv}); l.v=check(f,p+"attn_v.weight",{h,kv});
        l.o=check(f,p+"attn_output.weight",{q,h}); l.gate=check(f,p+"ffn_gate.weight",{h,ff});
        l.up=check(f,p+"ffn_up.weight",{h,ff}); l.down=check(f,p+"ffn_down.weight",{ff,h});
        l.attn_norm=norm_weight(f,p+"attn_norm.weight",h); l.ffn_norm=norm_weight(f,p+"ffn_norm.weight",h);
        layers_.push_back(std::move(l));
    }
    caches_.resize(cfg_.layers*cfg_.loops);
    for (auto& c:caches_) { c.keys.resize(context_*kv); c.values.resize(context_*kv); }
    x_.resize(h); norm_.resize(h); q_.resize(q); k_.resize(kv); v_.resize(kv);
    const size_t int8_width=std::max({h,q,kv,ff});
    int8_quant_.resize(int8_width); int8_scales_.resize((int8_width+31)/32);
    int8_sum16_.resize((int8_width+15)/16);
    attn_.resize(q); projection_.resize(h); gate_.resize(ff); up_.resize(ff); logits_.resize(cfg_.vocab);
    if (!trace_path.empty()) {
        trace_.open(trace_path);
        if (!trace_) throw std::runtime_error("cannot open trace file");
        trace_<<"position,logical_layer,stage,rms,max_abs,first_0,first_1,first_2,first_3\n"<<std::setprecision(9);
    }
}
size_t NanbeigePipeline::kv_bytes() const { return cfg_.layers*cfg_.loops*context_*cfg_.kv_heads*cfg_.head_dim*2*sizeof(float); }
void NanbeigePipeline::configure(const PipelineOptions& options) {
    set_int8_rows_per_tile(options.int8_rows_per_tile);
    int8_matvec_=options.int8_matvec;
}
void NanbeigePipeline::reset() { position_=0; }
void NanbeigePipeline::trace(const char* name,int layer,std::span<const float> values) {
    if (!trace_.is_open()) return;
    double ss=0; float max_abs=0;
    for (float v:values) { if (!std::isfinite(v)) throw std::runtime_error("non-finite activation in "+std::string(name)); ss+=double(v)*v; max_abs=std::max(max_abs,std::abs(v)); }
    trace_<<position_<<','<<layer<<','<<name<<','<<std::sqrt(ss/double(values.size()))<<','<<max_abs;
    for (size_t i=0;i<4;++i) trace_<<','<<(i<values.size()?values[i]:0);
    trace_<<'\n';
}
void NanbeigePipeline::set_profile(Profile* profile) {
    profile_=profile;
    if(!profile_)return;
    profile_->memory("model file mapping",file_.file_bytes(),"只读文件映射虚拟空间，实际驻留由 OS 管理");
    uint64_t cache=0;for(auto&c:caches_)cache+=(c.keys.capacity()+c.values.capacity())*sizeof(float);
    profile_->memory("KV cache",cache,"所有逻辑层的 FP32 K/V vector capacity；不含容器对象");
    uint64_t activations=0;
    for(auto* v:{&x_,&norm_,&q_,&k_,&v_,&attn_,&projection_,&gate_,&up_,&logits_})activations+=v->capacity()*sizeof(float);
    profile_->memory("activation buffers",activations,"持久工作缓冲，包括词表 logits；不含临时 scores");
    uint64_t norms=output_norm_.capacity()*sizeof(float);
    for(auto&l:layers_)norms+=(l.attn_norm.capacity()+l.ffn_norm.capacity())*sizeof(float);
    profile_->memory("copied norm weights",norms,"从映射复制到堆上的归一化权重");
    profile_->note("每步 profile 包含 OS 查询开销；比较优化时保持相同采样设置，并另外用关闭 profile 的运行检查整体速度。");
}
bool NanbeigePipeline::supports_batched_prefill() const {
    if(!int8_matvec_) return false;
    for(const auto& l:layers_) for(const Tensor* t:{l.q,l.k,l.v,l.o,l.gate,l.up,l.down})
        if(!t || (t->type!=12 && t->type!=14)) return false;
    return true;
}
const std::vector<float>& NanbeigePipeline::forward_batch(std::span<const int> tokens) {
    constexpr size_t tile=16;
    if(tokens.empty() || tokens.size()>context_-position_)
        throw std::out_of_range("batched prefill exceeds context");
    if(!supports_batched_prefill() || profile_ || explain_ || trace_.is_open())
        throw std::logic_error("batched prefill requires INT8 MatVec without diagnostics");
    for(int token:tokens) if(token<0 || size_t(token)>=cfg_.vocab) throw std::out_of_range("input token");

    const size_t batch_total=tokens.size(), h=cfg_.hidden, qwidth=cfg_.heads*cfg_.head_dim;
    const size_t kv_width=cfg_.kv_heads*cfg_.head_dim, ff=cfg_.intermediate;
    const size_t max_batch=std::min(tile,batch_total), max_width=std::max({h,qwidth,kv_width,ff});
    std::vector<float> states(batch_total*h), next_states(batch_total*h);
    std::vector<float> normalized(max_batch*h), q(max_batch*qwidth), k(max_batch*kv_width), v(max_batch*kv_width);
    std::vector<float> attn(max_batch*qwidth), projected_out(max_batch*h);
    std::vector<float> gate(max_batch*ff), up(max_batch*ff);
    std::vector<int8_t> quantized(max_batch*max_width);
    std::vector<float> scales(max_batch*((max_width+31)/32));
    std::vector<int32_t> sums(max_batch*((max_width+15)/16));
    for(size_t b=0;b<batch_total;++b)
        dequantize_row(*embedding_,size_t(tokens[b]),states.data()+b*h);

    auto quantize_batch=[&](std::span<const float> input,size_t width,size_t batch) {
        const size_t scale_stride=width/32, sum_stride=width/16;
        for(size_t b=0;b<batch;++b)
            quantize_int8(input.subspan(b*width,width),
                std::span<int8_t>(quantized.data()+b*width,width),
                std::span<float>(scales.data()+b*scale_stride,scale_stride),
                std::span<int32_t>(sums.data()+b*sum_stride,sum_stride));
    };
    auto project_batch=[&](std::span<const BatchMatVecOutput> tasks,
                           std::span<const float> input,size_t width,size_t batch) {
        quantize_batch(input,width,batch);
        matmul_int8_quantized_batch_fused(tasks,batch,width,
            std::span<const int8_t>(quantized.data(),batch*width),
            std::span<const float>(scales.data(),batch*(width/32)),
            std::span<const int32_t>(sums.data(),batch*(width/16)),pool_);
    };
    for(size_t loop=0;loop<cfg_.loops;++loop) {
        for(size_t li=0;li<cfg_.layers;++li) {
            const auto& layer=layers_[li];
            const size_t logical=loop*cfg_.layers+li;
            auto& cache=caches_[logical];
            for(size_t first=0;first<batch_total;first+=tile) {
                const size_t count=std::min(tile,batch_total-first);
                const size_t abs_first=position_+first;
                auto state_in=std::span<const float>(states.data()+first*h,count*h);
                auto norm_out=std::span<float>(normalized.data(),count*h);
                for(size_t b=0;b<count;++b)
                    rms_norm(state_in.subspan(b*h,h),layer.attn_norm,cfg_.eps,norm_out.subspan(b*h,h));
                std::array<BatchMatVecOutput,3> qkv_tasks{{
                    {layer.q,std::span<float>(q.data(),count*qwidth)},
                    {layer.k,std::span<float>(k.data(),count*kv_width)},
                    {layer.v,std::span<float>(v.data(),count*kv_width)}}};
                project_batch(qkv_tasks,norm_out,h,count);
                for(size_t b=0;b<count;++b) {
                    rope(std::span<float>(q.data()+b*qwidth,qwidth),cfg_.heads,cfg_.head_dim,cfg_.rope_dim,abs_first+b,cfg_.rope_base);
                    rope(std::span<float>(k.data()+b*kv_width,kv_width),cfg_.kv_heads,cfg_.head_dim,cfg_.rope_dim,abs_first+b,cfg_.rope_base);
                    std::copy_n(k.data()+b*kv_width,kv_width,cache.keys.data()+(abs_first+b)*kv_width);
                    std::copy_n(v.data()+b*kv_width,kv_width,cache.values.data()+(abs_first+b)*kv_width);
                }
                for(size_t b=0;b<count;++b) {
                    const size_t live=(abs_first+b+1)*kv_width;
                    attention(std::span<const float>(q.data()+b*qwidth,qwidth),
                        std::span<const float>(cache.keys.data(),live),
                        std::span<const float>(cache.values.data(),live),cfg_.heads,cfg_.kv_heads,
                        cfg_.head_dim,abs_first+b+1,
                        std::span<float>(attn.data()+b*qwidth,qwidth),pool_);
                }
                std::array<BatchMatVecOutput,1> o_task{{
                    {layer.o,std::span<float>(projected_out.data(),count*h)}}};
                project_batch(o_task,std::span<const float>(attn.data(),count*qwidth),qwidth,count);
                auto state_out=std::span<float>(next_states.data()+first*h,count*h);
                for(size_t i=0;i<count*h;++i) state_out[i]=state_in[i]+projected_out[i];
                for(size_t b=0;b<count;++b)
                    rms_norm(state_out.subspan(b*h,h),layer.ffn_norm,cfg_.eps,norm_out.subspan(b*h,h));
                std::array<BatchMatVecOutput,2> gu_tasks{{
                    {layer.gate,std::span<float>(gate.data(),count*ff)},
                    {layer.up,std::span<float>(up.data(),count*ff)}}};
                project_batch(gu_tasks,norm_out, h,count);
                for(size_t i=0;i<count*ff;++i) gate[i]=gate[i]/(1.0f+std::exp(-gate[i]))*up[i];
                std::array<BatchMatVecOutput,1> down_task{{
                    {layer.down,std::span<float>(projected_out.data(),count*h)}}};
                project_batch(down_task,std::span<const float>(gate.data(),count*ff),ff,count);
                for(size_t i=0;i<count*h;++i) state_out[i]+=projected_out[i];
            }
            states.swap(next_states);
        }
        if(loop+1<cfg_.loops && !cfg_.skip_loop_norm) {
            for(size_t b=0;b<batch_total;++b)
                rms_norm(std::span<const float>(states.data()+b*h,h),output_norm_,cfg_.eps,
                         std::span<float>(next_states.data()+b*h,h));
            states.swap(next_states);
        }
    }
    const float* final_state=states.data()+(batch_total-1)*h;
    rms_norm(std::span<const float>(final_state,h),output_norm_,cfg_.eps,norm_);
    if(output_->type==12 || output_->type==14) {
        const size_t blocks=h/32, sums16=h/16;
        quantize_int8(std::span<const float>(norm_.data(),h),
            std::span<int8_t>(int8_quant_.data(),h),
            std::span<float>(int8_scales_.data(),blocks),
            std::span<int32_t>(int8_sum16_.data(),sums16));
        matvec_int8_quantized(*output_,std::span<const int8_t>(int8_quant_.data(),h),
            std::span<const float>(int8_scales_.data(),blocks),
            std::span<const int32_t>(int8_sum16_.data(),sums16),logits_,pool_);
    } else matvec(*output_,norm_,logits_,pool_);
    for(float value:logits_) if(!std::isfinite(value)) throw std::runtime_error("non-finite logits");
    position_+=batch_total;
    int8_cache_valid_=false;
    return logits_;
}// This is the actual production forward path. Explanation observes the same kernels.
const std::vector<float>& NanbeigePipeline::forward(int token,bool compute_logits) {
    if (token<0 || size_t(token)>=cfg_.vocab) throw std::out_of_range("input token");
    if (position_>=context_) throw std::out_of_range("context exhausted");
    if(explain_) explain_->begin(position_,token,compute_logits);
    Explain* log=explain_ && explain_->active()?explain_:nullptr;
    int current_layer=-1;
    auto timed=[&](const std::string& name,const std::string& formula,std::span<const float> output,auto&& op,const Traffic& traffic=Traffic{}) {
        auto start=log?Explain::Clock::now():Explain::Clock::time_point{};
        if(profile_)profile_->measure(name,int64_t(position_),current_layer,traffic,op);
        else op();
        if(log)log->step(name,formula,output,start);
    };
    auto normalized=[&](const std::string& name,std::span<const float> weights) {
        if(log)log->norm(x_,weights,cfg_.eps);
        timed(name,"y[i] = x[i] * inverse_rms * norm_weight[i]; shape=["+std::to_string(x_.size())+"]",norm_,[&]{rms_norm(x_,weights,cfg_.eps,norm_);},Traffic{uint64_t(x_.size())*12,uint64_t(norm_.size())*4,0,0});
        int8_cache_valid_=false;
    };
    auto projected=[&](const std::string& name,const Tensor& weight,std::span<const float> input,std::span<float> output) {
        if(log)log->matrix(weight,input);
        timed(name,"y[row] = sum_j dequant(W[row,j]) * x[j]; input=["+std::to_string(input.size())+"] output=["+std::to_string(output.size())+"]",output,[&]{
            if(!int8_matvec_ || (weight.type!=12 && weight.type!=14)) { matvec(weight,input,output,pool_); return; }
            if(!int8_cache_valid_ || int8_cached_input_!=input.data() || int8_cached_size_!=input.size()) {
                quantize_int8(input,std::span<int8_t>(int8_quant_.data(),input.size()),
                              std::span<float>(int8_scales_.data(),(input.size()+31)/32),
                              std::span<int32_t>(int8_sum16_.data(),(input.size()+15)/16));
                int8_cached_input_=input.data(); int8_cached_size_=input.size(); int8_cache_valid_=true;
            }
            matvec_int8_quantized(weight,std::span<const int8_t>(int8_quant_.data(),input.size()),
                                  std::span<const float>(int8_scales_.data(),(input.size()+31)/32),
                                  std::span<const int32_t>(int8_sum16_.data(),(input.size()+15)/16),
                                  output,pool_);
        },Traffic{weight.bytes+uint64_t(input.size())*4,uint64_t(output.size())*4,weight.bytes,(weight.type==12 || weight.type==14)?uint64_t(std::min(pool_.size(),output.size()))*256*4:0});
    };
    auto projected_group=[&](const std::string& name,std::initializer_list<MatVecOutput> outputs,
                             std::span<const float> input) {
        const std::span<const MatVecOutput> tasks(outputs.begin(), outputs.size());
        uint64_t read=0,write=0,weights=0; size_t max_rows=0; bool quantized=int8_matvec_;
        for(const auto& task:tasks) {
            if(!task.weight) throw std::invalid_argument("null fused projection weight");
            if(log) log->matrix(*task.weight,input);
            read += task.weight->bytes + uint64_t(input.size())*4;
            write += uint64_t(task.output.size())*4;
            weights += task.weight->bytes;
            max_rows=std::max(max_rows,task.output.size());
            quantized = quantized && (task.weight->type==12 || task.weight->type==14);
        }
        const uint64_t scratch=quantized?uint64_t(std::min(pool_.size(),max_rows))*256*4:0;
        timed(name,"fused projections: shared input shape=["+std::to_string(input.size())+"] outputs="+
              std::to_string(tasks.size()),tasks.front().output,[&]{
            if(!quantized) { matvec_fused(tasks,input,pool_); return; }
            if(!int8_cache_valid_ || int8_cached_input_!=input.data() || int8_cached_size_!=input.size()) {
                quantize_int8(input,std::span<int8_t>(int8_quant_.data(),input.size()),
                              std::span<float>(int8_scales_.data(),(input.size()+31)/32),
                              std::span<int32_t>(int8_sum16_.data(),(input.size()+15)/16));
                int8_cached_input_=input.data(); int8_cached_size_=input.size(); int8_cache_valid_=true;
            }
            matvec_int8_quantized_fused(tasks,std::span<const int8_t>(int8_quant_.data(),input.size()),
                std::span<const float>(int8_scales_.data(),(input.size()+31)/32),
                std::span<const int32_t>(int8_sum16_.data(),(input.size()+15)/16),pool_,int8_rows_per_tile_);
        },Traffic{read,write,weights,scratch});
    };
    if(log)log->stream()<<"  embedding tensor="<<embedding_->name<<" token_row="<<token<<" type="<<type_name(embedding_->type)
                         <<" row_bytes="<<embedding_->row_bytes()<<"\n";
    timed("embedding","x = dequant(token_embd.weight[token,:])",x_,[&]{dequantize_row(*embedding_,size_t(token),x_.data());},Traffic{embedding_->row_bytes(),uint64_t(x_.size())*4,embedding_->row_bytes(),0});
    trace("embedding",-1,x_);
    size_t kv_width=cfg_.kv_heads*cfg_.head_dim;
    for (size_t loop=0;loop<cfg_.loops;++loop) {
        for (size_t i=0;i<cfg_.layers;++i) {
            const auto& l=layers_[i]; size_t logical=loop*cfg_.layers+i; auto& cache=caches_[logical];
            current_layer=int(logical);
            if(log)log->layer(loop,i,logical);
            normalized("attn_norm",l.attn_norm);
            projected_group("qkv_projection",{{l.q,q_},{l.k,k_},{l.v,v_}},norm_);
            if(log)log->rotation(q_,cfg_.rope_dim,position_,cfg_.rope_base);
            timed("q_rope","Q adjacent-pair rotation; shape=["+std::to_string(cfg_.heads)+","+std::to_string(cfg_.head_dim)+"]",q_,[&]{rope(q_,cfg_.heads,cfg_.head_dim,cfg_.rope_dim,position_,cfg_.rope_base);},Traffic{uint64_t(cfg_.heads)*cfg_.rope_dim*4,uint64_t(cfg_.heads)*cfg_.rope_dim*4,0,0});
            if(log)log->rotation(k_,cfg_.rope_dim,position_,cfg_.rope_base);
            timed("k_rope","K adjacent-pair rotation; shape=["+std::to_string(cfg_.kv_heads)+","+std::to_string(cfg_.head_dim)+"]",k_,[&]{rope(k_,cfg_.kv_heads,cfg_.head_dim,cfg_.rope_dim,position_,cfg_.rope_base);},Traffic{uint64_t(cfg_.kv_heads)*cfg_.rope_dim*4,uint64_t(cfg_.kv_heads)*cfg_.rope_dim*4,0,0});
            timed("kv_write","cache[logical_layer,position,:] = current K,V; 每组写入 "+std::to_string(kv_width*sizeof(float))+" bytes",k_,[&]{
                std::copy(k_.begin(),k_.end(),cache.keys.begin()+position_*kv_width);
                std::copy(v_.begin(),v_.end(),cache.values.begin()+position_*kv_width);
            },Traffic{uint64_t(kv_width)*8,uint64_t(kv_width)*8,0,0});
            size_t live=(position_+1)*kv_width;
            if(log)log->stream()<<"  KV logical_layer="<<logical<<" float_offset="<<position_*kv_width
                <<" live_shape=["<<position_+1<<','<<cfg_.kv_heads<<','<<cfg_.head_dim<<"] per_K_or_V_live_bytes="<<live*sizeof(float)
                <<"\n  GQA: kv_head = query_head / "<<cfg_.heads/cfg_.kv_heads<<"; causal positions=[0,"<<position_<<"]\n";
            AttentionDetails detail;
            timed("attention","scores=Q*K^T/sqrt(head_dim); p=softmax(scores); output=sum_t p[t]*V[t]",attn_,[&]{
                attention(q_,std::span<const float>(cache.keys.data(),live),std::span<const float>(cache.values.data(),live),cfg_.heads,cfg_.kv_heads,cfg_.head_dim,position_+1,attn_,pool_,log?&detail:nullptr);
            },Traffic{uint64_t(cfg_.heads)*cfg_.head_dim*(1+2*(position_+1))*4,uint64_t(attn_.size())*4,0,uint64_t(std::min(pool_.size(),cfg_.heads))*(position_+1)*4});
            if(log) {
                auto& out=log->stream();
                out<<"  Attention head 0: score_ms="<<detail.score_ms<<" softmax_ms="<<detail.softmax_ms<<" weighted_sum_ms="<<detail.weighted_sum_ms<<" (单 head 子步骤，非所有线程合计)\n";
                log->values("head0 scaled scores",detail.raw_scores);
                log->values("head0 softmax probabilities",detail.probabilities);
                double sum=0;for(float p:detail.probabilities)sum+=p;
                out<<"  head0 probability_sum="<<sum<<"\n";
                double dot=0;for(size_t j=0;j<cfg_.head_dim;++j)dot+=double(q_[j])*cache.keys[j];
                out<<"  示例 score[t=0] = dot(Q_head0,K_position0) / sqrt("<<cfg_.head_dim<<") = "<<dot/std::sqrt(double(cfg_.head_dim))<<" (示例使用 double 求和)\n";
                out<<"  示例 output[head0,0] = sum_t p[t]*V[t,0,0], 第一项="<<detail.probabilities[0]<<" * "<<cache.values[0]<<"\n";
            }
            projected("o_projection",*l.o,attn_,projection_);
            if(log)log->stream()<<"  residual[0]: "<<x_[0]<<" + "<<projection_[0]<<'\n';
            timed("attention_residual","x[i] += attention_projection[i]",x_,[&]{for(size_t j=0;j<x_.size();++j)x_[j]+=projection_[j];},Traffic{uint64_t(x_.size())*8,uint64_t(x_.size())*4,0,0});
            trace("attention_residual",int(logical),x_);
            normalized("ffn_norm",l.ffn_norm);
            projected_group("gate_up_projection",{{l.gate,gate_},{l.up,up_}},norm_);
            if(log)log->stream()<<"  SwiGLU first: gate="<<gate_[0]<<" up="<<up_[0]<<" -> gate/(1+exp(-gate))*up\n";
            timed("swiglu","gate[i] = gate[i]/(1+exp(-gate[i])) * up[i]",gate_,[&]{
                for(size_t j=0;j<gate_.size();++j)gate_[j]=gate_[j]/(1.0f+std::exp(-gate_[j]))*up_[j];
            },Traffic{uint64_t(gate_.size())*8,uint64_t(gate_.size())*4,0,0});
            projected("down_projection",*l.down,gate_,projection_);
            if(log)log->stream()<<"  residual[0]: "<<x_[0]<<" + "<<projection_[0]<<'\n';
            timed("ffn_residual","x[i] += ffn_down[i]",x_,[&]{for(size_t j=0;j<x_.size();++j)x_[j]+=projection_[j];},Traffic{uint64_t(x_.size())*8,uint64_t(x_.size())*4,0,0});
            trace("ffn_residual",int(logical),x_);
        }
        if (loop+1<cfg_.loops && !cfg_.skip_loop_norm) {
            normalized("loop_final_norm",output_norm_);
            timed("loop_state_copy","x = normalized state; 下一轮复用物理权重，使用独立 KV Cache",x_,[&]{x_=norm_;},Traffic{uint64_t(x_.size())*4,uint64_t(x_.size())*4,0,0});
            trace("loop_norm",int((loop+1)*cfg_.layers-1),x_);
        }
    }
    current_layer=-1;
    if (compute_logits) {
        normalized("final_norm",output_norm_);
        projected("vocabulary_projection",*output_,norm_,logits_);
        trace("logits",-1,logits_);
        for(float v:logits_)if(!std::isfinite(v))throw std::runtime_error("non-finite logits");
    } else if(log)log->stream()<<"\nSKIP final_norm/vocabulary_projection: 非最后一个 prompt token，只更新 KV Cache；返回的 logits 不代表当前位置。\n";
    ++position_;
    if(log){log->stream()<<"position advanced to "<<position_<<'\n';log->end();}
    return logits_;
}
} // namespace ainfer

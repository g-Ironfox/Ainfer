#include "ainfer/model.h"
#include "ainfer/quant.h"
#include <algorithm>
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
Model::Model(const Gguf& f,size_t context,size_t threads,const std::filesystem::path& trace_path)
    :file_(f),cfg_(read_config(f)),context_(context),pool_(threads) {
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
    attn_.resize(q); projection_.resize(h); gate_.resize(ff); up_.resize(ff); logits_.resize(cfg_.vocab);
    if (!trace_path.empty()) {
        trace_.open(trace_path);
        if (!trace_) throw std::runtime_error("cannot open trace file");
        trace_<<"position,logical_layer,stage,rms,max_abs,first_0,first_1,first_2,first_3\n"<<std::setprecision(9);
    }
}
size_t Model::kv_bytes() const { return cfg_.layers*cfg_.loops*context_*cfg_.kv_heads*cfg_.head_dim*2*sizeof(float); }
void Model::reset() { position_=0; }
void Model::trace(const char* name,int layer,std::span<const float> values) {
    if (!trace_.is_open()) return;
    double ss=0; float max_abs=0;
    for (float v:values) { if (!std::isfinite(v)) throw std::runtime_error("non-finite activation in "+std::string(name)); ss+=double(v)*v; max_abs=std::max(max_abs,std::abs(v)); }
    trace_<<position_<<','<<layer<<','<<name<<','<<std::sqrt(ss/double(values.size()))<<','<<max_abs;
    for (size_t i=0;i<4;++i) trace_<<','<<(i<values.size()?values[i]:0);
    trace_<<'\n';
}
const std::vector<float>& Model::forward(int token,bool compute_logits) {
    if (token<0 || size_t(token)>=cfg_.vocab) throw std::out_of_range("input token");
    if (position_>=context_) throw std::out_of_range("context exhausted");
    dequantize_row(*embedding_,size_t(token),x_.data()); trace("embedding",-1,x_);
    size_t kv_width=cfg_.kv_heads*cfg_.head_dim;
    for (size_t loop=0;loop<cfg_.loops;++loop) {
        for (size_t i=0;i<cfg_.layers;++i) {
            const auto& l=layers_[i]; size_t logical=loop*cfg_.layers+i; auto& cache=caches_[logical];
            rms_norm(x_,l.attn_norm,cfg_.eps,norm_);
            matvec(*l.q,norm_,q_,pool_); matvec(*l.k,norm_,k_,pool_); matvec(*l.v,norm_,v_,pool_);
            rope(q_,cfg_.heads,cfg_.head_dim,cfg_.rope_dim,position_,cfg_.rope_base);
            rope(k_,cfg_.kv_heads,cfg_.head_dim,cfg_.rope_dim,position_,cfg_.rope_base);
            std::copy(k_.begin(),k_.end(),cache.keys.begin()+position_*kv_width);
            std::copy(v_.begin(),v_.end(),cache.values.begin()+position_*kv_width);
            size_t live=(position_+1)*kv_width;
            attention(q_,std::span<const float>(cache.keys.data(),live),std::span<const float>(cache.values.data(),live),cfg_.heads,cfg_.kv_heads,cfg_.head_dim,position_+1,attn_,pool_);
            matvec(*l.o,attn_,projection_,pool_);
            for (size_t j=0;j<x_.size();++j) x_[j]+=projection_[j];
            trace("attention_residual",int(logical),x_);
            rms_norm(x_,l.ffn_norm,cfg_.eps,norm_);
            matvec(*l.gate,norm_,gate_,pool_); matvec(*l.up,norm_,up_,pool_);
            for (size_t j=0;j<gate_.size();++j) gate_[j]=gate_[j]/(1.0f+std::exp(-gate_[j]))*up_[j];
            matvec(*l.down,gate_,projection_,pool_);
            for (size_t j=0;j<x_.size();++j) x_[j]+=projection_[j];
            trace("ffn_residual",int(logical),x_);
        }
        if (loop+1<cfg_.loops && !cfg_.skip_loop_norm) {
            rms_norm(x_,output_norm_,cfg_.eps,norm_); x_=norm_; trace("loop_norm",int((loop+1)*cfg_.layers-1),x_);
        }
    }
    if (compute_logits) {
        rms_norm(x_,output_norm_,cfg_.eps,norm_); matvec(*output_,norm_,logits_,pool_); trace("logits",-1,logits_);
        for (float v:logits_) if (!std::isfinite(v)) throw std::runtime_error("non-finite logits");
    }
    ++position_; return logits_;
}
} // namespace ainfer

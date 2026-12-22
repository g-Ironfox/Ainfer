#include "ainfer/model.h"
#include "ainfer/tokenizer.h"
#include "ainfer/profile.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace ainfer;
namespace {
void require(bool b,const char* s) { if (!b) throw std::runtime_error(s); }
void equal(const std::vector<float>& a,const std::vector<float>& b) {
    require(a.size()==b.size(),"logit shape");
    for (size_t i=0;i<a.size();++i) if (!std::isfinite(a[i]) || std::abs(a[i]-b[i])>1e-5f) throw std::runtime_error("reset/thread-count changed logits");
}
}
int main(int argc,char** argv) {
    try {
        require(argc==2,"expected model path"); Gguf f(argv[1]); Tokenizer t(f);
        for (const std::string& s:std::vector<std::string>{"Hello world!","  multiple   spaces\nnext line\tend",std::string("\xe4\xbd\xa0\xe5\xa5\xbd\xef\xbc\x8c\xe4\xb8\x96\xe7\x95\x8c\xef\xbc\x81"),std::string("emoji \xf0\x9f\xa6\x8a and bytes \x01")}) {
            auto ids=t.encode(s,false,false); require(t.decode(ids)==s,"UTF-8/whitespace/byte-fallback round trip");
        }
        auto literal=t.encode("<|im_end|>",false,false);
        require(std::find(literal.begin(),literal.end(),t.eos())==literal.end(),"raw text recognized as control token");
        auto special=t.encode("<|im_start|>user\nHi<|im_end|>",true,true);
        require(special.front()==t.bos(),"chat BOS"); require(special[1]!=t.bos(),"duplicated chat BOS");
        require(special.back()==t.eos(),"chat EOS");
        require(t.decode(special,false,true)=="<|im_start|>user\nHi<|im_end|>","chat special-token boundary round trip");
        Model m(f,2,4); auto a=m.forward(t.bos()); auto b=m.forward(262);
        require(a!=b,"different positions should change logits");
        bool threw=false;try {m.forward(t.bos());}catch(const std::out_of_range&){threw=true;}
        require(threw,"context exhaustion must fail");
        Profile profile("model-integration-profile");profile.phase("integration");m.set_profile(&profile);
        m.reset();require(a==m.forward(t.bos()),"profiling changed real-model logits");
        require(b==m.forward(262),"profiling changed real-model KV logits");profile.save();
        Model serial(f,2,1); equal(a,serial.forward(t.bos())); equal(b,serial.forward(262));
        Model int8(f,2,4); int8.set_int8_matvec(true);
        auto fast=int8.forward(t.bos());
        float max_err=0, max_abs=0; for(size_t i=0;i<a.size();++i){if(!std::isfinite(fast[i]))throw std::runtime_error("int8 nonfinite logits"); max_err=std::max(max_err,std::abs(fast[i]-a[i])); max_abs=std::max(max_abs,std::abs(a[i]));}
        require(max_err<1.0f,"experimental INT8 logits error too large"); std::cout<<"INT8 first-token max_abs_logit_error="<<max_err<<" baseline_max_abs="<<max_abs<<"\n";
        std::vector<int> batch_tokens;
        for(int i=0;i<17;++i) batch_tokens.push_back(i==0?t.bos():262+i);
        Model sequential_batch(f,32,4); sequential_batch.set_int8_matvec(true);
        const std::vector<float>* sequential_logits=nullptr;
        for(int id:batch_tokens) sequential_logits=&sequential_batch.forward(id);
        Model batched(f,32,4); batched.set_int8_matvec(true);
        require(batched.supports_batched_prefill(),"Q4/Q6 model should support batched prefill");
        const auto& batch_logits=batched.forward_batch(batch_tokens);
        require(batched.position()==batch_tokens.size(),"batch position update");
        float batch_error=0;
        for(size_t i=0;i<batch_logits.size();++i)
            batch_error=std::max(batch_error,std::abs(batch_logits[i]-(*sequential_logits)[i]));
        require(batch_error<1.0f,"batched prefill logits diverge from sequential INT8");
        auto sequential_next=sequential_batch.forward(300);
        auto batched_next=batched.forward(300);
        float continuation_error=0;
        for(size_t i=0;i<batched_next.size();++i)
            continuation_error=std::max(continuation_error,std::abs(batched_next[i]-sequential_next[i]));
        require(continuation_error<1.0f,"batched KV cache diverges on decode continuation");
        std::cout<<"Batched prefill 17-token max_logit_error="<<batch_error
                 <<" continuation_error="<<continuation_error<<"\n";
        std::cout<<"Model integration passed: tokenizer, context limit, KV reset, 1/4-thread consistency\n";
        return 0;
    } catch(const std::exception& e) {std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

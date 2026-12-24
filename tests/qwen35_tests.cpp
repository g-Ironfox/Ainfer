#include "ainfer/pipeline.h"
#include "ainfer/tokenizer.h"
#include <cmath>
#include <algorithm>
#include <iostream>
#include <stdexcept>
using namespace ainfer;
int main(int argc,char**argv){
    try {
        if(argc!=2)throw std::runtime_error("expected Qwen3.5 GGUF path");
        Gguf file(argv[1]);
        if(detect_pipeline_family(file)!=PipelineFamily::qwen35)throw std::runtime_error("wrong pipeline family");
        Tokenizer tokenizer(file);
        if(tokenizer.bos()!=-1)throw std::runtime_error("expected tokenizer without BOS metadata");
        const std::string text="hello world\n只回答：2+2";
        auto ids=tokenizer.encode(text,false,false);
        if(ids.empty()||tokenizer.decode(ids,false,true)!=text)throw std::runtime_error("GPT-2 byte-BPE round trip failed");
        auto prompt=tokenizer.encode(tokenizer.chat_prompt("hello",false),false,true);
        if(prompt.empty()||prompt.front()!=tokenizer.id("<|im_start|>"))throw std::runtime_error("Qwen chat template special-token parsing failed");
        auto model=create_pipeline(file,8,2);
        if(model->info().architecture!="qwen35"||model->info().layers!=32)throw std::runtime_error("factory built wrong Qwen pipeline");
        model->configure(PipelineOptions{});
        const auto& first=model->forward(ids.front());
        if(first.size()!=model->info().vocab)throw std::runtime_error("Qwen logits shape mismatch");
        auto saved=first;
        model->reset();
        const auto& second=model->forward(ids.front());
        if(saved.size()!=second.size())throw std::runtime_error("reset logits shape mismatch");
        for(size_t i=0;i<saved.size();++i)if(!std::isfinite(second[i])||std::abs(saved[i]-second[i])>1.0e-5f)throw std::runtime_error("Qwen reset is not deterministic");
        // A small semantic sentinel catches the common DeltaNet mistakes:
        // transposed recurrent state, wrong tiled head mapping, or the old
        // transformed-vs-untransformed ssm_a decay formula.
        auto arithmetic=tokenizer.encode("2+2=",false,false);
        model->reset();
        std::vector<float> arithmetic_logits;
        for(int token:arithmetic)arithmetic_logits=model->forward(token);
        const auto predicted=std::distance(arithmetic_logits.begin(),std::max_element(arithmetic_logits.begin(),arithmetic_logits.end()));
        if(predicted!=tokenizer.id("4"))throw std::runtime_error("Qwen DeltaNet arithmetic sentinel mismatch");
        const auto sequential_logits=arithmetic_logits;
        model->reset();
        if(!model->supports_batched_prefill())throw std::runtime_error("Qwen batch prefill capability not advertised");
        const auto& batch_logits=model->forward_batch(arithmetic);
        if(model->position()!=arithmetic.size() || batch_logits.size()!=sequential_logits.size())
            throw std::runtime_error("Qwen batch prefill state/logit shape mismatch");
        for(size_t i=0;i<batch_logits.size();++i)
            if(!std::isfinite(batch_logits[i]) || std::abs(batch_logits[i]-sequential_logits[i])>1.0e-5f)
                throw std::runtime_error("Qwen batch prefill differs from token-wise execution");
        auto int8_model=create_pipeline(file,8,2);
        int8_model->configure(PipelineOptions{true,2});
        int8_model->reset();
        std::vector<float> int8_logits;
        for(int token:arithmetic)int8_logits=int8_model->forward(token);
        const auto int8_predicted=std::distance(int8_logits.begin(),std::max_element(int8_logits.begin(),int8_logits.end()));
        if(int8_predicted!=tokenizer.id("4"))throw std::runtime_error("Qwen INT8 arithmetic sentinel mismatch");
        const auto int8_sequential_logits=int8_logits;
        int8_model->reset();
        const auto& int8_batch_logits=int8_model->forward_batch(arithmetic);
        if(int8_model->position()!=arithmetic.size() || int8_batch_logits.size()!=int8_sequential_logits.size())
            throw std::runtime_error("Qwen INT8 batch prefill state/logit shape mismatch");
        float int8_batch_max_diff=0.0f;
        for(size_t i=0;i<int8_batch_logits.size();++i) {
            if(!std::isfinite(int8_batch_logits[i])) throw std::runtime_error("non-finite Qwen INT8 batch logits");
            int8_batch_max_diff=std::max(int8_batch_max_diff,std::abs(int8_batch_logits[i]-int8_sequential_logits[i]));
        }
        if(int8_batch_max_diff>1.0e-4f) throw std::runtime_error("Qwen INT8 batch prefill max logit diff="+std::to_string(int8_batch_max_diff));

        // Cross the 16-token batch tile boundary. The second tile starts at
        // absolute position 16 and needs score scratch sized to the full KV prefix.
        auto tiled_int8=create_pipeline(file,32,2);
        tiled_int8->configure(PipelineOptions{true,2});
        std::vector<int> tiled_tokens(17,arithmetic.front());
        tiled_int8->reset();
        std::vector<float> tiled_sequential;
        for(int token:tiled_tokens)tiled_sequential=tiled_int8->forward(token);
        tiled_int8->reset();
        const auto& tiled_batch=tiled_int8->forward_batch(tiled_tokens);
        if(tiled_int8->position()!=tiled_tokens.size() || tiled_batch.size()!=tiled_sequential.size())
            throw std::runtime_error("Qwen INT8 tiled batch prefill state/logit shape mismatch");
        for(size_t i=0;i<tiled_batch.size();++i)
            if(!std::isfinite(tiled_batch[i]) || std::abs(tiled_batch[i]-tiled_sequential[i])>1.0e-4f)
                throw std::runtime_error("Qwen INT8 tiled batch prefill differs from token-wise execution");
        std::cout<<"Qwen3.5 text pipeline smoke test passed: tokenizer, factory, one-step logits, reset, batch prefill\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

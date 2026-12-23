#include "ainfer/pipeline.h"
#include "ainfer/tokenizer.h"
#include <cmath>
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
        auto model=create_pipeline(file,2,2);
        if(model->info().architecture!="qwen35"||model->info().layers!=32)throw std::runtime_error("factory built wrong Qwen pipeline");
        model->configure(PipelineOptions{});
        const auto& first=model->forward(ids.front());
        if(first.size()!=model->info().vocab)throw std::runtime_error("Qwen logits shape mismatch");
        auto saved=first;
        model->reset();
        const auto& second=model->forward(ids.front());
        if(saved.size()!=second.size())throw std::runtime_error("reset logits shape mismatch");
        for(size_t i=0;i<saved.size();++i)if(!std::isfinite(second[i])||std::abs(saved[i]-second[i])>1.0e-5f)throw std::runtime_error("Qwen reset is not deterministic");
        std::cout<<"Qwen3.5 text pipeline smoke test passed: tokenizer, factory, one-step logits, reset\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

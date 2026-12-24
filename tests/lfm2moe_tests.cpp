#include "ainfer/pipeline.h"
#include "ainfer/tokenizer.h"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace ainfer;
int main(int argc,char**argv){
    try {
        if(argc!=2)throw std::runtime_error("expected LFM2-MoE GGUF path");
        Gguf file(argv[1]);
        if(detect_pipeline_family(file)!=PipelineFamily::lfm2moe)throw std::runtime_error("wrong pipeline family");
        Tokenizer tokenizer(file);
        const std::string expected_prompt = "<|im_start|>user\n2+2=<|im_end|>\n<|im_start|>assistant\n";
        if(tokenizer.chat_prompt("2+2=") != expected_prompt)
            throw std::runtime_error("LFM2.5 default chat template mismatch");
        auto ids=tokenizer.encode("2+2=",false,false);
        if(ids.empty()||tokenizer.decode(ids,false,true)!="2+2=")throw std::runtime_error("LFM2 GPT-2 tokenizer round trip failed");
        auto model=create_pipeline(file,32,2);
        if(model->info().architecture!="lfm2moe"||model->info().layers!=24||model->info().hidden!=2048||model->info().heads!=32||model->info().kv_heads!=8)
            throw std::runtime_error("factory built wrong LFM2-MoE pipeline");
        model->forward(ids.front(),false);
        if(model->position()!=1)throw std::runtime_error("LFM2-MoE no-logits forward state mismatch");
        model->reset();
        if(model->position()!=0)throw std::runtime_error("LFM2-MoE reset failed");
        auto const& logits=model->forward(ids.front(),true);
        if(model->position()!=1||logits.size()!=model->info().vocab)throw std::runtime_error("LFM2-MoE logits shape/state mismatch");
        for(float x:logits)if(!std::isfinite(x))throw std::runtime_error("LFM2-MoE produced non-finite logits");
        const auto baseline=logits;
        PipelineOptions int8; int8.int8_matvec=true; int8.int8_rows_per_tile=2;
        model->configure(int8); model->reset();
        const auto& quantized=model->forward(ids.front(),true);
        if(quantized.size()!=baseline.size())throw std::runtime_error("LFM2-MoE INT8 logits shape mismatch");
        double error=0,reference=0;
        for(size_t i=0;i<baseline.size();++i){if(!std::isfinite(quantized[i]))throw std::runtime_error("LFM2-MoE INT8 produced non-finite logits");const double d=double(quantized[i])-baseline[i];error+=d*d;reference+=double(baseline[i])*baseline[i];}
        const double relative_rms=std::sqrt(error/std::max(reference,1e-20));
        if(!std::isfinite(relative_rms)||relative_rms>0.05)throw std::runtime_error("LFM2-MoE INT8 logits diverge from FP32 reference: "+std::to_string(relative_rms));
        std::cout<<"LFM2-MoE pipeline smoke test passed: tokenizer, hybrid state, FP32/INT8 logits (relative RMS="<<relative_rms<<")\n";
        return 0;
    }catch(const std::exception&e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

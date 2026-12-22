#include "ainfer/model.h"
#include "ainfer/profile.h"
#include "ainfer/explain.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace ainfer;
std::string read(const std::filesystem::path& p){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("missing report");return {std::istreambuf_iterator<char>(f),{}};}
void require(bool v,const char* s){if(!v)throw std::runtime_error(s);}
int main(int argc,char** argv){
    try{
        require(argc==3,"expected fixture and output prefix");Gguf file(argv[1]);
        auto prefix=std::filesystem::path(argv[2]);
        Profile profile(prefix);profile.phase("prefill");
        Model plain(file,4,2),observed(file,4,2);observed.set_profile(&profile);
        std::vector<int> ids{0,1,3};
        for(size_t i=0;i<ids.size();++i){
            if(i==2)profile.phase("decode");
            auto expected=plain.forward(ids[i]);
            const std::vector<float>* actual=nullptr;
            profile.measure("forward",int64_t(i),-1,{},[&]{actual=&observed.forward(ids[i]);},true);
            require(expected==*actual,"profiling must preserve exact logits");
        }
        profile.save();
        require(profile.records()==174,"fused projections should produce 171 operators and 3 forward stages");
        auto csv=prefix;csv+=".steps.csv";auto report=prefix;report+=".md";
        auto steps=read(csv);require(steps.find("logical_read_bytes")!=std::string::npos,"traffic columns missing");
        require(steps.find("\"kv_write\"")!=std::string::npos,"KV measurement missing");
        require(steps.find("\"attention\"")!=std::string::npos,"Attention measurement missing");
        require(read(report).find("model file mapping")!=std::string::npos,"memory inventory missing");
        auto explanation=prefix;explanation+=".explain.txt";
        {
            Explain log(explanation,3,1);Model detailed(file,4,2);detailed.set_explain(&log);plain.reset();
            for(int token:ids){auto expected=plain.forward(token);require(expected==detailed.forward(token),"explanation must preserve exact logits");}
        }
        auto text=read(explanation);require(text.find("TOKEN position=1")!=std::string::npos,"selected token missing");
        require(text.find("TOKEN position=0")==std::string::npos,"position filter failed");
        require(text.find("head0 softmax probabilities")!=std::string::npos,"attention details missing");
        auto snapshot=process_snapshot();
#ifdef _WIN32
        require(snapshot.memory_valid&&snapshot.io_valid&&snapshot.cpu_valid&&snapshot.cycles_valid,"Windows telemetry unavailable");
        require(snapshot.working_set>0&&snapshot.private_commit>0,"Windows memory counters invalid");
#endif
        std::cout<<"Profile/explain parity and telemetry tests passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}


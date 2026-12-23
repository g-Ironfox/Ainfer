#include "ainfer/model.h"
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
using namespace ainfer;
int main(int argc,char** argv) {
    try {
        if (argc!=3) throw std::runtime_error("expected fixture and expected-logits files");
        Gguf file(argv[1]);std::ifstream expected(argv[2]);
        if (!expected) throw std::runtime_error("cannot read expected logits");
        std::vector<int> tokens;std::vector<std::vector<float>> rows;
        std::string line;
        while (std::getline(expected,line)) {
            std::istringstream in(line);int token;in>>token;tokens.push_back(token);
            std::vector<float> row;float x;while(in>>x)row.push_back(x);rows.push_back(std::move(row));
        }
        if (tokens.size()!=3) throw std::runtime_error("bad fixture");
        if (detect_pipeline_family(file)!=PipelineFamily::nanbeige)
            throw std::runtime_error("factory detected wrong fixture family");
        for (size_t threads:{1u,4u}) {
            auto pipeline=create_pipeline(file,4,threads);
            if (pipeline->info().architecture!="nanbeige") throw std::runtime_error("factory built wrong pipeline");
            auto& m=*pipeline;
            for (size_t pass=0;pass<2;++pass) {
                m.reset();
                for (size_t i=0;i<tokens.size();++i) {
                    auto& actual=m.forward(tokens[i],pass==0 || i+1==tokens.size());
                    if (pass==1 && i+1<tokens.size()) continue;
                    if(actual.size()!=rows[i].size()) throw std::runtime_error("shape mismatch");
                    for(size_t j=0;j<actual.size();++j) if(!std::isfinite(actual[j]) || std::abs(actual[j]-rows[i][j])>2e-5f) throw std::runtime_error("dense reference mismatch at token="+std::to_string(i)+" logit="+std::to_string(j));
                }
            }
        }
        std::cout<<"Independent dense reference passed: loops, inter-loop norm, GQA, causal KV, skipped prompt logits\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

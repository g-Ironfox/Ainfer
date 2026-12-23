#include "ainfer/pipeline.h"
#include "ainfer/nanbeige_pipeline.h"
#include "ainfer/qwen35_pipeline.h"
#include "ainfer/tokenizer.h"
#include "ainfer/explain.h"
#include "ainfer/profile.h"
#include <memory>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif
using namespace ainfer;
namespace {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
struct Options {
    std::filesystem::path profile_prefix;
    std::filesystem::path explain_path;
    size_t explain_values=8;
    std::optional<size_t> explain_position;
    std::filesystem::path model="Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf", trace, prompt_file;
    std::string prompt="Hello!";
    size_t context=512, threads=8, max_tokens=64, int8_rows_per_tile=2;
    double temperature=0;
    uint32_t seed=42;
    bool inspect=false, tokenize=false, raw=false, thinking=false, show_special=false, int8_matvec=false, no_batched_prefill=false;
    bool demand_paging=false;
};
void help() {
    std::cout<<R"(Ainfer: standalone C++20 Nanbeige CPU inference
Usage: ainfer [options]
  --model PATH       GGUF model (default: local Nanbeige GGUF)
  --prompt TEXT      UTF-8 user message
  --prompt-file PATH Read a UTF-8 message from a file
  --ctx N            KV context capacity (default: 512)
  --threads N        CPU threads (default: 8)
  --max-tokens N     Maximum new tokens (default: 64)
  --temperature T    0 = greedy; >0 = temperature sampling (default: 0)
  --seed N           Sampling seed (default: 42)
  --raw              Text completion without chat template
  --thinking         Allow the model to produce reasoning tokens
  --show-special     Print special tokens in generated text
  --inspect          Print model and tensor information, then exit
  --tokenize         Print input tokens and round-trip text, then exit
  --trace PATH       Write per-layer activation summaries as CSV
  --explain PATH     Detailed calculation walkthrough in UTF-8 text
  --explain-values N Show first N values / dot-product terms (default: 8)
  --explain-position N  Expand only this absolute token position (0-based)
  --profile PREFIX   Memory/time/I/O report: PREFIX.md / .steps.csv / .summary.csv
  --int8-matvec      Experimental INT8 activation / integer dot path
  --demand-paging    Trim clean model pages after each MiniCPM5 layer
  --no-batched-prefill  Disable batched INT8 prompt path (benchmark/reference)
  --int8-rows-per-tile N  INT8 fused row tile: 2 or 4 (default: 2)
  --help             Show this help
)";
}
size_t integer(const std::string& s,const std::string& name,size_t min,size_t max) {
    if (s.empty() || s[0]=='-') throw std::invalid_argument("invalid "+name);
    size_t used=0; auto n=std::stoull(s,&used);
    if (used!=s.size() || n<min || n>max) throw std::invalid_argument("invalid "+name);
    return size_t(n);
}
std::filesystem::path utf8_path(const std::string& text) {
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()),text.size()));
}
Options parse(int argc,char** argv) {
    Options o;
    for (int i=1;i<argc;++i) {
        std::string key=argv[i];
        auto value=[&]() { if (i+1>=argc) throw std::invalid_argument("missing value for "+key); return std::string(argv[++i]); };
        if (key=="--model") o.model=utf8_path(value());
        else if (key=="--prompt") o.prompt=value();
        else if (key=="--prompt-file") o.prompt_file=utf8_path(value());
        else if (key=="--trace") o.trace=utf8_path(value());
        else if (key=="--profile") o.profile_prefix=utf8_path(value());
        else if (key=="--explain") o.explain_path=utf8_path(value());
        else if (key=="--explain-values") o.explain_values=integer(value(),key,1,256);
        else if (key=="--explain-position") o.explain_position=integer(value(),key,0,32767);
        else if (key=="--ctx") o.context=integer(value(),key,1,32768);
        else if (key=="--threads") o.threads=integer(value(),key,1,256);
        else if (key=="--int8-rows-per-tile") { o.int8_rows_per_tile=integer(value(),key,2,4); if (o.int8_rows_per_tile!=2 && o.int8_rows_per_tile!=4) throw std::invalid_argument("--int8-rows-per-tile must be 2 or 4"); }
        else if (key=="--max-tokens") o.max_tokens=integer(value(),key,1,32768);
        else if (key=="--seed") o.seed=uint32_t(integer(value(),key,0,UINT32_MAX));
        else if (key=="--temperature") { auto s=value(); size_t used=0; o.temperature=std::stod(s,&used); if (used!=s.size() || !std::isfinite(o.temperature) || o.temperature<0 || o.temperature>100) throw std::invalid_argument("invalid temperature"); }
        else if (key=="--inspect") o.inspect=true;
        else if (key=="--tokenize") o.tokenize=true;
        else if (key=="--raw") o.raw=true;
        else if (key=="--int8-matvec") o.int8_matvec=true;
        else if (key=="--demand-paging") o.demand_paging=true;
        else if (key=="--no-batched-prefill") o.no_batched_prefill=true;
        else if (key=="--thinking") o.thinking=true;
        else if (key=="--show-special") o.show_special=true;
        else if (key=="--help" || key=="-h") { help(); std::exit(0); }
        else throw std::invalid_argument("unknown option: "+key);
    }
    if (!o.prompt_file.empty()) {
        std::ifstream f(o.prompt_file,std::ios::binary); if (!f) throw std::runtime_error("cannot read prompt file");
        o.prompt.assign(std::istreambuf_iterator<char>(f),{});
        if (o.prompt.starts_with("\xef\xbb\xbf")) o.prompt.erase(0,3);
    }
    return o;
}
int sample(const std::vector<float>& logits,double temp,std::mt19937& rng) {
    if (temp==0) return int(std::max_element(logits.begin(),logits.end())-logits.begin());
    std::vector<double> probs(logits.size()); double m=*std::max_element(logits.begin(),logits.end());
    for (size_t i=0;i<logits.size();++i) probs[i]=std::exp((logits[i]-m)/temp);
    return int(std::discrete_distribution<size_t>(probs.begin(),probs.end())(rng));
}
int run(int argc,char** argv) {
    auto o=parse(argc,argv);
#ifdef AINFER_EXPLAIN_DEFAULT
    if(o.explain_path.empty())o.explain_path="calculation-details.txt";
#endif
#ifdef AINFER_PROFILE_DEFAULT
    if(o.profile_prefix.empty())o.profile_prefix="build/profile-details";
#endif
    std::unique_ptr<Profile> profile;
    if(!o.profile_prefix.empty()) {
        for(auto ext:{".md",".steps.csv",".summary.csv"}) {
            auto output=o.profile_prefix;output+=ext;
            for(auto input:{o.model,o.prompt_file,o.trace,o.explain_path}) {
                if(!input.empty() && std::filesystem::weakly_canonical(output)==std::filesystem::weakly_canonical(input))throw std::invalid_argument("profile output conflicts with another path");
            }
        }
        profile=std::make_unique<Profile>(o.profile_prefix);
    }
    auto stage=[&](const std::string& name,int64_t pos,const Traffic& traffic,auto&& op){
        if(profile)profile->measure(name,pos,-1,traffic,op,true);else op();
    };
    std::unique_ptr<Explain> explain;
    if(!o.explain_path.empty()) {
        auto same=[](const std::filesystem::path& a,const std::filesystem::path& b) {
            return !a.empty() && !b.empty() && std::filesystem::weakly_canonical(a)==std::filesystem::weakly_canonical(b);
        };
        if(same(o.explain_path,o.model) || same(o.explain_path,o.prompt_file) || same(o.explain_path,o.trace))throw std::invalid_argument("explain output must differ from model, prompt and trace paths");
        explain=std::make_unique<Explain>(o.explain_path,o.explain_values,o.explain_position);
    }
    auto start=Clock::now();
    std::unique_ptr<Gguf> file_owner;
    stage("gguf_map_and_parse",-1,{},[&]{file_owner=std::make_unique<Gguf>(o.model);});
    Gguf& file=*file_owner;
    if (o.inspect) {
        const auto* architecture=file.find("general.architecture");
        if (!architecture) throw std::runtime_error("GGUF is missing general.architecture");
        std::cout<<"GGUF v"<<file.version()<<", "<<file.file_bytes()<<" bytes\n"
                 <<"architecture="<<architecture->text()<<"\n";
        std::vector<std::string> names; for (auto& [name,t]:file.tensors()) { (void)t; names.push_back(name); }
        std::sort(names.begin(),names.end());
        uint64_t parameters=0;
        for (auto& name:names) {
            auto& t=file.tensor(name); parameters+=t.elements();
            std::cout<<name<<" [";
            for (size_t i=0;i<t.shape.size();++i) std::cout<<(i?",":"")<<t.shape[i];
            std::cout<<"] "<<type_name(t.type)<<" "<<t.bytes<<" bytes\n";
        }
        std::cout<<"physical_parameters="<<parameters<<"\n"; return 0;
    }
    const auto family=detect_pipeline_family(file);
    if (family==PipelineFamily::unsupported)
        throw std::runtime_error("no inference pipeline registered for GGUF architecture: "+file.get("general.architecture").text());
    std::unique_ptr<Tokenizer> tokenizer_owner;
    stage("tokenizer_load",-1,{},[&]{tokenizer_owner=std::make_unique<Tokenizer>(file);});
    Tokenizer& tokenizer=*tokenizer_owner;
    auto text=o.raw?o.prompt:tokenizer.chat_prompt(o.prompt,o.thinking);
    std::vector<int> tokens;
    stage("tokenize_prompt",-1,Traffic{uint64_t(text.size()),0,0,0},[&]{tokens=tokenizer.encode(text,true,!o.raw);});
    if (o.tokenize) {
        std::cout<<"tokens="<<tokens.size()<<"\n";
        for (int t:tokens) std::cout<<t<<' ';
        std::cout<<"\n--- round trip ---\n"<<tokenizer.decode(tokens,o.raw,true)<<"\n"; return 0;
    }
    std::unique_ptr<InferencePipeline> model_owner;
    stage("model_allocate",-1,{},[&]{model_owner=create_pipeline(file,o.context,o.threads,o.trace);});
    InferencePipeline& model=*model_owner;
    const auto& c=model.info();
    std::cerr<<c.architecture<<": "<<c.layers<<" layers; hidden="<<c.hidden
             <<"; Q/KV heads="<<c.heads<<'/'<<c.kv_heads<<"; head_dim="<<c.head_dim<<"\n";
    if(explain) {
        auto& out=explain->stream();
        out<<"\nMODEL bytes="<<file.file_bytes()<<" hidden="<<c.hidden<<" physical_layers="<<c.layers<<" loops="<<c.loops
           <<" Q_heads="<<c.heads<<" KV_heads="<<c.kv_heads<<" head_dim="<<c.head_dim<<" vocab="<<c.vocab<<" threads="<<o.threads<<"\n";
        out<<"PROMPT template="<<(o.raw?"raw":"single-user chat")<<" tokens="<<tokens.size()<<"\n";
        for(size_t i=0;i<tokens.size();++i)out<<"  position="<<i<<" id="<<tokens[i]<<" piece="<<std::quoted(tokenizer.piece(tokens[i],true))<<'\n';
    }
    if (tokens.empty() || tokens.size()+o.max_tokens>o.context) throw std::invalid_argument("prompt tokens + max-tokens exceeds --ctx (prompt="+std::to_string(tokens.size())+")");
    model.set_profile(profile.get());
    model.configure(PipelineOptions{o.int8_matvec,o.int8_rows_per_tile,o.demand_paging});
    if(profile) {
        profile->note(std::string("matvec_path=")+(o.int8_matvec?"experimental-int8":"fp32-reference")+" int8_rows_per_tile="+std::to_string(o.int8_rows_per_tile));
        profile->note(std::string("demand_paging=")+(o.demand_paging?("requested"+std::string(profile?" (disabled while profiling)":"")):"disabled"));
        profile->note("model="+o.model.filename().string()+" context="+std::to_string(o.context)+" threads="+std::to_string(o.threads)+" prompt_tokens="+std::to_string(tokens.size())+" max_tokens="+std::to_string(o.max_tokens));
        profile->note("OS cache state was not flushed; this run is not a guaranteed cold-disk benchmark.");
        if(explain || !o.trace.empty())profile->note("explain/trace is also enabled; its output and diagnostic accesses can contaminate timings and I/O.");
        profile->phase("prefill");
    }
    model.set_explain(explain.get());
    std::cerr<<"Loaded in "<<seconds(start)<<" s; KV="<<model.kv_bytes()/1048576.0<<" MiB; threads="<<o.threads<<"\n";
    auto prefill=Clock::now();
    const std::vector<float>* logits=nullptr;
    const bool use_batched_prefill=o.int8_matvec && !o.no_batched_prefill && profile==nullptr && explain==nullptr && o.trace.empty()
        && tokens.size()<=256 && model.supports_batched_prefill();
    if(use_batched_prefill) {
        stage("forward_batch",int64_t(model.position()),{},[&]{logits=&model.forward_batch(tokens);});
        std::cerr<<"\rPrefill "<<tokens.size()<<'/'<<tokens.size()<<" (batched INT8)"<<std::flush;
    } else for (size_t i=0;i<tokens.size();++i) {
        if(explain)explain->stream()<<"\nPHASE PREFILL input_index="<<i<<'\n';
        stage("forward",int64_t(model.position()),{},[&]{logits=&model.forward(tokens[i],i+1==tokens.size());});
        std::cerr<<"\rPrefill "<<i+1<<'/'<<tokens.size()<<std::flush;
    }
    double prefill_s=seconds(prefill); std::cerr<<" ("<<prefill_s<<" s)\n";
    if(profile)profile->phase("decode");
    auto decode=Clock::now(); std::mt19937 rng(o.seed); size_t generated=0, decode_steps=0; bool ended=false;
    for (size_t i=0;i<o.max_tokens;++i) {
        auto sample_start=Clock::now();
        int next=0;
        stage("sample",int64_t(model.position()-1),Traffic{uint64_t(logits->size())*4,0,0,0},[&]{next=sample(*logits,o.temperature,rng);});
        if(explain) {
            auto& out=explain->stream();
            out<<"\nSAMPLE output_index="<<i<<" from_logits_position="<<model.position()-1<<" temperature="<<o.temperature<<" elapsed_ms="<<seconds(sample_start)*1000<<'\n';
            out<<(o.temperature==0?"  greedy: next = argmax(logits)\n":"  temperature: p[i] proportional to exp((logit[i]-max)/temperature); seeded discrete sampling\n");
            std::vector<size_t> ids(logits->size());std::iota(ids.begin(),ids.end(),0);
            size_t top=std::min(size_t(5),ids.size());
            std::partial_sort(ids.begin(),ids.begin()+top,ids.end(),[&](size_t a,size_t b){return (*logits)[a]>(*logits)[b];});
            for(size_t j=0;j<top;++j)out<<"  top"<<j<<" id="<<ids[j]<<" logit="<<(*logits)[ids[j]]<<" piece="<<std::quoted(tokenizer.piece(int(ids[j]),true))<<'\n';
            out<<"  selected="<<next<<" piece="<<std::quoted(tokenizer.piece(next,true))<<" EOS="<<tokenizer.is_end(next)<<'\n';
        }
        if (tokenizer.is_end(next)) { ended=true; break; }
        stage("emit_text",int64_t(model.position()),{},[&]{std::cout<<tokenizer.piece(next,o.show_special)<<std::flush;}); ++generated;
        if(i+1<o.max_tokens) {
            if(explain)explain->stream()<<"\nPHASE DECODE feed_generated_token="<<next<<'\n';
            stage("forward",int64_t(model.position()),{},[&]{logits=&model.forward(next);});++decode_steps;
        }
    }
    double decode_s=seconds(decode); std::cout<<'\n';
    std::cerr<<"Prompt: "<<tokens.size()<<" tokens, "<<tokens.size()/prefill_s<<" tok/s\n"
             <<"Generated: "<<generated<<" tokens; stop="<<(ended?"EOS":"max-tokens")<<"\n";
    if (decode_steps) std::cerr<<"Decode: "<<decode_steps<<" forward steps in "<<decode_s<<" s, "<<decode_steps/decode_s<<" tok/s\n";
    if(profile) {
        profile->note("generated="+std::to_string(generated)+" stop="+(ended?"EOS":"max-tokens"));
        profile->save();
        std::cerr<<"Profile report prefix: "<<o.profile_prefix.string()<<'\n';
    }
    if(explain) {
        explain->stream()<<"\nSTOP reason="<<(ended?"EOS":"max-tokens")<<" generated="<<generated<<'\n';
        std::cerr<<"Calculation details: "<<o.explain_path.string()<<'\n';
    }
    return 0;
}
}
#ifdef _WIN32
// MinGW's narrow argv follows the ANSI code page; convert the real UTF-16 arguments.
int main() {
    SetConsoleOutputCP(CP_UTF8); SetConsoleCP(CP_UTF8);
    int argc=0; wchar_t** wide=CommandLineToArgvW(GetCommandLineW(),&argc);
    if (!wide) { std::cerr<<"Cannot read command line\n"; return 1; }
    std::vector<std::string> storage; std::vector<char*> args;
    for (int i=0;i<argc;++i) {
        int n=WideCharToMultiByte(CP_UTF8,0,wide[i],-1,nullptr,0,nullptr,nullptr);
        std::string s(size_t(n),'\0'); WideCharToMultiByte(CP_UTF8,0,wide[i],-1,s.data(),n,nullptr,nullptr); s.pop_back(); storage.push_back(std::move(s));
    }
    LocalFree(wide); for (auto& s:storage) args.push_back(s.data());
    try { return run(argc,args.data()); } catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<'\n'; return 1; }
}
#else
int main(int argc,char** argv) { try { return run(argc,argv); } catch (const std::exception& e) { std::cerr<<"Error: "<<e.what()<<'\n'; return 1; } }
#endif

#include "ainfer/model.h"
#include "ainfer/tokenizer.h"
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
    std::filesystem::path model="Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf", trace, prompt_file;
    std::string prompt="Hello!";
    size_t context=512, threads=8, max_tokens=64;
    double temperature=0;
    uint32_t seed=42;
    bool inspect=false, tokenize=false, raw=false, thinking=false, show_special=false;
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
        else if (key=="--ctx") o.context=integer(value(),key,1,32768);
        else if (key=="--threads") o.threads=integer(value(),key,1,256);
        else if (key=="--max-tokens") o.max_tokens=integer(value(),key,1,32768);
        else if (key=="--seed") o.seed=uint32_t(integer(value(),key,0,UINT32_MAX));
        else if (key=="--temperature") { auto s=value(); size_t used=0; o.temperature=std::stod(s,&used); if (used!=s.size() || !std::isfinite(o.temperature) || o.temperature<0 || o.temperature>100) throw std::invalid_argument("invalid temperature"); }
        else if (key=="--inspect") o.inspect=true;
        else if (key=="--tokenize") o.tokenize=true;
        else if (key=="--raw") o.raw=true;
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
    auto o=parse(argc,argv); auto start=Clock::now(); Gguf file(o.model); auto c=read_config(file);
    std::cerr<<"Nanbeige: "<<c.layers<<" physical layers x "<<c.loops<<" loops; hidden="<<c.hidden
             <<"; Q/KV heads="<<c.heads<<'/'<<c.kv_heads<<"; head_dim="<<c.head_dim<<"\n";
    if (o.inspect) {
        std::cout<<"GGUF v"<<file.version()<<", "<<file.file_bytes()<<" bytes\n"
                 <<"vocab="<<c.vocab<<" ff="<<c.intermediate<<" trained_context="<<c.trained_context
                 <<" rope_base="<<c.rope_base<<" eps="<<c.eps<<" skip_loop_norm="<<c.skip_loop_norm<<"\n";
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
    Tokenizer tokenizer(file);
    auto text=o.raw?o.prompt:tokenizer.chat_prompt(o.prompt,o.thinking);
    auto tokens=tokenizer.encode(text,true,!o.raw);
    if (o.tokenize) {
        std::cout<<"tokens="<<tokens.size()<<"\n";
        for (int t:tokens) std::cout<<t<<' ';
        std::cout<<"\n--- round trip ---\n"<<tokenizer.decode(tokens,o.raw,true)<<"\n"; return 0;
    }
    if (tokens.empty() || tokens.size()+o.max_tokens>o.context) throw std::invalid_argument("prompt tokens + max-tokens exceeds --ctx (prompt="+std::to_string(tokens.size())+")");
    Model model(file,o.context,o.threads,o.trace);
    std::cerr<<"Loaded in "<<seconds(start)<<" s; KV="<<model.kv_bytes()/1048576.0<<" MiB; threads="<<o.threads<<"\n";
    auto prefill=Clock::now();
    const std::vector<float>* logits=nullptr;
    for (size_t i=0;i<tokens.size();++i) {
        logits=&model.forward(tokens[i],i+1==tokens.size());
        std::cerr<<"\rPrefill "<<i+1<<'/'<<tokens.size()<<std::flush;
    }
    double prefill_s=seconds(prefill); std::cerr<<" ("<<prefill_s<<" s)\n";
    auto decode=Clock::now(); std::mt19937 rng(o.seed); size_t generated=0, decode_steps=0; bool ended=false;
    for (size_t i=0;i<o.max_tokens;++i) {
        int next=sample(*logits,o.temperature,rng);
        if (tokenizer.is_end(next)) { ended=true; break; }
        std::cout<<tokenizer.piece(next,o.show_special)<<std::flush; ++generated;
        if (i+1<o.max_tokens) { logits=&model.forward(next); ++decode_steps; }
    }
    double decode_s=seconds(decode); std::cout<<'\n';
    std::cerr<<"Prompt: "<<tokens.size()<<" tokens, "<<tokens.size()/prefill_s<<" tok/s\n"
             <<"Generated: "<<generated<<" tokens; stop="<<(ended?"EOS":"max-tokens")<<"\n";
    if (decode_steps) std::cerr<<"Decode: "<<decode_steps<<" forward steps in "<<decode_s<<" s, "<<decode_steps/decode_s<<" tok/s\n";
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

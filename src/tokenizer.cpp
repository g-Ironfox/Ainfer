#include "ainfer/tokenizer.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <queue>
#include <stdexcept>
namespace ainfer {
namespace {
const std::string space_marker = "\xe2\x96\x81";
void append_utf8(std::string& out,uint32_t cp) {
    if(cp<0x80)out.push_back(char(cp));
    else if(cp<0x800){out.push_back(char(0xc0|(cp>>6)));out.push_back(char(0x80|(cp&63)));}
    else if(cp<0x10000){out.push_back(char(0xe0|(cp>>12)));out.push_back(char(0x80|((cp>>6)&63)));out.push_back(char(0x80|(cp&63)));}
    else {out.push_back(char(0xf0|(cp>>18)));out.push_back(char(0x80|((cp>>12)&63)));out.push_back(char(0x80|((cp>>6)&63)));out.push_back(char(0x80|(cp&63)));}
}
struct Rune { uint32_t cp; size_t begin,end; };
std::vector<Rune> runes(const std::string& s) {
    std::vector<Rune> out;
    for(size_t i=0;i<s.size();) {
        const size_t begin=i; uint8_t c=uint8_t(s[i++]);uint32_t cp=c;size_t n=1;
        if(c>=0xf0){cp=c&7;n=4;}else if(c>=0xe0){cp=c&15;n=3;}else if(c>=0xc0){cp=c&31;n=2;}
        if(begin+n>s.size())throw std::invalid_argument("truncated UTF-8 input");
        for(size_t j=1;j<n;++j){uint8_t d=uint8_t(s[i++]);if((d&0xc0)!=0x80)throw std::invalid_argument("invalid UTF-8 input");cp=(cp<<6)|(d&63);}
        out.push_back({cp,begin,i});
    }
    return out;
}
bool unicode_space(uint32_t c) {
    return c==0x20 || (c>=9&&c<=13) || c==0x85 || c==0xa0 || c==0x1680 ||
        (c>=0x2000&&c<=0x200a) || c==0x2028 || c==0x2029 || c==0x202f || c==0x205f || c==0x3000;
}
bool unicode_digit(uint32_t c) { return (c>='0'&&c<='9') || (c>=0x660&&c<=0x669) || (c>=0x6f0&&c<=0x6f9); }
bool unicode_punct(uint32_t c) {
    if(c<128)return std::ispunct(int(c))!=0;
    return (c>=0x2000&&c<=0x206f)||(c>=0x2e00&&c<=0x2e7f)||(c>=0x3000&&c<=0x303f)||
           (c>=0xfe10&&c<=0xfe1f)||(c>=0xfe30&&c<=0xfe6f)||(c>=0xff01&&c<=0xff65)||
           (c>=0x1f000&&c<=0x1faff);
}
bool unicode_letter(uint32_t c) {
    if((c>='a'&&c<='z')||(c>='A'&&c<='Z'))return true;
    if(c<128)return false;
    return !unicode_space(c)&&!unicode_digit(c)&&!unicode_punct(c)&&!(c>=0x300&&c<=0x36f);
}
}
Tokenizer::Tokenizer(const Gguf& f) {
    const auto& model=f.get("tokenizer.ggml.model").text();
    gpt2_=model=="gpt2";
    if(!gpt2_ && model!="llama")throw std::runtime_error("unsupported GGUF tokenizer model: "+model);
    if(!gpt2_ && f.find("tokenizer.ggml.precompiled_charsmap"))throw std::runtime_error("precompiled Unicode normalization is not supported");
    if(!gpt2_)if(auto p=f.find("tokenizer.ggml.metaspace.prepend_scheme");p&&p->text()!="first")throw std::runtime_error("only first metaspace prepend scheme supported");
    const auto& words=f.get("tokenizer.ggml.tokens").array();
    const Value::Array* score_values=nullptr;
    if(auto p=f.find("tokenizer.ggml.scores"))score_values=&p->array();
    const auto& types=f.get("tokenizer.ggml.token_type").array();
    if(words.empty()||words.size()!=types.size()||(score_values&&score_values->size()!=words.size()))throw std::runtime_error("invalid tokenizer arrays");
    tokens_.reserve(words.size());scores_.assign(words.size(),0.0f);types_.reserve(words.size());
    for(size_t i=0;i<words.size();++i) {
        tokens_.push_back(words[i].text());
        if(score_values)scores_[i]=float((*score_values)[i].number());
        types_.push_back(int(types[i].integer())); ids_[tokens_.back()]=int(i);
        if(types_.back()==3||types_.back()==4||
           (gpt2_&&tokens_.back().size()>4&&tokens_.back().starts_with("<|")&&tokens_.back().ends_with("|>")))special_.push_back(int(i));
    }
    if(auto p=f.find("tokenizer.ggml.bos_token_id"))bos_=int(p->integer());
    eos_=int(f.get("tokenizer.ggml.eos_token_id").integer());
    if((bos_>=0&&size_t(bos_)>=size())||eos_<0||size_t(eos_)>=size())throw std::runtime_error("invalid BOS/EOS");
    if(auto p=f.find("tokenizer.ggml.add_space_prefix"))prefix_space_=p->boolean();
    if(gpt2_) {
        std::vector<int> bytes;
        for(int b=33;b<=126;++b)bytes.push_back(b);
        for(int b=161;b<=172;++b)bytes.push_back(b);
        for(int b=174;b<=255;++b)bytes.push_back(b);
        std::vector<uint32_t> cps;for(int b:bytes)cps.push_back(uint32_t(b));
        uint32_t extra=0;
        for(int b=0;b<256;++b)if(std::find(bytes.begin(),bytes.end(),b)==bytes.end()){bytes.push_back(b);cps.push_back(256+extra++);}
        for(size_t i=0;i<bytes.size();++i){append_utf8(byte_symbols_[size_t(bytes[i])],cps[i]);symbol_bytes_[byte_symbols_[size_t(bytes[i])]]=uint8_t(bytes[i]);}
        // GGUF GPT-2 merges are ordered by rank. Lower rank wins, so store negative rank in the existing max-score BPE queue.
        if(auto p=f.find("tokenizer.ggml.merges")) {
            const auto& merges=p->array();
            for(size_t rank=0;rank<merges.size();++rank) {
                const std::string& merge=merges[rank].text();const auto split=merge.find(' ');
                if(split==std::string::npos)continue;
                auto it=ids_.find(merge.substr(0,split)+merge.substr(split+1));
                if(it!=ids_.end())scores_[size_t(it->second)]=-float(rank);
            }
        }
    } else {
        for(int b=0;b<256;++b){char name[7];std::snprintf(name,sizeof(name),"<0x%02X>",b);bytes_[size_t(b)]=id(name);if(bytes_[size_t(b)]<0)throw std::runtime_error("missing byte fallback token");}
    }
    endoftext_=id("<|endoftext|>");
}
int Tokenizer::id(std::string_view token) const { auto i=ids_.find(std::string(token));return i==ids_.end()?-1:i->second; }
void Tokenizer::encode_gpt2_chunk(const std::string& raw,std::vector<int>& out) const {
    if(raw.empty())return;
    std::string text;text.reserve(raw.size()*2);
    for(uint8_t b:raw)text+=byte_symbols_[b];
    struct Symbol {size_t start,length;int prev,next;};
    struct Merge {float rank;int left,right;size_t length;};
    struct Less {bool operator()(const Merge&a,const Merge&b)const{return a.rank==b.rank?a.left>b.left:a.rank<b.rank;}};
    auto chars=runes(text);std::vector<Symbol> symbols;symbols.reserve(chars.size());
    for(const auto& c:chars){int n=int(symbols.size());symbols.push_back({c.begin,c.end-c.begin,n-1,n+1});}
    if(symbols.empty())return;
    symbols.back().next=-1;
    std::priority_queue<Merge,std::vector<Merge>,Less> queue;
    auto offer=[&](int a,int b){if(a<0||b<0)return;const auto& x=symbols[size_t(a)];const auto& y=symbols[size_t(b)];auto it=ids_.find(text.substr(x.start,x.length+y.length));if(it!=ids_.end()&&types_[size_t(it->second)]!=3&&types_[size_t(it->second)]!=4)queue.push({scores_[size_t(it->second)],a,b,x.length+y.length});};
    for(size_t i=1;i<symbols.size();++i)offer(int(i-1),int(i));
    while(!queue.empty()){
        auto m=queue.top();queue.pop();auto& a=symbols[size_t(m.left)];auto& b=symbols[size_t(m.right)];
        if(!a.length||!b.length||a.next!=m.right||a.length+b.length!=m.length)continue;
        a.length+=b.length;b.length=0;a.next=b.next;if(b.next>=0)symbols[size_t(b.next)].prev=m.left;
        offer(a.prev,m.left);offer(m.left,a.next);
    }
    for(int i=0;i>=0;i=symbols[size_t(i)].next){const auto& s=symbols[size_t(i)];auto it=ids_.find(text.substr(s.start,s.length));if(it==ids_.end())throw std::runtime_error("GPT-2 BPE produced a missing token: "+text.substr(s.start,s.length));out.push_back(it->second);}
}
void Tokenizer::encode_gpt2_text(const std::string& text,std::vector<int>& out) const {
    const auto r=runes(text);size_t i=0;
    auto emit=[&](size_t a,size_t b){if(a<b)encode_gpt2_chunk(text.substr(r[a].begin,r[b-1].end-r[a].begin),out);};
    auto letter=[](uint32_t c){return unicode_letter(c);};auto digit=[](uint32_t c){return unicode_digit(c);};auto space=[](uint32_t c){return unicode_space(c);};
    while(i<r.size()) {
        const size_t start=i;
        if(r[i].cp=='\''&&i+1<r.size()) {
            size_t j=i+1;while(j<r.size()&&j<i+4&&letter(r[j].cp))++j;
            std::string suffix;for(size_t k=i;k<j;++k)suffix+=text.substr(r[k].begin,r[k].end-r[k].begin);
            std::transform(suffix.begin(),suffix.end(),suffix.begin(),[](unsigned char c){return char(std::tolower(c));});
            if(suffix=="'s"||suffix=="'t"||suffix=="'re"||suffix=="'ve"||suffix=="'m"||suffix=="'ll"||suffix=="'d"){i=j;emit(start,i);continue;}
        }
        if(r[i].cp==' '&&i+1<r.size()&&letter(r[i+1].cp)){++i;while(i<r.size()&&letter(r[i].cp))++i;emit(start,i);continue;}
        if(letter(r[i].cp)){while(i<r.size()&&letter(r[i].cp))++i;emit(start,i);continue;}
        if(digit(r[i].cp)){size_t n=0;while(i<r.size()&&digit(r[i].cp)&&n<3){++i;++n;}emit(start,i);continue;}
        if(r[i].cp==' '&&i+1<r.size()&&!space(r[i+1].cp)&&!letter(r[i+1].cp)&&!digit(r[i+1].cp)){
            ++i;
            while(i<r.size()&&!space(r[i].cp)&&!letter(r[i].cp)&&!digit(r[i].cp))++i;
            while(i<r.size()&&(r[i].cp=='\r'||r[i].cp=='\n'))++i;
            emit(start,i);continue;
        }
        if(space(r[i].cp)){
            while(i<r.size()&&space(r[i].cp))++i;
            // Reserve one ASCII space for the next letter/punctuation piece, as in Qwen's GPT-2 pre-tokenizer.
            if(i-start>1&&i<r.size()&&r[i-1].cp==' '&&(letter(r[i].cp)||unicode_punct(r[i].cp)))--i;
            emit(start,i);continue;
        }
        size_t punct_start=i;
        while(i<r.size()&&!space(r[i].cp)&&!letter(r[i].cp)&&!digit(r[i].cp))++i;
        if(i==punct_start)++i;
        while(i<r.size()&&(r[i].cp=='\r'||r[i].cp=='\n'))++i;
        emit(start,i);
    }
}
void Tokenizer::encode_plain(const std::string& raw,bool prefix,std::vector<int>& out) const {
    if(raw.empty())return;
    if(gpt2_){(void)prefix;encode_gpt2_text(raw,out);return;}
    std::string text;if(prefix&&prefix_space_)text+=space_marker;
    for(char ch:raw){if(ch==' ')text+=space_marker;else text+=ch;}
    struct Symbol {size_t start,length;int prev,next;};struct Merge {float score;int left,right;size_t length;};
    struct Less {bool operator()(const Merge&a,const Merge&b)const{return a.score==b.score?a.left>b.left:a.score<b.score;}};
    std::vector<Symbol> symbols;
    for(size_t i=0;i<text.size();){uint8_t c=uint8_t(text[i]);size_t len=c<128?1:(c&0xe0)==0xc0?2:(c&0xf0)==0xe0?3:(c&0xf8)==0xf0?4:1;if(len>text.size()-i)throw std::invalid_argument("truncated UTF-8 input");for(size_t j=1;j<len;++j)if((uint8_t(text[i+j])&0xc0)!=0x80)throw std::invalid_argument("invalid UTF-8 input");int at=int(symbols.size());symbols.push_back({i,len,at-1,at+1});i+=len;}
    if(symbols.empty())return;
    symbols.back().next=-1;
    std::priority_queue<Merge,std::vector<Merge>,Less> queue;
    auto offer=[&](int l,int r){if(l<0||r<0)return;auto&a=symbols[size_t(l)];auto&b=symbols[size_t(r)];auto it=ids_.find(text.substr(a.start,a.length+b.length));if(it!=ids_.end()&&types_[size_t(it->second)]==1)queue.push({scores_[size_t(it->second)],l,r,a.length+b.length});};
    for(size_t i=1;i<symbols.size();++i)offer(int(i-1),int(i));
    while(!queue.empty()){auto m=queue.top();queue.pop();auto&a=symbols[size_t(m.left)];auto&b=symbols[size_t(m.right)];if(!a.length||!b.length||a.next!=m.right||a.length+b.length!=m.length)continue;a.length+=b.length;b.length=0;a.next=b.next;if(b.next>=0)symbols[size_t(b.next)].prev=m.left;offer(a.prev,m.left);offer(m.left,a.next);}
    for(int i=0;i>=0;i=symbols[size_t(i)].next){auto&s=symbols[size_t(i)];auto it=ids_.find(text.substr(s.start,s.length));if(it!=ids_.end()&&types_[size_t(it->second)]==1)out.push_back(it->second);else for(size_t j=0;j<s.length;++j)out.push_back(bytes_[uint8_t(text[s.start+j])]);}
}
std::vector<int> Tokenizer::encode(const std::string& text,bool add_bos,bool parse_special) const {
    std::vector<int> out;bool begins_bos=bos_>=0&&text.starts_with(tokens_[size_t(bos_)]);
    if(add_bos&&bos_>=0&&!(parse_special&&begins_bos))out.push_back(bos_);
    if(!parse_special){encode_plain(text,true,out);return out;}
    size_t at=0;
    while(at<text.size()){
        size_t best=std::string::npos;int which=-1;
        for(int s:special_){size_t p=text.find(tokens_[size_t(s)],at);if(p<best||(p==best&&p!=std::string::npos&&(which<0||tokens_[size_t(s)].size()>tokens_[size_t(which)].size()))){best=p;which=s;}}
        if(which<0){encode_plain(text.substr(at),at==0,out);break;}
        if(best>at)encode_plain(text.substr(at,best-at),at==0,out);
        out.push_back(which);at=best+tokens_[size_t(which)].size();
    }
    return out;
}
std::string Tokenizer::piece(int token,bool show_special) const {
    if(token<0||size_t(token)>=size())throw std::out_of_range("token id");
    const auto&s=tokens_[size_t(token)];int type=types_[size_t(token)];
    const bool special=type==3||type==4||(gpt2_&&s.size()>4&&s.starts_with("<|")&&s.ends_with("|>"));
    if(special)return show_special?s:"";
    if(gpt2_){std::string out;for(const auto&r:runes(s)){auto it=symbol_bytes_.find(s.substr(r.begin,r.end-r.begin));if(it==symbol_bytes_.end())throw std::runtime_error("invalid GPT-2 byte symbol in vocabulary");out.push_back(char(it->second));}return out;}
    if(type==6){unsigned b=0;if(std::sscanf(s.c_str(),"<0x%02X>",&b)!=1||b>255)throw std::runtime_error("invalid byte token");return std::string(1,char(b));}
    if(type==5)return "";
    std::string result;size_t at=0;for(;;){auto p=s.find(space_marker,at);if(p==std::string::npos){result.append(s,at);break;}result.append(s,at,p-at);result+=' ';at=p+space_marker.size();}return result;
}
std::string Tokenizer::decode(const std::vector<int>& ids,bool remove_prefix,bool show_special) const {
    std::string out;for(int token:ids)out+=piece(token,show_special);
    if(!gpt2_&&remove_prefix&&prefix_space_&&out.starts_with(' '))out.erase(0,1);
    return out;
}
bool Tokenizer::is_end(int token) const{return token==eos_||(endoftext_>=0&&token==endoftext_);}
std::string Tokenizer::chat_prompt(const std::string& user,bool thinking) const {
    if(gpt2_){for(auto s:{"<|im_start|>","<|im_end|>"})if(id(s)<0)throw std::runtime_error("GPT2 tokenizer missing chat control token");return "<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n"+(thinking?"<think>\n":"<think>\n\n</think>\n\n");}
    for(auto s:{"<|im_start|>","<|im_end|>","<think>","</think>"})if(id(s)<0)throw std::runtime_error("model does not contain Nanbeige chat tokens");
    return "<|im_start|>system\n你是南北阁，一个由BOSS直聘南北阁研发团队训练的专业领域大模型。<|im_end|>\n<|im_start|>user\n"+user+"<|im_end|>\n<|im_start|>assistant\n<think>\n"+(thinking?"":"\n</think>\n\n");
}
} // namespace ainfer

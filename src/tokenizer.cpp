#include "ainfer/tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <queue>
#include <stdexcept>
namespace ainfer {
namespace { const std::string space_marker = "\xe2\x96\x81"; }
Tokenizer::Tokenizer(const Gguf& f) {
    if (f.get("tokenizer.ggml.model").text() != "llama") throw std::runtime_error("only GGUF SentencePiece BPE tokenizer supported");
    if (f.find("tokenizer.ggml.precompiled_charsmap")) throw std::runtime_error("precompiled Unicode normalization is not supported");
    if (auto p = f.find("tokenizer.ggml.metaspace.prepend_scheme"); p && p->text() != "first") throw std::runtime_error("only first metaspace prepend scheme supported");
    auto& words = f.get("tokenizer.ggml.tokens").array();
    auto& scores = f.get("tokenizer.ggml.scores").array();
    auto& types = f.get("tokenizer.ggml.token_type").array();
    if (words.empty() || words.size() != scores.size() || words.size() != types.size()) throw std::runtime_error("invalid tokenizer arrays");
    ids_.reserve(words.size()); tokens_.reserve(words.size());
    for (size_t i = 0; i < words.size(); ++i) {
        tokens_.push_back(words[i].text()); scores_.push_back(float(scores[i].number())); types_.push_back(int(types[i].integer()));
        ids_.emplace(tokens_.back(),int(i));
        if (types_.back() == 3 || types_.back() == 4) special_.push_back(int(i));
    }
    bos_ = int(f.get("tokenizer.ggml.bos_token_id").integer());
    eos_ = int(f.get("tokenizer.ggml.eos_token_id").integer());
    if (bos_<0 || eos_<0 || size_t(bos_)>=size() || size_t(eos_)>=size()) throw std::runtime_error("invalid BOS/EOS");
    if (auto p = f.find("tokenizer.ggml.add_space_prefix")) prefix_space_ = p->boolean();
    for (int b = 0; b < 256; ++b) {
        char name[7]; std::snprintf(name,sizeof(name),"<0x%02X>",b); bytes_[size_t(b)] = id(name);
        if (bytes_[size_t(b)] < 0) throw std::runtime_error("missing byte fallback token");
    }
    endoftext_ = id("<|endoftext|>");
}
int Tokenizer::id(std::string_view token) const {
    auto i = ids_.find(std::string(token)); return i == ids_.end() ? -1 : i->second;
}
void Tokenizer::encode_plain(const std::string& raw, bool prefix, std::vector<int>& out) const {
    if (raw.empty()) return;
    std::string text;
    if (prefix && prefix_space_) text += space_marker;
    for (char ch : raw) { if (ch == ' ') text += space_marker; else text += ch; }
    struct Symbol { size_t start, length; int prev, next; };
    struct Merge { float score; int left, right; size_t length; };
    struct Less { bool operator()(const Merge& a,const Merge& b) const { return a.score == b.score ? a.left > b.left : a.score < b.score; } };
    std::vector<Symbol> symbols;
    for (size_t i = 0; i < text.size();) {
        uint8_t c = uint8_t(text[i]);
        size_t len = c < 128 ? 1 : (c & 0xe0) == 0xc0 ? 2 : (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 1;
        if (len > text.size()-i) throw std::invalid_argument("truncated UTF-8 input");
        for (size_t j = 1; j < len; ++j) if ((uint8_t(text[i+j]) & 0xc0) != 0x80) throw std::invalid_argument("invalid UTF-8 input");
        int at = int(symbols.size()); symbols.push_back({i,len,at-1,at+1}); i += len;
    }
    symbols.back().next = -1;
    std::priority_queue<Merge,std::vector<Merge>,Less> queue;
    auto offer = [&](int l,int r) {
        if (l < 0 || r < 0) return;
        auto& a = symbols[size_t(l)]; auto& b = symbols[size_t(r)];
        auto it = ids_.find(text.substr(a.start,a.length+b.length));
        if (it != ids_.end() && types_[size_t(it->second)] == 1) queue.push({scores_[size_t(it->second)],l,r,a.length+b.length});
    };
    for (size_t i = 1; i < symbols.size(); ++i) offer(int(i-1),int(i));
    while (!queue.empty()) {
        auto m = queue.top(); queue.pop();
        auto& a = symbols[size_t(m.left)]; auto& b = symbols[size_t(m.right)];
        if (!a.length || !b.length || a.next != m.right || a.length+b.length != m.length) continue;
        a.length += b.length; b.length = 0; a.next = b.next;
        if (b.next >= 0) symbols[size_t(b.next)].prev = m.left;
        offer(a.prev,m.left); offer(m.left,a.next);
    }
    for (int i = 0; i >= 0; i = symbols[size_t(i)].next) {
        const auto& sym = symbols[size_t(i)]; auto token = id(text.substr(sym.start,sym.length));
        if (token >= 0 && types_[size_t(token)] == 1) out.push_back(token);
        else for (size_t j = 0; j < sym.length; ++j) out.push_back(bytes_[uint8_t(text[sym.start+j])]);
    }
}
std::vector<int> Tokenizer::encode(const std::string& text, bool add_bos, bool parse_special) const {
    std::vector<int> out;
    // Avoid two BOS tokens when a chat template already begins with im_start.
    bool begins_bos = text.starts_with(tokens_[size_t(bos_)]);
    if (add_bos && !(parse_special && begins_bos)) out.push_back(bos_);
    if (!parse_special) { encode_plain(text,true,out); return out; }
    size_t at = 0;
    while (at < text.size()) {
        size_t best = std::string::npos; int which = -1;
        for (int s : special_) {
            size_t p = text.find(tokens_[size_t(s)],at);
            if (p < best || (p == best && p != std::string::npos && (which < 0 || tokens_[size_t(s)].size() > tokens_[size_t(which)].size()))) { best = p; which = s; }
        }
        if (which < 0) { encode_plain(text.substr(at),at==0,out); break; }
        if (best > at) encode_plain(text.substr(at,best-at),at==0,out);
        out.push_back(which); at = best + tokens_[size_t(which)].size();
    }
    return out;
}
std::string Tokenizer::piece(int token, bool show_special) const {
    if (token < 0 || size_t(token) >= size()) throw std::out_of_range("token id");
    const auto& s = tokens_[size_t(token)]; int type = types_[size_t(token)];
    if (type == 3 || type == 4) return show_special ? s : "";
    if (type == 6) { unsigned b = 0; if (std::sscanf(s.c_str(),"<0x%02X>",&b) != 1 || b > 255) throw std::runtime_error("invalid byte token"); return std::string(1,char(b)); }
    if (type == 5) return "";
    std::string result; size_t at = 0;
    for (;;) {
        auto p = s.find(space_marker,at);
        if (p == std::string::npos) { result.append(s,at); break; }
        result.append(s,at,p-at); result += ' '; at = p + space_marker.size();
    }
    return result;
}
std::string Tokenizer::decode(const std::vector<int>& ids, bool remove_prefix, bool show_special) const {
    std::string out; for (int token : ids) out += piece(token,show_special);
    if (remove_prefix && prefix_space_ && out.starts_with(' ')) out.erase(0,1);
    return out;
}
bool Tokenizer::is_end(int token) const { return token == eos_ || (endoftext_ >= 0 && token == endoftext_); }
std::string Tokenizer::chat_prompt(const std::string& user, bool thinking) const {
    for (auto s : {"<|im_start|>","<|im_end|>","<think>","</think>"}) if (id(s) < 0) throw std::runtime_error("model does not contain Nanbeige chat tokens");
    // This is the single-user, no-tools branch of the template stored in GGUF.
    return "<|im_start|>system\n\xe4\xbd\xa0\xe6\x98\xaf\xe5\x8d\x97\xe5\x8c\x97\xe9\x98\x81\xef\xbc\x8c\xe4\xb8\x80\xe4\xb8\xaa\xe7\x94\xb1" "BOSS" "\xe7\x9b\xb4\xe8\x81\x98\xe5\x8d\x97\xe5\x8c\x97\xe9\x98\x81\xe7\xa0\x94\xe5\x8f\x91\xe5\x9b\xa2\xe9\x98\x9f\xe8\xae\xad\xe7\xbb\x83\xe7\x9a\x84\xe4\xb8\x93\xe4\xb8\x9a\xe9\xa2\x86\xe5\x9f\x9f\xe5\xa4\xa7\xe6\xa8\xa1\xe5\x9e\x8b\xe3\x80\x82<|im_end|>\n<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n" + (thinking ? "" : "\n</think>\n\n");
}
} // namespace ainfer

#pragma once
#include "ainfer/gguf.h"
#include <array>
#include <string_view>
namespace ainfer {
class Tokenizer {
public:
    explicit Tokenizer(const Gguf& file);
    std::vector<int> encode(const std::string& text, bool add_bos = true, bool parse_special = false) const;
    std::string decode(const std::vector<int>& ids, bool remove_prefix_space = true, bool show_special = false) const;
    std::string piece(int id, bool show_special = false) const;
    std::string chat_prompt(const std::string& user, bool thinking = false) const;
    int id(std::string_view token) const;
    int bos() const { return bos_; }
    int eos() const { return eos_; }
    bool is_end(int id) const;
    size_t size() const { return tokens_.size(); }
private:
    void encode_plain(const std::string& text, bool prefix, std::vector<int>& out) const;
    void encode_gpt2_chunk(const std::string& text,std::vector<int>& out) const;
    void encode_gpt2_text(const std::string& text,std::vector<int>& out) const;
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<int> types_;
    std::unordered_map<std::string, int> ids_;
    std::vector<int> special_;
    std::array<int,256> bytes_{};
    std::array<std::string,256> byte_symbols_{};
    std::unordered_map<std::string,uint8_t> symbol_bytes_;
    bool gpt2_=false;
    int bos_ = -1, eos_ = -1, endoftext_ = -1;
    bool prefix_space_ = true;
};
} // namespace ainfer

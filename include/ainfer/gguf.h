#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ainfer {
// A read-only file mapping keeps quantized weights on disk-backed pages.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    // Drop currently resident pages while keeping the mapping valid. Subsequent
    // accesses fault the file pages back in on demand.
    void trim_resident_pages() const;
private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};
struct Value {
    using Array = std::vector<Value>;
    std::variant<uint64_t, int64_t, double, bool, std::string, Array> data;
    uint64_t unsigned_value() const;
    int64_t integer() const;
    double number() const;
    bool boolean() const;
    const std::string& text() const;
    const Array& array() const;
};
struct Tensor {
    std::string name;
    std::vector<uint64_t> shape; // GGUF: first dimension is contiguous.
    uint32_t type = 0;
    uint64_t offset = 0;
    size_t bytes = 0;
    const uint8_t* data = nullptr;
    size_t elements() const;
    size_t row_bytes() const;
};
size_t type_block_size(uint32_t type);
size_t type_bytes(uint32_t type);
std::string type_name(uint32_t type);
class Gguf {
public:
    explicit Gguf(const std::filesystem::path& path);
    const Value& get(const std::string& key) const;
    const Value* find(const std::string& key) const;
    const Tensor& tensor(const std::string& name) const;
    const std::unordered_map<std::string, Tensor>& tensors() const { return tensors_; }
    size_t file_bytes() const { return file_.size(); }
    uint32_t version() const { return version_; }
    void trim_resident_pages() const { file_.trim_resident_pages(); }
private:
    MappedFile file_;
    uint32_t version_ = 0;
    std::unordered_map<std::string, Value> metadata_;
    std::unordered_map<std::string, Tensor> tensors_;
};
} // namespace ainfer

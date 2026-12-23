#include "ainfer/gguf.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
namespace ainfer {
namespace {
[[noreturn]] void fail(const std::string& s) { throw std::runtime_error("GGUF: " + s); }
size_t checked_mul(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b) fail("size overflow");
    return a * b;
}
struct Reader {
    const uint8_t* data;
    size_t size, pos = 0;
    void require(size_t n) const { if (n > size - pos) fail("truncated file"); }
    template<class T> T read() {
        require(sizeof(T)); T v; std::memcpy(&v, data + pos, sizeof(T)); pos += sizeof(T); return v;
    }
    std::string string() {
        auto n = read<uint64_t>();
        if (n > 64 * 1024 * 1024) fail("string too large");
        require(size_t(n)); std::string s(reinterpret_cast<const char*>(data + pos), size_t(n));
        pos += size_t(n); return s;
    }
    Value value(uint32_t type, int depth = 0) {
        if (depth > 4) fail("metadata nesting too deep");
        switch (type) {
        case 0: return {uint64_t(read<uint8_t>())};
        case 1: return {int64_t(read<int8_t>())};
        case 2: return {uint64_t(read<uint16_t>())};
        case 3: return {int64_t(read<int16_t>())};
        case 4: return {uint64_t(read<uint32_t>())};
        case 5: return {int64_t(read<int32_t>())};
        case 6: return {double(read<float>())};
        case 7: { auto b = read<uint8_t>(); if (b > 1) fail("invalid boolean"); return {bool(b)}; }
        case 8: return {string()};
        case 9: {
            auto element_type = read<uint32_t>(); auto n = read<uint64_t>();
            if (n > 10000000 || n > size - pos) fail("invalid array size");
            Value::Array a; a.reserve(size_t(n));
            for (uint64_t i = 0; i < n; ++i) a.push_back(value(element_type, depth + 1));
            return {std::move(a)};
        }
        case 10: return {read<uint64_t>()};
        case 11: return {read<int64_t>()};
        case 12: return {read<double>()};
        default: fail("unsupported metadata type " + std::to_string(type));
        }
    }
};
}
MappedFile::MappedFile(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE f = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) fail("cannot open " + path.string());
    LARGE_INTEGER n;
    if (!GetFileSizeEx(f, &n) || n.QuadPart <= 0 || uint64_t(n.QuadPart) > SIZE_MAX) { CloseHandle(f); fail("invalid file size"); }
    size_ = size_t(n.QuadPart);
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(f); fail("file mapping creation failed"); }
    auto p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) { CloseHandle(m); CloseHandle(f); fail("file mapping failed"); }
    file_ = f; mapping_ = m; data_ = static_cast<const uint8_t*>(p);
#else
    fd_ = open(path.c_str(), O_RDONLY);
    if (fd_ < 0) fail("cannot open " + path.string());
    struct stat st{};
    if (fstat(fd_, &st) || st.st_size <= 0) { close(fd_); fd_ = -1; fail("invalid file size"); }
    size_ = size_t(st.st_size);
    void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { close(fd_); fd_ = -1; fail("file mapping failed"); }
    data_ = static_cast<const uint8_t*>(p);
#endif
}
MappedFile::~MappedFile() {
#ifdef _WIN32
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(mapping_);
    if (file_) CloseHandle(file_);
#else
    if (data_) munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) close(fd_);
#endif
}
void MappedFile::trim_resident_pages() const {
    if (!data_ || !size_) return;
#ifdef _WIN32
    // Windows does not expose a reliable MADV_DONTNEED equivalent for a
    // read-only file mapping. EmptyWorkingSet asks the memory manager to trim
    // discardable pages; the mapping remains valid and pages are faulted back
    // in by the next tensor access.
    EmptyWorkingSet(GetCurrentProcess());
#else
    // This is advisory for a file-backed private mapping. It preserves the
    // virtual mapping while allowing the kernel to evict clean model pages.
    madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
#endif
}
uint64_t Value::unsigned_value() const {
    if (auto p = std::get_if<uint64_t>(&data)) return *p;
    if (auto p = std::get_if<int64_t>(&data); p && *p >= 0) return uint64_t(*p);
    fail("expected unsigned integer metadata");
}
int64_t Value::integer() const {
    if (auto p = std::get_if<int64_t>(&data)) return *p;
    if (auto p = std::get_if<uint64_t>(&data); p && *p <= INT64_MAX) return int64_t(*p);
    fail("expected integer metadata");
}
double Value::number() const {
    if (auto p = std::get_if<double>(&data)) return *p;
    return double(integer());
}
bool Value::boolean() const { if (auto p = std::get_if<bool>(&data)) return *p; fail("expected boolean metadata"); }
const std::string& Value::text() const { if (auto p = std::get_if<std::string>(&data)) return *p; fail("expected string metadata"); }
const Value::Array& Value::array() const { if (auto p = std::get_if<Array>(&data)) return *p; fail("expected array metadata"); }
size_t type_block_size(uint32_t t) {
    switch (t) { case 0: case 1: return 1; case 8: return 32; case 12: case 13: case 14: case 18: case 21: case 23: return 256; case 30: return 1; default: fail("unsupported tensor type " + std::to_string(t)); }
}
size_t type_bytes(uint32_t t) {
    switch (t) { case 0: return 4; case 1: return 2; case 8: return 34; case 12: return 144; case 13: return 176; case 14: return 210; case 18: return 98; case 21: return 110; case 23: return 136; case 30: return 2; default: fail("unsupported tensor type " + std::to_string(t)); }
}
std::string type_name(uint32_t t) {
    switch (t) { case 0: return "F32"; case 1: return "F16"; case 8: return "Q8_0"; case 13: return "Q5_K"; case 18: return "IQ3_XXS"; case 21: return "IQ3_S"; case 23: return "IQ4_XS"; case 30: return "BF16"; case 12: return "Q4_K"; case 14: return "Q6_K"; default: return "unknown"; }
}
size_t Tensor::elements() const { size_t n = 1; for (auto d : shape) n = checked_mul(n, size_t(d)); return n; }
size_t Tensor::row_bytes() const {
    if (shape.empty() || shape[0] % type_block_size(type)) fail("invalid row shape for " + name);
    return checked_mul(size_t(shape[0]) / type_block_size(type), type_bytes(type));
}
Gguf::Gguf(const std::filesystem::path& path) : file_(path) {
    if constexpr (std::endian::native != std::endian::little) fail("little-endian host required");
    Reader r{file_.data(), file_.size()};
    if (r.read<uint32_t>() != 0x46554747u) fail("bad magic");
    version_ = r.read<uint32_t>();
    if (version_ != 2 && version_ != 3) fail("only GGUF v2/v3 supported");
    auto nt = r.read<uint64_t>(); auto nk = r.read<uint64_t>();
    if (nt > 100000 || nk > 100000) fail("excessive tensor/metadata count");
    for (uint64_t i = 0; i < nk; ++i) {
        auto key = r.string(); auto v = r.value(r.read<uint32_t>());
        if (!metadata_.emplace(key, std::move(v)).second) fail("duplicate metadata " + key);
    }
    for (uint64_t i = 0; i < nt; ++i) {
        Tensor t; t.name = r.string(); auto nd = r.read<uint32_t>();
        if (nd < 1 || nd > 4) fail("invalid tensor rank");
        for (uint32_t j = 0; j < nd; ++j) { auto d = r.read<uint64_t>(); if (!d || d > SIZE_MAX) fail("invalid dimension"); t.shape.push_back(d); }
        t.type = r.read<uint32_t>(); t.offset = r.read<uint64_t>();
        (void)t.row_bytes();
        t.bytes = checked_mul(t.elements() / type_block_size(t.type), type_bytes(t.type));
        auto name = t.name;
        if (!tensors_.emplace(name, std::move(t)).second) fail("duplicate tensor " + name);
    }
    uint64_t alignment = 32;
    if (auto v = find("general.alignment")) alignment = v->unsigned_value();
    if (!alignment || alignment > 1048576 || (alignment & (alignment - 1))) fail("invalid alignment");
    if (r.pos > SIZE_MAX - (alignment - 1)) fail("data offset overflow");
    size_t base = (r.pos + size_t(alignment - 1)) & ~size_t(alignment - 1);
    if (base > file_.size()) fail("missing tensor data");
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (auto& [name, t] : tensors_) {
        if (t.offset % alignment || t.offset > file_.size() - base || t.bytes > file_.size() - base - size_t(t.offset)) fail("invalid data range for " + name);
        t.data = file_.data() + base + size_t(t.offset);
        ranges.emplace_back(t.offset, t.offset + t.bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i) if (ranges[i].first < ranges[i-1].second) fail("overlapping tensors");
}
const Value* Gguf::find(const std::string& key) const { auto i = metadata_.find(key); return i == metadata_.end() ? nullptr : &i->second; }
const Value& Gguf::get(const std::string& key) const { auto p = find(key); if (!p) fail("missing metadata " + key); return *p; }
const Tensor& Gguf::tensor(const std::string& name) const { auto i = tensors_.find(name); if (i == tensors_.end()) fail("missing tensor " + name); return i->second; }
} // namespace ainfer

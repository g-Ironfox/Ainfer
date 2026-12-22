#pragma once
#include "ainfer/gguf.h"
#include <chrono>
#include <fstream>
#include <map>
#include <optional>
#include <span>
namespace ainfer {
class Explain {
public:
    using Clock = std::chrono::steady_clock;
    Explain(const std::filesystem::path& path, size_t values = 8, std::optional<size_t> position = {});
    std::ostream& stream() { return out_; }
    bool active() const { return active_; }
    void begin(size_t position, int token, bool logits);
    void layer(size_t loop, size_t physical, size_t logical);
    void end();
    void values(const std::string& name, std::span<const float> x);
    void step(const std::string& name, const std::string& formula, std::span<const float> result, Clock::time_point start);
    void matrix(const Tensor& w, std::span<const float> input);
    void norm(std::span<const float> x, std::span<const float> w, float eps);
    void rotation(std::span<const float> x, size_t dim, size_t pos, double base);
private:
    std::ofstream out_;
    size_t count_, steps_ = 0;
    std::optional<size_t> selected_;
    bool active_ = false;
    std::map<std::string, std::pair<size_t,double>> totals_;
};
} // namespace ainfer

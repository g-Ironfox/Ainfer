#pragma once
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
namespace ainfer {
// Estimates of source-level payloads; these are NOT hardware DRAM counters.
struct Traffic {
    uint64_t read=0, write=0, weight=0, scratch=0;
};
struct ProcessSnapshot {
    bool memory_valid=false,io_valid=false,cpu_valid=false,cycles_valid=false;
    uint64_t working_set=0,private_commit=0,peak_working_set=0,faults=0;
    uint64_t read_bytes=0,write_bytes=0,other_bytes=0,read_ops=0,write_ops=0,other_ops=0;
    double cpu_ms=0;uint64_t cpu_cycles=0;
};
ProcessSnapshot process_snapshot();
class Profile {
public:
    explicit Profile(const std::filesystem::path& prefix);
    void phase(const std::string& name) { phase_=name; }
    // Reference avoids large by-value aggregate copies in the Windows x64 calling path.
    void measure(const std::string& name,int64_t position,int layer,const Traffic& traffic,const std::function<void()>& op,bool stage=false);
    // Wall-time-only measurement for nested hot-path phases; avoids expensive
    // process/OS snapshots that would perturb very short sub-stages.
    void measure_wall(const std::string& name,int64_t position,int layer,const std::function<void()>& op,bool stage=false);
    void memory(const std::string& name,uint64_t bytes,const std::string& meaning);
    void note(const std::string& text) { notes_.push_back(text); }
    void save();
    size_t records() const { return rows_.size(); }
private:
    struct Row {
        std::string phase,name;
        int64_t position;int layer;
        bool stage;
        Traffic traffic;
        ProcessSnapshot before,after;
        double wall_ms;
    };
    struct Memory {std::string name;uint64_t bytes;std::string meaning;};
    std::filesystem::path prefix_;
    std::string phase_="startup";
    std::vector<Row> rows_;
    std::vector<Memory> memory_;
    std::vector<std::string> notes_;
};
} // namespace ainfer

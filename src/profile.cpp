#include "ainfer/profile.h"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif
namespace ainfer {
ProcessSnapshot process_snapshot() {
    ProcessSnapshot s;
#ifdef _WIN32
    auto process=GetCurrentProcess();
    PROCESS_MEMORY_COUNTERS_EX m{};m.cb=sizeof(m);
    if(GetProcessMemoryInfo(process,reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m),sizeof(m))) {
        s.memory_valid=true;s.working_set=m.WorkingSetSize;s.private_commit=m.PrivateUsage;
        s.peak_working_set=m.PeakWorkingSetSize;s.faults=m.PageFaultCount;
    }
    IO_COUNTERS io{};
    if(GetProcessIoCounters(process,&io)) {
        s.io_valid=true;s.read_bytes=io.ReadTransferCount;s.write_bytes=io.WriteTransferCount;s.other_bytes=io.OtherTransferCount;
        s.read_ops=io.ReadOperationCount;s.write_ops=io.WriteOperationCount;s.other_ops=io.OtherOperationCount;
    }
    ULONG64 cycles=0;
    if(QueryProcessCycleTime(process,&cycles)){s.cycles_valid=true;s.cpu_cycles=cycles;}
    FILETIME created,exit,kernel,user;
    if(GetProcessTimes(process,&created,&exit,&kernel,&user)) {
        auto ticks=[](FILETIME t){return (uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime;};
        s.cpu_valid=true;s.cpu_ms=double(ticks(kernel)+ticks(user))/10000.0;
    }
#endif
    return s;
}
namespace {
uint64_t delta(uint64_t a,uint64_t b) {return b>=a?b-a:0;}
int64_t signed_delta(uint64_t a,uint64_t b) {return int64_t(b)-int64_t(a);}
std::string csv(const std::string& s) {std::string o="\"";for(char c:s){o+=c;if(c=='"')o+='"';}return o+'"';}
std::filesystem::path suffix(const std::filesystem::path& p,const char* s) {auto result=p;result+=s;return result;}
}
Profile::Profile(const std::filesystem::path& prefix):prefix_(prefix) {
    if(prefix_.empty())throw std::invalid_argument("empty profile prefix");
    if(!prefix_.parent_path().empty())std::filesystem::create_directories(prefix_.parent_path());
    rows_.reserve(8192);
}
void Profile::measure(const std::string& name,int64_t position,int layer,const Traffic& traffic,const std::function<void()>& op,bool stage) {
    auto before=process_snapshot();
    auto start=std::chrono::steady_clock::now();
    op();
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    auto after=process_snapshot();
    rows_.push_back({phase_,name,position,layer,stage,traffic,before,after,ms});
}
void Profile::measure_wall(const std::string& name,int64_t position,int layer,const std::function<void()>& op,bool stage) {
    auto start=std::chrono::steady_clock::now();
    op();
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    rows_.push_back({phase_,name,position,layer,stage,{}, {}, {}, ms});
}
void Profile::memory(const std::string& name,uint64_t bytes,const std::string& meaning){memory_.push_back({name,bytes,meaning});}
void Profile::save() {
    std::ofstream steps(suffix(prefix_,".steps.csv")),summary(suffix(prefix_,".summary.csv")),report(suffix(prefix_,".md"));
    if(!steps || !summary || !report)throw std::runtime_error("cannot write profile files");
    steps<<std::setprecision(12)<<"phase,scope,position,logical_layer,operation,wall_ms,process_cpu_ms,process_cpu_cycles,memory_valid,working_set_before_bytes,working_set_after_bytes,working_set_delta_bytes,private_commit_before_bytes,private_commit_after_bytes,private_commit_delta_bytes,process_peak_working_set_bytes,page_faults_delta,io_valid,io_read_bytes,io_write_bytes,io_other_bytes,io_read_ops,io_write_ops,io_other_ops,logical_read_bytes,logical_write_bytes,weight_payload_bytes,scratch_payload_estimate_bytes\n";
    struct Total {size_t count=0;double wall=0,cpu=0;uint64_t cycles=0,reads=0,writes=0,weights=0,ior=0,iow=0,faults=0;};
    std::map<std::string,Total> totals;
    uint64_t peak=0,private_max=0;
    for(const auto& r:rows_) {
        bool mem=r.before.memory_valid&&r.after.memory_valid,io=r.before.io_valid&&r.after.io_valid,cpu=r.before.cpu_valid&&r.after.cpu_valid,cycles=r.before.cycles_valid&&r.after.cycles_valid;
        steps<<csv(r.phase)<<','<<(r.stage?"stage":"operator")<<','<<r.position<<','<<r.layer<<','<<csv(r.name)<<','<<r.wall_ms<<',';
        if(cpu)steps<<r.after.cpu_ms-r.before.cpu_ms;
        steps<<',';
        if(cycles)steps<<delta(r.before.cpu_cycles,r.after.cpu_cycles);
        steps<<','<<mem<<',';
        if(mem)steps<<r.before.working_set<<','<<r.after.working_set<<','<<signed_delta(r.before.working_set,r.after.working_set)<<','
                    <<r.before.private_commit<<','<<r.after.private_commit<<','<<signed_delta(r.before.private_commit,r.after.private_commit)<<','<<r.after.peak_working_set<<','<<delta(r.before.faults,r.after.faults);
        else steps<<",,,,,,,";
        steps<<','<<io<<',';
        if(io)steps<<delta(r.before.read_bytes,r.after.read_bytes)<<','<<delta(r.before.write_bytes,r.after.write_bytes)<<','<<delta(r.before.other_bytes,r.after.other_bytes)<<','
                  <<delta(r.before.read_ops,r.after.read_ops)<<','<<delta(r.before.write_ops,r.after.write_ops)<<','<<delta(r.before.other_ops,r.after.other_ops);
        else steps<<",,,,,";
        steps<<','<<r.traffic.read<<','<<r.traffic.write<<','<<r.traffic.weight<<','<<r.traffic.scratch<<'\n';
        std::string key=r.phase+","+(r.stage?"stage":"operator")+","+r.name;
        auto& t=totals[key];++t.count;t.wall+=r.wall_ms;
        if(cpu)t.cpu+=r.after.cpu_ms-r.before.cpu_ms;
        if(cycles)t.cycles+=delta(r.before.cpu_cycles,r.after.cpu_cycles);
        if(mem){t.faults+=delta(r.before.faults,r.after.faults);peak=std::max(peak,r.after.peak_working_set);private_max=std::max(private_max,r.after.private_commit);}
        if(io){t.ior+=delta(r.before.read_bytes,r.after.read_bytes);t.iow+=delta(r.before.write_bytes,r.after.write_bytes);}
        t.reads+=r.traffic.read;t.writes+=r.traffic.write;t.weights+=r.traffic.weight;
    }
    std::vector<std::pair<std::string,Total>> sorted(totals.begin(),totals.end());
    std::sort(sorted.begin(),sorted.end(),[](auto& a,auto& b){return a.second.wall>b.second.wall;});
    summary<<std::setprecision(12)<<"phase,scope,operation,calls,total_wall_ms,mean_wall_ms,total_process_cpu_ms,process_cpu_cycles,logical_read_bytes,logical_write_bytes,weight_payload_bytes,process_io_read_bytes,process_io_write_bytes,page_faults_delta\n";
    report<<std::fixed<<std::setprecision(3)<<"# Ainfer 内存 / 时间 / I/O 报告\n\n"
          <<"## 测量口径\n\n"
          <<"- 时间：每个算子的墙钟耗时；进程 CPU 时间累加所有线程，Windows 计数粒度较粗，短算子可能为零；process_cpu_cycles 是进程消耗的 CPU 周期，不是 retired instructions、reference cycles 或内存带宽计数。\n"
          <<"- 内存：算子前后进程工作集（驻留物理页）、私有提交量、进程历史峰值；差值不等于本算子分配量，采样间短暂峰值可能遗漏。\n"
          <<"- I/O：进程 read/write/other 计数差值，包含进程其他活动；不能当作模型磁盘读取字节。\n"
          <<"- 文件映射缺页可能由系统缓存满足；page_faults 同时包括软缺页和硬缺页，不能据此推导 SSD 读取量或 I/O 等待时间。\n"
          <<"- logical_read/write：根据源码循环估算的数据载荷，不是硬件 DRAM/缓存带宽计数；未统计解量化临时数组、重复缓存读取与统计器自身访问。\n"
          <<"- matvec 的 read = 量化权重 + 一份输入向量（唯一输入载荷）；源码实际上对每行访问输入，通常可由缓存复用；不表示只读一次。\n"
          <<"- Attention 的 read 按 Q head 累计 K/V 扫描，已计入 GQA 对共享 K/V 的重复访问；scratch 是量化点积每 worker 的 256-float block 或 Attention scores 数组的载荷估计，不含 allocator 和线程栈。\n"
          <<"- CSV 的 stage 行包含内部 operator 与测量开销，两者不能相加。日志最后统一写盘，报告自身写盘不计入结果。控制台输出、trace/explain 会干扰阶段指标。\n"
          <<"- 本机 API 查询失败的字段在 steps.csv 留空；非 Windows 平台只提供墙钟和逻辑载荷。summary 的不可用系统指标为零，请以 steps 有效位为准。\n\n"
          <<"## 进程采样\n\n进程历史峰值工作集："<<peak/1048576.0<<" MiB；采样最大私有提交量："<<private_max/1048576.0<<" MiB。\n\n"
          <<"## 显式内存清单\n\n| 区域 | MiB | 含义 |\n|---|---:|---|\n";
    for(const auto& m:memory_)report<<'|'<<m.name<<'|'<<m.bytes/1048576.0<<'|'<<m.meaning<<"|\n";
    report<<"|profiler row storage|"<<rows_.capacity()*sizeof(Row)/1048576.0<<"|记录数组 capacity；不含字符串堆、汇总表和输出缓冲|\n";
    report<<"\n未列出的 GGUF 元数据/词表、容器对象、分配器、线程栈、运行库以及 profiler 缓冲由进程内存指标覆盖。映射空间、工作集、私有提交量含义不同，不能直接相加。\n\n"
          <<"## 汇总（按墙钟耗时排序）\n\n| 阶段 / 范围 / 算子 | 次数 | 总 ms | 平均 ms | 进程 CPU 周期 | 逻辑读取 MiB | 逻辑写入 MiB | OS 读取 MiB | 缺页数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n";
    for(auto&[key,t]:sorted) {
        summary<<key<<','<<t.count<<','<<t.wall<<','<<t.wall/double(t.count)<<','<<t.cpu<<','<<t.cycles<<','<<t.reads<<','<<t.writes<<','<<t.weights<<','<<t.ior<<','<<t.iow<<','<<t.faults<<'\n';
        report<<'|'<<key<<'|'<<t.count<<'|'<<t.wall<<'|'<<t.wall/double(t.count)<<'|'<<t.cycles<<'|'<<t.reads/1048576.0<<'|'<<t.writes/1048576.0<<'|'<<t.ior/1048576.0<<'|'<<t.faults<<"|\n";
    }
    report<<"\n## 运行备注\n\n";for(auto&n:notes_)report<<"- "<<n<<'\n';
    report<<"\n本报告提供观测值和载荷估算，不分解纯磁盘等待时间。需要真实磁盘请求延迟和硬缺页归因时，应另采 ETW/WPR。\n";
    steps.flush();summary.flush();report.flush();
    if(!steps || !summary || !report)throw std::runtime_error("failed writing profile files");
}
} // namespace ainfer

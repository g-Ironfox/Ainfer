#include "ainfer/kernels.h"
#include "ainfer/quant.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <stdexcept>
namespace ainfer {
ThreadPool::ThreadPool(size_t threads) {
    if (threads < 1 || threads > 256) throw std::invalid_argument("threads must be between 1 and 256");
    workers_.reserve(threads-1);
    try { for (size_t i = 1; i < threads; ++i) workers_.emplace_back([this,i] { worker(i); }); }
    catch (...) {
        { std::lock_guard lock(mutex_); stop_ = true; }
        start_.notify_all(); for (auto& w : workers_) w.join(); throw;
    }
}
ThreadPool::~ThreadPool() {
    { std::lock_guard lock(mutex_); stop_ = true; }
    start_.notify_all(); for (auto& w : workers_) w.join();
}
void ThreadPool::worker(size_t id) {
    size_t seen = 0;
    for (;;) {
        std::unique_lock lock(mutex_);
        start_.wait(lock, [&] { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_; auto n = count_; auto job = job_; auto total = size();
        lock.unlock(); job(n*id/total, n*(id+1)/total); lock.lock();
        if (--remaining_ == 0) done_.notify_one();
    }
}
void ThreadPool::parallel_for(size_t count, std::function<void(size_t, size_t)> fn) {
    if (workers_.empty() || count < size()) { fn(0,count); return; }
    {
        std::lock_guard lock(mutex_);
        count_ = count; job_ = fn; remaining_ = workers_.size(); ++epoch_;
    }
    start_.notify_all(); fn(0,count/size());
    std::unique_lock lock(mutex_); done_.wait(lock,[&] { return remaining_ == 0; });
    job_ = {};
}
void matvec(const Tensor& w, std::span<const float> x, std::span<float> y, ThreadPool& pool) {
    if (w.shape.size() != 2 || w.shape[0] != x.size() || w.shape[1] != y.size()) throw std::invalid_argument("matvec shape mismatch: " + w.name);
    pool.parallel_for(y.size(),[&](size_t b,size_t e) { for (size_t r = b; r < e; ++r) y[r] = dot_row(w,r,x.data()); });
}
void matvec_fused(std::span<const MatVecOutput> tasks, std::span<const float> input, ThreadPool& pool) {
    if (tasks.empty()) throw std::invalid_argument("matvec_fused requires at least one task");
    std::vector<size_t> ends; ends.reserve(tasks.size());
    size_t total_rows = 0;
    for (const auto& task : tasks) {
        if (!task.weight || task.weight->shape.size() != 2 || task.weight->shape[0] != input.size() ||
            task.weight->shape[1] != task.output.size())
            throw std::invalid_argument("fused matvec shape mismatch");
        total_rows += task.output.size(); ends.push_back(total_rows);
    }
    pool.parallel_for(total_rows, [&](size_t b, size_t e) {
        for (size_t index = b; index < e; ++index) {
            const auto it = std::upper_bound(ends.begin(), ends.end(), index);
            const size_t ti = size_t(it - ends.begin());
            const size_t begin = ti ? ends[ti-1] : 0;
            const auto& task = tasks[ti];
            task.output[index-begin] = dot_row(*task.weight, index-begin, input.data());
        }
    });
}
void quantize_int8(std::span<const float> input,std::span<int8_t> quantized,std::span<float> scales,std::span<int32_t> sum16) {
    if(input.size()%32 || quantized.size()<input.size() || scales.size()<(input.size()+31)/32 ||
       (!sum16.empty() && sum16.size() < (input.size()+15)/16)) throw std::invalid_argument("INT8 quantization shape mismatch");
    for(size_t b=0;b<input.size();b+=32){
        float amax=0;for(size_t j=0;j<32;++j)amax=std::max(amax,std::abs(input[b+j]));
        float scale=amax>0?amax/127.0f:1.0f;scales[b/32]=scale;
        int32_t s0=0,s1=0;
        for(size_t j=0;j<32;++j) {
            const int8_t q=int8_t(std::clamp(int(std::lrint(input[b+j]/scale)),-127,127));
            quantized[b+j]=q;
            if(j<16) s0 += q; else s1 += q;
        }
        if(!sum16.empty()) { sum16[b/16]=s0; sum16[b/16+1]=s1; }
    }
}
void matvec_int8_quantized(const Tensor& w,std::span<const int8_t> quantized,std::span<const float> scales,
                           std::span<const int32_t> sum16,std::span<float> output,ThreadPool& pool) {
    if(w.shape.size()!=2 || w.shape[0]!=quantized.size() || w.shape[1]!=output.size() || quantized.size()%32 || scales.size()<quantized.size()/32)throw std::invalid_argument("INT8 matvec shape mismatch: "+w.name);
    if(w.type!=12 && w.type!=14)throw std::invalid_argument("INT8 matvec expects quantized weight: "+w.name);
    if(!sum16.empty() && sum16.size() < quantized.size()/16) throw std::invalid_argument("INT8 activation sum shape mismatch");
    pool.parallel_for(output.size(),[&](size_t b,size_t e){for(size_t r=b;r<e;++r)output[r]=dot_row_int8(w,r,quantized.data(),scales.data(),sum16.empty()?nullptr:sum16.data());});
}
void matmul_int8_quantized_batch_fused(std::span<const BatchMatVecOutput> tasks,
    size_t batch, size_t input_width, std::span<const int8_t> quantized,
    std::span<const float> scales, std::span<const int32_t> sum16, ThreadPool& pool) {
    if(tasks.empty() || !batch || batch>16 || !input_width || input_width%256)
        throw std::invalid_argument("invalid batched INT8 matvec dimensions");
    const size_t scale_stride=input_width/32, sum_stride=input_width/16;
    if(quantized.size()<batch*input_width || scales.size()<batch*scale_stride ||
       (!sum16.empty() && sum16.size()<batch*sum_stride))
        throw std::invalid_argument("batched INT8 activation shape mismatch");
    std::vector<size_t> ends; ends.reserve(tasks.size());
    size_t total_rows=0;
    for(const auto& task:tasks) {
        if(!task.weight || task.weight->shape.size()!=2 || size_t(task.weight->shape[0])!=input_width ||
           (task.weight->type!=12 && task.weight->type!=14) ||
           task.output.size()!=batch*size_t(task.weight->shape[1]))
            throw std::invalid_argument("batched INT8 projection shape mismatch");
        total_rows+=size_t(task.weight->shape[1]); ends.push_back(total_rows);
    }
    pool.parallel_for(total_rows,[&](size_t begin,size_t end) {
        std::array<float,16> values{};
        for(size_t index=begin;index<end;++index) {
            const auto it=std::upper_bound(ends.begin(),ends.end(),index);
            const size_t ti=size_t(it-ends.begin());
            const size_t row=index-(ti?ends[ti-1]:0);
            const auto& task=tasks[ti];
            dot_row_int8_batch(*task.weight,row,batch,input_width,quantized.data(),
                               scales.data(),sum16.empty()?nullptr:sum16.data(),values.data());
            const size_t rows=size_t(task.weight->shape[1]);
            for(size_t b=0;b<batch;++b)task.output[b*rows+row]=values[b];
        }
    });
}template<size_t Rows>
void compute_int8_row_tile(const MatVecOutput& task, size_t first_row,
                           const int8_t* quantized, const float* scales,
                           const int32_t* sums, size_t count) {
    // Group rows for scheduling while preserving sequential packed-weight reads.
    for(size_t lane=0;lane<Rows && lane<count;++lane)
        task.output[first_row+lane]=dot_row_int8(*task.weight,first_row+lane,
                                                quantized,scales,sums);
}
void matvec_int8_quantized_fused(std::span<const MatVecOutput> tasks,
                                  std::span<const int8_t> quantized, std::span<const float> scales,
                                  std::span<const int32_t> sum16, ThreadPool& pool,
                                  size_t rows_per_tile) {
    if (tasks.empty()) throw std::invalid_argument("fused INT8 matvec requires at least one task");
    if (rows_per_tile != 2 && rows_per_tile != 4)
        throw std::invalid_argument("INT8 rows_per_tile must be 2 or 4");
    if (quantized.empty() || quantized.size()%32 || scales.size() < quantized.size()/32 ||
        (!sum16.empty() && sum16.size() < quantized.size()/16))
        throw std::invalid_argument("fused INT8 activation shape mismatch");
    std::vector<size_t> ends; ends.reserve(tasks.size());
    size_t total_tiles = 0;
    for (const auto& task : tasks) {
        if (!task.weight || task.weight->shape.size()!=2 || task.weight->shape[0]!=quantized.size() ||
            task.weight->shape[1]!=task.output.size() || (task.weight->type!=12 && task.weight->type!=14))
            throw std::invalid_argument("fused INT8 matvec shape mismatch");
        total_tiles += (task.output.size()+rows_per_tile-1)/rows_per_tile;
        ends.push_back(total_tiles);
    }
    const int32_t* sums = sum16.empty() ? nullptr : sum16.data();
    pool.parallel_for(total_tiles, [&](size_t b, size_t e) {
        for (size_t tile=b; tile<e; ++tile) {
            const auto it = std::upper_bound(ends.begin(), ends.end(), tile);
            const size_t ti = size_t(it - ends.begin());
            const size_t first_tile = ti ? ends[ti-1] : 0;
            const size_t row = (tile-first_tile)*rows_per_tile;
            const size_t count = std::min(rows_per_tile, tasks[ti].output.size()-row);
            if (rows_per_tile == 4)
                compute_int8_row_tile<4>(tasks[ti],row,quantized.data(),scales.data(),sums,count);
            else
                compute_int8_row_tile<2>(tasks[ti],row,quantized.data(),scales.data(),sums,count);
        }
    });
}
void matvec_int8(const Tensor& w,std::span<const float> input,std::span<float> output,ThreadPool& pool) {
    if(w.shape.size()!=2 || w.shape[0]!=input.size() || w.shape[1]!=output.size())throw std::invalid_argument("matvec shape mismatch: "+w.name);
    if(w.type!=12 && w.type!=14){matvec(w,input,output,pool);return;}
    std::vector<int8_t> quantized(input.size());std::vector<float> scales((input.size()+31)/32);
    std::vector<int32_t> sum16((input.size()+15)/16);
    quantize_int8(input,quantized,scales,sum16);matvec_int8_quantized(w,quantized,scales,sum16,output,pool);
}
void rms_norm(std::span<const float> x, std::span<const float> w, float eps, std::span<float> y) {
    if (x.empty() || w.size() != x.size() || y.size() != x.size()) throw std::invalid_argument("rms_norm shape mismatch");
    double square_sum = 0;
    for (float v : x) square_sum += double(v)*v;
    float scale = 1.0f / std::sqrt(float(square_sum / double(x.size())) + eps);
    for (size_t i = 0; i < x.size(); ++i) y[i] = x[i] * scale * w[i];
}
void rope(std::span<float> x, size_t heads, size_t dim, size_t rot, size_t pos, double base) {
    if (x.size() != heads*dim || !rot || rot > dim || rot%2 || base <= 0) throw std::invalid_argument("rope shape mismatch");
    for (size_t j = 0; j < rot; j += 2) {
        double angle = double(pos) * std::pow(base, -double(j)/double(rot));
        float c = float(std::cos(angle)), s = float(std::sin(angle));
        for (size_t h = 0; h < heads; ++h) {
            size_t i = h*dim+j; float a = x[i], b = x[i+1];
            x[i] = a*c-b*s; x[i+1] = a*s+b*c;
        }
    }
}
void softmax(std::span<float> x) {
    if (x.empty()) throw std::invalid_argument("empty softmax");
    float maximum = *std::max_element(x.begin(),x.end());
    double sum = 0;
    for (float& v : x) { v = std::exp(v-maximum); sum += v; }
    for (float& v : x) v /= float(sum);
}
void attention(std::span<const float> q, std::span<const float> k, std::span<const float> v,
               size_t heads, size_t kv_heads, size_t dim, size_t tokens,
               std::span<float> out, ThreadPool& pool, AttentionDetails* details) {
    size_t width = kv_heads*dim;
    if (!heads || !kv_heads || heads%kv_heads || !dim || !tokens || q.size()!=heads*dim || out.size()!=q.size() || k.size()!=tokens*width || v.size()!=k.size()) throw std::invalid_argument("attention shape mismatch");
    pool.parallel_for(heads,[&](size_t b,size_t e) {
        std::vector<float> scores(tokens);
        float scale = 1.0f/std::sqrt(float(dim));
        for (size_t h = b; h < e; ++h) {
            size_t kh = h/(heads/kv_heads);
            auto started = details && h==0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t t = 0; t < tokens; ++t) {
                float sum = 0;
                for (size_t j = 0; j < dim; ++j) sum += q[h*dim+j] * k[t*width+kh*dim+j];
                scores[t] = sum*scale;
            }
            if(details && h==0) {
                details->score_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                details->raw_scores=scores;started=std::chrono::steady_clock::now();
            }
            softmax(scores);
            if(details && h==0) {
                details->softmax_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                details->probabilities=scores;started=std::chrono::steady_clock::now();
            }
            auto dest = out.subspan(h*dim,dim); std::fill(dest.begin(),dest.end(),0.0f);
            for (size_t t = 0; t < tokens; ++t) {
                const float* value = v.data()+t*width+kh*dim;
                for (size_t j = 0; j < dim; ++j) dest[j] += scores[t]*value[j];
            }
            if(details && h==0) details->weighted_sum_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        }
    });
}
} // namespace ainfer

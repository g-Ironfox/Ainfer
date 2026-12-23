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
    size_t total_rows = 0;
    for (const auto& task : tasks) {
        if (!task.weight || task.weight->shape.size() != 2 || task.weight->shape[0] != input.size() ||
            task.weight->shape[1] != task.output.size())
            throw std::invalid_argument("fused matvec shape mismatch");
        total_rows += task.output.size();
    }
    pool.parallel_for(total_rows, [&](size_t b, size_t e) {
        // Each worker walks task boundaries once, rather than binary-searching
        // the task table for every output row.
        size_t task_begin = 0;
        for (const auto& task : tasks) {
            const size_t task_end = task_begin + task.output.size();
            const size_t first = std::max(b, task_begin);
            const size_t last = std::min(e, task_end);
            for (size_t index = first; index < last; ++index) {
                const size_t row = index - task_begin;
                task.output[row] = dot_row(*task.weight, row, input.data());
            }
            task_begin = task_end;
            if (task_begin >= e) break;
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
    if(w.type!=0 && w.type!=1 && w.type!=8 && w.type!=12 && w.type!=13 && w.type!=14 && w.type!=18 && w.type!=21 && w.type!=23 && w.type!=30)throw std::invalid_argument("INT8 matvec weight type is unsupported: "+w.name);
    if(!sum16.empty() && sum16.size() < quantized.size()/16) throw std::invalid_argument("INT8 activation sum shape mismatch");
    pool.parallel_for(output.size(),[&](size_t b,size_t e){for(size_t r=b;r<e;++r)output[r]=dot_row_int8(w,r,quantized.data(),scales.data(),sum16.empty()?nullptr:sum16.data());});
}
void matmul_int8_quantized_batch_fused(std::span<const BatchMatVecOutput> tasks,
    size_t batch, size_t input_width, std::span<const int8_t> quantized,
    std::span<const float> scales, std::span<const int32_t> sum16, ThreadPool& pool) {
    if(tasks.empty() || !batch || batch>16 || !input_width || input_width%32)
        throw std::invalid_argument("invalid batched INT8 matvec dimensions");
    const size_t scale_stride=(input_width+31)/32, sum_stride=(input_width+15)/16;
    if(quantized.size()<batch*input_width || scales.size()<batch*scale_stride ||
       (!sum16.empty() && sum16.size()<batch*sum_stride))
        throw std::invalid_argument("batched INT8 activation shape mismatch");
    size_t total_rows=0;
    for(const auto& task:tasks) {
        if(!task.weight || task.weight->shape.size()!=2 || size_t(task.weight->shape[0])!=input_width ||
           (task.weight->type!=12 && task.weight->type!=14) ||
           task.output.size()!=batch*size_t(task.weight->shape[1]))
            throw std::invalid_argument("batched INT8 projection shape mismatch");
        total_rows+=size_t(task.weight->shape[1]);
    }
    pool.parallel_for(total_rows,[&](size_t begin,size_t end) {
        size_t task_begin=0;
        for(const auto& task:tasks) {
            const size_t rows=size_t(task.weight->shape[1]),task_end=task_begin+rows;
            const size_t first=std::max(begin,task_begin),last=std::min(end,task_end);
            for(size_t index=first;index<last;++index) {
                const size_t row=index-task_begin;
                for(size_t b=0;b<batch;++b)
                    task.output[b*rows+row]=dot_row_int8(*task.weight,row,
                        quantized.data()+b*input_width,scales.data()+b*scale_stride,
                        sum16.empty()?nullptr:sum16.data()+b*sum_stride);
            }
            task_begin=task_end;
            if(task_begin>=end)break;
        }
    });
}
void matmul_int8_batch_fused(std::span<const BatchMatVecOutput> tasks,
    size_t batch,size_t input_width,std::span<const float> input,
    std::span<int8_t> quantized,std::span<float> scales,
    std::span<int32_t> sum16,ThreadPool& pool) {
    if(!batch || !input_width || input_width%32 || input.size()!=batch*input_width ||
       quantized.size()<input.size() || scales.size()<batch*(input_width/32) ||
       sum16.size()<batch*(input_width/16))
        throw std::invalid_argument("fused INT8 float batch shape mismatch");
    const size_t scale_stride=input_width/32,sum_stride=input_width/16;
    for(size_t b=0;b<batch;++b)
        quantize_int8(input.subspan(b*input_width,input_width),
            quantized.subspan(b*input_width,input_width),
            scales.subspan(b*scale_stride,scale_stride),
            sum16.subspan(b*sum_stride,sum_stride));
    matmul_int8_quantized_batch_fused(tasks,batch,input_width,
        std::span<const int8_t>(quantized.data(),input.size()),
        std::span<const float>(scales.data(),batch*scale_stride),
        std::span<const int32_t>(sum16.data(),batch*sum_stride),pool);
}

template<size_t Rows>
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
    size_t total_tiles = 0;
    for (const auto& task : tasks) {
        if (!task.weight || task.weight->shape.size()!=2 || task.weight->shape[0]!=quantized.size() ||
            task.weight->shape[1]!=task.output.size() ||
            (task.weight->type!=0 && task.weight->type!=1 && task.weight->type!=8 &&
             task.weight->type!=12 && task.weight->type!=13 && task.weight->type!=14 &&
             task.weight->type!=18 && task.weight->type!=21 && task.weight->type!=23 &&
             task.weight->type!=30))
            throw std::invalid_argument("fused INT8 matvec shape mismatch");
        total_tiles += (task.output.size()+rows_per_tile-1)/rows_per_tile;
    }
    const int32_t* sums = sum16.empty() ? nullptr : sum16.data();
    pool.parallel_for(total_tiles, [&](size_t b, size_t e) {
        size_t task_begin=0;
        for(const auto& task:tasks) {
            const size_t rows=task.output.size();
            const size_t task_tiles=(rows+rows_per_tile-1)/rows_per_tile;
            const size_t task_end=task_begin+task_tiles;
            const size_t first=std::max(b,task_begin),last=std::min(e,task_end);
            for(size_t tile=first;tile<last;++tile) {
                const size_t row=(tile-task_begin)*rows_per_tile;
                const size_t count=std::min(rows_per_tile,rows-row);
                if (rows_per_tile == 4)
                    compute_int8_row_tile<4>(task,row,quantized.data(),scales.data(),sums,count);
                else
                    compute_int8_row_tile<2>(task,row,quantized.data(),scales.data(),sums,count);
            }
            task_begin=task_end;
            if(task_begin>=e)break;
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
               std::span<float> out, ThreadPool& pool, AttentionDetails* details, std::span<float> score_scratch) {
    size_t width = kv_heads*dim;
    if (!heads || !kv_heads || heads%kv_heads || !dim || !tokens || q.size()!=heads*dim || out.size()!=q.size() || k.size()!=tokens*width || v.size()!=k.size() ||
        (!score_scratch.empty() && score_scratch.size()<heads*tokens)) throw std::invalid_argument("attention shape mismatch");
    pool.parallel_for(heads,[&](size_t b,size_t e) {
        // Decode commonly has short contexts; keep score scratch on the stack
        // and only allocate for longer prefill/context windows.
        std::array<float,256> short_scores{};
        std::vector<float> long_scores;
        if(score_scratch.empty() && tokens>short_scores.size()) long_scores.resize(tokens);
        float scale = 1.0f/std::sqrt(float(dim));
        for (size_t h = b; h < e; ++h) {
            std::span<float> scores = !score_scratch.empty()
                ? score_scratch.subspan(h*tokens,tokens)
                : (tokens<=short_scores.size()
                    ? std::span<float>(short_scores.data(),tokens)
                    : std::span<float>(long_scores));
            size_t kh = h/(heads/kv_heads);
            auto started = details && h==0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            for (size_t t = 0; t < tokens; ++t) {
                float sum = 0;
                for (size_t j = 0; j < dim; ++j) sum += q[h*dim+j] * k[t*width+kh*dim+j];
                scores[t] = sum*scale;
            }
            if(details && h==0) {
                details->score_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                details->raw_scores.assign(scores.begin(),scores.end());started=std::chrono::steady_clock::now();
            }
            softmax(scores);
            if(details && h==0) {
                details->softmax_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                details->probabilities.assign(scores.begin(),scores.end());started=std::chrono::steady_clock::now();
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

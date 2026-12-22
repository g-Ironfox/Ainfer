#include "ainfer/explain.h"
#include "ainfer/quant.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <stdexcept>
namespace ainfer {
Explain::Explain(const std::filesystem::path& path,size_t values,std::optional<size_t> position)
    :out_(path),count_(values),selected_(position) {
    if (!out_) throw std::runtime_error("cannot open calculation explanation file");
    if (!count_ || count_>256) throw std::invalid_argument("explain-values must be 1..256");
    out_<<std::setprecision(9)<<"AINFER CALCULATION WALKTHROUGH (UTF-8)\n"
        <<"每个步骤：公式、实际输出统计、前 N 个值、算子墙钟时间。\n"
        <<"索引均从 0 开始；矩阵使用 GGUF [in,out] 布局。\n"
        <<"量化行/Attention head 0 的细节是示例，不是完整矩阵转储。\n"
        <<"step 时间不含该步骤日志和统计；包含线程调度。\n"
        <<"启用日志会改变缓存和总体速度，时间不能作为无日志性能基准。\n"
        <<"权重字节数是逻辑访问量，不是实测 DRAM 流量。\n";
    if(selected_) out_<<"仅展开 position="<<*selected_<<"；其余位置正常计算。\n";
}
void Explain::begin(size_t pos,int token,bool logits) {
    active_=!selected_ || *selected_==pos;
    if(!active_) return;
    steps_=0;totals_.clear();
    out_<<"\n================ TOKEN position="<<pos<<" id="<<token<<" compute_logits="<<logits<<" ================\n";
}
void Explain::layer(size_t loop,size_t physical,size_t logical) {
    if(active_) out_<<"\n--- loop="<<loop<<" physical_layer="<<physical<<" logical_layer="<<logical<<" ---\n";
}
void Explain::values(const std::string& name,std::span<const float> x) {
    if(!active_)return;
    double sum=0,ss=0;float low=INFINITY,high=-INFINITY;size_t bad=0;
    for(float v:x) {
        if(!std::isfinite(v)){++bad;continue;}
        sum+=v;ss+=double(v)*v;low=std::min(low,v);high=std::max(high,v);
    }
    size_t finite=x.size()-bad;
    out_<<"  "<<name<<" n="<<x.size()<<" min="<<(finite?low:0)<<" max="<<(finite?high:0)
        <<" mean="<<(finite?sum/double(finite):0)<<" rms="<<(finite?std::sqrt(ss/double(finite)):0)<<" nonfinite="<<bad<<"\n  first=[";
    for(size_t i=0;i<std::min(count_,x.size());++i)out_<<(i?", ":"")<<x[i];
    out_<<"]\n";
}
void Explain::step(const std::string& name,const std::string& formula,std::span<const float> result,Clock::time_point start) {
    if(!active_)return;
    double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    auto& total=totals_[name];++total.first;total.second+=ms;
    out_<<"\n["<<++steps_<<"] "<<name<<"  elapsed_ms="<<ms<<"\n  "<<formula<<'\n';
    values("output",result);
}
void Explain::matrix(const Tensor& w,std::span<const float> input) {
    if(!active_)return;
    out_<<"  tensor="<<w.name<<" GGUF_shape=["<<w.shape[0]<<','<<w.shape[1]<<"] type="<<type_name(w.type)
        <<" weight_bytes="<<w.bytes<<" row_bytes="<<w.row_bytes()<<" MACs="<<w.elements()<<"\n";
    values("input",input);
    size_t n=std::min(count_,input.size());
    std::vector<float> row(size_t(w.shape[0]));dequantize_row(w,0,row.data());
    out_<<"  row 0 数值示例（完整结果由生产内核计算；此处仅展示前 N 项）:\n";
    double partial=0;
    for(size_t j=0;j<n;++j){double p=double(row[j])*input[j];partial+=p;out_<<"    w[0,"<<j<<"]="<<row[j]<<" * x["<<j<<"]="<<input[j]<<" => "<<p<<'\n';}
    out_<<"  展示项 partial_sum="<<partial<<"；未包含其余 "<<input.size()-n<<" 项。\n";
    if(w.type==12 || w.type==14) {
        out_<<"  block[0]：256 values / "<<type_bytes(w.type)<<" bytes; raw_prefix_hex=";
        for(size_t i=0;i<16;++i)out_<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(w.data[i])<<' ';
        out_<<std::dec<<std::setfill(' ')<<'\n';
        uint16_t h;std::memcpy(&h,w.data+(w.type==12?0:208),2);
        out_<<"  block_scale_d="<<fp16_to_float(h)<<'\n';
        if(w.type==12){std::memcpy(&h,w.data+2,2);out_<<"  dmin="<<fp16_to_float(h)<<"; dequant[j] = d * group_scale * q4 - dmin * group_min\n";}
        else out_<<"  dequant[j] = d * signed_group_scale * (q6 - 32)\n";
    }
}
void Explain::norm(std::span<const float> x,std::span<const float> w,float eps) {
    if(!active_)return;
    double ss=0;for(float v:x)ss+=double(v)*v;
    float scale=1.0f/std::sqrt(float(ss/double(x.size()))+eps);
    out_<<"  sum_squares="<<ss<<" mean_square="<<ss/double(x.size())<<" eps="<<eps<<" inverse_rms="<<scale<<'\n';
    out_<<"  y[0] = "<<x[0]<<" * "<<scale<<" * norm_weight[0]("<<w[0]<<")\n";
}
void Explain::rotation(std::span<const float> x,size_t dim,size_t pos,double base) {
    if(!active_)return;
    double theta=double(pos)*std::pow(base,-0.0/double(dim));
    out_<<"  RoPE adjacent pair: theta[j] = position * base^(-j/rot_dim), j=0,2,...\n"
        <<"  base="<<base<<" position="<<pos<<" first_pair_before=["<<x[0]<<", "<<x[1]<<"] theta="<<theta
        <<" cos="<<std::cos(theta)<<" sin="<<std::sin(theta)<<"\n"
        <<"  (a,b) -> (a*cos-b*sin, a*sin+b*cos)\n";
}
void Explain::end() {
    if(!active_)return;
    out_<<"\n--- 此 token 的算子时间合计（不含日志） ---\n";
    double sum=0;for(auto&[name,t]:totals_){out_<<name<<" calls="<<t.first<<" total_ms="<<t.second<<'\n';sum+=t.second;}
    out_<<"steps="<<steps_<<" summed_operator_ms="<<sum<<"\n";out_.flush();active_=false;
}
} // namespace ainfer

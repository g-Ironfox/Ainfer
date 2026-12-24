#include "ainfer/quant.h"
#include "ainfer/kernels.h"
#include <array>
#include <numeric>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace ainfer;
namespace {
void require(bool b,const char* msg) { if (!b) throw std::runtime_error(msg); }
void close(float a,float b,float eps=1e-5f) { if (std::abs(a-b)>eps || !std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("numeric mismatch: "+std::to_string(a)+" vs "+std::to_string(b)); }
void put16(uint8_t* p,uint16_t x) { std::memcpy(p,&x,2); }
void test_half() {
    close(fp16_to_float(0x3c00),1); close(fp16_to_float(0xc000),-2);
    close(fp16_to_float(0x0001),std::ldexp(1.0f,-24),1e-12f);
    close(fp16_to_float(0x03ff),std::ldexp(1023.0f,-24),1e-12f);
    close(fp16_to_float(0x0400),std::ldexp(1.0f,-14),1e-12f);
    require(std::isinf(fp16_to_float(0x7c00)),"half infinity");
    require(std::isnan(fp16_to_float(0x7e00)),"half NaN");
    require(std::signbit(fp16_to_float(0x8000)),"half negative zero");
}
void test_quant() {
    std::array<uint8_t,144> q4{}; put16(q4.data(),0x3800); put16(q4.data()+2,0x3400);
    // Construct the packed representation from independently chosen scales/minima.
    std::array<int,8> sc{3,17,35,61,49,27,56,7},mn{2,51,19,46,33,12,63,5};
    for (int g=0;g<4;++g) {
        q4[size_t(4+g)]=uint8_t(sc[g] | ((sc[g+4]>>4)<<6));
        q4[size_t(8+g)]=uint8_t(mn[g] | ((mn[g+4]>>4)<<6));
        q4[size_t(12+g)]=uint8_t((sc[g+4]&15) | ((mn[g+4]&15)<<4));
    }
    std::array<float,256> expected{},actual{},input{};
    for (int i=0;i<256;++i) {
        int g=i/32,j=i%32,val=(i*7+3)%16;
        q4[size_t(16+(g/2)*32+j)]|=uint8_t(val<<((g%2)*4));
        expected[size_t(i)]=0.5f*float(sc[g])*float(val)-0.25f*float(mn[g]);
        input[size_t(i)]=float(i%11-5)*0.125f;
    }
    dequantize_block(12,q4.data(),actual.data()); for (size_t i=0;i<256;++i) close(actual[i],expected[i]);
    Tensor t{"test",{256,1},12,0,144,q4.data()};
    double ref=0;for (size_t i=0;i<256;++i) ref+=double(expected[i])*input[i];
    close(dot_row(t,0,input.data()),float(ref),1e-3f);
    std::array<int8_t,256> q4_input_q{}; std::array<float,8> q4_input_scale{};
    for (size_t i=0;i<q4_input_q.size();++i) q4_input_q[i]=int8_t(int(i*29%255)-127);
    for (size_t i=0;i<q4_input_scale.size();++i) q4_input_scale[i]=0.002f+float(i)*0.0005f;
    double q4_ref=0;
    for (size_t i=0;i<256;++i) q4_ref+=double(expected[i])*double(q4_input_q[i])*q4_input_scale[i/32];
    close(dot_row_int8(t,0,q4_input_q.data(),q4_input_scale.data()),float(q4_ref),2e-3f);
    std::array<int32_t,16> q4_sum16{};
    for (size_t b=0;b<q4_input_q.size();b+=16)
        for (size_t j=0;j<16;++j) q4_sum16[b/16] += q4_input_q[b+j];
    close(dot_row_int8(t,0,q4_input_q.data(),q4_input_scale.data(),q4_sum16.data()),float(q4_ref),2e-3f);
    std::array<uint8_t,210> q6{}; put16(q6.data()+208,0x3800);
    for (int g=0;g<16;++g) q6[size_t(192+g)]=uint8_t(int8_t(g-8));
    for (int i=0;i<256;++i) {
        int half=i/128,g=(i%128)/32,j=i%32,q=(i*13+9)%64;
        q6[size_t(half*64+(g%2)*32+j)]|=uint8_t((q&15)<<((g/2)*4));
        q6[size_t(128+half*32+j)]|=uint8_t((q>>4)<<(g*2));
        expected[size_t(i)]=0.5f*float(i/16-8)*float(q-32);
    }
    dequantize_block(14,q6.data(),actual.data()); for (size_t i=0;i<256;++i) close(actual[i],expected[i]);
    t.type=14;t.data=q6.data();t.bytes=210;
    ref=0;for (size_t i=0;i<256;++i) ref+=double(expected[i])*input[i];
    close(dot_row(t,0,input.data()),float(ref),1e-3f);
    std::array<int8_t,256> input_q{}; std::array<float,8> input_scale{};
    for (size_t i=0;i<input_q.size();++i) input_q[i]=int8_t(int(i*37%255)-127);
    for (size_t i=0;i<input_scale.size();++i) input_scale[i]=0.003f+float(i)*0.0007f;
    double q6_ref=0;
    for (size_t i=0;i<256;++i) q6_ref+=double(expected[i])*double(input_q[i])*input_scale[i/32];
    close(dot_row_int8(t,0,input_q.data(),input_scale.data()),float(q6_ref),2e-3f);
    std::array<int32_t,16> sum16{};
    for (size_t b=0;b<input_q.size();b+=16)
        for (size_t j=0;j<16;++j) sum16[b/16] += input_q[b+j];
    close(dot_row_int8(t,0,input_q.data(),input_scale.data(),sum16.data()),float(q6_ref),2e-3f);

    // Exercise the fused IQ3 decode/dot paths with non-zero packed data and
    // compare both float and INT8 activation paths with an independent
    // dequantized reference.
    auto check_iq3_dot = [&](uint32_t type, size_t bytes, const char* name) {
        std::vector<uint8_t> packed(bytes);
        for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint8_t(i * 37u + 11u);
        put16(packed.data(), 0x3800);
        std::array<float,256> decoded{};
        dequantize_block(type, packed.data(), decoded.data());
        Tensor tensor{name,{256,1},type,0,bytes,packed.data()};
        double ref_float = 0.0;
        for (size_t i = 0; i < decoded.size(); ++i) ref_float += double(decoded[i]) * input[i];
        close(dot_row(tensor,0,input.data()), float(ref_float), 2e-2f);
        std::array<int8_t,256> qinput{};
        std::array<float,8> qscale{};
        for (size_t i = 0; i < qinput.size(); ++i)
            qinput[i] = i==37 ? int8_t(-128) : int8_t(int(i * 29u % 255u) - 127);
        for (size_t i = 0; i < qscale.size(); ++i) qscale[i] = 0.002f + float(i) * 0.0005f;
        double ref_int8 = 0.0;
        for (size_t i = 0; i < decoded.size(); ++i)
            ref_int8 += double(decoded[i]) * double(qinput[i]) * qscale[i / 32];
        close(dot_row_int8(tensor,0,qinput.data(),qscale.data()), float(ref_int8), 2e-2f);
    };
    check_iq3_dot(21, 110, "iq3_s_nonzero");
    check_iq3_dot(18, 98, "iq3_xxs_nonzero");
    // IQ3_S and IQ3_XXS lookup-grid zero vectors.
    std::array<uint8_t,110> iq3s{}; put16(iq3s.data(),0x3c00);
    std::array<float,256> iq3_expected{};
    dequantize_block(21,iq3s.data(),iq3_expected.data());
    for(float v:iq3_expected) close(v,1.0f);
    Tensor iq3s_tensor{"iq3_s",{256,1},21,0,110,iq3s.data()};
    close(dot_row(iq3s_tensor,0,input.data()),float(std::accumulate(input.begin(),input.end(),0.0f)),1e-3f);

    std::array<uint8_t,98> iq3xxs{}; put16(iq3xxs.data(),0x3c00);
    dequantize_block(18,iq3xxs.data(),iq3_expected.data());
    for(float v:iq3_expected) close(v,1.0f);
    Tensor iq3xxs_tensor{"iq3_xxs",{256,1},18,0,98,iq3xxs.data()};
    close(dot_row(iq3xxs_tensor,0,input.data()),float(std::accumulate(input.begin(),input.end(),0.0f)),1e-3f);

    // Exercise fused 2-/4-row tiles, including non-multiple tails and
    // different projection row counts (as in QKV / Gate-Up scheduling).
    ThreadPool pool(3);
    auto check_fused_tiles = [&](const Tensor& one_row, size_t row_bytes,
                                 const std::array<int8_t,256>& xq,
                                 const std::array<float,8>& xs,
                                 const std::array<int32_t,16>& sx) {
        std::vector<uint8_t> packed(row_bytes * 5);
        for (size_t r=0;r<5;++r) std::memcpy(packed.data()+r*row_bytes,one_row.data,row_bytes);
        Tensor five_rows=one_row;
        five_rows.shape[1]=5; five_rows.bytes=packed.size(); five_rows.data=packed.data();
        std::vector<uint8_t> packed2(row_bytes * 3);
        for (size_t r=0;r<3;++r) std::memcpy(packed2.data()+r*row_bytes,one_row.data,row_bytes);
        Tensor three_rows=one_row;
        three_rows.name="three_rows"; three_rows.shape[1]=3;
        three_rows.bytes=packed2.size(); three_rows.data=packed2.data();
        std::array<float,5> expected5{};
        std::array<float,3> expected3{};
        for (size_t r=0;r<expected5.size();++r)
            expected5[r]=dot_row_int8(five_rows,r,xq.data(),xs.data(),sx.data());
        for (size_t r=0;r<expected3.size();++r)
            expected3[r]=dot_row_int8(three_rows,r,xq.data(),xs.data(),sx.data());
        for (size_t tile : {size_t(2),size_t(4)}) {
            std::array<float,5> out5{}; std::array<float,3> out3{};
            std::array<MatVecOutput,2> tasks{{{&five_rows,out5},{&three_rows,out3}}};
            matvec_int8_quantized_fused(tasks,xq,xs,sx,pool,tile);
            for (size_t r=0;r<out5.size();++r) close(out5[r],expected5[r],2e-3f);
            for (size_t r=0;r<out3.size();++r) close(out3[r],expected3[r],2e-3f);
        }
        std::array<float,5> out{};
        std::array<MatVecOutput,1> task{{{&five_rows,out}}};
        bool threw=false;
        try { matvec_int8_quantized_fused(task,xq,xs,sx,pool,3); }
        catch (const std::invalid_argument&) { threw=true; }
        require(threw,"fused INT8 matvec rejects unsupported tile size");
    };
    // Use the matching precomputed sums for each activation quantization.
    check_fused_tiles(Tensor{"q4_rows",{256,1},12,0,144,q4.data()},144,
                      q4_input_q,q4_input_scale,q4_sum16);
    check_fused_tiles(Tensor{"q6_rows",{256,1},14,0,210,q6.data()},210,
                      input_q,input_scale,sum16);
    check_fused_tiles(Tensor{"iq3s_rows",{256,1},21,0,110,iq3s.data()},110,
                      q4_input_q,q4_input_scale,q4_sum16);
    check_fused_tiles(Tensor{"iq3xxs_rows",{256,1},18,0,98,iq3xxs.data()},98,
                      q4_input_q,q4_input_scale,q4_sum16);
}
void test_kernels() {
    ThreadPool pool(4);
    std::vector<int> counts(101);
    for (int n=0;n<25;++n) pool.parallel_for(counts.size(),[&](size_t b,size_t e){ for (size_t i=b;i<e;++i) ++counts[i]; });
    for (int n:counts) require(n==25,"thread pool coverage");
    std::array<float,4> x{1,2,3,4},w{1,1,1,1},out{};
    rms_norm(x,w,0,out);for (size_t i=0;i<4;++i) close(out[i],x[i]/std::sqrt(7.5f));
    std::array<float,4> rotary{1,0,1,0}; rope(rotary,1,4,4,1,10000);
    close(rotary[0],std::cos(1.0f));close(rotary[1],std::sin(1.0f));close(rotary[2],std::cos(0.01f));close(rotary[3],std::sin(0.01f));
    std::array<float,3> probs{1000,1000,1000};softmax(probs);for (float v:probs) close(v,1.0f/3);
    // GQA: four query heads share two KV heads. At one position weights are exactly 1.
    std::array<float,8> q{1,0,0,1,1,0,0,1};
    std::array<float,4> keys{1,2,3,4},values{5,6,7,8};std::array<float,8> attn{};
    attention(q,keys,values,4,2,2,1,attn,pool);
    for (size_t h=0;h<4;++h) for (size_t j=0;j<2;++j) close(attn[h*2+j],values[(h/2)*2+j]);
    // Two positions with equal keys must average the two values.
    std::array<float,4> q2{1,0,0,1}; std::array<float,4> k2{1,0,1,0},v2{2,4,6,8},o2{};
    attention(q2,k2,v2,2,1,2,2,o2,pool);close(o2[0],4);close(o2[1],6);close(o2[2],4);close(o2[3],6);
    std::array<float,8> matrix{1,2,3,4,5,6,7,8};Tensor t{"matrix",{4,2},0,0,32,reinterpret_cast<const uint8_t*>(matrix.data())};
    std::array<float,2> mv{}; matvec(t,x,mv,pool);close(mv[0],30);close(mv[1],70);
    std::array<float,12> matrix2{2,0,1, 0,1,2, 1,1,1, 3,2,1};
    Tensor t2{"matrix2",{4,3},0,0,48,reinterpret_cast<const uint8_t*>(matrix2.data())};
    std::array<float,3> mv2{}, fused2{}; std::array<float,2> fused1{};
    matvec(t2,x,mv2,pool);
    std::array<MatVecOutput,2> fused_tasks{{{&t,fused1},{&t2,fused2}}};
    matvec_fused(fused_tasks,x,pool);
    for(size_t i=0;i<fused1.size();++i)close(fused1[i],mv[i]);
    for(size_t i=0;i<fused2.size();++i)close(fused2[i],mv2[i]);
}
void test_bad_file() {
    auto p=std::filesystem::temp_directory_path()/"ainfer-truncated-test.gguf";
    {std::ofstream f(p,std::ios::binary);f<<"GGUF";}
    bool threw=false;try {Gguf f(p);} catch (const std::exception&) {threw=true;}
    std::filesystem::remove(p);require(threw,"truncated GGUF must be rejected");
}
}
int main() {
    try { test_half();test_quant();test_kernels();test_bad_file();std::cout<<"All core tests passed\n";return 0; }
    catch (const std::exception& e) {std::cerr<<"FAILED: "<<e.what()<<'\n';return 1;}
}

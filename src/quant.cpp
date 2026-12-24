#include "ainfer/quant.h"
#include <bit>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdint>
#if defined(__AVX2__) || defined(__AVXVNNI__) || defined(__AVX512VNNI__)
#include <immintrin.h>
#endif
#include <stdexcept>
namespace ainfer {
namespace {
#include "iq3s_grid.inc"
#include "iq3xxs_grid.inc"
uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
static constexpr uint8_t kIq3SignBits[8] = {1, 2, 4, 8, 16, 32, 64, 128};
void q4(const uint8_t* p, float* y) {
    const float d = fp16_to_float(u16(p));
    const float m = fp16_to_float(u16(p + 2));
    const uint8_t* scales = p + 4;
    const uint8_t* qs = p + 16;
    for (int g = 0; g < 8; ++g) {
        // Eight 6-bit scales and eight 6-bit minima occupy twelve bytes.
        int scale, minimum;
        if (g < 4) { scale = scales[g] & 63; minimum = scales[g+4] & 63; }
        else {
            scale = (scales[g+4] & 15) | ((scales[g-4] >> 6) << 4);
            minimum = (scales[g+4] >> 4) | ((scales[g] >> 6) << 4);
        }
        const float a = d * float(scale), b = m * float(minimum);
        const auto* bytes = qs + (g / 2) * 32;
        const int shift = (g % 2) * 4;
        for (int j = 0; j < 32; ++j) y[g*32+j] = a * float((bytes[j] >> shift) & 15) - b;
    }
}
void q6(const uint8_t* p, float* y) {
    const float d = fp16_to_float(u16(p + 208));
    // Four groups of 32 values per half; signed scales change every 16 values.
    for (int half = 0; half < 2; ++half) {
        const uint8_t* low = p + half * 64;
        const uint8_t* high = p + 128 + half * 32;
        for (int g = 0; g < 4; ++g) {
            for (int j = 0; j < 32; ++j) {
                int low4 = (low[(g % 2)*32+j] >> ((g / 2)*4)) & 15;
                int high2 = (high[j] >> (g*2)) & 3;
                int q = (low4 | (high2 << 4)) - 32;
                int8_t scale; std::memcpy(&scale, p + 192 + half*8 + g*2 + j/16, 1);
                y[half*128+g*32+j] = d * float(scale) * float(q);
            }
        }
    }
}
inline int iq3_signed(uint8_t value, uint8_t sign_mask) {
    return (sign_mask & value) ? -1 : 1;
}

inline void decode_iq3s_group(const uint8_t* p, int group, int8_t* q) {
    const uint8_t* qs = p + 2;
    const uint8_t* qh = qs + 64;
    const uint8_t* signs = qh + 8;
    const uint8_t qh_byte = qh[group];
    const uint8_t* group_qs = qs + group * 8;
    const uint8_t* group_signs = signs + group * 4;
    for (int l = 0; l < 4; ++l) {
        const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[
            group_qs[2*l] | ((qh_byte << (8 - 2*l)) & 256)]);
        const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[
            group_qs[2*l+1] | ((qh_byte << (7 - 2*l)) & 256)]);
        const uint8_t sign=group_signs[l];
        for(int j=0;j<4;++j) {
            q[l*8+j]=int8_t(int(grid1[j])*iq3_signed(kIq3SignBits[j],sign));
            q[l*8+j+4]=int8_t(int(grid2[j])*iq3_signed(kIq3SignBits[j+4],sign));
        }
    }
}

#if defined(__AVX2__)
inline float dot_iq3s_group_avx2(const int8_t* q,const float* x) {
    __m256 acc=_mm256_setzero_ps();
    for(int i=0;i<4;++i) {
        const __m128i q8=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q+i*8));
        const __m256i q32=_mm256_cvtepi8_epi32(q8);
        const __m256 qf=_mm256_cvtepi32_ps(q32);
        const __m256 xv=_mm256_loadu_ps(x+i*8);
        acc=_mm256_add_ps(acc,_mm256_mul_ps(qf,xv));
    }
    const __m256 pairs=_mm256_hadd_ps(acc,acc);
    const __m256 quads=_mm256_hadd_ps(pairs,pairs);
    return _mm_cvtss_f32(_mm256_castps256_ps128(quads))+
        _mm_cvtss_f32(_mm256_extractf128_ps(quads,1));
}
#endif

#if defined(__AVX2__)
inline int32_t dot_iq3s_group_int8_avx2(const int8_t* q,const int8_t* x) {
    __m256i acc=_mm256_setzero_si256();
    for(int half=0;half<2;++half) {
        const __m128i q8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(q+half*16));
        const __m128i x8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(x+half*16));
        const __m256i q16=_mm256_cvtepi8_epi16(q8);
        const __m256i x16=_mm256_cvtepi8_epi16(x8);
        const __m256i prod=_mm256_mullo_epi16(q16,x16);
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(prod,_mm256_set1_epi16(1)));
    }
    const __m256i pairs=_mm256_hadd_epi32(acc,acc);
    const __m256i quads=_mm256_hadd_epi32(pairs,pairs);
    return _mm_cvtsi128_si32(_mm256_castsi256_si128(quads))+
        _mm_cvtsi128_si32(_mm256_extracti128_si256(quads,1));
}
#endif

// IQ3 blocks are laid out as eight 32-value groups.  Keep the lookup-table
// values in the integer domain and fuse decode with the dot product; materializing
// 256 floats per row is especially expensive for the low-bit MoE expert weights.
float dot_iq3s_block(const uint8_t* p, const float* x) {
    const float d=fp16_to_float(u16(p));
    const uint8_t* scales=p+106;
    float total=0.0f;
    for(int group=0;group<8;++group) {
        const float scale=float((group&1)?(1+2*(scales[group/2]>>4))
                                           :(1+2*(scales[group/2]&0x0f)));
#if defined(__AVX2__)
        int8_t q[32]; decode_iq3s_group(p,group,q);
        total += d*scale*dot_iq3s_group_avx2(q,x+size_t(group)*32);
#else
        int8_t q[32]; decode_iq3s_group(p,group,q);
        float sum=0.0f;
        for(int j=0;j<32;++j) sum+=float(q[j])*x[size_t(group)*32+size_t(j)];
        total += d*scale*sum;
#endif
    }
    return total;
}

float dot_iq3xxs_block(const uint8_t* p, const float* x) {
    const float d = fp16_to_float(u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* scales_and_signs = qs + 64;
    float total = 0.0f;
    for (int group = 0; group < 8; ++group) {
        uint32_t aux32;
        std::memcpy(&aux32, scales_and_signs + 4 * group, sizeof(aux32));
        const float coeff = d * float(0.5f + float(aux32 >> 28)) * 0.5f;
        const uint8_t* group_qs = qs + group * 8;
        float sum = 0.0f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sign = kSignsIq2xs[(aux32 >> (7 * l)) & 127];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[group_qs[2 * l + 0]]);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[group_qs[2 * l + 1]]);
            const size_t base = size_t(group) * 32 + size_t(l) * 8;
            for (int j = 0; j < 4; ++j) {
                sum += float(grid1[j] * iq3_signed(kIq3SignBits[j], sign)) * x[base + j];
                sum += float(grid2[j] * iq3_signed(kIq3SignBits[j + 4], sign)) * x[base + j + 4];
            }
        }
        total += coeff * sum;
    }
    return total;
}

int32_t dot_u8_i8_32(const uint8_t* a,const int8_t* b);
int32_t sum_i8_32(const int8_t* x);

float dot_iq3s_block_int8(const uint8_t* p, const int8_t* x, const float* xs) {
    const float d=fp16_to_float(u16(p));
    const uint8_t* scales=p+106;
    float total=0.0f;
    for(int group=0;group<8;++group) {
        int8_t q[32]; decode_iq3s_group(p,group,q);
#if defined(__AVXVNNI__)
        // VNNI is unsigned*signed. Bias the small signed IQ3 codes into u8
        // and remove the exact 128*x correction; this also handles x=-128.
        uint8_t qu[32];
        for(int j=0;j<32;++j) qu[j]=uint8_t(int(q[j])+128);
        const int32_t sumq=dot_u8_i8_32(qu,x+size_t(group)*32)-
            128*sum_i8_32(x+size_t(group)*32);
#elif defined(__AVX2__)
        const int32_t sumq=dot_iq3s_group_int8_avx2(q,x+size_t(group)*32);
#else
        int32_t sumq=0;
        for(int j=0;j<32;++j) sumq+=int32_t(q[j])*int32_t(x[size_t(group)*32+size_t(j)]);
#endif
        const float scale=float((group&1)?(1+2*(scales[group/2]>>4))
                                           :(1+2*(scales[group/2]&0x0f)));
        total += d*scale*xs[group]*float(sumq);
    }
    return total;
}

float dot_iq3xxs_block_int8(const uint8_t* p, const int8_t* x, const float* xs) {
    const float d = fp16_to_float(u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* scales_and_signs = qs + 64;
    float total = 0.0f;
    for (int group = 0; group < 8; ++group) {
        uint32_t aux32;
        std::memcpy(&aux32, scales_and_signs + 4 * group, sizeof(aux32));
        const float coeff = d * float(0.5f + float(aux32 >> 28)) * 0.5f * xs[group];
        const uint8_t* group_qs = qs + group * 8;
        int32_t sum = 0;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sign = kSignsIq2xs[(aux32 >> (7 * l)) & 127];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[group_qs[2 * l + 0]]);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[group_qs[2 * l + 1]]);
            const size_t base = size_t(group) * 32 + size_t(l) * 8;
            for (int j = 0; j < 4; ++j) {
                sum += grid1[j] * iq3_signed(kIq3SignBits[j], sign) * int32_t(x[base + j]);
                sum += grid2[j] * iq3_signed(kIq3SignBits[j + 4], sign) * int32_t(x[base + j + 4]);
            }
        }
        total += coeff * float(sum);
    }
    return total;
}
float dot(const float* a, const float* b, size_t n) {
    // Independent accumulators allow vectorization without fast-math.
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    size_t j = 0;
    for (; j + 3 < n; j += 4) {
        s0 += a[j] * b[j]; s1 += a[j+1] * b[j+1];
        s2 += a[j+2] * b[j+2]; s3 += a[j+3] * b[j+3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; j < n; ++j) sum += a[j] * b[j];
    return sum;
}
}
float fp16_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 31;
    uint32_t mantissa = h & 1023;
    uint32_t out;
    if (exponent == 0) {
        if (!mantissa) out = sign;
        else {
            int e = -14;
            while (!(mantissa & 1024)) { mantissa <<= 1; --e; }
            out = sign | (uint32_t(e + 127) << 23) | ((mantissa & 1023) << 13);
        }
    } else if (exponent == 31) out = sign | 0x7f800000u | (mantissa << 13);
    else out = sign | ((exponent + 112) << 23) | (mantissa << 13);
    return std::bit_cast<float>(out);
}
static int qk_scale(const uint8_t* scales, int g) {
    if (g < 4) return scales[g] & 63;
    return (scales[g+4] & 15) | ((scales[g-4] >> 6) << 4);
}
static int qk_min(const uint8_t* scales, int g) {
    if (g < 4) return scales[g+4] & 63;
    return (scales[g+4] >> 4) | ((scales[g] >> 6) << 4);
}
static void iq4_xs(const uint8_t* p, float* y) {
    static constexpr int8_t kvalues[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const float d = fp16_to_float(u16(p));
    const uint16_t sh = u16(p + 2);
    const auto* sl = p + 4;
    const auto* qs = p + 8;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((sl[ib / 2] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float scale = d * float(ls - 32);
        const auto* q = qs + ib * 16;
        for (int j = 0; j < 16; ++j) {
            y[ib * 32 + j] = scale * float(kvalues[q[j] & 15]);
            y[ib * 32 + j + 16] = scale * float(kvalues[q[j] >> 4]);
        }
    }
}

static void q5(const uint8_t* p, float* y) {
    const float d = fp16_to_float(u16(p));
    const float dm = fp16_to_float(u16(p + 2));
    const auto* scales = p + 4;
    const auto* qh = p + 16;
    const auto* ql = p + 48;
    unsigned u1 = 1, u2 = 2;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        const float d1 = d * float(qk_scale(scales, is));
        const float m1 = dm * float(qk_min(scales, is));
        const float d2 = d * float(qk_scale(scales, is + 1));
        const float m2 = dm * float(qk_min(scales, is + 1));
        for (int l = 0; l < 32; ++l) y[j + l] = d1 * float((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * float((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        ql += 32; ++is; u1 <<= 2; u2 <<= 2;
    }
}


static void q8_0(const uint8_t* p, float* out) {
    const float d = fp16_to_float(u16(p));
    const auto* qs = reinterpret_cast<const int8_t*>(p + 2);
    for (size_t i = 0; i < 32; ++i) out[i] = d * float(qs[i]);
}

static void iq3_xxs(const uint8_t* p, float* y) {
    const float d = fp16_to_float(u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* scales_and_signs = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
        const float db = d * float(0.5f + float(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = kSignsIq2xs[(aux32 >> (7 * l)) & 127];
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[qs[2*l+0]]);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3xxsGrid[qs[2*l+1]]);
            for (int j = 0; j < 4; ++j) {
                y[j+0] = db * float(grid1[j]) * (signs & (1u << (j+0)) ? -1.0f : 1.0f);
                y[j+4] = db * float(grid2[j]) * (signs & (1u << (j+4)) ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
    }
}

static void iq3_s(const uint8_t* p, float* y) {
    const float d = fp16_to_float(u16(p));
    const uint8_t* qs = p + 2;
    const uint8_t* qh = qs + 64;
    const uint8_t* signs = qh + 8;
    const uint8_t* scales = signs + 32;

    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * float(1 + 2 * (scales[ib32 / 2] & 0x0f));
        const float db2 = d * float(1 + 2 * (scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)]);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)]);
            for (int j = 0; j < 4; ++j) {
                y[j+0] = db1 * float(grid1[j])   * (signs[l] & kIq3SignBits[j+0] ? -1.0f : 1.0f);
                y[j+4] = db1 * float(grid2[j])   * (signs[l] & kIq3SignBits[j+4] ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const auto* grid1 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)]);
            const auto* grid2 = reinterpret_cast<const uint8_t*>(&kIq3sGrid[qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)]);
            for (int j = 0; j < 4; ++j) {
                y[j+0] = db2 * float(grid1[j])   * (signs[l] & kIq3SignBits[j+0] ? -1.0f : 1.0f);
                y[j+4] = db2 * float(grid2[j])   * (signs[l] & kIq3SignBits[j+4] ? -1.0f : 1.0f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

void dequantize_block(uint32_t type, const uint8_t* p, float* out) {
    if (type == 8) q8_0(p, out);
    else if (type == 13) q5(p, out);
    else if (type == 23) iq4_xs(p, out);
    else if (type == 21) iq3_s(p, out);
    else if (type == 18) iq3_xxs(p, out);
    else if (type == 12) q4(p, out);
    else if (type == 14) q6(p, out);
    else throw std::runtime_error("dequantize_block expects Q8_0, Q5_K, IQ3_XXS, IQ3_S, IQ4_XS, Q4_K or Q6_K");
}
void dequantize_row(const Tensor& t, size_t row, float* out) {
    const size_t n = size_t(t.shape.at(0));
    if (row >= t.elements() / n) throw std::out_of_range("tensor row");
    auto p = t.data + row * t.row_bytes();
    if (t.type == 0) { std::memcpy(out, p, n * 4); return; }
    if (t.type == 1) { for (size_t j = 0; j < n; ++j) out[j] = fp16_to_float(u16(p + j*2)); return; }
    if (t.type == 30) { for (size_t j = 0; j < n; ++j) { uint16_t hi=u16(p+j*2); uint32_t bits=uint32_t(hi)<<16; std::memcpy(out+j,&bits,4); } return; }
    const size_t step = type_bytes(t.type);
    const size_t block_size = type_block_size(t.type);
    for (size_t j = 0; j < n; j += block_size, p += step) dequantize_block(t.type, p, out + j);
}
float dot_row(const Tensor& t, size_t row, const float* x) {
    const size_t n = size_t(t.shape[0]);
    const uint8_t* p = t.data + row * t.row_bytes();
    if (t.type == 0) return dot(reinterpret_cast<const float*>(p), x, n);
    if (t.type == 1) {
        float sum = 0;
        for (size_t j = 0; j < n; ++j) sum += fp16_to_float(u16(p+j*2)) * x[j];
        return sum;
    }
    if (t.type == 30) { float sum=0; for(size_t j=0;j<n;++j){ uint32_t bits=uint32_t(u16(p+j*2))<<16; float v; std::memcpy(&v,&bits,4); sum+=v*x[j]; } return sum; }
    if (t.type == 21 || t.type == 18) {
        float sum = 0.0f;
        const size_t step = type_bytes(t.type);
        for (size_t j = 0; j < n; j += 256, p += step)
            sum += (t.type == 21 ? dot_iq3s_block(p, x + j) : dot_iq3xxs_block(p, x + j));
        return sum;
    }
    float sum = 0; alignas(64) float block[256];
    const size_t step = type_bytes(t.type);
    const size_t block_size = type_block_size(t.type);
    for (size_t j = 0; j < n; j += block_size, p += step) {
        dequantize_block(t.type, p, block);
        sum += dot(block, x+j, block_size);
    }
    return sum;
}

namespace {
#if defined(__AVX2__)
inline int32_t reduce_i32x8(__m256i v) {
    // Keep the horizontal reduction in registers. The old implementation
    // stored all eight lanes to a stack buffer before summing them.
    const auto pair_sums = _mm256_hadd_epi32(v, v);
    const auto quad_sums = _mm256_hadd_epi32(pair_sums, pair_sums);
    return _mm_cvtsi128_si32(_mm256_castsi256_si128(quad_sums)) +
           _mm_cvtsi128_si32(_mm256_extracti128_si256(quad_sums, 1));
}
inline int32_t reduce_i32x4(__m128i v) {
    const auto pair_sums = _mm_hadd_epi32(v, v);
    const auto quad_sum = _mm_hadd_epi32(pair_sums, pair_sums);
    return _mm_cvtsi128_si32(quad_sum);
}
inline int32_t dot_u8_i8_32_vec(__m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return reduce_i32x8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), a, b));
#else
    // Q4_K/Q6_K unpack to unsigned values in [0, 63] and activations are
    // signed int8.  The maximum pair sum is 2*63*128=16128, so maddubs cannot
    // saturate its int16 intermediate. This replaces two widen/multiply paths
    // with one packed unsigned*signed pairwise multiply-add.
    const auto pairs = _mm256_maddubs_epi16(a, b);
    return reduce_i32x8(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}
inline int32_t dot_u8_i8_32(const uint8_t* a, const int8_t* b) {
    return dot_u8_i8_32_vec(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
}
inline int32_t dot_u8_i8_16_vec(__m128i a, __m128i b) {
#if defined(__AVXVNNI__)
    return reduce_i32x4(_mm_dpbusd_epi32(_mm_setzero_si128(), a, b));
#else
    // Same safe range as the 32-byte variant above; use the 128-bit form for
    // Q6_K's 16-value scale groups.
    const auto pairs = _mm_maddubs_epi16(a, b);
    return reduce_i32x4(_mm_madd_epi16(pairs, _mm_set1_epi16(1)));
#endif
}
#else
int32_t dot_u8_i8_32(const uint8_t* a, const int8_t* b) {
    int32_t total=0;for(int i=0;i<32;++i)total+=int32_t(a[i])*int32_t(b[i]);return total;
}
#endif
int32_t sum_i8_32(const int8_t* x) {int32_t s=0;for(int i=0;i<32;++i)s+=x[i];return s;}
int32_t sum_i8_16(const int8_t* x) {int32_t s=0;for(int i=0;i<16;++i)s+=x[i];return s;}
}
float dot_row_int8_generic(const Tensor& t, size_t row, const int8_t* xq, const float* xs) {
    const size_t n=size_t(t.shape.at(0));
    if(row>=t.elements()/n) throw std::out_of_range("tensor row");
    const uint8_t* p=t.data+row*t.row_bytes();
    float total=0.0f;
    if(t.type==0) {
        const auto* w=reinterpret_cast<const float*>(p);
        for(size_t j=0;j<n;++j) total += w[j]*float(xq[j])*xs[j/32];
        return total;
    }
    if(t.type==1) {
        for(size_t j=0;j<n;++j) total += fp16_to_float(u16(p+j*2))*float(xq[j])*xs[j/32];
        return total;
    }
    if(t.type==30) {
        for(size_t j=0;j<n;++j) { uint32_t bits=uint32_t(u16(p+j*2))<<16; float w; std::memcpy(&w,&bits,4); total += w*float(xq[j])*xs[j/32]; }
        return total;
    }
    if (t.type == 21 || t.type == 18) {
        const size_t step = type_bytes(t.type);
        for (size_t j = 0; j < n; j += 256, p += step) {
            const float* block_scales = xs + j / 32;
            total += (t.type == 21 ? dot_iq3s_block_int8(p, xq + j, block_scales)
                                   : dot_iq3xxs_block_int8(p, xq + j, block_scales));
        }
        return total;
    }
    const size_t block_size=type_block_size(t.type), step=type_bytes(t.type);
    alignas(64) float block[256];
    for(size_t j=0;j<n;j+=block_size,p+=step) {
        dequantize_block(t.type,p,block);
        for(size_t k=0;k<block_size;++k) total += block[k]*float(xq[j+k])*xs[(j+k)/32];
    }
    return total;
}

#if defined(__AVXVNNI__)
namespace {
float dot_row_int8_vnni(const Tensor& t,size_t row,const int8_t* xq,const float* xs,const int32_t* sum16) {
    if(t.type!=12 && t.type!=14) return dot_row_int8_generic(t,row,xq,xs);
    const size_t n=size_t(t.shape.at(0));
    if(row>=t.elements()/n)throw std::out_of_range("tensor row");
    if(t.type!=12 && t.type!=14)throw std::invalid_argument("dot_row_int8 expects Q4_K or Q6_K");
    const size_t blocks=n/256;
    const uint8_t* p=t.data+row*t.row_bytes();
    __m256 q4_acc=_mm256_setzero_ps();
    __m128 q6_acc=_mm_setzero_ps();
    float correction=0.0f;
    for(size_t block=0;block<blocks;++block,p+=type_bytes(t.type)) {
        const int8_t* xb=xq+block*256;
        const float* sb=xs+block*8;
        if(t.type==12) {
            const float d=fp16_to_float(u16(p));
            const float m=fp16_to_float(u16(p+2));
            const uint8_t* sc=p+4;
            const uint8_t* qs=p+16;
for(int g=0;g<8;++g) {
                int scale,minimum;
                if(g<4){scale=sc[g]&63;minimum=sc[g+4]&63;}
                else{scale=(sc[g+4]&15)|((sc[g-4]>>6)<<4);minimum=(sc[g+4]>>4)|((sc[g]>>6)<<4);}
                const uint8_t* packed=qs+(g/2)*32;
                const auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
                const auto mask=_mm256_set1_epi8(0x0f);
                const auto lo=_mm256_and_si256(bytes,mask);
                const auto hi=_mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(bytes,_mm256_set1_epi16(static_cast<int16_t>(0xF0F0))),4),mask);
                const auto wq=(g%2)==0?lo:hi;
                const size_t sum_index=block*16+size_t(g)*2;
                const int32_t sumx=sum16?sum16[sum_index]+sum16[sum_index+1]:sum_i8_32(xb+g*32);
                const auto partial=_mm256_dpbusd_epi32(_mm256_setzero_si256(),wq,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb+g*32)));
                const float coeff=d*float(scale)*sb[g];
                q4_acc=_mm256_add_ps(q4_acc,_mm256_mul_ps(_mm256_cvtepi32_ps(partial),_mm256_set1_ps(coeff)));
                correction-=m*float(minimum)*float(sumx)*sb[g];
            }
        } else {
            const float d=fp16_to_float(u16(p+208));
            for(int half=0;half<2;++half)for(int g=0;g<4;++g) {
                int8_t sc0,sc1;
                std::memcpy(&sc0,p+192+half*8+g*2,1);
                std::memcpy(&sc1,p+193+half*8+g*2,1);
                for(int half16=0;half16<2;++half16) {
                    const uint8_t* low=p+half*64;
                    const uint8_t* high=p+128+half*32;
                    const int start=half*128+g*32+half16*16;
                    const int8_t scale=half16?sc1:sc0;
                    const int8_t* x16=xb+start;
                    const auto lowv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+(g%2)*32+half16*16));
                    const auto highv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+half16*16));
                    const int low_shift=(g/2)*4;
                    const auto low4=low_shift==0
                        ? _mm_and_si128(lowv,_mm_set1_epi8(0x0f))
                        : _mm_and_si128(_mm_srli_epi16(_mm_and_si128(lowv,_mm_set1_epi16(static_cast<int16_t>(0xF0F0))),4),_mm_set1_epi8(0x0f));
                    const int high_shift=g*2;
                    const int high_mask=0x0303<<high_shift;
                    const auto high2=_mm_and_si128(
                        _mm_srli_epi16(_mm_and_si128(highv,_mm_set1_epi16(static_cast<int16_t>(high_mask))),high_shift),
                        _mm_set1_epi8(0x03));
                    const auto high_nibble=_mm_and_si128(_mm_slli_epi16(high2,4),_mm_set1_epi16(static_cast<int16_t>(0xF0FF)));
                    const auto wq=_mm_or_si128(low4,high_nibble);
                    const size_t sum_index=block*16+size_t(start)/16;
                    const int32_t sumx=sum16?sum16[sum_index]:sum_i8_16(x16);
                    const auto partial=_mm_dpbusd_epi32(_mm_setzero_si128(),wq,
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(x16)));
                    const float coeff=d*float(scale)*sb[start/32];
                    q6_acc=_mm_add_ps(q6_acc,_mm_mul_ps(_mm_cvtepi32_ps(partial),_mm_set1_ps(coeff)));
                    correction-=32.0f*float(sumx)*coeff;
                }
            }
        }
    }
    const __m256 q4_pairs=_mm256_hadd_ps(q4_acc,q4_acc);
    const __m256 q4_quads=_mm256_hadd_ps(q4_pairs,q4_pairs);
    const float q4_sum=_mm_cvtss_f32(_mm256_castps256_ps128(q4_quads))+
        _mm_cvtss_f32(_mm256_extractf128_ps(q4_quads,1));
    const __m128 q6_pairs=_mm_hadd_ps(q6_acc,q6_acc);
    const __m128 q6_quads=_mm_hadd_ps(q6_pairs,q6_pairs);
    return q4_sum+_mm_cvtss_f32(q6_quads)+correction;
}
}
#endif
float dot_row_int8(const Tensor& t,size_t row,const int8_t* xq,const float* xs,const int32_t* sum16) {
#if defined(__AVXVNNI__)
    return dot_row_int8_vnni(t,row,xq,xs,sum16);
#else
    const size_t n=size_t(t.shape.at(0));if(row>=t.elements()/n)throw std::out_of_range("tensor row");
    if(t.type!=12 && t.type!=14) return dot_row_int8_generic(t,row,xq,xs);
    const size_t blocks=n/256; const uint8_t* p=t.data+row*t.row_bytes();
    // Two independent accumulators shorten the floating-point dependency chain.
    float total0=0.0f, total1=0.0f;
    for(size_t block=0;block<blocks;++block,p+=type_bytes(t.type)) {
        const int8_t* xb=xq+block*256; const float* sb=xs+block*8;
        if(t.type==12) {
            float d=fp16_to_float(u16(p)),m=fp16_to_float(u16(p+2));const uint8_t* sc=p+4;const uint8_t* qs=p+16;
            for(int g=0;g<8;++g) {
                int scale,minimum;if(g<4){scale=sc[g]&63;minimum=sc[g+4]&63;}else{scale=(sc[g+4]&15)|((sc[g-4]>>6)<<4);minimum=(sc[g+4]>>4)|((sc[g]>>6)<<4);}
                const uint8_t* packed=qs+(g/2)*32;
                const int8_t* xg=xb+g*32;
                int32_t dot;
                const size_t sum_index = block*16 + size_t(g)*2;
                const int32_t sumx = sum16 ? sum16[sum_index] + sum16[sum_index+1] : sum_i8_32(xg);
#if defined(__AVX2__)
                const auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
                const auto mask=_mm256_set1_epi8(0x0f);
                const auto lo=_mm256_and_si256(bytes,mask);
                const auto hi=_mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(bytes,_mm256_set1_epi16(static_cast<int16_t>(0xF0F0))),4),mask);
                dot = dot_u8_i8_32_vec((g%2)==0 ? lo : hi,
                                       _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg)));
#else
                uint8_t unpacked[32];int shift=(g%2)*4;
                for(int j=0;j<32;++j)unpacked[j]=(packed[j]>>shift)&15;
                dot=dot_u8_i8_32(unpacked,xg);
#endif
                // The integer dot is already reduced to int32. Keeping the
                // scale correction in float avoids an INT32 -> double conversion
                // and a scalar double dependency chain for every quant block.
                const float term=(d*float(scale)*float(dot) -
                                  m*float(minimum)*float(sumx))*sb[g];
                if(g & 1) total1 += term; else total0 += term;
            }
        } else {
            float d=fp16_to_float(u16(p+208));
            for(int half=0;half<2;++half)for(int g=0;g<4;++g) {
                int8_t sc0,sc1;std::memcpy(&sc0,p+192+half*8+g*2,1);std::memcpy(&sc1,p+193+half*8+g*2,1);
                for(int half16=0;half16<2;++half16) {
                    const uint8_t* low=p+half*64;const uint8_t* high=p+128+half*32;
                    int start=half*128+g*32+half16*16;int8_t scale=half16?sc1:sc0;
                    const int8_t* x16=xb+start;
                    int32_t dot;
#if defined(__AVX2__)
                    // Extract both bit fields within each byte. Pre-masking before word
                    // shifts prevents AVX2's 16-bit shifts from leaking between bytes.
                    const auto lowv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+(g%2)*32+half16*16));
                    const auto highv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+half16*16));
                    const int low_shift=(g/2)*4;
                    const auto low4=low_shift==0
                        ? _mm_and_si128(lowv,_mm_set1_epi8(0x0f))
                        : _mm_and_si128(_mm_srli_epi16(_mm_and_si128(lowv,_mm_set1_epi16(static_cast<int16_t>(0xF0F0))),4),_mm_set1_epi8(0x0f));
                    const int high_shift=g*2;
                    const int high_mask=0x0303 << high_shift;
                    const auto high2=_mm_and_si128(
                        _mm_srli_epi16(_mm_and_si128(highv,_mm_set1_epi16(static_cast<int16_t>(high_mask))),high_shift),
                        _mm_set1_epi8(0x03));
                    const auto high_nibble=_mm_and_si128(_mm_slli_epi16(high2,4),_mm_set1_epi16(static_cast<int16_t>(0xF0FF)));
                    const auto q=_mm_or_si128(low4,high_nibble);
                    dot=dot_u8_i8_16_vec(q,_mm_loadu_si128(reinterpret_cast<const __m128i*>(x16)));
#else
                    for(int j=0;j<16;++j) {
                        int idx=half16*16+j;
                        int lo=(low[(g%2)*32+idx]>>low_shift)&15;
                        int hi=(high[idx]>>(g*2))&3;
                        dot+=int32_t(lo|(hi<<4))*int32_t(x16[j]);
                    }
#endif
                    const size_t sum_index = block*16 + size_t(start)/16;
                    const int32_t sumx = sum16 ? sum16[sum_index] : sum_i8_16(x16);
                    const float term=d*float(scale)*(float(dot)-32.0f*float(sumx))*sb[start/32];
                    if(half16 & 1) total1 += term; else total0 += term;
                }
            }
        }
    }
    return total0 + total1;
#endif
}

void dot_row_int8_batch(const Tensor& t, size_t row, size_t batch,
                       size_t input_width, const int8_t* xq,
                       const float* xs, const int32_t* sum16, float* output) {
    constexpr size_t max_batch=16;
    if(!batch || batch>max_batch) throw std::invalid_argument("INT8 batch tile must be 1..16");
    if(t.shape.size()!=2 || size_t(t.shape[0])!=input_width || input_width%256 ||
       (t.type!=12 && t.type!=14)) throw std::invalid_argument("batched INT8 dot shape mismatch");
    const size_t rows=t.elements()/input_width;
    if(row>=rows) throw std::out_of_range("tensor row");
    const size_t scale_stride=input_width/32, sum_stride=input_width/16;
    const size_t row_bytes=t.row_bytes(), blocks=input_width/256;
    const uint8_t* weight=t.data+row*row_bytes;
    float total0[max_batch]{},total1[max_batch]{};
    for(size_t block=0;block<blocks;++block) {
        const uint8_t* p=weight+block*type_bytes(t.type);
        if(t.type==12) {
            const float d=fp16_to_float(u16(p)),m=fp16_to_float(u16(p+2));
            const uint8_t* sc=p+4; const uint8_t* qs=p+16;
            for(int g=0;g<8;++g) {
                int scale,minimum;
                if(g<4){scale=sc[g]&63;minimum=sc[g+4]&63;}
                else{scale=(sc[g+4]&15)|((sc[g-4]>>6)<<4);minimum=(sc[g+4]>>4)|((sc[g]>>6)<<4);}
                const uint8_t* packed=qs+(g/2)*32;
#if defined(__AVX2__)
                const auto bytes=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
                const auto mask=_mm256_set1_epi8(0x0f);
                const auto lo=_mm256_and_si256(bytes,mask);
                const auto hi=_mm256_and_si256(_mm256_srli_epi16(_mm256_and_si256(bytes,_mm256_set1_epi16(static_cast<int16_t>(0xF0F0))),4),mask);
                const auto wq=(g%2)==0?lo:hi;
#else
                uint8_t wq[32]; const int shift=(g%2)*4;
                for(int j=0;j<32;++j)wq[j]=(packed[j]>>shift)&15;
#endif
                for(size_t b=0;b<batch;++b) {
                    const int8_t* xb=xq+b*input_width+block*256+g*32;
                    const float sb=xs[b*scale_stride+block*8+size_t(g)];
                    const size_t si=b*sum_stride+block*16+size_t(g)*2;
                    const int32_t sumx=sum16?sum16[si]+sum16[si+1]:sum_i8_32(xb);
                    int32_t dot=0;
#if defined(__AVX2__)
                    dot=dot_u8_i8_32_vec(wq,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb)));
#else
                    dot=dot_u8_i8_32(wq,xb);
#endif
                    const float term=(d*float(scale)*float(dot)-m*float(minimum)*float(sumx))*sb;
                    if(g&1)total1[b]+=term;else total0[b]+=term;
                }
            }
        } else {
            const float d=fp16_to_float(u16(p+208));
            for(int half=0;half<2;++half)for(int g=0;g<4;++g)for(int half16=0;half16<2;++half16) {
                int8_t sc0,sc1;
                std::memcpy(&sc0,p+192+half*8+g*2,1); std::memcpy(&sc1,p+193+half*8+g*2,1);
                const int8_t scale=half16?sc1:sc0;
                const uint8_t* low=p+half*64; const uint8_t* high=p+128+half*32;
                const int start=half*128+g*32+half16*16;
#if defined(__AVX2__)
                const auto lowv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low+(g%2)*32+half16*16));
                const auto highv=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high+half16*16));
                const int low_shift=(g/2)*4;
                const auto low4=low_shift==0?_mm_and_si128(lowv,_mm_set1_epi8(0x0f)):
                    _mm_and_si128(_mm_srli_epi16(_mm_and_si128(lowv,_mm_set1_epi16(static_cast<int16_t>(0xF0F0))),4),_mm_set1_epi8(0x0f));
                const int high_shift=g*2,high_mask=0x0303<<high_shift;
                const auto high2=_mm_and_si128(_mm_srli_epi16(_mm_and_si128(highv,_mm_set1_epi16(static_cast<int16_t>(high_mask))),high_shift),_mm_set1_epi8(0x03));
                const auto wq=_mm_or_si128(low4,_mm_and_si128(_mm_slli_epi16(high2,4),_mm_set1_epi16(static_cast<int16_t>(0xF0FF))));
#else
                uint8_t wq[16]; const int low_shift=(g/2)*4;
                for(int j=0;j<16;++j){const int idx=half16*16+j;const int lo=(low[(g%2)*32+idx]>>low_shift)&15;const int hi=(high[idx]>>(g*2))&3;wq[j]=uint8_t(lo|(hi<<4));}
#endif
                for(size_t b=0;b<batch;++b) {
                    const int8_t* xb=xq+b*input_width+block*256+start;
                    const float sb=xs[b*scale_stride+block*8+size_t(start)/32];
                    const size_t si=b*sum_stride+block*16+size_t(start)/16;
                    const int32_t sumx=sum16?sum16[si]:sum_i8_16(xb);
                    int32_t dot=0;
#if defined(__AVX2__)
                    dot=dot_u8_i8_16_vec(wq,_mm_loadu_si128(reinterpret_cast<const __m128i*>(xb)));
#else
                    for(int j=0;j<16;++j)dot+=int32_t(wq[j])*int32_t(xb[j]);
#endif
                    const float term=d*float(scale)*(float(dot)-32.0f*float(sumx))*sb;
                    if(half16&1)total1[b]+=term;else total0[b]+=term;
                }
            }
        }
    }
    for(size_t b=0;b<batch;++b)output[b]=total0[b]+total1[b];
}} // namespace ainfer

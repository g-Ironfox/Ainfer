#include "ainfer/quant.h"
#include <bit>
#include <cstring>
#include <stdexcept>
namespace ainfer {
namespace {
uint16_t u16(const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; }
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
void dequantize_block(uint32_t type, const uint8_t* p, float* out) {
    if (type == 12) q4(p, out);
    else if (type == 14) q6(p, out);
    else throw std::runtime_error("dequantize_block expects Q4_K or Q6_K");
}
void dequantize_row(const Tensor& t, size_t row, float* out) {
    const size_t n = size_t(t.shape.at(0));
    if (row >= t.elements() / n) throw std::out_of_range("tensor row");
    auto p = t.data + row * t.row_bytes();
    if (t.type == 0) { std::memcpy(out, p, n * 4); return; }
    if (t.type == 1) { for (size_t j = 0; j < n; ++j) out[j] = fp16_to_float(u16(p + j*2)); return; }
    const size_t step = type_bytes(t.type);
    for (size_t j = 0; j < n; j += 256, p += step) dequantize_block(t.type, p, out + j);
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
    float sum = 0; alignas(64) float block[256];
    const size_t step = type_bytes(t.type);
    for (size_t j = 0; j < n; j += 256, p += step) {
        dequantize_block(t.type, p, block);
        sum += dot(block, x+j, 256);
    }
    return sum;
}
} // namespace ainfer

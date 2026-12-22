#pragma once
#include "ainfer/gguf.h"
namespace ainfer {
float fp16_to_float(uint16_t bits);
void dequantize_block(uint32_t type, const uint8_t* block, float* output);
void dequantize_row(const Tensor& tensor, size_t row, float* output);
float dot_row(const Tensor& tensor, size_t row, const float* input);
float dot_row_int8(const Tensor& tensor, size_t row, const int8_t* input_q, const float* input_scale,
                  const int32_t* input_sum16 = nullptr);
void dot_row_int8_batch(const Tensor& tensor, size_t row, size_t batch,
                       size_t input_width, const int8_t* input_q,
                       const float* input_scale, const int32_t* input_sum16,
                       float* output);
}

# Architecture notes

## Tensor layout

GGUF dimensions are stored with the contiguous dimension first. A weight `[in, out]` is read as `out` contiguous rows of `in` values. `matvec` computes one output row at a time. This makes the Q/K/V and MLP projections explicit and provides a convenient breakpoint for comparing one row against a reference implementation.

## Quantization

The model uses Q4_K and Q6_K. `quant.cpp` mirrors the GGML K-quant block layout without importing GGML. Each 256-value block is decoded only when its output row is used. `dot_row` decodes one block into an aligned 256-float scratch buffer and accumulates the dot product.

## Nanbeige logical layers

The file stores 22 physical layers and `nanbeige.num_loops=2`. The model executes:

```text
embedding
for loop in [0, 1]:
    for physical_layer in [0, ..., 21]:
        a = RMSNorm(x, attn_norm)
        q, k, v = W_q(a), W_k(a), W_v(a)
        q, k = RoPE(q, position), RoPE(k, position)
        x = x + W_o(GQA(q, k, v, KV_cache[loop, layer]))
        f = RMSNorm(x, ffn_norm)
        x = x + down(SiLU(gate(f)) * up(f))
    if this is not the last loop:
        x = RMSNorm(x, output_norm)
x = RMSNorm(x, output_norm)
logits = output(x)
```

Every logical layer has an independent K/V cache. Q has 48 heads, K/V have 8 heads, and each KV head is repeated for six query heads. RoPE is applied to Q and K before writing the current token to the cache. `position_` is the absolute position in the current sequence.

## Output and memory

Weights remain in a read-only mapped file. F32 norm vectors are copied into ordinary vectors because they are used on every token. Activations are FP32. The KV cache is FP32 and its size is:

```text
physical_layers * loops * context * kv_heads * head_dim * 2 * sizeof(float)
```

At context 512 this is about 176 MiB for this model.

## Next performance steps

1. Keep the dense reference and capture a real model golden prompt before optimization.
2. Add AVX2/FMA kernels for Q4_K/Q6_K dot products, with scalar fallback.
3. Make prefill a sequence batch so attention and projections operate on all prompt tokens together.
4. Reuse scratch buffers inside attention to reduce per-head allocations.
5. Add a Vulkan backend only after the CPU path remains numerically checked.

## Format references

These sources were consulted for interoperability only. They are not build or runtime dependencies. The local GGUF metadata remains authoritative for model dimensions, epsilon and RoPE base (in particular, this file uses a different RoPE base from the older upstream 4.2 model).

- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/nanbeige.cpp
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-quants.c
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-vocab.cpp
- https://raw.githubusercontent.com/ggml-org/llama.cpp/master/conversion/nanbeige.py
- https://huggingface.co/Nanbeige/Nanbeige4.2-3B/raw/main/modeling_nanbeige.py

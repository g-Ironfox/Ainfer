# Qwen3.5 DeltaNet / Full Attention 对齐记录

- **记录日期**：2026-12-23
- **模型**：`Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-heretic.Q4_K_M.gguf`
- **GGUF 架构标识**：`qwen35`
- **实现位置**：`src/qwen35_pipeline.cpp`
- **执行管线**：`Qwen35Pipeline`
- **状态**：关键公式和 GGUF 张量约定已完成第一轮对齐；尚未完成与外部引擎的逐层数值误差报告。

## 1. 目标

Qwen3.5 不是普通的纯 Transformer。它由两种 block 交替组成：

1. **DeltaNet / linear-attention block**
   - 使用 causal convolution。
   - 使用 recurrent state 保存历史信息。
   - 不使用标准 full-attention KV cache。
2. **Full-attention block**
   - 使用 Q/K/V attention。
   - 使用 GQA。
   - 使用 full-attention KV cache。

因此 Ainfer 为 Qwen3.5 单独实现了 `Qwen35Pipeline`，没有把 DeltaNet 逻辑塞入 Nanbeige 的 `forward()`。

整体调用链为：

```text
main
  -> create_pipeline()
     -> detect_pipeline_family()
        -> Qwen35Pipeline
           -> forward(token)
              -> DeltaNet block / full-attention block
              -> FFN
              -> output norm + logits
```

GGUF 解析、量化矩阵乘、线程池、profile 和 tokenizer 仍然由公共基础设施提供。

## 2. 当前模型配置

从 GGUF metadata 和 tensor shape 读取到的主要配置：

| 项目 | 数值 |
|---|---:|
| hidden size | 2560 |
| block 数量 | 32 |
| full-attention heads | 16 |
| full-attention KV heads | 4 |
| attention head dimension | 256 |
| FFN intermediate size | 9216 |
| 训练 context | 262144 |
| full-attention interval | 4 |
| DeltaNet conv kernel | 4 |
| DeltaNet state size | 128 |
| DeltaNet key/group heads | 16 |
| DeltaNet inner size | 4096 |
| DeltaNet value heads | 32 |

DeltaNet block 的主要 tensor：

```text
blk.N.attn_qkv.weight       [2560, 8192]
blk.N.attn_gate.weight      [2560, 4096]
blk.N.ssm_alpha.weight      [2560, 32]
blk.N.ssm_beta.weight       [2560, 32]
blk.N.ssm_conv1d.weight     [4, 8192]       F32
blk.N.ssm_dt.bias           [32]            F32
blk.N.ssm_a                 [32]            F32
blk.N.ssm_norm.weight       [128]           F32
blk.N.ssm_out.weight        [4096, 2560]
```

其中：

```text
key_width   = group_count * state_size = 16 * 128 = 2048
value_heads = inner_size / state_size   = 4096 / 128 = 32
qkv_width   = 2 * key_width + inner_size = 8192
```

## 3. DeltaNet block 执行顺序

当前实现的单 token DeltaNet 路径如下：

```text
x
  -> RMSNorm(attn_norm)
  -> qkv projection
  -> gate projection
  -> alpha projection
  -> beta projection
  -> causal conv1d
  -> SiLU
  -> split q / k / v
  -> per-head L2 normalization(q, k)
  -> q scaling
  -> recurrent state update
  -> RMSNorm(ssm output)
  -> multiply SiLU(gate)
  -> ssm_out projection
  -> residual add
  -> post-attention RMSNorm
  -> SwiGLU FFN
  -> residual add
```

### 3.1 Causal convolution

`ssm_conv1d.weight` 的 GGUF shape 是：

```text
[kernel, channels] = [4, 8192]
```

GGUF 的第一个维度是连续维，因此每个 channel 对应连续的 4 个 tap。Ainfer 保存每个 channel 的 `kernel - 1` 个历史值：

```text
conv_history[channel][0 .. kernel-2]
```

每个 token 的计算为：

```text
conv_value[channel] =
    sum(history[channel][tap] * weight[channel][tap])
    + current_qkv[channel] * weight[channel][kernel-1]

activated[channel] = SiLU(conv_value[channel])
```

计算完成后，history 左移并写入当前 `qkv`。

### 3.2 Q/K normalization 和 scaling

对每个 128 维 key head 分别做 L2 normalization：

```text
q = q / sqrt(sum(q_i^2) + eps)
k = k / sqrt(sum(k_i^2) + eps)
```

然后对 Q 乘 attention scale：

```text
q *= 1 / sqrt(state_size)
```

当前模型中 `state_size = 128`。

### 3.3 Alpha、beta、decay

每个 value head 有一个 alpha、beta、dt bias 和 `ssm_a`：

```text
alpha_h = Linear_alpha(x)[h]
beta_h  = Linear_beta(x)[h]
```

GGUF 的 `ssm_a` 已经是变换后的负衰减系数，不能再次执行 `-exp(A_log)`。当前使用：

```text
step_h = softplus(alpha_h + dt_bias_h)
decay_h = exp(ssm_a_h * step_h)
beta_h  = sigmoid(beta_h)
```

为避免大正数造成 `exp()` 溢出，`softplus()` 对较大的输入使用线性近似：

```text
softplus(x) = x                         if x > 20
              log(1 + exp(x))           otherwise
```

### 3.4 Recurrent state 布局

每个 value head 保存一个 `128 x 128` 的 state matrix：

```text
state[h][value][key]
```

在 C++ `std::vector<float>` 中按如下顺序连续存储：

```text
state[h * D * D + value * D + key]
```

这等价于一个 `[value_dim, key_dim]` 矩阵。这个方向很重要，不能把它解释成 `[key_dim, value_dim]`。

设：

```text
q_h : [D]
k_h : [D]
v_h : [D]
S_h : [D, D]       // value x key
```

则 recurrent update 为：

```text
prediction[value] = sum_key(S[value][key] * k[key])
error[value]      = v[value] - prediction[value]

S[value][key] = decay * S[value][key]
                  + beta * error[value] * k[key]

o[value] = sum_key(S[value][key] * q[key])
```

当前实现中 `q` 已经在进入 state update 前完成 `1/sqrt(D)` scaling。

### 3.5 Value head 到 key head 的映射

Qwen3.5 的 DeltaNet 使用 tiled mapping，而不是把两个 value head 连续分到同一个 key head。当前映射为：

```cpp
const size_t key_head = value_head % group_count;
```

对于当前模型：

```text
value heads: 0  1  2  3  ... 15 16 17 ... 31
key heads:   0  1  2  3  ... 15  0  1  ... 15
```

之前使用连续分组映射：

```cpp
value_head / 2
```

会导致 recurrent state 使用错误的 q/k head，生成质量明显异常。

### 3.6 DeltaNet 输出 gate

recurrent output 先做 RMSNorm，并应用 `ssm_norm.weight`：

```text
normalized = RMSNorm(o, ssm_norm.weight)
```

然后乘以 gate 的 SiLU：

```text
gated = normalized * SiLU(z)
```

最后通过 `ssm_out.weight` 投影回 hidden size。

## 4. Full Attention block

Full-attention block 使用：

```text
attn_norm
  -> Q projection
  -> K projection
  -> V projection
  -> Q/K RMSNorm
  -> RoPE
  -> GQA attention
  -> Q gate
  -> output projection
  -> residual
  -> post-attention RMSNorm
  -> SwiGLU FFN
  -> residual
```

### 4.1 Q/gate 张量布局

Full-attention 的 `attn_q.weight` 输出宽度是：

```text
2 * heads * head_dim
```

输出不是 `[all_Q, all_gate]`，而是每个 head 内交错：

```text
[Q_head_0, gate_head_0,
 Q_head_1, gate_head_1,
 ...]
```

因此读取时必须使用：

```cpp
q[h * D + j]    = qg[h * 2 * D + j];
gate[h * D + j] = qg[h * 2 * D + D + j];
```

attention 输出完成后，对每个元素应用：

```text
attention_output[h][j] *= sigmoid(gate[h][j])
```

### 4.2 Full-attention KV cache

只有 full-attention block 使用标准 K/V cache：

```text
keys[layer][position][kv_head][head_dim]
values[layer][position][kv_head][head_dim]
```

DeltaNet block 使用 recurrent state 和 convolution history，不占用标准 attention KV cache。

因此 `kv_bytes()` 只统计 full-attention block 的 KV cache；DeltaNet state 和 conv history 单独在 profile 中统计。

## 5. 已修正的问题

本轮对齐前，Qwen3.5 可以完成 forward，但生成质量异常。主要问题如下：

| 问题 | 原实现 | 当前实现 |
|---|---|---|
| recurrent state 方向 | 近似按 `[key, value]` 使用 | `[value, key]` |
| value/key head 映射 | 连续分组 `vh / 2` | tiled `vh % n_key_heads` |
| `ssm_a` 解释 | 再做 `-exp(A_log)` | 使用 GGUF 已变换后的负系数 |
| full attention Q/gate | `[all_Q, all_gate]` | per-head 交错 |
| Q scaling | 在 recurrent output 后除以 sqrt(D) | 进入 recurrent state 前缩放 Q |
| L2 normalization epsilon | 固定常量 | 使用模型配置 epsilon |

修正后，raw prompt：

```text
2+2=
```

的 greedy top-1 结果为：

```text
4
```

## 6. 测试覆盖

当前 Qwen3.5 测试位于：

```text
tests/qwen35_tests.cpp
```

覆盖：

- `general.architecture == qwen35` 检测。
- GPT-2 byte-level BPE 中文和英文 round-trip。
- Qwen special token / chat prompt 解析。
- `create_pipeline()` 创建 `Qwen35Pipeline`。
- logits shape 检查。
- reset 后确定性检查。
- `2+2=` arithmetic sentinel，检查关键 DeltaNet 公式没有回退。

最近一次完整测试：

```text
ctest --test-dir build --output-on-failure

100% tests passed out of 5
```

## 6.1 INT8 matvec 路径

Qwen3.5 现在复用了 Ainfer 的实验性 activation-INT8 matvec 内核：

```text
FP32 activation
  -> per-32-element dynamic INT8 quantization
  -> Q4_K / Q6_K weight dot product
  -> scale / zero-point correction
  -> FP32 output
```

实现要点：

- 只对 Q4_K/Q6_K weight projection 使用 INT8 路径。
- F32/F16 projection 自动回退到普通 matvec。
- DeltaNet 的 `qkv/gate/alpha/beta` 共享输入时使用 fused INT8 projection。
- Full-attention 的 Q/K/V 共享输入时使用 fused INT8 projection。
- FFN 的 gate/up 共享输入时使用 fused INT8 projection。
- `--int8-rows-per-tile 2` 和 `--int8-rows-per-tile 4` 均可用。
- INT8 workspace 在 `Qwen35Pipeline` 内复用。

命令示例：

```powershell
.\build\ainfer.exe --model .\Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-heretic.Q4_K_M.gguf `
    --raw --prompt "2+2=" --ctx 32 --max-tokens 1 --threads 8 --temperature 0 --int8-matvec
```

当前测试会同时验证 FP32 和 INT8 路径的 `2+2=` top-1 sentinel。INT8 路径仍属于速度实验，尚未完成长 prompt、长上下文和完整 logits 误差评估。

## 6.2 Nanbeige 对比基准

为避免把不同脚本、不同 prompt 和不同线程数混在一起，使用同一个 `ainfer.exe` 做了公平对比：

- 日期：2026-12-23
- 模型：Nanbeige 4.3 3B Q4_K_M vs Qwen3.5 4B Q4_K_M
- raw prompt：`2+2=`
- 线程：8
- context：32
- max tokens：8
- 每个模式先 warm-up 1 次，再测量 3 次
- INT8：`--int8-matvec --int8-rows-per-tile 2`

测得的平均值如下；Windows CPU 的频率/调度会造成较明显抖动，因此这些数字应看作本机当前运行的参考值，而不是硬件上限：

| 模型 | 模式 | Prefill | Decode |
|---|---:|---:|---:|
| Nanbeige 4.3 3B | FP32 | 1.28 tok/s | 1.13 tok/s |
| Nanbeige 4.3 3B | INT8 | 5.17 tok/s | 5.02 tok/s |
| Qwen3.5 4B | FP32 | 1.74 tok/s | 1.72 tok/s |
| Qwen3.5 4B | INT8 | 6.88 tok/s | 7.64 tok/s |

原始数据和图：

- `build/model-comparison-benchmark.csv`
- `build/model-comparison-benchmark.png`

理论上，Nanbeige 的 `22 layers × 2 loops = 44` 次完整 dense block；Qwen3.5 是 `24` 个 DeltaNet block 加 `8` 个 full-attention block。按当前 GGUF 的矩阵形状粗略估算、暂不计 elementwise 和 attention 序列项：

```text
Nanbeige: 约 6.30B weight MAC/token（加 logits projection 约 6.81B）
Qwen3.5: 约 3.57B weight MAC/token（加 logits projection 约 4.20B）
```

所以“Qwen3.5 block 数是 32”并不等于它比 Nanbeige loop 模型计算量更大；loop 会把 Nanbeige 的完整投影和 FFN 重复两遍。Qwen3.5 的 DeltaNet recurrent state 虽然逻辑上是 `32 × 128 × 128`，但 decode 时是小矩阵的 recurrent update，并没有把它当成一次 full attention 做 `context × context` 的计算。
## 7. 当前限制

当前实现已经可以运行 Qwen3.5 text-only 推理，但仍有以下限制：

- 尚未完成与 llama.cpp 或 Hugging Face 的逐层 tensor dump 对比。
- 尚未提供 embedding、conv、q/k/v、decay、state、block output、logits 的逐层误差阈值测试。
- 只支持 token-wise prefill，不支持 batch prefill。
- 不支持视觉输入。
- 不支持工具调用。
- 不支持 Qwen3.5 的 multimodal RoPE / image path。
- Qwen3.5 INT8 matvec 已接入，但仍属于实验性路径。
- 当前 full-attention context 上限受 Ainfer 的运行时限制，仍不是完整的 262144 token 生产路径。
- tokenizer 的 chat template 是当前实现的简化单轮路径，不是完整 Jinja 模板执行器。

## 8. 后续逐层对齐计划

如果需要达到可以报告数值误差的程度，建议按以下顺序增加 trace：

```text
1. tokenizer token IDs
2. embedding
3. attn_norm
4. qkv projection
5. conv1d output
6. SiLU(q/k/v)
7. q/k L2 norm
8. alpha / beta / decay
9. recurrent state before update
10. recurrent state after update
11. recurrent output
12. ssm_norm + gate
13. ssm_out
14. full attention Q/K/V
15. RoPE output
16. attention probabilities/output
17. FFN gate/up/down
18. block output
19. final logits
```

建议先只对齐第一个 DeltaNet block 和第一个 full-attention block，再扩展到完整 32 层。这样可以把量化误差、布局错误和公式错误分开定位。
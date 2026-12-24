# Ainfer

一个可检查 GGUF 模型、并在 CPU 上执行 Nanbeige 4.3 3B 推理的 C++20 最小引擎。运行时不依赖 llama.cpp、ggml、Python 或第三方库；只使用 C++ 标准库和 Windows 系统 API。你的模型保留在项目根目录，已在 `.gitignore` 中排除。

## 当前支持

- GGUF v2/v3 检查：显示架构、张量名称/形状/量化类型和参数量。检查和推理是分开的；`--inspect` 可用于非 Nanbeige 架构，但文件中的张量量化类型仍须属于当前解析器支持的范围（F32、F16、BF16、Q8_0、Q4_K、Q5_K、Q6_K、IQ3_XXS、IQ3_S、IQ4_XS）。`--inspect` 成功不代表可运行推理。
- 推理支持：Nanbeige、Qwen3.5 text-only、MiniCPM5-MoE 和 LFM2-MoE text-only 架构。LFM2-MoE 支持 shortconv/GQA 混合层、前置 dense SwiGLU 和后续 sigmoid top-k MoE（text-only）。MiniCPM5 管线实现标准 GQA/RoPE、q-gate attention、首层 dense SwiGLU、后续 grouped top-k MoE（16/160 experts）和 shared expert；支持 GGUF F32、F16、BF16、Q8_0、Q4_K、Q5_K、Q6_K、IQ3_XXS、IQ3_S、IQ4_XS 张量。Qwen3.5、MiniCPM5 和 LFM2-MoE 支持实验性 INT8 matvec；暂不支持图像输入。
- Nanbeige 架构：22 个物理层、`num_loops=2`、GQA、RMSNorm、RoPE、SwiGLU、因果 Attention、每个逻辑层独立 KV Cache。
- GGUF 里的 llama SentencePiece tokenizer：UTF-8、metaspace、byte fallback、控制 token。
- 贪心和温度采样、聊天模板的单轮 user prompt、CSV 激活 trace。
- CPU 线程池。当前权重矩阵按输出行解量化，代码清晰但仍是调试基线。

### Qwen3.5 DeltaNet 对齐状态

Qwen3.5 管线已按官方 Qwen3.5/DeltaNet 参考路径修正关键计算：recurrent state 使用 `[value_dim, key_dim]` 布局，value head 到 key head 使用 tiled (`vh % n_key_heads`) 映射，`ssm_a` 按 GGUF 已变换的负衰减系数处理，Q/K 使用 L2 norm 和 `1/sqrt(head_dim)` 缩放，full-attention 的 Q/gate 按 head 交错布局读取。测试加入了 `2+2=` 的贪心 logits sentinel；仍未完成与外部引擎的逐层张量误差报告。详细记录见 [docs/qwen35-deltanet-alignment.md](docs/qwen35-deltanet-alignment.md)。

### 执行管线边界

模型执行通过 `InferencePipeline` 接口调用；`create_pipeline()` 按 GGUF 的 `general.architecture` 分派。目前各架构由独立管线承载前向路径，包括 `NanbeigePipeline`、`Qwen35Pipeline`、`MiniCPM5Pipeline` 和 `Lfm2MoePipeline`。Qwen3.5 目前是 text-only 执行器，图像输入仍未接入。GGUF 解析、量化矩阵算子、profile 等可共享设施留在管线之外；模型专属的层拓扑和 cache/state 应留在各自管线里。旧的 `Model` 名称暂时保留为 Nanbeige 的兼容别名。

## 构建

在 PowerShell 中：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8
ctest --test-dir build --output-on-failure
```

需要 CMake、Ninja 和支持 C++20 的 MinGW g++ 或 MSVC。你当前机器已具备 CMake、Ninja 和 MinGW g++。

## 运行你的模型

```powershell
.\build\ainfer.exe --inspect
.\build\ainfer.exe --prompt "只回答结果：1加1等于几？" --max-tokens 32 --ctx 128 --threads 8
.\build\ainfer.exe --prompt-file .\prompt.txt --ctx 512 --max-tokens 64 --threads 8 --trace .\build\trace.csv
```

LFM2.5-8B-A1B GGUF 模型可以直接运行：

```powershell
.\build\ainfer.exe --model .\LFM2.5-8B-A1B-Uncensored-Gaston-Q4_K_M.gguf --prompt "只回答结果：1加1等于几？" --ctx 256 --max-tokens 32 --threads 8
```

MiniCPM5 模型可以直接运行：

```powershell
.\build\ainfer.exe --model .\MiniCPM5-15B-A2.5B-abliterated-FIT-Q4_K_M.gguf --prompt "只回答结果：1加1等于几？" --ctx 256 --max-tokens 32 --threads 8
```

默认模型名是：

```text
Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf
```

常用选项：`--raw` 跳过聊天模板；`--temperature 0` 使用 greedy；`--temperature 0.7 --seed 42` 使用可复现的温度采样；`--tokenize` 检查 token 和 decode round-trip；`--trace path.csv` 输出每个逻辑层的 RMS、最大绝对值和前四个元素。

为了方便断点调试，先用 `--raw --prompt "1+1=" --ctx 32 --max-tokens 4`。聊天模板本身超过 32 个 token，聊天模式请使用至少 `--ctx 128`。这个实现会把量化权重保持在内存映射中，只把当前算子所需的一行解量化到临时缓冲区。KV Cache 是 FP32，Nanbeige 这个模型在 context 512 时约占 176 MiB；模型权重的内存占用由 Windows 文件映射按需分页决定。

MiniCPM5 还可以用 `--demand-paging` 在每个 Transformer 层结束后主动回收当前工作集中的干净模型页；下一层访问权重时再由文件映射缺页加载。它不会减少 9.1 GB GGUF 的虚拟映射大小，但能降低长时间推理的驻留工作集，代价是可能增加缺页和运行时间：

```powershell
.\build\ainfer.exe --model .\MiniCPM5-15B-A2.5B-abliterated-FIT-Q4_K_M.gguf --raw --prompt "1+1=" --ctx 256 --max-tokens 32 --threads 8 --demand-paging
```

## 实验性 INT8 矩阵路径

可以用 `--int8-matvec` 开启实验内核：GGUF 中的 Q4_K/Q6_K 文件格式保持不变，FP32 激活按 32 个元素动态量化为 INT8，使用 AVX-512 VNNI / AVX-VNNI / AVX2 回退路径做字节点积，再应用量化 scale 和 zero-point 修正。它不是把 Q6_K 有损转换成 INT4。

```powershell
.\build\ainfer.exe --raw --prompt "1+1=" --max-tokens 4 --ctx 32 --threads 8 --int8-matvec
```

这是速度实验选项，不默认开启。它会引入激活量化误差；当前 Qwen3.5 路径支持 fused INT8 projection；LFM2-MoE 对大体积 routed expert 矩阵和 tied 词表投影使用 INT8，以避免改变 shortconv/attention 后续专家路由；MiniCPM5 路径也会复用 INT8 workspace，并覆盖 Q8_0、Q4_K、Q5_K、Q6_K、IQ3_XXS、IQ3_S、IQ4_XS、BF16 和 F32/F16 权重的矩阵乘法。应以更长 prompt、不同任务和生成质量测试为准。详细口径见 [docs/int8-matvec.md](docs/int8-matvec.md)。

要判断计算吞吐还是内存带宽，可运行 [tools/roofline-benchmark.ps1](tools/roofline-benchmark.ps1) 做 1/2/4/8/16 线程扩展性实验；本机结果见 [build/roofline-benchmark.md](build/roofline-benchmark.md)。

## 内存、时间和 I/O 诊断版

已提供独立目标 `ainfer_profile`，运行时默认开启统计。推荐先用短输入：

```powershell
.\build\ainfer_profile.exe --raw --prompt "1+1=" --max-tokens 4 --ctx 32 --threads 8 --profile build\my-profile
```

会生成 `my-profile.md`（口径、内存清单和耗时排行）、`my-profile.steps.csv`（每 token、每逻辑层、每算子明细）和 `my-profile.summary.csv`（按 prefill/decode 和算子汇总）。普通的 `ainfer.exe` 也支持 `--profile PREFIX`。`build/profile-sample.md` 是本机实际模型的一次示例。

统计时间、工作集、私有提交量、进程峰值、缺页、进程 I/O 字节/次数，并估算算子的权重与激活读写载荷。进程 I/O 计数不能视为 SSD 读写；逻辑载荷不能视为实测 DRAM 带宽。内存差值也不代表算子全部临时分配。详细说明见 [docs/profiling.md](docs/profiling.md)。

如需观察计算公式和实际值，还可使用 `ainfer_explain.exe --raw --prompt "1+1=" --max-tokens 1 --ctx 32 --explain build/calculations.txt --explain-position 5 --explain-values 8`。该模式展示所选位置各层的公式、输入/输出统计、量化块和部分点积、Attention head 0 等；不会转储整张矩阵。为了减少日志对性能观测的干扰，性能分析时单独运行 profile。

## 代码入口

- `src/gguf.cpp`：GGUF 文件映射、元数据和张量目录。
- `src/quant.cpp`：FP16、Q4_K、Q5_K、Q6_K、IQ3_XXS、IQ3_S、IQ4_XS 解量化和量化矩阵行点积。
- `src/tokenizer.cpp`：SentencePiece 风格 BPE 合并、byte fallback 和聊天模板。
- `src/kernels.cpp`：线程池、MatVec、RMSNorm、RoPE、Softmax、GQA Attention。
- `src/model.cpp`：Nanbeige 的两遍物理层循环、跨循环归一化和 KV Cache。
- `src/main.cpp`：命令行、prefill、decode、采样和 trace。

## 调试路径

先运行：

```powershell
.\build\ainfer.exe --tokenize --prompt "你好，请用一句话介绍自己。"
.\build\ainfer.exe --raw --prompt "1+1=" --ctx 32 --max-tokens 4 --threads 1 --trace build\trace.csv
```

然后在 `Model::forward` 里的 `rms_norm`、`matvec`、`rope`、`attention` 和 `ffn` 之间设置断点。`trace.csv` 适合检查不同线程数或修改前后的 activation 漂移。

测试包括：量化解码和点积、线程池覆盖、RMSNorm/RoPE/Softmax/GQA、GGUF 截断拒绝、tokenizer 的中文/空格/byte fallback、KV Cache reset、上下文上限、1/4 线程一致性，以及一个独立 Python dense 实现生成的 2 层 × 2 循环 Nanbeige fixture 对照。

## 已知限制

这是正确性和可调试性优先的第一版。Prefill 仍逐 token 计算；矩阵乘没有专门的 AVX2/AVX-512 kernel；没有 Vulkan/Radeon 后端；tokenizer 暂不支持需要 GGUF `precompiled_charsmap` 的 Unicode normalization；暂不支持 RoPE scaling、batch、多轮对话、工具调用和 speculative decoding。

## Debug 构建

```powershell
cmake --preset debug
cmake --build --preset debug -j 8
.\build-debug\ainfer.exe --raw --prompt "1+1=" --ctx 32 --max-tokens 4 --threads 1
```

`CMakePresets.json` 还提供 `release` preset。Debug 为便于单步关闭了面向当前 CPU 的优化，运行速度会明显更慢。日常验证建议运行 Release；需跟踪局部变量时再使用 Debug。

## 本机验证记录

2026-12-22，在 Ryzen AI 7 H 450、约 32 GB 内存的 Windows 笔记本上，8 线程 Release：

- 实际模型通过解析、中文分词、权重加载和端到端生成。
- 用户输入“只回答结果：1加1等于几？”得到“2”，随后 EOS。
- 该输入共有 45 个 prompt token，逐 token prefill 约 53.0 秒；该次 decode 约 0.75 token/s。
- 另一个短补全 `1+1=` 的 decode 约 0.76 token/s。

这些是短样本、当前标量路径的运行记录，不代表稳定吞吐基准。尚未对真实模型所有中间张量与外部成熟引擎逐层对齐；独立 dense fixture 和量化格式测试为当前数值验证范围。

> Qwen3.5 GGUF 已可用 `--inspect`、`--raw` 或聊天模式运行 text-only 推理；视觉输入和工具调用尚未接入；Qwen3.5 已接入实验性 INT8 matvec。

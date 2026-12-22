# Ainfer

一个从 GGUF 文件直接读取权重、在 CPU 上执行 Nanbeige 4.3 3B 推理的 C++20 最小引擎。运行时不依赖 llama.cpp、ggml、Python 或第三方库；只使用 C++ 标准库和 Windows 文件映射 API。你的模型保留在项目根目录，已在 `.gitignore` 中排除。

## 当前支持

- GGUF v2/v3：元数据、F32、F16、Q4_K、Q6_K；所有张量范围会在加载时校验。
- Nanbeige 架构：22 个物理层、`num_loops=2`、GQA、RMSNorm、RoPE、SwiGLU、因果 Attention、每个逻辑层独立 KV Cache。
- GGUF 里的 llama SentencePiece tokenizer：UTF-8、metaspace、byte fallback、控制 token。
- 贪心和温度采样、聊天模板的单轮 user prompt、CSV 激活 trace。
- CPU 线程池。当前权重矩阵按输出行解量化，代码清晰但仍是调试基线。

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

默认模型名是：

```text
Nanbeige4.3-3B-Uncensored-Q4_K_M.gguf
```

常用选项：`--raw` 跳过聊天模板；`--temperature 0` 使用 greedy；`--temperature 0.7 --seed 42` 使用可复现的温度采样；`--tokenize` 检查 token 和 decode round-trip；`--trace path.csv` 输出每个逻辑层的 RMS、最大绝对值和前四个元素。

为了方便断点调试，先用 `--raw --prompt "1+1=" --ctx 32 --max-tokens 4`。聊天模板本身超过 32 个 token，聊天模式请使用至少 `--ctx 128`。这个实现会把量化权重保持在内存映射中，只把当前算子所需的一行解量化到临时缓冲区。KV Cache 是 FP32，Nanbeige 这个模型在 context 512 时约占 176 MiB；模型权重的内存占用由 Windows 文件映射按需分页决定。

## 代码入口

- `src/gguf.cpp`：GGUF 文件映射、元数据和张量目录。
- `src/quant.cpp`：FP16、Q4_K、Q6_K 解量化和量化矩阵行点积。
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

# 内存、时间和 I/O 诊断

这份诊断使用当前真实推理路径；开启 profile 不会换成另一套数值内核。引擎运行时不新增第三方依赖。记录先保存在内存中，结束后统一写盘。

## 编译和运行

```powershell
cmake --preset release
cmake --build --preset release -j 8
.\build\ainfer_profile.exe --raw --prompt "1+1=" --max-tokens 4 --ctx 32 --threads 8 --profile build\my-profile
```

`ainfer_profile.exe` 默认前缀是 `build/profile-details`；显式指定 `--profile` 可覆盖。普通的 `ainfer.exe --profile PREFIX` 提供相同能力。默认不启用 profile 的普通可执行文件可以用于比较整体吞吐。Debug 版本在 `build-debug` 下，更适合断点观察。

聊天模式可以使用 `--prompt "你好" --ctx 128`；短 raw 输入便于先分析。每次会覆盖同前缀的报告。profile 开销随 token 数增长，建议从短输入开始。运行参数、prompt token 数和停止原因写入报告备注。

## 观测链

```text
startup: GGUF 映射与解析 → config → tokenizer 构建 → 分词 → 模型/KV 分配
prefill: 按 prompt token 调用 forward；只有最后一个 prompt token 输出 logits
decode: sample → emit_text → forward（如需下一个 token）

forward:
  embedding
  2 个 loop × 22 个物理层 = 44 个独立 KV 的逻辑层
    attn_norm → Q/K/V projection → Q/K RoPE → kv_write
    → attention → O projection → residual
    → ffn_norm → gate/up projection → SwiGLU → down projection → residual
  两个 loop 之间归一化、复制状态
  final_norm → vocabulary_projection（需要 logits 时）
```

每个逻辑层记录 16 个算子；需要 logits 的一次完整 forward 共 709 个 operator 行。其外另有 forward 的 stage 行。每一行带 phase、绝对 token position（从 0 开始）和 logical_layer。非层级算子通常是 -1；loop 间归一化沿用该 loop 的末层索引。

## 三个输出

| 文件 | 用途 |
|---|---|
| `PREFIX.md` | 测量口径、显式内存清单、耗时排行、运行参数 |
| `PREFIX.steps.csv` | 每个算子和外层阶段的时间、内存、缺页、进程 I/O、估算载荷 |
| `PREFIX.summary.csv` | 按 phase / scope / operation 聚合的次数、总/平均耗时、载荷和 I/O |

**不要相加 stage 和 operator**：forward stage 包含内部算子及测量开销。看端到端时选 stage；找热点时只选 operator。启动阶段与 decode/prefill 分开。Windows CPU 时间累加各线程，允许大于墙钟时间；很短的算子可能因计数粒度显示为 0。steps/summary 另有 `process_cpu_cycles`，由 Windows 进程周期计数取得；它是进程消耗的 CPU 周期，不是 retired instructions、reference cycles、cache misses 或 DRAM 带宽计数。

## 内存字段

- `working_set_*_bytes`：采样时进程驻留物理页，包括驻留的模型映射页。
- `private_commit_*_bytes`：私有提交量，适合观察堆、KV 等私有存储变化。
- `process_peak_working_set_bytes`：进程生命周期至该时刻的峰值，并非单个算子的峰值。
- `*_delta_bytes`：前后差，可为负；临时内存在采样之间分配释放可能看不到。
- 显式清单来自 vector capacity / 映射长度，包括 KV、激活、复制的 norm 权重以及 profiler 行记录数组。映射长度、工作集和私有提交量不能相加。
- `scratch_payload_estimate_bytes`：量化点积每 worker 的 256-float block，或 Attention 每 worker 的 scores，估算同时存活的载荷；不包括分配器、线程栈和其他库开销，不是 OS 峰值。

KV 全部按 `--ctx` 预分配：`22 × 2 × ctx × 8 × 128 × 2 × 4 bytes`。ctx32 为 11 MiB，ctx512 为 176 MiB。KV 已预分配，因此后续 kv_write 的私有内存增量可以为零；应同时看逻辑写入字节。

## I/O 与内存流量的区别

`io_read/write/other_bytes` 与对应 ops 来自 Windows 的进程计数。它们会受到控制台、文件操作和进程内其他活动的影响。模型使用文件映射，缺页可能由系统缓存满足；不能把这些计数当作模型 SSD 读取量。`page_faults_delta` 包含软/硬缺页，不提供两者分解。计数为 0 也不能据此断言磁盘没有活动。

`logical_read/write_bytes` 与 `weight_payload_bytes` 按代码的数据载荷计算。MatVec 的 read 为量化权重加一份输入向量，其内部逐输出行反复访问输入通常有缓存复用；Attention 的 K/V 则按每个 Q head 的扫描累计，体现 GQA 当前实现的重复访问。未覆盖解量化临时数组流量、所有重复读取和统计器访问，所以不能推算实测 DRAM 带宽或单独的内存等待时间。

这个模型一次带 logits 的 forward 会遍历约 3.863 GiB 的投影权重载荷（两轮物理层加词表投影，不含 embedding 小行和 norm）。这是计算路径的字节数，权重保持量化，没有为此分配相同大小的额外缓冲。

本程序不清空 OS 缓存，因此报告不称为冷盘基准。真实磁盘请求延迟和硬缺页归因需要另采 ETW/WPR；这里没有将 I/O 等待从算子耗时中单独分离。

## 比较优化

固定模型、输入、context、线程数和采样参数，分别保存 before/after 前缀。先比较 operator 热点和相同阶段，再用关闭 profile 的 `ainfer.exe` 检查整体速度。记录首次遍历与后续 token 的差别。explain/trace 会额外扫描张量和写日志，做性能测量时单独运行。

源码入口：`src/profile.cpp` 负责快照和报告，`src/model.cpp` 标注算子，`src/main.cpp` 标注加载/prefill/decode/采样阶段。Windows API 失败时明细字段为空；summary 对应系统指标为零，应结合明细有效位判断。非 Windows 只支持时间与逻辑载荷。

## 数值展开（可选）

```powershell
.\build\ainfer_explain.exe --raw --prompt "1+1=" --max-tokens 1 --ctx 32 --threads 8 --explain build\calculations.txt --explain-position 5 --explain-values 8
```

它显示每一步公式和统计，以及行 0 的前 N 项、量化块字节/scale、RoPE 第一对数值、Attention head 0 的 score/概率等示例。未指定 position 时展开全部位置；未指定路径时默认 `calculation-details.txt`。这不是所有标量运算的完整转储；数值展示会扰动缓存和整体性能。

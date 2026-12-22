# 实验性 INT8 MatVec

## 做了什么

原路径是：

```text
Q4_K / Q6_K 权重 → 每 256 个元素解量化为 FP32 → FP32 点积
```

实验路径保持 GGUF 原始权重格式不变：

```text
FP32 激活 → 每 32 个元素动态量化为 INT8
Q4_K / Q6_K 编码 → 解包为无符号整数编码
→ INT8×INT8/字节点积 → INT32 累加 → scale / zero-point 修正 → FP32 输出
```

Q4_K 的 `q` 是 0..15 并带有分组 scale/min；Q6_K 的 `q` 是 0..63 并带有分组 signed scale，不能简单把 Q6_K 当成普通 INT4。这里没有改模型文件，也没有长期保存一份 INT8 权重副本。

## 指令路径

在 `-march=native` 的 Release 构建中，`dot_u8_i8_32` 按编译器可见特性选择：

1. AVX-512 VNNI 的 `VPDPBUSD` 语义；
2. AVX-VNNI 的 256-bit 字节点积；
3. AVX2 的 `vpmaddubs + vpmaddwd` 回退；
4. 标量回退。

第一操作数是无符号字节权重编码，第二操作数是有符号 INT8 激活。Q4/Q6 的分组偏移修正仍在整数累加后完成。这样可以减少 FP32 中间解量化数组的写入/读取，并提高每条 SIMD 指令处理的元素数。

## 使用和比较

```powershell
.\build\ainfer.exe --raw --prompt "1+1=" --max-tokens 4 --ctx 32 --threads 8 --profile build\fp32
.\build\ainfer.exe --raw --prompt "1+1=" --max-tokens 4 --ctx 32 --threads 8 --int8-matvec --profile build\int8
```

固定模型、prompt、context、threads 和随机种子，再比较两个 profile 的 `forward` stage 和投影 operator。profile 自身会有少量开销；最终吞吐还要用不带 `--profile` 的运行确认。

## 当前实测

本机模型、8 线程、raw prompt `1+1=`、`ctx=32`、最多生成 2 token 的一次测量：

| 路径 | 总命令时间 | prefill | decode forward | 输出 |
|---|---:|---:|---:|---|
| FP32 reference | 约 10.3 s | 约 7.5 s | 约 1.30 s | `2,` |
| INT8 matvec | 约 4.8 s | 约 3.3 s | 约 0.59 s | `2,` |

这只是单次短样本，不是稳定基准。首 token logits 最大绝对误差约 0.33；误差会在后续层传播，不能只凭短样本输出一致就判定质量等价。当前实现按 32 元素动态量化；下一步可以测 16 元素分组、校准 scale、只对 FFN 投影启用 INT8，并把 INT8 激活缓冲移到 Model/线程工作区复用，减少每次 matvec 的分配。

## 内存和 I/O

模型文件仍然是原来的 Q4_K/Q6_K，映射文件大小和权重 I/O 载荷不变。新增的主要内存是每个 matvec 的 INT8 激活缓冲和 scale 数组；它们会在 matvec 调用中创建，尚未做线程上下文复用。要进一步降低内存和分配开销，应把这些缓冲放入 `Model` 或线程池工作区并复用。

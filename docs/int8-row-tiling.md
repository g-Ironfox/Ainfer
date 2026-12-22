# INT8 MatVec：行分组与交错累加

当前 Q4_K/Q6_K INT8 MatVec 支持 `--int8-rows-per-tile 2` 和 `4`。行分组只改变 fused projection 的任务切分；每一行仍按原有顺序调用 `dot_row_int8()`，让 packed weights 保持连续读取。默认值为 2。

曾试过把 2/4 行放进同一个 kernel，并按量化分组交错累加。短测中它把 prefill/decode 吞吐从约 9.3–9.6 tok/s 降到约 5.1–5.3 tok/s，因此该实现已删除，没有保留在推理路径中。交错读取打断逐行权重流的连续性可能是原因，但尚未用硬件性能计数器验证。

## 测试条件与结果

本机 Nanbeige 3B Q4_K_M，Release，14 线程，raw prompt 12 tokens，生成 12 tokens；A/B prompt 各运行两次，串行测试。恢复逐行权重读取后各补测一次：

| rows/tile | Prefill | Decode |
|---:|---:|---:|
| 2 | 9.65 tok/s | 9.30 tok/s |
| 4 | 9.36 tok/s | 9.53 tok/s |

两种设置目前没有稳定的性能差异，默认选择 2 只是保留较小的调度粒度；此结果不构成 tile=2 更快的证据。Release 测试套件通过 4/4。
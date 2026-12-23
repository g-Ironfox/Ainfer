# Qwen3.5 优化迭代记录

本文按 Git 提交顺序记录 Qwen3.5 接入后的主要正确性和性能改动。重点区分“减少分配/调度”“减少内存遍历”和“SIMD 算术优化”；提交信息本身不代表已测得端到端加速。最近几次优化均通过当时的完整 CTest（5/5），但除已有 INT8 文档所列数据外，没有为每个提交单独建立严格的性能结论。

## 总览

| 顺序 | 提交 | 改动 | 目标/备注 |
|---:|---|---|---|
| 1 | `e809fad` | 增加 Qwen3.5-3B 执行管线 | 建立模型专属执行路径和 DeltaNet/full-attention 实现。 |
| 2 | `5831f74` | 对齐 DeltaNet 状态布局、head 映射、衰减、Q/gate 布局及 Q 缩放 | 首先保证与参考实现的数学/张量布局一致；这是后续优化的正确性基础。 |
| 3 | `0b222d0` | 为 Qwen3.5 接入实验性 INT8 matvec | Q4_K/Q6_K 权重保持原格式，激活按块动态量化后进行整数点积；增加测试与基准脚本。 |
| 4 | `3a409ce` | 复用单 token forward scratch | 把常用 DeltaNet 中间向量等移到 pipeline 长期 workspace，减少逐层/逐 token 临时申请。 |
| 5 | `7231f67` | 优化 Q4_K/Q6_K INT8 dot | 使用 VNNI/AVX-VNNI 或 AVX2 路径处理字节点积，并保留相应回退；针对量化权重解包与整数累加。 |
| 6 | `42832bd` | 降低 fused matvec 调度开销 | 调整 fused 投影的任务切分/边界遍历，减少输出行处理时的重复分派开销。 |
| 7 | `a3b0111` | 预计算 RoPE sin/cos | 按位置缓存旋转因子，避免每次 full-attention Q/K 旋转重复计算三角函数。 |
| 8 | `25c8d2f` | 增加 batch prefill 入口 | 提供 Qwen3.5 batch-prefill API 与初步覆盖；随后由下一项完成真正按层批处理。 |
| 9 | `ffbaa18` | 合并 DeltaNet state update 和 query read | 对每个 state row，在应用 rank-1 更新的同时累加 query 读取，省去单独再遍历一次 state；prediction 阶段仍需先完成。 |
| 10 | `19b6b79` | 实现 layer-wise batch prefill | 以最多 16 token 为 tile 批处理投影/FFN/full-attention；DeltaNet recurrent 更新仍按 token 顺序执行以保持因果状态。增加 batch 与逐 token 对照测试。 |
| 11 | `eeeb8f2` | 向量化 DeltaNet recurrent，并复用 attention score scratch | AVX2 沿连续 key 维处理 state decay/prediction 和 update/query，保留标量 fallback；full-attention score workspace 按 context 预分配复用。 |
| 12 | `46fc2ba` | 整理 batch INT8 量化与投影调用并复用 workspace | batch 量化缓冲改为 pipeline 成员，减少 `forward_batch()` 每次创建量化临时数组；提供 float-batch 到 INT8 batch fused projection 的统一入口。注意：当前仍先完成量化，再执行投影，不是把量化数学操作消除或真正并入 dot kernel。 |

## 当前执行路径的关键点

### INT8 matvec

- 权重仍是 GGUF Q4_K/Q6_K；没有额外常驻一份 INT8 权重副本。
- INT8 是实验性路径，需要用 `--int8-matvec` 显式启用。
- fused projection 的多输出可共享同一输入量化结果；batch 中每个 token 独立量化。
- 性能和精度应分别评估。`docs/int8-matvec.md` 记录过一组本机短测及误差提醒，但其中数据不能直接代表当前 Qwen3.5 batch prefill 或所有机器。

### DeltaNet recurrent

每个 token 的基本顺序仍是：对 state 做 decay 并计算 prediction → 得到 delta → rank-1 update 并读取 query → norm/gate。向量化仅改变 row 内点积的实现/求和顺序，不改变跨 token 因果依赖；由于 SIMD reduction 次序不同，应持续保留语义 sentinel 和 batch-vs-token 对照测试。

### Batch prefill

batch prefill 是按网络层推进 token tile，并非把不同 token 的 DeltaNet recurrent state 当成互相独立的工作并行计算。批量投影有 INT8 适用条件；不满足条件时走逐样本 fallback。近期对量化缓冲的调整主要减少反复申请，不等于融合掉量化中间表示。

## 验证与性能结论

- 上述实现提交后的验证记录：构建通过；最近完整 CTest **5/5 通过**。
- `eeeb8f2` 与 `46fc2ba` 没有独立的、可复现的 before/after benchmark，因此本文不宣称这两项带来确定的端到端提速。
- 后续比较应固定模型、prompt/token 数、context、线程数、INT8 开关和 batch-prefill 开关；先用 `--profile PREFIX` 找阶段/算子热点，再用不带 profile 的多轮运行确认吞吐。带 profile 与不带 profile 的结果不要混在同一组。
- 目前已识别但尚未作为本记录中完成项的候选工作：把 batch prefill 其他局部临时向量持久化、建立 Qwen3.5 专属热点基准、根据实测优化大词表投影或 batch 量化阶段。

## 相关资料

- `docs/qwen35-deltanet-alignment.md`：Qwen3.5/DeltaNet 公式和实现对齐记录。
- `docs/int8-matvec.md`：INT8 matvec 路径、指令选择、使用方法和历史测量。
- `docs/profiling.md`：profile 的测量口径和使用建议。

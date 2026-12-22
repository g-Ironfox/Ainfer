# Ainfer 内存 / 时间 / I/O 报告

## 测量口径

- 时间：每个算子的墙钟耗时；进程 CPU 时间累加所有线程，Windows 计数粒度较粗，短算子可能为零。
- 内存：算子前后进程工作集（驻留物理页）、私有提交量、进程历史峰值；差值不等于本算子分配量，采样间短暂峰值可能遗漏。
- I/O：进程 read/write/other 计数差值，包含进程其他活动；不能当作模型磁盘读取字节。
- 文件映射缺页可能由系统缓存满足；page_faults 同时包括软缺页和硬缺页，不能据此推导 SSD 读取量或 I/O 等待时间。
- logical_read/write：根据源码循环估算的数据载荷，不是硬件 DRAM/缓存带宽计数；未统计解量化临时数组、重复缓存读取与统计器自身访问。
- matvec 的 read = 量化权重 + 一份输入向量（唯一输入载荷）；源码实际上对每行访问输入，通常可由缓存复用；不表示只读一次。
- Attention 的 read 按 Q head 累计 K/V 扫描，已计入 GQA 对共享 K/V 的重复访问；scratch 是量化点积每 worker 的 256-float block 或 Attention scores 数组的载荷估计，不含 allocator 和线程栈。
- CSV 的 stage 行包含内部 operator 与测量开销，两者不能相加。日志最后统一写盘，报告自身写盘不计入结果。控制台输出、trace/explain 会干扰阶段指标。
- 本机 API 查询失败的字段在 steps.csv 留空；非 Windows 平台只提供墙钟和逻辑载荷。summary 的不可用系统指标为零，请以 steps 有效位为准。

## 进程采样

进程历史峰值工作集：2228.426 MiB；采样最大私有提交量：50.148 MiB。

## 显式内存清单

| 区域 | MiB | 含义 |
|---|---:|---|
|model file mapping|2455.529|只读文件映射虚拟空间，实际驻留由 OS 管理|
|KV cache|0.688|所有逻辑层的 FP32 K/V vector capacity；不含容器对象|
|activation buffers|0.806|持久工作缓冲，包括词表 logits；不含临时 scores|
|copied norm weights|0.527|从映射复制到堆上的归一化权重|
|profiler row storage|2.438|记录数组 capacity；不含字符串堆、汇总表和输出缓冲|

未列出的 GGUF 元数据/词表、容器对象、分配器、线程栈、运行库以及 profiler 缓冲由进程内存指标覆盖。映射空间、工作集、私有提交量含义不同，不能直接相加。

## 汇总（按墙钟耗时排序）

| 阶段 / 范围 / 算子 | 次数 | 总 ms | 平均 ms | 逻辑读取 MiB | 逻辑写入 MiB | OS 读取 MiB | 缺页数 |
|---|---:|---:|---:|---:|---:|---:|---:|
|integration,operator,down_projection|88|1397.158|15.877|1887.703|1.031|0.000|0|
|integration,operator,gate_projection|88|751.683|8.542|1560.281|3.609|0.000|0|
|integration,operator,up_projection|88|728.735|8.281|1560.281|3.609|0.000|0|
|integration,operator,vocabulary_projection|2|689.316|344.658|798.598|1.268|0.000|0|
|integration,operator,q_projection|88|433.201|4.923|892.031|2.062|0.000|0|
|integration,operator,o_projection|88|432.299|4.912|893.062|1.031|0.000|0|
|integration,operator,v_projection|88|154.859|1.760|180.469|0.344|0.000|0|
|integration,operator,k_projection|88|87.821|0.998|149.531|0.344|0.000|0|
|integration,operator,attention|88|9.492|0.108|8.250|2.062|0.000|0|
|integration,operator,swiglu|88|4.391|0.050|7.219|3.609|0.000|0|
|integration,operator,q_rope|88|1.924|0.022|2.062|2.062|0.000|0|
|integration,operator,ffn_norm|88|0.633|0.007|3.094|1.031|0.000|0|
|integration,operator,attn_norm|88|0.626|0.007|3.094|1.031|0.000|0|
|integration,operator,k_rope|88|0.270|0.003|0.344|0.344|0.000|0|
|integration,operator,ffn_residual|88|0.243|0.003|2.062|1.031|0.000|0|
|integration,operator,attention_residual|88|0.201|0.002|2.062|1.031|0.000|0|
|integration,operator,kv_write|88|0.199|0.002|0.688|0.688|0.000|0|
|integration,operator,final_norm|2|0.014|0.007|0.070|0.023|0.000|0|
|integration,operator,loop_final_norm|2|0.011|0.006|0.070|0.023|0.000|0|
|integration,operator,embedding|2|0.008|0.004|0.003|0.023|0.000|1|
|integration,operator,loop_state_copy|2|0.001|0.000|0.023|0.023|0.000|0|

## 运行备注

- 每步 profile 包含 OS 查询开销；比较优化时保持相同采样设置，并另外用关闭 profile 的运行检查整体速度。

本报告提供观测值和载荷估算，不分解纯磁盘等待时间。需要真实磁盘请求延迟和硬缺页归因时，应另采 ETW/WPR。

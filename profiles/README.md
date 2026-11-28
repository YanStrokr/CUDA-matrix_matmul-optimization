# Nsight Compute 原始报告

五份报告记录的是 RTX 3050 Ti Laptop GPU 上的同一组 1024³ FP32 GEMM。下载对应文件，用 Nsight Compute 打开。下面的顺序与仓库首页的优化阶段一致。

| 阶段 | 原始报告 | 优先看什么 |
|---|---|---|
| 朴素版 | [naive_1024_tables.ncu-rep](naive_1024_tables.ncu-rep) | 全局加载请求基线 |
| 共享内存分块 | [shared_1024_compare.ncu-rep](shared_1024_compare.ncu-rep) | 全局加载请求和 shared load 指令 |
| 寄存器分块 | [reg_8x8_1024.ncu-rep](reg_8x8_1024.ncu-rep) | shared load 指令、处理批次和寄存器用量 |
| A padding | [reg_8x8_layout_1024.ncu-rep](reg_8x8_layout_1024.ncu-rep) | shared load bank conflicts 和处理批次 |
| 最终列映射 | [reg_8x8_colmap_1024.ncu-rep](reg_8x8_colmap_1024.ncu-rep) | shared load wavefronts 和 C 写回的 sector 利用率 |

关键计数器见 [NCU 指标汇总](../results/ncu_summary.csv)，普通运行的 CUDA Event 计时见 [优化历程](../results/optimization_history.csv)。每份报告记录一次 kernel 采集，报告内的 Duration 受 profiler 的采集条件影响。

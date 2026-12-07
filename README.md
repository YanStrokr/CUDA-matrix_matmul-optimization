# CUDA GEMM 性能分析与优化

在 **RTX 3050 Ti Laptop GPU** 上优化行主序矩阵乘法 `C = A × B`。项目从 FP32 朴素版开始，依次尝试共享内存分块、寄存器分块、向量化和异步双缓冲，再切换到 **FP16 输入、FP32 累加与输出**的 WMMA 实现。每次性能对照都记录矩阵尺寸、精度和测量方法。

最终将 WMMA 的 B 共享内存行跨度从 **64 改为 72 个 half**。在 `1024³` 上，CUDA Event 中位耗时从 **0.2757 ms 降到 0.1726 ms**，降低 **37.4%**。该尺寸下，自写版达到同精度 cuBLAS 吞吐的 **118.3%**。

## 第一阶段 · FP32 分块与布局

以下为早期实验中 `(M,K,N)=(1024,1024,1024)` 的 CUDA Event 中位数。每次普通运行预热 10 次，20 次计时取平均，然后汇总三次运行。

| 版本 | 改动 | 中位耗时 | 相对朴素版 |
|---|---|---:|---:|
| `naive` | 每线程计算一个 C 元素 | 4.675 ms | 1.00× |
| `shared` | `16×16` 共享内存分块，在 block 内复用 A 和 B | 3.640 ms | 1.28× |
| `reg_8x8` | block 负责 `64×64`，每线程累加 `8×8` | 2.283 ms | 2.05× |
| `pad_a` | A 的 shared tile 行跨度从 16 增至 17 个 float | 2.192 ms | 2.13× |
| `colmap` | warp 内相邻线程读 B 和写 C 的相邻列 | 2.122 ms | 2.20× |

共享分块把全局加载请求从 **67,108,864** 降到 **4,194,304**，两版的 DRAM 总读写量仍约 **277 MB**。寄存器分块继续把共享加载指令从 **41,943,040** 降到 **5,242,880**，但每条共享读平均要处理 **4.80** 个 wavefront。随后用 A padding 和列交错映射把该值降至 **约 1.00**，完成对读取布局和 C 写回合并的优化。

历史结果见 [optimization_history.csv](results/optimization_history.csv)、[ncu_summary.csv](results/ncu_summary.csv) 和 [FP32 cuBLAS 对照](results/cublas_comparison.csv)。

## 第二阶段 · `float4` 向量化

标量版已经接近每个全局加载请求覆盖 4 个 32 B sector。下一步让每个线程用 `float4` 一次读取 16 B，以更少的请求搬运同样的数据。

| `1024³` 采集指标 | 标量 `colmap` | `float4` |
|---|---:|---:|
| 全局读请求 | 1,048,576 | 262,144 |
| 全局读 sector 总数 | 4,165,278 | 4,152,796 |
| Sector / Request | 3.97 | 15.84 |
| NCU kernel 耗时 | 2.3583 ms | 1.0532 ms |

向量化后，每次请求覆盖的 sector 增至约 4 倍，请求总数降至 **1/4**，所以总 sector 量接近。两版在这组 NCU 采集中相差约 **2.24×**。

进一步对比两种都开启 `float4` 的线程分块。每线程从 `8×8` 改成 `4×8` 后，寄存器从 **129 降至 86 个/线程**，实测 occupancy 从 **22.02% 升至 37.03%**。`No Eligible` 从 **44.31% 升至 47.38%**，NCU 耗时为 **1.0492 ms 和 1.0418 ms**。这组实验展示了驻留量提高后，调度器仍可能遇到相近的发射限制。

## 第三阶段 · FP32 异步单缓冲与双缓冲

单缓冲和双缓冲都用 `cp.async`。双缓冲在计算当前 K 块时发起下一块的搬运，到换槽前才等待。用异步单缓冲作对照，可以观察提前搬运带来的收益与共享内存成本。

| `1024³` 采集指标 | 异步单缓冲 `async1` | 异步双缓冲 `async2` |
|---|---:|---:|
| 每 block 静态共享内存 | 8.25 KiB | 16.50 KiB |
| 实测 occupancy | 27.99% | 18.64% |
| NCU kernel 耗时 | 1.0575 ms | 1.0473 ms |

这对报告中的耗时差约 **1%**。共享内存增加、驻留率下降可以直接从报告核实，提速幅度需以重复的 CUDA Event 对照判断。

## 第四阶段 · WMMA 与 B padding

WMMA 版采用 **FP16 输入、FP32 累加与输出**。每个 block 计算 `64×64` 的 C，4 个 warp 各负责 `32×32`。每个 warp 用 4 个 `16×16` fragment 独立累加。整块路径用 `cp.async` 做双缓冲。

### 从 NCU 定位到 B 的共享内存布局

`1024³` 的 padding 前报告显示，L1/TEX 的 LSU Data-Stage Wavefront 速率为峰值的 **92.68%**，Tensor 管线利用率为 **25.82%**，`No Eligible` 为 **86.76%**。在 **Source → SASS** 中，按指令汇总 **L1 Wavefronts Shared Excessive**，可以定位多出的共享内存处理批次。

| 路径 | 实际 wavefront | 理想 wavefront | 额外 wavefront |
|---|---:|---:|---:|
| `LDSM` 读取 A 片段 | 2,097,152 | 524,288 | 1,572,864 |
| `LDSM` 读取 B 片段 | **4,194,304** | 524,288 | **3,670,016** |
| `LDGSTS` 异步搬入 shared | 786,432 | 524,288 | 262,144 |
| 合计 | 7,077,888 | 1,572,864 | 5,505,024 |

B 的读取贡献约 **67%** 的额外 wavefront。原先 B 的 shared 行跨度是 `64 half = 128 B`，对应 32 个 4 B bank 的间隔。矩阵加载中，多行的起始地址落在同一组 bank。加 8 个 half 后，物理跨度变为 `72 half = 144 B`，相邻行的起始 bank 相差 **4**。搬运仍覆盖每行 64 个有效元素，读取片段时将新跨度传给 `wmma::load_matrix_sync`。

### 最终测量

自写版和 cuBLAS 使用同一份 FP16 输入，以 FP32 累加并输出。分配、拷贝和校验都在 CUDA Event 计时之外。小尺寸通过 CPU 逐元素校验，三个性能尺寸通过 cuBLAS 校验。

| 尺寸 `(M,K,N)` | WMMA 改前 | B padding 后 | 自写版耗时降幅 | 同次 cuBLAS | 最终吞吐 / cuBLAS |
|---|---:|---:|---:|---:|---:|
| `1024,1024,1024` | 0.2757 ms | **0.1726 ms** | **37.4%** | 0.2041 ms | **118.3%** |
| `2048,2048,2048` | 1.7074 ms | 1.5953 ms | 6.6% | 1.1745 ms | 73.6% |
| `1024,1024,256` | 0.0683 ms | 0.0458 ms | 32.9% | 0.0425 ms | 92.7% |

吞吐比按本次同尺寸、同精度的中位数计算。`2048³` 的 cuBLAS 计时范围为 `[1.0261, 1.3240] ms`，评价 padding 的收益优先看自写版前后耗时。上面的逐指令 NCU 数据来自 **padding 前**，最后一轮的数据来自 **padding 后的 CUDA Event**。改后的 wavefront 降幅还需要对应的 NCU 报告验证。

## 构建和运行

测试环境为 **Windows 11、Visual Studio 2022 Release x64、CUDA Toolkit 12.4、RTX 3050 Ti Laptop GPU、Nsight Compute 2024.1**。

1. 在 Visual Studio 使用 [gemm_bench.cu](src/gemm_bench.cu) 作为程序入口，并将 [gemm_kernels.cuh](src/gemm_kernels.cuh) 放在同一目录。CUDA Code Generation 设为 `compute_86,sm_86`。如需查看源码与 SASS 的对应关系，启用 `-lineinfo`。
2. 在项目属性的 **调试 → 命令参数** 填版本名。最终源码的 `wmma` 入口运行 CPU 校验、三个尺寸的测速和同精度 cuBLAS 对照。用 `compare_vec4` 测标量和向量化，用 `compare_async` 测 FP32 异步单缓冲和双缓冲。
3. 在 Nsight Compute 的 **Start Activity → Profile** 选择 Release 可执行文件。参数填 `wmma --profile` 会执行一次 `1024³` 目标 kernel。需要逐指令计数和停顿位置时，勾选 **Source Counters、Scheduler Statistics、Warp State Statistics** 和 **Memory Workload Analysis Tables**。

历史 CSV 对应早期 FP32 源码，`vec4`、`async1`、`async2` 和 `wmma` 入口对应带这些版本的后续源码。

## NCU 原始报告

以下 8 份报告均采集于 `1024³`。文件名按实验用途整理，报告可用 Nsight Compute 打开。

| 报告 | 用途 |
|---|---|
| [01_colmap_scalar_1024.ncu-rep](profiles/01_colmap_scalar_1024.ncu-rep) | 向量化前的标量对照 |
| [02_vec4_1024.ncu-rep](profiles/02_vec4_1024.ncu-rep) | `float4` 加载及请求数量 |
| [03_vec4_8x8_1024.ncu-rep](profiles/03_vec4_8x8_1024.ncu-rep) | `8×8` 每线程分块 |
| [04_vec4_4x8_1024.ncu-rep](profiles/04_vec4_4x8_1024.ncu-rep) | `4×8` 每线程分块及调度对照 |
| [05_fp32_async1_1024.ncu-rep](profiles/05_fp32_async1_1024.ncu-rep) | FP32 异步单缓冲 |
| [06_fp32_async2_1024.ncu-rep](profiles/06_fp32_async2_1024.ncu-rep) | FP32 异步双缓冲 |
| [07_wmma_baseline_1024.ncu-rep](profiles/07_wmma_baseline_1024.ncu-rep) | B padding 前的 WMMA 基础采集 |
| [08_wmma_baseline_detail_1024.ncu-rep](profiles/08_wmma_baseline_detail_1024.ncu-rep) | B padding 前的逐指令 shared wavefront 和 warp 停顿 |

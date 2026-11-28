# CUDA FP32 GEMM 性能分析与优化

在 RTX 3050 Ti Laptop GPU 上，对行主序的 `C = A × B` 做五阶段优化。对于 `1024³` FP32 GEMM，CUDA Event 中位耗时从 **4.675 ms 降到 2.122 ms**，相对朴素实现加速 **2.20×**。用 Nsight Compute 的计数器验证每次改动，并用相同精度的 cuBLAS 标出性能差距。

## 优化历程

以下为历史测试中 `(M,K,N)=(1024,1024,1024)` 的三次普通运行中位数。每次运行预热 10 次，计时 20 次取平均。完整读数见 [optimization_history.csv](results/optimization_history.csv)。

| 阶段 | 改动 | 中位值 | 相对朴素版 |
|---|---|---:|---:|
| `naive` | 每个线程算一个 C 元素 | 4.675 ms | 1.00× |
| `shared` | `16×16` 共享内存分块，block 内复用 A、B | 3.640 ms | 1.28× |
| `reg_8x8` | `64×64` block 输出块，每个线程持有 `8×8` 个累加值 | 2.283 ms | 2.05× |
| `pad_a` | A 的 shared tile 每行增加一个位置 | 2.192 ms | 2.13× |
| `colmap` | warp 中相邻线程读 B、写 C 的相邻列 | 2.122 ms | 2.20× |

### 用什么证据解释速度变化

- **共享内存复用**：全局加载请求从 **67,108,864** 降到 **4,194,304**。DRAM 总读写量约为 **277 MB**，两版基本相同。这次减少的是到 L1/TEX 的请求和处理工作。
- **寄存器分块**：shared load 从 **41,943,040** 降到 **5,242,880** 条 warp 级指令。每条指令平均从 **1.20** 个处理批次升到 **4.80** 个，说明指令减少后仍有 shared memory bank conflict。
- **改善访问布局**：A padding 将 shared load 冲突从 **16,782,013** 降到 **4,200,458**。再调整 B 读取和 C 写回，shared load 平均处理批次从 **2.40** 降到 **1.001**，C 写回每 sector 的有效字节数从 **4 B** 升到 **32 B**。两处列映射改动的性能收益合并计量。

[NCU 汇总](results/ncu_summary.csv)来自每个版本各一次 `1024³` kernel 采集。表中的 `ncu_duration_ms` 对应 profiler 采集。上面的优化表来自普通运行的 CUDA Event。

## 和 cuBLAS 比较

两版用相同的行主序输入和同一个 CUDA stream，分配、拷贝和校验都在计时之外。cuBLAS 使用 `CUBLAS_COMPUTE_32F_PEDANTIC`。用 `Cᵀ = Bᵀ × Aᵀ` 将现有行主序数据交给 cuBLAS，避免额外转置。

| 尺寸 `(M,K,N)` | 最终版中位耗时 | cuBLAS 中位耗时 | 自写版吞吐 / cuBLAS 吞吐 |
|---|---:|---:|---:|
| `1024,1024,1024` | 1.9314 ms | 0.3856 ms | 20.0% |
| `2048,2048,2048` | 10.7828 ms | 2.8841 ms | 26.7% |
| `1024,1024,256` | 0.8353 ms | 0.1238 ms | 14.8% |

该表来自一套单独的对照程序。每版预热 10 次，每组用 20 次 kernel 求平均，两版交替先跑，最后取六组平均值的中位数。库对照中 `1024³` 的 **1.9314 ms** 和历史优化表的 **2.122 ms** 分别记录。两张表的运行批次与输入不同。[完整对照结果](results/cublas_comparison.csv)包含各组测量范围和 GFLOP/s。

窄矩阵是最明显的短板。固定 `64×64` 的输出块，`1024³` 有 256 个 block，`N=256` 时只有 64 个。block 变少可能影响 warp 的调度和延迟隐藏，这个假设还需用调度器计数器验证。

## 构建和运行

报告使用 **Windows 11、Visual Studio Release x64、RTX 3050 Ti Laptop GPU 和 Nsight Compute 2024.1**。复测时记录本机的驱动以及 `nvcc --version` 和 `ncu --version`，方便对齐环境。

**Visual Studio**：在已有 CUDA 项目的副本中，将 [gemm_bench.cu](src/gemm_bench.cu) 和 [gemm_kernels.cuh](src/gemm_kernels.cuh) 放在同一目录，编译 `gemm_bench.cu` 作为程序入口。选 `Release | x64`。源码已在 MSVC 下请求链接 `cublas.lib`。如果链接器找不到它，在项目属性的 **链接器 → 常规 → 附加库目录** 加入 `$(CUDA_PATH)\lib\x64`。

**命令行**：也可以在支持 CUDA 的开发者命令提示符里，从项目根目录执行：

```bat
nvcc -O3 -lineinfo -arch=native src\gemm_bench.cu -lcublas -o gemm_bench.exe
.\gemm_bench.exe
.\gemm_bench.exe naive
.\gemm_bench.exe shared
.\gemm_bench.exe reg_8x8
.\gemm_bench.exe pad_a
.\gemm_bench.exe colmap
```

不传参数时默认测 `colmap`。每次先用 `67×19` 乘 `19×71` 让两版分别与 CPU 校验，再对三个性能尺寸逐元素比较后计时。整理版把已有 kernel 和计时程序统一到同一入口，历史数据来自原来的运行记录。发布前请在自己的 GPU 上重新生成，并确认五个模式均通过校验。

### 采集 NCU

以下命令以最终版为例。这个程序在第一个 `1024³` 正式计时前会执行 **1 次 CPU 对照校验 + 1 次大矩阵校验 + 10 次预热**，所以跳过 12 次匹配的 kernel。

```bat
ncu --kernel-name-base function --kernel-name matmul_register --launch-skip 12 --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis_Tables -o colmap_1024.ncu-rep .\gemm_bench.exe colmap
```

采集其他阶段时，把末尾的版本名换成对应值，并把过滤名换成 `matmul_naive`、`matmul_shared` 或 `matmul_register`。打开报告，先用 grid 和 block 确认抓到了目标尺寸，再从 Memory Workload Analysis 找表中的计数。

## 仓库内容

| 路径 | 用途 |
|---|---|
| [src/gemm_kernels.cuh](src/gemm_kernels.cuh) | 朴素版、共享内存版和寄存器版。寄存器版用编译期参数切换 padding 和列映射。 |
| [src/gemm_bench.cu](src/gemm_bench.cu) | 版本选择、CPU 校验、CUDA Event 计时和 cuBLAS 对照。 |
| [results/optimization_history.csv](results/optimization_history.csv) | 五阶段的原始三次时间和中位数。 |
| [results/cublas_comparison.csv](results/cublas_comparison.csv) | 三个尺寸下与 cuBLAS 的对照。 |
| [results/ncu_summary.csv](results/ncu_summary.csv) | 从五份 NCU 报告提取的关键指标。 |

原始 NCU 报告可留作本地附件。公开展示时，CSV 足以复查本文中的计算。

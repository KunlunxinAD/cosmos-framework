# LLaVA-OneVision map-style：P800 XProfiler trace 采集与归因

本文记录 P800 侧的 trace 采集方法、产物和归因（2026-11-25 首轮 +
2026-11-26 通信复测），用于与 A800 的 torch.profiler 结果对照。

**Final profile status（2026-11-26）**：当前 2.079 s/step 栈的设备内核时间中，
communication **43.06%**（all_gather 22.59%、reduce_scatter 18.51%），gemm
17.80%。设备平均 busy 仅 36%。all_gather 是每步 forward 的 unshard；
`set_reshard_after_backward(False)` 的 1.379 s/step 是无效加速（loss 发散），
已回退。详见 §7.7。

## 1. 为什么用 XProfiler

P800 走 Kunlun XPU 栈，`torch.profiler` 拿不到设备侧 kernel 时间线。项目里
VideoPhy-2 nano/edge 的 P800 profile 用的是昆仑芯 **XProfiler 2.0.2.13**：

- 参考产物：`output/videophy2_sft_edge_p800/profile_nanostack/`
- 参考脚本：`run_profile.sh`、`analyze_report.py`、`analyze_trace.py`
- 参考文档：`docs/Cosmos3-videophy2_sft_edge P800性能分析与优化.md` 第 2 节

本次把同一套方式适配到 LLaVA map-style recipe，新增：

- `tools/profile_llava_mapstyle_p800.sh`：daemon 模式，启动 xprofiler + 训练 + 自动分析
- `tools/profile_llava_mapstyle_p800_time.sh`：`xprofiler -t` 时间模式，低扰动交叉验证
- `tools/xprofiler_report.py`：解析 `xprofiler.report.csv`（含 P800 未符号化 cluster 核分类）
- `tools/xprofiler_trace.py`：解析 P800 trace，输出设备占用、空洞、top kernel
- `tools/torch_trace_report.py`：解析 A800 torch.profiler trace，按同一分类口径输出

## 2. 采集方法

xprofiler 以 daemon 模式启动，训练进程通过环境变量连接。采集窗口由仓库已有的
`trainer.profiling.enable_nsys` 控制（内部调用 `cudaProfilerStart/Stop`，
XProfiler 将其解释为 start/stop cmd）。需要阶段切分时，再加 `NVTXCallback`
与 `NVTX_INJECTION64_PATH`。

```bash
cd /home/cosmos3/cosmos-framework
export DATASET_PATH=/home/cosmos3/LLaVA-OneVision-ai2d-gpt4v
export MODEL_PATH=/home/cosmos3/Qwen3-VL-8B-Instruct
export PROFILE_ROOT=$PWD/output/llava_mapstyle_p800_profile
export XPU_DEVS=8,9,10,11,12,13,14,15   # xpu-smi 物理 id

MAX_ITER=12 PROFILE_FREQ=12 PROFILE_WARMUP=0 PROFILE_ACTIVE=4 \
NVTX=1 NVTX_SYNC=0 XPROF_SYNC=1 XPROF_BUFFER=4096 MASTER_PORT=50123 \
bash tools/profile_llava_mapstyle_p800.sh llava_p800_run1
```

本节点 `CUDA_DEVICE_ORDER=OAM_ID` 只对物理 8–15 可用；若使用空闲的 0–7，
显式加 `DEVICE_ORDER=PCI_BUS_ID`（见 §7.7）：

```bash
DEVICE_ORDER=PCI_BUS_ID XPU_DEVS=0,1,2,3,4,5,6,7 MAX_ITER=12 \
PROFILE_FREQ=12 PROFILE_WARMUP=0 PROFILE_ACTIVE=4 \
bash tools/profile_llava_mapstyle_p800.sh newstack_2.08
```

`PROFILE_FREQ=12 / ACTIVE=4` 对应实际 active 窗口 **iter 8–11**（代码里
`active_start = freq - active`），每个 rank 4 个 step，共 32 个 rank-step。
若要与 A800 的“9–12”逐字对齐，用 `PROFILE_FREQ=13 MAX_ITER=13`；本次
另跑的 3–5 步 smoke 与 8–11 步的分类占比几乎相同，窗口位置不影响结论。

补充：A800 记录把它称为 step 9–12；按同一 `active_start = freq - active`
代码，两边的 active 起点实际都是 8（4 个连续稳态 step）。标签差异不影响
占比对比。

### 2.1 三个 P800 专属坑（已修）

1. **daemon 不能只看到部分卡。** 不能在启动 xprofiler 前 export
   `CUDA_VISIBLE_DEVICES`，否则 daemon 只枚举到 8 张逻辑卡，而 `--xpu=8..15`
   是物理 id，启动时报 `create_debug_master: Network is unreachable`。
   正确做法：daemon 看全部 16 张，训练命令再单独带 `CUDA_VISIBLE_DEVICES=8..15`。
2. **设备顺序必须一致。** 训练原先固定 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，而
   XProfiler 的 `--xpu` 用 xpu-smi/OAM 编号。两者在 8–15 上不一致时，只有
   部分 rank 发出 `cudaProfilerStart`，其余报 `cudaErrorProfilerDisabled`，
   随后 SDPA 报 `unrecognized error code`。
   现在 `launch_sft_llava_ov_mapstyle_dataloader_p800.sh` 改为
   `: "${CUDA_DEVICE_ORDER:=PCI_BUS_ID}"`，profile 脚本统一设 `OAM_ID`，
   daemon 与训练进程的物理卡号一致后 8 张卡都能正常 start。
3. **1 GiB trace buffer 不够。** 该 recipe 3 步窗口就会报
   `dma data out of space`；默认改为 `XPROF_BUFFER=4096`（4 GiB/卡），
   3 步 trace 约 57 MB gzip，4 步约 73 MB。

## 3. 产物

`output/llava_mapstyle_p800_profile/llava_p800_run1_20261125_151235/`：

- `xprofiler.2026-11-25-15-17-13.521.gz`：73 MB，Chrome/Perfetto 可打开
- `xprofiler.report.csv`：198 KB，kernel/API/XPUTX 分节统计
- `report_analysis.txt`、`trace_analysis.txt`：自动分析结果
- `train_stdout.log`、`profile_cmd.txt`：训练日志与完整命令
- 同目录 `cosmos_oss_alignment/.../config.yaml`：本次实际配置
- `output/llava_mapstyle_p800_profile/a800_trace_analysis/`：A800 `rank0_trace.json.gz` 的同口径解析

对照 smoke：`output/llava_mapstyle_p800_profile/smoke8_20261125_150130/`（3 步）。

## 4. 结果

### 4.1 阶段切分（XPUTX Range，8 rank × 4 step）

| 阶段           | 占 range 总时长 |    总时长 | 次数 |
| -------------- | --------------: | --------: | ---: |
| backward       |      **77.34%** | 1219.06 s |   32 |
| forward        |      **22.50%** |  354.63 s |   32 |
| optimizer_step |           0.16% |    2.51 s |   32 |
| dataloading    |           0.01% |    0.09 s |   32 |

`NVTX_SYNC=0`，range 是 CPU 侧边界；backward 约为 forward 的 3.44 倍，
与 recipe 的 `activation_checkpointing.mode=full`（反向重算前向）一致。
dataloading 可忽略。

### 4.2 设备 kernel 分类（8 卡合计，4 个 active step）

| 类别                 |       占比 |    总时长 | 说明                                               |
| -------------------- | ---------: | --------: | -------------------------------------------------- |
| cluster_unnamed      | **57.57%** | 1824.78 s | 未符号化的 cluster 核，GEMM/conv 主体              |
| strided_copy         |      8.20% |  259.82 s | FSDP all-gather copy-out / mRoPE 切片              |
| layout/cast          |      7.05% |  223.47 s | `chunk_cat_cast`、`transpose_0213`、`cluster_cast` |
| gemm(xblas)          |      4.67% |  147.89 s | 已符号化的 `xblas fc_bf16`                         |
| elementwise          |      4.12% |  130.66 s | `tensor_calc_basic` 等                             |
| reduce_scatter       |      3.56% |  112.88 s | XCCL 梯度归约                                      |
| all_gather           |      3.19% |  101.01 s | FSDP 参数 all-gather                               |
| norm                 |      2.79% |   88.38 s | RMSNorm 前后向                                     |
| broadcast/other-comm |      1.80% |   56.99 s |                                                    |
| attention            |      1.21% |   38.25 s | 显式 attention 名称；SDPA 主体可能落在 cluster     |
| rope                 |      0.57% |   18.15 s |                                                    |
| other                |      5.16% |  163.52 s |                                                    |

汇总：

- **通信（all_gather + reduce_scatter + broadcast + all_reduce）：约 8.55%**
- **矩阵/cluster（cluster_unnamed + gemm）：约 62.24%**
- 布局/搬运（strided_copy + layout/cast）：约 15.25%

### 4.3 设备占用

- 8 张卡 busy%（sdnn+cluster 区间并集）：95.92%–99.92%，平均 **98.77%**
- 设备 span：214.55–224.36 s
- kernel 时长之和 / span ≈ **1.82×**，说明 `dur` 含排队/重叠，绝对占比只能
  作上界。
- profiled step 墙钟约 54 s，而正式基线是 4.604 s/step，profiler 开销约
  **11.7×**。绝对值不可用于性能比较，只用占比。

### 4.4 与 A800 的对照

A800 使用同一 recipe 与 torch.profiler，窗口为 step 9–11（A800 记录称 9–12）；
P800 数据为历史基线配置。A800 的 `rank0_trace.json.gz` 用
`tools/torch_trace_report.py` 按同一分类重算。A800 原记录为
55.7/18.5/17.9/4.4/3.5；差异来自 layout/copy 与 elementwise 的归并方式，
不超过 4 pp。

| 指标             |    P800（XProfiler） |   A800（torch.profiler） |
| ---------------- | -------------------: | -----------------------: |
| 正式基线         |         4.604 s/step |             1.245 s/step |
| 采集时 step 墙钟 | ~54 s（开销 ~11.7×） | 0.92–0.99 s（开销 ~10%） |
| 设备忙/占用      |          98.77% busy |          83.9–89.3% busy |
| 通信占比         |  **约 8.55%** kernel |        **54.83%** (NCCL) |
| 矩阵/GEMM        |        **约 62.24%** |                   18.21% |
| 布局/搬运        |            约 15.25% |                   13.93% |
| elementwise/norm | 6.91%（4.12 + 2.79） |                    4.56% |
| attention        |                1.21% |                    3.05% |
| optimizer        |       0.16%（range） |                    4.68% |

解读（需带 §5 的口径限制）：

- A800 的 step 主要耗在 **NCCL 集合通信等待**（71% wall），GEMM+attention 只有约 22%。
- P800 的 kernel 时间主要耗在 **cluster 计算核 + 布局/搬运**，通信只约 8.5%；
  设备 busy 98.8%，不是空闲等数据。
- 因此 3.7× 差距更像是 **P800 的 GEMM/conv 有效吞吐 + layout/copy 开销**，
  而不是 dataloading（两端都 <2%）或 P800 侧集合通信等待。
- backward 占 77%，与 full activation checkpointing 的重算一致；这是 P800
  下一个最值得量化的优化方向（例如 selective AC），但会改变显存/配置，
  需单独 A/B，不能直接替换基线。

## 5. 口径限制

- `report.csv` / trace 的 kernel `dur` **包含等前置集合通信的排队时间**；
  Edge 分析里该放大系数约 1.58×，本次约 1.84×。百分比只能用于相对排序，
  绝对占比是上界。
- `--sync` 会做多设备 host 侧同步，且本 recipe 各 rank 样本长度差异大，
  profiler 下墙钟被放大到 ~54 s/step。正式性能仍以
  `llava_mapstyle_report.py` 的无 profiler 窗口为准。
- 本次 NVTX range 用 `synchronize=false`，阶段边界是 CPU 侧；阶段占比
  用于粗分，不用于微秒级归因。
- `cluster_unnamed` 是未符号化核，包含 GEMM/conv，也可能包含 SDPA 主体；
  不能把它全部叫作 GEMM。已符号化的 `xblas fc_bf16` 另列。

## 6. 下一步建议

> 以下是首轮 profile 后的建议；其中 1–3 项的执行结果见 §7。

1. **降低 profiler 扰动**：用 `xprofiler -t` 时间模式（不用
   `cudaProfilerStart`、不用 `--sync`）抓 10–20 s 稳态窗口，和本次占比交叉验证。
2. **验证 attention 后端**：当前 recipe 强制 `sdpa`。Qwen3-VL 的默认
   `cosmos` 后端可能落到 XPU flash 路径；做一次同配置 A/B（profile + 无
   profiler 各一次），确认是否能减少 cluster/layout 时间。
3. **拆分 backward**：用 `NVTX_SYNC=1` 的单步窗口确认 full AC 的重算占比；
   再评估 selective AC 的收益与显存代价。
4. **layout/copy 优化**：`strided_slice_copy2d` + `chunk_cat_cast_2d` +
   `transpose_0213` + `cluster_cast` 合计约 15%，优先看 FSDP all-gather
   copy-out 与 SDPA heads-first 布局能否融合。

## 7. 追加实验（2026-11-25）

### 7.1 时间模式交叉验证

`xprofiler -t 10` 在 step 3 后启动，8 卡 10 s 窗口：99.95% busy，cluster 99.64% /
sdnn 0.36%。时间模式只给硬件引擎聚合，不给 per-kernel/NCCL 分类；它确认设备几乎
一直忙、窗口处于稳态，但不能替代 daemon 模式的分类。窗口内 step 4 墙钟 14.5 s
（约 3× 开销），远低于 `--sync` 的 ~12×。

产物：`output/llava_mapstyle_p800_profile/time_smoke_20261125_183321/`

### 7.2 Attention backend A/B

同数据、同 seed、24 步，仅 `model.config.policy.attn_implementation` 不同：

| 配置         | s/step | samples/s | 峰值 GiB | loss vs sdpa                 |
| ------------ | -----: | --------: | -------: | ---------------------------- |
| sdpa（基线） |  4.604 |     1.737 |    23.59 | n/a                          |
| cosmos       |  4.545 |     1.760 |    23.59 | mean \|Δ\| 0.0087，max 0.063 |

约 -1.3%，在 run-to-run 噪声内；且逐 rank loss 轨迹已偏离。不作为 drop-in
优化，保留 sdpa 基线。

### 7.3 AC / FSDP reshard A/B

24 步、取 step 9–24；同数据/seed；逐 rank loss 与基线比较：

| 配置                           |    s/step | samples/s | 峰值 GiB |            相对基线 | loss 差 |
| ------------------------------ | --------: | --------: | -------: | ------------------: | ------: |
| full AC + sharded（基线）      |     4.604 |     1.737 |    23.59 |                 n/a |     n/a |
| AC=none                        |     4.200 |     1.905 |    43.41 |       -8.8% / +9.6% |     0.0 |
| `FSDP_NOSHARD_ALL=1` + full AC |     3.891 |     2.056 |    34.66 |     -15.5% / +18.4% |     0.0 |
| `FSDP_NOSHARD_ALL=1` + AC=none | **3.484** | **2.296** |    57.01 | **-24.3% / +32.2%** |     0.0 |

- `FSDP_NOSHARD_ALL=1` 让 FSDP unit 在 forward 后不 reshard，跳过 backward
  的 re-all-gather（日志 `released=64`），数学中性；代价是每 rank 保留一份
  未分片参数（实测 +11–14 GiB）。
- AC=none 去掉重算，本 recipe 下 loss 逐位一致；代价是激活显存（实测 +19.8 GiB）。
- **两者都是显式配置/显存变更的候选，不是现有基线的“同配置优化”**。若采纳，
  需要新建基线并重新做 A800 对照；80 GB A800 上 57 GiB allocated 仍有
  headroom，但 reserved 峰值必须实测。
- 日志：`output/llava_mapstyle_p800_ac_ab/`、`output/llava_mapstyle_p800_layout_ab/`。
- **2026-11-25 已把 `FSDP_NOSHARD_ALL=1 + AC=none` 设为 P800 默认**；
  2026-11-26 又叠加 `FAST_MATH=1` 与 vision 三件套。本文 §4 与 §7.1 的 profile
  是在历史基线（full AC + sharded）上采集的；默认配置的剩余瓶颈需要在新的
  配置上重新 profile。

### 7.4 结论更新

- P800 的瓶颈是 **cluster 计算 + layout/copy**，不是集合通信；A800 相反，
  主要等 NCCL。3.7× 差距主要来自 P800 侧计算/布局有效吞吐。
- 最高价值的数学中性杠杆：`FSDP_NOSHARD_ALL=1`（单独 -15.5%），再叠加
  AC=none（合计 -24.3%），以及 2026-11-26 的 COMM_OPT（fast RMS + BKCL 8，
  再 -13.2%，loss 0.0）。attention 后端切换不值得。
- 默认配置已重新 profile：LLM 占可测模块 forward 的 94%、视觉塔 6%；
  layout/copy 13.95%（`chunk_cat_cast` 5.33%、`transpose_0213` 4.24%）。
- 代码级评估已完成：`chunk_cat_cast` 属 FSDP2 reduce-scatter copy-in，
  `transpose_0213` 实测约 0.1% wall，均不能作为优先项（optimization.md
  §4.3/§4.5）。后续方向是通信/all-gather 与 A800 复测；若 57 GiB 不可接受，
  用 selective AC 折中。

### 7.5 默认配置重新量化（2026-11-25）

- `newdef_profile`：cluster 61.00%，通信 7.37%，layout/copy 13.95%；
  单项 `chunk_cat_cast` 5.33%、`transpose_0213` 4.24%、`strided_slice_copy` 2.45%、
  `cluster_cast` 1.58%。`FSDP_NOSHARD_ALL` 把 strided copy 从 8.20% 压到 2.45%，
  但 chunk/cat 与 transpose 占比上升，layout 总量只从 15.25% 降到 13.95%。
- `module_profile3`：forward 152.44 s、backward 245.41 s（1.61×）；
  `language_model` 120.32 s（占 forward 78.9%），`visual` 7.61 s（5.0%），
  `lm_head` 0.10 s。可测子模块中 LLM 94%、视觉塔 6%。
- per-layer `self_attn`/`mlp` 的 forward hook 在 FSDP2 下只得到 ~0.02 s 的近零
  范围，`torch.cuda.Event.elapsed_time` 在 P800 返回 0；LLM 内部拆分尚不可靠。
- 产物：`output/llava_mapstyle_p800_profile/newdef_profile_20261125_205557/`、
  `output/llava_mapstyle_p800_profile/module_profile3_20261125_211720/`。
- `XPYTORCH_RUN_ENHANCE=1` 在 fast-math 默认上 24 步 3.3968 vs 3.3977，
  loss 逐位一致，无收益，未采用。
- 2026-11-26 起默认增加 `FAST_MATH=1`（四件套）、PR #39 vision 三件套
  （`VISION_THREE_PIECE=1`）、loss-exact 的 `COMM_OPT=1`（fast RMS + BKCL 8）
  与 `REDUCE_BF16=1 XBLAS_BF16=1`，当前默认 **2.079 s/step**（500 步 epoch）。
  本文 §4、§7.1–§7.5 的 profile 采集于 `FAST_MATH=0` 的 3.484 s/step 配置；
  §7.7 已在当前默认配置上重新 profile，可直接比较。vision 归因见
  optimization.md §4.6.1，通信复测见 §7.6。
- 代码级负结果见 [`llava_ov_mapstyle_p800_optimization.md`](./llava_ov_mapstyle_p800_optimization.md) §4.3。
- 补充测量：`chunk_cat_cast_2d` 来自 FSDP2 `foreach_reduce_scatter_copy_in`，
  不是模型级 chunk/cat；Qwen3-VL GEMM 实测 106–113 TFLOPS，P800 峰值 118.8，
  cluster 基本无软件余量。wall-time 校准：SDPA 转置约 0.1%、SiLU 约 0.76%、
  FSDP chunk_cat 实测约 0.95%（0.36 GiB/call、0.75–0.95 ms、约 41 call/step）；
  trace 占比主要含排队，不能直接当可回收空间。
- FSDP copy-in overlap 补丁（`tools/fsdp_rs_overlap.py`）loss 0.0，但 24 步
  3.4878 vs 默认 3.4846，无稳态收益。详见 optimization.md §4.5。

### 7.6 通信瓶颈复测（2026-11-26）

§7.5 的 trace 把通信记为 7.37%，但 collective 的等待、FP32 staging/copy-in
不在 kernel 时间里；`NOSHARD_ALL + AC=none` 之后梯度 reduce-scatter 才是主
瓶颈。隔离 A/B（24 步、step 9–24）：

| 配置                                           |      s/step |                           loss |
| ---------------------------------------------- | ----------: | -----------------------------: |
| 上一版默认（vision 三件套）                    | 3.376–3.377 |                            n/a |
| + fast RMS + BKCL 8（FP32 reduce，上一版默认） | 2.928–2.931 |                            0.0 |
| + `fsdp_reduce_dtype=bfloat16`                 | 2.566–2.572 |        mean 0.0054 / max 0.054 |
| 上述 + fast RMS + BKCL 8                       | 2.130–2.132 |                           同上 |
| 上述 + `XBLAS_GEMM_COMPUTE_TYPE=bf16`          | 2.083–2.085 | 24 步 mean 0.0046 / max 0.0339 |
| 上述 500 步一个 epoch（当前默认）              |   **2.079** | 500 步 MAE 0.0022 / max 0.0270 |

`BKCL_MAX_CLUSTERS=16` init 失败，`BKCL_PCIE_TOPO=1`/XFA/AdamW 无收益；
`torch.compile` 被 XMLIR 的 `empty_decorator` 包装阻断。500 步 epoch 验证
（loss MAE 0.0022、末 50 步 +0.0004、r=0.9993）后，BF16 reduce + XBLAS 已设为
默认。详见 optimization.md §4.7 与 §4.9。

### 7.7 2.079 s/step 栈重新 profile（2026-11-26）

设备 0–7（`DEVICE_ORDER=PCI_BUS_ID`；OAM_ID 在 0–7 上 daemon 初始化失败），
12 步、`--sync`、4 GiB 缓冲。产物：
`output/llava_mapstyle_p800_profile/newstack_2.08c_20261126_205346/`。

内核分类（8 卡总 22.75 s）：

| 类别                       |       占比 | 说明                                                                                      |
| -------------------------- | ---------: | ----------------------------------------------------------------------------------------- |
| communication              | **43.06%** | all_gather 22.59%（238 次，约 20/step）、reduce_scatter 18.51%（64 次）、all_reduce 1.44% |
| gemm(xblas)                |     17.80% |                                                                                           |
| other                      |     12.97% |                                                                                           |
| elementwise                |     10.92% |                                                                                           |
| strided_copy + layout/cast |      8.87% |                                                                                           |
| norm                       |      4.09% |                                                                                           |
| attention + rope           |      2.30% |                                                                                           |

- 设备平均 busy 仅 **36%**（span 7.71 s，busy 2.7 s/卡）；host launch 约 9.4 万次/rank，
  mean gap 81 µs、p99 411 µs、max 137 ms。说明通信/等待仍占大头。
- `FSDP_NOSHARD_ALL` 日志为 `units=64 released=64`，但每步仍有约 20 次
  all_gather；把 `reshard_after_forward=False` 提前到 `fully_shard` wrap 时
  也没有收益（24 步 2.105 vs 2.084），所以 all-gather 更可能来自 FSDP
  优化器/参数 unshard 周期，而不是 forward 的 reshard 策略。该试验已回退。
- NVTX range（4 步 × 8 rank）：backward 28.33 s、forward 24.59 s、
  language_model 17.64 s（嵌套）、optimizer_step 2.52 s、visual 2.02 s。
  内核时间线（XPU0）显示每步一次约 136 ms 的大 all_gather + 若干小 gather，
  随后约 1.4 s 计算、约 133 ms reduce_scatter、约 52 ms Adam，优化器后又
  出现下一次 forward 的约 136 ms all_gather。
- 负结果：给所有 FSDP unit 加 `set_reshard_after_backward(False)`，24 步
  **1.379 s/step（-33.8%）、5.80 samples/s、57.64 GiB**，但 step 1 后 loss
  逐步偏高（mean |Δ| 0.148、max 0.477）。原因是 optimizer 更新 sharded
  参数，forward 读到未重新 gather 的旧 unsharded 副本；FSDP2 文档说明该
  开关用于 gradient accumulation，不适用于每步 optimizer 更新。该改动已
  回退，不能采用；现有 FSDP2 + sharded optimizer 下这次 all_gather 是
  正确性所需。
- 下一步：只能尝试异步/重叠 unshard（例如 optimizer 期间预取下一步参数）
  或改变参数/优化器所有权；直接删除不可行。

## 8. 复现命令

```bash
cd /home/cosmos3/cosmos-framework
export DATASET_PATH=/home/cosmos3/LLaVA-OneVision-ai2d-gpt4v
export MODEL_PATH=/home/cosmos3/Qwen3-VL-8B-Instruct
export PROFILE_ROOT=$PWD/output/llava_mapstyle_p800_profile
export XPU_DEVS=8,9,10,11,12,13,14,15
MAX_ITER=12 PROFILE_FREQ=12 PROFILE_WARMUP=0 PROFILE_ACTIVE=4 \
NVTX=1 NVTX_SYNC=0 XPROF_SYNC=1 XPROF_BUFFER=4096 MASTER_PORT=50123 \
bash tools/profile_llava_mapstyle_p800.sh llava_p800_run1
```

分析可单独重跑：

```bash
R=output/llava_mapstyle_p800_profile/llava_p800_run1_20261125_151235
python tools/xprofiler_report.py "$R/xprofiler.report.csv" > "$R/report_analysis.txt"
python tools/xprofiler_trace.py "$R"/xprofiler.*.gz > "$R/trace_analysis.txt"
```

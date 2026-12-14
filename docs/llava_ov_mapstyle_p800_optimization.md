# LLaVA-OneVision map-style：P800 性能优化方向分析

本文只讨论性能优化，不重复适配步骤。适配、启动、save→resume 验收和基线性能
见 [`llava_ov_mapstyle_p800.md`](./llava_ov_mapstyle_p800.md)；原始 trace、
A800 同口径解析和 A/B 明细见
[`llava_ov_mapstyle_p800_profile.md`](./llava_ov_mapstyle_p800_profile.md)。

**Final status（2026-11-26）**：exact-resume 默认 **2.079 s/step、3.848 samples/s、
57.61 GiB**（500 步一个 epoch）。throughput B=2 模式 **5.718 samples/s、40.87 GiB**
（+49%，no exact resume）。下游 ai2d / ScienceQA-IMG 上，B=2 对 B=1 无显著
差异（p=0.118 / p=0.337）；throughput LR 1e-5 最好。一 epoch SFT 仍略低于
base。通信 profile 显示 all_gather 占 22.6%，来自每步 forward 的 unshard；
直接关闭的 1.379 s/step 是无效加速（loss 发散）。开放项：数据/格式混合、
异步/重叠 unshard、参数/优化器所有权。

## 0. 结论先行

历史基线（适配验收用）：8×P800，Qwen3-VL-8B-Instruct，`ai2d(gpt4v)` 4000 行，
**4.604 s/step、1.737 samples/s、23.59 GiB**（step 9–24，不含 checkpoint）。
当前默认（2026-11-26 的 REDUCE_BF16 + XBLAS_BF16 + COMM_OPT 栈）：
**2.079 s/step、3.848 samples/s、57.61 GiB**（500 步一个 epoch，step 9–500）。
当前默认相对 COMM_OPT 默认的 loss MAE 0.0022、max 0.0270（§4.9）。

首轮 profile（历史基线，sharded + full AC）的结论是：**P800 受限的不是集合
通信，而是 cluster 计算与布局/搬运**。`FSDP_NOSHARD_ALL=1` 去掉每步
all-gather，`AC=none` 去掉重算之后，梯度 reduce-scatter 成为主瓶颈。
2026-11-26 的隔离实验里，仅把 reduce dtype 从 FP32 降到 BF16 就 -24%，
再叠加 `BKCL_MAX_CLUSTERS=8` 又 -17%（§4.7）。因此，“3.39 已接近天花板”
的结论只适用于当时的通信配置，已作废。

模块级归因显示：**LLM 占可测模块 forward 的 94%，视觉塔只有 6%**。默认
配置下 layout/copy 仍约 **13.95%**，其中 `chunk_cat_cast` 5.33%、
`transpose_0213` 4.24%。fast-math 四件套已由用户接受并设为默认
（2026-11-26）；PR #39 vision 三件套随后降到 3.376–3.377 s/step（loss 0.0，
见 §4.6）；精确 loss 基线用 `FAST_MATH=0` 回到 3.484 s/step。

补充测量显示，`chunk_cat_cast` 是 FSDP2 reduce-scatter copy-in，不是模型
代码。Qwen3-VL 的 GEMM 已达 106–113 TFLOPS（P800 峰值 118.8 的 89–95%），
cluster 基本是硬件约束。按 wall time 校准后，SDPA 转置约 0.1%、SiLU 约
0.78%、FSDP chunk_cat 约 1.74%。代码级 micro-opt 仍没有值得投入的空间；
通信配置不是：2.08 s/step 的栈已完成 500 步（一个 epoch）收敛验证并设为
默认（§4.9）。长度均衡只再降 4.9%，说明固定的权重工作主导（§4.8）。

已实测候选（24 步、step 9–24、逐 rank loss 对比）。fast-math 是 2026-11-26
用户确认可接受的 math-changing 基线；vision/COMM_OPT 在其上叠加，loss 0.0。
最后一行为 500 步验证后的当前默认。

| 配置                                                    |      s/step |   samples/s | 峰值 GiB |             相对基线 |                        loss 差 |
| ------------------------------------------------------- | ----------: | ----------: | -------: | -------------------: | -----------------------------: |
| full AC + sharded（历史基线）                           |       4.604 |       1.737 |    23.59 |                  n/a |                            n/a |
| AC=none                                                 |       4.200 |       1.905 |    43.41 |        -8.8% / +9.6% |                            0.0 |
| `FSDP_NOSHARD_ALL=1` + full AC                          |       3.891 |       2.056 |    34.66 |      -15.5% / +18.4% |                            0.0 |
| `FSDP_NOSHARD_ALL=1` + AC=none                          |   **3.484** |   **2.296** |    57.01 |  **-24.3% / +32.2%** |                            0.0 |
| 上述 + `FAST_MATH=1`（中间默认）                        | 3.394–3.398 |       2.355 |    57.01 |      -26.3% / +35.6% |         mean 0.005 / max 0.028 |
| 上述 + `COSMOS_QWEN3VL_VISUAL_INDEX=1`                  | 3.380–3.390 | 2.360–2.367 |    57.06 |      -26.6% / +36.1% |                            0.0 |
| 上述 + vision 三件套                                    | 3.376–3.377 |       2.370 |    57.14 |      -26.7% / +36.4% |                            0.0 |
| 上述 + `COMM_OPT=1`（fast RMS + BKCL 8，上一版默认）    | 2.928–2.931 | 2.729–2.732 |    57.14 |      -36.4% / +57.2% |                            0.0 |
| 上述 + `REDUCE_BF16=1`（中间档）                        | 2.566–2.572 | 3.110–3.118 |    57.13 |      -44.2% / +79.3% |  24 步 mean 0.0054 / max 0.054 |
| 上述 + `REDUCE_BF16=1 XBLAS_BF16=1`（当前默认，500 步） |   **2.079** |   **3.848** |    57.61 | **-54.8% / +121.5%** | 500 步 MAE 0.0022 / max 0.0270 |

前 8 行保持**训练语义同配置**（同 global batch、batch 构成、数据顺序、精度、
LR），逐 rank loss 0.0。最后两行是 math-changing，loss 列单独给出。它们都会
改运行时开关和显存。若“同配置”指字面 flag 完全不变，则它们不属于；若指不换
优化问题，则它们正是首选。

2026-11-25 已把 `FSDP_NOSHARD_ALL=1 + AC=none` 固定为 P800 launcher 默认。
2026-11-26 又把 vision 三件套（`VISION_THREE_PIECE=1`）、loss-exact 的
`COMM_OPT=1`（fast RMS + BKCL 8）、`REDUCE_BF16=1` 和 `XBLAS_BF16=1`
固定为 P800 默认；后两者经 500 步一个 epoch 验证。历史基线可用
`AC_MODE=full FSDP_NOSHARD_ALL=0 VISION_THREE_PIECE=0 COMM_OPT=0
REDUCE_BF16=0 XBLAS_BF16=0` 复现。A800 对照仍基于历史基线；launcher 在
非 Kunlun 主机上不启用这些项。

PR #39 的 chunked CE 仍是 opt-in（`CHUNKED_CE=1`）：24 步 -0.62%，但峰值
+1.9 GiB，且梯度不等价，未设为默认，见 §4.6.2。

### 0.1 当前优化项与结果（2026-11-26）

#### 默认开启（P800 launcher；A800 上 XPU-only 项自动跳过）

| 优化项                 | 机制                                                          | 结果                                    |                                       loss | 状态                                  |
| ---------------------- | ------------------------------------------------------------- | --------------------------------------- | -----------------------------------------: | ------------------------------------- |
| `FSDP_NOSHARD_ALL=1`   | 去掉 forward 后 reshard / backward 重新 all-gather            | 3.891（-15.5%），34.66 GiB              |                                        0.0 | 默认                                  |
| `AC_MODE=none`         | 去掉 activation recompute                                     | 与上一项合计 3.484（-24.3%），57.01 GiB |                                        0.0 | 默认                                  |
| `FAST_MATH=1`          | fast SiLU/GELU/div/bf16 rounding 四件套                       | 3.394–3.398（-2.5%）                    |                     mean 0.005 / max 0.028 | 默认（math-changing，已接受）         |
| `VISION_THREE_PIECE=1` | CPU visual index + host vision cu_seqlens + eager vision RoPE | 3.376–3.377（-0.5% 到 -0.8%）           |                                        0.0 | 默认（Kunlun）                        |
| `COMM_OPT=1`           | `USE_FAST_RMS_LAYER_NORM=1` + `BKCL_MAX_CLUSTERS=8`           | 2.928–2.931（-13.2%）                   |                                        0.0 | 默认（loss-exact，Kunlun）            |
| `REDUCE_BF16=1`        | FSDP 梯度 reduce-scatter FP32 -> BF16                         | 单开 2.566–2.572；+COMM_OPT 2.130–2.132 |              24 步 mean 0.0054 / max 0.054 | 默认（math-changing）                 |
| `XBLAS_BF16=1`         | XBLAS GEMM compute type = bf16                                | **2.079（500 步），3.848 samples/s**    | **500 步 MAE 0.0022 / max 0.0270（组合）** | **当前默认（forward math-changing）** |

#### Opt-in（需要显式开启；均未默认）

| 优化项         | 机制                                      | 结果                                |                               loss | 说明                              |
| -------------- | ----------------------------------------- | ----------------------------------- | ---------------------------------: | --------------------------------- |
| `CHUNKED_CE=1` | 只对监督 token 分块算 CE，反向重算 logits | 3.376 上 -0.62%；2.08 栈上仅约 0.2% | mean 0.0031 / max 0.0141（旧基线） | +1.9 GiB；梯度不等价，保持 opt-in |

#### 已排除/受阻

- attention 后端 cosmos vs sdpa：-1.3% 且 loss 漂移，保留 sdpa。
- FC fusion、`XPYTORCH_RUN_ENHANCE`、`XDNN_USE_FASTER_SWISH`、FSDP copy-in overlap、
  GEMM/转置/SiLU 微优化：24 步无稳态收益或风险高。
- `XFA_ACCUM_TYPE/XFA_GEMM_TYPE`、`BKCL_PCIE_TOPO=1`、`optimizer=adamw`：在
  2.13 s/step 上噪声内无收益。
- `BKCL_MAX_CLUSTERS=16`：init 阶段 world communicator 校验失败。
- `torch.compile`：XMLIR `empty_decorator` 包装导致 `wrapped_fn is not a Module
  subclass`，需兼容补丁。
- 异步 checkpoint：P800 不支持 pinned-memory 注册。
- 动态组批：B=2 AC=full 已完成 250 步 epoch：5.718 samples/s（+49%）、
  40.87 GiB、末 50 步 loss 0.5200；但会失去 exact resume，作为独立
  throughput 模式（§4.10，launcher 已提供）。

**已完成（2026-11-26）**：500 步一个 epoch 的默认 vs `REDUCE_BF16+XBLAS`
A/B（loss MAE 0.0022），BF16/XBLAS 已设为默认（2.079 s/step）；长度均衡
-4.9%（不采用）；动态组批 B=2 AC=full 完成 250 步 epoch（5.718 samples/s，
+49%，40.87 GiB，末 50 步 loss 0.5200），独立 throughput launcher 已提供；
AC=none 的 +69% 版本在 step 29 OOM，只适合短测。P0/P1 下游评测已完成：
ai2d test（3088 题）base 83.13%、default 81.87%、throughput 82.42%
（p=0.118）；ScienceQA-IMG（2017 题）base 91.87%、default 90.78%、
throughput 91.13%（p=0.337）；throughput LR 小扫 1e-5 最好（详见 eval.md）。

**下一步**：混入直接 MCQ/短答案数据，让 SFT 超过 base；all_gather 已归因到
每步 forward unshard，`set_reshard_after_backward(False)` 是无效加速
（1.379 s/step 但 loss 发散），只能尝试异步/重叠 unshard 或改变参数/优化器
所有权。

## 1. 优化口径与硬性边界

- 现有基线配置保持不变；优化必须单独 A/B，不能混入基线复现。
- **数学中性**：不改 batch 大小/构成、不改数据顺序、不改有效学习率、不改精度。
  验收要求逐 rank loss 可复现（当前 AC/FSDP 候选为 0.0）。
- **数学变更**：改 packing/微批、改精度、改数据顺序等。即使吞吐更高，也视为
  新的优化问题，必须新建基线并重新验证，不能直接替换。
- **已接受的 math-changing 例外（2026-11-26）**：XPU fast-math 四件套
  （`XDNN_USE_FAST_SWISH/GELU`、`XDNN_FAST_DIV_SCALAR`、
  `XPUAPI_SDNN_BF16_ROUND_MODE=3`）会改变 elementwise/rounding 数值。用户
  明确接受 mean |Δloss| 0.005、max 0.028，作为新的默认基线；它不是
  loss-exact 的同配置优化，精确基线用 `FAST_MATH=0`。
- 性能口径：step 9–24，分母为纯训练循环耗时，排除 checkpoint 保存；数据等待
  单列。使用 [`tools/llava_mapstyle_report.py`](../tools/llava_mapstyle_report.py)。
- 峰值显存同时看 `max_memory_allocated` 与 reserved；A800 80 GB 上必须实测，
  不能只看 P800 96 GB 的结果。

### 1.1 “同配置”的两种含义

- **训练语义同配置（推荐口径）**：global batch、batch 构成、数据消费顺序、精度、
  有效学习率、loss 定义都不变。FSDP reshard 时机、activation recompute、通信调度、
  layout/copy 融合属于实现层；可以算同配置优化，但会改运行时 flag/显存，必须
  单独 A/B 并保证 loss 可复现。
- **字面 flag 完全不变**：只能做代码级/内核级替换，不能改 AC/FSDP 等开关。
  当前已测的 `FSDP_NOSHARD_ALL`、`AC=none` 不满足这一条；它们满足上一条。
- **fast-math 新基线**：四件套会改数值，既不是 loss-exact 同配置，也不是
  改 batch/数据顺序；它是用户单独接受的 math-changing 基线，默认
  `FAST_MATH=1`。

### 1.2 同训练语义下的候选分层

1. **通信/显存调度**：FSDP reshard policy（已测，见 §3.1）。
2. **重算策略**：AC none/selective（已测 none，见 §3.2）。
3. **layout/copy 融合**：代码级，未测，先从 NOSHARD 后的新 profile 取数（§3.3）。
4. **cluster 计算核**：先补模块级归因，再决定是否改 kernel 布局（§3.4）。
5. **通信/运行时**：当前占比低，优先级靠后（§3.5、§3.6）。

## 2. 证据：P800 与 A800 的瓶颈结构相反

P800（XProfiler，4 个 active step，step 8–11）：

- 阶段：backward 77.34%，forward 22.50%，optimizer 0.16%，dataloading 0.01%
- kernel：cluster/矩阵约 62.24%，通信约 8.55%，layout/copy 约 15.25%，
  attention 1.21%，norm 2.79%，elementwise 4.12%
- 设备 busy 平均 98.77%

A800（`/home/rank0_trace.json.gz`，同分类口径，step 9–11）：

- NCCL 54.83%，GEMM 18.21%，layout/copy 13.93%，optimizer 4.68%，
  elementwise/norm 4.56%，attention 3.05%
- 设备 busy 83.9–89.3%

解读：

- A800 的 step 主要花在等 NCCL；GEMM+attention 只有约 21%。
- P800 的通信只约 8.5%，设备几乎一直忙，时间集中在 cluster 核和 layout/copy。
  3.7× 差距更像是 P800 侧有效计算/布局吞吐不足，而不是等数据或等集合通信。
- backward 占 77%，与 `activation_checkpointing.mode=full` 的重算一致；这是
  最直接的优化入口之一。
- 口径限制：kernel `dur` 含前置集合通信排队，本次 kernel 时长之和 / 设备 span
  约 1.82×；百分比用于相对排序，绝对占比是上界。

## 3. 优化方向

本节是 2026-11-25 的方向判断；2026-11-26 的实测结论和最终默认见 §4–§4.10。

### 3.1 P0：FSDP reshard policy（已实测，已设为默认，数学中性）

`FSDP_NOSHARD_ALL=1` 让 FSDP unit 在 forward 后不 reshard，跳过 backward 的
re-all-gather（`cosmos_framework/runtime/manifests/reasoner.py` 的 `FSDP_NOSHARD_ALL` 分支）。
本次日志 `released=64`。

- full AC：3.891 s/step（-15.5%），34.66 GiB
- AC=none：3.484 s/step（-24.3%），57.01 GiB
- loss 与基线逐位一致

这是当前“每 GiB 显存换吞吐”收益最高的一项，且单独使用即可把峰值控制在
35 GiB 左右。当时建议作为 P0 候选单独评审，不要和 AC 改动捆绑上报；
2026-11-25 已设为默认。

### 3.2 P1：Activation checkpointing（none 已实测并设为默认，selective 待测）

- AC=none：4.200 s/step（-8.8%），43.41 GiB，loss 0.0。
- 与 NOSHARD 叠加：3.484 s/step（-24.3%），57.01 GiB。
- `selective` 未测。它可能在“少重算”和“少显存”之间折中；需要把
  `save_ops_regex` 对准 P800 实际的 SDPA/attention op 名，否则会静默退化为
  full。建议先用 NVTX/算子名确认再测。

注意：57 GiB allocated 在 80 GB A800 上仍有 headroom，但 reserved 可能更高；
必须实测。若 57 GiB 不可接受，优先只上 NOSHARD_ALL（34.66 GiB）。

### 3.3 P2：layout/copy（profile 中约 15%）

P800 上可拆的项：

| 算子                     |  占比 | 可能来源                             | 方向                                                         |
| ------------------------ | ----: | ------------------------------------ | ------------------------------------------------------------ |
| `strided_slice_copy2d`   | 8.20% | FSDP all-gather copy-out、mRoPE 切片 | NOSHARD_ALL 已去掉 backward re-gather；再 profile 看剩余部分 |
| `chunk_cat_cast_2d`      | 2.11% | FSDP 参数打包/解包                   | 检查 flat-param/reshard 策略；代码级                         |
| `transpose_0213_cluster` | 2.45% | SDPA heads-first 布局                | BSHD 原生 attention 可去掉，但 cosmos 后端实测无净收益       |
| `cluster_cast_kl3`       | 1.69% | autocast / RMSNorm fp32 边界         | BF16 RMSNorm 会改数值，不作为当前口径下的优化                |

优先级：先用 NOSHARD_ALL 后的新 profile 重新量化，再决定是否值得改代码。
不要直接按 15% 作为可回收上限；其中一部分与计算核重叠/排队。

### 3.4 P2：cluster 计算核（约 62%）

`noname kernel(cluster)` 占 57.57%，已符号化的 `xblas fc_bf16` 只有 4.67%。
当前无法区分 GEMM、conv、SDPA 各自多少。下一步应先补测量，而不是直接改代码：

- 用模块级 NVTX（vision tower / projector / LLM blocks）切分 cluster 时间；
- 对主要 GEMM 形状做 xblas 微基准，和 P800 峰值对比，判断是“硬件峰值不足”
  还是“形状/布局不友好”；
- 若能拿到 XProfiler 的符号化配置，优先把 `noname kernel(cluster)` 拆开。

在没有这层数据前，不建议做 GEMM tile/布局层面的改动。

### 3.5 P3：通信（约 8.5%）

**2026-11-26 更新：本节只适用于历史基线。`NOSHARD/AC` 之后通信确实成为主
瓶颈，见 §4.7：BF16 reduce + BKCL 8 把 3.376 降到 2.13；loss-exact 的
COMM_OPT 也到 2.93。以下保留当时的分析。**

通信不是当时历史基线的主瓶颈。XCCL 调优、C2C/XLink 检查、拓扑重排的上限
有限；只有在 NOSHARD/AC 优化后通信占比上升，或出现链路异常时再投入。
P800 的 `KL_XID_C2C_EVENT` 等链路指标仍应作为环境健康检查，但不要把它当作
4.604 s/step 的主因。

### 3.6 P3：运行时/算子融合

- `torch.compile` 当前关闭；P800 上未验证。后续确认它被 XMLIR 的
  `empty_decorator` 包装阻断（§4.7.2）。若修复兼容性，仍需同时验证编译
  稳定性、loss 0.0 和显存，不要和基线混在一起。
- 自定义融合（RMSNorm、mRoPE、layout cast）只有在 NOSHARD/AC 之后仍是热点
  时才值得投入；先量化再写 kernel。

### 3.7 当前口径下不建议的方向

- 改 `max_batch_size`/pool packing/微批构成：改变全局 batch 与样本顺序，
  不属于“同配置优化”。
- 在 loss-exact 口径下，BF16 reduce / BF16 RMSNorm / 降精度会改变数值，
  loss 不可逐位复现。
- 长度分桶/rank 重排：改变数据消费顺序，属于新优化问题。
- 单纯加卡/改拓扑：不是单机 P800 性能优化。

### 3.8 没有收益的方向

- 数据管道：P800 数据等待 3.9 ms/step（<0.1%），A800 15 ms/step（<2%），
  不是瓶颈。
- 降频/功耗墙：历史基线的时间模式采样显示设备 busy 98.8%，没有空闲证据；
  当前 2.079 栈的 busy 为 36%（profile.md §7.7）。两种情况都不能用时钟现象
  解释 kernel 吞吐差异。

## 4. 代码级归因（2026-11-25，默认配置）

### 4.1 模块级：LLM 占绝对主导，视觉塔很小

一次 active step、8 个 rank 的 XPUTX 模块范围（`module_profile3`）：

| 范围           |   总时长 | 每 rank-step | 说明                       |
| -------------- | -------: | -----------: | -------------------------- |
| forward        | 152.44 s |      19.06 s | 全局前向                   |
| backward       | 245.41 s |      30.68 s | backward / forward = 1.61× |
| language_model | 120.32 s |      15.04 s | 占 forward 的 78.9%        |
| visual         |   7.61 s |       0.95 s | 占 forward 的 5.0%         |
| lm_head        |   0.10 s |       0.01 s | 可忽略                     |

- 在可测量的子模块里，LLM 占 **94%**（120.32 / (120.32+7.61)），视觉塔只有 **6%**。
- 剩余约 16% 的 forward 时间在 embedding、位置编码、FSDP/其他路径。
- 因此代码级优化应集中在 **LLM**；视觉塔即使优化 50%，对整体也只有约 3% 上限。
- 限制：per-layer `self_attn`/`mlp` 的 forward hook 在 FSDP2 路径上只记录到
  ~0.02 s 的近零范围；`torch.cuda.Event` 在 P800 上 `elapsed_time` 返回 0。
  目前无法可靠拆分 LLM 内部的 attention vs MLP，需要 FSDP-aware 钩子或
  在 decoder layer 内部埋点。上表只用粗粒度模块结论。

### 4.2 layout/copy 重新量化（默认配置）

默认配置（`FSDP_NOSHARD_ALL=1 + AC=none`）的 3 步 profile（`newdef_profile`）：

| 类别                  |   占比 | 说明                                               |
| --------------------- | -----: | -------------------------------------------------- |
| cluster_unnamed       | 55.13% | 未符号化 GEMM/conv 主体                            |
| layout/cast           | 11.50% | `chunk_cat_cast`、`transpose_0213`、`cluster_cast` |
| elementwise           |  6.77% | `silu_bwd`、`tensor_calc_basic` 等                 |
| gemm(xblas)           |  5.87% | 已符号化 `xblas fc_bf16`                           |
| other                 |  5.63% |                                                    |
| reduce_scatter        |  4.60% |                                                    |
| norm                  |  4.38% |                                                    |
| strided_copy          |  2.45% |                                                    |
| all_gather            |  2.28% |                                                    |
| attention（显式命名） |  0.56% |                                                    |
| rope                  |  0.26% |                                                    |

汇总（kernel 时间）：矩阵/cluster **61.00%**，通信 **7.37%**，layout/copy **13.95%**。
collective 等待与 FP32 staging 不计入这 7.37%；实际通信成本远高于此，见 §4.7。

单个 layout 算子：

| 算子                     |  默认配置 | 历史基线 | 变化     |
| ------------------------ | --------: | -------: | -------- |
| `chunk_cat_cast_2d`      | **5.33%** |    2.11% | 上升     |
| `transpose_0213_cluster` | **4.24%** |    2.45% | 上升     |
| `strided_slice_copy2d`   | **2.45%** |    8.20% | 大幅下降 |
| `cluster_cast_kl3`       |     1.58% |    1.69% | 持平     |

解读：`FSDP_NOSHARD_ALL` 把 backward re-all-gather 的 `strided_copy` 压下去了
（8.20% → 2.45%），但参数打包/布局的 `chunk_cat_cast` 和 SDPA 的
`transpose_0213` 占比上升，layout/copy 总量只是从 15.25% 降到 13.95%。
**layout 优化没有消失，只是从 copy-out 转移到了 chunk/cat 和 transpose。**

注意：两次 profile 的窗口/样本长度不同，绝对秒数不可直接比较；上表是占比。
`dur` 仍含排队，占比是上界。

### 4.3 代码级尝试与负结果

- **fused RMSNorm / fused RoPE 已经生效**：运行时 `torch_xmlir` 的
  transformers mock 插件已经把 `Qwen3VLTextRMSNorm.forward` 替换为
  `RMSNormFunction.apply`，把 `apply_rotary_pos_emb` 替换为 `FusedRoPEFunc`。
  再设置 `COSMOS_FUSED_RMSNORM=1` / `COSMOS_FUSED_ROPE=1` 没有额外收益。
- **FC 融合无稳态收益**：`XMLIR_ENABLE_FAST_FC=1 +
  XMLIR_ENABLE_LINEAR_FC_FUSION=1`，loss 与基线 128 个 rank-step 全 0.0，
  但 24 步为 3.4845 s/step，默认 3.4846 s/step，差异在噪声内。
- **fast-math 四件套已接受并设为默认（2026-11-26）**：
  `XDNN_USE_FAST_SWISH=1 + XDNN_USE_FAST_GELU=1 + XDNN_FAST_DIV_SCALAR=true +
  XPUAPI_SDNN_BF16_ROUND_MODE=3`。24 步 **3.394–3.398 s/step**（默认
  3.4846，-2.5%），峰值 57.01 GiB；逐 rank loss 相对基线 mean |Δ| 0.005、
  max 0.028（steps 9–24），无 NaN/Inf。用户明确接受这一细微差异，作为新的
  math-changing 基线；它不是 loss-exact 的“同配置”优化。
- **FC 融合仍无收益**：`XMLIR_ENABLE_FAST_FC=1 +
  XMLIR_ENABLE_LINEAR_FC_FUSION=1` 在 fast-math 之外没有额外稳态收益。
- **`XPYTORCH_RUN_ENHANCE=1` 无收益**：在 fast-math 默认上 24 步
  **3.3968 s/step**，默认 **3.3977 s/step**，loss 与 fast-math 默认逐位一致
  （192 个 rank-step 全 0.0）；未采用。
- **per-layer 事件计时不可用**：P800 上 `torch.cuda.Event.elapsed_time` 返回 0；
  FSDP2 模块上的 forward hook 只得到近零范围。LLM 内部拆分需要新的埋点方式。

### 4.4 代码级方向的最终判断

1. **SDPA `transpose_0213`**：trace 4.24%，实测 wall **约 0.1%**；**关闭**。
2. **SiLU/MLP**：trace 2.19% + elementwise 6.77%，实测 SiLU fwd+bwd 约
   **0.76% wall**；数学精确的 fused SwiGLU 上限也很小，**不作为优先项**。
3. **FSDP `chunk_cat_cast_2d`**：trace 5.33%，实测 8B 梯度 copy 约
   **1.70% wall**；且属 FSDP2 reduce-scatter copy-in，只能改 FSDP/PyTorch
   内部，**风险高、上限低**。
4. **cluster 计算核**：GEMM 106–113 TFLOPS，已到 P800 峰值 89–95%；**关闭**。
5. **剩余 `strided_slice_copy2d`**：trace 2.45%，但同类 copy microbench 也在
   毫秒级；继续定位的收益预计 <1%，**不作为优先项**。

**结论：当前没有值得投入的代码级 micro-optimization。** 若还要继续，只能动
FSDP/PyTorch 的 reduce-scatter/collective 实现，预期上限 <2%，工作量和风险
都不成比例。

### 4.5 补充测量：chunk_cat 来源与 GEMM 峰值

**`chunk_cat_cast_2d` 不是模型代码。** 它来自 FSDP2 的
`foreach_reduce_scatter_copy_in`（`torch/distributed/fsdp/_fully_shard/_fsdp_collectives.py:644`），
作用是把未分片梯度打包进 reduce-scatter 输入。也就是说，5.33% 是 FSDP2
集合通信的 copy-in 成本，不是在模型里少写一个 `chunk/cat` 就能去掉的。
可动的只有 FSDP 内部：更大的 reduce-scatter 分组、融合 reduce-scatter，
或换 collective 实现；这些都需要改 PyTorch/XPU 侧，工作量和风险都高。

**GEMM 已接近 P800 峰值。** 用 `torch.mm` 在单卡 P800 上测 Qwen3-VL-8B 的
bf16 形状（`tools/llava_gemm_microbench.py`）：

| 形状                       | TFLOPS | 占 8192³ 峰值 |
| -------------------------- | -----: | ------------: |
| T1024 q_proj (4096×4096)   |  102.6 |           86% |
| T1024 k/v_proj (4096×1024) |   95.7 |           81% |
| T1024 gate/up (4096×12288) |  112.8 |           95% |
| T1024 down (12288×4096)    |  106.1 |           89% |
| T2048 gate/up              |  113.1 |           95% |
| T2048 down                 |  112.6 |           95% |
| 8192³ peak probe           |  118.8 |          100% |

主 MLP/attention 投影在 106–113 TFLOPS，已到峰值的 89–95%；T512 的
k/v_proj 只有 66 TFLOPS，但 N=1024 的小投影在总 FLOPs 中占比很低。
**cluster 55% 基本是硬件峰值约束，没有可观的 GEMM 软件余量。**

**FSDP reduce-scatter copy-in 也做了实测与 overlap 尝试。** 探针
（`tools/fsdp_rs_probe.py`）显示每次 copy 是 11 个 tensor、bf16、0.36 GiB、
0.75–0.95 ms。按 8B 参数约 41 次/step，合计约 **33 ms（~0.95% wall）**。
把 copy-in 移到 reduce-scatter stream 的补丁（`tools/fsdp_rs_overlap.py`）
后，loss 与基线 128 个 rank-step 全 0.0，但 24 步为 **3.4878 s/step**，
默认 **3.4846 s/step**，没有稳态收益。这说明 copy/RS 已在现有调度和同一
cluster 引擎下被隐藏或互相竞争，软件重叠没有空间。

**把 trace 占比换算成 wall time 后，layout/elementwise 的可回收空间很小。**
单卡 P800 微基准（`tools/llava_transpose_microbench.py`、
`tools/llava_elementwise_microbench.py`）：

| 项目                           |       实测 | 占 3.394 s/step（fast-math 默认） |
| ------------------------------ | ---------: | --------------------------------: |
| QKV/输出 BHSD↔BSHD 转置，36 层 | 2.9–4.0 ms |                    **0.08–0.11%** |
| SiLU fwd+bwd，36 层，S=2048    |    26.6 ms |                         **0.78%** |
| FSDP chunk_cat，8B bf16 梯度   |    59.1 ms |                         **1.74%** |

trace 里 `transpose_0213` 4.24%、`silu_bwd` 2.19%、`chunk_cat_cast` 5.33% 的
占比主要是 **kernel `dur` 含排队/重叠**，不是 wall time。实际可回收上限合计
约 2.6%，而且 chunk_cat 还是 FSDP2 内部 copy-in，不能简单删掉。

结论：

- 原 P0“改模型 chunk/cat”不成立；`chunk_cat` 属 FSDP2 reduce-scatter copy-in，
  全删也只有约 **1.7% wall** 上限。
- 原 P3“GEMM tile/布局优化”基本关闭；GEMM 已到峰值 89–95%。
- SDPA 转置的 trace 4.24% 是排队假象；实测只有 **0.1% wall**，不值得为它做
  BSHD 原生 attention。
- fused SiLU/SwiGLU 的理论上限约 **0.8% wall**，不值得高风险定制 kernel。
- **代码级 micro-opt 在 3.376 配置上已接近上限**；FSDP reduce-scatter
  copy-in 实测约 0.95% wall，overlap 补丁无稳态收益。但当时“collective
  方向关闭”只针对 copy-in/overlap，未测 reduce dtype/BKCL；§4.7 表明通信
  配置仍有 -13%（loss-exact）到 -37%（math-changing）的空间。

### 4.6 PR #39（kunlun_dev，已合入）可迁移性评估

已拉取 `origin/kunlun_dev`（7b352c5，Merge PR #39）。该 PR 是同事的
`pre_exp012_llava_ov` 配方优化（`attn_implementation="cosmos"`，
BS14/Pool128/131072 tokens，chunked CE），不是 mapstyle 配方；其数字不能直接
当作 mapstyle 的收益。

| PR 优化                                                                                                              | 机制                                                   | 对 mapstyle 的适用性                                                                                                                                               |
| -------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `COSMOS_QWEN3VL_VISUAL_INDEX=1`                                                                                      | CPU visual index + `index_put` + DeepStack `index_add` | 已移植并实测；24 步 loss 0.0，单独 3.380–3.390 s/step（噪声内）                                                                                                    |
| `COSMOS_QWEN3VL_VISION_HOST_CU_SEQLENS=1`                                                                            | host 预计算 vision cu_seqlens，减少 D2H                | 已移植到 sdpa 路径；24 步 loss 0.0，单项归因被噪声淹没                                                                                                             |
| `COSMOS_QWEN3VL_VISION_ROPE_EAGER=1`                                                                                 | vision 用原始 eager RoPE                               | 已移植并实测；24 步 loss 0.0，单独 3.3793 s/step                                                                                                                   |
| `COSMOS_TORCH_CHUNKED_CE_TOKENS=4096`                                                                                | 只对监督 token 分块算 CE，反向重算 logits              | 已移植并实测（`CHUNKED_CE=1`，opt-in）；-0.62% s/step，但 +1.9 GiB 且梯度不等价，见 §4.6.2                                                                         |
| BS14 / 131072 tokens / Pool128                                                                                       | 动态组批                                               | **不适用**：mapstyle 的 exact resume 要求 `max_batch_size=1`/有序 batch；改大会失去精确续训并改变 batch 构成                                                       |
| `USE_FAST_RMS_LAYER_NORM=1`、`BKCL_MAX_CLUSTERS=8`、`XBLAS_GEMM_COMPUTE_TYPE=bf16`、allocator、`XPUCUDA_GREEDY_INIT` | XPU runtime 开关                                       | 已逐项隔离：BF16 reduce + BKCL 8 + fast RMS + XBLAS bf16 -> **2.08 s/step（-38%）**，见 §4.7；早期 bundle 变慢是 `XFA_GEMM_TYPE=float16`/`FASTER_SWISH` 等混入所致 |
| `XDNN_USE_FASTER_SWISH=true`（unset `FAST_SWISH`）                                                                   | 更快的 SiLU                                            | 2 步 smoke：step2 3.097s ≈ 当前 fast-math 3.099s，无收益；PR 自己记录 500 步在 232 步 stall、grad norm 尖峰，风险高                                                |
| `XFA_ACCUM_TYPE` / `XFA_GEMM_TYPE`                                                                                   | XFA attention 计算类型                                 | **不适用当前 sdpa 路径**；PR 配方用 `cosmos` attention，XFA 才生效                                                                                                 |
| `VLM_SAFETENSORS_PATH` / `LLAVA_OV_LOCAL_DATA_DIR`                                                                   | Nano-VLM 权重 / 离线数据目录                           | 不适用/已有等价物（我们的 `DATASET_PATH` + `LLAVA_OV_LOCAL_DATA_DIR`）                                                                                             |

#### 4.6.1 实测（2026-11-26，24 步 step 9–24）

代码已移植到本工作树：`patch_qwen3_vl_forward`（visual index）、
`patch_qwen3_vl_vision_attention`（sdpa 路径的 host cu_seqlens / eager RoPE）
以及 `hf_model.py` 的 env 开关。mapstyle 用 `attn_implementation=sdpa`，所以
PR 的 cosmos varlen 路径不生效，host cu_seqlens 被适配到 sdpa 的 chunk 规划：
tower 每步只做一次 `grid_thw.cpu()`，27 个 block 不再各自 D2H。

| 配置（均在 fast-math 默认上） |        24 步 s/step |   samples/s | 峰值 GiB | loss 差 |
| ----------------------------- | ------------------: | ----------: | -------: | ------: |
| 无 vision flag（同日复测）    |              3.4039 |       2.350 |    57.01 |     n/a |
| visual-index                  |     3.3799 / 3.3902 | 2.360–2.367 |    57.06 |     0.0 |
| visual-index + host           |              3.3917 |       2.359 |    57.06 |     0.0 |
| visual-index + eager          |              3.3793 |       2.367 |    57.14 |     0.0 |
| 三件套                        | **3.3756 / 3.3770** |   **2.370** |    57.14 |     0.0 |

（192 个 rank-step 逐一对比，loss 差均为 0.0；日志在
`output/llava_mapstyle_p800_pr39_ab/logs/`。）

run-to-run 漂移约 ±0.3–0.6%，单项归因被噪声淹没（host 单独看甚至略慢）；
三件套两次都是最快，因此只把组合固定为默认，不声称单项收益。相对历史
fast-math 默认 3.394–3.398，收益约 **-0.5% 到 -0.8%**；vision 只占 forward
6%，与上限一致。

#### 4.6.2 chunked CE 实测（2026-11-26，24 步 step 9–24）

`COSMOS_TORCH_CHUNKED_CE_TOKENS=4096`（launcher `CHUNKED_CE=1`）已移植，并接入
`enable_fused_weighted_ce` 包装器；非 unpacked CP=1 的组合会直接报错。mapstyle
每个 rank B=1、T=399–1919、监督 token 232–398，所以 4096 实际是“稀疏 CE”
（一次 LM-head GEMM 只算监督 token），不是多 chunk。

| 配置                        |              s/step | samples/s | 峰值 GiB | loss 差（192 rank-step） |
| --------------------------- | ------------------: | --------: | -------: | -----------------------: |
| 上一版默认（vision 三件套） |     3.3756 / 3.3770 |     2.370 |    57.14 |                      n/a |
| + chunked CE 4096           | **3.3544 / 3.3550** | **2.385** |    59.02 | mean 0.0031 / max 0.0141 |

- 吞吐提升 **-0.62%**，两次复现（3.3550 / 3.3544）；峰值 **+1.9 GiB**，来自
  chunked autograd 的 FP32 LM-head 梯度累加器（151936×4096×4B ≈ 2.3 GiB，
  与标准差相符）。
- loss 从 step 1 起就有 1e-4 量级差异（8 个 rank 中仅 1 个逐位相同），24 步内
  mean |Δ| 0.0031、max 0.0141，无 non-finite；幅度小于已接受的 fast-math
  （mean 0.005 / max 0.028），但它是**梯度精度/累加顺序**变化，不是纯
  elementwise rounding。
- 逐步 `clip_grad_norm/global` 与默认差异很大（mean |Δ| 8.35、最大绝对差
  61.0、单步相对差最大 62%），与 PR 自己记录的“grad norm MAE 4.55、r=0.18，
  不能证明梯度等价”一致。
- 结论：**保持 opt-in（`CHUNKED_CE=1`），不设为默认**。若采纳，需先做 500 步
  收敛 + 下游评测；当前 0.62% 的收益不足以承担新的 loss/grad 基线和
  +1.9 GiB 显存。在 §4.7 的 2.08 s/step 栈上，chunked CE 的边际收益缩小到
  约 0.2%（2.0793 vs 2.083–2.085），优先级进一步降低。

结论：

- **vision 三件套已移植并固定为 P800 launcher 默认**（`VISION_THREE_PIECE=1`，
  仅 Kunlun 生效；A800 交接包保持原基线）；24 步逐 rank loss 0.0，
  3.376–3.377 s/step。
- **chunked CE 已评估，保持 opt-in**：24 步 -0.62%（3.3545 vs 3.3756–3.3770），
  但 +1.9 GiB 峰值，且 loss/grad norm 与默认不等价（§4.6.2）。未设为默认，
  需要 500 步收敛 + 下游评测后再决定。
- **动态组批（BS14/Pool128）不要直接搬**：会破坏 mapstyle exact resume，
  属于新的吞吐模式/新基线。
- runtime 开关 bundle 和 FASTER_SWISH 在我们当前 fast-math 默认上没有测出收益，
  且 FASTER_SWISH 有长跑稳定性风险，不采用。

## 4.7 通信栈复测：2.93 s/step loss-exact + 2.08 s/step 默认（2026-11-26）

首轮 profile 把通信记为 7.37%，但那只统计了通信 kernel；collective 的等待、
FP32 staging/copy-in 和 PCIe 拓扑争用不计入 kernel 时间。去掉 all-gather
（`FSDP_NOSHARD_ALL=1`）和重算（`AC=none`）后，**8.8B 参数的梯度
reduce-scatter 成为主瓶颈**。隔离 A/B（24 步、step 9–24、同数据/seed）：

### 4.7.1 loss-exact 分支（当前默认的一部分）

| 配置                                |          s/step |       samples/s | 峰值 GiB | loss vs 上一档 |
| ----------------------------------- | --------------: | --------------: | -------: | -------------: |
| vision 三件套                       | 3.3756 / 3.3770 |           2.370 |    57.14 |            n/a |
| + `COMM_OPT=1`（fast RMS + BKCL 8） | **2.928–2.931** | **2.729–2.732** |    57.14 |        **0.0** |

- `USE_FAST_RMS_LAYER_NORM=1` 单独在 BF16 reduce 上 loss 0.0、吞吐噪声内；
  与 BKCL 组合后在 FP32 reduce 上单独测得 2.928–2.931（launcher 默认复验 2.9285）。
- `BKCL_MAX_CLUSTERS=8` 是主要贡献；`BKCL_MAX_CLUSTERS=16` 在 init 阶段
  world communicator 校验失败，`BKCL_PCIE_TOPO=1` 无额外收益。

### 4.7.2 math-changing 分支（2026-11-26 已设为默认）

| 配置                                       |      s/step |   samples/s | 峰值 GiB |                       loss vs 默认 |
| ------------------------------------------ | ----------: | ----------: | -------: | ---------------------------------: |
| 上述 + `REDUCE_BF16=1`                     | 2.566–2.572 | 3.110–3.118 |    57.13 |            mean 0.0054 / max 0.054 |
| 上述 + `REDUCE_BF16=1` + fast RMS + BKCL 8 | 2.130–2.132 | 3.752–3.755 |    57.13 |            同上（RMS/BKCL 为 0.0） |
| 上述 + `XBLAS_BF16=1`（当前默认，500 步）  |   **2.079** |   **3.848** |    57.61 | **500 步 MAE 0.0022 / max 0.0270** |
| 上述 + `CHUNKED_CE=1`                      |      2.0793 |       3.848 |    59.05 |            chunked 边际收益约 0.2% |

- BF16 reduce：step 1 loss 8/8 逐位一致（forward 未变），step 2 起分叉；
  `fsdp_reduce_dtype` 只改 collective/staging，FSDP 会把结果 cast 回 FP32
  master 再交给 optimizer（`parallelize_vlm.py:174-186`）。
- XBLAS bf16：step 1 起 loss 就不同，属于 forward GEMM 精度变化。
- 24 步组合 loss vs 上一版默认为 mean 0.0046 / max 0.0339（192 rank-step，
  无 non-finite）；500 步（一个 epoch）缩小到 **MAE 0.0022 / max 0.0270**，
  末 50 步均值差 +0.0004、Pearson r=0.9993（§4.9）。
- `XFA_ACCUM_TYPE/XFA_GEMM_TYPE`、`optimizer=adamw`、`BKCL_PCIE_TOPO=1`
  均无收益（2.13 附近，噪声内）；`torch.compile` 被 XMLIR 的
  `empty_decorator` 包装阻断（`...wrapped_fn is not a Module subclass`），
  需要兼容补丁后才能评估。

`REDUCE_BF16=1` 与 `XBLAS_BF16=1` 已基于 500 步验证设为 P800 默认：
2.079 s/step、3.848 samples/s、57.61 GiB，相对上一版默认 -28.8%（§4.9）。
可分别用 `REDUCE_BF16=0` / `XBLAS_BF16=0` 回退。下游评测与 save→resume
复验均已完成：ai2d/ScienceQA 见 eval.md；32 步 resume 的 128 个 rank-step
loss 差 0.0，batch hash 与本地 state 样本一致。

### 4.8 长度均衡实测（2026-11-26，初步）

把 4000 行按 `image_tokens + text_chars/4` 排序，16 个一组（8 rank × 2
worker），组顺序用 seed 42 确定性打乱。组内 T max/mean = **1.007**；随机组
为 1.92。用独立 parquet + `dataloader_train.distributor.shuffle=false`
跑 24 步（与 500 步基线并行在 8–15 卡，吞吐仅作初判）：

| 配置                   | s/step | samples/s | 峰值 GiB | 说明                         |
| ---------------------- | -----: | --------: | -------: | ---------------------------- |
| 上一版默认（COMM_OPT） | 2.9285 |     2.732 |    57.14 | step 9–24                    |
| 长度均衡               | 2.7854 |     2.872 |    53.01 | 并行运行；clean 复测可能略好 |

- 均衡把慢 step 从 **3.41 s 压到 2.94 s**，但下界仍是 **2.66 s**；均值只降
  **4.9%**。说明当前 step 有约 2.66 s 的固定下界，长度相关部分最多约 0.75 s。
- 固定下界来自 8.8B 参数的逐层 GEMM/权重读取，而不是 token 数；因此 token
  级优化（chunked CE、长度均衡）收益都有限。这也解释了为什么 vision/CE
  这类 6% 级模块的优化只有亚百分点。
- 均衡会改变数据顺序和 loss 轨迹，不是 loss-exact；收益不足以抵消新基线
  成本，暂不作为默认。峰值显存下降 4.1 GiB，对大 batch / 80 GB A800 有
  潜在价值。
- 下一步结构性方向：**动态组批（BS14/Pool128）**用更大 batch 摊薄固定的
  权重工作。B=2 已把 samples/s 提高 49%（§4.10），是继续压这个下界的路线；
  但它会失去 exact resume，需要独立 throughput 模式。

### 4.9 500 步（一个 epoch）收敛验证（2026-11-26）

两个配置各跑 500 步，正好覆盖 4000 行一个 epoch。两者使用同数据顺序、
同 seed、同 LR 计划；统计取 step 9–500：

| 指标                   | 上一版默认（COMM_OPT） | 新默认（+REDUCE_BF16 +XBLAS） |
| ---------------------- | ---------------------: | ----------------------------: |
| s/step                 |                 2.9209 |          **2.0791（-28.8%）** |
| samples/s              |                 2.7389 |          **3.8477（+40.5%）** |
| 峰值 GiB               |                  57.14 |                         57.61 |
| loss 1–500 均值        |               0.554431 |         0.554738（+0.000307） |
| loss 51–500 均值       |               0.537306 |         0.537754（+0.000448） |
| loss 451–500 均值      |               0.533744 |         0.534151（+0.000407） |
| 逐 step loss MAE / max |                    n/a |       **0.002243 / 0.027005** |
| Pearson r              |                    n/a |                  **0.999257** |
| 非有限值               |                      0 |                             0 |
| grad norm mean / max   |        10.418 / 105.50 |                10.317 / 86.99 |

- 500 步的 loss 偏差比 24 步更小（MAE 0.0022 vs 0.0046），两条曲线在 50 步后
  基本重合；末 50 步均值差 +0.0004，远小于已接受的 fast-math。
- 吞吐 -28.8%（samples +40.5%）是相对上一版默认；相对历史 4.604 基线为
  -54.8% / +121.5%。峰值只 +0.48 GiB。launcher 默认 24 步复验 2.0844
  s/step、3.838 samples/s、57.61 GiB，与 500 步一致。
- 基于此把 `REDUCE_BF16=1 XBLAS_BF16=1` 设为 P800 默认。下游评测与 32 步
  save→resume 复验均已完成：ai2d/ScienceQA 见 eval.md；128 个 rank-step
  loss 差 0.0（checkpoint/loader 状态机未变）。
- 该 epoch 也确认了固定下界：长度均衡只再降 4.9%（§4.8），token 级优化
  （chunked CE）在 2.08 栈上只有约 0.2%。

### 4.10 动态组批（throughput 模式，2026-11-26）

`PoolPackingBatcher(max_batch_size=2)` + `exact_map_resume=false`，
`require_exact_resume=false`，24 步 step 9–24：

| 模式                               | s/step |         samples/s | 峰值 GiB | exact resume |
| ---------------------------------- | -----: | ----------------: | -------: | ------------ |
| B=1, AC=none（当前默认）           |  2.084 |             3.838 |    57.61 | 是           |
| B=2, AC=none（仅 24 步）           |  2.467 | **6.486（+69%）** |    86.14 | 否           |
| B=2, AC=full（250 步 epoch，稳定） |  2.798 | **5.718（+49%）** |    40.87 | 否           |

- B=2 的 step 时间只比 B=1 多 18%，samples 翻倍，直接验证了“固定权重工作”
  假设（§4.8）。
- **B=2 AC=none 不能长跑**：24 步峰值 86.14 GiB，但 250 步 epoch 在 step 29
  OOM（80.6 GiB allocated + 4.2 GiB 请求，96 GB 卡）。AC=none 只适合短测。
- **B=2 AC=full 已完成 250 步一个 epoch**：2.798 s/step、5.718 samples/s、
  40.87 GiB、无 non-finite；末 50 步 loss 0.5200，默认 one-epoch 为 0.5337
  （同 end LR 5.25e-7）。作为 throughput 模式的新基线。
- 独立 launcher：`examples/launch_sft_llava_ov_mapstyle_throughput_p800.sh`
  （B=2、`exact_map_resume=false`、250 步/epoch、AC=full 默认）。LR 设为
  cycle=250 / warmup=500，使 step 250 的 LR（5.25e-7）与默认 500 步 epoch 的
  step 500（warmup 1000）完全一致，便于按“每 epoch”比较最终 loss。
- loss 不能与 B=1 逐步对比：batch 构成/padding 改变，需要新基线 + 收敛验证。
- exact resume 关闭。loader 的严格游标检查已限定在 `exact_map_resume=True`
  （默认行为不变，13 个 resume 测试通过）。该模式应作为独立 throughput
  recipe/launcher，而不是默认替换。

## 5. 建议路线

1. **P0（已完成）**：`FSDP_NOSHARD_ALL=1` 已设为默认；单独使用为 3.891 s/step
   （-15.5%，34.66 GiB，loss 0.0）。
2. **P1（已完成）**：`AC=none` 已设为默认；组合为 3.484 s/step（-24.3%，
   57.01 GiB，loss 0.0）。该配置的 32 行 save→resume 已复验：40 个
   rank-step 匹配，loss 差 0.0。
3. **P1.5（已完成，2026-11-26）**：`FAST_MATH=1` 四件套设为默认；
   3.394–3.398 s/step（相对 3.4846 约 -2.5%），loss mean 0.005 / max 0.028，
   用户已接受。它是 math-changing 的新基线，精确 loss 基线用 `FAST_MATH=0`。
4. **P2（已完成）**：默认配置已重新 profile；模块级 NVTX 显示 LLM 94% /
   vision 6%，layout/copy 13.95%（见 §4）。
5. **P3（代码级方向关闭；collective 结论已由 P6 修正）**：GEMM 已到峰值
   89–95%；`transpose_0213` 约 0.1% wall、SiLU 约 0.76%、FSDP chunk_cat
   约 0.98% wall。copy-in 移到 RS stream 的 overlap 补丁 loss 0.0，但 24 步
   3.4878 vs 3.4846，无稳态收益。当时只验证了 overlap 补丁，没有隔离
   reduce dtype / BKCL；P6 显示通信仍是最大杠杆。
6. **P4（已完成，2026-11-26）**：PR #39 vision 三件套已移植并固定为 P800
   launcher 默认；随后 loss-exact 的 `COMM_OPT=1`（fast RMS + BKCL 8）再降
   13.2%，当时默认 **2.928–2.931 s/step，loss 0.0**（§4.7.1）；P6 又降到
   2.079。chunked CE 也已
   移植并评估：-0.62%、+1.9 GiB、梯度不等价，保持 `CHUNKED_CE=1` opt-in
   （§4.6.2）；在 2.08 栈上边际收益约 0.2%。
7. **P5**：A800 对照仍基于历史基线；`COMM_OPT`/vision 仅在 Kunlun 生效，
   A800 交接包不变。若要把 fast-math / REDUCE_BF16 新基线推到 A800，
   需要重新做同配置对照（含显存 reserved 峰值）。
8. **P6（已完成 adoption，2026-11-26）**：`REDUCE_BF16=1` 在 3.376 上单独
   -24%（2.566–2.572），叠加 COMM_OPT 后 2.130–2.132；再加 `XBLAS_BF16=1`
   为 **2.079**。500 步一个 epoch 验证：loss MAE 0.0022 / max 0.0270、
   末 50 步 +0.0004、Pearson r=0.9993，已设为 P800 默认（§4.9）。
   32 步 save→resume 也已逐位复验：steps 17–32 共 128 个 rank-step，
   loss 差 0.0，batch hash/local state samples 一致。剩余：下游任务评测。
9. **P7（动态组批已产品化，2026-11-26）**：长度均衡 24 步 2.7854 vs
   2.9285（-4.9%），收益不足以改默认（§4.8）。动态组批 B=2 AC=full 完成
   250 步 epoch：**5.718 samples/s（+49%）**、40.87 GiB、末 50 步 loss
   0.5200（默认 0.5337），独立 launcher 已提供；AC=none 的 +69% 版本在
   step 29 OOM，只适合短测。B=3/BS14 在 96 GB 上预计 OOM。
10. **P8（归因完成，负结果）**：2.079 栈设备内核时间中 communication
    43.06%（all_gather 22.59%、reduce_scatter 18.51%、all_reduce 1.44%），
    gemm 17.80%；设备平均 busy 仅 36%。`FSDP_NOSHARD_ALL` 日志为
    `units=64 released=64`，但每步仍有约 20 次 all_gather。
    NVTX range（4 步 × 8 rank）显示 backward 28.33 s、forward 24.59 s、
    language_model 17.64 s（嵌套）、optimizer_step 2.52 s、visual 2.02 s。
    内核时间线显示每步一次约 136 ms 的大 all_gather 与若干小 gather，随后
    约 1.4 s 计算、约 133 ms reduce_scatter、约 52 ms Adam；优化器后又出现
    下一次 forward 的约 136 ms all_gather。把 `reshard_after_forward=False`
    提前到 `fully_shard` wrap 无收益（24 步 2.105 vs 2.084），已回退。
    **负结果**：`set_reshard_after_backward(False)` 可到 1.379 s/step
    （-33.8%），但 step 1 后 loss 发散（mean |Δ| 0.148 / max 0.477）：
    optimizer 更新 sharded 参数，forward 读到未重新 gather 的 stale
    unsharded 副本。FSDP2 文档说明该开关用于 gradient accumulation，不适用于
    每步 optimizer 更新。该改动已回退；现有 FSDP2 + sharded optimizer 下这次
    all_gather 是正确性所需。后续只能尝试异步/重叠 unshard 或改变参数/
    优化器所有权。
11. **P9（P0/P1 下游评测已完成，2026-11-26）**：
    - ai2d test 3088 题：base 83.13%、default 81.87%、throughput 82.42%，
      default vs throughput McNemar p=0.118；
    - ScienceQA-IMG 2017 题：base 91.87%、default 90.78%、throughput 91.13%，
      default vs throughput p=0.337。
    两个 benchmark 一致：B=2 的 +49% samples/s 没有质量回归。throughput LR
    小扫（ai2d）：1e-5 82.42%、1.5e-5 81.96%、2e-5 80.99%，保持 1e-5。
    两个 SFT checkpoint 均略低于 base，说明一 epoch/长 rationale 对直接 MCQ
    收益不足。详见
    [`llava_ov_mapstyle_p800_eval.md`](./llava_ov_mapstyle_p800_eval.md)。
    下一步：混入直接 MCQ/短答案数据，让 SFT 超过 base。

## 6. 任何优化的验收协议

- 同数据、同 seed、同 4000 行上限、24 步；取 step 9–24。
- 数学中性项：逐 rank loss 必须可复现（当前候选为 0.0）；吞吐/显存同时记录。
  通信项分级：`BKCL_MAX_CLUSTERS`/`USE_FAST_RMS_LAYER_NORM` 要求 loss 0.0；
  `fsdp_reduce_dtype=bfloat16` 和 `XBLAS_GEMM_COMPUTE_TYPE=bf16` 是
  math-changing，按新基线处理（step 1 是否逐位一致可作为归因证据）。
- 数学变更项：新建基线，重新做连续性、loss 和 A800 对照，不能直接替换。
- 报 `s/step`、`samples/s`、数据等待、峰值 allocated、checkpoint 时间（单列）。
- 使用 `tools/llava_mapstyle_report.py` 出数，避免混入 `train_runtime`。

## 7. 参考

- 适配与验收：[`llava_ov_mapstyle_p800.md`](./llava_ov_mapstyle_p800.md)
- 原始 profile / A800 对照 / A/B 明细：
  [`llava_ov_mapstyle_p800_profile.md`](./llava_ov_mapstyle_p800_profile.md)
- 下游 ai2d 评测：[`llava_ov_mapstyle_p800_eval.md`](./llava_ov_mapstyle_p800_eval.md)
- 日志：`output/llava_mapstyle_p800_profile/`、`output/llava_mapstyle_p800_ac_ab/`、
  `output/llava_mapstyle_p800_layout_ab/`、`output/llava_mapstyle_p800_attn_ab/`、
  `output/llava_mapstyle_p800_pr39_ab/logs/`

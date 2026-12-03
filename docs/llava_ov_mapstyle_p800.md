# LLaVA-OneVision map-style P800 适配与验收

本配方在本地 LLaVA-OneVision `ai2d(gpt4v)` Parquet 分片上微调
Qwen3-VL-8B-Instruct，checkpoint 使用同步本地 DCP。streaming 配方保持不变。
P800 启动脚本采用单机 FSDP（默认 8 个 rank）、BF16 计算、FP32 主权重、SDPA、
配方自带的 AdamW 与 activation checkpointing，每个 rank 两个 worker。
exact resume 的默认配置每个 microbatch 使用一个样本。

该默认配置（2026-11-26）组合了 `AC_MODE=none`、`FSDP_NOSHARD_ALL=1`、
fast-math、vision 三件套、`COMM_OPT=1`、`REDUCE_BF16=1` 与 `XBLAS_BF16=1`。
历史上的适配基线使用 full activation checkpointing 与分片参数。

本文覆盖 P800 适配、save→resume 验收、默认与 throughput 性能汇总、下游
评测指引，以及最终产物清单。性能优化分析单独放在
[llava_ov_mapstyle_p800_optimization.md](./llava_ov_mapstyle_p800_optimization.md)。

## 最终状态（2026-11-26）

| 项目                                             | 结果                                                                                                                    |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| Exact-resume 默认配置                            | 2.079 s/step，3.848 samples/s，57.61 GiB（500 步一个 epoch）                                                            |
| 历史适配基线                                     | 4.604 s/step，1.737 samples/s，23.59 GiB                                                                                |
| Save→resume                                      | 32 步测试，第 16 步保存 checkpoint 后恢复到第 32 步；128 个 rank-step 完全一致，loss 差异 **0.0**，batch 与状态采样相同 |
| 下游（ai2d test，3,088）                         | base 83.13%，default 81.87%，throughput 82.42%（default vs throughput p=0.118）                                         |
| 下游（ScienceQA-IMG，2,017）                     | base 91.87%，default 90.78%，throughput 91.13%（p=0.337）                                                               |
| Throughput 模式（B=2，AC=full，无 exact resume） | 2.798 s/step，**5.718 samples/s（+49%）**，40.87 GiB；250 步一个 epoch；两个 benchmark 上与 default 均无显著差异        |
| All-gather 实验                                  | `set_reshard_after_backward(False)` 达到 1.379 s/step，但 loss 发散（使用了过期的未分片参数）；已回滚，不是有效配置     |

未决事项与限制：

- 一 epoch SFT 在两个 benchmark 上都略**低于 base**。要超过 base，需要混入
  直接 MCQ 或短答案数据，或延长训练。这是数据与配方问题，不是 throughput
  回归。
- Throughput 模式是新基线：B=2、250 步/epoch、AC=full，且不做 exact
  resume。它的 loss 不能与 B=1 默认配置按 step 直接比较。
- 在分片优化器下，每步 FSDP all-gather 是结构性的。要移除它，需要
  async/overlap unshard，或改用不同的参数与优化器所有权模型；两者都需要
  不同的训练栈。
- `torch.compile` 被 XMLIR 的 `empty_decorator` 包装阻塞。Chunked CE 为
  opt-in，在 2.08 s/step 的栈上收益很小。
- A800 交接包仍停留在历史基线，未改动。

文档索引：

- 适配与验收（本文）：配置、启动、续训、默认与 throughput 性能、下游汇总。
- 优化分析与完整 A/B 历史：
  [llava_ov_mapstyle_p800_optimization.md](./llava_ov_mapstyle_p800_optimization.md)。
- Profiling 方法与 trace：
  [llava_ov_mapstyle_p800_profile.md](./llava_ov_mapstyle_p800_profile.md)。
- 下游评测 harness 与结果：
  [llava_ov_mapstyle_p800_eval.md](./llava_ov_mapstyle_p800_eval.md)。

产物：

- Exact-resume 启动脚本：
  `examples/launch_sft_llava_ov_mapstyle_dataloader_p800.sh`。
- Throughput 启动脚本：
  `examples/launch_sft_llava_ov_mapstyle_throughput_p800.sh`。
- P0/P1 评测导出的 HF checkpoint：
  `/home/cosmos3/eval_hf/{default,throughput,throughput_lr15,throughput_lr2e}`。
- 评测脚本：`tools/eval_ai2d.py`、`tools/eval_scienceqa.py`、
  `tools/eval_mmstar.py`。
- 主要日志：`output/llava_mapstyle_p800_pr39_ab/logs/`、
  `output/eval_ai2d/`、`output/eval_scienceqa/`。

## 默认配置（2026-11-26）

- `AC_MODE=none`、`FSDP_NOSHARD_ALL=1`、`FAST_MATH=1`、
  `VISION_THREE_PIECE=1`、`COMM_OPT=1`、`REDUCE_BF16=1`、`XBLAS_BF16=1`
  （均为启动脚本默认值，且全部为昆仑专属）。
- 当前吞吐、显存与 A/B 历史：
  见[优化文档 §4.6–§4.10](./llava_ov_mapstyle_p800_optimization.md)。
- AC/NOSHARD/vision/COMM_OPT 开关是 loss 精确的（0.0）。fast-math 组合是
  已接受的、改变数学计算的基线：128 个 rank-step 上平均 |Δloss| 0.005，
  最大 0.028。`REDUCE_BF16`/`XBLAS_BF16` 在 500 步（一个 epoch）上的 loss
  MAE 为 0.0022，最大 0.0270，最后 50 步 +0.0004，Pearson r 0.9993；
  未观察到非有限值（2026-11-26）。
- 回退 BF16/XBLAS 数学改动：`REDUCE_BF16=0 XBLAS_BF16=0` -> 2.928–2.931 s/step。
- 回退到 loss 精确配置：
  `FAST_MATH=0 REDUCE_BF16=0 XBLAS_BF16=0` -> 3.484 s/step。
- 回退到历史基线：
  `AC_MODE=full FSDP_NOSHARD_ALL=0 FAST_MATH=0 VISION_THREE_PIECE=0 COMM_OPT=0 REDUCE_BF16=0 XBLAS_BF16=0`
  -> 4.604 s/step，23.59 GiB。

日志：`output/llava_mapstyle_p800_fastmath_ab/logs/fastmath_perf.log`、
`fastmath_perf2.log`（重复测量）与 `fastmath_default_perf.log`（纯启动脚本
默认值）。loss 精确的运行是
`output/llava_mapstyle_p800_best/logs/default_perf.log`（`FAST_MATH=0`）。
当前默认配置是 `output/llava_mapstyle_p800_pr39_ab/logs/epoch500_optin.log`；
上一版默认是 `epoch500_default.log`。

续训连续性：40 个 rank-step 的一致性在 `FAST_MATH=0` 下验证过。
`FAST_MATH` 只改变逐元素数值，不改变 checkpoint 或 loader 状态。`COMM_OPT`
是 loss 精确且状态中性的；其 24 步 per-rank loss 与 vision 默认配置完全
一致（192 个 rank-step，0.0）。`REDUCE_BF16`/`XBLAS_BF16` 改变优化器轨迹，
但不改变 checkpoint 或 loader 状态。当前默认配置用 32 步运行验证：第 16 步
保存 checkpoint，恢复到第 32 步。第 17–32 步与连续运行在全部
**128 个 rank-step 上一致，loss 差异 0.0**，batch hash 与本地状态采样完全
相同。日志：`output/llava_mapstyle_p800_pr39_ab/logs/` 下的
`resume_ref.log`、`resume_fresh.log` 与 `resume_cont.log`。

## 输入与启动

使用能通过 `torch.cuda` 暴露板卡、并包含本仓库训练依赖的 P800 PyTorch
环境。不要清除 `LD_LIBRARY_PATH`。准备同一 revision 的 Qwen3-VL snapshot
（processor、tokenizer 与全部权重文件）和两个 `train-*.parquet` 分片。
例如在仓库根目录执行：

```bash
export DATASET_PATH=/home/cosmos3/LLaVA-OneVision-ai2d-gpt4v
export MODEL_PATH=/home/cosmos3/Qwen3-VL-8B-Instruct
export OUTPUT_ROOT="$PWD/output/llava_mapstyle_acceptance"
export CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15  # 使用实际分配的卡
mkdir -p "$DATASET_PATH"
revision=7ca5e5bf8b2006d5dfa0549756198474f0897f63
for i in 0 1; do
    f="train-0000${i}-of-00002.parquet"
    curl -fL -C - "https://hf-mirror.com/datasets/lmms-lab/LLaVA-OneVision-Data/resolve/$revision/ai2d(gpt4v)/$f" \
        -o "$DATASET_PATH/$f.part" && mv "$DATASET_PATH/$f.part" "$DATASET_PATH/$f" || break
done
sha256sum "$DATASET_PATH"/train-*.parquet
MAX_ITER=8 SAVE_ITER=100 COSMOS_SKIP_FINAL_CHECKPOINT=1 \
    bash examples/launch_sft_llava_ov_mapstyle_dataloader_p800.sh
```

保存与续训之间，数据和模型产物必须保持不变。loader 校验的是配置的路径与
设置，而不是这些路径下的内容。该模型每个完整训练 checkpoint 约需 98 GiB。
完整训练时应结合该预算选择 `SAVE_ITER`；启动脚本不会清理旧 checkpoint。
示例中的 `COSMOS_SKIP_FINAL_CHECKPOINT=1` 让 8 步 smoke 运行不写
checkpoint。

## Save → stop → resume 验收

map 数据集先建立索引，再分片。带种子的 epoch 置换按 DP rank 与逻辑 worker
切分。只有真正进入 trainer 的 batch 才推进 worker 游标。预取的样本在重启时
重新生成，新 DataLoader 从下一个逻辑 worker 开始，而不是总从逻辑 worker 0
开始。训练子状态与全部 rank 游标文件先写入，之后才发布最新 checkpoint。

受控用例使用前 32 条被接受的真实数据行：8 个 rank 上一个 epoch 内每个
worker 两个样本。第 3 步停止发生在 epoch 边界之前，因此对比能同时覆盖
worker 轮转与回绕。使用新的输出根目录或唯一的运行名。只有被中断的运行写
checkpoint，其余训练设置保持不变。

```bash
launch=examples/launch_sft_llava_ov_mapstyle_dataloader_p800.sh
probe=(trainer.callbacks.mapstyle_probe.enabled=true trainer.callbacks.mapstyle_probe.trace_batches=true)
export DATASET_ROWS=32 COSMOS_SKIP_FINAL_CHECKPOINT=1
RUN_NAME=reference MAX_ITER=8 SAVE_ITER=100 bash "$launch" "${probe[@]}"
RUN_NAME=cut MAX_ITER=3 SAVE_ITER=3 bash "$launch" "${probe[@]}"
ckpt="$OUTPUT_ROOT/cosmos_oss_alignment/vlm_llava_ov_demo/cut/checkpoints/iter_000000003"
RESUME_FROM_CKPT="$ckpt" RUN_NAME=resumed MAX_ITER=8 SAVE_ITER=100 bash "$launch" "${probe[@]}"
python tools/llava_mapstyle_report.py "$OUTPUT_ROOT/logs/reference.log" \
    --resumed "$OUTPUT_ROOT/logs/cut.log" --first 1 --last 3
python tools/llava_mapstyle_report.py "$OUTPUT_ROOT/logs/reference.log" \
    --resumed "$OUTPUT_ROOT/logs/resumed.log" --first 4 --last 8
```

报告要求每个预期的 rank/step 都存在，并校验 worker/epoch/index、batch hash、
LR、per-rank loss，以及采样的本地参数与 Adam 状态。状态采样不是全模型
checksum。默认使用精确比较；若某次单独运行使用了数值容差，必须报告。
支持的续训边界是：拓扑、worker 数、产物与训练设置均不变的完整优化器步。
以下情形不在覆盖范围内：任意 worker RNG 增强、worker/rank 弹性、CP/CFGP、
重排多样本 packing，以及部分累积 checkpoint。续训不要使用
`--deterministic`；该 trainer 模式会在 DCP 加载后重新设置种子。较旧的
LLaVA map-style checkpoint 缺少新的 loader 兼容性签名，不属于 exact-resume
checkpoint。

### P800 验收结果（2026-11-23）

在 8×P800 96 GiB（昆仑栈 PyTorch 2.9.0+cu129，XPU 驱动 5.46.0.0）上，
真实数据中断使用上述 revision 第一个 Parquet row group 的前 32 条被接受
数据行。停止前的 24 个 rank-step 与不间断参考完全一致。全部 40 个
rank-step（第 4–8 步，包含第 5 步的 epoch 回绕）在游标、batch hash、
记录的 LR 与采样的本地模型/Adam 状态上与不间断参考一致。最大绝对 loss
差异为 0.0。同步 DCP 写入耗时 39.93 s，DCP 加载耗时 7.41 s，不含进程、
模型与 loader 初始化。对应的 8 rank 合成读写 smoke 的 48 个 rank-step 全部
一致。Loader 与 DCP 测试通过（分别为 13 个与 4 个）。

日志与一致性 JSON 位于 `output/llava_mapstyle_p800_20261123/logs/`
（`real_cut.log`、`real_resumed.log`、`real_reference.log`、
`real_cut_parity.json`、`real_parity.json`）。

新默认配置在同一批 32 条真实数据上重新验证：40 个 rank-step 一致，最大
绝对 loss 差异 0.0
（`output/llava_mapstyle_p800_best_resume/logs/best_resume_parity3.json`）。

## 性能测量（仅基线验收）

本节记录用于适配验收的基线，不提出也不评估优化。

连续性通过后再做基准测试，测量时关闭 tracing，避免 GPU 到 CPU 的 batch
hash 与状态采样开销。使用默认训练 batch、精度、序列长度上限与 4,000 行
上限。统计窗口排除 warmup。分母是各步最慢 rank 耗时之和减去该 rank 的
同步保存时间。数据等待包含 trainer 的 batch 获取与设备传输。峰值显存是
PyTorch 分配显存，不是整卡占用。DCP 加载时间单列（续训日志中的
`Time spent on checkpoint loading`）。

```bash
DATASET_ROWS=4000 RUN_NAME=performance MAX_ITER=24 SAVE_ITER=100 \
    COSMOS_SKIP_FINAL_CHECKPOINT=1 bash "$launch" trainer.callbacks.mapstyle_probe.enabled=true
python tools/llava_mapstyle_report.py "$OUTPUT_ROOT/logs/performance.log" --first 9 --last 24
```

### 历史基线性能（2026-11-23）

与上述相同的 8 卡拓扑和训练设置，使用完整两分片输入与 4,000 行上限。
统计的第 9–24 步处理了 128 个样本，窗口内没有 checkpoint I/O。

| 指标                              |          测量值 |
| --------------------------------- | --------------: |
| 训练循环时间，第 9–24 步          |         73.67 s |
| 每个优化器步耗时                  |         4.604 s |
| 聚合吞吐                          | 1.737 samples/s |
| 每步最慢 rank 的平均数据等待      |         3.87 ms |
| PyTorch 峰值分配显存（最大 rank） |       23.59 GiB |

原始日志与汇总为同一输出目录下的 `performance.log` 与 `performance.json`，
与一致性日志放在一起。这是历史基线测量，不是相对 CUDA 或 streaming 配方
的加速声明。

### 当前默认配置性能（2026-11-26）

相同的 8 卡拓扑、完整两分片输入与 4,000 行上限。历史行是 24 步
（第 9–24 步）；当前默认行是一个 500 步 epoch（第 9–500 步）：

| 指标                     |        历史基线 |                                                                                        当前默认配置 |
| ------------------------ | --------------: | --------------------------------------------------------------------------------------------------: |
| 每个优化器步耗时         |         4.604 s |                                                                                         **2.079 s** |
| 聚合吞吐                 | 1.737 samples/s |                                                                                 **3.848 samples/s** |
| 最慢 rank 的平均数据等待 |         3.87 ms |                                                                                             4.09 ms |
| PyTorch 峰值分配显存     |       23.59 GiB |                                                                                           57.61 GiB |
| 相对先前配置的 loss      |             n/a | fast-math vs 历史：平均 0.005/最大 0.028；BF16/XBLAS vs COMM_OPT 默认：500 步 MAE 0.0022/最大 0.027 |

当前默认配置是一次配置变更（`AC_MODE=none`、`FSDP_NOSHARD_ALL=1`、
`FAST_MATH=1`、`VISION_THREE_PIECE=1`、`COMM_OPT=1`、`REDUCE_BF16=1`、
`XBLAS_BF16=1`），不是对历史基线的修改。AC/NOSHARD/vision/COMM_OPT 开关
是 loss 精确的。fast-math 组合已于 2026-11-26 明确接受。BF16/XBLAS 数学
改动在成为默认前经过 500 步 epoch 验证（loss 曲线见上）。优化分析与实测
A/B 历史见
[llava_ov_mapstyle_p800_optimization.md](./llava_ov_mapstyle_p800_optimization.md)。

下游质量：ai2d test（3,088 道多选题）base 83.13%、default 81.87%、
throughput 82.42%（default vs throughput McNemar p=0.118）。
ScienceQA-IMG（2,017 题）为 91.87%、90.78%、91.13%（p=0.337）。B=2
throughput 与 B=1 在两个 benchmark 上均无显著差异。Harness、LR 小扫与
注意事项见
[llava_ov_mapstyle_p800_eval.md](./llava_ov_mapstyle_p800_eval.md)。

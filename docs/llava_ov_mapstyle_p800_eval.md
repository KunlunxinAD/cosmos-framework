# LLaVA-OneVision map-style：下游评测（ai2d / ScienceQA，P800）

本文记录 P0/P1 下游评测 harness 的搭建与使用。评测对象是 base、default、
throughput 三个 checkpoint，外加 throughput 的 LR 小扫 checkpoint；指标为
ai2d test 与 ScienceQA-IMG 的准确率。本文同时给出 default（B=1）与
throughput（B=2）的质量对比。

**Final eval status（2026-11-26）**：throughput B=2 与 default B=1 在两个
benchmark 上均无显著质量差异：ai2d test 82.42% vs 81.87%（p=0.118），
ScienceQA-IMG 91.13% vs 90.78%（p=0.337）。throughput 的 LR 小扫以 1e-5
最好，1.5e-5 与 2e-5 均无改善。一 epoch SFT 仍略低于 base，下一步应混入
直接 MCQ 或短答案数据。

## 1. 数据集与指标

- 数据：`lmms-lab/ai2d` **test** split，3088 道多选题（官方 ai2d test）。
- 每题有 `question`、4 个 `options`、`answer`（0-based option index）。
- Prompt：把 options 映射为 A/B/C/D，要求模型只输出正确选项的字母。
  评测解析第一个 A–D 字母，把 `answer` index 映射为字母后算 accuracy。
- 生成：greedy（`do_sample=False`）、`max_new_tokens=8`、bf16、sdpa、
  tokenizer `padding_side="left"`、batch 4。
- 8 卡 round-robin 分片，每卡一个进程，结果写 JSONL 后聚合。

## 2. Harness

脚本：[`tools/eval_ai2d.py`](../tools/eval_ai2d.py)。

```bash
# 首次下载 test split（之后可离线）
HF_ENDPOINT=https://hf-mirror.com HF_HUB_OFFLINE=0 \
python -c "from datasets import load_dataset; load_dataset('lmms-lab/ai2d', split='test')"

# 8 卡评测
mkdir -p output/eval_ai2d/<name>/logs
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python tools/eval_ai2d.py --model-path <hf_dir> --output-dir output/eval_ai2d/<name> \
    --shard-index $i --num-shards 8 --batch-size 4 > output/eval_ai2d/<name>/logs/shard_$i.log 2>&1 &
done
wait
python tools/eval_ai2d.py --model-path <hf_dir> --output-dir output/eval_ai2d/<name> --aggregate
```

## 3. Checkpoint

三个 checkpoint 使用同一 base（`/home/cosmos3/Qwen3-VL-8B-Instruct`）和
同一 4000 行 ai2d 训练集，各训练 **一个 epoch**。DCP 训练完成后经
`export_vlm_dcp.py` 导出 HF（bf16，17 GB）。

| 名称            | 训练配置                                       | DCP                                                    | HF                                      |
| --------------- | ---------------------------------------------- | ------------------------------------------------------ | --------------------------------------- |
| base            | 未 SFT                                         | n/a                                                    | `/home/cosmos3/Qwen3-VL-8B-Instruct`    |
| default         | B=1、500 步、exact resume、当前默认栈          | `/tmp/eval_ckpt/.../default_epoch/iter_500`（已删）    | `/home/cosmos3/eval_hf/default`         |
| throughput      | B=2、250 步、AC=full、no exact resume、LR=1e-5 | `/tmp/eval_ckpt/.../throughput_epoch/iter_250`（已删） | `/home/cosmos3/eval_hf/throughput`      |
| throughput_lr15 | 同上，LR=1.5e-5                                | 已删                                                   | `/home/cosmos3/eval_hf/throughput_lr15` |
| throughput_lr2e | 同上，LR=2e-5                                  | 已删                                                   | `/home/cosmos3/eval_hf/throughput_lr2e` |

- default 在 step 500 的 LR 为 5.25e-7。throughput 使用 cycle=250/warmup=500，
  step 250 的 LR 同为 5.25e-7，两者“一个 epoch 结束时的 LR”一致。
- 两者都训练 4000 行一个 epoch；throughput 每步 2 样本，250 步完成。

导出命令：

```bash
python -m cosmos_framework.scripts.export_vlm_dcp \
  --checkpoint-path <iter_dir> --config-file <run>/config.yaml \
  --output-dir /home/cosmos3/eval_hf/<name> \
  --base-model-path-or-uri /home/cosmos3/Qwen3-VL-8B-Instruct --dtype bfloat16
```

## 4. 结果（3088 题）

| 模型              | 正确/总数 |   Accuracy |   95% CI | Invalid |
| ----------------- | --------: | ---------: | -------: | ------: |
| base              | 2567/3088 | **83.13%** | ±1.32 pp |       1 |
| default（B=1）    | 2528/3088 | **81.87%** | ±1.36 pp |       0 |
| throughput（B=2） | 2545/3088 | **82.42%** | ±1.34 pp |       0 |

配对显著性（McNemar exact）：

| 对比                  | 仅前者对 | 仅后者对 |         p |
| --------------------- | -------: | -------: | --------: |
| default vs throughput |       44 |       61 | **0.118** |
| base vs default       |      132 |       93 |     0.011 |
| base vs throughput    |      117 |       95 |     0.149 |

结论：

- **throughput B=2 与 default B=1 在 ai2d test 上没有显著质量差异**：
  82.42% vs 81.87%，p=0.118。B=2 的 +49% samples/s 未伴随可检测的质量回归。
- 两个 SFT checkpoint 都略低于 base。default 低 1.26 pp，在 0.05 水平显著
  （p=0.011）；throughput 低 0.71 pp，不显著（p=0.149）。这一差距来自一 epoch、
  低 LR、长 rationale 训练数据对直接多选题格式的收益不足或轻微过拟合，不是
  throughput 相对 default 的退化。要让 SFT 超过 base，需要更长训练、混入直接
  MCQ 数据，或调整 prompt 与 LR。
- 两个 SFT checkpoint 的 invalid 均为 0（base 为 1 个），答案格式解析稳定。

### 4.1 LR 小扫（throughput B=2，ai2d test）

固定 B=2、250 步一个 epoch、cycle=250/warmup=500，只改 base LR：

| LR       | 正确/总数 |   Accuracy |   95% CI | Invalid |
| -------- | --------: | ---------: | -------: | ------: |
| **1e-5** | 2545/3088 | **82.42%** | ±1.34 pp |       0 |
| 1.5e-5   | 2531/3088 |     81.96% | ±1.34 pp |       0 |
| 2e-5     | 2501/3088 |     80.99% | ±1.36 pp |       0 |

更高的 LR 没有改善 ai2d。1e-5 最好，1.5e-5 的差异在噪声内，2e-5 下降约
1.4 pp，因此 throughput 模式继续使用 1e-5。

### 4.2 第二个 benchmark：ScienceQA-IMG（2017 题）

- 数据：`lmms-lab/ScienceQA` 的 `ScienceQA-IMG` test split，2017 道带图
  多选题，2–5 个选项（A–E），`answer` 为 0-based index。
- Prompt/生成/分片与 ai2d 相同；脚本：
  [`tools/eval_scienceqa.py`](../tools/eval_scienceqa.py)。

| 模型              | 正确/总数 |   Accuracy |   95% CI | Invalid |
| ----------------- | --------: | ---------: | -------: | ------: |
| base              | 1853/2017 | **91.87%** | ±1.19 pp |       2 |
| default（B=1）    | 1831/2017 | **90.78%** | ±1.26 pp |       0 |
| throughput（B=2） | 1838/2017 | **91.13%** | ±1.24 pp |       0 |

McNemar：

| 对比                  | 仅前者对 | 仅后者对 |         p |
| --------------------- | -------: | -------: | --------: |
| default vs throughput |       16 |       23 | **0.337** |
| base vs default       |       53 |       31 |     0.021 |
| base vs throughput    |       39 |       24 |     0.077 |

结论与 ai2d 一致：**B=2 与 B=1 没有显著质量差异**（p=0.337），throughput
还略高 0.35 pp。两个 SFT checkpoint 都略低于 base：default 低 1.09 pp，在
0.05 水平显著（p=0.021）；throughput 低 0.74 pp，不显著（p=0.077）。

### 4.3 MMStar（尝试但未采用）

`Lin-Chen/MMStar` val（1500 题）也试过：base 在前 32 题只有约 22%。三种
prompt（inline options / direct / 重排 A–D）的预测完全相同。人工检查发现
部分题目与答案键语义歧义较大。该 benchmark 对当前 8B 模型区分度不足，未作为
第二个 benchmark 的主结果，脚本保留在
[`tools/eval_mmstar.py`](../tools/eval_mmstar.py)。

## 5. 解释与限制

- 评测使用导出的 HF checkpoint 与 transformers/sdpa，数值路径与训练栈
  （FSDP2/XPU）略有差异。base/default/throughput 走同一评测路径，因此三者
  之间的比较仍成立。
- 评测覆盖两个 benchmark：ai2d test（域内）与 ScienceQA-IMG（通用科学 MCQ），
  两者结论一致；MMStar 因区分度不足未采用。生产验收仍建议再加一个通用
  benchmark（MMMU、MMStar 官方协议、ChartQA 等）或一套固定 prompt 集。
- SFT 预算只有一个 epoch，结论只覆盖“同预算下 default vs throughput”，
  不代表更长训练后的绝对质量。
- 评测数据/模型路径：`output/eval_ai2d/{base,default,throughput,lr15,lr2e}/`、
  `output/eval_scienceqa/{base,default,throughput}/`；HF checkpoint 在
  `/home/cosmos3/eval_hf/{default,throughput,throughput_lr15,throughput_lr2e}`；
  base 首次评测日志在 `output/eval_ai2d/base/logs/`。

## 6. 下一步

1. ~~throughput LR 小扫~~（已完成：1e-5 最好，1.5e-5/2e-5 无改善）。
2. ~~第二个 benchmark~~（已完成：ScienceQA-IMG 与 ai2d 结论一致）。
3. 若要把 SFT 用于生产，考虑混入直接 MCQ 或短答案数据，避免长 rationale
   格式对多选题的偏移。当前一 epoch SFT 未超过 base。

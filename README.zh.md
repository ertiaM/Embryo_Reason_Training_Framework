# EmbryoReason —— 训练框架

[English](README.md) · **中文**

面向**胚胎延时视频推理**的两阶段训练栈：输入一段胚胎培养延时视频，输出带思维链的判断（`阳性` / `阴性`）。

这个仓库不是 fork，而是一个 *workspace*：把两个上游框架按固定 commit 内置进来，把我们的训练改动直接
应用在源码里，同时把每一处改动以可 review 的 patch 形式放在 [`patches/`](patches/)。我们的 SFT 和 GRPO
结果就是用这棵树跑出来的。

```
                 ┌──────────────────────────────────────────────────────────────┐
  胚胎延时视频 ──┼─▶ 阶段一 SFT        LLaMA-Factory                           │
  + prompt       │      Qwen3-VL + teacher forcing loss                         │
                 │      loss = mean(think CE) + w · mean(answer CE)             │
                 └───────────────────────────┬──────────────────────────────────┘
                                             │ 合并后的 checkpoint
                 ┌───────────────────────────▼──────────────────────────────────┐
                 │  阶段二 GRPO        verl                                      │
                 │      rollout (vLLM) ─▶ 格式严格 + 答案对错的规则奖励          │
                 │      FSDP2 + KL 约束的 advantage 更新                        │
                 └──────────────────────────────────────────────────────────────┘
```

| 组件 | 上游 | 固定 commit | 用途 |
|---|---|---|---|
| [`SFT-main/`](SFT-main/) | [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | [`cabe59a3`](https://github.com/hiyouga/LLaMA-Factory/commit/cabe59a343c89e343dd731798ea21f6fdf9989ca)（2026-06-10） | 阶段一 SFT |
| [`GRPO-main/`](GRPO-main/) | [volcengine/verl](https://github.com/volcengine/verl) | [`638b8ff8`](https://github.com/volcengine/verl/commit/638b8ff84f279e054982f1f4633a546f3c6ced68)（2026-07-20） | 阶段二 GRPO |

两个上游都是 Apache-2.0，各自的 `LICENSE` 保留在子目录里，内置声明见 [`NOTICE`](NOTICE)。

---

## 我们改了什么

下面每一项都是在固定 commit 之上的**本地改动**，unified diff 在 [`patches/`](patches/)，并且已经应用到内置源码里。

### 1. LLaMA-Factory —— teacher forcing 与答案段加权 loss

*patch：[`patches/llamafactory-teaching-forcing.patch`](patches/llamafactory-teaching-forcing.patch)*

问题：我们的 SFT 目标是 `<think>…推理…</think>\n<answer>阳性|阴性</answer>`。推理段占监督 token 的 ~95%，
标准 token 平均交叉熵几乎把全部梯度花在"写推理"上，而真正被打分的答案只有 10~15 个 token。为此加了两个开关：

**a) `teaching_forcing: true` —— 按样本、按 span 归一化的 loss**
（`src/llamafactory/train/sft/teaching_forcing.py`，接线在 `train/sft/trainer.py`）

```
loss_i = (1/|T_i|) Σ_{t∈T_i} CE_t  +  answer_weight · (1/|A_i|) Σ_{t∈A_i} CE_t
loss   = (1/B) Σ_i loss_i
```

- `T_i` = 到 `</think>` **并包含它**的监督 token；`A_i` = 其后的监督 token（换行、`<answer>`、标签、
  `</answer>`、以及 assistant 的 EOS）。
- 两段各自按段长归一化，再对**样本**取平均，因此长推理不会压倒短推理。Trainer 里强制
  `model_accepts_loss_kwargs = False`，让 HF 的梯度累积窗口按样本数而不是按 token 数缩放。
- loss 是**失败即报错**的：某条样本若没有恰好一个被监督的 `</think>`、think 段或 answer 段为空、
  或 `</think>` 之后没有恰好一个完整的 `</answer>`，直接抛 `ValueError`。被截断的样本会让训练当场失败，
  而不是悄悄优化成另一个目标。
- 只有被监督位置的 logits 转 fp32，视频 token 的 logits 不会把显存打爆。

**b) 不加 teaching forcing 时的 `answer_weight: w` —— span 加权的 token 平均 CE**
（`train/trainer_utils.py: answer_weighted_loss_func`）

想在保持标准交叉熵尺度的前提下多压一点答案时，用同一套 `</think>` 掩码给 answer token 乘 `w`，
归一化分母不变。`w = 1.0` 与标准 CE 完全一致；某行找不到 `</think>` 时安全退化为 `w = 1.0`。

**c) 参数校验**（`hparams/finetuning_args.py`、`hparams/parser.py`）

`teaching_forcing` 只在下列条件下允许：stage 为 `sft`、未与 DFT/EAFT/ASFT 叠加、`packing` /
`neat_packing` 关闭、`train_on_prompt: false`、thinking 标签开启、`ignore_pad_token_for_loss` 开启、
`label_smoothing_factor: 0`、且使用标准 SFT Trainer（不是 MCA / HyperParallel / KT）。`answer_weight`
必须是有限非负数。Trainer 还要求 tokenizer 有单 token 的 `</think>`（Qwen3-VL 为 151668），且拒绝与
别的 `compute_loss_func` 或 label smoother 叠加。

**d) Qwen3-VL 多视频 metadata bug 修复**（`data/mm_plugin.py`，`Qwen3VLPlugin`）

上游把 `num_frames` 从 `video_grid_thw[0]` 提到循环外（注释写着 "hard code for now"），又用**消息下标**
`video_metadata[idx]` 取 metadata。只要一条样本里不止一个视频、或视频不是第一个多模态元素，时间戳和帧数
就会张冠李戴，生成错误的 `<t seconds>` 段。我们改成在循环内用视频计数器 `num_video_tokens` 索引两者。

**e) 测试与工具**

- [`tests/train/test_teaching_forcing.py`](SFT-main/tests/train/test_teaching_forcing.py)：纯 CPU，
  与手写的逐段 CE 参考实现（含梯度）在 `w ∈ {0, 0.5, 1, 3, 100}` 上对比；还覆盖不同长度样本的等权、
  左侧 padding、以及缺标签/重复标签/截断样本必须报错。
- [`scripts/audit_teaching_forcing_loss.py`](SFT-main/scripts/audit_teaching_forcing_loss.py)：
  用 torchrun 换入被审计的 Trainer，核对真实 logits、反向缩放和分布式归约后的 loss 与单进程值一致。

用法就是在任意 SFT YAML 里加两行，见
[`SFT-main/examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml`](SFT-main/examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml)。

### 2. verl —— 让 Qwen3-VL 的视频占位符能活着进 vLLM

*patch：[`patches/verl-qwen3vl-video-placeholders.patch`](patches/verl-qwen3vl-video-placeholders.patch)*

Qwen3-VL 会把**一个**视频渲染成多个以时间戳分隔的段：

```
<t1><|vision_start|>pad…<|vision_end|><t2><|vision_start|>pad…<|vision_end|>…
```

vLLM 期望每行 `video_grid_thw` 恰好对应一个 `<|vision_start|><|video_pad|><|vision_end|>`，时间戳由它自己
重新展开。把多段布局直接喂进去，vLLM 只替换第一段，占位符数量与 grid 不再匹配，`get_rope_index` 会走出
`video_grid_thw` 的边界（`IndexError`）——于是每个多段视频都会让 GRPO rollout 直接崩掉。

`GRPO-main/verl/workers/rollout/utils.py` 里新增的 `_merge_qwen3vl_video_segments()` 会把每个视频的整组段（段之间只
隔着时间戳文本 token）合并回一个 `<VS><VP><VE>`；`qwen2_5_vl_dedup_image_tokens` 只在检测到 Qwen3-VL
processor 时调用它，Qwen2/2.5 的行为不变。

合并是刻意贪心的：后一个视频段与当前段之间若只隔了不超过 12 个非特殊 token（`<t seconds>` 时间戳就是
这个形态），就判为同一个视频。因此若两个视频之间只隔一两个词的 prompt 文本，会被错误地并成一个占位符——
这个修复假设每条 prompt 只有一个视频（我们的数据确实如此）；多视频 prompt 需要更严格的间隔判定。
图像段永远不会被改动。

### 3. verl —— 推理协议的规则奖励

*文件：[`GRPO-main/verl/utils/reward_score/embryo_reason_fet.py`](GRPO-main/verl/utils/reward_score/embryo_reason_fet.py)*

verl 的 `reward.custom_reward_function` 钩子要求模块暴露 `compute_score`。我们的实现不只判答案，也判推理协议：

| 输出 | 分数 |
|---|---|
| 格式正确 **且** 答案正确 | `+1.0` |
| 格式正确、答案错误 | `-1.0` |
| 格式错误 | `-1.5` |

"格式错误"被刻意罚得最重：连标签都闭合不了的模型，在推理时也解析不出来。判定为格式正确需要：

1. 恰好一个 `</think>`（开头的 `<think>` 由 Qwen chat template 提供，在 prompt 里而不在 `solution_str` 里，
   因此不要求）；
2. 推理内容非空 —— 除非对无 CoT 的 checkpoint 设置 `REWARD_ALLOW_EMPTY_THINK=1`；
3. 全文恰好一个 `<answer>…</answer>`，且位于 `</think>` 之后；
4. answer 内容严格是 `阳性` 或 `阴性`。

`compute_score` 还会把每次打分（输出、ground truth、判定、分数）以 JSON Lines 追加到
`$REWARD_LOG_DIR/reward_<YYYYmmdd>_<pid>.jsonl`，按进程分文件，多 worker 并发不会互相撕碎。`REWARD_LOG=0`
关闭；`REWARD_LOG_MAX_CHARS` 控制存储输出的截断长度。写日志失败一律吞掉，绝不影响训练。该模块可直接
`python` 运行，自带打分用例表。

接入方式（见 [`GRPO-main/examples/grpo_trainer/run_qwen3vl_embryo_reason.sh`](GRPO-main/examples/grpo_trainer/run_qwen3vl_embryo_reason.sh)）：

```bash
reward.custom_reward_function.path=verl/utils/reward_score/embryo_reason_fet.py
reward.custom_reward_function.name=compute_score
```

---

## 目录结构

```
embryo-reason-training/
├── SFT-main/          内置 LLaMA-Factory @ cabe59a3（+ 我们的 SFT 改动）
├── GRPO-main/         内置 verl         @ 638b8ff8（+ rollout / reward 改动）
├── patches/           每处本地改动的 unified diff，以及重新生成的方法
├── requirements/      sft.txt（阶段一）、rl.txt（阶段二），两者不共用同一环境
├── NOTICE
└── README.md / README.zh.md
```

## 环境要求

```bash
git clone https://github.com/ertiaM/Embryo_Reason_Training_Framework.git
cd Embryo_Reason_Training_Framework
```

两个阶段需要**各自独立的环境**：它们对 `torch` 的版本要求不同，而且只有阶段二需要 vLLM。
[`requirements/sft.txt`](requirements/sft.txt) 和 [`requirements/rl.txt`](requirements/rl.txt) 记录了我们的运行
版本；每个框架自己的依赖声明仍是权威。

```bash
# 阶段一
conda create -n embryo-sft python=3.12 -y && conda activate embryo-sft
cd SFT-main
pip install -e .
pip install -r requirements/metrics.txt -r requirements/deepspeed.txt

# 阶段二
conda create -n embryo-rl python=3.11 -y && conda activate embryo-rl
cd GRPO-main
pip install -e .
pip install -r requirements.txt
pip install vllm==0.8.5.post1
```

## 数据

**阶段一**读在 `SFT-main/data/dataset_info.json` 注册的 ShareGPT JSON：

```json
[{"messages": [
    {"role": "system",  "content": "…"},
    {"role": "user",    "content": "<video>…预测妊娠结局…"},
    {"role": "assistant","content": "<think>…</think>\n<answer>阳性</answer>"}],
  "videos": ["path/to/video.mp4"]}]
```

仓库里注册了 `embryo_reason_sft_demo` 作为两行合成示例——那是演示数据，不是真实临床数据。

**阶段二**读 parquet，每行：

| 列 | 内容 |
|---|---|
| `data_source` | 任意字符串，例如 `embryo_reason` |
| `prompt` | `[{"role": "system"…}, {"role": "user"…}]`；去掉 assistant 轮，`<video>` 保留 |
| `videos` | `[{"video": "<路径>", "nframes": N}]`，与 `<video>` 占位符一一对应 |
| `reward_model` | `{"style": "rule", "ground_truth": "阳性"}` |
| `extra_info` | 自由字段，原样传给 reward 的 `extra_info` |
| `ability` | 自由标签，仅用于日志 |

## 阶段一 —— SFT

```bash
cd SFT-main
llamafactory-cli train examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml
```

`answer_weight` 是 loss 系数，不是梯度范数比例：`1.0` 表示两段归一化后等权；大于 1 加强答案；`0` 只训推理。
建议阶梯式上调（`1 → 2 → 5`）并在留出集上比较；因为两段已经各自按长度归一化，按 token 数比例类推出来的
旧值（如 `100`）在这里过大。

## 阶段二 —— GRPO

```bash
cd GRPO-main
MODEL_PATH=/path/to/stage1/ckpt \
DATA_DIR=/path/to/parquet \
N_GPUS_PER_NODE=4 \
bash examples/grpo_trainer/run_qwen3vl_embryo_reason.sh
```

几个值得知道的默认值：`rollout.n=8`、`response_length=1536`、`prompt_length=32768`（视频前缀很长，剩给回答的
预算不多）、`use_kl_loss` 且 `kl_loss_coef=1e-3`、`lr=1e-7`、FSDP2 并对参数和优化器做 offload。启动脚本会
`unset REWARD_ALLOW_EMPTY_THINK`，因为完整 CoT 的 checkpoint 必须保持推理非空；只有无 CoT 模型才导出它。

## 测试

```bash
# 阶段一 loss，纯 CPU，不需要 checkpoint，也不需要解码视频
cd SFT-main
WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/train/test_teaching_forcing.py

# 奖励打分用例表
python GRPO-main/verl/utils/reward_score/embryo_reason_fet.py
```

## 把改动用到别处

```bash
# 在固定 commit 的干净上游上打补丁
git clone https://github.com/hiyouga/LLaMA-Factory && cd LLaMA-Factory
git checkout cabe59a343c89e343dd731798ea21f6fdf9989ca
git apply /path/to/patches/llamafactory-teaching-forcing.patch

git clone https://github.com/volcengine/verl && cd verl
git checkout 638b8ff84f279e054982f1f4633a546f3c6ced68
git apply /path/to/patches/verl-qwen3vl-video-placeholders.patch
```

[`patches/README.md`](patches/README.md) 写明了这些 diff 是怎么生成的、rebase 之后怎么刷新。

## 许可证

Apache-2.0。内置的两个上游保留各自的许可证与版权声明，我们的改动沿用同一许可，见 [`NOTICE`](NOTICE)。

# EmbryoReason —— 训练框架

[English](README.md) · **中文**

胚胎延时视频推理的两阶段训练栈：先用 LLaMA-Factory 做 **SFT**（teacher forcing），再用 verl 做 **GRPO**（自定义奖励）。

```
SFT-main/     LLaMA-Factory @ cabe59a3，加了 teacher forcing loss
GRPO-main/    verl         @ 638b8ff8，加了 Qwen3-VL 视频修复和自定义 reward
patches/      每处本地改动的 unified diff
```

## 安装

两个阶段需要各自独立的环境。

```bash
git clone https://github.com/ertiaM/Embryo_Reason_Training_Framework.git
cd Embryo_Reason_Training_Framework

# 阶段一 —— SFT
conda create -n embryo-sft python=3.12 -y && conda activate embryo-sft
cd SFT-main && pip install -e . && pip install -r requirements/metrics.txt -r requirements/deepspeed.txt

# 阶段二 —— GRPO
conda create -n embryo-rl python=3.11 -y && conda activate embryo-rl
cd GRPO-main && pip install -e . && pip install vllm==0.8.5.post1
```

实测版本见 [`requirements/sft.txt`](requirements/sft.txt) 和 [`requirements/rl.txt`](requirements/rl.txt)。

## 阶段一 —— SFT

训练目标必须是 `<think>…</think>\n<answer>阳性</answer>` 的形式。把带 `videos` 列的 ShareGPT 文件注册到
`SFT-main/data/dataset_info.json`，然后：

```bash
cd SFT-main
llamafactory-cli train examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml
```

在原版 LLaMA-Factory 之上多了两个开关：

| 选项 | 含义 |
|---|---|
| `teaching_forcing: true` | 按样本计算 `mean(think CE) + w · mean(answer CE)`，两段各自按长度归一化 |
| `answer_weight: w` | 上式中的 `w`（≥ 0）；`teaching_forcing: false` 时改为在普通 token 平均 CE 里给 answer token 加权 |

同时要求 `packing: false`、`train_on_prompt: false`、`enable_thinking: true`、
`label_smoothing_factor: 0`。样本被截断或格式不对会直接报错，而不是悄悄换个目标继续训。

## 阶段二 —— GRPO

parquet 每行需要 `prompt`（system + user，去掉 assistant 轮）、`videos` 为
`[{"video": 路径, "nframes": N}]`、以及 `reward_model.ground_truth` ∈ {`阳性`, `阴性`}。

```bash
cd GRPO-main
MODEL_PATH=/path/to/sft_ckpt DATA_DIR=/path/to/parquet \
bash examples/grpo_trainer/run_qwen3vl_embryo_reason.sh
```

奖励：格式正确且答案正确 `+1.0`，格式正确但答错 `-1.0`，格式错误 `-1.5`（恰好一个 `</think>`、推理非空、
其后恰好一个 `<answer>阳性|阴性</answer>`）。

## 改了什么

- **SFT-main** —— teacher forcing loss、`answer_weight` 加权 CE、参数校验，以及 Qwen3-VL 多视频 metadata
  索引修复。diff 见 [`patches/llamafactory-teaching-forcing.patch`](patches/llamafactory-teaching-forcing.patch)
- **GRPO-main** —— 把 Qwen3-VL 单个视频的多段占位符合并成一个再交给 vLLM，外加奖励模块
  `GRPO-main/verl/utils/reward_score/embryo_reason_fet.py`。diff 见
  [`patches/verl-qwen3vl-video-placeholders.patch`](patches/verl-qwen3vl-video-placeholders.patch)

## 测试

```bash
cd SFT-main && WANDB_DISABLED=true pytest tests/train/test_teaching_forcing.py
python ../GRPO-main/verl/utils/reward_score/embryo_reason_fet.py
```

## 许可证

Apache-2.0。两个上游同为 Apache-2.0 并各自保留 `LICENSE`，见 [NOTICE](NOTICE)。

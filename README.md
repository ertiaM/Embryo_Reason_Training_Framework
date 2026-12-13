# EmbryoReason — Training Framework

**English** · [中文](README.zh.md)

Two-stage training stack for embryo time-lapse video reasoning: **SFT** with LLaMA-Factory
(teacher forcing), then **GRPO** with verl (custom reward).

```
SFT-main/     LLaMA-Factory @ cabe59a3, with teacher-forcing loss
GRPO-main/    verl         @ 638b8ff8, with Qwen3-VL video fix + custom reward
patches/      every local change as a unified diff
```

## Install

The two stages need separate environments.

```bash
git clone https://github.com/ertiaM/Embryo_Reason_Training_Framework.git
cd Embryo_Reason_Training_Framework

# stage 1 — SFT
conda create -n embryo-sft python=3.12 -y && conda activate embryo-sft
cd SFT-main && pip install -e . && pip install -r requirements/metrics.txt -r requirements/deepspeed.txt

# stage 2 — GRPO
conda create -n embryo-rl python=3.11 -y && conda activate embryo-rl
cd GRPO-main && pip install -e . && pip install vllm==0.8.5.post1
```

Tested versions are in [`requirements/sft.txt`](requirements/sft.txt) and
[`requirements/rl.txt`](requirements/rl.txt).

## Stage 1 — SFT

Targets must be `<think>…</think>\n<answer>阳性</answer>`. Register your ShareGPT file with a
`videos` column in `SFT-main/data/dataset_info.json`, then:

```bash
cd SFT-main
llamafactory-cli train examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml
```

Two knobs on top of stock LLaMA-Factory:

| option | meaning |
|---|---|
| `teaching_forcing: true` | per-example `mean(think CE) + w · mean(answer CE)`, each span length-normalized |
| `answer_weight: w` | the `w` above (≥ 0); with `teaching_forcing: false` it instead weights answer tokens inside plain token-mean CE |

Requires `packing: false`, `train_on_prompt: false`, `enable_thinking: true`,
`label_smoothing_factor: 0`. Truncated or malformed targets raise instead of silently training
something else.

## Stage 2 — GRPO

Parquet rows need `prompt` (system + user, no assistant turn), `videos` as
`[{"video": path, "nframes": N}]`, and `reward_model.ground_truth` ∈ {`阳性`, `阴性`}.

```bash
cd GRPO-main
MODEL_PATH=/path/to/sft_ckpt DATA_DIR=/path/to/parquet \
bash examples/grpo_trainer/run_qwen3vl_embryo_reason.sh
```

Reward is `+1.0` well-formed and correct, `-1.0` well-formed but wrong, `-1.5` malformed
(exactly one `</think>`, non-empty reasoning, one `<answer>阳性|阴性</answer>` after it).

## What we changed

- **SFT-main** — teacher-forcing loss, `answer_weight` CE variant, argument validation, and a
  Qwen3-VL multi-video metadata index fix. Diff:
  [`patches/llamafactory-teaching-forcing.patch`](patches/llamafactory-teaching-forcing.patch)
- **GRPO-main** — merges a Qwen3-VL video's timestamp-separated placeholders into one before vLLM
  sees it, plus the reward module `GRPO-main/verl/utils/reward_score/embryo_reason_fet.py`.
  Diff: [`patches/verl-qwen3vl-video-placeholders.patch`](patches/verl-qwen3vl-video-placeholders.patch)

## Test

```bash
cd SFT-main && WANDB_DISABLED=true pytest tests/train/test_teaching_forcing.py
python ../GRPO-main/verl/utils/reward_score/embryo_reason_fet.py
```

## License

Apache-2.0. Both upstream projects are Apache-2.0 and keep their own `LICENSE`; see [NOTICE](NOTICE).

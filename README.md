# EmbryoReason — Training Framework

**English** · [中文](README.zh.md)

Two-stage training stack for **embryo time-lapse video reasoning**: an embryo culture video in, a
chained-of-thought verdict (`阳性` / `阴性`) out.

This repository is a *workspace*, not a fork: it vendors two upstream frameworks at pinned commits,
applies our training modifications in-tree, and ships every change as a reviewable patch under
[`patches/`](patches/). It is the exact tree our SFT and GRPO runs were produced with.

```
                 ┌──────────────────────────────────────────────────────────────┐
  time-lapse     │  Stage 1 — SFT          LLaMA-Factory                        │
  embryo video ──┼─▶  Qwen3-VL + teacher forcing loss                           │
  + prompt       │      loss = mean(think CE) + w · mean(answer CE)             │
                 └───────────────────────────┬──────────────────────────────────┘
                                             │ merged checkpoint
                 ┌───────────────────────────▼──────────────────────────────────┐
                 │  Stage 2 — GRPO         verl                                 │
                 │      rollout (vLLM) ─▶ format/strict answer reward           │
                 │      advantage update with FSDP2 + KL to reference           │
                 └──────────────────────────────────────────────────────────────┘
```

| Component | Upstream | Pinned commit | Role |
|---|---|---|---|
| [`SFT-main/`](SFT-main/) | [hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | [`cabe59a3`](https://github.com/hiyouga/LLaMA-Factory/commit/cabe59a343c89e343dd731798ea21f6fdf9989ca) (2026-06-10) | Stage 1 SFT |
| [`GRPO-main/`](GRPO-main/) | [volcengine/verl](https://github.com/volcengine/verl) | [`638b8ff8`](https://github.com/volcengine/verl/commit/638b8ff84f279e054982f1f4633a546f3c6ced68) (2026-07-20) | Stage 2 GRPO |

Both upstreams are Apache-2.0. Their `LICENSE` files are kept inside each subtree; see
[`NOTICE`](NOTICE) for the vendoring statement.

---

## What we changed

Everything below is a **local modification** on top of the pinned commits. The unified diffs are in
[`patches/`](patches/), and every hunk is already applied to the vendored trees.

### 1. LLaMA-Factory — teacher forcing with an answer-weighted loss

*Patch: [`patches/llamafactory-teaching-forcing.patch`](patches/llamafactory-teaching-forcing.patch)*

The problem: our SFT targets are `<think>…reasoning…</think>\n<answer>阳性|阴性</answer>`. Reasoning
is ~95 % of the supervised tokens, so plain token-mean cross-entropy spends nearly all of its
gradient on *writing the rationale* even though the label we are graded on is 10–15 tokens long.
Two knobs were added:

**a) `teaching_forcing: true` — per-example span-normalized loss**
(`src/llamafactory/train/sft/teaching_forcing.py`, wired in `train/sft/trainer.py`)

```
loss_i = (1/|T_i|) Σ_{t∈T_i} CE_t  +  answer_weight · (1/|A_i|) Σ_{t∈A_i} CE_t
loss   = (1/B) Σ_i loss_i
```

- `T_i` = supervised tokens up to **and including** `</think>`; `A_i` = supervised tokens after it
  (the newline, `<answer>`, the label, `</answer>`, and the assistant EOS).
- Each span is normalized by its own length, then each *example* contributes one loss value, so a
  long rationale cannot outvote a short one. `Trainer.model_accepts_loss_kwargs` is forced to
  `False` so HF's accumulation window averages examples instead of raw token counts.
- The loss is **fail-closed**: it raises `ValueError` when a target does not contain exactly one
  supervised `</think>`, a non-empty thinking span, a non-empty answer span, or exactly one complete
  `</answer>` after `</think>`. A truncated sample therefore crashes the run instead of silently
  training a different objective.
- Only supervised logits are cast to fp32, so video-token logits never blow up memory.

**b) `answer_weight: w` without teaching forcing — span-weighted token-mean CE**
(`train/trainer_utils.py: answer_weighted_loss_func`)

For runs that want the plain cross-entropy scale but more weight on the answer, the same `</think>`-aware
mask multiplies answer tokens by `w` inside the usual token-mean CE. `w = 1.0` is bit-identical to
standard CE; a row with no `</think>` degrades safely to `w = 1.0`.

**c) Argument validation** (`hparams/finetuning_args.py`, `hparams/parser.py`)

`teaching_forcing` is rejected unless: stage is `sft`, no DFT/EAFT/ASFT loss, `packing` /
`neat_packing` off, `train_on_prompt: false`, thinking labels enabled, `ignore_pad_token_for_loss`,
`label_smoothing_factor: 0`, and the standard SFT trainer is in use (not MCA / HyperParallel / KT).
`answer_weight` must be finite and ≥ 0. The trainer additionally requires a tokenizer with a single
`</think>` token (Qwen3-VL: id 151668) and a single `loss` path — it refuses to stack with another
`compute_loss_func` or label smoother.

**d) Qwen3-VL multi-video metadata bug fix** (`data/mm_plugin.py`, `Qwen3VLPlugin`)

Upstream hoisted `num_frames` from `video_grid_thw[0]` outside the placeholder loop ("hard code for
now") and read `video_metadata[idx]` with the *message* index. With more than one video — or a
video that is not the first multimodal item — the timestamps and frame count belonged to the wrong
video, producing malformed `<t seconds>` segments. We index both by `num_video_tokens`, the running
video counter, inside the loop.

**e) Tests and tooling**

- [`tests/train/test_teaching_forcing.py`](SFT-main/tests/train/test_teaching_forcing.py) — CPU-only;
  checks the loss against an explicitly written per-span CE reference (including gradients) for
  `w ∈ {0, 0.5, 1, 3, 100}`, example-level weighting for unequal lengths, left padding, and rejection
  of missing / duplicated / truncated spans.
- [`scripts/audit_teaching_forcing_loss.py`](SFT-main/scripts/audit_teaching_forcing_loss.py) —
  torchrun wrapper that swaps in an audited trainer to check real logits, backward scaling and the
  distributed-reduced loss against the single-process value.

Usage is a two-line change to any SFT YAML; see
[`SFT-main/examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml`](SFT-main/examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml).

### 2. verl — Qwen3-VL video placeholders survive vLLM

*Patch: [`patches/verl-qwen3vl-video-placeholders.patch`](patches/verl-qwen3vl-video-placeholders.patch)*

Qwen3-VL renders **one** video as several timestamp-separated segments:

```
<t1><|vision_start|>pad…<|vision_end|><t2><|vision_start|>pad…<|vision_end|>…
```

vLLM expects exactly one `<|vision_start|><|video_pad|><|vision_end|>` per row of `video_grid_thw`
and re-expands the timestamps itself. Handed the multi-segment layout it replaces only the first
segment, so the placeholder count no longer matches the grid and `get_rope_index` walks off the end
of `video_grid_thw` (`IndexError`) — GRPO rollout dies on every multi-segment video.

`_merge_qwen3vl_video_segments()` in `GRPO-main/verl/workers/rollout/utils.py` collapses each video's whole
segment group (segments joined only by timestamp text) back into a single `<VS><VP><VE>`, and
`qwen2_5_vl_dedup_image_tokens` calls it only for Qwen3-VL processors, leaving Qwen2/2.5 behaviour
untouched.

The merge is deliberately greedy: a following video segment is absorbed when the gap between them
is at most 12 non-special tokens, which is what a `<t seconds>` timestamp run looks like. Two videos
separated by only a word or two of prompt text would therefore be merged into one placeholder, so the
fix assumes one video per prompt — true for our samples — and multi-video prompts need a stricter
gap rule. Image segments are never touched.

### 3. verl — custom reward for the reasoning protocol

*File: [`GRPO-main/verl/utils/reward_score/embryo_reason_fet.py`](GRPO-main/verl/utils/reward_score/embryo_reason_fet.py)*

verl's `reward.custom_reward_function` hook expects a module exposing `compute_score`. Ours scores
the reasoning protocol itself, not just the label:

| Output | Score |
|---|---|
| well-formed **and** correct label | `+1.0` |
| well-formed, wrong label | `-1.0` |
| malformed | `-1.5` |

"Malformed" is deliberately the worst outcome: a model that cannot close its tags cannot be parsed
at inference either. A response is well-formed when it contains

1. exactly one `</think>` (the *opening* `<think>` comes from the Qwen chat template and is in the
   prompt, not in `solution_str`, so it is not required),
2. reasoning that is non-empty — unless `REWARD_ALLOW_EMPTY_THINK=1` for no-CoT checkpoints,
3. exactly one `<answer>…</answer>` in the whole response, and it must sit after `</think>`,
4. an answer body of exactly `阳性` or `阴性`.

`compute_score` also appends one JSON line per call (response, ground truth, verdict, score) to
`$REWARD_LOG_DIR/reward_<YYYYmmdd>_<pid>.jsonl` — one file per worker process, so concurrent
scoring never interleaves. `REWARD_LOG=0` disables it; `REWARD_LOG_MAX_CHARS` truncates the stored
response. Logging failures are swallowed and never affect training. The module is runnable as a
script to check its own scoring table.

Wiring it up (see [`GRPO-main/examples/grpo_trainer/run_qwen3vl_embryo_reason.sh`](GRPO-main/examples/grpo_trainer/run_qwen3vl_embryo_reason.sh)):

```bash
reward.custom_reward_function.path=verl/utils/reward_score/embryo_reason_fet.py
reward.custom_reward_function.name=compute_score
```

---

## Layout

```
embryo-reason-training/
├── SFT-main/          vendored LLaMA-Factory @ cabe59a3 (+ our SFT changes)
├── GRPO-main/         vendored verl         @ 638b8ff8 (+ our rollout/reward changes)
├── patches/           unified diffs of every local change, plus how to regenerate them
├── requirements/      sft.txt (stage 1) and rl.txt (stage 2); the two do not share an env
├── NOTICE
└── README.md / README.zh.md
```

## Requirements

```bash
git clone https://github.com/ertiaM/Embryo_Reason_Training_Framework.git
cd Embryo_Reason_Training_Framework
```

The two stages need **separate environments** — they disagree on `torch` and only stage 2 needs
vLLM. [`requirements/sft.txt`](requirements/sft.txt) and [`requirements/rl.txt`](requirements/rl.txt)
record the versions our runs used; each framework's own dependency spec stays authoritative.

```bash
# stage 1
conda create -n embryo-sft python=3.12 -y && conda activate embryo-sft
cd SFT-main
pip install -e .
pip install -r requirements/metrics.txt -r requirements/deepspeed.txt
# flash-attn / liger-kernel are optional accelerators; see requirements/*.txt

# stage 2
conda create -n embryo-rl python=3.11 -y && conda activate embryo-rl
cd GRPO-main
pip install -e .
pip install -r requirements.txt
pip install vllm==0.8.5.post1
```

## Data

**Stage 1** takes ShareGPT JSON registered in `SFT-main/data/dataset_info.json`:

```json
[{"messages": [
    {"role": "system",  "content": "…"},
    {"role": "user",    "content": "<video>…predict the pregnancy outcome…"},
    {"role": "assistant","content": "<think>…</think>\n<answer>阳性</answer>"}],
  "videos": ["path/to/video.mp4"]}]
```

A two-row synthetic example is registered as `embryo_reason_sft_demo`; it is demo data, not real
clinical data.

**Stage 2** takes parquet rows:

| column | content |
|---|---|
| `data_source` | any string, e.g. `embryo_reason` |
| `prompt` | `[{"role": "system"…}, {"role": "user"…}]`; the assistant turn is removed, `<video>` stays |
| `videos` | `[{"video": "<path>", "nframes": N}]`, one entry per `<video>` placeholder |
| `reward_model` | `{"style": "rule", "ground_truth": "阳性"}` |
| `extra_info` | free-form; passed through to the reward as `extra_info` |
| `ability` | free-form tag for logging |

## Stage 1 — SFT

```bash
cd SFT-main
llamafactory-cli train examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml
```

`answer_weight` is a loss coefficient, not a gradient-norm ratio: `1.0` weights both spans equally
after per-span normalization, larger values push the answer, `0` trains the rationale only. Increase
it stepwise (`1 → 2 → 5`) and compare on a held-out set; because both spans are already length-
normalized, the old token-count-style values (e.g. `100`) are far too large here.

## Stage 2 — GRPO

```bash
cd GRPO-main
MODEL_PATH=/path/to/stage1/ckpt \
DATA_DIR=/path/to/parquet \
N_GPUS_PER_NODE=4 \
bash examples/grpo_trainer/run_qwen3vl_embryo_reason.sh
```

Defaults worth knowing: `rollout.n=8`, `response_length=1536`, `prompt_length=32768` (a long video
prefix leaves little room), `use_kl_loss` with `kl_loss_coef=1e-3`, `lr=1e-7`, FSDP2 with parameter
and optimizer offload. The launcher unsets `REWARD_ALLOW_EMPTY_THINK` because full-CoT checkpoints
must keep reasoning non-empty; export it only for no-CoT models.

## Tests

```bash
# stage 1 loss, CPU only, no checkpoint or video decode needed
cd SFT-main
WANDB_DISABLED=true pytest -vv --import-mode=importlib tests/train/test_teaching_forcing.py

# reward scoring table
python GRPO-main/verl/utils/reward_score/embryo_reason_fet.py
```

## Applying the changes elsewhere

```bash
# onto a fresh upstream checkout at the pinned commit
git clone https://github.com/hiyouga/LLaMA-Factory && cd LLaMA-Factory
git checkout cabe59a343c89e343dd731798ea21f6fdf9989ca
git apply /path/to/patches/llamafactory-teaching-forcing.patch

git clone https://github.com/volcengine/verl && cd verl
git checkout 638b8ff84f279e054982f1f4633a546f3c6ced68
git apply /path/to/patches/verl-qwen3vl-video-placeholders.patch
```

[`patches/README.md`](patches/README.md) documents how the diffs were generated and how to refresh
them after rebasing.

## License

Apache-2.0. The vendored trees keep their upstream licences and copyright notices; our modifications
fall under the same terms. See [`NOTICE`](NOTICE).

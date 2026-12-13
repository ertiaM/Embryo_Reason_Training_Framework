# Local modifications as patch series
#
# Every local change on top of the pinned upstream commits lives here as a
# unified diff. The vendored trees already have them applied; these files exist
# so the change can be reviewed on its own and replayed onto a fresh checkout.

## Files

| Patch | Upstream base | Touches |
|---|---|---|
| `llamafactory-teaching-forcing.patch` | LLaMA-Factory `cabe59a3` | `src/llamafactory/{data/mm_plugin.py,hparams/finetuning_args.py,hparams/parser.py,train/sft/trainer.py,train/trainer_utils.py}`, new `train/sft/teaching_forcing.py`, `tests/train/test_teaching_forcing.py`, `scripts/audit_teaching_forcing_loss.py` |
| `verl-qwen3vl-video-placeholders.patch` | verl `638b8ff8` | `verl/workers/rollout/utils.py` |

Not in the patches, because they are additive files rather than edits:

- `GRPO-main/verl/utils/reward_score/embryo_reason_fet.py` — the custom reward module.
  It is a new file; review it in place.
- `SFT-main/data/dataset_info.json` — one appended entry, `embryo_reason_sft_demo`,
  pointing at `data/embryo_reason_sft_demo.json` (synthetic, two rows).
- `SFT-main/examples/train_full/embryo_reason_qwen3vl_teaching_forcing.yaml`
  and `GRPO-main/examples/grpo_trainer/run_qwen3vl_embryo_reason.sh` — runnable examples
  with no machine-specific paths.
- `GRPO-main/verl/utils/reward_score/embryo_reason_fet.py` default log directory was moved
  from the package directory to `./logs/reward` so training never writes into
  site-packages. The scoring behaviour is unchanged.

## Applying

```bash
git clone https://github.com/hiyouga/LLaMA-Factory && cd LLaMA-Factory
git checkout cabe59a343c89e343dd731798ea21f6fdf9989ca
git apply ../embryo-reason-training/patches/llamafactory-teaching-forcing.patch

git clone https://github.com/volcengine/verl && cd verl
git checkout 638b8ff84f279e054982f1f4633a546f3c6ced68
git apply ../embryo-reason-training/patches/verl-qwen3vl-video-placeholders.patch
```

## Regenerating after a rebase

The patches were produced from working trees that still had upstream history, so
`git diff` against the pinned commit gives the tracked half, and `git diff
--no-index /dev/null <file>` gives the new-file half:

```bash
# inside a checkout of the framework at the pinned commit, with the changes applied
git diff HEAD -- src/ > patch.tmp
for f in src/llamafactory/train/sft/teaching_forcing.py \
         tests/train/test_teaching_forcing.py \
         scripts/audit_teaching_forcing_loss.py; do
    git diff --no-index --src-prefix=a/ --dst-prefix=b/ /dev/null "$f" >> patch.tmp || true
done
mv patch.tmp patches/llamafactory-teaching-forcing.patch
```

Keep the `a/` `b/` prefixes: `git apply -p1` from the repository root is what the
instructions above assume.

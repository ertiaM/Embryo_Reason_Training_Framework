#!/usr/bin/env bash
# EmbryoReason stage 2 — GRPO on a Qwen3-VL checkpoint produced by stage 1.
#
#   MODEL_PATH=/path/to/sft/checkpoint \
#   DATA_DIR=/path/to/grpo/parquet   \
#   bash examples/grpo_trainer/run_qwen3vl_embryo_reason.sh
#
# DATA_DIR must contain grpo_train.parquet and val.parquet with the columns
# described in the repository README (data_source / prompt / videos /
# reward_model.ground_truth / extra_info).
#
# The reward module lives in this tree at
#   verl/utils/reward_score/embryo_reason_fet.py
# and is wired in through reward.custom_reward_function.{path,name}.
#
# Note on the Qwen3-VL video path: this tree carries a local fix in
# verl/workers/rollout/utils.py that merges a video's timestamp-separated
# <vision_start>..<vision_end> segments into a single placeholder before vLLM
# sees the prompt. Without it, vLLM replaces only the first segment and
# get_rope_index runs past video_grid_thw (IndexError) on multi-segment videos.

set -xeuo pipefail

unset RAY_ADDRESS
ray stop --force 2>/dev/null || true
rm -f /tmp/ray/ray_current_cluster 2>/dev/null || true

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to the stage-1 SFT checkpoint}
DATA_DIR=${DATA_DIR:?set DATA_DIR to the directory holding the GRPO parquet files}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_DIR}/grpo_train.parquet"}
VAL_FILE=${VAL_FILE:-"${DATA_DIR}/val.parquet"}
REWARD_FILE=${REWARD_FILE:-"${REPO_ROOT}/verl/utils/reward_score/embryo_reason_fet.py"}

PROJECT_NAME=${PROJECT_NAME:-EmbryoReason-GRPO}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-Qwen3VL-8B-grpo}
CKPTS_DIR=${CKPTS_DIR:-"${REPO_ROOT}/ckpts/${EXPERIMENT_NAME}"}
LOG_DIR=${LOG_DIR:-"${REPO_ROOT}/logs"}
LOG_STEM=${LOG_STEM:-grpo_embryo_reason}

NNODES=${NNODES:-1}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-4}
GEN_TP=${GEN_TP:-2}
FSDP_SIZE=${FSDP_SIZE:-4}
SP_SIZE=${SP_SIZE:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.55}
PROMPT_LEN=${PROMPT_LEN:-32768}
RESPONSE_LEN=${RESPONSE_LEN:-1536}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((PROMPT_LEN + RESPONSE_LEN))}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-32768}
ROLLOUT_N=${ROLLOUT_N:-8}

# Full-CoT data: reasoning must be non-empty, so the reward rejects empty think.
# Export REWARD_ALLOW_EMPTY_THINK=1 only for no-CoT checkpoints.
unset REWARD_ALLOW_EMPTY_THINK

for required_file in "${TRAIN_FILE}" "${VAL_FILE}" "${REWARD_FILE}"; do
    if [[ ! -f "${required_file}" ]]; then
        echo "[error] missing file: ${required_file}" >&2
        exit 1
    fi
done

mkdir -p "${LOG_DIR}" "${CKPTS_DIR}"
start_time=$(date +%Y%m%d_%H%M%S)

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${VAL_FILE}"
    data.prompt_key=prompt
    data.video_key=videos
    data.image_key=images
    data.train_batch_size=16
    data.max_prompt_length=${PROMPT_LEN}
    data.max_response_length=${RESPONSE_LEN}
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=8
    data.truncation='error'
    data.image_patch_size=16
    data.shuffle=True
)

REWARD=(
    reward.custom_reward_function.path="${REWARD_FILE}"
    reward.custom_reward_function.name=compute_score
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.enable_gradient_checkpointing=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-7
    actor_rollout_ref.actor.freeze_vision_tower=True
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.001
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${FSDP_SIZE}
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=${SP_SIZE}
    actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]
)

REF=(
    actor_rollout_ref.ref.strategy=fsdp2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=${SP_SIZE}
    actor_rollout_ref.ref.use_torch_compile=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.prompt_length=${PROMPT_LEN}
    actor_rollout_ref.rollout.response_length=${RESPONSE_LEN}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.enable_prefix_caching=False
    # verl's vLLM CLI serializer drops bool=False; the positive alias is what
    # actually reaches vLLM's --no-enable-prefix-caching.
    +actor_rollout_ref.rollout.engine_kwargs.vllm.no_enable_prefix_caching=True
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_cascade_attn=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.temperature=0.8
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=False
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.val_before_train=True
    trainer.save_freq=40
    trainer.test_freq=20
    trainer.total_epochs=5
)

cd "${REPO_ROOT}"
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${REWARD[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "$@" 2>&1 | tee "${LOG_DIR}/${LOG_STEM}_${start_time}.log"

#!/usr/bin/env bash
# One domain at a time. The validation split must be separate from benchmark tests.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root/verl${PYTHONPATH:+:$PYTHONPATH}"
: "${BASE_MODEL:?base HF checkpoint}" "${DOMAIN:?domain name}"
: "${TRAIN_FILE:?training parquet}" "${VAL_FILE:?validation parquet}"
: "${REWARD_FILE:?domain verifier Python module path}" "${STEPS:?GRPO optimizer steps}"
max_prompt=${MAX_PROMPT:-2048}
max_response=16384
max_length=$((max_prompt + max_response))
exec python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
  data.train_files="['$TRAIN_FILE']" data.val_files="['$VAL_FILE']" \
  data.train_batch_size=256 data.shuffle=True data.filter_overlong_prompts=True \
  data.max_prompt_length="$max_prompt" data.max_response_length="$max_response" \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$BASE_MODEL" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.optim.optimizer=AdamW actor_rollout_ref.actor.optim.lr=1e-6 \
  'actor_rollout_ref.actor.optim.betas=[0.9,0.95]' actor_rollout_ref.actor.optim.weight_decay=0.1 \
  actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
  actor_rollout_ref.actor.ppo_mini_batch_size=256 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.dtype=bfloat16 \
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.max_model_len="$max_length" \
  actor_rollout_ref.rollout.max_num_batched_tokens="$max_length" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  +actor_rollout_ref.rollout.log_prob_top_k=0 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
  reward_model.enable=False custom_reward_function.path="$REWARD_FILE" \
  custom_reward_function.name="${REWARD_FN:-compute_score}" \
  trainer.n_gpus_per_node="${GPUS:-8}" trainer.nnodes=1 \
  trainer.project_name=gmopd trainer.experiment_name="teacher_$DOMAIN" \
  trainer.default_local_dir="${OUTPUT:-$root/output/grpo/$DOMAIN}" \
  trainer.save_freq=50 trainer.test_freq=50 trainer.total_training_steps="$STEPS" \
  trainer.total_epochs="$STEPS" 'trainer.logger=["console"]' "$@"

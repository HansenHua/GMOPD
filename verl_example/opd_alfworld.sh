#!/usr/bin/env bash
# SCALE on online ALFWorld episodes. Run from the repository root.
set -euo pipefail
export PYTHONPATH="$PWD/verl${PYTHONPATH:+:$PYTHONPATH}"

: "${ALFWORLD_CONFIG:?Please set ALFWORLD_CONFIG to your ALFWorld config.yaml path.}"

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

PROJECT_NAME=${PROJECT_NAME:-opd_alfworld}
STUDENT_MODEL=${STUDENT_MODEL:-model/DeepSeek-R1-Distill-Qwen-1.5B}
ENCODER_PATH=${ENCODER_PATH:-google-t5/t5-large}
ALFWORLD_EPISODES_PER_EPOCH=${ALFWORLD_EPISODES_PER_EPOCH:-1024}
ALFWORLD_EVAL_EPISODES=${ALFWORLD_EVAL_EPISODES:-16}
ALFWORLD_ROLLOUT_SPLIT=${ALFWORLD_ROLLOUT_SPLIT:-train}
export ALFWORLD_ROLLOUT_SPLIT

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
PARALLEL_SIZE=${PARALLEL_SIZE:-1}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.35}
AGENT_WORKERS=${AGENT_WORKERS:-8}

MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
MAX_RESP_LENGTH=${MAX_RESP_LENGTH:-4096}
MAX_VAL_RESP_LENGTH=${MAX_VAL_RESP_LENGTH:-4096}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-$((MAX_PROMPT_LENGTH + MAX_RESP_LENGTH))}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESP_LENGTH + 1))}

TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-1}
MINI_BATCH_SIZE=${MINI_BATCH_SIZE:-$TRAIN_BATCH_SIZE}
PPO_MICRO_BATCH_SIZE_PER_GPU=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}
N_RESPONSES=${N_RESPONSES:-16}
SKILL_CANDIDATES=${SKILL_CANDIDATES:-8}
TEMPERATURE=${TEMPERATURE:-1.0}
MODEL_DTYPE=${MODEL_DTYPE:-fp32}

VELOCITY_BACKBONE=${VELOCITY_BACKBONE:-mmdit}
EVOLUTION_ITERATIONS=${EVOLUTION_ITERATIONS:-150}
PHASE_STEPS=${PHASE_STEPS:-50}
SKILL_FLOW_LOSS_WEIGHT=${SKILL_FLOW_LOSS_WEIGHT:-1.0}
SKILL_FLOW_VELOCITY_HIDDEN_SIZE=${SKILL_FLOW_VELOCITY_HIDDEN_SIZE:-256}
SKILL_FLOW_VELOCITY_NUM_LAYERS=${SKILL_FLOW_VELOCITY_NUM_LAYERS:-2}
SKILL_FLOW_VELOCITY_LR=${SKILL_FLOW_VELOCITY_LR:-2e-5}
SKILL_EXTRACTOR_PATH=${SKILL_EXTRACTOR_PATH:-null}
SKILL_EXTRACTOR_NAME=${SKILL_EXTRACTOR_NAME:-extract_skills}
SKILL_EXTRACTION_TRAIN_PATH=${SKILL_EXTRACTION_TRAIN_PATH:-null}
SKILL_EXTRACTION_TRAIN_NAME=${SKILL_EXTRACTION_TRAIN_NAME:-train_skill_extraction}

TIMESTAMP=${TIMESTAMP:-$(date +%Y-%m-%d_%H-%M-%S)}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-alfworld_skill_flow_${TIMESTAMP}}
CKPT_PATH=${CKPT_PATH:-checkpoint/${PROJECT_NAME}/${EXPERIMENT_NAME}}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=token_reward_direct \
    algorithm.grpo_outcome_weight=1.0 \
    algorithm.use_kl_in_reward=False \
    data.shuffle=False \
    data.train_files=[] \
    data.val_files=[] \
    data.train_max_samples=${ALFWORLD_EPISODES_PER_EPOCH} \
    data.val_max_samples=${ALFWORLD_EVAL_EPISODES} \
    data.custom_cls.path=verl/verl/utils/dataset/alfworld_dataset.py \
    data.custom_cls.name=AlfWorldEpisodeDataset \
    +data.alfworld.config_path="${ALFWORLD_CONFIG}" \
    +data.alfworld.rollout_split=${ALFWORLD_ROLLOUT_SPLIT} \
    +data.alfworld.num_episodes=${ALFWORLD_EPISODES_PER_EPOCH} \
    data.train_batch_size=${TRAIN_BATCH_SIZE} \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESP_LENGTH} \
    data.filter_overlong_prompts=True \
    data.truncation=left \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${STUDENT_MODEL}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_activation_offload=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${MINI_BATCH_SIZE} \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${PARALLEL_SIZE} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.fsdp_config.forward_prefetch=True \
    actor_rollout_ref.actor.fsdp_config.model_dtype=${MODEL_DTYPE} \
    actor_rollout_ref.actor.skill_flow.enabled=True \
    actor_rollout_ref.actor.skill_flow.encoder_path="$ENCODER_PATH" \
    actor_rollout_ref.actor.skill_flow.velocity_backbone=$VELOCITY_BACKBONE \
    actor_rollout_ref.actor.skill_flow.iterations=$EVOLUTION_ITERATIONS \
    actor_rollout_ref.actor.skill_flow.velocity_steps=$PHASE_STEPS \
    actor_rollout_ref.actor.skill_flow.skill_steps=$PHASE_STEPS \
    actor_rollout_ref.actor.skill_flow.policy_steps=$PHASE_STEPS \
    actor_rollout_ref.actor.skill_flow.loss_weight=${SKILL_FLOW_LOSS_WEIGHT} \
    actor_rollout_ref.actor.skill_flow.velocity_hidden_size=${SKILL_FLOW_VELOCITY_HIDDEN_SIZE} \
    actor_rollout_ref.actor.skill_flow.velocity_num_layers=${SKILL_FLOW_VELOCITY_NUM_LAYERS} \
    actor_rollout_ref.actor.skill_flow.velocity_lr=${SKILL_FLOW_VELOCITY_LR} \
    actor_rollout_ref.actor.skill_flow.extractor.path=${SKILL_EXTRACTOR_PATH} \
    actor_rollout_ref.actor.skill_flow.extractor.name=${SKILL_EXTRACTOR_NAME} \
    actor_rollout_ref.actor.skill_flow.skill_extraction.num_candidates=$SKILL_CANDIDATES \
    actor_rollout_ref.actor.skill_flow.skill_extraction.path=${SKILL_EXTRACTION_TRAIN_PATH} \
    actor_rollout_ref.actor.skill_flow.skill_extraction.name=${SKILL_EXTRACTION_TRAIN_NAME} \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    +actor_rollout_ref.rollout.log_prob_top_k=0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL} \
    actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${PPO_MAX_TOKEN_LEN_PER_GPU} \
    actor_rollout_ref.rollout.n=${N_RESPONSES} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.agent.default_agent_loop=alfworld_agent \
    actor_rollout_ref.rollout.agent.agent_loop_config_path=verl_example/alfworld_agent_loop.yaml \
    actor_rollout_ref.rollout.agent.num_workers=${AGENT_WORKERS} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    +actor_rollout_ref.rollout.val_kwargs.max_tokens=${MAX_VAL_RESP_LENGTH} \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.fsdp_config.model_dtype=${MODEL_DTYPE} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    reward_model.enable=False \
    custom_reward_function.path=verl/verl/utils/reward_score/alfworld/__init__.py \
    custom_reward_function.name=reward_func \
    trainer.balance_batch=True \
    trainer.val_before_train=False \
    trainer.logger='["console"]' \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.n_gpus_per_node=${NGPUS_PER_NODE} \
    trainer.nnodes=${NNODES} \
    trainer.save_freq=${SAVE_FREQ:-150} \
    trainer.max_actor_ckpt_to_keep=${KEEP_CHECKPOINTS:-2} \
    trainer.test_freq=${TEST_FREQ:--1} \
    trainer.default_local_dir="${CKPT_PATH}" \
    "$@"

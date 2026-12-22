<div align="center">

# Rethinking On-Policy Distillation of Large Language Models:<br>Phenomenology, Mechanism, and Recipe

[![Paper](https://img.shields.io/badge/paper-A42C25?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2604.13016)  [![Github](https://img.shields.io/badge/OPD-000000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/thunlp/OPD)  [![Rethinking OPD](https://img.shields.io/badge/Rethinking--OPD-fcd022?style=for-the-badge&logo=huggingface&logoColor=000&labelColor)](https://huggingface.co/collections/lllyx/rethinking-opd)  [![Twitter](https://img.shields.io/badge/Twitter-%23000000.svg?style=for-the-badge&logo=x&logoColor=white)](https://x.com/HBX_hbx/status/2044464414829777354)

</div>

<div align="center" style="font-family: Arial, sans-serif;">
  <p>
    <a href="#news" style="text-decoration: none; font-weight: bold;">🎉 News</a> •
    <a href="#overview" style="text-decoration: none; font-weight: bold;">📖 Overview</a> •
    <a href="#getting-started" style="text-decoration: none; font-weight: bold;">✨ Getting Started</a>
  </p>
  <p>
    <a href="#contact" style="text-decoration: none; font-weight: bold;">📨 Contact</a> •
    <a href="#citation" style="text-decoration: none; font-weight: bold;">🎈 Citation</a> •
    <a href="#star-history" style="text-decoration: none; font-weight: bold;">⭐ Star History</a>
  </p>
</div>

---

## 🎉News

- **[2026-05-27]** Our [paper](https://arxiv.org/pdf/2604.13016) has been accepted to ICML 2026 FoGen Workshop, see you in Seoul!
- **[2026-05-26]** Our top-k OPD overlap diagnostics have been merged into [verl](https://github.com/verl-project/verl/pull/6469), adding `distillation/overlap_ratio` and `distillation/overlap_token_advantage` metrics following our token-level analysis.
- **[2026-04-15]** We investigate the dynamics and mechanisms of on-policy distillation (OPD) of LLMs, and propose practical strategies to recover failing OPD. Check it out: [Paper](https://arxiv.org/pdf/2604.13016).

## 📖Overview

![1776212644959](figs/opd_teaser.png)

On-policy distillation (OPD) has become a core technique in the post-training of large language models, yet its training dynamics remain poorly understood.
This paper provides a systematic investigation of OPD dynamics and mechanisms.
We first identify that two conditions govern whether OPD succeeds or fails: (i) the student and teacher should share compatible thinking patterns; and (ii) even with consistent thinking patterns and higher scores, the teacher must offer genuinely new capabilities beyond what the student has seen during training.
We validate these findings through weak-to-strong reverse distillation, showing that same-family 1.5B and 7B teachers are distributionally indistinguishable from the student’s perspective.
Probing into the token-level mechanism, we show that successful OPD is characterized by progressive alignment on high-probability tokens at student-visited states, a small shared token set that concentrates most of the probability mass (97\%--99\%).
We further propose two practical strategies to recover failing OPD: off-policy cold start and teacher-aligned prompt selection.
Finally, we show that OPD's apparent free lunch of dense token-level reward comes at a cost, raising the question of whether OPD can scale to long-horizon distillation.

## ✨Getting Started

### Environment Setup

Our code is mainly based on [verl](https://github.com/verl-project/verl) (v0.7.0). To prepare the environment used for OPD and RL:

```bash
conda create -n verl python==3.12
conda activate verl
cd verl/
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install math-verify
```

And we use [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) (v0.9.5) for SFT training. To prepare the environment for SFT:

```bash
conda create -n sft python==3.11
cd LlamaFactory/
pip install -e .
pip install -r requirements/metrics.txt
```

### Training

#### OPD

Use the following command to start on-policy distillation:

```bash
bash on_policy_distillation.sh
```

<details>
<summary><b>Key Parameters</b></summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| **Distillation Method** |||
| `ADV_ESTIMATOR` | `token_reward_direct` | It can't be modified if you use OPD |
| `ACTOR_MODEL_PATH` | — | Path to the student (policy) model to be trained |
| `REWARD_MODEL_PATH` | — | Path to the teacher model that provides token-level reward signals |
| **Generation Control** |||
| `N_RESPONSES` | `4` | Number of rollout responses generated per prompt |
| `MAX_PROMPT_LENGTH` | `1024` | Maximum token length for prompts |
| `MAX_RESP_LENGTH` | `7168` | Maximum token length for responses during training |
| `MAX_VAL_RESP_LENGTH` | `7168` | Maximum token length for responses during verl-side validation; we recommend setting it equal to `MAX_RESP_LENGTH` |
| `trainer.test_freq` | `-1` | Disable in-training validation in verl v0.7.0 and evaluate checkpoints separately with `scripts/val/` |
| **Top-K & Weighting Strategy** |||
| `LOG_PROB_TOP_K` | `16` | Number of Top-K tokens retained when computing token-level rewards; setting to `0` falls back to sampled-token OPD |
| `TOP_K_STRATEGY` | `only_stu` | Strategy for selecting the Top-K token set. Options: `only_stu` (select Top-K from the student, then query the teacher for corresponding log-probs), `only_tch` (select Top-K from the teacher), `intersection` (keep tokens appearing in both student and teacher Top-K), `union` (merge student and teacher Top-K), `union-intersection` (tokens in either Top-K but not both, i.e. symmetric difference) |
| `REWARD_WEIGHT_MODE` | `student_p` | Weighting scheme for token rewards. `student_p`: weighted by student probability; `teacher_p`: weighted by teacher probability; `none`: no weighting |

</details>

#### SCALE: skill-policy co-evolution

Use the vendored verl checkout with FSDP/FSDP2 and vLLM. Install it in the training environment
(`pip install -e ./verl`), together with the matching CUDA/vLLM dependencies, ALFWorld, its
TextWorld game assets and T5 tokenizer dependencies. Run from the repository root on Linux.
ALFWorld requests are generated online. No train/test parquet files are needed.

```bash
export ALFWORLD_CONFIG=/path/to/alfworld/config.yaml
export STUDENT_MODEL=/path/to/chat-model
export ENCODER_PATH=/path/to/t5-large

# Smoke test: one FM, one skill GRPO and one OPD update, with a small velocity field.
VELOCITY_BACKBONE=mlp EVOLUTION_ITERATIONS=1 PHASE_STEPS=1 SAVE_FREQ=-1 \
  bash verl_example/opd_alfworld.sh

# Default training: 150 cycles, 50 steps per phase, G=16, M=8, 8 GPUs.
bash verl_example/opd_alfworld.sh
```

For a smaller job set `NGPUS_PER_NODE=1 AGENT_WORKERS=1 N_RESPONSES=2 SKILL_CANDIDATES=2`.
Both task batch size times G and task batch size times M must divide evenly across actor DP ranks.
The ALFWorld script uses an 8192-token prompt and 4096-token response budget; adjust
`MAX_PROMPT_LENGTH` and `MAX_RESP_LENGTH` for the model context and available memory.
The paper's maximum generation length (81920) requires a compatible long-context model.
For text tasks use `SKILL_FLOW_ENABLED=True bash verl_example/opd.sh` with the math paths configured.
The original OPD trainer remains available with SCALE disabled.

[ScaleTrainer](verl/verl/trainer/ppo/scale_trainer.py) consumes fresh samples each step.
The phase is recovered from the saved global step. Keep the schedule, model and encoder unchanged
on resume and set `CKPT_PATH` to the same shared run directory. `trainer.total_training_steps`
can cap a run. The actor checkpoint includes one synchronized velocity field and AdamW state.
Legacy Actor-embedding/MLP velocity checkpoints are incompatible.

1. Flow matching trains a conditional velocity field on trajectory pairs, using a frozen, independently
   tokenized T5 encoder with L2-normalized pooled states. The default FLUX-style MMDiT uses two pooled
   tokens, width 1536, 12 double and 6 shared blocks (~1.28B parameters). This layout is an implementation
   choice; it is replicated on each rank. Use `VELOCITY_BACKBONE=mlp` for lower memory.
2. The actor generates M candidates from each group of G trajectories. RK4 evolves every trajectory
   until convergence or the configured cap. Monitor `skill_extraction/converged_fraction`. The reward
   is negative Sinkhorn transport cost with Euclidean ground metric, regularization 0.05 and 100 iterations.
   GRPO normalizes candidate rewards within each original group before dispatch.
3. The updated actor samples fresh skills. OPD replays the same response tokens with and without skill
   context; environment observations are visible to both forwards but masked out of the loss.
   The optional KL reference is separate from this same-policy teacher.

See [actor.yaml](verl/verl/trainer/config/actor/actor.yaml) for overrides under
`actor_rollout_ref.actor.skill_flow`. The default prompt accepts plain or boxed skill tags.
Set `extractor.skill_example` for the optional example. An external trainer set via
`SKILL_EXTRACTION_TRAIN_PATH` receives `trajectories` (DataProto containing grouped texts and
embeddings), `velocity_field`, `skill_rewards`, `skill_advantages` and `config`.
An external generator also requires an external trainer: return one skill per group in FM/OPD
and M skills per group in group-major order for skill training.


> [!IMPORTANT]
> **Validation in verl v0.7.0.** We found that the built-in validation path in verl v0.7.0 can **substantially under-estimate** model performance, typically by 5--7 percentage points in our runs. This issue has been fixed in verl v0.8.0. For users reproducing our experiments with verl v0.7.0, we recommend setting `MAX_VAL_RESP_LENGTH=MAX_RESP_LENGTH` and disabling in-training validation with `trainer.test_freq=-1`, then running final validation separately with our evaluation scripts under `scripts/val/`. For the corresponding verl launch script, see [`verl_example/opd.sh`](verl_example/opd.sh). See our [detailed analysis](https://tsinghuanlp.feishu.cn/wiki/Gku5wP15yiDtr6k8B9DcVZ8Unfd) for more details. We thank [Pengyuan Wang, PhD](mailto:wangpy@lamda.nju.edu.cn) for bringing this issue to our attention.

> [!NOTE]
> You can use `scripts/infer/dedup_deepmath.py` to deduplicate DeepMath against DAPO-Math-17K and avoid data overlap, as the experiments shown in Section 5.2 in our paper.

#### SFT

Use `scripts/infer/vllm_rollout.py` to rollout teacher responses that will later be used for student SFT.

<details>
<summary><b>Key Parameters</b></summary>

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input-parquet` | required | Path to the parquet file that provides prompts for teacher rollout |
| `--model-path` | required | Path to the teacher model checkpoint used to generate responses |
| `--gpu-ids` | `0,1,2,3,4,5,6,7` | Comma-separated GPU IDs used for multiprocessing rollout |
| `--enable-thinking` | `false` | Whether to enable the model's thinking template when formatting prompts |
| `--enable-rejection-sampling` | `true` | Whether to reject invalid outputs and retry generation |
| `--max-attempts-per-rollout` | `3` | Maximum number of retries for each rollout slot when rejection sampling is enabled |

</details>

Below is an example command for generating teacher responses with `Qwen3-4B (Non-thinking)`:

```bash
python scripts/infer/vllm_rollout.py \
  --input-parquet datasets/OpenThoughts3-1.2M-math.parquet \
  --model-path model/Qwen3-4B \
  --gpu-ids 0,1,2,3,4,5,6,7 \
  --enable-thinking false \
  --enable-rejection-sampling true \
  --max-attempts-per-rollout 3
```

After the rollout finishes, use the generated teacher responses for student SFT. An example SFT training command is:

```bash
llamafactory-cli train LlamaFactory/examples/train_full/qwen3_base_full_sft.yaml
```

The SFT dataset used by this config is released as [OpenThought3-Qwen3-4B](https://huggingface.co/datasets/lllyx/OpenThought3-Qwen3-4B), a math reasoning supervised fine-tuning dataset generated by `Qwen3-4B (Non-thinking)` from math-domain prompts selected from `OpenThoughts3-1.2M`.

We release the resulting SFT checkpoint [Qwen3-1.7B-SFT](https://huggingface.co/lllyx/Qwen3-1.7B-SFT), which is obtained by supervised fine-tuning from `Qwen3-1.7B-Base`.

#### RL (GRPO)

We use GRPO as the RL algorithm. To enable RL, set `ADV_ESTIMATOR=grpo` and `LOG_PROB_TOP_K=0`. A reference script `grpo.sh` is provided.

We release the resulting RL checkpoint [Qwen3-4B-Base-GRPO](https://huggingface.co/lllyx/Qwen3-4B-Base-GRPO), which is obtained by zero RL from `Qwen3-4B-Base`.

> [!IMPORTANT]
> **Non-thinking Models:** When training a non-thinking model (e.g., `Qwen3-1.7B (Non-thinking)`) using OPD or RL, you must add `+data.apply_chat_template_kwargs.enable_thinking=False` to the training script.

### Validation

We reuse the evaluation pipeline from [JustRL](https://github.com/thunlp/JustRL).

**Generation (Optional)**

```bash
cd scripts/val/eval
python gen_vllm.py
```

Before running generation, set `MODEL_NAMES` in `gen_vllm.py` to the checkpoint(s) you want to evaluate. And set appropriate `available_workers`.

**Grading**

```bash
cd scripts/val/eval
python grade.py
```

The grading script processes all JSONL files in the output directory and generates grading_results.json. If needed, you can enable the LLM-based verifier with:

```bash
python grade.py --enable_model_verifier
```

*All experiments were conducted on 8 x NVIDIA A800 80GB GPUs.*

## 📨Contact

- Bingxiang He: hebx24@mails.tsinghua.edu.cn
- Ning Ding: dingning@mail.tsinghua.edu.cn

## 🎈Citation

If you find this work helpful, please cite us:

```bibtex
@article{li2026rethinking,
  title={Rethinking on-policy distillation of large language models: Phenomenology, mechanism, and recipe},
  author={Li, Yaxuan and Zuo, Yuxin and He, Bingxiang and Zhang, Jinqian and Xiao, Chaojun and Qian, Cheng and Yu, Tianyu and Gao, Huan-ang and Yang, Wenkai and Liu, Zhiyuan and others},
  journal={arXiv preprint arXiv:2604.13016},
  year={2026}
}
```

## ⭐Star History

<a href="https://www.star-history.com/#thunlp/OPD&Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=thunlp/OPD&type=date&theme=dark" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=thunlp/OPD&type=date" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=thunlp/OPD&type=date" />
  </picture>
</a>

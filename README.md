# Multi-Teacher On-Policy Distillation via Gated Meta-Learning

<p align="center">
  <strong>Xingyuan Hua</strong> · <strong>Sheng Yue</strong> · <strong>Ju Ren</strong>
</p>

<p align="center">
  🌐 <a href="https://hansenhua.github.io/gmopd-website/">Website</a> &nbsp;|&nbsp;
  📑 <a href="https://arxiv.org/abs/2612.32062">arXiv</a> &nbsp;|&nbsp;
  📄 <a href="https://hansenhua.github.io/gmopd-website/gmopd.pdf">Paper PDF</a> &nbsp;|&nbsp;
  🧩 <a href="verl/">verl</a> &nbsp;|&nbsp;
  📖 <a href="README.zh-CN.md">中文说明</a>
</p>

<p align="center">
  <a href="https://hansenhua.github.io/gmopd-website/#method"><img src="introduction.png" width="100%" alt="Six domain teachers guide a single student through adaptive LoRA rank gates."></a>
</p>

**GMOPD** distills several specialist language models into one student. The student generates its own responses, and the teacher for each domain scores them token by token. For each domain, GMOPD takes one gradient step on the LoRA rank gates, then tests the adapted student on fresh prompts. Those results train a shared gate initialization. The LoRA matrices learn from the responses generated before adaptation.

At inference time, the shared gates and LoRA matrices are merged into the student. You can deploy it without the teachers or a router.

## 📢 Updates

- **2026-12-22** · Released the [training code](multi_opd/), [tests](tests/), and the [verl source](verl/) used for teacher scoring.
- **2026-12-21** · Launched the [project website](https://hansenhua.github.io/gmopd-website/) with an interactive method diagram and benchmark results.
- **2026-12-19** · Submitted the [paper to arXiv](https://arxiv.org/abs/2612.32062).

## 📊 Results

In the six-teacher experiments, the merged student outscored the corresponding specialist on all six benchmarks at each model size. The first six rows show the paper's benchmark scores (%) in non-thinking mode, averaged over three seeds ([Tables 4–6](https://hansenhua.github.io/gmopd-website/gmopd.pdf#page=19)).

| Benchmark | Qwen3-4B | Qwen3-8B | Qwen3-30B-A3B |
|:---|---:|---:|---:|
| AIME25 | 58.5 | 64.5 | 72.0 |
| LiveCodeBench v6 | 31.0 | 41.5 | 52.5 |
| GPQA-Diamond | 49.0 | 56.5 | 74.5 |
| IFBench | 42.0 | 54.0 | 62.5 |
| BFCL-v4 | 47.0 | 55.0 | 65.5 |
| MMLU-Pro | 63.0 | 73.0 | 84.5 |
| **Avg. RecT** | **1.20** | **1.25** | **1.27** |

**Teacher recovery (RecT)** measures how much of the teacher's gain over the initial student the merged model recovers. On AIME25, for example, Qwen3-30B-A3B starts at 36.6, its math teacher scores 69.0, and GMOPD scores 72.0. That gives a recovery of `(72.0 − 36.6) / (69.0 − 36.6) ≈ 1.09`. The last row averages the six domain ratios.

## 🚀 Quick Start

### 1. Install GMOPD

Run these commands from a terminal with Conda and Git. We tested the CPU examples with Python 3.12, PyTorch 2.6 and Transformers 4.53.2.

```bash
git clone https://github.com/HansenHua/GMOPD.git
cd GMOPD
conda create -n gmopd python=3.12 -y
conda activate gmopd
python -m pip install -e '.[huggingface]' 'torch==2.6.0' 'transformers==4.53.2' 'huggingface_hub>=0.34,<1'
```

### 2. Try a local run

You can test the full training and export path on CPU without downloading a checkpoint. The [training tests](tests/test_train.py) create tiny Llama, Qwen3 and Qwen3 MoE models locally, train on two domains, and reload the merged students.

```bash
python -m unittest discover -s tests -v
python -m multi_opd.cli metrics configs/table1_scores.json
```

The second command recalculates recovery from the [scores in Table 1](configs/table1_scores.json). Expect a mean `RecT` of about **1.27** and a mean `RecOPD` of about **1.30**. To evaluate a new run, first score the exported student with the benchmark evaluators, then supply a JSON file with the same fields.

### 3. Prepare the student, teachers and prompts

**Student.** For a Qwen3-4B run, download the [base checkpoint](https://huggingface.co/Qwen/Qwen3-4B).

```bash
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
```

**Teachers.** Supply one Hugging Face checkpoint per domain, trained from the same base and using the same token IDs. To train your own teachers with GRPO, see the [teacher training script](verl_patch/train_teacher.sh) and [setup guide](verl_patch/INTEGRATION.md). You supply the model weights, training prompts and task-specific evaluators.

**Prompts.** Each domain uses a Parquet file with a `prompt` column or a JSONL file with one prompt per line. Both plain strings and chat messages work.

```jsonl
{"prompt":"How many positive divisors does 360 have?"}
{"prompt":[{"role":"user","content":"Find the remainder when 7^100 is divided by 13."}]}
```

Edit [`configs/six_domains.json`](configs/six_domains.json) to match your files. Paths are relative to the directory where you start training. Here is a two-domain example.

```json
[
  {"name": "math", "teacher": "teachers/math", "data": "data/math.jsonl"},
  {"name": "code", "teacher": "teachers/code", "data": "data/code.parquet"}
]
```

Each domain needs **at least 384 distinct prompts** at the default settings. Every step samples 256 prompts for adaptation and a disjoint set of 128 for the meta-update. Optional positive `weight` values control each domain's contribution and are normalized across domains.

### 4. Train and export

This example runs 100 steps on a GPU that can hold the student and one teacher. Choose a fresh output directory for each run.

```bash
python -m multi_opd.cli train \
  --student models/Qwen3-4B \
  --domains configs/six_domains.json \
  --output output/run-01 \
  --steps 100
```

Load **`output/run-01/student/`** with `AutoModelForCausalLM.from_pretrained` for inference. The same run directory contains the unmerged weights in `adapter.safetensors`, the configuration in `run.json` and per-domain training statistics in `metrics.jsonl`.

<details>
<summary><strong>Training options and ablations</strong></summary>

| Option | Default | Purpose |
|:---|:---|:---|
| `--mode` | `gmopd` | Use `no-meta`, `no-gate` or `mopd` to run an ablation or the plain LoRA baseline. |
| `--rank` | `64` | Set the LoRA rank for each target projection. |
| `--eta` | `0.001` | Set the step size for teacher-specific adaptation. |
| `--gate-lr` / `--lora-lr` | `0.001` / `5e-6` | Set the outer learning rates for the shared gates and LoRA matrices. |
| `--inner-prompts` / `--meta-prompts` | `256` / `128` | Set the two global batch sizes per domain. Each must be divisible by the number of workers. |
| `--micro-batch` | `1` | Set the number of prompts in each local forward pass. |
| `--max-new-tokens` | `16384` | Limit the length of generated responses. |
| `--teacher-device` | Student device | Place a Hugging Face teacher on a separate GPU, for example `cuda:1`. |
| `--offload-activations` | Off | Store saved activations on CPU to reduce GPU memory use. |

Run `python -m multi_opd.cli train --help` for all training flags.

</details>

<details>
<summary><strong>Multi-GPU training with the bundled verl backend</strong></summary>

The [`verl/`](verl/) directory contains the [Rethinking OPD fork](https://github.com/thunlp/OPD/tree/4532fd35ccfdde82adc918b265e4c964534e83d1/verl) at commit `4532fd3`, including its [license](verl/LICENSE) and [notice](verl/Notice.txt). The [teacher adapter](multi_opd/verl_adapter.py) relies on this fork's four-value return from `compute_log_prob`.

Use a separate Linux GPU environment. Install the bundled fork from the repository root. This example targets Python 3.12 and a CUDA stack compatible with PyTorch 2.8. Check FlashAttention compatibility with your GPU and toolchain before installing.

```bash
conda create -n gmopd-verl python=3.12 -y
conda activate gmopd-verl
python -m pip install -e '.[huggingface]' -e './verl[vllm,math]' \
  'torch==2.8.0' 'vllm==0.11.0' 'transformers>=4.55.4,<5' \
  'flashinfer-python==0.3.1' latex2sympy2_extended packaging ninja psutil
python -m pip install --no-build-isolation 'flash-attn==2.8.1'
python -m pip check
```

After preparing the same checkpoints and prompts, launch four workers.

```bash
GPUS=4 bash verl_patch/gmopd_verl.sh \
  --student models/Qwen3-4B \
  --domains configs/six_domains.json \
  --output output/verl-01 \
  --steps 100
```

Each worker holds one full student and the current teacher. Transformers generates student responses, verl scores them, and the [GMOPD trainer](multi_opd/trainer.py) computes the meta-gradient. For a single GPU, set `GPUS=1` and use the same launcher.

The [original OPD and SCALE notes](README-OPD.md) describe separate experiments. The SCALE examples require additional extensions.

</details>

## 🔨 TODO

- [x] Release the training code, bundled verl source and CPU tests.
- [ ] Validate multi-GPU training with the bundled verl backend.
- [ ] Document how to run all six benchmark evaluators on an exported student.

## 📝 Citation

If you use GMOPD in your research, please cite our [paper](https://arxiv.org/abs/2612.32062).

```bibtex
@misc{hua2026gmopd,
  title         = {Multi-Teacher On-Policy Distillation via Gated Meta-Learning},
  author        = {Xingyuan Hua and Sheng Yue and Ju Ren},
  year          = {2026},
  eprint        = {2612.32062},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.32062}
}
```

For code questions, please [open an issue](https://github.com/HansenHua/GMOPD/issues). For correspondence about the paper, contact [Sheng Yue](mailto:yuesh5@mail.sysu.edu.cn).

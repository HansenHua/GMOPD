# 使用 Rethinking OPD 训练 GMOPD

## 安装本仓库中的 verl

在 GMOPD 根目录运行以下命令。[内置源码](../verl/) 来自 [Rethinking OPD 的固定提交](https://github.com/thunlp/OPD/tree/4532fd35ccfdde82adc918b265e4c964534e83d1/verl)。此版本的 `DataParallelPPOActor.compute_log_prob` 有四个返回值，GMOPD 使用第一个。只使用 Hugging Face 后端时可以跳过本节。

建议在独立的 Linux 环境中使用 Python 3.12 和支持 BF16 的 NVIDIA GPU。以下是根据[上游安装脚本](../verl/scripts/install_vllm_sglang_mcore.sh)整理的 vLLM 环境示例，需按本机 CUDA、PyTorch 和编译器版本选择兼容的 FlashAttention。此组合尚未在 GPU 上完成端到端验证。

```bash
python -m pip install -e '.[huggingface]' -e './verl[vllm,math]' \
  'torch==2.8.0' 'vllm==0.11.0' 'transformers>=4.55.4,<5' \
  'flashinfer-python==0.3.1' latex2sympy2_extended packaging ninja psutil
python -m pip install --no-build-isolation 'flash-attn==2.8.1'
python -m pip check
```

两个启动脚本都会把 `verl` 加入 `PYTHONPATH`。可以先验证 Python 使用的源码路径。

```bash
PYTHONPATH="$PWD/verl" python - <<'PY'
from pathlib import Path
import verl
from verl.workers.actor.dp_actor import DataParallelPPOActor

assert Path(verl.__file__).resolve() == Path("verl/verl/__init__.py").resolve()
print(verl.__version__, verl.__file__)
PY
```

## 每个领域独立训练教师

从同一个基座出发，为每个领域提供各自的 verl 格式训练集、留出验证集和奖励函数。数学示例使用上游项目中的奖励函数。路径和训练步数为示例。

```bash
BASE_MODEL=models/Qwen3-4B DOMAIN=math STEPS=150 GPUS=8 \
TRAIN_FILE=data/math.parquet VAL_FILE=data/math_val.parquet \
REWARD_FILE="$PWD/verl/verl/utils/reward_score/ttrl_math/__init__.py" \
REWARD_FN=reward_func bash verl_patch/train_teacher.sh
```

默认的 vLLM 张量并行度为 2。单卡训练教师时将 `GPUS` 改为 1，并在命令末尾加上 `actor_rollout_ref.rollout.tensor_model_parallel_size=1`。训练和验证的数学样本需包含 `prompt`、`data_source` 和 `reward_model.ground_truth`。

脚本按附录 C.1/C.4 设置 GRPO、256 个全局 prompt、每个 prompt 8 条回复、峰值学习率 1e-6，每 50 步保存并验证。以留出验证集选择检查点，避免使用测试分数。例如选择第 100 步时，将 FSDP 输出整理成 HF 教师。

```bash
PYTHONPATH="$PWD/verl" python -m verl.model_merger merge --backend fsdp \
  --local_dir output/grpo/math/global_step_100/actor --target_dir teachers/math
```

其他领域按各自任务提供验证器。代码执行需要隔离的单元测试环境，工具任务需要相应工具执行反馈。蒸馏阶段只读取 prompt，不能将验证和测试数据混入领域训练文件。

## 多教师蒸馏

```bash
GPUS=4 bash verl_patch/gmopd_verl.sh --student models/Qwen3-4B \
  --domains configs/six_domains.json --steps 100 --output output/gmopd-01
```

- `multi_opd/verl_adapter.py` 将学生轨迹封装为 DataProto，调用上游的 `DataParallelPPOActor.compute_log_prob`，使用返回四元组中的首项。每个域只调用自己的冻结教师，温度 1，top_k=0。
- 学生在同一个进程中使用 HF 生成。初始策略和适配后策略各生成一批。外层更新由 `multi_opd/trainer.py` 处理，直接把单批教师分数交给 PPO 的 `update_actor` 会丢失式 (8) 的元梯度。
- 通过 torchrun 做数据并行。每个域在各进程间对内梯度求均值，构造同一临时门。独立元批次的梯度也先同步，再用本地内层样本求 Hessian 与该向量的乘积并同步。所有领域加权完才执行 AdamW。
- 该路径每张卡需容纳完整学生和当前教师。资源不足时可用 HF 后端分离教师设备。以上路径未包含 Ray/FSDP 对学生二阶反传的分片支持。

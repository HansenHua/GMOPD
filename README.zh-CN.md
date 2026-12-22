# GMOPD

**Multi-Teacher On-Policy Distillation via Gated Meta-Learning**

Xingyuan Hua, Sheng Yue, and Ju Ren

[English](README.md) · [项目主页](https://hansenhua.github.io/gmopd-website/) · [arXiv](https://arxiv.org/abs/2612.32062) · [论文 PDF](https://hansenhua.github.io/gmopd-website/gmopd.pdf) · [verl 接入说明](verl_patch/INTEGRATION.md)

本仓库提供 GMOPD 的 PyTorch 实现，包含多教师在线策略蒸馏、秩门控元学习、模型导出和评估指标计算。

**仓库已包含 [verl 源码](verl/)**，直接克隆即可获取。默认使用 Hugging Face 后端。使用 GRPO 训练教师或用 verl 计算教师对数概率时，请按 [verl 环境说明](verl_patch/INTEGRATION.md) 安装随仓库提供的版本。学生采样使用 Transformers，元梯度和外层更新由 [GMOPD 训练器](multi_opd/trainer.py) 完成。

## 源码来源

`verl/` 完整保留了 [THUNLP 的 Rethinking OPD 项目中使用的 verl 版本](https://github.com/thunlp/OPD/tree/4532fd35ccfdde82adc918b265e4c964534e83d1/verl)，版本文件标记为 `0.7.0.dev`。该目录附有 [Apache 2.0 许可证](verl/LICENSE) 和 [版权声明](verl/Notice.txt)。GMOPD 的对接代码位于 [verl_adapter.py](multi_opd/verl_adapter.py) 和 [verl_patch/](verl_patch/)。

训练 GMOPD 请使用下方的 `multi_opd.cli` 或 [verl_patch/](verl_patch/) 脚本。原仓库的 [OPD 和 SCALE 说明](README-OPD.md)、`grpo.sh`、`on_policy_distillation.sh` 和 `verl_example/` 保留供参考。SCALE 示例依赖其专用扩展，本仓库内置的 verl 版本未包含这些扩展。

## 方法与实现

| 论文 | 实现 | 关键约束 |
| --- | --- | --- |
| 式 (3)–(6)、附录 A | `multi_opd/rollout.py`、`objective.py` | 学生自己采样，只用所在域的冻结教师打分。对回复 token 求和，对 prompt 求均值。 |
| 式 (7)–(8) | `multi_opd/trainer.py` | 每个域从同一初始化出发。适配后重新采样，重放原内层样本计算 Hessian 与向量的乘积。按 ρ 加权后只做一次外层更新。 |
| 式 (9)–(10) | `multi_opd/lora.py`、`trainer.py` | 冻结 W₀。每个目标层有共享 A、B 和秩门 ω。内层只更新 ω，A、B 只收到零步损失的梯度。 |
| 式 (11)–(17) | `trainer.py`、`objective.py` | 按完整轨迹估计重叠率。提供已知平滑常数时的步长上限和真实 KL 对应的理论下界。 |
| 式 (36)–(38) | `multi_opd/metrics.py` | 教师恢复率、独立 OPD 恢复率和跨域干扰。 |

式 (5) 中的参考项相消，代码直接计算 `log π_student − log π_teacher`，等价于减去教师相对基座的奖励，再加学生相对基座的 KL。求导时对截至当前 token 的前缀概率比求导，减去条件均值为零的基线，保留未来回报和二阶项。测试用可枚举的变长策略直接核对精确梯度与 Hessian。

## 运行

建议 Python 3.10–3.12。训练需要 HF 格式的共同基座、同词表且从该基座独立训练的教师，以及各自的训练 prompt。模型需要支持聊天模板和七类独立线性投影。用小型 Qwen3 验证时使用了 PyTorch 2.6 和 Transformers 4.53.2。

```bash
python -m pip install -e ".[huggingface]"
python -m unittest discover -s tests -v
python -m multi_opd.cli metrics configs/table1_scores.json
```

复制或编辑 `configs/six_domains.json`。路径相对于运行命令的目录，每项包含唯一的 `name`、教师路径 `teacher`、训练文件 `data` 和可选正权重 `weight`。每个域独立归一化前的默认权重为 1，所有权重归一化后求和为 1。可以为每位细分教师列一项。数据支持含 `prompt` 列的 Parquet，或每行一个对象的 JSONL，例如

```json
{"prompt":[{"role":"user","content":"计算 19 × 23。"}]}
```

也接受字符串 prompt。每个域每步从去重池中无放回抽取 256 条内层、128 条元批次 prompt，两个集合不重合。默认每个域至少需要 384 条不同的 prompt。多进程下两个全局批量均须能被进程数整除。

```bash
python -m multi_opd.cli train --student models/Qwen3-4B \
  --domains configs/six_domains.json --output output/run-01 --steps 100
```

`--steps 100` 仅为示例。教师 GRPO、使用 Rethinking OPD 的 verl 打分和多卡运行见 [接入说明](verl_patch/INTEGRATION.md)。HF 路径可用 `--teacher-device cuda:1` 单独放置教师。每次只载入当前域教师，减小常驻显存，代价是重复加载。二阶导数使用 eager attention，长序列开销大，可用 `--offload-activations` 将保存的张量转移到 CPU。数据并行的每个进程保留一份完整学生模型。

每次训练使用新的输出目录。生成 `run.json`、`metrics.jsonl`、`adapter.safetensors` 和可独立部署的 `student/`。导出时只合并共享的 `B diag(ω) A`，不保留单域临时门或教师。

## 设置与消融

- 附录 C.4 规定 rank 64，目标为 q/k/v/o/gate/up/down 投影，LoRA 学习率 5e-6，门控外层学习率 1e-3。使用 AdamW、β=(0.9, 0.95)、衰减 0.1、全局梯度裁剪 1.0 和余弦调度。CUDA 基座用 BF16，适配器主参数用 FP32，CPU 测试用 FP32。
- 关闭 thinking，温度 1，不做 top-k/top-p 截断，最多生成 16,384 个 token。用 `--max-new-tokens`、`--micro-batch`、`--inner-prompts`、`--meta-prompts` 调整规模。
- 论文未指定内层 η、门初始化和下尾比例。代码取 `--eta 0.001`、ω=0.5、B=0、`--tail 0.25`。门越界时投影到 [0,1]，反传包含投影的导数。式 (14) 的常数并未给出，训练不会声称满足指定的 KL 半径。
- 表 2 对应 `--mode gmopd`、`--mode no-meta`（即时损失同时训练门和 A/B）、`--mode no-gate`（固定全开，内层适配完整 A/B）。`--mode mopd` 使用普通 LoRA 即时反向 KL。即时方法合并两批 prompt 以保持样本数量。表 3 可设 `--rank` 为 8、16、32、64 或 128。

## 评估与结果边界

日志记录分域共享和适配后的轨迹 KL 样本均值、重叠率、每 token 的教师对数似然与学生采样熵、截断率、长度、门均值、内层参数量、耗时和显存。轨迹重叠率用 `mean(min(1, exp(log P_teacher − log P_student)))`。有限样本 KL 可能为负，不能把它当成严格证书。

六域依次使用 AIME25、LiveCodeBench v6、GPQA-Diamond、IFBench、BFCL-v4 和 MMLU-Pro 的官方评分。将同一批评测下的分数按 `configs/table1_scores.json` 的格式传入 `metrics`。该文件摘自论文表 1，仅用于核算指标。恢复率可以超过 1，分母为 0 时会报错。下尾取最低的 ceil(域数 × tail) 个域的均值。可附加 `after` 字段，按更新域、评估域提供更新后成绩，计算与 `student` 的差值。

用 `python -m pip install -e ".[plot]"` 安装绘图依赖。运行 `python plot/plot_curve.py scores.csv --output curves.pdf`，输入 CSV 的列为 `model,domain,method,step,seed,score`。各点按种子取均值，至少两个种子才绘制样本标准差。

本仓库提供 GMOPD 训练和指标计算。完整六域教师、训练集、交互式工具环境和官方评分器需另备。未重跑论文的大规模实验，外部基线的论文分数也未作为运行结果导入。

# 第二阶段工作交接文档：ACT baseline 诊断与改进

> 本文供新聊天窗口中的 GPT/协作者快速了解项目背景、已完成工作和下一步实验入口。

- **交接日期**：2026-08-28
- **项目目录**：`/home/seer/projects/jaywoobot`
- **当前阶段**：第一阶段已完成；第二阶段尚未正式制定最终实验计划
- **用户偏好**：用户希望自己手动执行命令和编写代码，助手负责解释、设计实验、分析输出和逐步指导；除非用户明确要求，不要直接大规模修改工程。

---

## 1. 项目目标

项目希望通过纯仿真学习 LeRobot 的完整机器人学习流程，策略路线暂定：

```text
ACT -> Diffusion Policy -> VLA
```

当前任务是 PushT：

```text
Push the T-shaped block onto the T-shaped target.
```

第一阶段使用 LeRobot 官方公开数据集，不采集自定义仿真数据。

---

## 2. 当前软件和硬件

```text
OS: Ubuntu 24.04
Python: 3.12.3
GPU: NVIDIA RTX 5070 Ti 16GB
LeRobot: 0.6.1
 gym-pusht: 0.1.6
PyTorch: 2.11.0+cu130
FFmpeg: 6.1.1
Package manager: uv
```

项目依赖定义在：

```text
pyproject.toml
```

安装依赖：

```bash
uv sync
```

不要随意升级 LeRobot 或 PyTorch；当前 baseline 已在上述版本上成功运行。

---

## 3. 已完成的工作

### 工程与检查脚本

已完成并验证：

```text
scripts/check_env.py
scripts/inspect_dataset.py
scripts/read_sample.py
scripts/test_dataloader.py
Makefile
```

常用检查：

```bash
make check-env
make inspect-dataset
make read-sample
make test-dataloader
```

### 数据集

使用：

```text
lerobot/pusht
```

元数据：

```text
format: v3.0
fps: 10
episodes: 206
frames: 25650
tasks: 1
```

样本字段和形状：

```text
observation.image: (3, 96, 96), float32
observation.state: (2,), float32
action:             (2,), float32
task: string
```

官方 LeRobot 数据集已经符合标准格式，因此本阶段没有手工清洗或转换数据。LeRobot/Hugging Face 自动下载、缓存和读取；正式训练时 LeRobot 内部构建 Dataset/DataLoader/processor。

### ACT baseline

训练命令：

```bash
uv run lerobot-train \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --dataset.repo_id=lerobot/pusht \
  --env.type=pusht \
  --output_dir=outputs/act_pusht_baseline \
  --job_name=act_pusht_baseline \
  --steps=20000 \
  --batch_size=8 \
  --num_workers=0 \
  --env_eval_freq=5000 \
  --eval.n_episodes=10 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --save_checkpoint=true \
  --save_freq=5000 \
  --wandb.enable=false \
  --seed=42
```

训练成功生成：

```text
outputs/act_pusht_baseline/checkpoints/005000/
outputs/act_pusht_baseline/checkpoints/010000/
outputs/act_pusht_baseline/checkpoints/015000/
outputs/act_pusht_baseline/checkpoints/020000/
```

模型约 52M 参数。训练约 12 分 54 秒，无 OOM、NaN 或中断。

### 20k checkpoint 的 100 episode 评估

结果文件：

```text
outputs/eval_act_020000_100ep/eval_info.json
```

关键指标：

```text
n_episodes:      100
avg_sum_reward:  31.097046728712343
avg_max_reward:   0.34213697508329616
pc_success:       0.0
```

100 个 episode 全部 `success=false`。

部分轨迹有局部推动迹象：

```text
max_reward 最高约 0.9591
部分 sum_reward > 100
最高 sum_reward 约 138.56
```

当前判断：模型不是完全不动，而是没有稳定完成任务。训练 loss 收敛不代表在线 rollout 成功。

---

## 4. 当前 ACT 配置中的关键风险点

训练日志中重要配置：

```text
n_obs_steps=1
chunk_size=100
n_action_steps=100
use_vae=true
vision_backbone=resnet18
learning_rate=1e-5
batch_size=8
steps=20000
```

特别注意：`n_action_steps=100` 意味着策略预测一个 action chunk 后连续执行 100 步才重新规划。PushT 单局约 300 step，约只有 3 次闭环重新规划。这可能导致：

- 观测更新不够频繁；
- 早期小误差不能及时纠正；
- agent 状态偏离示范分布后误差累积；
- 目标附近需要精细控制时难以完成。

这只是候选假设，必须通过单变量实验和视频确认，不能直接当作已证实原因。

---

## 5. 第二阶段建议的实验顺序

用户会在新聊天窗口中打开 plan 模式，届时先讨论并确认计划，不要未经确认就批量训练。

推荐初始计划：

### Step A：完成统一 checkpoint 对比

20k 已经完成 100 episode 评估。还建议评估：

```text
005000
010000
015000
```

模板：

```bash
uv run lerobot-eval \
  --policy.path=outputs/act_pusht_baseline/checkpoints/005000/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=100 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --eval.recording=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --output_dir=outputs/eval_act_005000_100ep \
  --job_name=eval_act_005000_100ep \
  --seed=42
```

只替换 checkpoint 和输出目录即可得到 10k/15k 版本。

汇总指标：

```bash
for f in \
  outputs/eval_act_005000_100ep/eval_info.json \
  outputs/eval_act_010000_100ep/eval_info.json \
  outputs/eval_act_015000_100ep/eval_info.json \
  outputs/eval_act_020000_100ep/eval_info.json
do
  echo "== $f =="
  uv run python -c \
    "import json,sys; d=json.load(open(sys.argv[1])); print(d['overall'])" \
    "$f"
done
```

注意使用 `uv run python`，当前 shell 中裸 `python` 可能不存在。

### Step B：统计 reward 分布

```bash
uv run python - <<'PY'
import json
from pathlib import Path
from statistics import mean, median

path = Path("outputs/eval_act_020000_100ep/eval_info.json")
data = json.loads(path.read_text())
m = data["overall"]
sum_rewards = m["sum_rewards"]
max_rewards = m["max_rewards"]
successes = m["successes"]

print("episodes:", len(sum_rewards))
print("successes:", sum(successes))
print("success_rate:", sum(successes) / len(successes))
print("sum_reward_mean:", mean(sum_rewards))
print("sum_reward_median:", median(sum_rewards))
print("sum_reward_max:", max(sum_rewards))
print("sum_reward_zero_count:", sum(r == 0 for r in sum_rewards))
print("max_reward_mean:", mean(max_rewards))
print("max_reward_median:", median(max_rewards))
print("max_reward_max:", max(max_rewards))

print("\\nTop 10 episodes by max_reward:")
for i in sorted(range(len(max_rewards)), key=max_rewards.__getitem__, reverse=True)[:10]:
    print(f"episode={i:03d} sum_reward={sum_rewards[i]:.4f} max_reward={max_rewards[i]:.4f} success={successes[i]}")
PY
```

### Step C：查看视频，分类失败模式

视频目录：

```text
outputs/eval_act_020000_100ep/videos/pusht_0/
```

重点观察：

```text
A: agent 几乎不动
B: agent 移动但没有接触积木
C: 接触并推动，但方向错误
D: 接近目标但最终对不齐
E: 有些初始状态成功趋势明显，有些完全失败
```

视频是诊断工具。不要只看 JSON 的最终 success。

### Step D：控制频率/动作执行长度 ablation

在其余配置保持不变的前提下，对比：

```text
baseline: n_action_steps=100
实验 1:    n_action_steps=10
实验 2:    n_action_steps=1（必要时）
```

目标是验证频繁重新观察和规划是否能缓解闭环误差。建议先做短 smoke test，再决定是否完整训练 20k 并进行 100 episode 评估。

这里必须确认 LeRobot 0.6.1 对 `n_action_steps` 的 CLI 覆盖语法和 ACT 配置行为；不要凭猜测执行大量实验。

### Step E：再决定训练规模、超参数或策略路线

根据结果：

- 若缩短 action horizon 后 success 明显提升：继续研究 ACT 控制频率；
- 若 reward 提升但 success 仍为 0：继续视频诊断，考虑训练步数或数据/接口问题；
- 若所有 checkpoint/config 都为 0 success：优先检查 processor、action 接口、环境-数据匹配，再考虑策略替换；
- ACT baseline 诊断完成后，再用相同数据集和评估协议进入 Diffusion Policy。

---

## 6. 新聊天窗口开始时应先做什么

建议新窗口先阅读：

```text
docs/phase1_work_report.md
docs/phase2_handoff.md
```

然后确认：

1. 是否需要先完成 5k/10k/15k 的 100 episode 评估；
2. 是否先做视频失败模式分析；
3. 是否以 `n_action_steps` 为第一个单变量实验；
4. 每个实验的训练步数、评估 episode 数和输出目录命名；
5. 如何记录实验表格，避免多个实验混淆。

推荐每个实验记录：

```text
实验编号
策略类型
数据集 revision
seed
steps
batch_size
learning_rate
n_obs_steps
chunk_size
n_action_steps
训练 loss 曲线/末值
100ep success
avg_sum_reward
avg_max_reward
失败模式
结论
```

---

## 7. 不要误判的事项

- 官方 `lerobot/pusht` 当前不需要手工预处理；
- `scripts/test_dataloader.py` 不是正式训练 DataLoader，只是接口测试；
- 10 episode eval 是快速监控，不足以选最佳 checkpoint；
- 视频数量少于评估 episode 数是 LeRobot 的保存上限行为，不代表评估数量少；
- `task_description/task` warning 当前对 ACT 不构成已知致命错误，ACT 不依赖语言输入；
- `gym id ... not found, attempting to import gym_pusht` 是自动导入提示，不等于评估失败；
- loss 下降不能替代 success rate；
- 不要同时改多个关键参数；
- 不要把模型、视频、缓存和 `outputs/` 提交到 Git；
- Shell 中使用英文半角标点，避免输入中文全角 `；` 等字符。

---

## 8. 当前一句话状态

> LeRobot + PushT + ACT 的标准数据、训练、checkpoint 和仿真评估链路已验证成功；20k ACT baseline 在 100 episode 下成功率为 0%，下一阶段应基于统一评估、reward 分布和视频诊断，采用单变量实验寻找失败原因，而不是直接盲目增加训练步数。

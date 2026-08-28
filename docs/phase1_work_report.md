# 第一阶段工作报告：LeRobot + PushT + ACT 训练与仿真评估

- **项目**：JAYWOOBOT
- **阶段**：第一阶段——基于 LeRobot 的标准 ACT 训练链路验证
- **日期**：2026-08-28
- **工作目录**：`/home/seer/projects/jaywoobot`
- **硬件环境**：Ubuntu 24.04、Python 3.12.3、NVIDIA RTX 5070 Ti 16 GB
- **核心软件**：LeRobot 0.6.1、gym-pusht 0.1.6、PyTorch 2.11.0+cu130、FFmpeg 6.1.1

---

## 1. 阶段目标

本阶段不是追求最终最优策略，而是验证以下端到端链路是否能够稳定工作：

```text
环境安装
  -> PushT 环境检查
  -> Hugging Face 数据集获取
  -> 数据集元数据检查
  -> 单样本读取
  -> DataLoader batch 检查
  -> ACT 离线训练
  -> checkpoint 保存
  -> checkpoint 加载
  -> PushT 仿真 rollout
  -> 10 episode 快速评估
  -> 100 episode 正式评估
```

阶段性结论：

> **工程流程已经跑通；算法效果尚未达标。**

当前 ACT 模型的训练 loss 稳定下降，也出现了一些局部推动行为，但在 100 episode 正式评估中成功率为 0%，因此不能认为该 baseline 已经学会稳定完成 PushT。

---

## 2. 项目结构与已完成代码

当前项目中的主要文件：

```text
pyproject.toml              依赖与项目配置
uv.lock                    uv 锁定文件
Makefile                   常用检查命令
README.md                  项目简介
scripts/check_env.py       环境、CUDA、PushT 检查
scripts/inspect_dataset.py 数据集元数据检查
scripts/read_sample.py     单样本读取与 shape/dtype 检查
scripts/test_dataloader.py DataLoader batch 检查
src/jaywoobot/             Python 包目录
configs/                   配置目录（后续扩展）
docs/                      项目报告与阶段交接文档
outputs/                   训练、评估输出（不提交到 Git）
```

本阶段没有手写 ACT 网络、loss、optimizer、trainer、评估循环或数据下载器。这些功能均由 LeRobot 提供。项目中写的脚本主要用于理解和验证框架接口。

已完成的 Git 提交包括：

```text
d00fdd3 chore:initialize jaywoobot dependencies
62c9c71 feat: add simulation environment check
08b4732 feat: add dataset inspection and sample loading
b4eb217 test: validate LeRobot dataloader batches
```

`.gitignore` 已加入生成式实验产物的忽略规则，包含 `outputs/`、模型、视频、缓存和 W&B 等内容；如尚未提交，可在确认后提交：

```bash
git add .gitignore docs/
git commit -m "docs: summarize phase one ACT baseline"
```

---

## 3. 环境检查

运行：

```bash
make check-env
```

或：

```bash
uv run python scripts/check_env.py
```

检查内容：

- Python、LeRobot、gym-pusht、PyTorch 版本；
- CUDA 是否可用；
- GPU 是否被 PyTorch 识别；
- `gym_pusht/PushT-v0` 是否可创建；
- `env.reset(seed=42)` 是否成功；
- `env.step(action)` 是否成功。

已确认：

```text
LeRobot 0.6.1
 gym-pusht 0.1.6
torch 2.11.0+cu130
CUDA 可用
GPU: NVIDIA GeForce RTX 5070 Ti
PushT reset/step 成功
```

FFmpeg 检查：

```bash
ffmpeg -version
ffprobe -version
```

FFmpeg 可用后，视频读取和评估视频处理链路正常。数据集中的视频可以被读取，评估视频检查结果为 H.264、384x384、10 FPS、300 帧、30 秒。

---

## 4. 数据获取、数据处理与数据加载

这是本阶段最重要的概念总结。

### 4.1 数据来源

本阶段直接使用 LeRobot 官方公开数据集：

```text
lerobot/pusht
```

训练命令中的：

```bash
--dataset.repo_id=lerobot/pusht
```

表示从 Hugging Face Hub 获取这个数据集。

首次运行检查脚本或训练命令时，LeRobot/Hugging Face 会自动下载并缓存数据；之后通常优先使用本地缓存。项目没有手写下载器。

### 4.2 数据集内容

已检查到：

```text
format: v3.0
fps: 10
total_episodes: 206
total_frames: 25650
total_tasks: 1
```

主要 feature：

```text
observation.image
observation.state
action
task
```

任务文本：

```text
Push the T-shaped block onto the T-shaped target.
```

样本形状：

```text
observation.image: (3, 96, 96), float32
observation.state: (2,), float32
action:             (2,), float32
```

### 4.3 当前数据集是否需要手工处理？

对于已经符合 LeRobot 标准格式的官方 `lerobot/pusht`：

> **不需要我们手工清洗、拆视频、转换 tensor 或重新制作数据集。**

这并不意味着训练时没有数据处理，而是处理由 LeRobot 内部完成。大致流程是：

```text
从 Hugging Face 下载/读取缓存
  -> 读取 episode、frame 和 metadata
  -> 解码需要的视频帧
  -> 取出 observation、state、action
  -> 组成时间窗口/动作 chunk
  -> 转换成 PyTorch Tensor
  -> 根据策略配置进行归一化
  -> 组成 batch
  -> 送入 ACT
```

因此当前项目可以直接从数据集 ID 启动训练：

```text
官方 LeRobot 数据集
  -> LeRobotDataset 内部加载
  -> LeRobot 内部 processor/DataLoader
  -> lerobot-train
```

### 4.4 我们的 DataLoader 测试做了什么？

运行：

```bash
make test-dataloader
```

该脚本使用 `LeRobotDataset` 读取数据，并用 PyTorch `DataLoader` 取一个 batch，确认：

```text
batch image:  (4, 3, 96, 96)
batch state:  (4, 2)
batch action: (4, 2)
```

它只是接口验证脚本，不是正式训练所使用的自定义 DataLoader。正式训练时，`lerobot-train` 自己构建数据集、采样逻辑、processor 和训练循环。

### 4.5 如果以后切换到自定义数据集

自定义数据集不能直接假设字段和 shape 一定正确，需要经历：

```text
采集 demonstration
  -> 对齐 observation/state/action/timestamp
  -> 整理 episode
  -> 转换为 LeRobot 数据格式
  -> 编写 metadata/features/tasks
  -> 计算或检查统计量
  -> 单样本检查
  -> DataLoader batch 检查
  -> 小规模训练
  -> 正式训练与评估
```

此时必须重新确认：

- 图像字段名、尺寸、通道顺序；
- state/action 字段名和维度；
- fps 与环境控制频率；
- episode 边界；
- action 的单位、范围和归一化方式；
- 任务文本或 task id；
- 训练数据和评估环境的观测/动作接口是否一致。

---

## 5. 本阶段 ACT 训练命令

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

关键配置：

```text
policy.type              act
policy.device            cuda
dataset.repo_id          lerobot/pusht
env.type                 pusht
steps                    20000
batch_size               8
num_workers              0
env_eval_freq             5000
eval.n_episodes            10
save_freq                 5000
seed                      42
```

本次 ACT 的重要内部配置包括：

```text
vision_backbone           resnet18
pretrained_backbone       ResNet18 ImageNet 权重
n_obs_steps               1
chunk_size                100
n_action_steps            100
use_vae                   true
learning rate             1e-5
weight decay              1e-4
```

当前设置下，一个观测会预测长度为 100 的动作 chunk，并执行 100 步后再重新规划。PushT 单局约 300 step，因此一局大约只有 3 次重新规划。这是后续需要做单变量对照的重要参数。

---

## 6. 训练输出与 checkpoint

训练生成：

```text
outputs/act_pusht_baseline/checkpoints/005000/
outputs/act_pusht_baseline/checkpoints/010000/
outputs/act_pusht_baseline/checkpoints/015000/
outputs/act_pusht_baseline/checkpoints/020000/
```

每个 checkpoint 包含：

```text
pretrained_model/
  config.json
  model.safetensors
  policy_preprocessor.json
  policy_postprocessor.json
  train_config.json
training_state/
```

评估时加载：

```text
--policy.path=outputs/act_pusht_baseline/checkpoints/020000/pretrained_model
```

其中：

- `pretrained_model/` 用于推理和评估；
- `training_state/` 用于从训练状态继续训练。

模型参数量：

```text
51,588,994，约 52M
```

---

## 7. 训练结果

训练约 12 分 54 秒完成，吞吐约 215~219 samples/s，未出现 OOM、NaN 或训练中断。

训练 loss：

| Step | Total loss | L1 loss | KL loss |
|---:|---:|---:|---:|
| 200 | 6.215 | 0.632 | 0.558 |
| 1,000 | 2.011 | 0.492 | 0.152 |
| 5,000 | 0.513 | 0.355 | 0.016 |
| 10,000 | 0.326 | 0.284 | 0.004 |
| 15,000 | 0.266 | 0.244 | 0.002 |
| 20,000 | 0.234 | 0.221 | 0.001 |

解释：

- `loss`：ACT 总训练损失；
- `l1_loss`：动作重建误差；
- `kld_loss`：ACT VAE 相关 KL 正则项；
- `grdn`：梯度范数，主要用于监测异常；
- `lr`：学习率；
- `smp/s`：样本吞吐率；
- `mem_gb`：显存占用。

训练 loss 下降只说明离线动作拟合变好了，不等于策略能在环境中成功完成任务。

---

## 8. 训练期间的 10 episode 评估

| Checkpoint | avg_sum_reward | avg_max_reward | success |
|---:|---:|---:|---:|
| 5000 | 31.20 | 0.2413 | 0% |
| 10000 | 46.75 | 0.4368 | 0% |
| 15000 | 18.50 | 0.2204 | 0% |
| 20000 | 27.81 | 0.3372 | 0% |

这类评估用于快速监控，不宜作为最终结论。10 episode 的样本量太小，容易受随机初始状态影响。

注意：虽然统计了 10 episode，但日志中只保存了少量视频，这是 LeRobot 的视频保存上限行为，不代表只评估了少量 episode。

---

## 9. 100 episode 正式评估

20k checkpoint 的正式评估命令：

```bash
uv run lerobot-eval \
  --policy.path=outputs/act_pusht_baseline/checkpoints/020000/pretrained_model \
  --env.type=pusht \
  --eval.n_episodes=100 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --eval.recording=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --output_dir=outputs/eval_act_020000_100ep \
  --job_name=eval_act_020000_100ep \
  --seed=42
```

结果文件：

```text
outputs/eval_act_020000_100ep/eval_info.json
```

关键结果：

```text
n_episodes:      100
avg_sum_reward:  31.097046728712343
avg_max_reward:   0.34213697508329616
pc_success:       0.0
```

100 个 episode 的 `successes` 全部为 `false`。

但部分轨迹有明显的局部行为：

- 最高 `max_reward` 约为 `0.9591`；
- 部分 `sum_reward` 超过 100；
- 最高累计 reward 约为 `138.56`。

因此当前更准确的描述是：

> 模型没有稳定完成任务，但可能已经学到部分移动、接触和推动行为。

---

## 10. 评估指标与实验方法论

建议按以下优先级判断模型：

```text
success rate
  > avg_max_reward
  > avg_sum_reward
  > train loss
```

### success rate

最终任务指标：

```text
成功 episode 数 / 总 episode 数
```

### avg_max_reward

每局曾达到的最高 reward 的平均值，回答：

> 模型有没有把积木推到接近目标的位置？

### avg_sum_reward

整局累计 reward 的平均值，回答：

> 模型整个 rollout 过程中产生了多少有效接近/推动行为？

它不是成功率的替代品。

### 为什么 loss 下降但 rollout 仍失败？

训练时模型主要看到数据集分布中的观测，并学习预测示范动作；rollout 时模型自己行动，早期小误差可能导致环境状态偏离示范分布，后续输入越来越陌生，形成：

```text
distribution shift（分布偏移）
compounding error（误差累积）
```

因此离线模仿损失下降与在线闭环任务成功可以不一致。

### 实验设计原则

1. 一次只改一个关键变量；
2. 训练集、seed、训练步数和评估协议尽量保持一致；
3. 不默认最后 checkpoint 最好；
4. 用 success rate 选择 checkpoint；
5. 用 reward 分布和视频诊断失败模式；
6. 不因为 loss 很低就盲目延长训练；
7. 先建立 baseline，再做单变量 ablation。

---

## 11. 当前问题判断与后续候选方向

当前 ACT baseline 的主要问题不是工程链路，而是闭环任务表现：

```text
训练拟合正常
  -> 局部 reward 行为存在
  -> 100 episode success = 0%
```

可能原因包括：

- `n_action_steps=100` 执行时间过长，重新观察和纠错太少；
- 模仿学习中的分布偏移和误差累积；
- 训练规模或训练步数不足；
- 动作 chunk 与 PushT 控制频率不匹配；
- 需要通过视频确认的观测、接触、方向或精细对齐问题；
- 仍需排除环境接口、动作归一化或 processor 配置问题。

建议后续顺序：

1. 统一评估 5k、10k、15k checkpoint（20k 已完成）；
2. 汇总四个 checkpoint 的 100 episode 指标；
3. 查看高 reward 与低 reward 视频，分类 A/B/C/D 失败模式；
4. 只改变 `n_action_steps` 做 100、10、1 的控制频率对照；
5. 根据结果再决定是否增加训练、调整超参数或进入 Diffusion Policy。

---

## 12. 本阶段最终结论

截至 2026-08-28：

> JAYWOOBOT 已经完成了基于 LeRobot 的 PushT + ACT 训练和仿真评估基础设施验证。官方数据集可以直接从 Hugging Face 下载/缓存，并由 LeRobot 内部完成加载、预处理、归一化和 batch 组织；当前不需要手工处理官方数据集，也不需要自己实现训练器或评估器。ACT 训练过程稳定并保存了 4 个 checkpoint，但 20k checkpoint 的 100 episode 正式评估成功率为 0%。因此第一阶段的工程目标完成，性能目标尚未完成，项目进入基于统一评估协议的诊断和实验阶段。

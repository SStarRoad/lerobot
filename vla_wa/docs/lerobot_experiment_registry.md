# LeRobot MiniWalle-SmolVLA Experiment Registry

本文档记录 MiniWalle-SmolVLA 训练实验的复现入口、核心配置和主要验证问题。当前只补录最近两次实验；更早 baseline 暂不追溯。

## Experiment 2: v1_2 Mixture Scaling

- 实验名称: `miniwalle_smolvla_basic_temporal_spatial_dance_text2action_v1_plus_v1_2_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment2_v1_2_mixture.sh`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_basic_temporal_spatial_dance_text2action_v1_plus_v1_2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_basic_temporal_spatial_dance_text2action_v1_plus_v1_2_chunk100`
- dataset 概况: `episodes=2478`, `frames=160214`, `tasks=746`, `fps=10`
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=200000`
- 保存配置: `save_freq=50000`, `save_steps=5000,10000,20000`

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment2_v1_2_mixture.sh
```

主要想验证的问题:

- 在原有训练范式下，扩大 temporal/spatial 组合动作数据量是否能改善组合动作表现。
- `chunk_size=100` 是否足够覆盖长组合动作。
- scaling 数据后，集内/集外组合动作是否能自然泛化。

当前观察结论:

- 数据量更大，但仍存在 suffix frame 使用完整 instruction 训练的问题。
- 对部分组合动作，尤其后半段动作和重复计数，表现仍不稳定。
- raw action 仍有抽风，需要滤波兜底。

后续关联实验:

- Experiment 3 用 instruction-aligned v2 sampling 修复完整 instruction 与中后段 suffix frame 的错配问题。
- 后续 velocity/smoothness loss 实验用于缓解 raw action 抽风。

## Experiment 3: Instruction-Aligned v2 Sampling

- 实验名称: `miniwalle_smolvla_dance_atomic_instruction_aligned_v2_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment3_instruction_aligned_v2.sh`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_plus_instruction_aligned_v2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_dance_atomic_instruction_aligned_v2_chunk100`
- dataset 概况: `episodes=7385`, `frames=381588`, `tasks=409`, `fps=10`
- 数据组成: baseline 跳舞/8 原子动作 `episodes=878`, `frames=69533`, `tasks=9`; instruction aligned v2 `episodes=6507`, `frames=312055`, `tasks=400`
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=100000`
- 保存配置: `save_freq=20000`, `save_steps=5000,10000`
- dataset rebuild: `.venv/bin/python vla_wa/scripts/build_miniwalle_instruction_aligned_v2_dataset.py --overwrite`

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment3_instruction_aligned_v2.sh
```

主要想验证的问题:

- 修复完整 instruction 从中后段 suffix frame 采样训练的问题后，集内组合动作是否改善。
- 对“同时动作”和“两步动作”这类 instruction-aligned 数据，aligned sampling 是否比普通 sliding sampling 更有效。
- 不混入 v1_2 的情况下，只用跳舞 + 8 原子动作 + v2 aligned temporal/spatial 是否能提升组合动作质量。

当前观察结论:

- 集内交集 prompt 表现改善明显，例如 `一边抬起双手，一边点头一下`、`第一步挥右手一下，第二步点头一下`。
- 集外长程组合仍一般，例如 `点头三次后挥手两次` 中后半段挥手不够明显。
- aligned sampling 对 instruction/frame 对齐问题有效，但还不能完全解决长程计数、后半段动作幅度、raw action 抽风和平滑问题。

后续关联实验:

- velocity/smoothness loss: 解决 raw action 抽风，减少对推理后处理滤波的依赖。
- short-action termination: 解决固定 100 frames 输出导致短动作后半段冗余的问题。
- action history / previous action chunk: 解决长程任务进度不可见的问题。

## Experiment 4: Normalized Velocity Matching Smoothness

- 实验名称: `miniwalle_smolvla_aligned_v2_smoothness_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment4_smoothness.sh`
- config: `/data/kirby/lerobot/vla_wa/configs/experiments/experiment4_smoothness.yaml`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_plus_instruction_aligned_v2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_aligned_v2_smoothness_chunk100`
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=100000`
- loss 配置: `action_velocity_loss_weight=1.0`, `action_velocity_huber_delta=2.0`
- tracking: W&B project `miniwalle-smolvla`, run `miniwalle_smolvla_aligned_v2_smoothness_chunk100`

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment4_smoothness.sh
```

主要想验证的问题:

- 在 Experiment 3 的 instruction-aligned sampling 基础上，增加 `huber(pred_v - gt_v)` 是否能缓解 raw action 抽风。
- normalized action space 的速度匹配是否足够减少对推理后 EMA/speed-limit 滤波的依赖。

当前观察结论:

- W&B 中 `loss/loss` 与 `loss/bc_loss` 基本重合，训练稳定，没有发散。
- `loss/action_velocity_weighted_loss` 大多在较小量级，说明该项没有主导训练。
- 导出 `100000` checkpoint 的固定 prompt 后，`点头三次后挥手两次` 的 raw GIF 仍然明显抽风。
- 该 prompt 的 raw frame 相邻帧最大变化仍较大，例如 `neck` 约 `12.32`、`head_pitch` 约 `11.36`、`left_shoulder_pitch` 约 `8.21`。
- 与 Experiment 3 raw 对比，Experiment 4 的 raw 平滑性没有显著改善。

问题复盘:

- 当前 loss 约束的是 normalized action space 中的 `pred_v - gt_v`，更像“速度模式贴近训练数据”，不是“最终关节角度不要大跳”。
- GIF 中看到的问题发生在反归一化后的真实关节角度空间，normalized loss 数值很小不等价于真实关节每帧 delta 很小。
- Huber 对大误差会转为近似 L1，训练更稳，但对尖峰跳变的压制不够强。
- 一阶速度匹配没有直接惩罚速度方向快速反转，无法充分解决 acceleration/jerk 型抽动。

后续关联实验:

- Experiment 5 改为 denormalized joint-space velocity cap + acceleration loss，直接约束最终 GIF 可见的 raw frame 抽风。

## Experiment 5: Denormalized Joint-Space Smoothness

- 实验名称: `miniwalle_smolvla_experiment5_denorm_smoothness_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment5_denorm_smoothness.sh`
- config: `/data/kirby/lerobot/vla_wa/configs/experiments/experiment5_denorm_smoothness.yaml`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_plus_instruction_aligned_v2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_experiment5_denorm_smoothness_chunk100`
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=100000`
- loss 配置: `action_denorm_velocity_cap.weight=1.0`, `max_speed_scale=0.7`, `action_denorm_acceleration.weight=0.2`, `huber_delta=2.0`
- tracking: W&B project `miniwalle-smolvla`, run `miniwalle_smolvla_experiment5_denorm_smoothness_chunk100`

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment5_denorm_smoothness.sh
```

主要想验证的问题:

- 直接在反归一化后的真实关节角度空间限制相邻帧速度，是否能减少 raw GIF 抽风。
- 增加二阶 acceleration loss 后，是否能压住速度方向快速反转造成的局部抖动。
- 在不明显压小动作幅度的前提下，是否能降低 raw frames 的 `max_step` 和 `max_acceleration`。

当前观察结论:

- 待训练与固定 prompt 导出后补充。

## Experiment 6: Exp3 + Absolute Pose v2 Data Scaling

- 实验名称: `miniwalle_smolvla_experiment6_exp3_plus_absolute_pose_v2_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment6_exp3_plus_absolute_pose_v2.sh`
- config: `/data/kirby/lerobot/vla_wa/configs/experiments/experiment6_exp3_plus_absolute_pose_v2.yaml`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_experiment6_exp3_plus_absolute_pose_v2_chunk100`
- 数据组成: Experiment 3 的跳舞/8 原子动作 + instruction aligned v2，再额外混入 absolute pose v2 aligned 数据。
- absolute pose v2 source: `/data/kirby/miniwalle-robotics/motion_dataset/frames/synthetic_absolute_pose_actions_v2_aligned`
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=150000`
- 保存配置: `save_freq=0`, `save_steps=30000,60000,90000,120000,150000`
- loss 配置: 使用原始 SmolVLA flow-matching/BC loss，不启用 Experiment 4/5 的 smoothness loss。
- tracking: W&B project `miniwalle-smolvla`, run `miniwalle_smolvla_experiment6_exp3_plus_absolute_pose_v2_chunk100`

dataset rebuild:

```bash
cd /data/kirby/lerobot
.venv/bin/python vla_wa/scripts/build_miniwalle_exp6_absolute_pose_v2_dataset.py --overwrite
```

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment6_exp3_plus_absolute_pose_v2.sh
```

主要想验证的问题:

- 在不改 loss 的情况下，单纯扩充 absolute pose v2 aligned 数据，是否能提升 body-aware absolute pose 指令覆盖面。
- 与 Experiment 3 相比，更多 head/neck/eye/shoulder/eyebrow 姿态语义是否能被模型稳定生成。
- 扩充 absolute pose 数据后，原有 5 个固定组合 prompt 是否退化。
- aligned sampling 在 absolute pose v2 上是否能避免完整 instruction 与动作中后段 suffix frame 错配。

当前观察结论:

- 待 dataset build、训练和固定 prompt 导出后补充。

## Experiment 7: Exp6 + Denormalized Joint-Space Smoothness

- 实验名称: `miniwalle_smolvla_experiment7_exp6_denorm_smoothness_chunk100`
- 训练入口: `/data/kirby/lerobot/miniwalle_train_experiment7_exp6_denorm_smoothness.sh`
- config: `/data/kirby/lerobot/vla_wa/configs/experiments/experiment7_exp6_denorm_smoothness.yaml`
- dataset: `/data/kirby/lerobot/vla_wa/data/lerobot_dataset/miniwalle_dance_atomic_instruction_aligned_v2_plus_absolute_pose_v2`
- checkpoint/output: `/data/kirby/lerobot/outputs/train/miniwalle_smolvla_experiment7_exp6_denorm_smoothness_chunk100`
- 数据组成: 与 Experiment 6 完全一致，即 Experiment 3 数据 + absolute pose v2 aligned。
- 主要配置: `chunk_size=100`, `n_action_steps=100`, `batch_size=8`, `steps=150000`
- 保存配置: `save_freq=0`, `save_steps=30000,60000,90000,120000,150000`
- loss 配置: 使用 Experiment 5 的真实关节空间 smoothness 方案：
  - `action_denorm_velocity_cap.weight=1.0`
  - `action_denorm_velocity_cap.max_speed_scale=0.7`
  - `action_denorm_acceleration.weight=0.2`
  - `action_denorm_acceleration.huber_delta=2.0`
- tracking: W&B project `miniwalle-smolvla`, run `miniwalle_smolvla_experiment7_exp6_denorm_smoothness_chunk100`

复现命令:

```bash
cd /data/kirby/lerobot
bash ./miniwalle_train_experiment7_exp6_denorm_smoothness.sh
```

主要想验证的问题:

- 在 Experiment 6 的数据 scale 基础上，加入 Experiment 5 已初步验证有效的 denormalized joint-space smoothness loss，是否能同时获得更广动作覆盖和更稳定 raw frames。
- 与 Experiment 6 相比，absolute pose / body-aware 指令是否保持或提升，同时 raw 抽风是否明显下降。
- 与 Experiment 5 相比，absolute pose v2 数据扩充是否改善抽象姿态、头颈眼眉肩等局部姿态控制。
- 检查 smoothness loss 是否会压小动作幅度，尤其挥手、抬手、两步组合和集外长程组合。

当前观察结论:

- 待训练和固定 prompt/absolute pose prompt 导出后补充。

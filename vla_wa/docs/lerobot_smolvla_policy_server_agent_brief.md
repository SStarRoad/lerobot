# LeRobot SmolVLA Policy Server 改造建议

日期: 2026-07-02

## 目标

本文档给 GPU 侧 `lerobot` repo 中的 vibcoding agent 使用。

目标是把 GPU 侧 SmolVLA 服务整理成更接近 LeRobot 官方 async inference / gRPC 的服务形态, 供 MiniWalle、Isaac headless、MuJoCo、dashboard 等多个客户端复用。

当前 `miniwalle-robotics` repo 不负责启动或管理 SmolVLA 模型服务。模型服务启动、checkpoint、device、PolicyServer/gRPC 等都放在 GPU 服务器的 `lerobot` repo 内处理。

## 当前已验证条件

Mac 到 GPU 服务器的 TCP 和 gRPC 基础链路已经验证可用。

示例验证端口:

```bash
nc -vz 8.145.38.125 10002
grpcurl -plaintext 8.145.38.125:10002 list
grpcurl -plaintext -d '{}' 8.145.38.125:10002 grpc.health.v1.Health/Check
```

已看到的 gRPC health demo 返回:

```json
{
  "status": "SERVING"
}
```

这说明网络层支持 gRPC over TCP/HTTP2。后续重点不再是端口连通性, 而是把模型服务协议、schema 边界和持续 chunk 推理流程做清楚。

## 仓库职责边界

### GPU `lerobot` repo 负责

- 启动 LeRobot `PolicyServer` 或兼容官方 async inference 的 gRPC 服务。
- 加载 SmolVLA checkpoint。
- 管理 CUDA/device/模型依赖。
- 接收 LeRobot observation。
- 调用 `policy.predict_action_chunk(...)`。
- 返回 action chunk。
- 支持 async chunk 推理所需的服务端能力。
- 为后续 RTC 保留配置与接口空间。

### `miniwalle-robotics` repo 负责

- 管理 MiniWalle 侧 schema: `miniwalle.motion.smolvla_lerobot`。
- 把 Isaac/MuJoCo/dashboard/机器人状态转换为 LeRobot observation。
- 消费 LeRobot action chunk。
- 把 action chunk 转成 Isaac 控制、MuJoCo 控制、dashboard preview、`sim_motion_protocol_v2` 或 `cloudpayload_protocol_v2`。
- 在应用侧管理 action queue、chunk 消费、overlap、执行进度。

## 核心原则

1. 服务端优先使用 LeRobot 官方 `PolicyServer` / gRPC async inference 形态。
2. 不要继续扩展自定义 HTTP `/predict` 作为主协议。
3. MiniWalle schema 名称为 `miniwalle.motion.smolvla_lerobot`, 但 schema 定义与业务转换主要由 `miniwalle-robotics` 侧维护。
4. GPU 服务端只处理模型推理边界, 不处理 MiniWalle 的 dashboard、Isaac、MuJoCo、MQTT 业务逻辑。
5. 服务端输出应保持为纯 action chunk, 不混入 MiniWalle 的 motion JSON 或 MQTT payload。

## 推荐服务入口

优先使用官方入口:

```bash
python -m lerobot.async_inference.policy_server \
  --host=0.0.0.0 \
  --port=10002
```

如果需要封装 MiniWalle 默认参数, 可以新增一个薄入口, 例如:

```text
src/lerobot/miniwalle/smolvla_policy_server.py
```

这个入口只做配置封装和日志增强, 不重写 LeRobot 官方 RPC 协议。

## 健康检查与调试能力

建议 gRPC server 支持:

- `grpc.health.v1.Health/Check`
- gRPC reflection
- 启动日志打印关键运行信息

启动日志建议包含:

```text
host
port
policy_type
pretrained_name_or_path
policy_device
actions_per_chunk
chunk_size_threshold
aggregate_fn_name
expected observation keys
state_names
action_names
```

验收命令:

```bash
grpcurl -plaintext 8.145.38.125:10002 list
grpcurl -plaintext -d '{}' 8.145.38.125:10002 grpc.health.v1.Health/Check
```

## Observation 约定

服务端应稳定支持 LeRobot 风格 observation, 不再依赖旧 HTTP 服务字段。

MiniWalle 侧会把 `miniwalle.motion.smolvla_lerobot` 转成类似结构:

```python
{
    "task": "巡逻并观察周围环境",
    "observation.state": state_tensor_or_list,
    "observation.images.context": image_tensor_or_array,
}
```

不要在服务端依赖这些旧字段:

```text
current_joints
image_url
image_base64
return_mqtt
mqtt_payload
motion_id
```

这些属于 MiniWalle adapter 或调试 HTTP 层, 不属于正式 GPU policy server 协议。

## State 与 Action 名称

服务端需要明确模型使用的 state/action 顺序。建议启动时打印, 并在可查询的 metadata 中暴露。

MiniWalle 当前预期外部动作维度:

```python
state_names = [
    "left_eyebrow",
    "right_eyebrow",
    "left_eye",
    "right_eye",
    "head_pitch",
    "head_yaw",
    "neck",
    "left_shoulder_pitch",
    "right_shoulder_pitch",
    "left_shoulder_yaw",
    "right_shoulder_yaw",
    "chassis_linear_velocity",
    "chassis_angular_velocity",
]

action_names = state_names
```

如果模型内部 checkpoint 仍包含训练残留维度, 例如:

```text
left_arm
right_arm
```

需要明确处理策略:

- 要么在服务端 metadata 中声明内部维度与外部维度映射。
- 要么由 MiniWalle adapter 做投影/过滤。
- 不要让 action 维度静默错位。

## 持续 Chunk 推理诉求

MiniWalle 后续会有类似“巡逻”的持续任务, 同一服务需要服务于:

- Isaac headless
- MuJoCo
- dashboard
- 真实机器人或云端控制链路

因此服务端需要保留 async inference 的关键参数:

```text
actions_per_chunk
chunk_size_threshold
aggregate_fn_name
fps
policy_device
pretrained_name_or_path
```

LeRobot 官方 async inference 的核心思路是将动作预测和动作执行解耦: 客户端执行当前 action queue 时, 服务端并行计算下一段 action chunk。这样可以减少等待推理导致的 idle frames。

`actions_per_chunk` 和 `chunk_size_threshold` 是后续调节流畅度、延迟和更新频率的关键参数。

## RTC 预留

后续可能引入 Real-Time Chunking, 用来改善 chunk 之间的连续性。

服务端配置和调用链建议预留这些参数, 但不要在第一版写死:

```text
inference_delay
prev_chunk_left_over
execution_horizon
max_guidance_weight
prefix_attention_schedule
```

RTC 相关调用会涉及:

```python
policy.predict_action_chunk(
    obs,
    inference_delay=inference_delay,
    prev_chunk_left_over=prev_actions,
)
```

其中 `prev_chunk_left_over` 和 action queue 的执行进度更适合由客户端或应用侧维护。服务端可以支持参数, 但不应该直接理解 Isaac/MuJoCo/dashboard 的内部状态。

## 不建议做的事

- 不要在 `lerobot` 服务端输出 `mqtt_payload`。
- 不要在 `lerobot` 服务端生成 MiniWalle motion library JSON。
- 不要把 dashboard 配置逻辑写进 GPU 服务端。
- 不要让 GPU 服务端直接理解 Isaac 或 MuJoCo 的内部对象。
- 不要继续把旧 HTTP `/predict` 扩展成主协议。
- 不要把 MiniWalle schema 转换散落在多个业务模块中。

## 推荐改造路径

### 第一阶段: 官方 gRPC 服务跑通

使用 LeRobot 官方 `PolicyServer` 或薄封装入口, 在 GPU 服务器监听公网可达端口:

```bash
python -m lerobot.async_inference.policy_server \
  --host=0.0.0.0 \
  --port=10002
```

验收:

```bash
nc -vz 8.145.38.125 10002
grpcurl -plaintext 8.145.38.125:10002 list
grpcurl -plaintext -d '{}' 8.145.38.125:10002 grpc.health.v1.Health/Check
```

### 第二阶段: SmolVLA checkpoint 最小推理

用官方或兼容的 LeRobot client 发起一次最小 action chunk 请求。

验收重点:

- 服务端能加载目标 checkpoint。
- 客户端能发送 `task`, `observation.state`, `observation.images.context`。
- 服务端能返回 action chunk。
- action chunk shape、state/action names 与 MiniWalle adapter 预期一致。

### 第三阶段: Metadata 与维度映射稳定化

服务端暴露或打印:

```text
policy_type
checkpoint
device
fps
actions_per_chunk
state_names
action_names
model_state_names
model_action_names
disabled_or_filtered_action_names
```

验收重点:

- MiniWalle 侧可以自动检查 action 维度。
- 内部模型维度和外部机器人维度不会静默错位。

### 第四阶段: 支持持续任务

用一个长时间运行的客户端验证 action queue:

```text
observation -> action_chunk -> queue -> execute -> low-watermark -> next observation
```

验收重点:

- queue 不频繁空转。
- action chunk 延迟可观测。
- `actions_per_chunk` 和 `chunk_size_threshold` 可调。
- dashboard、Isaac headless、MuJoCo 可以共用同一套 MiniWalle schema adapter。

### 第五阶段: RTC 实验

在 async inference 跑稳后, 再逐步加入 RTC。

验收重点:

- chunk 边界更平滑。
- `prev_chunk_left_over` 与 `inference_delay` 的含义清楚。
- 服务端不直接绑定某个 MiniWalle 应用。

## 最终验收标准

1. Mac 能通过公网访问 GPU gRPC 服务。
2. `grpcurl` 可以完成 health/reflection 基础验证。
3. LeRobot 官方或兼容 client 能完成一次真实 SmolVLA action chunk 推理。
4. 输入 observation 使用 LeRobot 风格 key:

   ```text
   task
   observation.state
   observation.images.context
   ```

5. 输出保持纯 action chunk。
6. 服务端不输出 MiniWalle MQTT/dashboard/motion library 字段。
7. MiniWalle 侧只需要维护 `miniwalle.motion.smolvla_lerobot` schema 和 adapter, 就能接入 dashboard、Isaac headless、MuJoCo。

## 参考

- LeRobot async inference: https://huggingface.co/docs/lerobot/async
- LeRobot RTC: https://huggingface.co/docs/lerobot/en/rtc
- LeRobot policy server source: https://github.com/huggingface/lerobot/blob/main/src/lerobot/async_inference/policy_server.py
- LeRobot robot client source: https://github.com/huggingface/lerobot/blob/main/src/lerobot/async_inference/robot_client.py

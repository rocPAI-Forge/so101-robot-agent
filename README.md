# SO-101 Robot Agent (MuJoCo + OpenRUA)

SO-101 机械臂在 MuJoCo 物理仿真中的真实接触操作闭环：**本地 LLM 规划 + RUA (uni-robot-agent) Direct 兼容工具面 + 独立物理成功校验**，用于 Physical AI 作品集与 OpenRUA 生态适配。

## 已验证里程碑
- **真实物理插入**：水平销钉经 coacd 凸分解的真孔插座分段推入（无瞬移/无磁吸，销钉尾端与入口面齐平误差 < 2 mm）。
- **本地 LLM 闭环**：Ollama `qwen3.8:27b` 通过 RUA Direct 兼容工具（`observe/move/grasp/release/hold/finish`）驱动 SO-101 完成水平插入，固定任务 3/3 通过独立物理校验（ep_094 / ep_095 / ep_096）。
- **官方 `uni-robot-agent` 适配**：新增 `uni_robot_agent.integrations.so101`（`clean` / `direct` profile），官方 `EnvironmentClient` 抓帧、位姿步进与结束校验全链路跑通（ep_097）。
- **纯视觉感知闭环（无仿真特权坐标）**：默认 `VISION=1`。LLM 只接收 960×720 顶视相机 `cam_top` 的视觉估计——插座顶面品红基准块解算入口面 X / 槽中心 Y（`vision_perception.py`，纯 NumPy+Pillow），通道 ROI 内钢销分割估计销钉尾端，外加机械臂自身正运动学 `eef_site_m`；末段结合舌面几何（接触点在 site 前 6.7mm）做慢速顶推收尾。MuJoCo 真值仅用于离线 `verify()` 与标注图对比。
- **泛化评估（纯视觉 12/12 vs 状态感知 10/12）**：
  - **纯视觉 6 变体 × 2 次 = 12/12 通过独立物理校验**（`agent/demo/generalization_report_vision_r2.json`，ep_152–ep_163）：基准、X±、Y±、插座平移+6mm 全部 2/2，包括状态感知版曾 0/2 失败的 X+5mm；末态尾端距入口面 −0.4~−0.6mm。
  - 早期状态感知对照组为 10/12（X+5mm 因侧向楔紧 0/2，见 `generalization_report_state.json`）。
- **任务 2：开放平面双物体推运分拣（同一 harness，第二任务族）**：同一套 RUA Direct 工具面 + 本地 `qwen3.8:27b` + 顶视 RGB 感知 + MuJoCo 独立判责，在无围墙平面上把蓝块推到绿区、橙块推到黄区（顺序自主规划、多次换向推运）。`scene/task_scene_sort.xml` + `agent/vision_sort.py`（4 色分割 0.15~0.79mm）+ `agent/agent_sort.py`（闭环）+ `agent/sort_benchmark.py`（4 空间变体）。4 个空间变体（baseline / near_far / diagonal / swapped_y，含交叉位、Y 反向、路径交叉）均见独立物理校验通过（`demo/evidence/sort_*`）；调试中修掉三个真实 bug：①颜色匹配 vs 最近 pad（交叉位把物体推反）、②物体到位后过冲滑出 pad、③思考模型 `max_tokens` 过短导致 tool_call 被截断。
- **真机未来计划**：见 [REAL_HARDWARE_PLAN.md](REAL_HARDWARE_PLAN.md)。

## 目录结构
- `so101_env_server.py` — MuJoCo 环境 HTTP 服务（`/observe`、`/move_joints`、`/move_eef`、`/grip`、`/reset` 支持物理变体、双视角渲染与录屏）。
- `scene/` — SO-101 模型与 coacd 凸分解插槽场景（`task_scene_hinsert.xml` 水平插入；`task_scene_sort.xml` 双物体分拣）。
- `agent/` — 本地 LLM ReAct 闭环、RUA Direct 工具适配、泛化基准与官方协议验证脚本（`agent_insert.py` 插入、`agent_sort.py` 分拣、`vision_sort.py` 4 色感知、`generalization.py`/`sort_benchmark.py` 基准；详见 `agent/README.md`）。
- `demo/` — 精选作品包：抓取/推运与插入视频、独立校验 JSON、核心代码快照（含 `evidence/sort_*` 四变体分拣证据）。
- `build_hinsert_scene.py` / `hinsert.py` — 水平插入场景生成器与已验证的硬编码推入基线（ep_092）。
- `JOB_MEMO_robustack.pdf` — 1 页 A4 项目求职备忘。

## 上游贡献
`uni_robot_agent/integrations/so101/` 位于 [rocPAI-Forge/uni-robot-agent](https://github.com/rocPAI-Forge/uni-robot-agent)（`Open-RUA/uni-robot-agent` 的适配分支）。

## 快速开始
环境要求：Python 3.10+、MuJoCo、本地 Ollama（模型 `qwen3.8:27b`）。

```bash
# 1. 启动水平插入仿真服务
SO101_PORT=8382 MUJOCO_GL=egl SO101_SCENE=scene/task_scene_hinsert.xml python so101_env_server.py

# 2. 运行本地 LLM agent 闭环
cd agent && PORT=8382 python agent_insert.py

# 3. 运行 6 变体 × 2 次泛化基准（默认 VISION=1 纯视觉，VISION=0 为状态感知对照）
python generalization.py --repeat 2 --tag generalization_report_vision_r2.json
```

### 任务 2：双物体分拣

```bash
# 1. 启动分拣仿真服务（端口 8383，独立于插入 8377）
SO101_PORT=8383 MUJOCO_GL=egl SO101_SCENE=scene/task_scene_sort.xml python so101_env_server.py

# 2. 运行本地 LLM agent 闭环（蓝块→绿区、橙块→黄区）
cd agent && PORT=8383 python agent_sort.py

# 3. 运行 4 空间变体 × 2 次基准
python sort_benchmark.py --repeat 2 --tag sort_report_final.json
```

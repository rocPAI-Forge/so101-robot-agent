# SO-101 Robot Agent (MuJoCo + OpenRUA)

SO-101 机械臂在 MuJoCo 物理仿真中的真实接触操作闭环：**本地 LLM 规划 + RUA (uni-robot-agent) Direct 兼容工具面 + 独立物理成功校验**，用于 Physical AI 作品集与 OpenRUA 生态适配。

## 已验证里程碑
- **真实物理插入**：水平销钉经 coacd 凸分解的真孔插座分段推入（无瞬移/无磁吸，销钉尾端与入口面齐平误差 < 2 mm）。
- **本地 LLM 闭环**：Ollama `qwen3.8:27b` 通过 RUA Direct 兼容工具（`observe/move/grasp/release/hold/finish`）驱动 SO-101 完成水平插入，固定任务 3/3 通过独立物理校验（ep_094 / ep_095 / ep_096）。
- **官方 `uni-robot-agent` 适配**：新增 `uni_robot_agent.integrations.so101`（`clean` / `direct` profile），官方 `EnvironmentClient` 抓帧、位姿步进与结束校验全链路跑通（ep_097）。
- **泛化评估**：6 个物理变体（销钉出生 X/Y 偏移 + 插座平移）× 2 次共 12 轮，**独立物理校验通过 10/12**（基准 2/2、X+5mm 0/2、X−8mm 2/2、Y+3mm 2/2、Y−3mm 2/2、插座平移 2/2）。失败的两轮均卡在入口前 3.1 mm 的侧向楔紧，详见 `agent/demo/generalization_report.json`。
- **真机未来计划**：见 [REAL_HARDWARE_PLAN.md](REAL_HARDWARE_PLAN.md)。

## 目录结构
- `so101_env_server.py` — MuJoCo 环境 HTTP 服务（`/observe`、`/move_joints`、`/move_eef`、`/grip`、`/reset` 支持物理变体、双视角渲染与录屏）。
- `scene/` — SO-101 模型与 coacd 凸分解插槽场景（`task_scene_hinsert.xml`）。
- `agent/` — 本地 LLM ReAct 闭环、RUA Direct 工具适配、泛化基准与官方协议验证脚本（详见 `agent/README.md`）。
- `demo/` — 精选作品包：抓取/推运与插入视频、独立校验 JSON、核心代码快照。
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

# 3. 运行 6 变体泛化基准
python generalization.py --repeat 2
```

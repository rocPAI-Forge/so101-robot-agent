# SO-101 抓取演示包 · Reproducible Manipulation Demo

> 一个**通用模型可直接驱动的 SO-101 机械臂 MuJoCo 仿真 harness**（agent loop），在真实物理上端到端完成「抓取」与「推运-放置」，全部成功判据由接触力/几何状态机判定，**无 teleport、无 carry、无假成功**。
> A MuJoCo physics harness for the SO-101 arm that a general-purpose model can drive directly (the agent loop), completing grasp and push-transport tasks with contact-verified success — no teleport, no carry, no fake success.

`DGX Spark (GB10) · MuJoCo 4.0.1 · 2026-11`

---

## 1. 这是什么 / What this is
- **环境服务** `so101_env_server.py`：把 SO-101 包成一组 HTTP 原语（`observe / move_eef / move_joints / gripper / debug_contacts / episode/finish`），任何模型（LLM/脚本）都能调用 —— 这正是 EVA 综述里的 **Code-as-Policy / agent loop** 层。
- **任务脚本** `grasp_a.py`（抓取）、`grasp_pap.py`（抓取→推运→放置）：通过观察反馈闭环驱动，不依赖特权信息。
- **判真**：成功不由脚本宣布，而由 `observe()` 的状态机判定（`in_tray + upright + …`）+ `debug_contacts()` 的真实接触点。

## 2. 结果 / Results（真实数据，非脚本自报）
| 任务 Task | 回合 | 结果 | 关键证据 Evidence |
|---|---|---|---|
| 抓取 Grasp | **ep_069** | ✅ SUCCESS | 10 接触点；cup–gripper @`[0.204,-0.163,0.009]` 深 **−2.78mm**（舌头压住盘）；`grasped+in_tray+upright+settled` |
| 推运-放置 Pick&Place | **ep_070** | ✅ SUCCESS | 盘从 `(0.201,-0.158)` 推到 `(0.174,-0.146)`，`slid_to_target=True`，落点 `dx=0.002,dy=0.000`；5 接触点 |

证据文件：`evidence/*/result.json`（最终观测 + 接触数据 + 成功标志）、`episode.mp4`（全过程视频）、`actions.jsonl`（每个动作意图落盘）。

### 进阶：真实 LLM agent 闭环 · 水平销钉插入（2026-12 新增）
| 任务 Task | 回合 | 结果 | 关键证据 Evidence |
|---|---|---|---|
| LLM Agent 水平插入（本地 `qwen3.8:27b` 闭环） | **ep_094 / 095 / 096** | ✅ **3/3 SUCCESS** | 16 轮 ReAct（observe→grasp→后方接近→分段推→hold→finish）；销钉 `x 0.193→0.2257m`（推进 **32.7mm**、入孔至入口面齐平）；独立物理校验 `in_channel=True, not_knocked=True` |
| 官方 uni-robot-agent `so101` integration 协议验证 | **ep_097** | ✅ SUCCESS | `load_integration('so101')` 注册 `clean/direct`；官方 `EnvironmentClient` 走 `PoseCommand` 7 步推入，`task_success=true` |

- **代码**：`code/agent/`（RUA Direct 兼容工具面 `rua_tools.py` + ReAct 闭环 `agent_insert.py`，本地 27B 当大脑）；`code/openr_suite/`（`uni_robot_agent.integrations.so101` 官方 integration：adapter/server/注册）。
- **判真升级**：成功判定**不采信 LLM 自报**，由 MuJoCo 真值独立校验（对齐 RUA Realistic 原则）；完整 LLM 决策 trace 在 `evidence/insert_agent_ep_094/agent_result.json`。

**怎么读接触证据**：`result.json → debug_contacts.contacts` 里 `bodies:["cup","gripper"]` 且 `depth<0` 的点 = 舌头与盘的真实穿透接触（负深度=渗透量）。`grasped` 靠这个判定，不靠肉眼看视频。

## 3. 怎么复现 / Reproduce (≈3 min)
```bash
# 依赖: python3.11 + mujoco 4.0.1 (本机 conda env: so101sim)
cd code
SO101_PORT=8378 python so101_env_server.py      # 起环境服务（保持运行）
# 另开终端：
python grasp_a.py      # → 抓取，成功则存 episodes/ep_xxx/{episode.mp4,result.json}
python grasp_pap.py    # → 抓取+推运+放置
```
脚本末尾打印 `-> SUCCESS/FAILED` 并把 `result.json` 写进对应 episode 目录。

## 4. 诚实的边界 / Honest limits
- **不抬起（no lift）**：盘是扁平圆片，舌头只能"压住"不能"拎起"——`lifted=False` 是设计选择（Route A），抓取判据是**接触保持**而非抬升。垂直抬升对刚性直立圆柱已被证伪（见 `REVIEW_CODEX.md`）。
- **推运是推土机式**：靠舌面几何接触推盘，非手指捏取；适合演示"接触后物理控制"。
- **未接真机**：真机在远程 Strix Halo，当前仅仿真。

## 5. 对应叙事 / Narrative
此 harness 即 **uni-robot-agent (OpenRUA)** 的最小可运行实例，对齐 EVA 综述（arXiv 2611.39809）的 `Code as Policy` 层 + `Phase I 虚拟环境`；与 RoboUniverse-10K（arXiv 2611.31002，全 Franka/AgileX）互补——**SO-101 + MuJoCo 是第三轨**。详见 `../JOB_MEMO_robustack.pdf`。

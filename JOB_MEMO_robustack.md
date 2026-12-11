# 具身智能：行业对标 与 我的定位
**Robotic-Intelligence · Industry Benchmark & My Positioning**
`2026-11` · SO-101 / uni-robot-agent (OpenRUA) · DGX Spark (GB10) + MuJoCo 4.0

---

## 一、我的定位 · My Position
我构建的是「**通用模型直接驱动真机**」的 harness（agent loop）：多模态模型读场景 → 推理抓取策略 → 代码执行 → 接触反馈闭环。当前在 **MuJoCo 真实物理**上端到端验证（SO-101 单臂 + 钩爪：**抓取→推运→放置已跑通；水平销钉插入已由本地 LLM agent 闭环 3/3 复现，且 SO-101 已注册为 uni-robot-agent 官方 `so101` integration 并通过官方协议验证**），真机待接远程 Strix Halo。
*I build the harness that lets a general-purpose model drive a real robot: the model reads the scene, reasons a manipulation policy, executes it as code, and closes the loop on contact feedback. Validated end-to-end in MuJoCo physics (SO-101 arm + hook gripper: grasp→push→place, plus an LLM-agent-driven horizontal pin insertion reproduced 3/3 and an official uni-robot-agent `so101` integration verified over the native protocol); real arm staged on a remote board.*

## 二、行业基线 · Industry Baseline（三支柱）
1. **Agent 范式已领先**（RoboDojo 榜，近期快照，数字随快照漂移）：**agentic 87.5%** > Fable 5.2 **64.9%** > 最佳 VLA **43.4%** > 最佳 WAM **40.9%**。「通用 agent 驱动 > 学习式策略」是稳定趋势。
2. **真实视频→仿真任务**成新基建：**RoboUniverse-10K**（Einsia AI，10,807 个可交互/可重置/可验证任务；verified 集闭源 **85.8%** vs 开源 **~10%**；自认三大瓶颈 = 低层抓取 / 可变形 / 接触后控制）。
3. **学术定名**：**EVA 综述**（清华等，arXiv 2611.39809）把这条路框为「虚拟→真实 (EVA) + 递归自我改进 (RSI)」，三级指令梯度：System 2 → **Code as Policy（我在此）** → LLM as Policy。

## 三、我的工作对齐 · Alignment
- **位置**：`Code as Policy` 层 + `Phase I 虚拟环境` —— 一个可引用、有出处的合规位置，不是野路子。
- **背书**：**OpenRUA 已被顶校 EVA 综述作为 agentic-robotics 代表案例引用**（Fig.1 / ref.27, arXiv 2610.02459）。
- **方法论对齐 RSI**：改动须「在未用任务上不退步」→ 我的 `task_success` 状态机 + 接触实证（cup–gripper 4 接触点，1.5mm 渗透）即此门控。
- **与 RoboUniverse 互补**：其全部 Franka/AgileX，**无 SO-101**；我们的 SO-101+MuJoCo 是**第三轨**，可作差异化贡献点。

## 四、真机落地四大难点 & 我的答案 · 4 Real-World Problems (PM lens)
| 难点 | 行业现状（数据） | 我的答案 |
|---|---|---|
| **延迟 Latency** | 世界不停时碰撞 **12.3×**、安全成功 **19.8%→0.7%** (RT-Safe) | 快慢分离：慢模型定目标 + 快控制器跟踪；多动作合成进一次调用 |
| **失败 Failure** | 真实双臂本体 **9/9 模型 = 0%** (Robots' Last Exam) | sim 中先**证伪物理不可行**（v7 瓶路线）再上真机，避免浪费 |
| **成本 Cost** | 纯 sim RL 训 27B ≈ **50k H100-时** (PEAR) | 用开源小模型 + 复用 sim，避开重训大模型 |
| **安全 Safety** | 多数系统无真态隔离 | harness 隔离：agent 拿不到真值/验证器 + 请求 ID 去重 |

## 五、锚点文献 · References
- **EVA** (2026). *Self-Improving Embodied Agents: Making the Leap from Virtual to Real Worlds.* arXiv **2611.39809**
- **Liu et al.** (2026). *RoboUniverse-10K.* arXiv **2611.31002** · HF `Einsia/RoboUniverse-10K`
- **OpenRUA** (2026). *Robot-Use Agents Are Zero-Shot Visuomotor Policies.* arXiv **2610.02459**
- **RoboDojo** leaderboard · robodojo-benchmark.com
- 支撑：**PEAR** arXiv 2611.18562 · **SimplEvo** arXiv 2611.11509 · **RT-Safe** arXiv 2610.09294

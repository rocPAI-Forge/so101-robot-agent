# SO101 Sim Agent — Codex 审查简报

## 任务背景
目标：在 DGX Spark (aarch64) 上用 MuJoCo 4.0.1 仿真 SO101 机械臂，先以脚本跑通**真实物理**抓取演示，最终由 LLM agent（hermes+kimi）通过 HTTP 驱动完成抓取-放置。**禁止 teleport/carry 等假成功手段**，演示视频必须物理逻辑成立。

## 代码结构（审查对象）
- `so101_env_server.py` (~550 行)：单线程 HTTP 服务(:8377)。端点：observe/reset/move_joints/move_eef/gripper/render/episode/finish/debug_contacts/teleport_cup/gripper_on_placed/carry_start/carry_stop（后四个是已被否决方案遗留）。
  - 关键机制：`_eval_at`（保存/恢复 qpos + mj_forward 求 FK/雅可比）、DLS IK（自适应阻尼阶梯、warm-start seed、stall 检测）、`orient_mode: "roll"`（位置3+绕接近轴滚转1的4维任务IK，5自由度可解）、笛卡尔路点链(2cm间距)、`_run_trajectory`(smoothstep 插值+settle)、按 body 名匹配接触检测（geoms 无名）。
- `grasp_v7.py`：当前主线。流程：悬停位搜索(8候选打分,要求通道轴x̂指向背挡墙)→腕部关节滚转±90°(试两角选优)→沿通道轴滑入→单次合爪→抬升验证(要求瓶z上升>3cm且touching)→运输释放→episode/finish。
- `scene/task_scene.xml`：SO101(include so101_new_calib.xml)+托盘(0.20,-0.16,内半宽6.6cm,墙高4cm,地板顶z≈0.0078)+矮瓶(r=2.1cm,h=5.6cm,mass=0.06,spawn贴东墙x=0.241)+3相机。抓手 geoms 是 MuJoCo 4.0 SDF(type=7)非mesh，geom无名。
- `probe_v7.py` / `probe_rays.py` / `probe_geoms.py`：几何探针（射线扫描实测抓手表面）。

## 实测几何真值（site 系，射线扫描）
- 闭合指尖角点 (0, -0.0034, +0.0025)；扫掠线方向 (0.906, 0.421, 0)（对角，非正交）
- 钳口通道宽 4.25cm（闭合指尖极限到固定舌面）；活动指扫掠行程仅 1.75cm
- 抓手各部位滚转-90°后：刃部在北-高位(世界z≈0.050-0.063，恰在瓶顶肩带)，舌板在南-高位，钳点=TCP原点偏(0.019,0.006,-0.003)

## 当前卡点（v7 实测数据）
腕滚转90°侧向夹持机制已跑通（hover搜索/滚转/滑入/合爪全链路工作），但对**刚性直立圆柱**夹持失败，探针4档数据：
| 钳位偏移 | 刃-瓶接触深度 | 结果 |
|---|---|---|
| +12mm | 0.5mm | 轻擦无夹持力 |
| +6mm | 1.2mm | 瓶被南推2cm |
| 0mm | 0.9mm | 瓶倾倒下沉 |
| -6mm | 3.8mm | 真实压入但瓶被捣进地板-墙角落 |

根因判断：①通道4.25cm>行程1.75cm，自夹持结构性不可达 ②2N驱动可穿透刚体接触柔度（全档位opening都到0，无失速），夹持力由接触刚度决定 ③刃部悬于钳点上方5.5cm（钩的结构），走位必刮瓶顶肩。

## 请 codex 输出（写入 /home/alex/Repo/so101-sim-agent/REVIEW_CODEX.md）
1. **代码审查**：so101_env_server.py 和 grasp_v7.py 的 correctness bug（并发/状态污染/IK边界/资源泄漏/错误处理），按严重度排序，给出具体行号与修法。
2. **物理可行性**：基于上述几何数据，评估是否还有未尝试的刚性圆柱夹持策略（含物体几何变更：平躺圆片/带沿杯/软物体）；验证或推翻我们的三条根因判断。
3. **agent 化路径**：若 object 改为平躺圆片（舌板插入底部+刃部压顶=钩取），现有 HTTP API 缺什么观测/动作原语才能让 LLM agent 闭环完成任务？给出最小增量清单。
4. 不要运行服务器或仿真（纯静态审查）；快速语法检查允许。

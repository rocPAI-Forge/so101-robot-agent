# SO-101 × LLM Agent — Horizontal Pin Insertion (real MuJoCo physics)

A **real, reproducible, LLM-driven closed-loop manipulation demo**: an open-source
RUA-style tool interface (uni-robot-agent "Direct" vocabulary) over an SO-101 robot arm
in MuJoCo, with a real LLM as the planning brain, completing a **horizontal
peg-in-hole** task with **real contact physics** (no teleport / no scripted carry).

## What it does
The steel pin starts lying in a flat anti-roll guided channel. The agent:
1. **Perceives** — reads the pin/socket/end-effector state (`observe`).
2. **Reasons** — the LLM plans the action sequence from the live state (approach
   behind the pin, descend to push height, push in segments, apply pressure, verify).
3. **Acts** — one RUA tool call per turn (`move` / `grasp` / `hold` / `finish`).
4. **Verifies** — success is judged **independently from MuJoCo ground truth**
   (pin position vs socket entrance, channel containment, upright), not from the
   LLM's self-report.

## Result (verified, 3/3 reproducible)
| metric | value |
|---|---|
| pin travel | x 0.193 → 0.2257 m (32.7 mm pushed) |
| insertion | pin back end reaches the socket entrance face (within 1.3 mm, seated) |
| pin stability | in channel, upright (z 0.010 m) — not knocked over |
| LLM turns | 16, ~62 s per episode |
| physics | MuJoCo + coacd-convex socket (real horizontal bore), real contacts |

See `demo/ep_094.agent_result.json`, `demo/ep_095.agent_result.json` and
`demo/ep_096.agent_result.json` (3/3 identical) for the full LLM decision trace
(reasoning + every tool call + the independent verdict) and the matching videos.

## Architecture
```
  LLM brain (qwen3.8:27b, local Ollama, tool-calling)
        │  ReAct loop: perceive → reason → 1 tool call/turn → verify
        ▼
  rua_tools.py  ← OpenRUA (uni-robot-agent) compatible Direct tool surface
        │  observe / move / grasp / release / hold / finish
        ▼
  so101_env.py  ← thin HTTP client
        ▼
  so101_env_server.py (MuJoCo, port 8382, scene task_scene_hinsert.xml)
        │  SO-101 arm + guided channel + coacd-convex socket (real bore) + free pin
        ▼
  MuJoCo physics: real contacts, pin cannot roll (rails), no scripted outcomes
```

The tool vocabulary matches uni-robot-agent's Direct baseline
(`move`/`grasp`/`release`/`hold`/`finish` + `observe`), so the same agent that
would drive a `uni-robot-agent --integration` run drives SO-101 through this
interface. The "skill" (gripper push geometry) is provided as static context —
exactly the RUA "bundled gripper skills / task requirements" pattern — while the
LLM decides the sequence, adapts to live state, and makes the go/no-go decision.

## How to run
```bash
# 1) start the MuJoCo env server (horizontal insertion scene)
cd ~/Repo/so101-sim-agent
SO101_PORT=8382 SO101_SCENE=$PWD/scene/task_scene_hinsert.xml \
  MUJOCO_GL=egl /home/alex/miniconda3/envs/so101sim/bin/python so101_env_server.py &

# 2) run the LLM agent (default port 8382)
cd agent
PORT=8382 /home/alex/miniconda3/envs/so101sim/bin/python agent_insert.py
#   -> writes episodes/ep_XXX/agent_result.json (trace + independent verdict)
#   -> server writes episodes/ep_XXX/episode.mp4 (dual-view, live depth banner)
```
One-command helper: `./run.sh`

## Files
- `so101_env.py` — HTTP client for the env server (observe/move/grasp/hold/render/finish).
- `rua_tools.py` — RUA-compatible tool schemas + dispatcher (the SO-101 integration).
- `llm_client.py` — OpenAI-compatible tool-calling client for the local LLM.
- `agent_insert.py` — the ReAct agent loop + independent verification + evidence.
- `run.sh` — start server + run agent in one command.
- `demo/` — two verified episodes (video + full LLM trace + verdict).

## Generalization benchmark (`generalization.py`)
Variants are applied live via `POST /reset {"variant": ...}`; the agent and verifier read the
actual pin spawn and socket face from `/observe` each episode. 6 variants x 2 repeats = 12 runs,
**10/12 passed independent physical verification**:

| Variant | Success | Pushed | Past face | Failure mode |
|---|---|---|---|---|
| baseline | 2/2 | 32.8 mm | -1.2 mm | — |
| pin_x_plus_5mm | 0/2 | 25.9 mm | -3.1 mm | lateral pin shift -> jaw wedging 3.1 mm before entrance |
| pin_x_minus_8mm | 2/2 | 40.3 mm | -1.7 mm | — |
| pin_y_plus_3mm | 2/2 | 33.5 mm | -1.5 mm | — |
| pin_y_minus_3mm | 2/2 | 33.8 mm | -1.2 mm | — |
| socket_x_plus_6mm | 2/2 | 36.9 mm | -1.1 mm | — |

## Honest limits
- The pin seats to the socket entrance face (within ~1.3 mm) and is pushed deep into
  the bore; the last millimetre is limited by the gripper's physical reach, not by a
  fault. It is a real, substantial, repeatable insertion — not a full blind-bore seat.
- The LLM brain is a local 27B thinking model; runs are turn-budgeted and time-boxed.
- No privileged simulator ground truth is given to the LLM beyond the standard
  observation channel (state + rendered views), matching the RUA "Realistic" principle.

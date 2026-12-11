#!/usr/bin/env bash
# SO-101 LLM-agent horizontal pin insertion (agent loop entry point).
#
# The MuJoCo env server must already be running. Start it in another terminal:
#   cd ~/Repo/so101-sim-agent
#   SO101_PORT=8382 SO101_SCENE="$PWD/scene/task_scene_hinsert.xml" MUJOCO_GL=egl \
#     /home/alex/miniconda3/envs/so101sim/bin/python so101_env_server.py
#
# Then run this (default port 8382):
#   ./run.sh            # or: PORT=8382 python agent_insert.py
set -euo pipefail
cd "$(dirname "$0")"
PY=/home/alex/miniconda3/envs/so101sim/bin/python
PORT=${PORT:-8382}

if ! curl -s -m 2 "http://127.0.0.1:${PORT}/observe" >/dev/null 2>&1; then
  echo "[run] env server NOT reachable on :${PORT}."
  echo "      Start it in another terminal, then re-run:"
  echo "      cd ~/Repo/so101-sim-agent"
  echo "      SO101_PORT=${PORT} SO101_SCENE=\"\$PWD/scene/task_scene_hinsert.xml\" MUJOCO_GL=egl ${PY} so101_env_server.py"
  exit 1
fi
echo "[run] env server up on :${PORT}; running the LLM agent loop..."
PORT=${PORT} "${PY}" agent_insert.py

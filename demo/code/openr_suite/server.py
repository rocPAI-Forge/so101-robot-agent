"""Prepare and serve one SO-101 horizontal pin-insertion episode for uni-robot-agent.

Example:
  python -m uni_robot_agent.integrations.so101.server \
      --task horizontal_pin_insertion --run-id ep_001 \
      --output-dir /tmp/rua_so101_ep --so101-port 8382 --port 18786
"""
import argparse
from pathlib import Path

from uni_robot_agent.integrations.simulation import serve_episode
from uni_robot_agent.integrations.so101.adapter import SO101Adapter, prepare_native


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="horizontal_pin_insertion")
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--so101-port", type=int, default=8382)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18786)
    return p


def prepare(args):
    reset_info = prepare_native(args.so101_port)
    meta = {"native_episode": reset_info.get("episode") or reset_info.get("episode_id")}
    return SO101Adapter(so101_port=args.so101_port, task=args.task,
                        episode_id=args.run_id, metadata=meta,
                        max_steps=args.max_steps, output_dir=args.output_dir)


def main():
    args = parser().parse_args()
    serve_episode(lambda: prepare(args), args, "so101")


if __name__ == "__main__":
    main()

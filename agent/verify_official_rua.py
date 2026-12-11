"""End-to-end verification of the official uni-robot-agent SO-101 integration.

Connects to the official SO-101 environment service (default :18786) via the
official `EnvironmentClient`, executes the proven horizontal push through
`StepRequest(PoseCommand)`, captures an RGB frame, submits `FinishRequest`,
and reads back the independent physics verdict from the native episode.
"""
import json, sys, time
sys.path.insert(0, "/home/alex/Repo/uni-robot-agent")
from uni_robot_agent.services.environment.client import EnvironmentClient
from uni_robot_agent.services.environment.contracts import (
    ArmCommand, CaptureRequest, FinishRequest, Pose, PoseCommand, StepRequest,
)

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18786"


def main():
    env = EnvironmentClient(URL)
    info = env.connect()
    print("connected:", info.integration, info.episode_id, info.task)
    state = info.environment
    cur = env.capture(CaptureRequest(cameras=["cam_insert"]))
    v = cur["state"]["state_version"]
    print("cam_insert frame captured; initial state_version =", v)

    seq = [
        ("close gripper at start", [0.198, -0.14, 0.047], 0.0),
        ("approach behind pin", [0.190, -0.14, 0.047], 0.0),
        ("descend to push height", [0.190, -0.14, 0.017], 0.0),
        ("push seg 1", [0.206, -0.14, 0.017], 0.0),
        ("push seg 2", [0.224, -0.14, 0.017], 0.0),
        ("push seg 3", [0.227, -0.14, 0.017], 0.0),
        ("push seg 4 (fine)", [0.235, -0.14, 0.017], 0.0),
    ]
    for label, pos, opening in seq:
        cmd = PoseCommand(solver="native", arms={"arm": ArmCommand(
            pose=Pose(position=tuple(pos), quaternion=(1.0, 0.0, 0.0, 0.0)),
            gripper=opening)})
        reply = env.step(StepRequest(command=cmd, expected_state_version=v))
        v = reply.state_after.state_version
        print(f"  step {reply.state_after.native_steps} ({label}): OK, v={v}")

    env.capture(CaptureRequest(cameras=["cam_insert"]))
    fin = env.finish(FinishRequest(reason="seated and verified", status="success"))
    print("official finish outcome:", json.dumps(fin.get("outcome"), indent=2)[:600])


if __name__ == "__main__":
    main()

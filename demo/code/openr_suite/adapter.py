"""SO-101 Direct adapter over the live MuJoCo environment server (so101_env_server.py).

Implements the uni-robot-agent native boundary (read_state / step_pose / capture /
finish) by translating official pose+gripper commands to the SO-101 HTTP API.
Task success is verified INDEPENDENTLY from MuJoCo ground truth (pin seated in
the guided channel), never from the agent's self-report.
"""
import json, math, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np

from uni_robot_agent.services.environment.contracts import (
    ArmCommand, ArmControlCapabilities, ArmDescription, ArmState, CameraDescription,
    EnvironmentDescription, EnvironmentState, Pose, PoseCommand, RequestRejected,
    StepReceipt,
)
from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation

FACE_X = 0.227
SPAWN_X = 0.193
CHANNEL_Y = -0.14
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]
CAMERAS = ("cam_task", "cam_insert")


def _post(base, path, payload=None, timeout=120):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(base, path, timeout=30):
    with urllib.request.urlopen(base + path, timeout=timeout) as r:
        return json.loads(r.read())


def _rpy_to_quat(rpy) -> tuple[float, float, float, float]:
    r, p, y = rpy
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return (cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy)


def prepare_native(so101_port):
    """Reset + ready pose + open gripper on the live MuJoCo server."""
    base = f"http://127.0.0.1:{so101_port}"
    r = _post(base, "/reset", {})
    _post(base, "/move_joints", {"targets": READY, "duration_s": 3.0})
    time.sleep(3.3)
    _post(base, "/gripper", {"opening": 1.0, "duration_s": 1.5})
    time.sleep(0.3)
    return r


def verify_pin(o):
    pin = o.get("bolt_position_m")
    if not pin:
        return {"success": False, "reason": "no pin state"}
    px, py, pz = pin
    past_face_mm = (px - FACE_X) * 1000.0
    pushed_mm = (px - SPAWN_X) * 1000.0
    in_channel = abs(py - CHANNEL_Y) < 0.008
    not_knocked = pz > 0.006 and px >= SPAWN_X - 0.005
    success = past_face_mm >= -2.0 and pushed_mm >= 10.0 and in_channel and not_knocked
    return {"success": bool(success), "pin_m": [round(v, 4) for v in pin],
            "past_face_mm": round(past_face_mm, 1), "pushed_mm": round(pushed_mm, 1),
            "in_channel": bool(in_channel), "not_knocked": bool(not_knocked)}


class SO101Adapter:
    def __init__(self, so101_port=8382, task="horizontal_pin_insertion",
                 instruction=None, episode_id=None, metadata=None, max_steps=120,
                 output_dir=None):
        self.base = f"http://127.0.0.1:{so101_port}"
        self.so101_port = so101_port
        self.task = task
        self.instruction = instruction or (
            "Push the horizontal steel pin into the orange socket's horizontal bore. "
            "The pin lies in a flat anti-roll guided channel; push its back face in +X "
            "until it seats into the bore.")
        self.episode_id = episode_id or "so101_ep"
        self.metadata = metadata or {}
        self.max_steps = max_steps
        self.steps = 0
        self.finished = False
        self.closed = False
        self.outcome = None
        self.command_log = []
        self.output_dir = Path(output_dir) if output_dir else None
        self.cameras = {name: name for name in CAMERAS}
        self.description = EnvironmentDescription(
            arms=[ArmDescription(
                name="arm", control_frame="world", rotation_radius_m=0.04,
                grasp_site_description=(
                    "SO-101 end-effector site in world metres; continuous gripper opening "
                    "0=closed (tongue/jaw push surface), 1=open. Wrist orientation is kept free."),
                control=ArmControlCapabilities(
                    commands=["pose"], pose_solver="native", rotation="fixed",
                    rotation_reference="measured", gripper="continuous"))],
            cameras=[CameraDescription(name=n, has_depth=False, has_calibration=False) for n in CAMERAS],
            control_frequency_hz=50.0, max_episode_steps=max_steps,
            observation_interval_steps=1,
            metadata={
                "instruction": self.instruction,
                "task_id": task,
                "motion_execution": "stepwise",
                "finish_statuses": ["success", "failure", "give_up"],
                "motion_profiles": {
                    "standard": {"max_step_m": 0.02, "position_tolerance_m": 0.003, "orientation_tolerance_rad": 0.5},
                    "approach": {"max_step_m": 0.01, "position_tolerance_m": 0.002, "orientation_tolerance_rad": 0.5},
                    "precision": {"max_step_m": 0.006, "position_tolerance_m": 0.001, "orientation_tolerance_rad": 0.5},
                },
                "evaluation_protocol": "single_task",
                "observation_source": "so101_mujoco"})
        self._observe()

    def _observe(self):
        return _get(self.base, "/observe")

    def episode_identity(self):
        meta = dict(self.metadata)
        meta.setdefault("task_id", self.task)
        meta.setdefault("so101_port", self.so101_port)
        meta.setdefault("native_simulator", "so101_env_server_mujoco")
        return self.instruction, meta

    def read_state(self):
        o = self._observe()
        pos = list(o["eef_position_m"])
        quat = _rpy_to_quat(o.get("eef_rpy_rad", [0.0, 0.0, 0.0]))
        grip = max(0.0, min(1.0, float(o.get("gripper_opening", 0.0))))
        arm = ArmState(control_pose=Pose(position=tuple(pos), quaternion=tuple(quat)),
                       joints=[float(j) for j in o.get("joints_rad", [])],
                       gripper=grip, gripper_command=grip)
        return EnvironmentState(arms={"arm": arm}, state_version=self.steps,
                                native_steps=self.steps,
                                ended=self.finished or self.steps >= self.max_steps)

    def validate_commands(self, commands, mode):
        if mode != "pose":
            raise RequestRejected("SO-101 Direct accepts pose commands only")
        for cmd in commands:
            if not isinstance(cmd, PoseCommand) or cmd.solver != "native" or set(cmd.arms) != {"arm"}:
                raise RequestRejected("Supply one native-solver pose and opening for arm")
            if not isinstance(cmd.arms["arm"], ArmCommand):
                raise RequestRejected("Joint targets are not used in SO-101 pose mode")

    def step_pose(self, command):
        self.validate_commands([command], "pose")
        if self.closed or self.finished:
            raise RequestRejected("Episode has ended")
        if self.steps >= self.max_steps:
            raise RequestRejected("Step budget exhausted")
        arm = command.arms["arm"]
        pos = [float(v) for v in arm.pose.position]
        opening = float(max(0.0, min(1.0, arm.gripper)))
        _post(self.base, "/move_eef", {"pos": pos, "duration_s": 1.5, "orient_mode": "free"})
        time.sleep(0.3)
        _post(self.base, "/gripper", {"opening": opening, "duration_s": 0.8})
        time.sleep(0.3)
        self.steps += 1
        self.command_log.append({"step": self.steps, "pos": pos, "gripper": opening})
        return StepReceipt(accepted=True, state=self.read_state(),
                           diagnostics={"executed_steps": 1})

    def step_joints(self, command):
        raise RequestRejected("Joint control is unavailable in SO-101 Direct")

    def step_native(self, command):
        raise RequestRejected("Raw action control is unavailable in SO-101 Direct")

    def preview_joints(self, commands):
        raise RequestRejected("Joint previews are unavailable in SO-101 Direct")

    def capture(self, cameras=None, *, high_resolution=False):
        names = list(self.cameras) if cameras is None else list(cameras)
        if not names or set(names) - set(self.cameras):
            raise RequestRejected(f"Select from configured cameras: {list(self.cameras)}")
        state = self.read_state()
        frames = {}
        for name in names:
            tmp = Path(f"/tmp/so101_rua_{name}_{int(time.time()*1000)}.png")
            _post(self.base, "/render", {"camera": name, "path": str(tmp)})
            from PIL import Image
            frames[name] = CameraFrame(rgb=np.asarray(Image.open(tmp).convert("RGB")).copy())
            tmp.unlink(missing_ok=True)
        return CapturedObservation(self.episode_id, self.steps, time.time(),
                                   state.model_dump(mode="json"), frames, terminated=state.ended)

    def finish(self, reason, status=None):
        if self.outcome is None:
            self.finished = True
            o = self._observe()
            verdict = verify_pin(o)
            contacts = _post(self.base, "/debug_contacts", {})
            closeup = "/tmp/so101_rua_final_closeup.png"
            _post(self.base, "/render", {"camera": "cam_insert", "path": closeup})
            fin = _post(self.base, "/episode/finish", {})
            ep_dir = fin.get("episode_dir")
            self.outcome = {"task_success": verdict["success"], "reason": reason,
                            "claimed_status": status, "native_steps": self.steps,
                            "benchmark": "so101_hinsert", "evaluation_protocol": "single_task",
                            "verification": verdict, "video": fin.get("video")}
            if ep_dir:
                doc = {"task": "horizontal_pin_insertion_official_rua", "episode": fin.get("episode_id"),
                       "verified_success": verdict["success"], "verification": verdict,
                       "contacts": contacts, "command_log": self.command_log,
                       "native_outcome": self.outcome}
                with open(Path(ep_dir) / "rua_result.json", "w") as f:
                    json.dump(doc, f, indent=2)
        return dict(self.outcome)

    def close(self):
        self.closed = True

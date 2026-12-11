"""SO101 MuJoCo task environment server — hermes+kimi agent interface.

A long-running process holds the sim; the agent drives it over HTTP:
  GET  /observe                -> JSON observation (proprioception + object state)
  POST /reset                  -> reset scene, start new episode
  POST /move_joints {targets, duration_s}
  POST /move_eef    {pos, rpy?, duration_s, orient_mode}
  POST /gripper     {opening: 0..1, duration_s}
  POST /render      {camera, path?}   -> save PNG
  GET  /episode/finish         -> dump actions log, report frame count

Design mirrors the future SO101Driver: motion is interpolated in joint space and
streamed to position actuators at CONTROL_HZ — the same code path a real
STS3215 driver would use (interpolation lives in the driver layer).
"""
from __future__ import annotations

import json
import math
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import mujoco

SCENE = os.environ.get("SO101_SCENE", "/home/alex/Repo/so101-sim-agent/scene/task_scene.xml")
WORK = Path("/home/alex/Repo/so101-sim-agent/episodes")
CONTROL_HZ = 50
RENDER_FPS = 25
GRIPPER_CLOSED = -0.17453297762778586
GRIPPER_OPEN = 1.7453291995659765
ARM_JOINTS = 5

def rpy_from_mat(m3: np.ndarray) -> list[float]:
    """ZYX euler from 3x3 rotation matrix."""
    sy = math.sqrt(m3[0, 0] ** 2 + m3[1, 0] ** 2)
    if sy > 1e-9:
        roll = math.atan2(m3[2, 1], m3[2, 2])
        pitch = math.atan2(-m3[2, 0], sy)
        yaw = math.atan2(m3[1, 0], m3[0, 0])
    else:
        roll = math.atan2(-m3[1, 2], m3[1, 1])
        pitch = math.atan2(-m3[2, 0], sy)
        yaw = 0.0
    return [roll, pitch, yaw]

def mat_from_rpy(rpy) -> np.ndarray:
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def _skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

def rot_err_log(Rerr: np.ndarray) -> np.ndarray:
    """SO(3) log via quaternion — robust at 0 and pi (no sin-vanishing bug)."""
    tr = float(np.trace(Rerr))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (Rerr[2, 1] - Rerr[1, 2]) / s
        y = (Rerr[0, 2] - Rerr[2, 0]) / s
        z = (Rerr[1, 0] - Rerr[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(Rerr)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-12, 1.0 + Rerr[i, i] - Rerr[j, j] - Rerr[k, k])) * 2.0
        w = (Rerr[k, j] - Rerr[j, k]) / s
        v = np.zeros(3)
        v[i] = 0.25 * s
        v[j] = (Rerr[j, i] + Rerr[i, j]) / s
        v[k] = (Rerr[k, i] + Rerr[i, k]) / s
        x, y, z = v
    if w < 0:
        x, y, z, w = -x, -y, -z, -w
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-9:
        return np.zeros(3)
    ang = 2.0 * math.atan2(n, w)  # 0..pi, w>=0
    return np.array([x, y, z]) * (ang / n)

class SimEnv:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(SCENE)
        self.d = mujoco.MjData(self.m)
        self.site_gf = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.body_cup = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "cup")
        self.body_tray = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "tray")
        self.body_jaw = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
        self.body_gripper = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.body_bolt = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "bolt")
        self.body_cube = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.body_bracket = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "bracket")
        self.variant = {}
        self.pin_spawn = None
        self.socket_face_x = 0.227
        self.geom_cup = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "cup_geom")
        self.geom_gripper = [i for i in range(self.m.ngeom)
                             if "moving_jaw" in (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
        self.joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                            "wrist_flex", "wrist_roll", "gripper"]
        self.joint_ids = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)
                          for n in self.joint_names]
        self.cameras = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_CAMERA, i)
                        for i in range(self.m.ncam)]
        self.renderer = mujoco.Renderer(self.m, height=360, width=480)
        self.perc_renderer = mujoco.Renderer(self.m, height=720, width=960)
        # 独立 scratch MjData：所有 IK 探测在副本上做，绝不触碰实时状态 (C14)
        self._scratch = mujoco.MjData(self.m)
        self.lock = threading.RLock()
        self.episode_dir = None
        self.frames = []
        self.actions_log = []
        self.episode_closed = False
        self.episode_id = None
        self.sim_time = 0.0
        self.cup_spawn = None
        self.cup_max_z = -1.0
        self._cup_jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
        self.cup_dofadr = int(self.m.jnt_dofadr[self._cup_jid]) if self._cup_jid >= 0 else -1
        # 持久化 episode 计数：server 重启不复用旧目录，杜绝新旧帧混编 (C13)
        self._counter_path = WORK / ".episode_counter"
        try:
            self._episode_idx = int(self._counter_path.read_text().strip())
        except Exception:
            self._episode_idx = 0
        print(f"[env] loaded {SCENE}", flush=True)
        print(f"[env] timestep={self.m.opt.timestep}s cameras={self.cameras}", flush=True)

    # ---------- helpers ----------
    def _eval_at(self, q5):
        """Evaluate FK + site Jacobian at joint config q5 on the scratch MjData —
        the live sim state is never touched (C14)."""
        s = self._scratch
        s.qpos[:ARM_JOINTS] = q5
        mujoco.mj_forward(self.m, s)
        pos = s.site_xpos[self.site_gf].copy()
        mat = s.site_xmat[self.site_gf].reshape(3, 3).copy()
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, s, jacp, jacr, self.site_gf)
        return pos, mat, jacp[:, :ARM_JOINTS], jacr[:, :ARM_JOINTS]

    def ik(self, pos, target_R=None, roll=None, axis_target=None, tol=5e-3,
           rot_tol=0.1, max_iters=300, lam=0.1, seed=None):
        """Damped least-squares IK on 5 arm joints, adaptive damping ladder.

        Task constraints (target_R / axis_target are ABSOLUTE targets fixed for
        the whole call — no per-iteration reinterpretation, C05):
          free  : position only (3 rows)
          keep  : target_R full orientation (6 rows; 6>5 DOF, may be infeasible)
          roll  : position + rotation about the CURRENT site-x axis toward
                  target_R (4 rows; pitch/yaw drift in null space)
          align : position + fixed world axis direction (axis_target, 5 rows,
                  exact on 5 DOF — the right mode for insertion/slide moves)

        Convergence requires ALL active constraints within tolerance — no
        position-only fallback acceptance (C04)."""
        q_init = self.d.qpos[:ARM_JOINTS].copy() if seed is None else np.asarray(seed, dtype=float).copy()
        if roll is not None:
            a = float(roll)
            _, R_seed, _, _ = self._eval_at(q_init)
            target_R = R_seed @ np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        if axis_target is not None:
            axis_t = np.asarray(axis_target, dtype=float)
            axis_t = axis_t / max(1e-9, float(np.linalg.norm(axis_t)))
        q = q_init.copy()   # 阻尼阶梯间延续：慢收敛任务（如 align） tier 间不丢进度
        for lam_t, step_cap in ((lam, 0.5), (0.02, 0.3), (0.3, 1.0), (1.0, 2.0)):
            stall = 0
            prev_resid = float("inf")
            for _ in range(max_iters):
                p, R, Jp, Jr = self._eval_at(q)
                e_pos = np.asarray(pos) - p
                pos_n = float(np.linalg.norm(e_pos))
                if target_R is not None:
                    e_rot = rot_err_log(target_R @ R.T)
                else:
                    e_rot = np.zeros(3)
                rot_n = float(np.linalg.norm(e_rot))
                if roll is not None:
                    x_hat = R[:, 0]
                    e_roll = float(np.dot(e_rot, x_hat))
                    resid = pos_n + abs(e_roll)
                    if pos_n < tol and abs(e_roll) < 0.06:
                        return q
                    J = np.vstack([Jp, (x_hat @ Jr) * 0.5])
                    e = np.concatenate([e_pos, [e_roll * 0.5]])
                elif axis_target is not None:
                    a_cur = R[:, 0]
                    e_axis = (axis_t - a_cur) * 0.5        # 降权：位置主导，轴容差放宽 (align 可行性包络)
                    Ja = -_skew(axis_t) @ Jr * 0.5
                    resid = pos_n + float(np.linalg.norm(e_axis)) * 2.0
                    if pos_n < tol and float(np.linalg.norm(a_cur - axis_t)) < 0.08:
                        return q
                    J = np.vstack([Jp, Ja])
                    e = np.concatenate([e_pos, e_axis])
                elif target_R is not None:
                    resid = pos_n + rot_n
                    if pos_n < tol and rot_n < rot_tol:
                        return q
                    J = np.vstack([Jp, Jr * 0.5])
                    e = np.concatenate([e_pos, e_rot * 0.5])
                else:  # free
                    resid = pos_n
                    if pos_n < tol:
                        return q
                    J = Jp.copy()
                    e = e_pos.copy()
                JJt = J @ J.T + (lam_t ** 2) * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JJt, e)
                if J.shape[0] < ARM_JOINTS:   # 欠定任务（free/roll）：零空间自运动把关节拉回行程中点，防极限死 basin
                    N = np.eye(ARM_JOINTS) - J.T @ np.linalg.solve(JJt, J)
                    q_mid = 0.5 * (self.m.jnt_range[self.joint_ids[:ARM_JOINTS], 0]
                                   + self.m.jnt_range[self.joint_ids[:ARM_JOINTS], 1])
                    dq = dq + N @ (0.3 * (q_mid - q))
                n_dq = float(np.linalg.norm(dq))
                if n_dq > step_cap:
                    dq = dq * (step_cap / n_dq)
                q = q + dq
                for i in range(ARM_JOINTS):
                    lo, hi = self.m.jnt_range[self.joint_ids[i]]
                    q[i] = float(np.clip(q[i], lo, hi))
                if abs(prev_resid - resid) < 1e-6:   # 近奇异区收敛速率 ~1e-5/iter，阈值须更小
                    stall += 1
                    if stall > 12:
                        break
                else:
                    stall = 0
                prev_resid = resid
        return None

    def _record_frame(self):
        if self.episode_dir is None:
            return
        self.renderer.update_scene(self.d, camera="cam_task")
        rgb = self.renderer.render()
        if getattr(self, "body_bolt", -1) >= 0 and \
           mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam_insert") >= 0:
            self.renderer.update_scene(self.d, camera="cam_insert")
            rgb_bolt = self.renderer.render()
            rgb = np.concatenate([rgb, rgb_bolt], axis=1)
            from PIL import Image, ImageDraw
            im = Image.fromarray(rgb)
            dr = ImageDraw.Draw(im)
            bz = float(self.d.xpos[self.body_bolt][2])
            is_free = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "bolt_free") >= 0
            if is_free:
                # 水平销钉：入孔深度 = 销钉前端(world x + 销长) 越过当前入口面(socket_face_x) 的距离
                pin_len = float(self.variant.get("pin_length_m", 0.016))
                depth_mm = max(0.0, (float(self.d.xpos[self.body_bolt][0]) + pin_len - self.socket_face_x) * 1000.0)
                title = "SO-101 | Horizontal Pin -> Guided Real Bore (coacd)"
            else:
                depth_mm = max(0.0, (0.024 - bz) * 1000.0)
                title = "SO-101 | Sculta Bolt -> Real Bore (coacd collision)"
            dr.rectangle([0, 0, 960, 22], fill=(20, 24, 32))
            dr.text((10, 5), title, fill=(235, 235, 235))
            dr.text((680, 5), f"Inserted: {depth_mm:.1f} mm", fill=(255, 200, 80))
            rgb = np.array(im)
        idx = len(self.frames)
        self.frames.append(rgb)

    def _run_trajectory(self, q_target5, gripper_target, duration_s, q_start=None, skip_settle=False):
        """Interpolate from q_start (default: current state) to target while stepping physics."""
        steps_per_ctrl = max(1, int(round(self.m.opt.timestep ** -1 / CONTROL_HZ)))
        steps_per_frame = max(1, int(round(self.m.opt.timestep ** -1 / RENDER_FPS)))
        total_steps = max(steps_per_ctrl, int(duration_s / self.m.opt.timestep))
        q0 = self.d.qpos[:ARM_JOINTS].copy() if q_start is None else np.asarray(q_start, dtype=float)
        g0 = self.d.qpos[5]
        for k in range(1, total_steps + 1):
            a = k / total_steps
            a = a * a * (3 - 2 * a)  # smoothstep
            self.d.ctrl[:ARM_JOINTS] = q0 + (q_target5 - q0) * a
            self.d.ctrl[5] = g0 + (gripper_target - g0) * a
            mujoco.mj_step(self.m, self.d)
            self.sim_time += self.m.opt.timestep
            cz = float(self.d.xpos[self.body_cup][2])
            if cz > self.cup_max_z:
                self.cup_max_z = cz
            if k % steps_per_frame == 0:
                self._record_frame()
        # settle
        if not skip_settle:
            for _ in range(int(0.3 / self.m.opt.timestep)):
                self.d.ctrl[:ARM_JOINTS] = q_target5
                self.d.ctrl[5] = gripper_target
                mujoco.mj_step(self.m, self.d)
                self.sim_time += self.m.opt.timestep
                cz = float(self.d.xpos[self.body_cup][2])
                if cz > self.cup_max_z:
                    self.cup_max_z = cz

    # ---------- API ----------
    def reset(self, variant=None):
        with self.lock:
            mujoco.mj_resetData(self.m, self.d)
            self.variant = dict(variant or {})
            if self.body_bracket >= 0 and self.variant.get("socket_pos"):
                self.m.body_pos[self.body_bracket] = self.variant["socket_pos"]
            if self.body_bolt >= 0 and self.variant.get("pin_pos"):
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "bolt_free")
                if jid >= 0:
                    adr = self.m.jnt_qposadr[jid]
                    self.d.qpos[adr:adr + 3] = self.variant["pin_pos"]
                    if self.variant.get("pin_quat"):
                        self.d.qpos[adr + 3:adr + 7] = self.variant["pin_quat"]
            for obj_name, obj_xyz in (self.variant.get("objects") or {}).items():
                jid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{obj_name}_free")
                if jid >= 0 and len(obj_xyz) >= 3:
                    adr = self.m.jnt_qposadr[jid]
                    self.d.qpos[adr:adr + 3] = obj_xyz
            if self.body_bracket >= 0:
                self.socket_face_x = float(self.m.body_pos[self.body_bracket][0] + 0.012)
            mujoco.mj_forward(self.m, self.d)
            # 唯一 episode 目录：计数持久化 + mkdir(exist_ok=False)，重启不混帧 (C13)
            while True:
                self._episode_idx += 1
                ep_dir = WORK / f"ep_{self._episode_idx:03d}"
                try:
                    ep_dir.mkdir(parents=False)
                    break
                except FileExistsError:
                    continue
            try:
                self._counter_path.write_text(str(self._episode_idx))
            except Exception:
                pass
            self.episode_dir = ep_dir
            self.episode_id = f"ep_{self._episode_idx:03d}"
            self.frames = []
            self.actions_log = []
            self.episode_closed = False
            self.sim_time = 0.0
            self.cup_max_z = -1.0
            for _ in range(50):  # settle
                mujoco.mj_step(self.m, self.d)
            self.cup_spawn = self.d.xpos[self.body_cup].copy()
            self.cup_max_z = float(self.cup_spawn[2])
            self.pin_spawn = (self.d.xpos[self.body_bolt].copy() if self.body_bolt >= 0 else None)
            self._record_frame()
            return {"episode": self.episode_id, "dir": str(self.episode_dir),
                    "variant": self.variant.get("name"),
                    "pin_spawn_m": ([round(float(v), 4) for v in self.pin_spawn] if self.pin_spawn is not None else None),
                    "socket_face_x_m": round(self.socket_face_x, 4)}

    def observe(self):
        with self.lock:
            mujoco.mj_forward(self.m, self.d)
            p = self.d.site_xpos[self.site_gf]
            R = self.d.site_xmat[self.site_gf].reshape(3, 3)
            cup = self.d.xpos[self.body_cup]
            tray = self.d.xpos[self.body_tray]
            jaw = self.d.xpos[self.body_jaw]
            gbody = self.d.xpos[self.body_gripper]
            # cup rotation: cup body xmat z-axis vs world z
            cup_R = self.d.xmat[self.body_cup].reshape(3, 3)
            upright = float(cup_R[:, 2] @ np.array([0, 0, 1]))
            # contact between gripper jaw geoms and cup (geoms are unnamed;
            # match via BODY name: 'gripper' (fixed tongue) / 'moving_jaw_so101_v1')
            touching = False
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                pair = {c.geom1, c.geom2}
                if self.geom_cup in pair and len(pair) == 2:
                    other = (pair - {self.geom_cup}).pop()
                    b = self.m.geom_bodyid[other]
                    bn = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
                    if bn in ("gripper", "moving_jaw_so101_v1"):
                        touching = True
            grip_raw = float(self.d.qpos[5])
            opening = (grip_raw - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
            dx, dy = cup[0] - tray[0], cup[1] - tray[1]
            # 0.041 = 托盘半宽 0.062 - 瓶半径 0.021：瓶心必须真正在托盘内。
            # 纪元 B：圆片任务对象靠托盘地面即为 in_tray（地面顶面约 0.0077+安全边 0.001）
            in_tray = bool(abs(dx) < 0.041 and abs(dy) < 0.041 and 0.008 < cup[2] < 0.055)
            # 成功状态机 (C02)：初始状态不满足 —— 必须经历 抬起→释放→静置
            lifted = bool(self.cup_spawn is not None and
                          self.cup_max_z > float(self.cup_spawn[2]) + 0.05)
            released = not touching
            if self.cup_dofadr >= 0:
                v = self.d.qvel[self.cup_dofadr:self.cup_dofadr + 3]
                w = self.d.qvel[self.cup_dofadr + 3:self.cup_dofadr + 6]
                cup_speed = float(np.linalg.norm(v))
                cup_angspeed = float(np.linalg.norm(w))
            else:
                cup_speed, cup_angspeed = 0.0, 0.0
            settled = bool(cup_speed < 0.02 and cup_angspeed < 0.05)
            task_state = {"in_tray": in_tray, "upright": upright > 0.8,
                          "lifted": lifted, "released": released, "settled": settled}
            task_success = all(task_state.values())
            obs = {
                "sim_time_s": round(self.sim_time, 2),
                "joints_rad": [round(float(v), 4) for v in self.d.qpos[:6]],
                "eef_position_m": [round(float(v), 4) for v in p],
                "eef_rpy_rad": [round(v, 4) for v in rpy_from_mat(R)],
                "gripper_opening": round(opening, 3),
                "cup_position_m": [round(float(v), 4) for v in cup],
                "jaw_position_m": [round(float(v), 4) for v in jaw],
                "gripper_body_position_m": [round(float(v), 4) for v in gbody],
                "cup_upright": round(upright, 3),
                "cup_speed_m_s": round(cup_speed, 4),
                "gripper_touching_cup": touching,
                "tray_center_m": [round(float(v), 4) for v in tray],
                "cup_to_tray_xy": [round(float(dx), 4), round(float(dy), 4)],
                "cup_in_tray": in_tray,
                "bolt_position_m": ([round(float(v), 4) for v in self.d.xpos[self.body_bolt]] if self.body_bolt >= 0 else None),
                "cube_position_m": ([round(float(v), 4) for v in self.d.xpos[self.body_cube]] if self.body_cube >= 0 else None),
                "bracket_position_m": ([round(float(v), 4) for v in self.d.xpos[self.body_bracket]] if self.body_bracket >= 0 else None),
                "pin_spawn_m": ([round(float(v), 4) for v in self.pin_spawn] if self.pin_spawn is not None else None),
                "socket_face_x_m": round(self.socket_face_x, 4),
                "variant_name": self.variant.get("name"),
                "task_state": task_state,
                "task_success": bool(task_success),
            }
            return obs

    def _log_action(self, action, extra=None):
        entry = {"t": round(self.sim_time, 2), "action": action}
        if extra:
            entry.update(extra)
        self.actions_log.append(entry)
        # 每次动作即落盘：后续动作失败时日志仍完整 (C09)
        if self.episode_dir is not None:
            try:
                with open(self.episode_dir / "actions.jsonl", "w") as f:
                    for a in self.actions_log:
                        f.write(json.dumps(a, ensure_ascii=False) + "\n")
            except Exception:
                pass

    def move_joints(self, targets, duration_s):
        with self.lock:
            if len(targets) == ARM_JOINTS:
                q = np.array(targets, dtype=float)
                g = float(self.d.qpos[5])
            elif len(targets) == 6:
                q = np.array(targets[:ARM_JOINTS], dtype=float)
                g = float(targets[5])
            else:
                return None, "targets must have 5 or 6 values"
            for i in range(ARM_JOINTS):
                lo, hi = self.m.jnt_range[self.joint_ids[i]]
                q[i] = float(np.clip(q[i], lo, hi))
            self._run_trajectory(q, g, max(0.2, float(duration_s)))
            self._log_action({"type": "move_joints", "targets": [round(float(v), 4) for v in q],
                              "duration_s": duration_s})
            return self.observe(), None

    def _run_waypoints(self, qway, gripper_target, duration_s):
        """Joint-space interpolation through a chain of IK waypoint solutions.
        Segment durations proportional to joint-space distance (keeps TCP ~linear)."""
        if len(qway) == 1:
            return self._run_trajectory(qway[0], gripper_target, duration_s)
        dists = []
        for a, b in zip(qway[:-1], qway[1:]):
            dists.append(float(np.linalg.norm(b - a)))
        total = sum(dists) or 1.0
        for seg_i, (q_a, q_b) in enumerate(zip(qway[:-1], qway[1:])):
            seg_dur = max(0.15, duration_s * dists[seg_i] / total)
            self._run_trajectory(q_b, gripper_target, seg_dur,
                                 q_start=q_a, skip_settle=(seg_i < len(qway) - 2))

    def move_eef(self, pos, rpy, duration_s, orient_mode, roll=None, axis=None):
        with self.lock:
            # 绝对任务目标在一次动作内固定（C05）
            _, R_start, _, _ = self._eval_at(self.d.qpos[:ARM_JOINTS])
            target_R = None
            axis_t = None
            use_roll = None
            if orient_mode == "keep":
                target_R = R_start.copy()
            elif orient_mode == "target":
                target_R = mat_from_rpy(rpy) if rpy is not None else R_start.copy()
            elif orient_mode == "roll":
                a0 = float(roll or 0.0)
                target_R = R_start @ np.array([[1, 0, 0], [0, math.cos(a0), -math.sin(a0)], [0, math.sin(a0), math.cos(a0)]])
                use_roll = a0
            elif orient_mode == "align":
                # 位置 + 固定世界轴方向（5 约束/5 DOF 精确解）——插补/滑入类动作的正确模式 (C06)
                ax = np.asarray(axis, dtype=float) if axis is not None else R_start[:, 0]
                axis_t = ax / max(1e-9, float(np.linalg.norm(ax)))
            elif orient_mode != "free":
                return None, f"unknown orient_mode {orient_mode}"
            p0 = np.array(self.d.site_xpos[self.site_gf].copy())
            p1 = np.asarray(pos, dtype=float)
            dist = float(np.linalg.norm(p1 - p0))
            n_wp = max(3, int(math.ceil(dist / 0.02)) + 1)
            waypoints = [p0 + (p1 - p0) * t for t in np.linspace(0, 1, n_wp)]
            qsols = []
            seed = None
            for wp in waypoints[1:]:
                q = self.ik(wp, target_R=target_R, roll=use_roll,
                            axis_target=axis_t, seed=seed)
                if q is None:
                    q = self.ik(wp, target_R=target_R, roll=use_roll,
                                axis_target=axis_t, seed=None)
                if q is None:
                    return None, f"IK failed: waypoint {np.round(wp,3)} unreachable"
                qsols.append(q)
                seed = q
            # C03 修复：路点链含 q0→q1 首段，不再丢失
            qway = [self.d.qpos[:ARM_JOINTS].copy()] + qsols
            g = float(self.d.qpos[5])
            self._run_waypoints(qway, g, max(0.2, float(duration_s)))
            self._log_action({"type": "move_eef", "pos": [round(float(v), 4) for v in p1],
                              "rpy": rpy, "orient_mode": orient_mode, "roll": roll,
                              "axis": None if axis_t is None else [round(float(v), 4) for v in axis_t],
                              "duration_s": duration_s, "n_waypoints": len(qway)})
            return self.observe(), None

    def gripper(self, opening, duration_s):
        with self.lock:
            o = float(np.clip(opening, 0.0, 1.0))
            g = GRIPPER_CLOSED + o * (GRIPPER_OPEN - GRIPPER_CLOSED)
            q = self.d.qpos[:ARM_JOINTS].copy()
            self._run_trajectory(q, g, max(0.2, float(duration_s)))
            self._log_action({"type": "gripper", "opening": o, "duration_s": duration_s})
            return self.observe(), None

    # （C01）teleport_cup / gripper_on_placed / carry_start / carry_stop 已从正式 API 删除：
    # 用户明确要求演示必须真实物理，特权原语只留 git 历史。

    def debug_contacts(self):
        with self.lock:
            out = []
            for i in range(self.d.ncon):
                c = self.d.contact[i]
                g1, g2 = c.geom1, c.geom2
                b1 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g1]) or "?"
                b2 = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_BODY, self.m.geom_bodyid[g2]) or "?"
                out.append({"bodies": [b1, b2],
                            "pos": [round(float(v), 4) for v in c.pos],
                            "depth": round(float(c.dist), 5)})
            return {"contacts": out, "cup_z": round(float(self.d.xpos[self.body_cup][2]), 4)}

    def render(self, camera, path=None, width=None, height=None):
        with self.lock:
            if camera not in self.cameras:
                return None, f"unknown camera {camera}, available: {self.cameras}"
            use_perc = (width == 960 and height == 720)
            rnd = self.perc_renderer if use_perc else self.renderer
            rnd.update_scene(self.d, camera=camera)
            rgb = rnd.render()
            if path is None:
                path = str(WORK / f"render_{camera}_{int(time.time())}.png")
            import imageio.v3 as iio  # may not exist; fallback below
            iio.imwrite(path, rgb)
            return {"path": path, "shape": list(rgb.shape)}, None

    def finish_episode(self):
        with self.lock:
            import imageio.v3 as iio
            # 幂等 (C08)：重复 finish 返回已有产物路径，不重复编码
            if self.episode_closed:
                video = None
                if self.episode_dir is not None and (self.episode_dir / "episode.mp4").exists():
                    video = str(self.episode_dir / "episode.mp4")
                return {"episode_id": self.episode_id, "episode_dir": str(self.episode_dir),
                        "frames": len(self.frames), "video": video,
                        "log": None if self.episode_dir is None else str(self.episode_dir / "actions.jsonl"),
                        "final_obs": self.observe(), "closed": True}, None
            video = None
            encoding_error = None
            if self.frames and self.episode_dir:
                for i, f in enumerate(self.frames):
                    iio.imwrite(self.episode_dir / f"f_{i:04d}.png", f)
                try:
                    import subprocess
                    mp4 = str(self.episode_dir / "episode.mp4")
                    r = subprocess.run(["ffmpeg", "-y", "-framerate", str(RENDER_FPS),
                                        "-i", str(self.episode_dir / "f_%04d.png"),
                                        "-c:v", "libx264", "-pix_fmt", "yuv420p", mp4],
                                       capture_output=True, timeout=120)
                    if r.returncode == 0:
                        video = mp4
                    else:
                        encoding_error = r.stderr.decode(errors="replace")[-500:]
                except Exception as e:
                    encoding_error = str(e)
                    print("[env] ffmpeg failed:", e, flush=True)
            log_path = None
            if self.episode_dir:
                log_path = str(self.episode_dir / "actions.jsonl")
                with open(log_path, "w") as f:
                    for a in self.actions_log:
                        f.write(json.dumps(a, ensure_ascii=False) + "\n")
            self.episode_closed = True
            final = self.observe()
            return {"episode_id": self.episode_id, "episode_dir": str(self.episode_dir),
                    "frames": len(self.frames), "video": video,
                    "log": log_path, "final_obs": final,
                    "encoding_error": encoding_error, "closed": False}, None

ENV = SimEnv()

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n == 0:
            return {}
        return json.loads(self.rfile.read(n))

    def do_GET(self):
        try:
            if self.path == "/observe":
                self._send(ENV.observe())
            elif self.path == "/episode/finish":
                r, err = ENV.finish_episode()
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            else:
                self._send({"error": "unknown GET path", "paths": ["/observe", "/episode/finish"]}, 404)
        except Exception as e:
            self._send({"error": str(e)}, 500)

    def do_POST(self):
        try:
            b = self._body()
            # 意图先落盘：动作失败时日志里仍能看到失败前想做什么 (C09)
            try:
                ENV.actions_log.append({"t": round(ENV.sim_time, 2), "intent": self.path,
                                        "body": {k: (v if not isinstance(v, list) or len(v) < 20 else f"<{len(v)} vals>")
                                                 for k, v in b.items()}})
                if ENV.episode_dir is not None:
                    with open(ENV.episode_dir / "actions.jsonl", "w") as f:
                        for a in ENV.actions_log:
                            f.write(json.dumps(a, ensure_ascii=False) + "\n")
            except Exception:
                pass
            if self.path == "/reset":
                self._send(ENV.reset(b.get("variant")))
            elif self.path == "/move_joints":
                r, err = ENV.move_joints(b["targets"], b.get("duration_s", 3.0))
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            elif self.path == "/move_eef":
                r, err = ENV.move_eef(b["pos"], b.get("rpy"), b.get("duration_s", 3.0),
                                      b.get("orient_mode", "keep"), roll=b.get("roll"),
                                      axis=b.get("axis"))
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            elif self.path == "/gripper":
                r, err = ENV.gripper(b["opening"], b.get("duration_s", 1.0))
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            elif self.path == "/render":
                r, err = ENV.render(b.get("camera", "cam_main"), b.get("path"), b.get("width"), b.get("height"))
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            elif self.path == "/debug_contacts":
                self._send(ENV.debug_contacts())
            elif self.path == "/episode/finish":
                r, err = ENV.finish_episode()
                self._send(r if err is None else {"error": err}, 200 if err is None else 400)
            else:
                self._send({"error": "unknown POST path"}, 404)
        except Exception as e:
            self._send({"error": str(e)}, 500)

if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get("SO101_PORT", "8377"))
    print(f"[env] listening on :{port}", flush=True)
    # 单线程：所有渲染保持在主线程，避免 EGL context 跨线程冲突
    from http.server import HTTPServer
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()

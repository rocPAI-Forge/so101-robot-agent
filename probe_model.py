"""Probe SO101 MuJoCo model: FK at zero pose, workspace reach, gripper convention."""
import mujoco
import numpy as np

XML = "/home/alex/Repo/so101-sim-agent/scene/so101/so101_new_calib.xml"
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
JN = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

print("=== actuators / joints ===")
for i, n in enumerate(JN):
    ad = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
    jd = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    jadr = m.jnt_qposadr[jd]
    print(f"{n:14s} qposadr={jadr} range=({m.jnt_range[jd][0]:+.3f},{m.jnt_range[jd][1]:+.3f}) ctrlrange=({m.actuator_ctrlrange[ad][0]:+.3f},{m.actuator_ctrlrange[ad][1]:+.3f})")

print("\n=== sites ===")
for i in range(m.nsite):
    print(f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i):20s} body={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.site_bodyid[i])}")

gfr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
gjaw = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
gbod = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")

print("\n=== FK at qpos=0 ===")
d.qpos[:] = 0.0
mujoco.mj_forward(m, d)
gp = d.site_xpos[gfr]
print("gripperframe pos:", np.round(gp, 4))
print("gripperframe xmat:\n", np.round(d.site_xmat[gfr].reshape(3, 3), 3))

def fk(q):
    d.qpos[:] = 0.0
    d.qpos[:5] = q
    mujoco.mj_forward(m, d)
    return d.site_xpos[gfr].copy(), d.site_xmat[gfr].reshape(3, 3).copy()

print("\n=== workspace samples (pan, lift, elbow, wf, wr) ===")
samples = {
    "all_zero": [0, 0, 0, 0, 0],
    "lift+90": [0, 1.57, 0, 0, 0],
    "lift-90": [0, -1.57, 0, 0, 0],
    "elbow+90": [0, 0, 1.57, 0, 0],
    "fold_up": [0, -1.2, -1.2, 1.2, 0],
    "reach_fwd": [0, 0.6, 1.0, 0.5, 0],
    "reach_fwd2": [0, 0.9, 1.2, 0.6, 0],
    "pan+90": [1.57, 0.3, 0.8, 0.4, 0],
}
reach = []
for name, q in samples.items():
    p, _ = fk(q)
    reach.append((name, p, np.linalg.norm(p[:2])))
    print(f"{name:12s} eef=({p[0]:+.3f},{p[1]:+.3f},{p[2]:+.3f})  horiz_reach={np.linalg.norm(p[:2]):.3f}")

print("\n=== gripper open/close probe ===")
for ctrl in [m.actuator_ctrlrange[5][0], 0.7854, m.actuator_ctrlrange[5][1]]:
    d.qpos[:] = 0.0
    d.ctrl[:] = 0.0
    d.ctrl[5] = ctrl
    for _ in range(150):
        mujoco.mj_step(m, d)
    jaw = d.xpos[gjaw]; bod = d.xpos[gbod]
    gap = np.linalg.norm(jaw - bod)
    print(f"ctrl={ctrl:+.4f}  jaw-body dist={gap:.4f}")

print("\n=== mj_jac API check (4.0) ===")
import inspect
try:
    print("mj_jac:", inspect.signature(mujoco.mj_jac))
except Exception as e:
    print("mj_jac sig err:", e)
for fn in ["mj_jacPos", "mj_jacSite", "mj_jacBody"]:
    print(fn, hasattr(mujoco, fn))

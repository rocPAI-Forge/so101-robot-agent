#!/usr/bin/env python3
"""Per-geom AABB of the SO101 gripper (bodies 'gripper' + 'moving_jaw_so101_v1')
in the gripperframe site frame, at open/closed jaw.
"""
import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("scene/task_scene.xml")
d = mujoco.MjData(m)

gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
mj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
roots = (gj, mj)
bodies = set()
for b in range(m.nbody):
    r = b
    while r > 0:
        if r in roots:
            bodies.add(b)
            break
        r = m.body_parentid[r]

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
gjid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
gadr = m.jnt_qposadr[gjid]
print("gripper joint range", m.jnt_range[gjid], "qposadr", gadr)


def report(tag):
    mujoco.mj_forward(m, d)
    sp = d.site_xpos[sid].copy()
    sm = d.site_xmat[sid].copy().reshape(3, 3)
    print(f"\n=== {tag} ===")
    for g in range(m.ngeom):
        b = m.geom_bodyid[g]
        if b not in bodies:
            continue
        gp = d.geom_xpos[g].copy()
        gm = d.geom_xmat[g].copy().reshape(3, 3)
        half = m.geom_aabb[g][:3].copy()
        ctr = m.geom_aabb[g][3:].copy()
        corners = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    cw = gp + gm @ (ctr + np.array([sx, sy, sz]) * half)
                    corners.append(sm.T @ (cw - sp))
        lo = np.min(corners, 0)
        hi = np.max(corners, 0)
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        meshid = m.geom_dataid[g] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
        meshnm = ""
        if meshid >= 0:
            meshnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, meshid) or f"mesh{meshid}"
        bnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        print(f"  [{bnm:>24s}] {nm:10s} {meshnm:28s} x[{lo[0]:+.3f},{hi[0]:+.3f}] "
              f"y[{lo[1]:+.3f},{hi[1]:+.3f}] z[{lo[2]:+.3f},{hi[2]:+.3f}]")


d.qpos[gadr] = m.jnt_range[gjid][1]
report(f"OPEN q5={m.jnt_range[gjid][1]:.2f}")
d.qpos[gadr] = m.jnt_range[gjid][0]
report(f"CLOSED q5={m.jnt_range[gjid][0]:.2f}")

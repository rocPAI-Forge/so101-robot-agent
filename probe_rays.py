#!/usr/bin/env python3
"""Ray-cast the TRUE surface of the SO101 gripper SDF geoms (jaw open/closed).
Rays are cast in a grid around the expected pinch area, expressed in the
gripperframe site frame then transformed to world. Hits on geoms 27-30 give
the real contact surfaces — AABBs lie for diagonal parts.
"""
import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("scene/task_scene.xml")
d = mujoco.MjData(m)

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
gadr = m.jnt_qposadr[gj]

# ready-ish pose so the site isn't at the singular zero config
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]

TARGET_GEOMS = {27: "follower_a", 28: "follower_b", 29: "jaw_a", 30: "jaw_b"}
LABEL = {g: n for g, n in TARGET_GEOMS.items()}


def scan(tag):
    mujoco.mj_forward(m, d)
    sp = d.site_xpos[sid].copy()
    sm = d.site_xmat[sid].copy().reshape(3, 3)
    hits = []
    # vertical rays from above
    for sx in np.arange(-0.07, 0.045, 0.0025):
        for sy in np.arange(-0.048, -0.008, 0.0025):
            p_site = np.array([sx, sy, 0.10])
            p_world = sp + sm @ p_site
            vec = sm @ np.array([0.0, 0.0, -1.0])
            gid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(m, d, p_world, vec, None, 1, -1, gid)
            if dist >= 0 and int(gid[0]) in TARGET_GEOMS:
                hit_site = sm.T @ (p_world + dist * vec - sp)
                hits.append((LABEL[int(gid[0])], hit_site))
    # front rays (-x) to catch vertical blade faces
    for sy in np.arange(-0.048, -0.008, 0.0025):
        for sz in np.arange(-0.06, 0.05, 0.0025):
            p_site = np.array([0.10, sy, sz])
            p_world = sp + sm @ p_site
            vec = sm @ np.array([-1.0, 0.0, 0.0])
            gid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(m, d, p_world, vec, None, 1, -1, gid)
            if dist >= 0 and int(gid[0]) in TARGET_GEOMS:
                hit_site = sm.T @ (p_world + dist * vec - sp)
                hits.append((LABEL[int(gid[0])], hit_site))
    # side rays (+y) to catch faces seen from the pinch-line side
    for sx in np.arange(-0.07, 0.045, 0.0025):
        for sz in np.arange(-0.06, 0.05, 0.0025):
            p_site = np.array([sx, -0.10, sz])
            p_world = sp + sm @ p_site
            vec = sm @ np.array([0.0, 1.0, 0.0])
            gid = np.array([-1], dtype=np.int32)
            dist = mujoco.mj_ray(m, d, p_world, vec, None, 1, -1, gid)
            if dist >= 0 and int(gid[0]) in TARGET_GEOMS:
                hit_site = sm.T @ (p_world + dist * vec - sp)
                hits.append((LABEL[int(gid[0])], hit_site))
    print(f"\n=== {tag}: {len(hits)} top-surface hits (site frame) ===")
    for name in ("jaw_a", "follower_a"):
        pts = np.array([h for n, h in hits if n == name])
        if len(pts) == 0:
            print(f"  {name}: no hits")
            continue
        zmin = pts[:, 2].min()
        low = pts[pts[:, 2] < zmin + 0.003]
        xf = pts[pts[:, 0] > pts[:, 0].max() - 0.003]
        print(f"  {name}: n={len(pts)} x[{pts[:,0].min():+.4f},{pts[:,0].max():+.4f}] "
              f"y[{pts[:,1].min():+.4f},{pts[:,1].max():+.4f}] z[{zmin:+.4f},{pts[:,2].max():+.4f}]")
        print(f"    lowest pts: {np.round(low[:6], 4).tolist()}")
        print(f"    front pts:  {np.round(xf[:6], 4).tolist()}")
    return hits


d.qpos[:5] = READY
d.qpos[gadr] = m.jnt_range[gj][1]
scan(f"OPEN q5={m.jnt_range[gj][1]:.2f}")
d.qpos[gadr] = m.jnt_range[gj][0]
scan(f"CLOSED q5={m.jnt_range[gj][0]:.2f}")

#!/usr/bin/env python3
"""TRUE finger material positions: mesh vertices of gripper geoms transformed
into the gripperframe site frame, at open and closed. AABBs lie for diagonal
meshes — vertices don't.
"""
import mujoco
import numpy as np

m = mujoco.MjModel.from_xml_path("scene/task_scene.xml")
d = mujoco.MjData(m)

sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
gj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper")
gadr = m.jnt_qposadr[gj]

# geoms of interest: 27/28 follower tongue, 29/30 moving jaw
TARGETS = {27: "follower_a", 28: "follower_b", 29: "jaw_a", 30: "jaw_b"}


def report(tag):
    mujoco.mj_forward(m, d)
    sp = d.site_xpos[sid].copy()
    sm = d.site_xmat[sid].copy().reshape(3, 3)
    print(f"\n=== {tag} ===")
    for g, label in TARGETS.items():
        gp = d.geom_xpos[g].copy()
        gm = d.geom_xmat[g].copy().reshape(3, 3)
        vid = m.geom_dataid[g]
        adr = m.mesh_vertadr[vid]
        n = m.mesh_vertnum[vid]
        vlocal = m.mesh_vert[adr:adr + n * 3].reshape(n, 3)
        vw = (gp[:, None] + gm @ vlocal.T).T           # world
        vs = (sm.T @ (vw - sp).T).T                    # site frame
        zmin = vs[:, 2].min()
        sel = vs[vs[:, 2] < zmin + 0.004]              # lowest material band
        print(f"  {label}: n={n}  zmin={zmin:+.4f}  x[{vs[:,0].min():+.3f},{vs[:,0].max():+.3f}] "
              f"y[{vs[:,1].min():+.3f},{vs[:,1].max():+.3f}]")
        print(f"    lowest-band pts: {np.round(sel[:8], 4).tolist()}")
        # most-forward low point (candidate pinch corner)
        cand = vs[np.lexsort((vs[:, 2], -vs[:, 0]))][:5]
        print(f"    front-most pts:  {np.round(cand, 4).tolist()}")


d.qpos[gadr] = m.jnt_range[gj][1]
report(f"OPEN q5={m.jnt_range[gj][1]:.2f}")
d.qpos[gadr] = m.jnt_range[gj][0]
report(f"CLOSED q5={m.jnt_range[gj][0]:.2f}")

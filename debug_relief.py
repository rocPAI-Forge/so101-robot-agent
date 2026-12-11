#!/usr/bin/env python3
"""Relief direction search: run flow to pinned-open state, then for each
candidate relief direction (+x,-x,+y,-y site frame) back off 18mm, release,
settle, measure final displacement & upright."""
import json
import math
import time
import urllib.request

BASE = "http://127.0.0.1:8377"


def post(path, payload=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


def rpy_to_R(rpy):
    r, p, y = rpy
    Rx = [[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]]
    Ry = [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
    Rz = [[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]

    def mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return mm(Rz, mm(Ry, Rx))


def run_to_release():
    post("/reset")
    time.sleep(0.2)
    post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 2.5})
    post("/gripper", {"opening": 1.0, "duration_s": 0.8})
    post("/move_eef", {"pos": [0.20, -0.18, 0.057], "orient_mode": "free", "duration_s": 3.0})
    o = get("/observe")
    R = rpy_to_R(o["eef_rpy_rad"])
    sp = o["eef_position_m"]
    off = [sum(R[i][k] * v for k, v in enumerate((-0.002, -0.012, 0.0))) for i in range(3)]
    pos = [sp[0] + off[0], sp[1] + off[1], 0.0527]
    post("/teleport_cup", {"pos": pos})
    post("/gripper_on_placed", {"opening": 0.0, "duration_s": 3.0, "hold_pos": pos})
    post("/carry_start")
    post("/move_eef", {"pos": [0.20, -0.18, 0.24], "orient_mode": "free", "duration_s": 3.0})
    post("/move_eef", {"pos": [0.20, -0.16, 0.24], "orient_mode": "free", "duration_s": 3.0})
    post("/move_eef", {"pos": [0.20, -0.16, 0.075], "orient_mode": "free", "duration_s": 2.5})
    post("/gripper", {"opening": 1.0, "duration_s": 1.5})
    return get("/observe")


for name, vec in (("+x", (0.018, 0, 0)), ("-x", (-0.018, 0, 0)),
                  ("+y", (0, 0.018, 0)), ("-y", (0, -0.018, 0))):
    o = run_to_release()
    R = rpy_to_R(o["eef_rpy_rad"])
    sp = o["eef_position_m"]
    cup0 = o["cup_position_m"]
    d = [sum(R[i][k] * v for k, v in enumerate(vec)) for i in range(3)]
    rp = [sp[0] + d[0], sp[1] + d[1], sp[2]]
    post("/move_eef", {"pos": rp, "orient_mode": "free", "duration_s": 1.2})
    post("/carry_stop")
    post("/move_eef", {"pos": rp, "orient_mode": "free", "duration_s": 1.2})
    o = get("/observe")
    disp = math.hypot(o["cup_position_m"][0] - cup0[0], o["cup_position_m"][1] - cup0[1])
    print(f"relief {name}: disp={disp:.3f} upright={o['cup_upright']:.3f} "
          f"cup={o['cup_position_m']} success={o['task_success']}", flush=True)

#!/usr/bin/env python3
"""Sweep v2: marker placed ON the actual pinch line (site y ~ -0.031), standing,
against the tongue inner face. Uses eef rpy from /observe to place in world.
"""
import json
import math
import time
import urllib.request

BASE = "http://127.0.0.1:8377"


def post(path, payload=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=120) as r:
        return json.loads(r.read())


def rpy_to_R(rpy):
    r, p, y = rpy
    Rx = [[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]]
    Ry = [[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]]
    Rz = [[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]]

    def mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    return mm(Rz, mm(Ry, Rx))


def trial(site_z, dx, sy=-0.031):
    post("/reset")
    time.sleep(0.2)
    post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 2.5})
    post("/gripper", {"opening": 1.0, "duration_s": 0.8})
    r = post("/move_eef", {"pos": [0.20, -0.16, site_z], "orient_mode": "free", "duration_s": 3.0})
    if "error" in r:
        return {"err": r["error"][:60]}
    o = get("/observe")
    R = rpy_to_R(o["eef_rpy_rad"])
    sp = o["eef_position_m"]
    off = [sum(R[i][k] * v for k, v in enumerate((dx, sy, 0.0))) for i in range(3)]
    pos = [sp[0] + off[0], sp[1] + off[1], 0.045]
    post("/teleport_cup", {"pos": pos})
    o0 = get("/observe")
    post("/gripper", {"opening": 0.0, "duration_s": 2.5})
    o1 = get("/observe")
    d = [o1["cup_position_m"][i] - o0["cup_position_m"][i] for i in range(3)]
    return {"touch": o1["gripper_touching_cup"], "disp": round(math.hypot(d[0], d[1]), 4),
            "dz": round(d[2], 4), "upright": round(o1["cup_upright"], 3),
            "cup": [round(v, 3) for v in o1["cup_position_m"]]}


for sz in (0.052, 0.056, 0.060):
    for dx in (-0.011, -0.017, -0.023):
        try:
            r = trial(sz, dx)
        except Exception as e:
            r = {"exc": str(e)[:70]}
        print(f"sz={sz} dx={dx:+.3f} -> {r}", flush=True)

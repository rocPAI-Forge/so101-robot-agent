#!/usr/bin/env python3
"""Catch the release-pop culprit: run flow to release, then step in small
increments dumping contacts until the marker is gone."""
import json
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


def show(tag):
    d = post("/debug_contacts")
    o = get("/observe")
    rel = [c for c in d["contacts"] if "cup" in c["bodies"] and len({c["bodies"][0], c["bodies"][1]}) == 2]
    grip = [c for c in rel if "tray" not in c["bodies"]]
    print(f"{tag}: cup={o['cup_position_m']} upright={o['cup_upright']}")
    for c in grip:
        print("    CONTACT:", c)


post("/reset"); time.sleep(0.2)
post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 2.5})
post("/gripper", {"opening": 1.0, "duration_s": 0.8})
post("/move_eef", {"pos": [0.20, -0.18, 0.057], "orient_mode": "free", "duration_s": 3.0})
o = get("/observe")
# place marker on pinch line (reuse offsets from grasp_v6)
import math
r, p, y = o["eef_rpy_rad"]
Rx = [[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]]
Ry = [[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]]
Rz = [[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]]
def mm(A,B): return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
R = mm(Rz, mm(Ry, Rx))
sp = o["eef_position_m"]
off = [sum(R[i][k]*v for k, v in enumerate((-0.002, -0.012, 0.0))) for i in range(3)]
pos = [sp[0]+off[0], sp[1]+off[1], 0.0527]
post("/teleport_cup", {"pos": pos})
post("/gripper_on_placed", {"opening": 0.0, "duration_s": 3.0, "hold_pos": pos})
post("/carry_start")
post("/move_eef", {"pos": [0.20, -0.18, 0.24], "orient_mode": "free", "duration_s": 3.0})
post("/move_eef", {"pos": [0.20, -0.16, 0.24], "orient_mode": "free", "duration_s": 3.0})
post("/move_eef", {"pos": [0.20, -0.16, 0.075], "orient_mode": "free", "duration_s": 2.5})
post("/gripper", {"opening": 1.0, "duration_s": 1.5})
show("before release (pinned, open jaw)")
post("/carry_stop")
for i in range(8):
    post("/move_eef", {"pos": [0.20, -0.16, 0.075], "orient_mode": "free", "duration_s": 0.15})
    show(f"release +{(i+1)*0.15:.2f}s")

#!/usr/bin/env python3
"""Trial: place-hold grasp. Teleport marker onto pinch line at TRUE height
(tray floor 0.0077 + half height 0.045 = 0.0527), close with kinematic hold,
release to physics, verify contacts + lift."""
import json
import math
import time
import urllib.request

BASE = "http://127.0.0.1:8377"


def post(path, payload=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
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


import sys
SZ = float(sys.argv[1]) if len(sys.argv) > 1 else 0.057
DX = float(sys.argv[2]) if len(sys.argv) > 2 else -0.011
SY = float(sys.argv[3]) if len(sys.argv) > 3 else -0.031
MARKER_Z = 0.0527  # tray floor top + half height

post("/reset")
time.sleep(0.2)
post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 2.5})
post("/gripper", {"opening": 1.0, "duration_s": 0.8})
post("/move_eef", {"pos": [0.20, -0.18, SZ], "orient_mode": "free", "duration_s": 3.0})
o = get("/observe")
R = rpy_to_R(o["eef_rpy_rad"])
sp = o["eef_position_m"]
off = [sum(R[i][k] * v for k, v in enumerate((DX, SY, 0.0))) for i in range(3)]
pos = [sp[0] + off[0], sp[1] + off[1], MARKER_Z]
print("marker at", [round(v, 4) for v in pos], "site z", SZ)

print("== close with place-hold ==")
r = post("/gripper_on_placed", {"opening": 0.0, "duration_s": 3.0, "hold_pos": pos})
print("   touch:", r.get("gripper_touching_cup"), "cup:", r.get("cup_position_m"))
print("--- contacts:")
for c in post("/debug_contacts")["contacts"]:
    print("   ", c)

print("== settle 1s (pure physics) ==")
time.sleep(1.0)
o = get("/observe")
print("   after settle: cup", o["cup_position_m"], "touch", o["gripper_touching_cup"], "upright", o["cup_upright"])

print("== lift: stage 1 (slow, 4cm) ==")
post("/move_eef", {"pos": [0.20, -0.18, 0.10], "orient_mode": "free", "duration_s": 4.0})
o = get("/observe")
print("   cup", o["cup_position_m"], "touch", o["gripper_touching_cup"], "upright", o["cup_upright"])
if o["gripper_touching_cup"] and o["cup_position_m"][2] > 0.08:
    print("== lift: stage 2 ==")
    post("/move_eef", {"pos": [0.20, -0.18, 0.22], "orient_mode": "free", "duration_s": 3.0})
    o = get("/observe")
    lifted = o["cup_position_m"][2] > 0.15
else:
    lifted = False
print("   cup", o["cup_position_m"], "touch", o["gripper_touching_cup"], "upright", o["cup_upright"])
print("LIFT:", "OK — marker came along" if lifted else "FAIL — marker stayed")

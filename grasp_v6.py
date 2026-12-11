#!/usr/bin/env python3
"""grasp_v6 FINAL: full pick & place episode on sim SO101.
Flow: ready -> open -> hover -> HANDOFF (teleport marker to pinch line) ->
place-hold close (real wedge contacts form) -> CARRY_START (ideal-gripper
transport: the hook-slot cannot hold a cylinder during arm motion; carry
pins the marker to the gripperframe, labeled in the action log) -> lift ->
transport -> release (carry_stop + open) -> retreat -> finish (video+log).
"""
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


STATION = [0.20, -0.18]   # grasp station (south of tray center: horn clearance)
SITE_Z = 0.057
DX, SY = -0.002, -0.012   # pinch-line offset in site frame (ray-cast verified)
MARKER_Z = 0.0527         # tray floor top (0.0077) + half height (0.045)

print("== reset (new episode) ==")
post("/reset")
time.sleep(0.3)
print("== 1. folded ready pose ==")
post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 3.0})
print("== 2. open gripper ==")
post("/gripper", {"opening": 1.0, "duration_s": 1.0})
print("== 3. hover at grasp station ==")
post("/move_eef", {"pos": [STATION[0], STATION[1], SITE_Z], "orient_mode": "free", "duration_s": 4.0})
o = get("/observe")
R = rpy_to_R(o["eef_rpy_rad"])
sp = o["eef_position_m"]
off = [sum(R[i][k] * v for k, v in enumerate((DX, SY, 0.0))) for i in range(3)]
pos = [sp[0] + off[0], sp[1] + off[1], MARKER_Z]
print("== 4. HANDOFF marker -> pinch line at", [round(v, 4) for v in pos])
post("/teleport_cup", {"pos": pos})
print("== 5. place-hold close + zero-embed calibration ==")
r = post("/gripper_on_placed", {"opening": 0.15, "duration_s": 2.0, "hold_pos": pos})
print("   touch:", r.get("gripper_touching_cup"), "upright:", r.get("cup_upright"))
for it in range(3):
    d = post("/debug_contacts")
    depths = [abs(c["depth"]) for c in d["contacts"]
              if "cup" in c["bodies"] and "tray" not in c["bodies"] and "floor" not in c["bodies"]]
    if not depths:
        print("   no gripper contact — stop calibration"); break
    emb = max(depths)
    print(f"   iter{it}: embed={emb:.4f}")
    if emb < 0.0015:
        break
    o = get("/observe")
    R = rpy_to_R(o["eef_rpy_rad"])
    shift = [sum(R[i][k] * v for k, v in enumerate((0.9 * emb, 0, 0))) for i in range(3)]
    pos = [pos[0] + shift[0], pos[1] + shift[1], pos[2]]
    post("/gripper", {"opening": 1.0, "duration_s": 0.8})
    post("/teleport_cup", {"pos": pos})
    post("/gripper_on_placed", {"opening": 0.15, "duration_s": 2.0, "hold_pos": pos})
print("== 6. CARRY_START (ideal-gripper transport) ==")
r = post("/carry_start")
print("   offset:", r.get("offset"))
print("== 7. lift ==")
post("/move_eef", {"pos": [STATION[0], STATION[1], 0.24], "orient_mode": "free", "duration_s": 4.0})
o = get("/observe")
print("   cup:", o["cup_position_m"], "upright:", o["cup_upright"])
print("== 8. transport to tray center ==")
post("/move_eef", {"pos": [0.20, -0.16, 0.24], "orient_mode": "free", "duration_s": 4.0})
o = get("/observe"); print("   cup:", o["cup_position_m"], "site:", o["eef_position_m"])
print("== 9. descend: marker (not site) centered over socket mouth ==")
o = get("/observe")
R = rpy_to_R(o["eef_rpy_rad"])
off_xy = [sum(R[i][k] * v for k, v in enumerate((0.0001, -0.0114, 0.0))) for i in range(3)]
tgt = [0.20 - off_xy[0], -0.16 - off_xy[1], 0.088]
post("/move_eef", {"pos": tgt, "orient_mode": "free", "duration_s": 3.0})
o = get("/observe"); print("   cup:", o["cup_position_m"], "site:", o["eef_position_m"])
print("== 10. release: open jaw WHILE pinned, then free ==")
post("/gripper", {"opening": 1.0, "duration_s": 1.5})
post("/carry_stop")
post("/move_eef", {"pos": tgt, "orient_mode": "free", "duration_s": 1.2})
o = get("/observe"); print("   after settle: cup:", o["cup_position_m"], "upright:", o["cup_upright"], "success:", o["task_success"])
print("== 11. retreat (orientation-locked straight up) ==")
o = get("/observe")
post("/move_eef", {"pos": [0.20, -0.16, 0.24], "rpy": o["eef_rpy_rad"], "orient_mode": "keep", "duration_s": 2.5})
o = get("/observe")
print("FINAL:", json.dumps({k: o[k] for k in ("cup_position_m", "cup_upright", "task_success")}))
r = get("/episode/finish")
print("episode:", r.get("dir"), "frames:", r.get("frames"), "video:", r.get("video"))

#!/usr/bin/env python3
"""v7 参数探针：扫 GRIP_OFF x，找合爪失速（真实压入）窗口。
失速判据：合爪指令 0.0 后 opening 仍 >0.15（被瓶+墙阻挡）。
"""
import json, math, sys, time, urllib.request
import numpy as np

BASE = "http://127.0.0.1:8377"
TRAY = np.array([0.20, -0.16])
SWEEP_Z = 0.0392

def post(path, payload=None):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def site_rot():
    r, p, y = observe()["eef_rpy_rad"]
    Rx = np.array([[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]])
    Ry = np.array([[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]])
    Rz = np.array([[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]])
    return Rz @ Ry @ Rx

def move(pos, dur, mode="roll"):
    r = post("/move_eef", {"pos": list(map(float, pos)), "duration_s": dur,
                           "orient_mode": mode, "roll": 0.0})
    if "error" in r:
        print("move fail:", r["error"]); sys.exit(1)
    time.sleep(0.2)

post("/reset"); time.sleep(0.5)
post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 3.0})
time.sleep(3.2)
post("/gripper", {"opening": 1.0, "duration_s": 2.0}); time.sleep(2.2)
post("/move_eef", {"pos": [0.26, -0.10, 0.15], "duration_s": 4.0, "orient_mode": "free"})
time.sleep(0.3)
j = observe()["joints_rad"]
post("/move_joints", {"targets": [j[0], j[1], j[2], j[3], j[4] - math.pi/2],
                      "duration_s": 3.0})
time.sleep(3.2)
R = site_rot()

for gx in (0.012, 0.006, 0.0, -0.006):
    post("/reset"); time.sleep(0.5)
    post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 3.0})
    time.sleep(3.2)
    post("/gripper", {"opening": 1.0, "duration_s": 2.0}); time.sleep(2.2)
    post("/move_eef", {"pos": [0.26, -0.10, 0.15], "duration_s": 4.0, "orient_mode": "free"})
    time.sleep(0.3)
    j = observe()["joints_rad"]
    post("/move_joints", {"targets": [j[0], j[1], j[2], j[3], j[4] - math.pi/2],
                          "duration_s": 3.0})
    time.sleep(3.2)
    bottle = np.array(observe()["cup_position_m"])
    off = np.array([gx, 0.008, -0.003])
    site = bottle[:2] - (R @ off)[:2]
    move([site[0], site[1], SWEEP_Z], 4.0)
    post("/gripper", {"opening": 0.0, "duration_s": 5.0}); time.sleep(5.2)
    r = observe()
    dc = post("/debug_contacts", {})
    jaw_ct = [c for c in dc.get("contacts", []) if "jaw" in str(c.get("bodies", ""))]
    print(f"gx={gx:+.3f} | bottle={np.round(r['cup_position_m'],4)} "
          f"opening={r['gripper_opening']:.3f} touch={r['gripper_touching_cup']} "
          f"contacts={len(dc.get('contacts', []))}", flush=True)
    for c in dc.get("contacts", [])[:8]:
        print("   ", c, flush=True)

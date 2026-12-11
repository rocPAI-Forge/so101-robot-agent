#!/usr/bin/env python3
"""probe_push2: 推位诊断 —— 实际 site 位置 + 全接触 dump + z 扫描。"""
import json, time, urllib.request, urllib.error
import numpy as np

BASE = "http://127.0.0.1:8377"
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]

def post(p, pl=None):
    r = urllib.request.Request(BASE + p, data=json.dumps(pl or {}).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(r, timeout=120).read())
    except urllib.error.HTTPError as e:
        return {"HTTP": e.code, "body": e.read().decode()[:200]}

def obs():
    return json.loads(urllib.request.urlopen(BASE + "/observe", timeout=30).read())

def move(pos, dur=2.0):
    r = post("/move_eef", {"pos": list(map(float, pos)), "duration_s": dur,
                           "orient_mode": "free"})
    time.sleep(0.2)
    return r

post("/reset"); time.sleep(0.5)
post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
post("/gripper", {"opening": 1.0, "duration_s": 2.0}); time.sleep(2.2)
o = obs()
disc = np.array(o["cup_position_m"])
print(f"disc={np.round(disc,4)}", flush=True)

# 从 +x 侧接近盘边，z 扫描 + 接触 dump
for z in [0.017, 0.014, 0.011]:
    for bx in [0.272, 0.268, 0.264, 0.261]:
        move([bx, disc[1], z], dur=1.5)
        o = obs()
        c = post("/debug_contacts")
        cons = [x for x in c["contacts"] if "gripper" in str(x["bodies"]) or "jaw" in str(x["bodies"])]
        site = o["eef_position_m"]
        print(f"z={z} bx={bx}: site={np.round(site,4)} cup={np.round(np.array(o['cup_position_m']),4)} "
              f"grip_contacts={cons}", flush=True)
        if cons:
            break
    print("---", flush=True)

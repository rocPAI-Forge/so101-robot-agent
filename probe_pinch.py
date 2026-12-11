#!/usr/bin/env python3
"""probe_pinch: 验证 route A 的"楔入-捏取"可行性。
舌头(tongue, gripper body)从盘边缘低姿态楔入盘底 → 合爪(jaw 从上方压盘顶)
→ 形成 tongue-盘-jaw 三明治捏取 → 抬升验证。
"""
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

def move(pos, dur=3.0):
    r = post("/move_eef", {"pos": list(map(float, pos)), "duration_s": dur,
                           "orient_mode": "free"})
    time.sleep(0.2)
    return r

def grip(o, dur=2.5):
    post("/gripper", {"opening": o, "duration_s": dur})
    time.sleep(0.2)

def contacts():
    return post("/debug_contacts")

print("[0] reset + ready + open", flush=True)
post("/reset"); time.sleep(0.5)
post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
grip(1.0, 2.0)
o = obs()
disc = np.array(o["cup_position_m"])
print(f"disc={np.round(disc,4)} site={o['eef_position_m']}", flush=True)

# 舌从 +x 侧（远离托盘墙的一侧）低姿态进入
# 盘边缘 x = disc_x + 0.02；舌 site 在其外侧 8mm，z 低到接近盘面中部以下
edge_x = disc[0] + 0.020
for z_try in [0.012, 0.010, 0.008]:
    print(f"[1] 楔入试探 z={z_try}", flush=True)
    move([edge_x + 0.008, disc[1], z_try + 0.01], dur=3.0)   # 先到边缘上方
    move([edge_x + 0.008, disc[1], z_try], dur=2.0)          # 降到楔入高度
    # 缓慢向盘心滑入 12mm
    for i in range(1, 5):
        move([edge_x + 0.008 - 0.003 * i, disc[1], z_try], dur=1.5)
        o = obs()
        cup = o["cup_position_m"]
        print(f"    slide{i}: site_x={edge_x+0.008-0.003*i:.4f} cup={np.round(cup,4)} "
              f"touching={o['gripper_touching_cup']}", flush=True)
    # 合爪捏取
    grip(0.0, 3.0)
    o = obs()
    c = contacts()
    cup_cons = [x for x in c["contacts"] if "cup" in str(x["bodies"])]
    print(f"    close: opening={o['gripper_opening']} touching={o['gripper_touching_cup']}", flush=True)
    print(f"    cup contacts: {cup_cons}", flush=True)
    # 抬升测试
    z0 = o["cup_position_m"][2]
    s = o["eef_position_m"]
    move([s[0], s[1], s[2] + 0.05], dur=3.0)
    o = obs()
    z1 = o["cup_position_m"][2]
    print(f"    lift: cup z {z0:.4f} -> {z1:.4f} touching={o['gripper_touching_cup']}", flush=True)
    if z1 > z0 + 0.02:
        print(f"    *** PINCH SUCCESS at z_try={z_try} ***", flush=True)
        break
    # 失败则张开退回，试下一个高度
    grip(1.0, 2.0)
    move([edge_x + 0.03, disc[1], 0.06], dur=3.0)

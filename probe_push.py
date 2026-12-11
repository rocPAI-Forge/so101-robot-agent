#!/usr/bin/env python3
"""probe_push: 验证舌面推盘（bulldozer push）。
舌头垂直面挡在盘的后缘（相对目标方向），平移把盘推到目标点。
每次推进后重读盘心，重新定位到盘后方，保持几何接触。
"""
import json, time, urllib.request, urllib.error
import numpy as np

BASE = "http://127.0.0.1:8378"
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
    if "error" in r or "HTTP" in r:
        raise RuntimeError(f"move {pos} failed: {r}")
    time.sleep(0.2)
    return r

def grip(o, dur=2.5):
    post("/gripper", {"opening": o, "duration_s": dur})
    time.sleep(0.2)

print("[0] reset + ready + open", flush=True)
post("/reset"); time.sleep(0.5)
post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
grip(1.0, 2.0)
o = obs()
disc = np.array(o["cup_position_m"])
tray = np.array(o["tray_center_m"])
tgt = np.array([tray[0] - 0.03, tray[1] + 0.015])
print(f"disc={np.round(disc,4)} target_xy={np.round(tgt,4)}", flush=True)

PUSH_Z = 0.017   # 舌面覆盖盘侧带（盘侧 z 0.0074-0.0134）
d0 = tgt - disc[:2]
d0 = d0 / np.linalg.norm(d0)
# 初始推位：盘后缘外 6mm
behind = disc[:2] - d0 * 0.026
move([behind[0], behind[1], PUSH_Z + 0.02], dur=3.0)
move([behind[0], behind[1], PUSH_Z], dur=2.0)

for seg in range(12):
    o = obs()
    cup = np.array(o["cup_position_m"])
    d = tgt - cup[:2]
    dn = float(np.linalg.norm(d))
    print(f"seg{seg}: cup={np.round(cup[:2],4)} dist={dn:.4f} touching={o['gripper_touching_cup']}", flush=True)
    if dn < 0.012:
        print("*** PUSH REACHED TARGET ***", flush=True)
        break
    dirn = d / dn
    step = min(0.010, dn)
    # 推位：盘心后方 24mm（盘半径 20mm，舌面厚 ~4mm → 舌面贴盘后缘）
    push_pt = cup[:2] - dirn * 0.024 + dirn * step
    move([push_pt[0], push_pt[1], PUSH_Z], dur=2.0)

o = obs()
cup = np.array(o["cup_position_m"])
dist = float(np.linalg.norm(tgt - cup[:2]))
print(f"[final] cup={np.round(cup[:2],4)} dist_to_target={dist:.4f} "
      f"in_tray={o['task_state']['in_tray']}", flush=True)
fin = post("/episode/finish")
print(f"episode={fin.get('episode_id')} video={fin.get('video')}", flush=True)

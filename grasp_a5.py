#!/usr/bin/env python3
"""Route A test v3: press the flat disc down like v7's slide-in, detect touch, test lift."""
import json, sys, time, urllib.request
import numpy as np

BASE = "http://127.0.0.1:8377"
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]

def post(path, payload=None):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def move(pos, dur=3.0, mode="free", roll=None):
    payload = {"pos": list(map(float, pos)), "duration_s": dur, "orient_mode": mode}
    if roll is not None:
        payload["roll"] = roll
    r = post("/move_eef", payload)
    time.sleep(0.3)

def grip(opening, dur=2.0):
    post("/gripper", {"opening": opening, "duration_s": dur})
    time.sleep(0.3)

def main():
    post("/reset"); time.sleep(0.5)
    post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
    grip(1.0, 2.0)

    o = observe()
    disc = np.array(o["cup_position_m"])
    disc_top = disc[2] + 0.003
    print(f"disc: {np.round(disc,4)} disc_top≈{disc_top:.4f}", flush=True)

    # press down from above the disc, stepwise, like v7 slide-in
    move([disc[0], disc[1], disc_top + 0.02], mode="free", dur=4.0)
    o = observe()
    print(f"hover site_z={o['eef_position_m'][2]:.4f}", flush=True)

    touching = False
    for i in range(14):
        cur = observe()
        sz = float(cur["eef_position_m"][2])
        target = disc_top + 0.02 - i * 0.004
        if sz <= disc_top + 0.012:
            break
        try:
            move([disc[0], disc[1], target], mode="roll", roll=0.0, dur=3.0)
        except Exception as e:
            print(f"press fail: {e}", flush=True)
            continue
        cur = observe()
        t = cur["gripper_touching_cup"]
        print(f"press-> {target:.4f}: site_z={cur['eef_position_m'][2]:.4f} touching={t} disc_z={cur['cup_position_m'][2]:.4f}", flush=True)
        if t:
            touching = True
            break
    if not touching:
        print("NO TOUCH", flush=True)
        return 1

    # lift
    site_z = float(observe()["eef_position_m"][2])
    move([disc[0], disc[1], site_z + 0.05], mode="roll", roll=0.0, dur=5.0)
    o2 = observe()
    dz = o2["cup_position_m"][2] - observe()["cup_position_m"][2]
    print(f"after lift: touching={o2['gripper_touching_cup']} disc_z={o2['cup_position_m'][2]:.4f}", flush=True)
    r = post("/debug_contacts", {})
    print(f"contacts: {r['contacts'][:8]}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())

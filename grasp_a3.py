#!/usr/bin/env python3
"""Route A test: adaptive hover to get touching on the flat disc, then lift."""
import json, math, sys, time, urllib.request, urllib.error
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

    # adaptive: close at several hover heights until touching
    o = None
    for gz in np.arange(disc_top - 0.014, disc_top + 0.008, 0.002):
        try:
            move([disc[0], disc[1], gz], mode="free", dur=3.5)
            grip(0.0, 2.0)
            o = observe()
        except Exception as e:
            print(f"gz={gz:.4f} move failed: {e}", flush=True)
            continue
        print(f"gz={gz:.4f} touching={o['gripper_touching_cup']} opening={o['gripper_opening']} site_z={o['eef_position_m'][2]:.4f} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
        if o["gripper_touching_cup"]:
            break
    if not o or not o["gripper_touching_cup"]:
        print("NO TOUCH", flush=True)
        return 1

    print("[lift] moving up...", flush=True)
    site_z = o["eef_position_m"][2]
    move([disc[0], disc[1], site_z + 0.05], mode="roll", roll=0.0, dur=5.0)
    o2 = observe()
    print(f"after lift: disc_z={o2['cup_position_m'][2]:.4f} (was {o['cup_position_m'][2]:.4f}) touching={o2['gripper_touching_cup']}", flush=True)
    r = post("/debug_contacts", {})
    print(f"contacts: {r['contacts'][:8]}", flush=True)
    return 0 if o2["cup_position_m"][2] > o["cup_position_m"][2] + 0.01 else 1

if __name__ == "__main__":
    sys.exit(main())

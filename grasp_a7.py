#!/usr/bin/env python3
"""Route A test v5: touching replication + detailed lift test."""
import json, sys, time, urllib.request, urllib.error
import numpy as np

BASE = "http://127.0.0.1:8377"
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]

def post(path, payload=None):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:200]}"}

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def move(pos, dur=4.0, mode="free", roll=None):
    payload = {"pos": list(map(float, pos)), "duration_s": dur, "orient_mode": mode}
    if roll is not None:
        payload["roll"] = roll
    r = post("/move_eef", payload)
    if "error" in r:
        print(f"   move err: {r['error']}", flush=True)
    time.sleep(0.3)

def grip(opening, dur=3.0):
    r = post("/gripper", {"opening": opening, "duration_s": dur})
    if "error" in r:
        print(f"   grip err: {r['error']}", flush=True)
    time.sleep(0.3)

def main():
    post("/reset"); time.sleep(0.5)
    post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
    grip(1.0, 2.0)

    o = observe()
    disc = np.array(o["cup_position_m"])
    disc_top = disc[2] + 0.003
    print(f"disc: {np.round(disc,4)} disc_top≈{disc_top:.4f}", flush=True)

    # replicate touching sequence
    touching = False
    for t in [disc_top + 0.02, disc_top + 0.008, disc_top - 0.005, disc_top - 0.017]:
        move([disc[0], disc[1], t], mode="free", dur=4.0)
        grip(0.0, 3.0)
        o = observe()
        print(f"t={t:.4f}: site_z={o['eef_position_m'][2]:.4f} touching={o['gripper_touching_cup']} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
        if o["gripper_touching_cup"]:
            touching = True
            break
    if not touching:
        print("NO TOUCH", flush=True)
        return 1

    site_z = float(o["eef_position_m"][2])
    print(f"touching state: site_z={site_z:.4f} jaw={np.round(o['jaw_position_m'],4)} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
    print(f"\nLIFT test from site_z={site_z:.4f}", flush=True)
    for dz_t in (0.03, 0.05, 0.10, 0.16):
        tgt = site_z + dz_t
        move([disc[0], disc[1], tgt], mode="roll", roll=0.0, dur=5.0)
        o2 = observe()
        print(f"lift to {tgt:.4f}: site_z={o2['eef_position_m'][2]:.4f} disc_z={o2['cup_position_m'][2]:.4f} touching={o2['gripper_touching_cup']} jaw={np.round(o2['jaw_position_m'],4)}", flush=True)

    r = post("/debug_contacts", {})
    print(f"contacts: {r['contacts'][:10]}", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())

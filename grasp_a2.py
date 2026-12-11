#!/usr/bin/env python3
"""Route A diagnostic: find the hover height where closing the jaw
contacts the flat disc."""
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

def move(pos, dur=3.0, mode="free"):
    r = post("/move_eef", {"pos": list(map(float, pos)), "duration_s": dur,
                           "orient_mode": mode})
    time.sleep(0.3)

def main():
    post("/reset"); time.sleep(0.5)
    post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
    post("/gripper", {"opening": 1.0, "duration_s": 2.0}); time.sleep(0.5)

    o = observe()
    disc = np.array(o["cup_position_m"])
    disc_top = disc[2] + 0.003
    print(f"disc: {np.round(disc,4)} disc_top≈{disc_top:.4f}", flush=True)
    print(f"site_z@reset: {o['eef_position_m'][2]:.4f}", flush=True)

    for gap in (0.02, 0.008, -0.005):
        z = disc_top + gap
        print(f"\n== hover site_z target={z:.4f}", flush=True)
        move([disc[0], disc[1], z], dur=4.0)
        o = observe()
        print(f"   site_z now={o['eef_position_m'][2]:.4f} opening={o['gripper_opening']}", flush=True)
        post("/gripper", {"opening": 0.0, "duration_s": 3.0}); time.sleep(0.5)
        o = observe()
        print(f"   after close: site_z={o['eef_position_m'][2]:.4f} touching={o['gripper_touching_cup']} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
        r = post("/debug_contacts", {})
        print(f"   contacts: {r['contacts'][:6]}", flush=True)
        # reopen and let cup settle back down a bit
        post("/gripper", {"opening": 1.0, "duration_s": 1.5}); time.sleep(0.4)
        move([disc[0], disc[1], disc_top + 0.008], dur=2.0)

if __name__ == "__main__":
    main()

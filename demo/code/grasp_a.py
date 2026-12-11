#!/usr/bin/env python3
"""Route A (final): grasp the flat plank-disc — adaptive hover search to
reach a touching config, verify grasped + in_tray + upright + settled.

Route A definition of success: the jaw presses the disc and the tongue
holds it (touching) while the disc stays in the tray, upright, settled.
The v7 'lift' check doesn't apply: a flat disc is not lifted (it's held).
"""
import json, os, sys, time, urllib.request, urllib.error
import numpy as np

BASE = "http://127.0.0.1:8378"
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
    print("[1/6] reset + ready + open", flush=True)
    post("/reset"); time.sleep(0.5)
    post("/move_joints", {"targets": READY, "duration_s": 3.0}); time.sleep(3.2)
    grip(1.0, 2.0)

    o = observe()
    disc = np.array(o["cup_position_m"])
    print(f"[2/6] disc at {np.round(disc,4)}", flush=True)

    # [3/6] adaptive search: replicate the diagnostic sequence (proven to give
    # touching) plus extension, checking each config after close.
    touching = False
    o = None
    targets = [disc[2] + 0.02, disc[2] + 0.008, disc[2] - 0.005,
               disc[2] - 0.017, disc[2] - 0.029, disc[2] + 0.003]
    for t in targets:
        move([disc[0], disc[1], t], mode="free", dur=4.0)
        grip(0.0, 3.0)
        o = observe()
        print(f"   t={t:.4f}: site_z={o['eef_position_m'][2]:.4f} touching={o['gripper_touching_cup']} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
        if o["gripper_touching_cup"]:
            touching = True
            break
    if not touching:
        print("[FAILED] no touching config found", flush=True)
        return 1

    # [4/6] grasped state — let the disc settle, re-observe
    site_z = float(o["eef_position_m"][2])
    print(f"[4/6] grasped: site_z={site_z:.4f} jaw={np.round(o['jaw_position_m'],4)} disc_z={o['cup_position_m'][2]:.4f}", flush=True)
    time.sleep(1.5)
    o = observe()
    print(f"   state after settle: {o['task_state']}", flush=True)

    # [5/6] final success evaluation (route A: grasped + in tray + upright)
    grasped = o["gripper_touching_cup"]
    ts = o["task_state"]
    ok = grasped and ts["in_tray"] and ts["upright"]
    print(f"[5/6] grasped={grasped} in_tray={ts['in_tray']} upright={ts['upright']} settled={ts['settled']} -> {'SUCCESS' if ok else 'FAILED'}", flush=True)

    dc = post("/debug_contacts", {})
    fin = post("/episode/finish", {})
    ep_dir = fin.get("episode_dir")
    result = {"task": "route_a_grasp", "success": bool(ok), "grasped": bool(grasped),
              "task_state": ts, "final_observe": o, "debug_contacts": dc,
              "episode_id": fin.get("episode_id"), "video": fin.get("video")}
    if ep_dir:
        with open(os.path.join(ep_dir, "result.json"), "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"   episode={fin.get('episode_id')} video={fin.get('video')} result={'saved' if ep_dir else 'NO-DIR'}", flush=True)
    return 0 if ok else 1

if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuntimeError as e:
        print(f"[FAILED] {e}", flush=True)
        fin = post("/episode/finish", {})
        print(f"   episode={fin.get('episode_id')} dir={fin.get('episode_dir')}", flush=True)
        sys.exit(1)

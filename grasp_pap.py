#!/usr/bin/env python3
"""pick and place (route A): grasp the blue disc (tongue-hold, like grasp_a),
then slide it to a NEW spot on the tray and verify it rests there upright."""
import sys
import time

import numpy as np

sys.path.insert(0, "/home/alex/Repo/so101-sim-agent")
import grasp_a as A


def checked(path, payload=None):
    r = A.post(path, payload)
    if "error" in r:
        raise RuntimeError(f"{path}: {r['error']}")
    return r


def main():
    print("[1/6] reset + ready + open", flush=True)
    checked("/reset")
    time.sleep(0.5)
    A.post("/move_joints", {"targets": A.READY, "duration_s": 3.0})
    time.sleep(3.2)
    A.grip(1.0, 2.0)

    o = A.observe()
    disc = np.array(o["cup_position_m"])
    print(f"[2/6] disc at {np.round(disc, 4)}", flush=True)

    # [3/6] grasp (same adaptive search as grasp_a)
    touching = False
    targets = [disc[2] + 0.02, disc[2] + 0.008, disc[2] - 0.005,
               disc[2] - 0.017, disc[2] - 0.029]
    for t in targets:
        A.move([disc[0], disc[1], t], mode="free", dur=4.0)
        A.grip(0.0, 3.0)
        o = A.observe()
        print(f"   t={t:.4f}: touching={o['gripper_touching_cup']} "
              f"cup_z={o['cup_position_m'][2]:.4f}", flush=True)
        if o["gripper_touching_cup"]:
            touching = True
            break
    if not touching:
        print("[FAILED] no touching config found", flush=True)
        checked("/episode/finish")
        return 1
    time.sleep(1.0)
    o = A.observe()
    print(f"[3/6] grasped: touching={o['gripper_touching_cup']} "
          f"in_tray={o['task_state']['in_tray']} upright={o['task_state']['upright']}",
          flush=True)

    # [4/6] transport: bulldozer push —— 舌面挡在盘后缘，1cm/段推向目标，
    # 每段重读盘心重新定位（probe_push 验证可行）
    tray = np.array(o["tray_center_m"])
    cup0 = np.array(o["cup_position_m"])
    tgt_xy = np.array([tray[0] - 0.03, tray[1] + 0.015])
    PUSH_Z = 0.017   # 舌面覆盖盘侧带（盘侧 z 0.0074-0.0134）
    d0 = tgt_xy - cup0[:2]
    d0 = d0 / np.linalg.norm(d0)
    behind = cup0[:2] - d0 * 0.026
    A.move([behind[0], behind[1], PUSH_Z + 0.02], dur=3.0)
    A.move([behind[0], behind[1], PUSH_Z], dur=2.0)
    slid = False
    for seg in range(14):
        o = A.observe()
        cup = np.array(o["cup_position_m"])
        d = tgt_xy - cup[:2]
        dn = float(np.linalg.norm(d))
        print(f"   seg{seg}: cup={np.round(cup[:2],4)} dist={dn:.4f} "
              f"touching={o['gripper_touching_cup']}", flush=True)
        if dn < 0.012:
            slid = True
            break
        dirn = d / dn
        step = min(0.010, dn)
        push_pt = cup[:2] - dirn * 0.024 + dirn * step
        A.move([push_pt[0], push_pt[1], PUSH_Z], dur=2.0)
    time.sleep(1.0)
    o = A.observe()
    cup1 = np.array(o["cup_position_m"])
    slid = slid or np.linalg.norm(cup1[:2] - tgt_xy) < 0.02
    print(f"[4/6] push: cup {np.round(cup0[:2],4)} -> {np.round(cup1[:2],4)} "
          f"slid_to_target={slid}", flush=True)

    # [5/6] place: open gripper, verify cup rests in tray, upright, at target
    A.grip(1.0, 2.0)
    time.sleep(0.8)
    o = A.observe()
    dx, dy = o["cup_position_m"][0] - tgt_xy[0], o["cup_position_m"][1] - tgt_xy[1]
    at_target = abs(dx) < 0.03 and abs(dy) < 0.03
    ok = o["task_state"]["in_tray"] and o["task_state"]["upright"] and at_target
    print(f"[5/6] placed: touching={o['gripper_touching_cup']} "
          f"in_tray={o['task_state']['in_tray']} upright={o['task_state']['upright']} "
          f"at_target(dx={dx:.3f},dy={dy:.3f}) -> {'SUCCESS' if ok else 'FAILED'}",
          flush=True)

    dc = A.post("/debug_contacts", {})
    fin = checked("/episode/finish")
    ep_dir = fin.get("episode_dir")
    import json as _json, os as _os
    result = {"task": "pick_and_place", "success": bool(ok), "slid": bool(slid),
              "at_target": bool(at_target), "task_state": o["task_state"],
              "final_observe": o, "debug_contacts": dc,
              "episode_id": fin.get("episode_id"), "video": fin.get("video")}
    if ep_dir:
        with open(_os.path.join(ep_dir, "result.json"), "w") as f:
            _json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"   episode={fin.get('episode_id')} video={fin.get('video')} result={'saved' if ep_dir else 'NO-DIR'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

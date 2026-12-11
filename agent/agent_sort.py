"""Task 2 for the SO-101 RUA harness: dual-object spatial sorting on an open mat.

Same RUA Direct tool surface (observe/move/grasp/release/hold/finish) and local LLM
brain as agent_insert.py, but a different skill family: planar bulldozer-pushing of
two distinct objects (blue disc -> green Zone A, orange cube -> yellow Zone B).

All object and target positions fed to the LLM come from cam_top RGB (SortPerceiver).
MuJoCo ground truth is used ONLY by verify() after termination.

Run:  PORT=8383 python agent_sort.py --variant '{"name":"baseline"}'
"""
import argparse
import json
import math
import os
import time
import numpy as np
from PIL import Image

from so101_env import SO101Env
from rua_tools import make_dispatcher, TOOL_SCHEMAS
from llm_client import LLM
from vision_sort import SortPerceiver

PORT = int(os.environ.get("PORT", "8383"))
SO101_DIR = "/home/alex/Repo/so101-sim-agent"
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]
MAX_TURNS = 70
WALL_BUDGET_S = 25 * 60

SORT_TOOL_SCHEMAS = [dict(s) for s in TOOL_SCHEMAS]
SORT_TOOL_SCHEMAS[0] = {"type": "function", "function": {
    "name": "observe",
    "description": "Read the current top-down RGB vision estimate: blue disc (disc_m), orange cube (cube_m), green target Zone A (zone_a_m), yellow target Zone B (zone_b_m), distances to target in mm, plus your own gripper site (eef_site_m). Returns null positions if occluded.",
    "parameters": {"type": "object", "properties": {}}}}

SYSTEM_TEMPLATE = """You are the planning brain of an SO-101 robot arm performing a REAL dual-object sorting task in MuJoCo physics.

TASK (COLOR-MATCHED SORTING - the single most important rule):
Sort by COLOUR, NEVER by nearest pad. The objects may start close to the WRONG pad - ignore
that and push each to its colour-matched pad, even if it means pushing it AWAY from a nearer pad:
  - The BLUE cube  -> the GREEN pad  (zone_a). ALWAYS.
  - The ORANGE cube -> the YELLOW pad (zone_b). ALWAYS.
In observe() output: disc_m is the blue cube, cube_m is the orange cube, zone_a_m is the green
pad, zone_b_m is the yellow pad. So: push disc toward zone_a, push cube toward zone_b.
Do NOT use a "nearest pad" heuristic - that is the #1 way this task fails.

All object and target positions come ONLY from the top-down RGB camera (with ~1 mm noise).
Initial object positions vary every episode - always read them via observe().

KEY PHYSICS FACT (read carefully):
The top-down camera sees the mat from above. After you PUSH an object, your jaw/gripper is sitting
right beside it and BLOCKS the camera view of that object. So an observe() taken immediately after a
push will almost always report the object as "not visible". This is EXPECTED, not an error.
The ONLY reliable way to see an object is to first PARK the arm far away at [0.08, -0.165, 0.12],
then call observe().

CORRECT WORK CYCLE (follow exactly, one object at a time):
1. PARK: move(pos=[0.08, -0.165, 0.12], duration_s=1.0)   <- arm clear of the mat
2. SEE:  observe()                                          <- now the object is visible
3. PLAN: read the object's (x,y) and its target pad (x,y). Compute d = normalize(target - obj).
4. APPROACH: move(pos=[obj_x - 0.030*d_x, obj_y - 0.030*d_y, 0.035], duration_s=1.5)
           move(pos=[obj_x - 0.030*d_x, obj_y - 0.030*d_y, 0.012], duration_s=1.0)   <- descend
5. PUSH: push in 20 mm steps along d, up to 3 times in a row (NO observe in between):
           move(pos=[site + 0.020*d_xy, z=0.012], duration_s=2.0)
   BUT - FINE APPROACH (avoid overshoot, the #1 way the orange cube fails): when the object is
   within 30 mm of its target, switch to SMALL 8 mm pushes. A big 20 mm push near the target will
   overshoot and slide the cube off the pad. Near the pad, creep in 8 mm steps.
6. Go back to step 1 (PARK) to see where the object ended up.

STRICT STOP (non-negotiable, prevents overshoot):
- After EACH parked observe(), if the object is within 14 mm of its target pad, STOP immediately -
  do NOT push it again, do NOT re-approach. Pushing an object that is already on/near its pad is
  exactly how it gets slid off (this is why the orange cube fails). The moment it is within 14 mm,
  that object is DONE. Move to the other object or call finish.
Each full cycle (steps 1-5) is ~8 turns and moves the object ~50-60 mm. A 90-160 mm object needs
only 2-3 cycles. Do NOT observe() between the 3 pushes in step 5 - the jaw will occlude the object.

HARD GATES:
- Phase 1: BLUE cube to Zone A first. Phase 2: ORANGE cube to Zone B. Never interleave.
- The moment a parked observe() shows the blue cube within 14 mm of Zone A, STOP Phase 1 and start
  Phase 2 immediately (14 mm is safely inside the 25 mm success threshold - do not over-polish).
- The moment a parked observe() shows the orange cube within 14 mm of Zone B, STOP and finish
  (14 mm is inside the 20 mm success threshold - the orange pad is tighter, so keep it close).
- If after 3 full cycles an object is still >14 mm from its target, abandon it and move to the other
  object. Never let one object eat the whole budget.

MECHANICS:
- Mat surface z=0.0045 m; both cubes 12 mm tall (top z=0.0165). Push at site z=0.012 m so the flat
  jaw tongue presses squarely against the cube's 12 mm back face.
- Call grasp(opening=0.0) ONCE at the very start; keep the jaw closed for all pushing.
- If after a cycle the object did not move (or moved the wrong way), it may be wedged on the jaw
  edge: in the next cycle re-approach with d rotated by ~8 deg.
- Budget: at most 70 turns. You should finish both objects well within ~45 turns.
"""


def build_tools():
    return SORT_TOOL_SCHEMAS


def compact_state(env, perceiver, snap_path):
    env.render("cam_top", snap_path, width=960, height=720)
    with Image.open(snap_path) as im:
        est = perceiver.perceive(np.asarray(im.convert("RGB")))
    eef = env.observe()["eef_position_m"]
    if not est.get("valid"):
        return {"eef_site_m": eef, "perception": "top_down_rgb", "vision_status": est.get("reason")}, est
    out = {
        "eef_site_m": eef,
        "perception": "top_down_rgb",
        "disc_m": est["disc_m"],
        "cube_m": est["cube_m"],
        "zone_a_m": est["zone_a_m"],
        "zone_b_m": est["zone_b_m"],
        "disc_dist_mm": est["disc_dist_mm"],
        "cube_dist_mm": est["cube_dist_mm"],
    }
    return out, est


def verify(env, est_final):
    """Independent MuJoCo ground-truth verification (never exposed to the LLM)."""
    o = env.observe()
    za, zb = est_final.get("zone_a_m", [0.145, -0.100]), est_final.get("zone_b_m", [0.145, -0.230])
    disc = np.asarray(o["cup_position_m"], dtype=float)
    cube = np.asarray(o.get("cube_position_m") or [9, 9, 9], dtype=float)
    d_disc = float(np.linalg.norm(disc[:2] - np.asarray(za))) * 1000.0
    d_cube = float(np.linalg.norm(cube[:2] - np.asarray(zb))) * 1000.0
    disc_ok = bool(d_disc <= 25.0 and disc[2] > 0.005 and disc[2] < 0.020)
    cube_ok = bool(d_cube <= 20.0 and cube[2] > 0.005 and cube[2] < 0.020)
    ok = bool(disc_ok and cube_ok)
    return {
        "success": ok,
        "disc_pos_m": [round(float(v), 4) for v in disc],
        "cube_pos_m": [round(float(v), 4) for v in cube],
        "disc_to_zone_a_mm": round(d_disc, 1),
        "cube_to_zone_b_mm": round(d_cube, 1),
        "disc_ok": disc_ok,
        "cube_ok": cube_ok,
        "reason": "both objects sorted onto target pads" if ok else f"off target: disc={d_disc:.1f}mm cube={d_cube:.1f}mm",
    }


def run(variant=None):
    env = SO101Env(PORT)
    llm = LLM()
    perceiver = SortPerceiver()
    snap_path = os.path.join("/tmp", f"sort_snap_{os.getpid()}.png")
    t0 = time.time()

    reset_resp = env.reset(variant=variant)
    ep_dir = reset_resp["dir"]
    ep_id = reset_resp["episode"]
    env.move_joints(READY, duration_s=3.0)
    env.release(duration_s=1.5)

    st0, est0 = compact_state(env, perceiver, snap_path)
    print(f"[setup] {ep_id} dir={ep_dir} vision_init={st0}", flush=True)
    messages = [
        {"role": "system", "content": SYSTEM_TEMPLATE},
        {"role": "user", "content": f"Begin sorting. Current top-down vision: {json.dumps(st0)}"},
    ]
    disp = make_dispatcher(env)
    trace = []
    finish_claim = None

    for turn in range(MAX_TURNS):
        if time.time() - t0 > WALL_BUDGET_S:
            print("[loop] wall budget exceeded", flush=True)
            break
        try:
            resp = llm.chat(messages, tools=SORT_TOOL_SCHEMAS, tool_choice="auto")
        except Exception as e:
            print(f"[llm] error: {e}", flush=True)
            break
        content = resp.get("content") or ""
        tcs = resp.get("tool_calls") or []
        if not tcs:
            messages.append({"role": "assistant", "content": content or "continue"})
            if turn % 2 == 1:
                messages.append({"role": "user", "content": "You must act. Emit exactly one tool call now (or finish() when both objects are on their pads)."})
            continue
        call = tcs[0]
        name, args = call["name"], call.get("args", {})
        print(f"[turn {turn}] -> {name} {json.dumps(args)}", flush=True)
        result = disp(name, args)
        if name == "observe":
            fb, _ = compact_state(env, perceiver, snap_path)
        elif name == "finish":
            finish_claim = result.get("status")
            fb = {"status": finish_claim, "terminal": True}
        else:
            fb = {"ok": True, "hint": "observe() to see the effect"} if "error" not in result else {"error": result["error"]}
        trace.append({"turn": turn, "tool": name, "args": args, "result": fb, "llm_text": content})
        messages.append({"role": "assistant", "content": content or None,
                         "tool_calls": [{"id": call.get("id", f"call_{turn}"), "type": "function",
                                         "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{turn}"), "name": name, "content": json.dumps(fb)})
        if name == "finish":
            print(f"[loop] LLM requested finish({finish_claim})", flush=True)
            break

    # Settle and capture final vision + GT verdict
    time.sleep(1.0)
    st_fin, est_fin = compact_state(env, perceiver, snap_path)
    verdict = verify(env, est0)
    perceiver.annotate(np.asarray(Image.open(snap_path).convert("RGB")), est_fin,
                       os.path.join(ep_dir, "vision_annotated_final.png"))
    fin = env.finish()
    result_doc = {
        "task": "dual_object_sorting",
        "perception_source": "top_down_rgb",
        "variant": variant or {"name": "baseline"},
        "episode": ep_id,
        "turns": len(trace),
        "llm_finish_claim": finish_claim,
        "verification": verdict,
        "final_vision": st_fin,
        "agent_trace": trace,
        "video": fin.get("video"),
    }
    with open(os.path.join(ep_dir, "agent_result.json"), "w") as f:
        json.dump(result_doc, f, indent=2, ensure_ascii=False)
    v = verdict
    print(f"[verify] success={v['success']} disc_to_a={v['disc_to_zone_a_mm']}mm cube_to_b={v['cube_to_zone_b_mm']}mm claim={finish_claim}", flush=True)
    print(f"[done] saved {ep_dir}/agent_result.json", flush=True)
    return result_doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None)
    cli = ap.parse_args()
    v = json.loads(cli.variant) if cli.variant else None
    doc = run(v)
    raise SystemExit(0 if doc["verification"]["success"] else 2)

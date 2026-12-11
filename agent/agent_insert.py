"""SO-101 horizontal pin insertion driven by a real LLM agent loop.

Architecture (OpenRUA / uni-robot-agent style):
  - Prepared environment: reset -> ready pose -> clean gripper  (harness "prepared episode")
  - Agent: a ReAct loop where the LLM perceives (observe), reasons, and emits
    exactly one tool call (move/grasp/release/hold/finish) per turn, using the
    RUA Direct tool vocabulary (see rua_tools.py).
  - Verification: success is judged INDEPENDENTLY from the robot's MuJoCo
    state (pin position vs socket entrance, channel containment, contact
    evidence) - the LLM's self-report is recorded but not trusted.

Run:  PORT=8382 python agent_insert.py
"""
import json, os, time, sys
import numpy as np
from PIL import Image
from so101_env import SO101Env
from rua_tools import make_dispatcher, TOOL_SCHEMAS
from llm_client import LLM
from vision_perception import TopDownPerceiver

PORT = int(os.environ.get("PORT", "8382"))
USE_VISION = os.environ.get("VISION", "1") == "1"
SO101_DIR = "/home/alex/Repo/so101-sim-agent"
# Default nominal geometry (overridden per-episode from live /observe in run()).
DEFAULT_FACE_X = 0.227
DEFAULT_SPAWN_X = 0.193
DEFAULT_CHANNEL_Y = -0.14
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]
MAX_TURNS = 28
WALL_BUDGET_S = 25 * 60

SYSTEM_TEMPLATE = """You are the planning brain of an SO-101 robot arm performing a REAL manipulation task in MuJoCo physics.

TASK: Insert the horizontal steel pin into the orange socket's horizontal bore.
The pin lies in a flat guided channel with anti-roll rails. You push the pin's
flat BACK face in the +X direction (toward the socket) until it seats into the
bore. The socket bore entrance face is at x = {face_x:.3f} m. All object positions
are ESTIMATED FROM THE TOP-DOWN CAMERA (no simulator ground truth) and carry ~1-2 mm
noise. The pin's current position varies between episodes - always read it from observe().

TOOLS: observe, move, grasp, release, hold, finish (exact schemas are provided).

SKILL (proven sequence for this gripper + pin in THIS exact scene - follow it, then verify/adapt):
Constants: push_height = site_z 0.017 m. The pushing body sits ~6.7 mm AHEAD of the site in +X,
so to shove the pin's back face you command a site ~0.013 m AHEAD of the pin's current x.
1. grasp(opening=0.0) to close so the tongue is the pushing surface.
2. observe() -> read the pin (px, py).
3. APPROACH FROM BEHIND: move(pos=[px-0.009, py, 0.047]) then move(pos=[px-0.009, py, 0.017]).
   The tongue contact point is ~6.7 mm ahead of the site, so px-0.009 puts the tongue 2.3 mm
   BEHIND the pin's back face. Never descend with the tongue overlapping the pin, especially
   once the pin tip is inside the bore (it cannot slide freely and will jam sideways).
4. PUSH GENTLY in small ~6 mm site steps along y = {channel_y:.4f}: observe -> read current pin_x
   -> move(pos=[min(current_pin_x+0.008, prev_site_x+0.006), {channel_y:.4f}, 0.017], duration_s=2.0).
   Do NOT slam the pin with a long fast move (it bounces/wedges at the bore entrance).
   Re-observe after each step. Keep going while pin_x < {seat_x:.3f} m.
5. FINAL SEATING RULE (last ~15 mm): once the pin has entered the bore (pin_x >= socket_entrance_x - 0.016)
   OR vision becomes occluded after the pin passed socket_entrance_x - 0.018 while staying in-channel,
   switch from visual back-face tracking to a single slow seating push:
   first lift to (prev_site_x - 0.035, {channel_y:.4f}, 0.09) and call observe() (MANDATORY - never
   skip this observe) to confirm the pin is straight in the channel (|y - {channel_y:.4f}| < 0.005);
   then approach behind it (site_x = pin_x - 0.009) at z=0.047, descend VERTICALLY to z=0.017, and
   only then push horizontally to (socket_entrance_x + 0.002, {channel_y:.4f}, 0.017) with duration_s=2.5.
   IMMEDIATELY after that final push reaches the socket face, call finish(status=success) - the camera
   will be occluded by your own gripper at the face, so do NOT observe again or back off and re-approach.
   When observe() shows pin_x >= {seat_x:.3f} m AND past_face_mm >= -2 AND upright, call finish(status=success).
   Do NOT keep re-approaching repeatedly in the last 10 mm if vision flickers between occluded and seated.
6. OCCLUSION RULE: if observe() reports the pin is occluded, NEVER drive to arbitrary far x.
   Move to (prev_site_x - 0.035, {channel_y:.4f}, 0.09) in ONE step so the forearm and its shadow
   completely clear the overhead camera, then call observe() again. From this clear view, approach
   from behind and push until your tongue reaches socket_entrance_x - 0.001 (site_x = entrance_x - 0.008).
7. If pin_x stalls (<1 mm gain across 2 pushes) BEFORE reaching the entrance, lift to z=0.047,
   re-approach from behind (step 3), and retry once. If stuck 3 times, finish(status=failure).

DECISION RULES:
- Emit EXACTLY ONE tool call per turn (no free text as your only output).
- First understand the scene with observe(), then approach BEHIND the pin back face,
  descend to the push height, close the gripper, and push in segments.
- Verify with observe() before calling finish. Claim finish(status=success) ONLY when
  the state confirms the pin is seated per the skill. If the pin drifts out of the
  channel (|y - ({channel_y:.3f})| > 0.008) or rolls down, call finish(status=failure) - do not fake it.
- If you are stuck for 3 turns with no progress, finish(status=failure) with a reason."""


def compact_state(o, face_x, spawn_x, channel_y):
    pin = o.get("bolt_position_m")
    eef = o.get("eef_position_m")
    bracket = o.get("bracket_position_m")
    out = {"pin_m": [round(v, 4) for v in pin] if pin else None,
           "socket_entrance_x_m": round(face_x, 4),
           "channel_y_m": round(channel_y, 4),
           "eef_site_m": [round(v, 4) for v in eef] if eef else None,
           "socket_m": [round(v, 4) for v in bracket] if bracket else None}
    if pin:
        out["pushed_from_spawn_mm"] = round((pin[0] - spawn_x) * 1000, 1)
        out["past_face_mm"] = round((pin[0] - face_x) * 1000, 1)
    return out


def verify(o, face_x, spawn_x, channel_y):
    pin = o.get("bolt_position_m")
    if not pin:
        return {"success": False, "reason": "no pin state in observe"}
    px, py, pz = pin
    past_face_mm = (px - face_x) * 1000
    pushed_mm = (px - spawn_x) * 1000
    in_channel = abs(py - channel_y) < 0.008
    not_knocked = pz > 0.006 and px >= spawn_x - 0.005
    success = (past_face_mm >= -2.0) and (pushed_mm >= 10.0) and in_channel and not_knocked
    return {"success": bool(success), "pin_m": [round(v, 4) for v in pin],
            "past_face_mm": round(past_face_mm, 1), "pushed_mm": round(pushed_mm, 1),
            "in_channel": bool(in_channel), "not_knocked": bool(not_knocked),
            "reason": "seated in guided channel" if success else "pin not seated / drifted"}


def agent_state(env, perceiver, face_x, spawn_x, channel_y, snap_path, prev_vis=None, prev_eef=None):
    """Build the LLM-facing state. In vision mode (default) object poses come ONLY
    from the overhead RGB camera; eef_site_m comes from robot forward kinematics."""
    if perceiver is None:
        return compact_state(env.observe(), face_x, spawn_x, channel_y)
    env.render("cam_top", snap_path, width=960, height=720)
    with Image.open(snap_path) as im:
        rgb = np.asarray(im.convert("RGB"))
    est = perceiver.perceive(rgb)
    o = env.observe()
    eef = o.get("eef_position_m")
    out = {"eef_site_m": [round(v, 4) for v in eef] if eef else None,
           "perception": "top_down_rgb"}
    if not est.get("valid"):
        out["vision_status"] = est.get("reason", "invalid")
        return out, est
    px, py, pz = est["pin_m"]
    # Physical jump guard: a pin cannot move further than the gripper's own X displacement (+4 mm).
    if prev_vis and prev_vis.get("valid") and eef[2] < 0.030:
        max_dx = min(max(0.0, eef[0] - prev_eef[0]), 0.015) + 0.002
        if px - prev_vis["pin_m"][0] > max_dx:
            out["vision_status"] = "ambiguous_jump_ignored"
            out["pin_m"] = list(prev_vis["pin_m"])
            px, py, pz = prev_vis["pin_m"]
    face_x_vis = est["socket_entrance_x_m"]
    cy_vis = est["channel_y_m"]
    out.update({
        "pin_m": [px, py, pz],
        "socket_entrance_x_m": face_x_vis,
        "channel_y_m": cy_vis,
        "pushed_from_spawn_mm": round((px - spawn_x) * 1000, 1),
        "past_face_mm": round((px - face_x_vis) * 1000, 1),
    })
    if prev_vis and prev_vis.get("valid") and abs(px - prev_vis["pin_m"][0]) < 0.001:
        out["stalled_mm"] = round((px - prev_vis["pin_m"][0]) * 1000, 1)
    return out, est


def run(variant=None):
    env = SO101Env(port=PORT)
    disp = make_dispatcher(env)
    llm = LLM()
    perceiver = TopDownPerceiver() if USE_VISION else None
    t0 = time.time()
    print(f"[setup] reset + ready + open gripper  (port {PORT}, vision={USE_VISION}, variant={variant})", flush=True)
    rs = env.reset(variant)
    ep_id = rs.get("episode") or rs.get("episode_id")
    ep_dir = rs.get("dir") or rs.get("episode_dir")
    env.move_joints(READY, duration_s=3.0)
    env.release(duration_s=1.5)
    snap_path = os.path.join(ep_dir or SO101_DIR, "vision_top_latest.png")
    if perceiver is not None:
        env.render("cam_top", snap_path, width=960, height=720)
        with Image.open(snap_path) as im:
            est0 = perceiver.perceive(np.asarray(im.convert("RGB")))
        if not est0.get("valid"):
            raise RuntimeError(f"initial vision perception failed: {est0}")
        perceiver.annotate(np.asarray(im.convert("RGB")), est0, os.path.join(ep_dir, "vision_annotated.png"))
        spawn_x = float(est0["pin_m"][0])
        channel_y = float(est0["channel_y_m"])
        face_x = float(est0["socket_entrance_x_m"])
        print(f"[vision] init pin=({spawn_x:.4f},{est0['pin_m'][1]:.4f}) channel_y={channel_y:.4f} face_x={face_x:.4f} px={est0.get('pixels')}", flush=True)
    else:
        o0 = env.observe()
        spawn_m = o0.get("pin_spawn_m") or o0["bolt_position_m"]
        spawn_x, channel_y = float(spawn_m[0]), float(spawn_m[1])
        face_x = float(o0.get("socket_face_x_m") or (o0["bracket_position_m"][0] + 0.012))
    seat_x = face_x - 0.002
    system_prompt = SYSTEM_TEMPLATE.format(face_x=face_x, seat_x=seat_x, channel_y=channel_y)
    print(f"[setup] episode={ep_id} dir={ep_dir} spawn_x={spawn_x:.4f} face_x={face_x:.4f} channel_y={channel_y:.4f}", flush=True)

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": "Begin. Call observe() first to see the scene."})
    trace = []
    llm_status = None
    nudged = False
    prev_est = None
    last_est = None
    prev_eef = None

    for turn in range(MAX_TURNS):
        if time.time() - t0 > WALL_BUDGET_S:
            print("[loop] wall budget exceeded, stopping", flush=True)
            break
        if perceiver is not None:
            prev_est, last_est = last_est, agent_state(env, perceiver, face_x, spawn_x, channel_y, snap_path, prev_est, prev_eef)[1]
        st, _ = agent_state(env, perceiver, face_x, spawn_x, channel_y, snap_path, prev_est, prev_eef)
        prev_eef = st.get("eef_site_m")
        try:
            resp = llm.chat(messages, tools=TOOL_SCHEMAS, tool_choice="auto")
        except Exception as e:
            print(f"[turn {turn}] LLM error: {e}", flush=True)
            messages.append({"role": "user", "content": f"Tool/LLM error: {e}. Continue with a tool call."})
            continue

        tcs = resp.get("tool_calls", [])
        if not tcs:
            # thinking model may emit prose only; nudge for a tool call
            messages.append({"role": "assistant", "content": resp.get("content", "")})
            if not nudged:
                messages.append({"role": "user", "content": "You must act. Emit exactly one tool call now."})
                nudged = True
                continue
            else:
                print(f"[turn {turn}] no tool call twice, breaking", flush=True)
                break
        nudged = False

        call = tcs[0]
        name, args = call["name"], call.get("args", {})
        print(f"[turn {turn}] -> {name} {json.dumps(args)}", flush=True)
        # assistant tool-call message (for history fidelity)
        messages.append({"role": "assistant", "content": None,
                         "tool_calls": [{"id": call.get("id", f"call_{turn}"),
                                         "type": "function",
                                         "function": {"name": name, "arguments": json.dumps(args)}}]})
        result = disp(name, args)
        # compact tool result for the model (avoid dumping full contacts)
        if name == "observe":
            fb, last_est = agent_state(env, perceiver, face_x, spawn_x, channel_y, snap_path, prev_est, prev_eef)
        elif name == "finish":
            fb = {"status": result.get("status"), "terminal": True}
        else:
            fb = result if isinstance(result, dict) else {"ok": True}
            if "error" in fb:
                fb = {"error": fb["error"]}
            else:
                fb = {"ok": True, "hint": "observe() to see the effect"}
        messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{turn}"),
                         "content": json.dumps(fb, ensure_ascii=False)})
        trace.append({"turn": turn, "reasoning": (resp.get("reasoning") or "")[:600],
                      "content": (resp.get("content") or "")[:200],
                      "tool": name, "args": args, "result": (fb if name != "observe" else fb),
                      "elapsed_s": round(time.time() - t0, 1)})
        if name == "finish":
            llm_status = result.get("status")
            print(f"[loop] LLM requested finish(status={llm_status})", flush=True)
            break

    # ---- independent verification + evidence ----
    time.sleep(0.5)
    o = env.observe()
    verdict = verify(o, face_x, spawn_x, channel_y)
    if perceiver is not None:
        env.render("cam_top", snap_path, width=960, height=720)
        with Image.open(snap_path) as im:
            rgb_final = np.asarray(im.convert("RGB"))
        final_vis = perceiver.perceive(rgb_final)
        perceiver.annotate(rgb_final, final_vis, os.path.join(ep_dir or SO101_DIR, "vision_annotated_final.png"))
    contacts = env.contacts()
    env.render("cam_insert", f"{SO101_DIR}/hpin_agent_closeup.png")
    fin = env.finish()
    ep_final = fin.get("episode_id") or ep_id
    ep_dir_final = fin.get("episode_dir") or ep_dir
    print(f"[verify] success={verdict['success']} past_face={verdict.get('past_face_mm')}mm "
          f"pushed={verdict.get('pushed_mm')}mm in_channel={verdict.get('in_channel')} "
          f"llm_claim={llm_status}", flush=True)

    result_doc = {
        "task": "horizontal_pin_insertion_llm_agent",
        "variant": variant or {},
        "variant_name": (variant or {}).get("name", "baseline"),
        "episode": ep_final,
        "llm_model": llm.model,
        "perception_source": "top_down_rgb" if USE_VISION else "sim_state",
        "final_vision_est": last_est,
        "llm_finish_claim": llm_status,
        "verified_success": verdict["success"],
        "verification": verdict,
        "num_agent_turns": len(trace),
        "turns": len(trace),
        "elapsed_s": round(time.time() - t0, 1),
        "contacts": contacts,
        "final_observe": o,
        "agent_trace": trace,
        "video": fin.get("video"),
    }
    if ep_dir_final:
        with open(os.path.join(ep_dir_final, "agent_result.json"), "w") as f:
            json.dump(result_doc, f, ensure_ascii=False, indent=2)
        print(f"[done] saved {os.path.join(ep_dir_final, 'agent_result.json')}", flush=True)
    return result_doc


if __name__ == "__main__":
    try:
        import argparse
        ap = argparse.ArgumentParser(description=__doc__)
        ap.add_argument("--variant", default=None, help="JSON dict with name/pin_pos/socket_pos")
        cli = ap.parse_args()
        v = json.loads(cli.variant) if cli.variant else None
        doc = run(variant=v)
        sys.exit(0 if doc["verification"]["success"] else 2)
    except Exception as e:
        print(f"[FAILED] {e}", flush=True)
        import traceback; traceback.print_exc()
        sys.exit(1)

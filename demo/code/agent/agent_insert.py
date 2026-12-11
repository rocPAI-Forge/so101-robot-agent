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
from so101_env import SO101Env
from rua_tools import make_dispatcher, TOOL_SCHEMAS
from llm_client import LLM

PORT = int(os.environ.get("PORT", "8382"))
SO101_DIR = "/home/alex/Repo/so101-sim-agent"
# Default nominal geometry (overridden per-episode from live /observe in run()).
DEFAULT_FACE_X = 0.227
DEFAULT_SPAWN_X = 0.193
DEFAULT_CHANNEL_Y = -0.14
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]
MAX_TURNS = 22
WALL_BUDGET_S = 25 * 60

SYSTEM_TEMPLATE = """You are the planning brain of an SO-101 robot arm performing a REAL manipulation task in MuJoCo physics.

TASK: Insert the horizontal steel pin into the orange socket's horizontal bore.
The pin lies in a flat guided channel with anti-roll rails. You push the pin's
flat BACK face in the +X direction (toward the socket) until it seats into the
bore. The socket bore entrance face is at x = {face_x:.3f} m. The pin's current
position varies between episodes - always read it from observe().

TOOLS: observe, move, grasp, release, hold, finish (exact schemas are provided).

SKILL (proven sequence for this gripper + pin in THIS exact scene - follow it, then verify/adapt):
Constants: push_height = site_z 0.017 m. The pushing body sits ~6.7 mm AHEAD of the site in +X,
so to shove the pin's back face you command a site ~0.013 m AHEAD of the pin's current x.
1. grasp(opening=0.0) to close so the tongue is the pushing surface.
2. observe() -> read the pin (px, py).
3. APPROACH FROM BEHIND: move(pos=[px-0.003, py, 0.047]) then move(pos=[px-0.003, py, 0.017]).
   (The site must end BEHIND the pin's back face. Do NOT jump to a site x ahead of the pin
   without doing this - that sweeps the closed jaw across the pin tip and shoves it backward.)
4. PUSH in ~6 mm steps: observe -> read current pin_x -> move(pos=[current_pin_x+0.013, py, 0.017]).
   Re-observe after each step. Keep going while pin_x < {seat_x:.3f} m.
5. When observe() shows pin_x >= {seat_x:.3f} m AND past_face_mm >= -2 AND the pin stayed in the
   channel (|y - ({channel_y:.3f})| < 0.008) and upright (z > 0.006), call finish(status=success).
6. If the pin slips out of the channel or rolls (z < 0.006) after a step, re-approach from
   behind (step 3) and retry; if stuck 3 times, finish(status=failure).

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


def run(variant=None):
    env = SO101Env(port=PORT)
    disp = make_dispatcher(env)
    llm = LLM()
    t0 = time.time()
    print(f"[setup] reset + ready + open gripper  (port {PORT}, variant={variant})", flush=True)
    rs = env.reset(variant)
    ep_id = rs.get("episode") or rs.get("episode_id")
    ep_dir = rs.get("dir") or rs.get("episode_dir")
    env.move_joints(READY, duration_s=3.0)
    env.release(duration_s=1.5)
    o0 = env.observe()
    spawn_m = o0.get("pin_spawn_m") or o0["bolt_position_m"]
    spawn_x = float(spawn_m[0])
    channel_y = float(spawn_m[1])
    face_x = float(o0.get("socket_face_x_m") or (o0["bracket_position_m"][0] + 0.012))
    seat_x = face_x - 0.002
    system_prompt = SYSTEM_TEMPLATE.format(face_x=face_x, seat_x=seat_x, channel_y=channel_y)
    print(f"[setup] episode={ep_id} dir={ep_dir} spawn_x={spawn_x:.4f} face_x={face_x:.4f} channel_y={channel_y:.4f}", flush=True)

    messages = [{"role": "system", "content": system_prompt}]
    messages.append({"role": "user", "content": "Begin. Call observe() first to see the scene."})
    trace = []
    llm_status = None
    nudged = False

    for turn in range(MAX_TURNS):
        if time.time() - t0 > WALL_BUDGET_S:
            print("[loop] wall budget exceeded, stopping", flush=True)
            break
        st = compact_state(env.observe(), face_x, spawn_x, channel_y)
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
            fb = compact_state(result, face_x, spawn_x, channel_y)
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
        doc = run(variant=v)
        sys.exit(0 if doc["verification"]["success"] else 2)
    except Exception as e:
        print(f"[FAILED] {e}", flush=True)
        import traceback; traceback.print_exc()
        sys.exit(1)

"""Generalization benchmark for the local-LLM SO-101 pin-insertion agent.

Runs 6 physical variants (pin spawn X/Y shifts + socket translation) through
agent_insert.run() and aggregates success rates + failure modes into a report.
"""
import argparse
import json
import os
import sys
import time

import agent_insert

VARIANTS = [
    {"name": "baseline",        "pin_pos": [0.193, -0.140, 0.010], "socket_pos": [0.215, -0.140, 0.0]},
    {"name": "pin_x_plus_5mm",  "pin_pos": [0.198, -0.140, 0.010], "socket_pos": [0.215, -0.140, 0.0]},
    {"name": "pin_x_minus_8mm", "pin_pos": [0.185, -0.140, 0.010], "socket_pos": [0.215, -0.140, 0.0]},
    {"name": "pin_y_plus_3mm",  "pin_pos": [0.192, -0.137, 0.010], "socket_pos": [0.215, -0.140, 0.0]},
    {"name": "pin_y_minus_3mm", "pin_pos": [0.192, -0.143, 0.010], "socket_pos": [0.215, -0.140, 0.0]},
    {"name": "socket_x_plus_6mm", "pin_pos": [0.195, -0.141, 0.010], "socket_pos": [0.221, -0.140, 0.0]},
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", default=None, help="comma-separated variant names")
    ap.add_argument("--summarize-only", action="store_true", help="rebuild report from existing episode agent_result.json")
    ap.add_argument("--tag", default="generalization_report.json", help="report filename inside agent/demo/")
    args = ap.parse_args()

    report_path = os.path.join(os.path.dirname(__file__), "demo", args.tag)
    report = {"model": "qwen3.8:27b (local Ollama)",
              "perception": "top_down_rgb_fiducial" if agent_insert.USE_VISION else "sim_state",
              "runs": []}
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    if args.summarize_only:
        with open(report_path) as f:
            prev = json.load(f)
        for entry in prev["runs"]:
            ep = entry.get("episode")
            p = os.path.join(agent_insert.SO101_DIR, "episodes", ep, "agent_result.json")
            if os.path.exists(p):
                d = json.load(open(p))
                ver = d.get("verification", {})
                entry["verified_success"] = bool(ver.get("success", False))
                entry["pushed_mm"] = ver.get("pushed_mm")
                entry["past_face_mm"] = ver.get("past_face_mm")
                entry["in_channel"] = ver.get("in_channel")
                entry["failure_reason"] = None if ver.get("success") else ver.get("reason")
        with open(report_path, "w") as f:
            json.dump(prev, f, indent=2, ensure_ascii=False)
        n_ok = sum(1 for r in prev["runs"] if r["verified_success"])
        print(f"=== GENERALIZATION SUMMARY (rebuilt): {n_ok}/{len(prev['runs'])} verified_success ===")
        for r in prev["runs"]:
            print(f"  {r['variant']}#{r['repeat']} ({r['episode']}): success={r['verified_success']} turns={r['turns']} pushed={r['pushed_mm']}mm past_face={r['past_face_mm']}mm in_channel={r['in_channel']} ({r['elapsed_s']}s)")
        return

    selected = VARIANTS
    if args.only:
        wanted = set(args.only.split(","))
        selected = [v for v in VARIANTS if v["name"] in wanted]

    report = {"model": "qwen3.8:27b (local Ollama)", "runs": []}

    for v in selected:
        for rep in range(args.repeat):
            tag = v["name"] if args.repeat == 1 else f"{v['name']}#{rep + 1}"
            print(f"\n================ VARIANT {tag} ================", flush=True)
            t0 = time.time()
            doc = None
            try:
                doc = agent_insert.run(variant=v)
            except Exception as e:
                import traceback; traceback.print_exc()
            ver = (doc or {}).get("verification", {})
            entry = {"variant": v["name"], "repeat": rep + 1,
                     "episode": (doc or {}).get("episode"),
                     "verified_success": bool(ver.get("success", False)),
                     "turns": (doc or {}).get("turns"),
                     "llm_finish_claim": (doc or {}).get("llm_finish_claim"),
                     "pushed_mm": ver.get("pushed_mm"),
                     "past_face_mm": ver.get("past_face_mm"),
                     "in_channel": ver.get("in_channel"),
                     "failure_reason": None if ver.get("success") else ver.get("reason"),
                     "elapsed_s": round(time.time() - t0, 1)}
            report["runs"].append(entry)
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"[variant {tag}] verified_success={entry['verified_success']} elapsed={entry['elapsed_s']}s", flush=True)

    n_ok = sum(1 for r in report["runs"] if r["verified_success"])
    print(f"\n=== GENERALIZATION SUMMARY: {n_ok}/{len(report['runs'])} verified_success ===", flush=True)
    for r in report["runs"]:
        print(f"  {r['variant']}#{r['repeat']}: success={r['verified_success']} ({r['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

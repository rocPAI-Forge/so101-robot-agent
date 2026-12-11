"""Spatial generalization benchmark for Task 2 (dual-object sorting on an open mat).

4 spatial variants x N repeats: crossed paths, reversed Y push direction, near/far mix.
All poses come from cam_top RGB at runtime; MuJoCo GT is used only for offline verdicts.
"""
import argparse
import json
import os
import time

import agent_sort

VARIANTS = [
    {"name": "baseline",  "objects": {"cup": [0.205, -0.115, 0.0105], "cube": [0.185, -0.220, 0.0105]}},
    {"name": "swapped_y", "objects": {"cup": [0.190, -0.215, 0.0105], "cube": [0.200, -0.105, 0.0105]}},
    {"name": "near_far",  "objects": {"cup": [0.170, -0.085, 0.0105], "cube": [0.235, -0.245, 0.0105]}},
    {"name": "diagonal",  "objects": {"cup": [0.230, -0.240, 0.0105], "cube": [0.215, -0.085, 0.0105]}},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--only", default=None)
    ap.add_argument("--tag", default="sort_report.json")
    args = ap.parse_args()

    out_path = os.path.join(os.path.dirname(__file__), "demo", args.tag)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    selected = [v for v in VARIANTS if not args.only or v["name"] in set(args.only.split(","))]
    report = {"model": "qwen3.8:27b (local Ollama)", "task": "dual_object_sorting",
              "perception": "top_down_rgb", "runs": []}

    for v in selected:
        for rep in range(args.repeat):
            tag = v["name"] if args.repeat == 1 else f"{v['name']}#{rep + 1}"
            print(f"\n================ SORT VARIANT {tag} ================", flush=True)
            t0 = time.time()
            doc = None
            try:
                doc = agent_sort.run(variant=v)
            except Exception:
                import traceback; traceback.print_exc()
            ver = (doc or {}).get("verification", {})
            entry = {"variant": v["name"], "repeat": rep + 1,
                     "episode": (doc or {}).get("episode"),
                     "verified_success": bool(ver.get("success", False)),
                     "turns": (doc or {}).get("turns"),
                     "llm_finish_claim": (doc or {}).get("llm_finish_claim"),
                     "disc_to_zone_a_mm": ver.get("disc_to_zone_a_mm"),
                     "cube_to_zone_b_mm": ver.get("cube_to_zone_b_mm"),
                     "failure_reason": None if ver.get("success") else ver.get("reason"),
                     "elapsed_s": round(time.time() - t0, 1)}
            report["runs"].append(entry)
            with open(out_path, "w") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"[sort {tag}] verified_success={entry['verified_success']} elapsed={entry['elapsed_s']}s", flush=True)

    n_ok = sum(1 for r in report["runs"] if r["verified_success"])
    print(f"\n=== SORT SUMMARY: {n_ok}/{len(report['runs'])} verified_success ===", flush=True)
    for r in report["runs"]:
        print(f"  {r['variant']}#{r['repeat']}: success={r['verified_success']} ({r['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

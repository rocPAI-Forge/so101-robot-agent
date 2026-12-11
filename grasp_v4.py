"""Pick & place v4 — geometry-derived.

Site-frame facts (mesh-verified):
  open finger:   x -0.062..-0.085, z +0.029..+0.077   (behind & above site)
  closed finger: x -0.025..-0.075, z +0.011..+0.038   (sweeps forward+down)
  pad bracket:   x -0.075..+0.028, z -0.043..+0.020   (bulk around/below site)
Grasp: marker at site-frame x=-0.035, y=0 → open finger clears 15mm behind,
closed finger covers marker fully; finger wedges marker against bracket.
Descent column clear: bracket back edge (site-0.075 = marker-0.04) behind marker.
"""
import json, math, urllib.request, urllib.error

BASE = "http://127.0.0.1:8377"

def post(path, payload=None, timeout=180):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b'{"error":"http"}')

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def move_eef(pos, dur):
    r = post("/move_eef", {"pos": pos, "duration_s": dur})
    if "error" in r: print("  IK FAIL:", r["error"]); return None
    return r

def show(tag, o):
    if o is None: print(tag, ": None"); return
    print(f"{tag}: touch={o['gripper_touching_cup']} obj={[round(v,3) for v in o['cup_position_m']]} "
          f"upright={o['cup_upright']} site_z={round(o['eef_position_m'][2],3)}")

# ---- PICK ----
post("/reset"); post("/gripper", {"opening": 1.0, "duration_s": 1.2})
o = observe()
mx, my = o["cup_position_m"][:2]
print("marker at", round(mx,4), round(my,4), "upright", o["cup_upright"])

SX, SY, SZ = mx + 0.035, my, 0.025   # 抓取位：marker 在 site 系 x=-0.035
r = move_eef([SX, SY, 0.30], 4.0); show("hover", r)
r = move_eef([SX, SY, SZ], 3.0);   show("approach", r)
r = post("/gripper", {"opening": 0.4, "duration_s": 1.5}); show("close0.4", r)
r = post("/gripper", {"opening": 0.1, "duration_s": 1.5}); show("close0.1", r)
r = post("/gripper", {"opening": 0.03, "duration_s": 1.5}); show("close0.03", r)

o = observe()
grasped = False
if o["gripper_touching_cup"]:
    r = move_eef([SX, SY, 0.15], 2.5); show("lift", r)
    grasped = r and r["cup_position_m"][2] > 0.07 and r["cup_upright"] > 0.3
    print("GRASP:", "OK" if grasped else "WEAK")

# ---- PLACE ----
if grasped:
    r = move_eef([0.20, -0.16, 0.15], 3.5); show("to_tray", r)
    r = move_eef([0.20, -0.16, 0.05], 2.0); show("lower", r)
    r = post("/gripper", {"opening": 1.0, "duration_s": 1.5}); show("release", r)
    r = move_eef([0.20, -0.16, 0.20], 2.0); show("retreat", r)
    o = observe()
    print("SUCCESS:", o["task_success"], "| obj in tray:", o["cup_in_tray"],
          "| obj at", [round(v,3) for v in o["cup_position_m"]])
    print(json.dumps(post("/episode/finish"), indent=1)[:400])
else:
    print("PICK FAILED — 需要渲染看几何")
    post("/render", {"camera": "cam_reach", "path": "/home/alex/Repo/so101-sim-agent/fail_reach.png"})
    post("/render", {"camera": "cam_main", "path": "/home/alex/Repo/so101-sim-agent/fail_main.png"})

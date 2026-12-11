"""Pick v3: geometry-informed. TCP placed at marker mid-height; open finger arcs
up-back (clear of marker); close = fingertip descends and pins marker to pad."""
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
    print(f"{tag}: touch={o['gripper_touching_cup']} cup={[round(v,3) for v in o['cup_position_m']]} "
          f"upright={o['cup_upright']} eef_z={round(o['eef_position_m'][2],3)}")

post("/reset"); post("/gripper", {"opening": 1.0, "duration_s": 1.2})
o = observe()
mx, my = o["cup_position_m"][:2]
mz_mid = 0.045  # marker 中心高度（9cm 高）
print("marker at", round(mx,4), round(my,4))

# 1) hover above, slightly in front (x+0.02) — 0.30 高于臂展边界，姿态锁定下可达
r = move_eef([mx + 0.02, my, 0.30], 4.0); show("hover", r)
# 2) descend to marker mid height
r = move_eef([mx + 0.02, my, mz_mid], 3.0); show("descend", r)
# 3) slide back so TCP sits 5mm in front of marker center
r = move_eef([mx + 0.005, my, mz_mid], 1.5); show("slide-in", r)
# 4) close slowly — fingertip arcs down and pins
r = post("/gripper", {"opening": 0.3, "duration_s": 2.0}); show("close0.3", r)
r = post("/gripper", {"opening": 0.1, "duration_s": 1.5}); show("close0.1", r)
r = post("/gripper", {"opening": 0.03, "duration_s": 1.5}); show("close0.03", r)
# 5) lift
if r["gripper_touching_cup"]:
    r = move_eef([mx + 0.005, my, 0.18], 2.5)
    ok = r["cup_position_m"][2] > 0.08
    print("LIFT:", round(r["cup_position_m"][2],3), "=> GRASPED" if ok else "=> SLIPPED")
else:
    print("NO CONTACT")

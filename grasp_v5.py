"""Pick & place v5 — wall-backstop grasp.

Marker spawns against tray west wall. Slot (verified in site frame):
  moving finger closes down at x -0.025..-0.075 (behind site)
  fixed hook tip at (+0.013, -0.039), upper body reaches +0.02 at z<site-0.013
Grasp: descend clear at marker+0.06, slide -x at slot height (site z = 0.046)
so hook enters from front and pins marker against wall; close; lift; place.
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

def move_eef(pos, dur, rpy=None):
    payload = {"pos": pos, "duration_s": dur}
    if rpy is not None:
        payload["rpy"] = rpy
        payload["orient_mode"] = "target"
    else:
        payload["orient_mode"] = "free"  # 5-DoF 臂：位置优先，姿态交给 null space
    r = post("/move_eef", payload)
    if "error" in r: print("  IK FAIL:", r["error"]); return None
    return r

def show(tag, o):
    if o is None: print(tag, ": None"); return
    print(f"{tag}: touch={o['gripper_touching_cup']} obj={[round(v,3) for v in o['cup_position_m']]} "
          f"upright={o['cup_upright']} site_z={round(o['eef_position_m'][2],3)}")

post("/reset"); post("/gripper", {"opening": 1.0, "duration_s": 1.2})
o = observe()
mx, my = o["cup_position_m"][:2]
print("marker at", round(mx,4), round(my,4), "upright", o["cup_upright"], "(应靠着西墙 x≈0.138)")

# 0) 先折到 ready 位形（零位是臂展奇异点，姿态锁定 IK 在附近不收敛）
r = post("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0], "duration_s": 3.5})
show("ready", r)

SZ = 0.046  # slot 中心对准 marker 中部
# 5-DoF 臂无法满足任意 6D 位姿：全部用自由姿态 IK（位置优先），手指 y 向 9cm 宽容差大
r = move_eef([mx + 0.05, my, 0.30], 4.0); show("hover", r)
r = move_eef([mx + 0.05, my, SZ], 3.0);   show("descend-clear", r)
r = move_eef([mx + 0.005, my, SZ], 3.0);  show("slide-in", r)
r = post("/gripper", {"opening": 0.25, "duration_s": 2.0}); show("close0.25", r)
r = post("/gripper", {"opening": 0.05, "duration_s": 2.0}); show("close0.05", r)

grasped = False
o = observe()
if o["gripper_touching_cup"]:
    r = move_eef([mx + 0.005, my, 0.15], 2.5); show("lift", r)
    grasped = r and r["cup_position_m"][2] > 0.07
    print("GRASP:", "OK" if grasped else "WEAK")

if grasped:
    r = move_eef([0.20, -0.16, 0.15], 3.5); show("to_center", r)
    r = move_eef([0.20, -0.16, 0.055], 2.0); show("lower", r)
    r = post("/gripper", {"opening": 1.0, "duration_s": 1.5}); show("release", r)
    r = move_eef([0.20, -0.16, 0.22], 2.0); show("retreat", r)
    o = observe()
    print("SUCCESS:", o["task_success"], "| obj:", [round(v,3) for v in o["cup_position_m"]])
    fin = post("/episode/finish")
    print("frames:", fin.get("frames"), "video:", fin.get("video"))
else:
    print("PICK FAILED")
    post("/render", {"camera": "cam_reach", "path": "/home/alex/Repo/so101-sim-agent/fail2_reach.png"})
    post("/render", {"camera": "cam_main", "path": "/home/alex/Repo/so101-sim-agent/fail2_main.png"})

"""Closed-loop pick v2: R_site-compensated alignment + 3mm descend steps with
contact-triggered close. Marker object (r=1.2cm h=9cm) — the canonical SO101 grasp target."""
import json
import math
import urllib.request

BASE = "http://127.0.0.1:8377"
# pinch-gap center offset in SITE frame (calibrated at rpy~0, fudge factor baked in)
OFFSET_LOCAL = (-0.033, 0.008)

def post(path, payload=None, timeout=180):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read() or b'{"error": "http %d"}' % e.code)

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def rpy_to_mat(rpy):
    r, p, y = rpy
    Rx = [[1,0,0],[0,math.cos(r),-math.sin(r)],[0,math.sin(r),math.cos(r)]]
    Ry = [[math.cos(p),0,math.sin(p)],[0,1,0],[-math.sin(p),0,math.cos(p)]]
    Rz = [[math.cos(y),-math.sin(y),0],[math.sin(y),math.cos(y),0],[0,0,1]]
    def mm(A,B): return [[sum(A[i][k]*B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return mm(Rz, mm(Ry, Rx))

def gap_center_xy(o):
    R = rpy_to_mat(o["eef_rpy_rad"])
    sx, sy = o["eef_position_m"][0], o["eef_position_m"][1]
    ox = R[0][0]*OFFSET_LOCAL[0] + R[0][1]*OFFSET_LOCAL[1]
    oy = R[1][0]*OFFSET_LOCAL[0] + R[1][1]*OFFSET_LOCAL[1]
    return sx + ox, sy + oy

def move_eef(pos, dur):
    r = post("/move_eef", {"pos": pos, "duration_s": dur})
    if "error" in r:
        print("  IK FAIL:", r["error"]); return None
    return r

def realign(o, z, err_tol=0.003):
    """Move site so gap center sits exactly on target xy at given z."""
    for it in range(5):
        cup = o["cup_position_m"][:2]
        gx, gy = gap_center_xy(o)
        ex, ey, _ = o["eef_position_m"]
        dx, dy = cup[0] - gx, cup[1] - gy
        if math.hypot(dx, dy) < err_tol:
            return o
        r = move_eef([ex + dx, ey + dy, z], 0.8)
        if r is None: return o
        o = r
    return o

print("== reset =="); post("/reset")
print("== open =="); post("/gripper", {"opening": 1.0, "duration_s": 1.2})
o = observe()
cup0 = o["cup_position_m"][:2]
print("marker at", [round(v, 4) for v in cup0], "upright", o["cup_upright"])

# hover high
gx, gy = gap_center_xy(o)
ex, ey, ez = o["eef_position_m"]
r = move_eef([ex + (cup0[0]-gx), ey + (cup0[1]-gy), 0.25], 4.0)
print("hover ok, cup:", [round(v,3) for v in r["cup_position_m"]], "upright:", r["cup_upright"])

# descend in 3mm steps, realign each step, stop on contact or disturbance
z = 0.25
contact = False
while z > 0.046:
    z -= 0.003
    o = observe()
    cup_before = o["cup_position_m"]
    o = realign(o, z)
    r = move_eef([o["eef_position_m"][0], o["eef_position_m"][1], round(z, 3)], 0.5)
    if r is None: break
    moved = math.hypot(r["cup_position_m"][0]-cup_before[0], r["cup_position_m"][1]-cup_before[1])
    if r["gripper_touching_cup"]:
        print(f"CONTACT at z={z:.3f}")
        contact = True
        break
    if moved > 0.003:
        print(f"disturb at z={z:.3f}, moved={moved:.4f}, re-realign")
        o = r
print("after descend: touching", r["gripper_touching_cup"], "cup", r["cup_position_m"], "upright", r["cup_upright"])

# final alignment at pinch height then snap close
o = realign(observe(), r["eef_position_m"][2] if r else 0.046)
for close_to, dur in ((0.1, 0.4), (0.03, 0.6)):
    r = post("/gripper", {"opening": close_to, "duration_s": dur})
    print(f"close to {close_to}: touching={r['gripper_touching_cup']} cup={[round(v,3) for v in r['cup_position_m']]} upright={r['cup_upright']}")
    if r["gripper_touching_cup"] and abs(r["cup_position_m"][2] - 0.045) < 0.02:
        break

# lift verify
o = observe()
if o["gripper_touching_cup"]:
    r = move_eef([o["eef_position_m"][0], o["eef_position_m"][1], 0.18], 2.0)
    ok = r["cup_position_m"][2] > 0.08
    print("LIFT:", "cup_z", round(r["cup_position_m"][2],3), "=> GRASPED" if ok else "=> slipped")
else:
    print("PINCH FAILED")

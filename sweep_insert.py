"""扫描 site_x 找舌尖对中点：每次 reset 后从同一高度下压，比较 bolt_z 压入量。"""
import grasp_a as G, time
G.BASE = "http://127.0.0.1:8380"
BX, BY = 0.28, 0.08

def press_once(sx, open_jaw=True):
    G.post("/reset"); time.sleep(0.4)
    G.move([sx, BY, 0.075], dur=1.6, mode="free")
    G.grip(1.0 if open_jaw else 0.0, 1.5)
    best = 0.024
    for z in (0.048, 0.044, 0.040, 0.036, 0.032, 0.028, 0.024, 0.020, 0.016):
        G.move([sx, BY, z], dur=0.45, mode="free")
        o = G.observe(); bz = o["bolt_position_m"][2]
        best = min(best, bz)
        if bz < 0.012:
            return best, True
    return best, False

for sx in [0.286, 0.290, 0.294, 0.298]:
    bz, ok = press_once(sx, True)
    print(f"site_x={sx:.3f} (open) -> min bolt_z={bz:.4f} inserted={(0.024-bz)*1000:.1f}mm SEATED={ok}", flush=True)

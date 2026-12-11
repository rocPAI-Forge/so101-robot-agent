"""水平插入：销钉躺在双导轨槽内，钩爪低舌位顶住销钉尾端面，分段推入插座水平孔。
成功判据：销钉尾端 x >= 插座入口面 x=0.227（16mm 销钉完全没入 28mm 深孔）。
"""
import grasp_a as G, numpy as np, time, json
G.BASE = "http://127.0.0.1:8382"
READY = [-0.07, -0.44, 1.43, -0.86, 0.0]
PUSH_Z = 0.017
FACE_X = 0.227
SPAWN_X = 0.193

def main():
    print("reset:", G.post("/reset")); time.sleep(0.5)
    G.post("/move_joints", {"targets": READY, "duration_s": 2.5}); time.sleep(2.8)
    G.grip(0.0, 1.5)
    o = G.observe(); px, py, pz = o["bolt_position_m"]
    print(f"init pin=({px:.4f},{py:.4f},{pz:.4f})")
    # 从尾端后方接近，下降到推压高度（舌头接触点在 site_x - 6.7mm 处）
    G.move([px + 0.0067 - 0.010, py, PUSH_Z + 0.03], dur=2.0)
    G.move([px + 0.0067 - 0.010, py, PUSH_Z], dur=1.2)
    done = False
    for seg in range(12):
        o = G.observe(); px, py, _ = o["bolt_position_m"]
        if px >= FACE_X - 0.002:   # 尾端距端面 <2mm 即视为齐平到位
            done = True; break
        # 每段推进 6mm，site_x = 销钉尾端 + 6.7mm（舌接触）+ 步长
        step = min(0.006, FACE_X - 0.0005 - px)
        push_x = px + 0.0067 + max(step, 0.004)
        G.move([push_x, py, PUSH_Z], dur=1.2)
        time.sleep(0.2)
        o2 = G.observe()
        print(f"  seg {seg}: push_x={push_x:.4f} -> pin_x={o2['bolt_position_m'][0]:.4f} y={o2['bolt_position_m'][1]:.4f}", flush=True)
    time.sleep(1.0)
    o = G.observe(); pf = o["bolt_position_m"]
    inserted_mm = (pf[0] - SPAWN_X) * 1000
    done = bool(pf[0] >= FACE_X - 0.002)
    print(f"final pin=({pf[0]:.4f},{pf[1]:.4f},{pf[2]:.4f}) pushed={inserted_mm:.1f}mm FULLY_INSERTED={done}")
    dc = G.post("/debug_contacts", {})
    G.post("/render", {"camera": "cam_insert", "path": "/home/alex/Repo/so101-sim-agent/hpin_final_closeup.png"})
    r = G.post("/episode/finish")
    ep = r.get("episode_id")
    if ep:
        with open(f"/home/alex/Repo/so101-sim-agent/episodes/{ep}/result.json", "w") as f:
            json.dump({"episode": ep, "pin_init": [px, py], "pin_final": pf,
                       "pushed_mm": inserted_mm, "fully_inserted": done, "contacts": dc}, f, indent=2)
    print("finish:", ep, "frames=", r.get("frames"))

if __name__ == "__main__":
    main()

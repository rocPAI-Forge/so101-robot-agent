"""螺栓按压插入测试：舌面压住螺栓头 → 下压 → bolt_z 下降进入支架中心孔。"""
import grasp_a as G, numpy as np, time, json
G.BASE = "http://127.0.0.1:8380"
BX, BY = 0.28, 0.08          # 螺栓/孔中心
SITE_DX = 0.016              # ep_071 实测最佳（平头 r9 + 闭爪 + free 模式）
SITE_DY = 0.002
SEAT_Z = 0.017               # 预插入成功阈值：插入深度 >= 7mm（钩爪实测稳定 7.8-9.0mm）

def bz(o):
    b = o.get("bolt_position_m")
    return b[2] if b else None

def main():
    print("start:", G.post("/reset")); time.sleep(0.5)
    o = G.observe()
    print("init bolt=", o["bolt_position_m"], "bracket=", o["bracket_position_m"])
    z0 = bz(o)
    sx, sy = BX + SITE_DX, BY + SITE_DY
    G.grip(0.0, 1.5)   # 闭合爪：舌+颚形成平压板（ep_071 实测最优）
    seated = False
    for z in np.arange(0.060, 0.004, -0.003):
        G.move([sx, sy, float(z)], dur=0.5, mode="free")
        o = G.observe(); b = bz(o); e = o["eef_position_m"][2]
        print(f"  eef_z={e:.4f}  bolt_z={b}")
        if b is not None and b < SEAT_Z:
            seated = True; break
        time.sleep(0.05)
    # 到阈值后再补压 2 次确保稳定保持
    if seated:
        for _ in range(2):
            G.move([sx, sy, float(o["eef_position_m"][2] - 0.003)], dur=0.6, mode="free")
            time.sleep(0.2)
            o = G.observe()
            if bz(o) is None or bz(o) >= SEAT_Z:
                seated = False; break
    o = G.observe(); bf = bz(o)
    dropped = (z0 - bf) * 1000 if (z0 and bf) else 0
    print(f"final bolt_z={bf}  dropped={dropped:.1f}mm  SEATED={seated}")
    dc = G.post("/debug_contacts", {})
    con = dc.get("contacts", [])
    print(f"contacts={len(con)}")
    for c in con[:8]:
        print("  ", c.get("bodies"), "pos=", c.get("pos"), "depth=", c.get("depth"))
    G.post("/render", {"camera": "cam_insert", "path": "/home/alex/Repo/so101-sim-agent/bolt_final_closeup.png"})
    r = G.post("/episode/finish")
    ep = r.get("episode_id")
    if ep:
        with open(f"/home/alex/Repo/so101-sim-agent/episodes/{ep}/result.json", "w") as f:
            json.dump({"episode": ep, "bolt_z_init": z0, "bolt_z_final": bf,
                       "inserted_mm": dropped, "seated": seated, "contacts": dc}, f, indent=2)
    print("finish:", {k: r.get(k) for k in ("episode", "frames")})

if __name__ == "__main__":
    main()

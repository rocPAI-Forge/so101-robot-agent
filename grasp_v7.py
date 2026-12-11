#!/usr/bin/env python3
"""v7: 腕部关节滚转90°侧向真实抓取（纯物理，无 teleport/carry/handoff）

用户方案的直接实现：SO101 第5关节(wrist_roll)旋转90°，钩爪扫掠水平化，
竖立圆柱从侧向楔入钳口通道，托盘墙作背挡，真实法向夹持。

v7.1 修复（codex 审查 REVIEW_CODEX.md）：
- C07: 入口后重新观测瓶位和姿态，滑入目标按完整 3D 计算（含瓶高）
- C06: 滑入/抬升/运输用 orient_mode="align"（位置+固定世界轴，5约束/5DOF
  精确解），通道轴方向全程锁定，不再依赖会漂移的 roll=0
- C09: 任何失败都走 finally 落盘 episode；HTTP 4xx/5xx 抛出可读错误
"""
import json, math, sys, time, urllib.request, urllib.error
import numpy as np

BASE = "http://127.0.0.1:8377"
TRAY = np.array([0.20, -0.16])
SWEEP_DIR_SITE = np.array([0.906, 0.421, 0.0])   # site 系扫掠压入方向
GRIP_OFF_SITE = np.array([0.012, 0.008, -0.003])  # 瓶心相对 site
ENTRY_OFF_SITE = 0.089                            # 入口距钳位沿通道轴的距离

def post(path, payload=None):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:  # C09: 4xx/5xx 携带服务器错误体
        body = e.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{path} -> HTTP {e.code}: {body}")

def observe():
    with urllib.request.urlopen(BASE + "/observe", timeout=30) as r:
        return json.loads(r.read())

def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)   # 不再 sys.exit：让 finally 落盘 episode

def post_checked(path, payload=None):
    r = post(path, payload)
    require("error" not in r, f"{path} -> {r.get('error')}")
    return r

def move(pos, dur=4.0, mode="free", roll=None, rpy=None, axis=None):
    # align 长移动拆段：5-DOF 保轴平移的精确解包络约 3-4cm，
    # 更长距离分段执行；align 不可解的段由下方 fallback 退化为 roll=0 (C06 工程化)
    if mode == "align" and axis is not None:
        tgt = np.asarray(pos, dtype=float)
        o = observe()
        cur = np.array(o["eef_position_m"])
        total_d = float(np.linalg.norm(tgt - cur))
        if total_d > 0.03:
            n_seg = int(math.ceil(total_d / 0.03))
            r = None
            for i in range(1, n_seg + 1):
                wp = cur + (tgt - cur) * i / n_seg
                r = move(wp, dur=dur / n_seg, mode="align", axis=axis)  # 全程锚定原始轴
            return r
    payload = {"pos": list(map(float, pos)), "duration_s": dur, "orient_mode": mode}
    if roll is not None:
        payload["roll"] = roll
    if rpy is not None:
        payload["rpy"] = list(rpy)
    if axis is not None:
        payload["axis"] = list(map(float, axis))
    try:
        r = post_checked("/move_eef", payload)
    except RuntimeError:
        if mode == "align":   # align (5约束) 不可解时退化为 roll=0 (4约束)
            payload["orient_mode"] = "roll"
            payload["roll"] = 0.0
            del payload["axis"]
            r = post_checked("/move_eef", payload)
        else:
            raise
    time.sleep(0.2)
    return r

def grip(opening, dur=4.0):
    post_checked("/gripper", {"opening": opening, "duration_s": dur})
    time.sleep(0.2)

def site_rot():
    r, p, y = observe()["eef_rpy_rad"]
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    Ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def main():
    print("[1/9] reset + ready + 开爪", flush=True)
    post_checked("/reset")
    time.sleep(0.5)
    post_checked("/move_joints", {"targets": [-0.07, -0.44, 1.43, -0.86, 0.0],
                                  "duration_s": 3.0})
    time.sleep(3.2)
    grip(1.0, 2.0)

    try:
        print("[2/9] 搜索悬停位（使滚转后压入方向指向背挡墙）", flush=True)
        bottle = np.array(observe()["cup_position_m"])
        req = bottle[:2] - TRAY
        req = req / (np.linalg.norm(req) + 1e-09)          # 墙方向（托盘心→瓶）
        best = None
        for hx, hy, hz in [(0.28, -0.17, 0.17), (0.26, -0.10, 0.15), (0.20, -0.05, 0.15),
                           (0.14, -0.10, 0.15), (0.12, -0.17, 0.15), (0.26, -0.24, 0.15),
                           (0.20, -0.27, 0.15), (0.14, -0.24, 0.15)]:
            move([hx, hy, hz], dur=4.0)
            R0 = site_rot()
            xh = R0[:, 0]
            xh_h = xh[:2] / (np.linalg.norm(xh[:2]) + 1e-09)
            into = float(xh_h @ req)
            score = -abs(xh[2]) + into
            print(f"      hover({hx:.2f},{hy:.2f},{hz:.2f}) x̂={np.round(xh,3)} into_wall={into:+.3f} score={score:.3f}", flush=True)
            if best is None or score > best[0]:
                best = (score, hx, hy, hz, into, abs(xh[2]))
        require(best is not None and best[0] > 0.35, f"无合格悬停位: best={best}")
        _, hx, hy, hz, into, tilt = best
        print(f"      -> 选定 ({hx},{hy},{hz}) into_wall={into:+.3f} tilt={tilt:.3f}", flush=True)
        move([hx, hy, hz], dur=2.0)

        print("[3/9] 腕部关节滚转 ±90°（用户方案：腕转→张合方向水平）", flush=True)
        obs = observe()
        j = obs["joints_rad"]
        best_theta, best_score = None, -1e9
        for sgn in (1.0, -1.0):
            th = j[4] + sgn * math.pi / 2
            if not (-2.9 < th < 2.9):
                continue
            post_checked("/move_joints", {"targets": [j[0], j[1], j[2], j[3], th],
                                          "duration_s": 3.0})
            time.sleep(3.2)
            R = site_rot()
            press = R @ SWEEP_DIR_SITE
            hp = press[:2] / (np.linalg.norm(press[:2]) + 1e-9)
            align = float(hp @ req)
            up = float(press[2])
            score = align + 0.3 * up - 1.0 * max(0.0, -up - 0.1)   # 压下配置实测刮瓶南推，罚分
            print(f"      try θ={sgn*90:+.0f}°: press_h={np.round(hp,3)} align={align:.3f} up={press[2]:+.3f}", flush=True)
            if score > best_score:
                best_score, best_theta = score, sgn
            post_checked("/move_joints", {"targets": [j[0], j[1], j[2], j[3], j[4]],
                                          "duration_s": 2.0})
            time.sleep(2.2)
        require(best_theta is not None and best_score > 0.8,
                f"滚转后无合格压入方向: best_score={best_score}")
        post_checked("/move_joints", {"targets": [j[0], j[1], j[2], j[3], j[4] + best_theta * math.pi / 2],
                                      "duration_s": 3.0})
        time.sleep(3.2)

        R = site_rot()
        xhat = R[:, 0].copy()          # 世界系通道轴：后续 align 模式锁定它
        press = R @ SWEEP_DIR_SITE
        h = press[:2] / (np.linalg.norm(press[:2]) + 1e-9)
        align = float(h @ req)
        print(f"      press_w={np.round(press,3)} h={np.round(h,3)} wall_align={align:.3f}", flush=True)

        print("[4/9] 沿通道轴入口点", flush=True)
        bottle = np.array(observe()["cup_position_m"])   # 滚转试探可能已扰动瓶位，重读
        entry3 = bottle - R @ np.array([ENTRY_OFF_SITE + GRIP_OFF_SITE[0],
                                        GRIP_OFF_SITE[1], GRIP_OFF_SITE[2]])
        move(entry3, dur=5.0)

        print("[5/9] 单次慢速滑入钳位（入口后重对正，完整3D）", flush=True)
        bottle = np.array(observe()["cup_position_m"])   # C07: 重读瓶位（走位刮碰会移动它）
        R = site_rot()                                    # 入口 move 后姿态可能微调，重读
        site3 = bottle - R @ GRIP_OFF_SITE                # 全 3D：x,y 钳位 + z 过瓶心
        move(site3, dur=6.0, mode="align", axis=xhat)
        r = observe()
        print(f"      bottle={r['cup_position_m']} touching={r['gripper_touching_cup']}", flush=True)

        print("[6/9] 合爪（扫掠 → 刃面嵌入瓶西缘 → 墙反作用失速 = 真实夹持）", flush=True)
        grip(0.0, 5.0)
        r = observe()
        print(f"      touching={r['gripper_touching_cup']} opening={r['gripper_opening']}", flush=True)

        print("[7/9] 抬升验证真实夹持", flush=True)
        z0 = r["cup_position_m"][2]
        move([site3[0], site3[1], 0.16], dur=5.0, mode="align", axis=xhat)
        r = observe()
        z1 = r["cup_position_m"][2]
        print(f"      bottle z: {z0:.3f} -> {z1:.3f}  touching={r['gripper_touching_cup']}", flush=True)
        require(z1 > z0 + 0.03 and r["gripper_touching_cup"],
                f"夹持失败：瓶未随臂升起 (dz={z1-z0:.3f})")

        print("[8/9] 运输 + 释放", flush=True)
        move([0.20, -0.16, 0.16], dur=5.0, mode="align", axis=xhat)
        move([0.20, -0.16, 0.085], dur=4.0, mode="align", axis=xhat)
        grip(1.0, 2.5)
        move([0.20, -0.16, 0.16], dur=3.0, mode="free")

        print("[9/9] 结算", flush=True)
        r = observe()
        print(f"      final: bottle={r['cup_position_m']} upright={r['cup_upright']} "
              f"success={r.get('task_success')} state={r.get('task_state')}", flush=True)
    finally:
        fin = post_checked("/episode/finish", {})   # C09: 失败也落盘
        print(f"      episode={fin.get('episode_id')} dir={fin.get('episode_dir')} "
              f"frames={fin.get('frames')} video={fin.get('video')} closed={fin.get('closed')}", flush=True)

if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        print(f"[FAILED] {e}", flush=True)
        sys.exit(1)

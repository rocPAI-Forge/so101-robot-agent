"""构建水平插入场景 task_scene_hinsert.xml：
- hsocket（底座+双导轨+水平孔块）coacd 凸分解保留水平真孔，静态固定
- hpin 自由刚体躺在导轨槽内（body 名沿用 bolt，复用 /observe 与 cam_insert）
- cup/tray 挪远避开工作区（保留实体以兼容 server 观测接口）
"""
import re
import coacd, trimesh, numpy as np

ROOT = "/home/alex/Repo/so101-sim-agent"
MESHDIR = f"{ROOT}/scene/so101/assets"
SOCKET_POS = "0.215 -0.14 0.0"    # 插座入口面 local x=+12mm -> world x=0.227
PIN_POS = "0.193 -0.14 0.010"     # 销钉尾端 x=0.193，前端 x=0.209（槽底 z=3mm + 半径7mm）

m = trimesh.load(f"{MESHDIR}/hsocket.stl")
cm = coacd.Mesh(np.asarray(m.vertices), np.asarray(m.faces))
parts = coacd.run_coacd(cm, threshold=0.05)
n = len(parts)
print("hsocket convex parts:", n)

asset_lines, geom_lines = [], []
for i, (v, f) in enumerate(parts):
    pm = trimesh.Trimesh(vertices=v, faces=f)
    fn = f"hsocket_p{i}.stl"
    pm.export(f"{MESHDIR}/{fn}")
    asset_lines.append(f'    <mesh name="hsocket_p{i}" file="{fn}" scale="0.001 0.001 0.001"/>')
    geom_lines.append(f'      <geom name="hsocket_g{i}" type="mesh" mesh="hsocket_p{i}" mass="0.05" friction="1.5 0.05 0.05" rgba="0.85 0.55 0.20 1"/>')

base = open(f"{ROOT}/scene/task_scene.xml").read()
base = base.replace('    <mesh name="bracket" file="bracket.stl" scale="0.001 0.001 0.001"/>\n', '')
base = re.sub(r'    <!-- forma 生成的新抓取目标.*?</body>\n\n', '', base, flags=re.S)
# 托盘与圆盘挪到远处
base = base.replace('<body name="cup" pos="0.20 -0.16 0.0112">', '<body name="cup" pos="0.34 -0.24 0.0112">')
base = base.replace('<body name="tray" pos="0.20 -0.16 0.0">', '<body name="tray" pos="0.34 -0.24 0.0">')

inject_assets = "\n".join(asset_lines) + '\n    <mesh name="hpin" file="hpin.stl" scale="0.001 0.001 0.001"/>\n  </asset>'
base = base.replace('  </asset>', inject_assets)

socket_body = (f'    <body name="bracket" pos="{SOCKET_POS}">\n'
               + "\n".join(geom_lines)
               + '\n      <geom name="socket_fiducial" type="box" pos="0.026 0 0.0285" size="0.006 0.006 0.0005" rgba="0.95 0.0 0.95 1" contype="0" conaffinity="0"/>\n    </body>\n')
pin_body = (f'    <body name="bolt" pos="{PIN_POS}">\n'
            '      <freejoint name="bolt_free"/>\n'
            '      <geom name="bolt_geom" type="mesh" mesh="hpin" mass="0.04" friction="1.5 0.05 0.05" rgba="0.75 0.78 0.85 1"/>\n'
            '      <camera name="cam_insert" mode="targetbody" target="bracket" pos="-0.06 0.09 0.09"/>\n'
            '    </body>\n')
base = base.replace('    <!-- 相机：全景 + 特写 -->', socket_body + '\n' + pin_body + '\n    <!-- 相机：全景 + 特写 -->')

out = f"{ROOT}/scene/task_scene_hinsert.xml"
open(out, "w").write(base)
print("wrote", out, len(base), "bytes")

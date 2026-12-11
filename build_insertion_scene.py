"""构建插入任务场景 task_scene_insert.xml：
- 支架 bracket.stl 用 coacd 凸分解成多块（保留真中心孔），静态固定（作为装配夹具）
- 螺栓 bolt.stl 用 z 向 slide 关节（导向插入，防倾倒）
基于 task_scene.xml 生成，不改动原文件。
"""
import os, re
import coacd, trimesh, numpy as np

ROOT = "/home/alex/Repo/so101-sim-agent"
MESHDIR = f"{ROOT}/scene/so101/assets"
BRACKET_POS = "0.28 0.08 0.003"
FREE_BOLT = os.environ.get("BOLT_MODE", "slide") == "free"
# free 模式：法兰头朝下立在桌面 (0.21,-0.10)，绕 X 转 180° 使杆朝上
BOLT_POS = "0.21 -0.10 0.022" if FREE_BOLT else "0.28 0.08 0.024"

# 1. coacd 分解支架
m = trimesh.load(f"{MESHDIR}/bracket.stl")
cm = coacd.Mesh(np.asarray(m.vertices), np.asarray(m.faces))
parts = coacd.run_coacd(cm, threshold=0.05)
n = len(parts)
print("convex parts:", n)

asset_lines, geom_lines = [], []
mass_each = 0.08 / n
for i, (v, f) in enumerate(parts):
    pm = trimesh.Trimesh(vertices=v, faces=f)
    fn = f"bracket_p{i}.stl"
    pm.export(f"{MESHDIR}/{fn}")
    asset_lines.append(f'    <mesh name="bracket_p{i}" file="{fn}" scale="0.001 0.001 0.001"/>')
    geom_lines.append(f'      <geom name="bracket_g{i}" type="mesh" mesh="bracket_p{i}" mass="{mass_each:.4f}" friction="1.5 0.05 0.05" rgba="0.85 0.55 0.20 1"/>')

# 2. 读原场景，移除旧 bracket 单体 asset + body
base = open(f"{ROOT}/scene/task_scene.xml").read()
base = base.replace('    <mesh name="bracket" file="bracket.stl" scale="0.001 0.001 0.001"/>\n', '')
base = re.sub(r'    <!-- forma 生成的新抓取目标.*?</body>\n\n', '', base, flags=re.S)

# 3. 注入分解后的 asset + bolt asset
inject_assets = "\n".join(asset_lines) + '\n    <!-- 螺栓 -->\n    <mesh name="bolt" file="bolt.stl" scale="0.001 0.001 0.001"/>\n  </asset>'
base = base.replace('  </asset>', inject_assets)

# 4. 注入分解后的 bracket body（静态，无 joint）+ bolt body（z-slide）
bracket_body = ('    <!-- forma bracket（coacd 分解，真中心孔，静态夹具） -->\n'
                f'    <body name="bracket" pos="{BRACKET_POS}">\n'
                + "\n".join(geom_lines) + '\n    </body>\n')
if FREE_BOLT:
    bolt_body = ('    <!-- forma 螺栓（自由刚体，立於桌面，待抓取） -->\n'
                 f'    <body name="bolt" pos="{BOLT_POS}" quat="0 1 0 0">\n'
                 '      <freejoint name="bolt_free"/>\n'
                 '      <geom name="bolt_geom" type="mesh" mesh="bolt" mass="0.03" friction="1.2 0.05 0.05" rgba="0.75 0.75 0.80 1"/>\n'
                 '      <camera name="cam_insert" mode="targetbodycom" target="bolt" pos="-0.10 0.10 0.10"/>\n'
                 '    </body>\n')
    out = f"{ROOT}/scene/task_scene_pick_insert.xml"
else:
    bolt_body = ('    <!-- forma 螺栓（z 滑轨导向插入） -->\n'
                 f'    <body name="bolt" pos="{BOLT_POS}">\n'
                 '      <joint name="bolt_slide" type="slide" axis="0 0 1" limited="true" range="-0.016 0.004"/>\n'
                 '      <geom name="bolt_geom" type="mesh" mesh="bolt" mass="0.03" friction="1.0 0.05 0.05" rgba="0.75 0.75 0.80 1"/>\n'
                 '      <camera name="cam_insert" mode="targetbodycom" target="bolt" pos="-0.10 0.10 0.10"/>\n'
                 '    </body>\n')
    out = f"{ROOT}/scene/task_scene_insert.xml"
base = base.replace('    <!-- 相机：全景 + 特写 -->', bracket_body + '\n' + bolt_body + '\n    <!-- 相机：全景 + 特写 -->')
open(out, "w").write(base)
print("wrote", out, len(base), "bytes")

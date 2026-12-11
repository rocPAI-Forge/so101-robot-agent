"""Top-down RGB perception for the SO-101 dual-object sorting task (no simulator ground truth).

Localizes four visual cues on the open sorting mat from cam_top (960x720):
  - blue disc  -> pushed to the green circular target pad (Zone A)
  - orange cube -> pushed to the yellow square target pad (Zone B)

Pure NumPy + Pillow. Object poses from /observe are used ONLY by the offline verifier.
"""
import math
import numpy as np
from PIL import Image, ImageDraw


class SortPerceiver:
    def __init__(self, cam_pos=(0.20, -0.165, 0.75), fovy_deg=45.0):
        self.cam = np.asarray(cam_pos, dtype=float)
        self.fovy_deg = fovy_deg

    def _u_to_x(self, u, z, f, w):
        return self.cam[0] + (u - w / 2.0) * (self.cam[2] - z) / f

    def _v_to_y(self, v, z, f, h):
        return self.cam[1] - (v - h / 2.0) * (self.cam[2] - z) / f

    def _x_to_u(self, x, z, f, w):
        return w / 2.0 + f * (x - self.cam[0]) / (self.cam[2] - z)

    def _y_to_v(self, y, z, f, h):
        return h / 2.0 - f * (y - self.cam[1]) / (self.cam[2] - z)

    def _centroid(self, mask, z, f, h, w):
        ys, xs = np.where(mask)
        if len(xs) < 20:
            return None, 0
        ux, vy = float(np.median(xs)), float(np.median(ys))
        return [round(self._u_to_x(ux, z, f, w), 4), round(self._v_to_y(vy, z, f, h), 4)], int(len(xs))

    def perceive(self, image_rgb):
        img = np.asarray(image_rgb)
        h, w = img.shape[:2]
        f = (h / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)
        R, G, B = img[:, :, 0].astype(int), img[:, :, 1].astype(int), img[:, :, 2].astype(int)

        yy, xx = np.mgrid[0:h, 0:w]
        wx = self.cam[0] + (xx - w / 2.0) * (self.cam[2] - 0.008) / f
        wy = self.cam[1] - (yy - h / 2.0) * (self.cam[2] - 0.008) / f
        roi = (wx > 0.10) & (wx < 0.29) & (wy > -0.280) & (wy < -0.055)

        disc_xy, n_disc = self._centroid((G > 220) & (B > 220) & (R < 160) & roi, 0.0105, f, h, w)
        cube_xy, n_cube = self._centroid((R > 220) & (G > 160) & (G < 235) & (B > 35) & (B < 100) & roi, 0.0105, f, h, w)
        za_xy, n_za = self._centroid((G > 220) & (R < 130) & (B > 100) & (B < 200) & roi, 0.0045, f, h, w)
        zb_xy, n_zb = self._centroid((R > 230) & (G > 230) & (B < 110) & roi, 0.0045, f, h, w)

        missing = [name for name, xy in [("blue_disc", disc_xy), ("orange_cube", cube_xy),
                                         ("zone_a_green", za_xy), ("zone_b_yellow", zb_xy)] if xy is None]
        if missing:
            return {"valid": False, "reason": "not visible: " + ", ".join(missing)}
        return {
            "valid": True,
            "disc_m": [disc_xy[0], disc_xy[1], 0.0112],
            "cube_m": [cube_xy[0], cube_xy[1], 0.008],
            "zone_a_m": za_xy,
            "zone_b_m": zb_xy,
            "disc_dist_mm": round(math.hypot(disc_xy[0] - za_xy[0], disc_xy[1] - za_xy[1]) * 1000, 1),
            "cube_dist_mm": round(math.hypot(cube_xy[0] - zb_xy[0], cube_xy[1] - zb_xy[1]) * 1000, 1),
            "pixels": {"disc": n_disc, "cube": n_cube, "zone_a": n_za, "zone_b": n_zb},
        }

    def annotate(self, image_rgb, est, out_path):
        im = Image.fromarray(np.asarray(image_rgb)).convert("RGB")
        draw = ImageDraw.Draw(im)
        if est.get("valid"):
            h, w = im.size[1], im.size[0]
            f = (h / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)
            for key, col in [("disc_m", (0, 255, 255)), ("cube_m", (255, 128, 0)),
                             ("zone_a_m", (0, 255, 0)), ("zone_b_m", (255, 255, 0))]:
                x, y = est[key][:2]
                u, v = self._x_to_u(x, 0.008, f, w), self._y_to_v(y, 0.008, f, h)
                draw.ellipse([u - 5, v - 5, u + 5, v + 5], outline=col, width=2)
            draw.line([self._x_to_u(est["disc_m"][0], 0.008, f, w), self._y_to_v(est["disc_m"][1], 0.008, f, h),
                       self._x_to_u(est["zone_a_m"][0], 0.008, f, w), self._y_to_v(est["zone_a_m"][1], 0.008, f, h)],
                      fill=(0, 255, 255), width=1)
            draw.line([self._x_to_u(est["cube_m"][0], 0.008, f, w), self._y_to_v(est["cube_m"][1], 0.008, f, h),
                       self._x_to_u(est["zone_b_m"][0], 0.008, f, w), self._y_to_v(est["zone_b_m"][1], 0.008, f, h)],
                      fill=(255, 180, 0), width=1)
            draw.text((8, 8), f"VISION disc->{est['disc_dist_mm']}mm cube->{est['cube_dist_mm']}mm", fill=(0, 255, 0))
        im.save(out_path)
        return out_path

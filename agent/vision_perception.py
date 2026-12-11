"""Top-down RGB perception for the SO-101 pin-insertion task (no simulator ground truth).

Uses a fixed, calibrated overhead pinhole camera (cam_top) and two visual cues:
  1. A magenta fiducial on the socket block top -> socket frame & bore entrance X.
  2. Steel-blue color segmentation of the pin inside the guide-channel ROI -> back-face X & center Y.

Pure NumPy + Pillow (no OpenCV dependency). Ground-truth object poses from /observe
are NEVER used here; they remain exclusively in the offline episode verifier.
"""
import math
import numpy as np
from PIL import Image, ImageDraw


class TopDownPerceiver:
    def __init__(self, cam_pos=(0.24, -0.07, 0.75), fovy_deg=45.0,
                 fiducial_z=0.0285, fiducial_local_x=0.026,
                 bore_face_local_x=0.012, pin_z=0.010, pin_x_calib_m=0.0008):
        self.cam = np.asarray(cam_pos, dtype=float)
        self.fovy_deg = fovy_deg
        self.fiducial_z = fiducial_z
        self.fiducial_local_x = fiducial_local_x
        self.bore_face_local_x = bore_face_local_x
        self.pin_z = pin_z
        self.pin_x_calib_m = pin_x_calib_m

    def _focal_px(self, height):
        return (height / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)

    def _u_to_x(self, u, z, f, w):
        return self.cam[0] + (u - w / 2.0) * (self.cam[2] - z) / f

    def _x_to_u(self, x, z, f, w):
        return w / 2.0 + f * (x - self.cam[0]) / (self.cam[2] - z)

    def _v_to_y(self, v, z, f, h):
        return self.cam[1] - (v - h / 2.0) * (self.cam[2] - z) / f

    def _y_to_v(self, y, z, f, h):
        return h / 2.0 - f * (y - self.cam[1]) / (self.cam[2] - z)

    def perceive(self, image_rgb):
        img = np.asarray(image_rgb)
        h, w = img.shape[:2]
        f = self._focal_px(h)
        R, G, B = img[:, :, 0].astype(float), img[:, :, 1].astype(float), img[:, :, 2].astype(float)

        fid = (R > 180) & (B > 180) & (G < 100)
        fy, fx = np.where(fid)
        if len(fx) < 4:
            return {"valid": False, "reason": "socket fiducial not visible"}
        mx = self._u_to_x(float(np.median(fx)), self.fiducial_z, f, w)
        my = self._v_to_y(float(np.median(fy)), self.fiducial_z, f, h)
        entrance_x = mx - self.fiducial_local_x + self.bore_face_local_x
        channel_y = my

        # Pin search ROI: 80 mm behind the entrance face, +/-4.5 mm around channel centre
        # (stays inside the +/-7.5 mm guide rails so rail-edge glare cannot bias pin Y).
        u_lo = int(max(0, self._x_to_u(entrance_x - 0.080, self.pin_z, f, w)))
        u_hi = int(min(w, self._x_to_u(entrance_x + 0.016, self.pin_z, f, w)))
        v_lo = int(max(0, self._y_to_v(channel_y + 0.0045, self.pin_z, f, h)))
        v_hi = int(min(h, self._y_to_v(channel_y - 0.0045, self.pin_z, f, h)))
        if u_hi <= u_lo or v_hi <= v_lo:
            return {"valid": False, "reason": "invalid search ROI"}

        # Steel pin = bluish shaded rim OR saturated white top face ADJACENT to that rim
        # (excludes neutral-white gripper fingertips / floor lines under the headlight).
        rim = (B - R > 12) & (B - G > 5) & (B > 165) & (R > 140)
        white = (R > 228) & (G > 228) & (B > 222) & (B >= R - 2)
        near_rim = np.zeros_like(rim)
        near_rim[:, 2:-2] = rim[:, :-4] | rim[:, 1:-3] | rim[:, 2:-2] | rim[:, 3:-1] | rim[:, 4:]
        steel = (rim | white) & (near_rim | rim)
        roi = np.zeros((h, w), dtype=bool)
        roi[v_lo:v_hi, u_lo:u_hi] = True
        sy, sx = np.where(steel & roi)
        if len(sx) < 6:
            return {"valid": False, "reason": "pin occluded or not found",
                    "socket_entrance_x_m": round(entrance_x, 4),
                    "channel_y_m": round(channel_y, 4)}

        # Use the modal row (histogram peak) for pin Y so isolated rail/glare pixels cannot pull it.
        counts = np.bincount(sy, minlength=h)
        y_mode = float(np.argmax(counts))
        keep = np.abs(sy - y_mode) <= 2.5
        if keep.sum() >= 5:
            sy, sx = sy[keep], sx[keep]
            y_med = float(np.median(sy))
        else:
            y_med = float(np.median(sy))
            keep = np.abs(sy - y_med) <= 3.0
            if keep.sum() >= 5:
                sy, sx = sy[keep], sx[keep]
                y_med = float(np.median(sy))

        # Group steel columns into contiguous runs (<=2 px gaps). The chamfered bore rim
        # produces a ~3 px bright arc at entrance_x - 14.6 mm; a real pin is a ~35 px bar.
        cols = np.unique(sx)
        groups = []
        for c in cols:
            if not groups or c > groups[-1][-1] + 2:
                groups.append([int(c)])
            else:
                groups[-1].append(int(c))
        best = max(groups, key=lambda g: (g[-1] - g[0], len(g)))
        width_px = best[-1] - best[0] + 1
        if width_px < 9:
            return {"valid": False, "reason": "pin occluded (bore rim glare rejected)",
                    "socket_entrance_x_m": round(entrance_x, 4),
                    "channel_y_m": round(channel_y, 4)}

        mm_per_px = (self.cam[2] - self.pin_z) / f
        u_back, u_tip = float(best[0]), float(best[-1])
        visible_len_m = (u_tip - u_back) * mm_per_px
        u_face = self._x_to_u(entrance_x, self.pin_z, f, w)
        # A >=9 px exposed bar whose left edge is well behind the socket face is the
        # partially-inserted pin; its left edge is still a valid back-face measurement.
        pin_x = self._u_to_x(u_back, self.pin_z, f, w) + self.pin_x_calib_m
        pin_y = self._v_to_y(y_med, self.pin_z, f, h)
        return {
            "valid": True,
            "pin_m": [round(pin_x, 4), round(pin_y, 4), round(self.pin_z, 4)],
            "socket_entrance_x_m": round(entrance_x, 4),
            "channel_y_m": round(channel_y, 4),
            "pixels": int(len(sx)),
            "visible_len_mm": round(visible_len_m * 1000, 1),
        }

    def annotate(self, image_rgb, est, out_path):
        im = Image.fromarray(np.asarray(image_rgb)).convert("RGB")
        draw = ImageDraw.Draw(im)
        if est.get("valid"):
            h, w = im.size[1], im.size[0]
            f = self._focal_px(h)
            px, py, _ = est["pin_m"]
            ex, cy = est["socket_entrance_x_m"], est["channel_y_m"]
            ux, uy = self._x_to_u(px, self.pin_z, f, w), self._y_to_v(py, self.pin_z, f, h)
            ue, _ = self._x_to_u(ex, self.pin_z, f, w), 0
            draw.ellipse([ux - 4, uy - 4, ux + 4, uy + 4], outline=(0, 255, 0), width=2)
            draw.line([ue, 0, ue, h], fill=(255, 0, 255), width=1)
            draw.text((8, 8), f"VISION pin=({px:.3f},{py:.3f}) face={ex:.3f}", fill=(0, 255, 0))
        im.save(out_path)
        return out_path

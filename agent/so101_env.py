"""Thin HTTP client for the SO-101 MuJoCo env server (so101_env_server.py).

Endpoints used by the agent loop:
  GET  /observe           -> current state (pin/bolt, socket/bracket, eef, task)
  POST /reset             -> start a new episode (server begins recording)
  POST /move_joints       -> move joints to targets (ready pose)
  POST /move_eef          -> move end-effector site to pos (metres)
  POST /gripper           -> set gripper opening (0.0 closed .. 1.0 open)
  POST /render            -> render a camera view to a PNG path
  POST /debug_contacts    -> current MuJoCo contacts (evidence)
  POST /episode/finish    -> finalize episode (server writes episode.mp4)
"""
import json, time, urllib.request, urllib.error


class SO101Env:
    def __init__(self, port=8382, base=None):
        self.base = base or f"http://127.0.0.1:{port}"

    # ---- raw helpers ----
    def _post(self, path, payload=None, timeout=180):
        data = json.dumps(payload or {}).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read().decode()[:300]}"}

    def _get(self, path, timeout=30):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    # ---- RUA-style tool surface (dispatched by rua_tools.make_dispatcher) ----
    def observe(self):
        return self._get("/observe")

    def reset(self, variant=None):
        return self._post("/reset", {"variant": variant} if variant else {})

    def move_joints(self, targets, duration_s=3.0):
        r = self._post("/move_joints", {"targets": list(targets), "duration_s": duration_s})
        time.sleep(duration_s + 0.3)
        return r

    def move(self, x, y, z, duration_s=1.5, orient_mode="free"):
        r = self._post("/move_eef", {"pos": [float(x), float(y), float(z)],
                                     "duration_s": duration_s, "orient_mode": orient_mode})
        time.sleep(0.3)
        return r

    def grasp(self, opening, duration_s=1.0):
        return self._post("/gripper", {"opening": float(opening), "duration_s": duration_s})

    def release(self, duration_s=1.0):
        return self.grasp(1.0, duration_s)

    def hold(self, duration_s=1.0):
        """Dwell at the current pose (apply/hold pressure, let the pin settle)."""
        time.sleep(max(0.0, duration_s))
        return self.observe()

    def render(self, camera, path, width=None, height=None):
        payload = {"camera": camera, "path": path}
        if width and height:
            payload.update({"width": int(width), "height": int(height)})
        return self._post("/render", payload)

    def contacts(self):
        return self._post("/debug_contacts", {})

    def finish(self):
        return self._post("/episode/finish")

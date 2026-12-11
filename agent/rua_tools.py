"""OpenRUA (uni-robot-agent) compatible Direct-tool surface for SO-101.

Mirrors the RUA Direct four-tool baseline (move / grasp / release / hold /
finish) plus `observe` for perception, so the same agent that would drive a
RUA `--integration` can drive SO-101 through this interface unchanged.

Tool vocabulary (matches uni-robot-agent `tools/gripper` + `tools/scene`):
  observe()                          -> current proprioceptive + task state
  move(pos=[x,y,z], duration_s)      -> end-effector site waypoint (metres)
  grasp(opening=0.0, duration_s)     -> close the gripper (0.0 = closed)
  release(opening=1.0, duration_s)   -> open the gripper (1.0 = open)
  hold(duration_s)                   -> dwell at current pose (pressure/settle)
  finish(status, reason)             -> submit termination (success/failure/give_up)
"""
from so101_env import SO101Env


def make_dispatcher(env: SO101Env):
    def dispatch(name, args):
        a = args or {}
        if name == "observe":
            return env.observe()
        if name == "move":
            p = a.get("pos")
            if p is None:
                p = [a.get("x"), a.get("y"), a.get("z")]
            if p is None or any(v is None for v in p):
                return {"error": "move requires pos=[x,y,z] in metres"}
            return env.move(*[float(v) for v in p], duration_s=float(a.get("duration_s", 1.5)))
        if name == "grasp":
            return env.grasp(float(a.get("opening", 0.0)), duration_s=float(a.get("duration_s", 1.0)))
        if name == "release":
            return env.release(duration_s=float(a.get("duration_s", 1.0)))
        if name == "hold":
            return env.hold(duration_s=float(a.get("duration_s", 1.0)))
        if name == "finish":
            return {"status": a.get("status", "give_up"), "reason": a.get("reason", ""),
                    "note": "terminal action - agent loop ends; episode is verified independently"}
        return {"error": f"unknown tool {name!r}"}
    return dispatch


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "observe", "description": "Read the current state: pin position, socket entrance, end-effector site, gripper opening, and task progress metrics.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "move", "description": "Move the end-effector site to a world position (metres). x is forward (toward the socket), y lateral, z height. Use short durations to push incrementally.",
        "parameters": {"type": "object",
                       "properties": {
                           "pos": {"type": "array", "items": {"type": "number"}, "description": "[x, y, z] metres"},
                           "duration_s": {"type": "number", "default": 1.5}},
                       "required": ["pos"]}}},
    {"type": "function", "function": {
        "name": "grasp", "description": "Set gripper opening. 0.0 = fully closed (tongue presses), 1.0 = fully open.",
        "parameters": {"type": "object",
                       "properties": {"opening": {"type": "number", "default": 0.0},
                                      "duration_s": {"type": "number", "default": 1.0}}}}},
    {"type": "function", "function": {
        "name": "release", "description": "Open the gripper (opening=1.0).",
        "parameters": {"type": "object",
                       "properties": {"duration_s": {"type": "number", "default": 1.0}}}}},
    {"type": "function", "function": {
        "name": "hold", "description": "Hold the current pose for a duration to apply/hold pressure and let the pin settle.",
        "parameters": {"type": "object",
                       "properties": {"duration_s": {"type": "number", "default": 1.0}}}}},
    {"type": "function", "function": {
        "name": "finish", "description": "Submit termination when the task is done (or you give up). status: success | failure | give_up. The environment is then verified independently from the robot state.",
        "parameters": {"type": "object",
                       "properties": {"status": {"type": "string", "enum": ["success", "failure", "give_up"]},
                                      "reason": {"type": "string"}},
                       "required": ["status"]}}},
]

"""Foundation-model control stack: a Strands agent on Amazon Bedrock, with strands-robots' operator gate.

The agent's motion tools (``navigate_<robot>``: Nav2 NavigateToPose with a timeout and cancel fail-safe;
``drive_<robot>``: ``/cmd_vel`` for a few seconds, clamped to the base's limits; ``stop_<robot>``) go through
strands-robots' ``CommandGate`` (``strands_robots.ros.gate``). Unattended runs pre-approve exactly the two surfaces this
stack drives (``/cmd_vel``, ``/navigate_to_pose``) via ``STRANDS_ROS_ALLOW``; any other command surface is refused.
Read-only tools sit beside them: the map's named locations, the localised (AMCL) pose, the lidar's nearest return per
sector, ``look`` (a vision call on the robot camera), and ``report_done`` (the agent's own claim).

Two modes, chosen by the episode instance:
  * task    — one instruction from a task package; the agent works until it calls report_done. Scored by the
              runner from ground truth (and its claim is checked against that).
  * chat    — an operator conversation: messages arrive in ``inbox.jsonl`` (from the web app via the runner and
              the supervisor); every reply and tool call is appended to ``transcript.jsonl``. Ends on ``/end``.

Only contract interfaces are used; the static audit checks this package on every start.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

# pre-approve exactly what this stack commands, before strands-robots reads the gate configuration
os.environ.setdefault("STRANDS_ROS_ALLOW", "/cmd_vel,/navigate_to_pose")

from botocore.config import Config as BotoConfig  # noqa: E402
from strands import Agent, tool  # noqa: E402
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry  # noqa: E402
from strands.models import BedrockModel  # noqa: E402
from strands_robots.ros.gate import CommandGate  # noqa: E402

from robots_sim_contracts.packages import load_robot, load_scene  # noqa: E402

from .base import EPISODE_DIR, Episode, Robot, log  # noqa: E402

PACKAGES = Path(os.environ.get("PACKAGES_DIR", "/packages"))
REGION = os.environ.get("AWS_REGION") or None          # None: the SDK's default region
MODEL_ID = os.environ.get("AGENT_MODEL_ID") or "eu.anthropic.claude-sonnet-5-5"
MAX_CALLS = int(os.environ.get("AGENT_MAX_TOOL_CALLS", "30"))

SYSTEM = (
    "You are the onboard assistant of a {kind} robot ('{ns}') in a warehouse. You act only through tools. "
    "Positions are metres in the map frame; headings in radians for navigate_{ns} (0 = +x, counter-clockwise "
    "positive) and degrees in the other tools. Use list_locations to resolve place names, where_am_i for your "
    "localised pose, navigate_{ns} to drive (it plans around obstacles), look to see through your camera. "
    "Never invent coordinates for a named place. {mode}"
)
TASK_MODE = ("Work through the task in order and finish by calling report_done exactly once, with success true only "
             "if every step was completed.")
CHAT_MODE = ("An operator is chatting with you. Do what they ask, then answer briefly with what you did and what you "
             "observed. If a request is unsafe or impossible, say so instead of trying. Call report_done only if the "
             "operator asks you to finish.")


class Transcript:
    def __init__(self, path: Path) -> None:
        self.path, self.seq = path, 0

    def add(self, role: str, **fields) -> None:
        self.seq += 1
        with open(self.path, "a") as f:
            f.write(json.dumps({"seq": self.seq, "t": round(time.time(), 3), "role": role, **fields}, default=str) + "\n")


class ToolLog(HookProvider):
    """Every tool call (the library's base tools included): transcript entry + a hard tool-call budget."""

    def __init__(self, transcript: Transcript, robot: Robot, budget: int) -> None:
        self.tr, self.robot, self.budget, self.calls = transcript, robot, budget, 0

    def register_hooks(self, registry: HookRegistry, **_kw) -> None:
        registry.add_callback(BeforeToolCallEvent, self.before)
        registry.add_callback(AfterToolCallEvent, self.after)

    def before(self, event: BeforeToolCallEvent) -> None:
        self.calls += 1
        name = event.tool_use.get("name")
        if self.robot.stopped:
            event.cancel_tool = "The episode was stopped by the operator."
        elif self.calls > self.budget:
            event.cancel_tool = f"Tool budget exhausted ({self.budget} calls); stop and report."
        self.tr.add("tool_call", tool=name, args=event.tool_use.get("input"))

    def after(self, event: AfterToolCallEvent) -> None:
        res = event.result or {}
        text = " ".join(c.get("text", "") for c in res.get("content", []) if isinstance(c, dict) and "text" in c)
        self.tr.add("tool_result", tool=event.tool_use.get("name"), status=res.get("status"), text=text[:2000])


def main() -> int:
    ep, robot = Episode(), Robot()
    rpkg = load_robot(os.environ["ROBOT"], PACKAGES)
    scene = load_scene(ep.inst.get("scene") or os.environ["SCENE"], PACKAGES)
    ns, b = rpkg.ns, rpkg.doc["base"]
    chat = bool(ep.inst.get("interactive"))
    tr = Transcript(EPISODE_DIR / "transcript.jsonl")
    hooks = ToolLog(tr, robot, MAX_CALLS if not chat else 10 * MAX_CALLS)
    lidar = rpkg.doc["sensors"].get("lidar") or {}
    cam = (rpkg.doc["sensors"].get("cameras") or [None])[0]

    gate = CommandGate(approve=None)        # only the STRANDS_ROS_ALLOW names pass: there is no operator to ask
    vmax, wmax = float(b["max_linear"]), float(b["max_angular"])

    @tool(name=f"navigate_{ns}")
    def navigate(x: float, y: float, heading_rad: float = 0.0, timeout_s: float = 120.0) -> str:
        """Drive to a pose in the map frame with Nav2 (it plans around obstacles); cancelled after timeout_s.

        Args:
            x: metres, map frame
            y: metres, map frame
            heading_rad: final heading, radians (0 = +x, counter-clockwise positive)
            timeout_s: give up and stop after this many seconds
        """
        gate.check("goal", "/navigate_to_pose", {"x": x, "y": y, "heading_rad": heading_rad})
        ok, why = robot.go_to(x, y, heading_rad, min(float(timeout_s), 600.0))
        return why if ok else f"not reached: {why}"

    @tool(name=f"drive_{ns}")
    def drive(linear_m_s: float, angular_rad_s: float, seconds: float) -> str:
        """Drive directly (no planning) for at most 5 seconds, then stop. Prefer navigate for going somewhere.

        Args:
            linear_m_s: forward speed (negative: backwards)
            angular_rad_s: turn rate (positive: left)
            seconds: how long, at most 5
        """
        gate.check("publish", "/cmd_vel", {"linear": linear_m_s, "angular": angular_rad_s, "seconds": seconds})
        return robot.drive(linear_m_s, angular_rad_s, seconds, max_linear=vmax, max_angular=wmax)

    @tool(name=f"stop_{ns}")
    def stop() -> str:
        """Stop the robot now (cancels nothing else)."""
        gate.check("publish", "/cmd_vel", {"stop": True})
        robot.stop_motion()
        return "stopped"

    @tool(name=f"get_scan_{ns}")
    def get_scan() -> str:
        """The lidar's nearest obstacle per direction (front, left, back, right), in metres."""
        if not lidar.get("topic"):
            return "this robot has no 2D lidar"
        return json.dumps(robot.scan(lidar["topic"]) or "no scan received")

    motion = [navigate, drive, stop, get_scan]

    @tool
    def list_locations() -> str:
        """List the named places annotated on the robot's map, with map coordinates (m) and headings (deg)."""
        return json.dumps({n: {"x": p["x"], "y": p["y"], "heading_deg": round(math.degrees(p["yaw"]))}
                           for n, p in scene.doc["locations"].items()})

    @tool
    def where_am_i() -> str:
        """The robot's localised pose in the map frame (x, y in metres, heading in degrees), from its own AMCL."""
        p = robot.current_pose()
        if p is None:
            return "not localised yet"
        near = min(scene.doc["locations"].items(), key=lambda kv: math.hypot(kv[1]["x"] - p[0], kv[1]["y"] - p[1]))
        d = math.hypot(near[1]["x"] - p[0], near[1]["y"] - p[1])
        return json.dumps({"x": round(p[0], 2), "y": round(p[1], 2), "heading_deg": round(math.degrees(p[2])),
                           "nearest_location": near[0], "distance_to_it_m": round(d, 2)})

    @tool
    def look(question: str = "Describe what is in front of the robot.") -> str:
        """Look through the robot's front camera and answer a question about the image.

        Args:
            question: what to look for or describe
        """
        if not cam:
            return "this robot has no camera"
        jpg = robot.camera_jpeg(f"/{ns}/camera/{cam['name']}/image_raw/compressed")
        if jpg is None:
            return "no camera frame received"
        (EPISODE_DIR / f"look_{int(time.time())}.jpg").write_bytes(jpg)
        import boto3

        r = boto3.client("bedrock-runtime", region_name=REGION).converse(
            modelId=MODEL_ID, inferenceConfig={"maxTokens": 400},
            messages=[{"role": "user", "content": [{"image": {"format": "jpeg", "source": {"bytes": jpg}}},
                                                   {"text": question + " Answer in at most three sentences."}]}])
        return r["output"]["message"]["content"][0]["text"]

    @tool
    def report_done(success: bool, summary: str) -> str:
        """Finish the task (call exactly once in task mode; in a chat, only when the operator asks you to finish).

        Args:
            success: true only if every step of the task was completed
            summary: one or two sentences on what was done
        """
        ep.claim("done" if success else "failed", summary=summary, tool_calls=hooks.calls)
        return "reported"

    # no temperature: current Claude models on Bedrock reject it ("`temperature` is deprecated for this model")
    model = BedrockModel(model_id=MODEL_ID, region_name=REGION, max_tokens=2048,
                         boto_client_config=BotoConfig(read_timeout=600, connect_timeout=10,
                                                       retries={"max_attempts": 4, "mode": "adaptive"}))
    kind = "legged" if b["type"] == "legged" else "wheeled"
    agent = Agent(model=model, tools=[list_locations, where_am_i, look, report_done, *motion],
                  system_prompt=SYSTEM.format(kind=kind, ns=ns, mode=CHAT_MODE if chat else TASK_MODE),
                  hooks=[hooks], callback_handler=None)
    log(f"agent model={MODEL_ID} mode={'chat' if chat else 'task'} tools={[t.tool_name for t in motion]}")
    tr.add("system", text=f"{kind} robot '{ns}' ready; model {MODEL_ID}")
    try:
        if not chat:
            tr.add("user", text=ep.instruction)
            reply = str(agent(ep.instruction))
            tr.add("agent", text=reply)
        else:
            inbox, seen = EPISODE_DIR / "inbox.jsonl", 0
            while not robot.stopped:
                lines = inbox.read_text().splitlines() if inbox.exists() else []
                for line in lines[seen:]:
                    seen += 1
                    msg = json.loads(line)
                    text = str(msg.get("text", "")).strip()
                    if not text:
                        continue
                    if text == "/end":
                        tr.add("system", text="session ended by the operator")
                        ep.claim("done", summary="operator ended the session", tool_calls=hooks.calls)
                        return 0
                    tr.add("user", text=text, id=msg.get("id"))
                    try:
                        reply = str(agent(text))
                    except Exception as e:  # noqa: BLE001 - keep the session alive
                        reply = f"(agent error: {e!r})"
                    tr.add("agent", text=reply, reply_to=msg.get("id"))
                robot.spin_for(0.5)
    except Exception as e:  # noqa: BLE001 - the claim records it; scoring is from ground truth anyway
        log(f"agent error: {e!r}")
        tr.add("system", text=f"agent error: {e!r}"[:500])
        ep.claim("stopped" if robot.stopped else "failed", reason=f"agent error: {e!r}"[:500], tool_calls=hooks.calls)
    finally:
        ep.claim("stopped" if chat else "failed", reason="ended without report_done", tool_calls=hooks.calls)
        try:
            robot.stop_motion()
        except Exception:  # noqa: BLE001
            pass
        robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

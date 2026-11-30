"""Live view: the robot's camera topic -> Kinesis Video Streams WebRTC, as the MASTER of the run's slot channel.

The web app joins the same channel as VIEWER (short-lived, viewer-only credentials from the API). One channel per
concurrent run: the API hands a free slot to each run as ``KVS_CHANNEL``; the fleet stack creates the slots.

Runs as its own process (system Python: PyGObject + rclpy), started and supervised by the control supervisor, so a
crash in the native WebRTC stack never takes Nav2 or the controller down. Pipeline:

    appsrc (JPEG frames from /<ns>/camera/<cam>/image_raw/compressed) ! jpegdec ! videoconvert ! x264enc
      ! constrained-baseline H.264 ! h264parse ! kvsplugin (WebRTC MASTER)
    audiotestsrc (silence) ! opusenc ! kvsplugin        <- see below

kvsplugin details that matter:
  * it reads static AWS credentials from the environment only; the supervisor resolves the task role's credentials
    from the ECS endpoint (or the instance role on a dev box) and restarts this process before they expire;
  * with a video-only pipeline its first viewer offer dereferences a NULL audio content type and segfaults, so a
    silent Opus track is always fed to its audio pad (the viewer ignores it);
  * per viewer it builds a receive pipeline ending in autoaudiosink; in a container without a sound device the real
    audio sinks throw from C++ through C frames, so every real audio sink is ranked out (GST_PLUGIN_FEATURE_RANK)
    and autoaudiosink falls back to a fake sink;
  * constrained-baseline is the H.264 profile every browser decodes (Firefox's OpenH264 included); SPS/PPS before
    every IDR lets a viewer join mid-stream.

    python3 -m robots_sim_control.live_view --channel robots-sim-live-0 --topic /rover/camera/front/image_raw/compressed
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
import urllib.request

# must be set before GStreamer reads its registry (see the module docstring)
NO_AUDIO_SINKS = ("openalsink:NONE,alsasink:NONE,pulsesink:NONE,pipewiresink:NONE,jackaudiosink:NONE,"
                  "osssink:NONE,oss4sink:NONE")
KVS_ROOT = os.environ.get("KVS_ROOT", "/opt/kvs")
SECRET = re.compile(r"(x-amz-security-token[:=] ?|X-Amz-Security-Token=|Credential=|Signature=|"
                    r"AWS_SECRET_ACCESS_KEY=|AWS_SESSION_TOKEN=|AWS_ACCESS_KEY_ID=)[^\s,&\"']+", re.IGNORECASE)
# a session token is ~1 kB of base64: also catch fragments of one that end up on their own line
LONG_B64 = re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")


def redact(line: str) -> str:
    """kvsplugin logs full request headers (incl. the session token) on HTTP warnings."""
    return LONG_B64.sub("<redacted>", SECRET.sub(r"\1<redacted>", line))


# ----------------------------------------------------------------------------- credentials (used by the supervisor)


def _get(url: str, headers: dict | None = None, method: str = "GET", timeout: float = 2.0) -> str:
    req = urllib.request.Request(url, headers=headers or {}, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - link-local metadata endpoints only
        return r.read().decode()


def metadata_credentials() -> dict | None:
    """The task role's credentials (ECS container endpoint), else the instance role's (IMDSv2); None if neither.

    Returns {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "expiration" (epoch s or None)}.
    """
    try:
        rel, full = os.environ.get("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"), os.environ.get("AWS_CONTAINER_CREDENTIALS_FULL_URI")
        if rel or full:
            hdr = {}
            if os.environ.get("AWS_CONTAINER_AUTHORIZATION_TOKEN"):
                hdr["Authorization"] = os.environ["AWS_CONTAINER_AUTHORIZATION_TOKEN"]
            d = json.loads(_get(full or "http://169.254.170.2" + rel, hdr))
        else:
            tok = _get("http://169.254.169.254/latest/api/token", {"X-aws-ec2-metadata-token-ttl-seconds": "21600"}, "PUT")
            h = {"X-aws-ec2-metadata-token": tok}
            role = _get("http://169.254.169.254/latest/meta-data/iam/security-credentials/", h).strip().splitlines()[0]
            d = json.loads(_get(f"http://169.254.169.254/latest/meta-data/iam/security-credentials/{role}", h))
    except Exception:  # noqa: BLE001 - no metadata endpoint: no live view
        return None
    exp = None
    if d.get("Expiration"):
        try:
            exp = time.mktime(time.strptime(d["Expiration"].replace("Z", "")[:19], "%Y-%m-%dT%H:%M:%S")) - time.timezone
        except ValueError:
            exp = None
    out = {"AWS_ACCESS_KEY_ID": d["AccessKeyId"], "AWS_SECRET_ACCESS_KEY": d["SecretAccessKey"], "expiration": exp}
    if d.get("Token"):
        out["AWS_SESSION_TOKEN"] = d["Token"]
    return out


def publisher_env(creds: dict) -> dict:
    """Environment for the publisher process: credentials + the KVS libraries, scoped to that process only (the
    plugin's bundled OpenSSL 1.1 must not leak into ROS, ffmpeg or the agent)."""
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("AWS_CONTAINER_") and k not in ("CONTROL_TOKEN", "BRIDGE_PASSWORD")}
    env.update({k: v for k, v in creds.items() if k.startswith("AWS_")})
    env["LD_LIBRARY_PATH"] = ":".join(x for x in (os.environ.get("LD_LIBRARY_PATH", ""), f"{KVS_ROOT}/lib") if x)
    env["GST_PLUGIN_PATH"] = ":".join(x for x in (os.environ.get("GST_PLUGIN_PATH", ""), f"{KVS_ROOT}/gst") if x)
    env["GST_PLUGIN_FEATURE_RANK"] = NO_AUDIO_SINKS
    env.setdefault("GST_DEBUG", "1")
    return env


# ----------------------------------------------------------------------------- the publisher process


def pipeline_description(channel: str, region: str, fps: int, bitrate_kbps: int) -> str:
    return (
        f"appsrc name=src is-live=true format=time block=false max-buffers=10 leaky-type=downstream "
        f"caps=image/jpeg,framerate={fps}/1 "
        f"! jpegdec ! videoconvert ! video/x-raw,format=I420 "
        f"! x264enc tune=zerolatency bitrate={bitrate_kbps} speed-preset=ultrafast key-int-max={max(2 * fps, 2)} "
        f"! video/x-h264,profile=constrained-baseline ! h264parse config-interval=-1 ! queue "
        f"! kvsplugin name=sink stream-name={channel} channel-name={channel} aws-region={region} "
        f"connect-webrtc=true enable-streaming=false "
        f"audiotestsrc wave=silence is-live=true ! audio/x-raw,rate=48000,channels=1 ! audioconvert "
        f"! opusenc bitrate=6000 frame-size=20 ! queue ! sink."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default=os.environ.get("KVS_CHANNEL"))
    ap.add_argument("--topic", required=True)
    ap.add_argument("--fps", type=int, default=5)
    ap.add_argument("--bitrate-kbps", type=int, default=800)
    ap.add_argument("--region", default=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"))
    a = ap.parse_args()
    if not a.channel or not a.region:
        print("[kvs] --channel and --region are required", flush=True)
        return 2
    os.environ.setdefault("GST_PLUGIN_FEATURE_RANK", NO_AUDIO_SINKS)

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    Gst.init(None)
    if Gst.ElementFactory.find("kvsplugin") is None:
        print(f"[kvs] kvsplugin not found (GST_PLUGIN_PATH={os.environ.get('GST_PLUGIN_PATH')})", flush=True)
        return 3
    pipeline = Gst.parse_launch(pipeline_description(a.channel, a.region, a.fps, a.bitrate_kbps))
    appsrc = pipeline.get_by_name("src")
    bus = pipeline.get_bus()
    st = {"n": 0, "t0": None, "last": 0.0, "stop": False, "error": None}
    period = 1.0 / max(a.fps, 1)

    rclpy.init()
    node = rclpy.create_node("robots_sim_live_view")

    def on_image(msg) -> None:
        now = time.monotonic()
        if now - st["last"] < period * 0.9 or "jpeg" not in (msg.format or "jpeg").lower():
            return
        if st["t0"] is None:
            pipeline.set_state(Gst.State.PLAYING)
            st["t0"] = now
            print(f"[kvs] publishing {a.topic} @ {a.fps} fps -> channel {a.channel} ({a.region})", flush=True)
        data = bytes(msg.data)
        buf = Gst.Buffer.new_wrapped(data)
        buf.pts = int((now - st["t0"]) * 1e9)       # pipeline clock time, like the live audio source's timestamps
        buf.duration = int(period * 1e9)
        appsrc.emit("push-buffer", buf)
        st["n"] += 1
        st["last"] = now
        if st["n"] % (a.fps * 120) == 0:
            print(f"[kvs] {st['n']} frames pushed", flush=True)

    node.create_subscription(CompressedImage, a.topic, on_image, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _stop(*_):
        st["stop"] = True
        signal.signal(signal.SIGALRM, lambda *_: os._exit(0))   # a hanging native teardown must not block the task
        signal.alarm(10)

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    print(f"[kvs] waiting for frames on {a.topic}", flush=True)
    while not st["stop"]:
        rclpy.spin_once(node, timeout_sec=0.2)
        msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
        if msg is not None:
            if msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                st["error"] = f"{err.message} ({dbg})"
                print(redact(f"[kvs] pipeline error: {st['error']}"), flush=True)
            else:
                print("[kvs] pipeline EOS", flush=True)
            break
    print(f"[kvs] stopping after {st['n']} frames", flush=True)
    pipeline.set_state(Gst.State.NULL)
    node.destroy_node()
    rclpy.shutdown()
    return 1 if st["error"] else 0


if __name__ == "__main__":
    sys.exit(main())

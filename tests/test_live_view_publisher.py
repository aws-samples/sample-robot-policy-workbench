"""The control image's KVS WebRTC publisher: pure parts (no GStreamer, no ROS, no AWS)."""
from __future__ import annotations

from robots_sim_control import live_view as lv

TOKEN = "IQoJb3JpZ2luX2VjEJr" + "A" * 600 + "=="


def test_redacts_header_dumps_and_token_fragments():
    lines = [f"    x-amz-security-token: {TOKEN}",
             "    Authorization: AWS4-HMAC-SHA256 Credential=ASIAXXXXXXXX/20261110/eu-west-2/kinesisvideo/aws4_request, "
             "SignedHeaders=host, Signature=0123456789abcdef0123456789abcdef",
             TOKEN[200:400],                                    # a fragment on its own line
             "AWS_SESSION_TOKEN=abc AWS_SECRET_ACCESS_KEY=xyz"]
    out = "\n".join(lv.redact(x) for x in lines)
    assert TOKEN[:40] not in out and TOKEN[200:240] not in out
    assert "ASIAXXXXXXXX" not in out and "0123456789abcdef" not in out
    assert "abc" not in out.split("AWS_SESSION_TOKEN=")[1][:4] and "xyz" not in out
    assert "Authorization: AWS4-HMAC-SHA256" in out                # the rest of the line stays readable


def test_publisher_env_scopes_the_kvs_libraries_and_drops_the_credential_endpoint(monkeypatch):
    monkeypatch.setenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI", "/v2/credentials/x")
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/ros/jazzy/lib")
    env = lv.publisher_env({"AWS_ACCESS_KEY_ID": "AK", "AWS_SECRET_ACCESS_KEY": "SK", "AWS_SESSION_TOKEN": "T",
                            "expiration": 1.0})
    assert env["AWS_ACCESS_KEY_ID"] == "AK" and env["AWS_SESSION_TOKEN"] == "T" and "expiration" not in env
    assert "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI" not in env
    assert env["LD_LIBRARY_PATH"] == f"/opt/ros/jazzy/lib:{lv.KVS_ROOT}/lib"      # ROS's own path stays first
    assert env["GST_PLUGIN_PATH"].endswith(f"{lv.KVS_ROOT}/gst")
    assert "alsasink:NONE" in env["GST_PLUGIN_FEATURE_RANK"]


def test_pipeline_has_browser_safe_video_and_the_silent_audio_track():
    p = lv.pipeline_description("robots-sim-live-0", "eu-west-2", 5, 800)
    assert "caps=image/jpeg,framerate=5/1" in p and "jpegdec" in p
    assert "profile=constrained-baseline" in p and "config-interval=-1" in p
    assert "channel-name=robots-sim-live-0" in p and "connect-webrtc=true" in p and "enable-streaming=false" in p
    assert "audiotestsrc wave=silence" in p and p.rstrip().endswith("sink.")

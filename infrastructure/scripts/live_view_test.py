#!/usr/bin/env python3
"""End-to-end check of a run's live video along the browser's path: a throw-away Cognito user asks the API for
viewer credentials of the run's KVS WebRTC slot; a real Chrome (headless, via Playwright) joins the signaling channel
as VIEWER with the same KVS JS SDK the web app uses, negotiates WebRTC with the run's publisher (MASTER) and decodes
frames. Prints frame size and rate; saves a frame as PNG.

    pip install playwright==1.55.0 boto3      # in a scratch venv; uses the installed Google Chrome (channel "chrome")
    (cd web && npm ci)                        # provides the KVS JS SDK bundle
    live_view_test.py [--run-id <runId>] [--frames 40] [--out /tmp/robots-sim-live.png] [--browser chrome|msedge]
    live_view_test.py --run-id <runId> --info-out creds.json        # credentials only (valid 15 min), then:
    live_view_test.py --info-in creds.json

Without --run-id it uses the newest active run that holds a live-view channel. Playwright's bundled Chromium has
no H.264 decoder, so a branded browser channel is required.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import sys
import tempfile
import time
from pathlib import Path

import boto3

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test_api import call  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SDK = ROOT / "web" / "node_modules" / "amazon-kinesis-video-streams-webrtc" / "dist" / "kvs-webrtc.min.js"

PAGE = """<html><body><video id=v autoplay playsinline muted></video><script>%(sdk)s</script><script>
window.result = {frames: 0, log: [], t0: null};
const info = %(info)s;
(async () => {
  const pc = new RTCPeerConnection({iceServers: [{urls: `stun:stun.kinesisvideo.${info.region}.amazonaws.com:443`},
    ...info.iceServers.map(s => ({urls: s.urls, username: s.username, credential: s.credential}))]});
  pc.addTransceiver('video', {direction: 'recvonly'});
  pc.oniceconnectionstatechange = () => window.result.log.push('ice ' + pc.iceConnectionState);
  const v = document.getElementById('v');
  pc.ontrack = (e) => { v.srcObject = e.streams[0]; window.result.log.push('track ' + e.track.kind); };
  const sc = new KVSWebRTC.SignalingClient({channelARN: info.channelArn, channelEndpoint: info.wssEndpoint,
    clientId: 'viewer-test-' + Math.random().toString(36).slice(2, 8), role: KVSWebRTC.Role.VIEWER, region: info.region,
    credentials: {accessKeyId: info.credentials.accessKeyId, secretAccessKey: info.credentials.secretAccessKey,
                  sessionToken: info.credentials.sessionToken}});
  sc.on('open', async () => {
    window.result.log.push('signaling open');
    await pc.setLocalDescription(await pc.createOffer({offerToReceiveVideo: true}));
    sc.sendSdpOffer(pc.localDescription);
  });
  sc.on('sdpAnswer', async (a) => { window.result.log.push('answer'); await pc.setRemoteDescription(a); });
  sc.on('iceCandidate', (c) => pc.addIceCandidate(c));
  sc.on('error', (e) => window.result.log.push('signaling error ' + e));
  pc.onicecandidate = ({candidate}) => { if (candidate) sc.sendIceCandidate(candidate); };
  sc.open();
  const count = () => {
    const r = window.result; r.frames++; r.t0 = r.t0 || performance.now(); r.t = performance.now();
    r.w = v.videoWidth; r.h = v.videoHeight; v.requestVideoFrameCallback(count);
  };
  v.requestVideoFrameCallback(count);
})().catch(e => window.result.log.push('error ' + e));
</script></body></html>"""


def view(info: dict, frames: int, timeout: float, out: str | None, browser: str) -> dict:
    from playwright.sync_api import sync_playwright

    if not SDK.exists():
        raise SystemExit(f"{SDK} is missing: run `npm ci` in web/")
    with tempfile.TemporaryDirectory() as d:
        page_file = Path(d) / "viewer.html"
        page_file.write_text(PAGE % {"sdk": SDK.read_text(), "info": json.dumps(info)})
        with sync_playwright() as p:
            b = p.chromium.launch(channel=browser, args=["--autoplay-policy=no-user-gesture-required"])
            page = b.new_page()
            page.goto(page_file.as_uri())
            t0 = time.time()
            while time.time() - t0 < timeout and page.evaluate("window.result.frames") < frames:
                time.sleep(1)
            r = page.evaluate("window.result")
            if r["frames"] and out:
                page.locator("#v").screenshot(path=out)
            b.close()
        page_file.unlink()                 # it held the viewer credentials
    fps = round((r["frames"] - 1) / ((r["t"] - r["t0"]) / 1000), 1) if r["frames"] > 1 and r["t"] > r["t0"] else None
    return {"frames": r["frames"], "size": [r.get("w"), r.get("h")], "fps": fps, "log": r["log"],
            "saved": out if r["frames"] and out else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--run-id")
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--out", default="/tmp/robots-sim-live.png")
    ap.add_argument("--browser", default="chrome", help="Playwright browser channel with H.264 (chrome, msedge)")
    ap.add_argument("--info-out", help="write the viewer credentials JSON here and exit")
    ap.add_argument("--info-in", help="use viewer credentials from this JSON file instead of signing in")
    a = ap.parse_args()
    if a.info_in:
        res = view(json.loads(Path(a.info_in).read_text()), a.frames, a.timeout, a.out, a.browser)
        print(json.dumps(res))
        return 0 if res["frames"] >= a.frames else 1
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"live-test-{secrets.token_hex(4)}"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS")
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api, run_id = out["ApiUrl"], a.run_id
        if not run_id:
            _, runs = call(api, tok, "GET", "/v1/runs")
            active = [r for r in runs.get("items", []) if r.get("liveChannel") and r.get("status") not in
                      ("succeeded", "failed", "cancelled")]
            if not active:
                print("no active run with a live-view channel")
                return 1
            run_id = active[0]["runId"]
        code, live = call(api, tok, "GET", f"/v1/runs/{run_id}/live")
        if code != 200 or not live.get("liveChannel"):
            print(f"run {run_id} has no live channel: {code} {live}")
            return 1
        code, info = call(api, tok, "GET", f"/v1/live-view/{live['liveChannel']}/credentials")
        if code != 200:
            print(f"viewer credentials: {code} {info}")
            return 1
        if a.info_out:
            Path(a.info_out).write_text(json.dumps(info))
            print(f"viewer credentials for {info['channel']} written to {a.info_out} (valid 15 min)")
            return 0
        print(f"run {run_id}: channel {info['channel']} ({len(info['iceServers'])} TURN servers), joining as VIEWER")
        res = view(info, a.frames, a.timeout, a.out, a.browser)
        print(json.dumps(res))
        return 0 if res["frames"] >= a.frames else 1
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)


if __name__ == "__main__":
    sys.exit(main())

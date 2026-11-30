"""Viewer credentials for a run's live camera stream (Kinesis Video Streams WebRTC).

Each concurrent run gets one KVS signaling channel ("slot") that its control container publishes to as MASTER.
The browser's ``KVSWebRTC.SignalingClient`` SigV4-signs its own WSS connection, so it needs AWS credentials. This
module ``sts:AssumeRole``s a dedicated ``LiveViewViewerRole`` that can only ConnectAsViewer /
DescribeSignalingChannel / GetIceServerConfig / GetSignalingChannelEndpoint on the slot channels, for 15 minutes.
The API's own role and the publisher's MASTER role are never handed out.

The channels and the viewer role come from the fleet stack's config (SSM, ``liveView``), or from the
``LIVE_VIEW_CHANNEL_ARNS`` (``slot=arn,...``) and ``LIVE_VIEW_VIEWER_ROLE_ARN`` variables. Fail-closed: without either,
the endpoint returns 503.
"""
from __future__ import annotations

import os
import uuid
from typing import Any

from . import fleet
from .router import ApiError

_SESSION_SECONDS = 900


def live_view_config() -> tuple[dict[str, str], str | None]:
    """(slot channel name -> ARN, viewer role ARN): explicit variables first, then the fleet config."""
    arns: dict[str, str] = {}
    for pair in os.environ.get("LIVE_VIEW_CHANNEL_ARNS", "").split(","):
        key, _, arn = pair.strip().partition("=")
        if key and arn:
            arns[key] = arn
    role = os.environ.get("LIVE_VIEW_VIEWER_ROLE_ARN")
    if not arns or not role:
        lv = fleet.default().live_view()
        arns, role = dict(lv.get("channels") or {}), lv.get("viewerRoleArn")
    return arns, role


def slot_channels() -> list[str]:
    """The live-view slots a run can be given (sorted, so allocation is deterministic)."""
    return sorted(live_view_config()[0])


def get_live_view_credentials(channel: str) -> dict[str, Any]:
    arns, viewer_role_arn = live_view_config()
    if not arns or not viewer_role_arn:
        raise ApiError(503, "Live view is not configured on this deployment.")
    channel_arn = arns.get(channel)
    if not channel_arn:
        raise ApiError(400, f"Unknown live-view channel '{channel}'")
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    try:
        import boto3  # lazy

        sts = boto3.client("sts")
        creds = sts.assume_role(RoleArn=viewer_role_arn, RoleSessionName=f"live-view-{uuid.uuid4().hex[:12]}",
                                DurationSeconds=_SESSION_SECONDS)["Credentials"]
        c = {"accessKeyId": creds["AccessKeyId"], "secretAccessKey": creds["SecretAccessKey"],
             "sessionToken": creds["SessionToken"], "expiration": creds["Expiration"].isoformat()}
        session = dict(region_name=region, aws_access_key_id=c["accessKeyId"], aws_secret_access_key=c["secretAccessKey"],
                       aws_session_token=c["sessionToken"])
        kvs = boto3.client("kinesisvideo", **session)
        endpoints = kvs.get_signaling_channel_endpoint(
            ChannelARN=channel_arn,
            SingleMasterChannelEndpointConfiguration={"Protocols": ["WSS", "HTTPS"], "Role": "VIEWER"},
        )["ResourceEndpointList"]
        by_proto = {e["Protocol"]: e["ResourceEndpoint"] for e in endpoints}
        if not by_proto.get("WSS") or not by_proto.get("HTTPS"):
            raise ApiError(502, "KVS did not return the expected signaling endpoints.")
        signaling = boto3.client("kinesis-video-signaling", endpoint_url=by_proto["HTTPS"], **session)
        ice = signaling.get_ice_server_config(ChannelARN=channel_arn).get("IceServerList", [])
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001 - clean 502, never a stack trace
        raise ApiError(502, f"Could not reach KVS signaling for '{channel}': {exc}") from exc
    return {"channel": channel, "channelArn": channel_arn, "region": region, "wssEndpoint": by_proto["WSS"],
            "iceServers": [{"urls": s.get("Uris", []), "username": s.get("Username"), "credential": s.get("Password")} for s in ice],
            "role": "VIEWER", "credentials": c}

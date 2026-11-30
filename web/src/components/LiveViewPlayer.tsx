import { useEffect, useRef, useState } from "react";
import { Role, SignalingClient } from "amazon-kinesis-video-streams-webrtc";
import Box from "@cloudscape-design/components/box";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import { api, ApiError } from "../api/client";

type State = "idle" | "connecting" | "live" | "unavailable" | "error";

// Joins one Kinesis Video Streams WebRTC signaling channel as VIEWER and plays the robot camera the run's control
// container publishes as MASTER. Credentials come from GET /v1/live-view/{channel}/credentials: 15-minute STS
// credentials scoped to ConnectAsViewer on the slot channels only.
//
// ``waitingFor``: what the run is doing while the camera can't stream yet (the control container publishes it once
// it is up, before the first episode), e.g. "Simulator (Isaac Sim): Loading the scene". Shown instead of a bare
// "waiting", with the number of connection attempts.
export default function LiveViewPlayer({ channel, active, waitingFor }: { channel: string; active: boolean; waitingFor?: string }) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [state, setState] = useState<State>("idle");
  const [message, setMessage] = useState<string | null>(null);
  const [attempts, setAttempts] = useState(0);

  useEffect(() => {
    if (!active) {
      setState("idle");
      return;
    }
    let cancelled = false;
    let signaling: SignalingClient | null = null;
    let pc: RTCPeerConnection | null = null;
    let retry: ReturnType<typeof setTimeout> | null = null;
    let creds: Awaited<ReturnType<typeof api.liveViewCredentials>> | null = null;
    let credsAt = 0;
    let answered = false;
    // A SINGLE_MASTER channel only delivers our offer if the publisher is connected at that moment; a run starts
    // publishing minutes after launch, so re-offer every 10 s until it answers.
    const RETRY_MS = 10_000;
    const CREDS_MAX_AGE_MS = 10 * 60 * 1000;

    const teardown = () => {
      signaling?.close();
      pc?.close();
      signaling = null;
      pc = null;
    };

    async function connect() {
      setState("connecting");
      setMessage(null);
      setAttempts((n) => n + 1);
      answered = false;
      try {
        if (!creds || Date.now() - credsAt > CREDS_MAX_AGE_MS) {
          creds = await api.liveViewCredentials(channel);
          credsAt = Date.now();
        }
        if (cancelled) return;
        const c = creds;
        pc = new RTCPeerConnection({
          iceServers: [
            { urls: `stun:stun.kinesisvideo.${c.region}.amazonaws.com:443` },
            ...c.iceServers.map((s) => ({ urls: s.urls, username: s.username, credential: s.credential })),
          ],
        });
        pc.addTransceiver("video", { direction: "recvonly" });
        pc.ontrack = (ev) => {
          if (videoRef.current && ev.streams[0]) videoRef.current.srcObject = ev.streams[0];
        };
        signaling = new SignalingClient({
          channelARN: c.channelArn,
          channelEndpoint: c.wssEndpoint,
          clientId: `viewer-${Math.random().toString(36).slice(2, 10)}`,
          role: Role.VIEWER,
          region: c.region,
          credentials: { accessKeyId: c.credentials.accessKeyId, secretAccessKey: c.credentials.secretAccessKey,
            sessionToken: c.credentials.sessionToken },
        });
        signaling.on("open", async () => {
          if (cancelled || !pc || !signaling) return;
          const offer = await pc.createOffer({ offerToReceiveVideo: true });
          await pc.setLocalDescription(offer);
          signaling.sendSdpOffer(pc.localDescription as RTCSessionDescription);
        });
        signaling.on("sdpAnswer", async (answer) => {
          if (cancelled || !pc) return;
          answered = true;
          await pc.setRemoteDescription(answer);
          setState("live");
        });
        signaling.on("iceCandidate", (cand) => {
          if (!cancelled && pc) void pc.addIceCandidate(cand);
        });
        signaling.on("error", () => {
          if (!cancelled) {
            setMessage("Signaling connection error.");
            setState("error");
          }
        });
        pc.onicecandidate = ({ candidate }) => {
          if (candidate && signaling) signaling.sendIceCandidate(candidate);
        };
        signaling.open();
        retry = setTimeout(() => {
          if (cancelled || answered) return;
          teardown();
          void connect();
        }, RETRY_MS);
      } catch (e) {
        if (cancelled) return;
        if (e instanceof ApiError && e.status === 503) setState("unavailable");
        else {
          setMessage(e instanceof Error ? e.message : "Could not start the live view.");
          setState("error");
        }
      }
    }

    setAttempts(0);
    void connect();
    return () => {
      cancelled = true;
      if (retry) clearTimeout(retry);
      teardown();
      if (videoRef.current) videoRef.current.srcObject = null;
    };
  }, [channel, active]);

  return (
    <div>
      <video ref={videoRef} autoPlay playsInline muted aria-label="Live robot camera"
        style={{ width: "100%", maxWidth: 640, background: "#0f141a", borderRadius: 8, display: state === "live" ? "block" : "none" }} />
      {state !== "live" && (
        <Box padding="s">
          {state === "connecting" && (waitingFor ? (
            <SpaceBetween size="xxs">
              <StatusIndicator type="pending">The robot camera streams once the control stack is up, shortly before the first episode.</StatusIndicator>
              <Box variant="small" color="text-body-secondary">Now: {waitingFor}</Box>
            </SpaceBetween>
          ) : (
            <SpaceBetween size="xxs">
              <StatusIndicator type="loading">
                {attempts <= 1 ? "Connecting to the robot camera…" : `Connecting to the robot camera (attempt ${attempts})…`}
              </StatusIndicator>
              {attempts > 1 && <Box variant="small" color="text-body-secondary">
                The camera publisher in the control container hasn't answered yet; the viewer asks again every 10 s.
              </Box>}
            </SpaceBetween>
          ))}
          {state === "idle" && <StatusIndicator type="stopped">Live view inactive</StatusIndicator>}
          {state === "unavailable" && <StatusIndicator type="info">Live video is not configured on this deployment.</StatusIndicator>}
          {state === "error" && <StatusIndicator type="error">{message ?? "Live view unavailable"}</StatusIndicator>}
        </Box>
      )}
    </div>
  );
}

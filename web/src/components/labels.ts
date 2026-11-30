import type { StatusIndicatorProps } from "@cloudscape-design/components/status-indicator";

export const PHASE_LABEL: Record<string, string> = {
  queued: "Waiting for a GPU instance",
  capacity_wait: "Waiting for EC2 capacity",
  provisioning: "Instance ready, starting containers",
  sim_starting: "Starting the simulator",
  sim_ready: "Simulator ready",
  control_ready: "Control stack ready",
  audit: "Checking the robot contract",
  episode: "Running episodes",
  scoring: "Scoring",
  uploading: "Uploading artefacts",
  done: "Done",
  error: "Error",
  cancelled: "Cancelled",
};

export function phaseLabel(phase?: string): string {
  return phase ? (PHASE_LABEL[phase] ?? phase) : "";
}

export function statusType(status: string): StatusIndicatorProps.Type {
  switch (status) {
    case "succeeded":
      return "success";
    case "failed":
      return "error";
    case "cancelled":
      return "stopped";
    case "running":
      return "in-progress";
    case "queued":
    case "waiting":
      return "pending";
    default:
      return "info";
  }
}

const RUN_ID = /^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-/;

/** "20261110-164212-62a788" -> local date/time. */
export function formatRunTime(runId: string): string {
  const m = RUN_ID.exec(runId);
  if (!m) return runId;
  const d = new Date(Date.UTC(+m[1], +m[2] - 1, +m[3], +m[4], +m[5], +m[6]));
  return d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
}

export const TERMINAL = new Set(["succeeded", "failed", "cancelled"]);

// The run's launch timeline: every step between "Start simulation" and the first episode (GPU instance, images,
// packages, Isaac Sim, control stack, contract check), then the episodes. Each step says what it is doing right
// now, how long it has taken, and how long it usually takes. Elapsed times tick locally between API reads.
import { useEffect, useState } from "react";
import Box from "@cloudscape-design/components/box";
import ExpandableSection from "@cloudscape-design/components/expandable-section";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Steps, { type StepsProps } from "@cloudscape-design/components/steps";
import type { Launch, LaunchStep } from "../api/types";

export function formatDuration(s?: number | null): string {
  if (s == null || !Number.isFinite(s)) return "";
  const t = Math.max(0, Math.round(s));
  if (t < 60) return `${t} s`;
  const m = Math.floor(t / 60);
  if (m < 60) return `${m} min ${String(t % 60).padStart(2, "0")} s`;
  return `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min`;
}

const STATUS: Record<LaunchStep["status"], StepsProps.Status> = {
  pending: "pending", active: "loading", done: "success", failed: "error", stopped: "stopped", skipped: "stopped",
};
const STATUS_LABEL: Record<LaunchStep["status"], string> = {
  pending: "Not started", active: "In progress", done: "Done", failed: "Failed", stopped: "Stopped", skipped: "Skipped",
};

/** Seconds since the data was read, re-rendering every second while ``live``. */
export function useTicker(live: boolean, readAt: number): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    setNow(Date.now());
    if (!live) return;
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, [live, readAt]);
  return Math.max(0, (now - readAt) / 1000);
}

function stepTime(s: LaunchStep, since: number): string {
  if (s.status === "done") return s.durationS != null ? formatDuration(s.durationS) : "";
  if (s.status === "active" && s.elapsedS != null) return formatDuration(s.elapsedS + since);
  return "";
}

export default function LaunchTimeline({ launch, readAt, active }: { launch: Launch; readAt: number; active: boolean }) {
  const since = useTicker(active, readAt);
  const steps = launch.steps ?? [];
  if (!steps.length) return null;
  const items: StepsProps.Step[] = steps.map((s) => {
    const time = stepTime(s, since);
    return {
      status: STATUS[s.status],
      statusIconAriaLabel: STATUS_LABEL[s.status],
      header: (
        <SpaceBetween direction="horizontal" size="xs">
          <Box variant="strong">{s.label}</Box>
          {time && <Box color="text-body-secondary">{s.status === "active" ? `· ${time} so far` : `· ${time}`}</Box>}
        </SpaceBetween>
      ),
      details: (s.status === "active" || s.status === "failed" || s.status === "stopped" || s.status === "pending") ? (
        <SpaceBetween size="xxxs">
          {s.status !== "pending" && s.detail && <Box variant="p" color={s.status === "failed" ? "text-status-error" : undefined}>{s.detail}</Box>}
          {(s.status === "active" || s.status === "pending") && s.typical &&
            <Box variant="small" color="text-body-secondary">Usually {s.typical}.</Box>}
        </SpaceBetween>
      ) : undefined,
    };
  });
  const total = launch.elapsedS != null ? formatDuration(launch.elapsedS + (active ? since : 0)) : "";
  const body = <Steps steps={items} ariaLabel="Run launch progress" />;
  if (active) return body;
  return (
    <ExpandableSection headerText={`Launch timeline${total ? ` (${total} in total)` : ""}`} variant="footer">
      {body}
    </ExpandableSection>
  );
}

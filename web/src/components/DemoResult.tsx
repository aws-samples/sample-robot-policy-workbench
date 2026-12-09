// The result of an RL training job for an audience (design §5.11): the progression reel, ours against Isaac Lab's
// pretrained reference on the same evaluation episodes, time and cost, and the way into the simulator.
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ExpandableSection from "@cloudscape-design/components/expandable-section";
import Header from "@cloudscape-design/components/header";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Link from "@cloudscape-design/components/link";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import type { Cost, RlEval, RlMedia, Training } from "../api/types";

export function usd(c?: Cost | null): string {
  if (!c || c.usd == null) return "–";
  const spot = c.spotSavingsUsd ? ` (Spot: $${c.spotSavingsUsd.toFixed(2)} less than on-demand)` : "";
  return `$${c.usd.toFixed(2)}${c.partial ? " (partial)" : ""}${spot}`;
}

function minutes(s?: number | null): string {
  if (s == null) return "–";
  return s < 120 ? `${Math.round(s)} s` : `${(s / 60).toFixed(0)} min`;
}

function evalText(e?: RlEval | null, success?: string | null): string {
  if (e?.tracking_score) {            // a Sprout walking policy scored through its deploy bundle (design §5.15)
    const t = e.tracking_score;
    return `tracking ${t.mean.toFixed(3)} ± ${(t.ci95 ?? 0).toFixed(3)} · ${((e.fall_rate ?? 0) * 100).toFixed(0)} % falls · ${e.episodes} episodes`;
  }
  if (!e || e.mean_return == null) return "–";
  let out = `${e.mean_return.toFixed(1)} ± ${(e.ci95 ?? 0).toFixed(1)}`;
  if (success && e.success_rate != null) out += ` · ${(e.success_rate * 100).toFixed(0)} % ${success === "timeout" ? "full episodes" : success === "lift" ? "lifted" : "succeeded"}`;
  return out;
}

const SUCCESS_LABEL: Record<string, string> = {
  timeout: "Success = the episode ran to its time limit (no fall, pole kept up).",
  lift: "Success = the cube is above 4 cm at the end of the episode.",
  "term:success": "Success = the task's success condition ended the episode (the hand reached the target pose).",
};

export default function DemoResult({ t, simulate, onSimulate, onRecordDemo }: { t: Training; simulate?: string | null; onSimulate?: () => void;
  onRecordDemo?: (force?: boolean) => void | Promise<void> }) {
  const m: RlMedia | null | undefined = t.media;
  if (!m) return null;
  const ev = m.evaluation;
  const urls = m.urls ?? {};
  const trainS = t.result?.trainSeconds ?? null;
  const reelRows = m.reel.map((r, i) => ({ ...r, url: urls.reel_clips?.[i] ?? null }));
  const robot = ev?.robot;
  const walking = !!ev?.ours?.tracking_score;          // a Sprout walking policy: no reel, scored by tracking (design §5.15)
  const terrains = Object.entries(ev?.terrains ?? {});
  const demo = t.demo;
  const recording = demo?.status === "running" || demo?.status === "waiting";
  const noClip = !urls.reel && !urls.final;
  // a clip is rendered on demand from the trained policy when the recipe's trainer supports it (the API's capabilities)
  const canRecord = !!t.capabilities?.includes("demo") && t.status === "succeeded" && !!onRecordDemo;
  return (
    <Container header={<Header variant="h2"
      description={walking
        ? (t.recipe?.endsWith("_example")
          ? "Fauna's shipped policy, exported through its deploy bundle and scored on robots-sim's evaluation episodes (it was trained elsewhere, for 20,000 iterations)."
          : `A walking policy trained for ${(t.result?.iterationsDone ?? t.iterations ?? 0).toLocaleString()}${t.result?.iterationsDone != null && t.iterations && Number(t.result.iterationsDone) < t.iterations ? ` of ${t.iterations.toLocaleString()}` : ""} iterations on ${t.instanceType}, exported through its deploy bundle and scored on the evaluation episodes.`)
        : `What the policy learned in ${(t.iterations ?? 0).toLocaleString()} iterations on ${t.instanceType}, played from the same start state at each stage of training.`}
      actions={noClip && canRecord
        ? <Button variant="primary" iconName="video-on" loading={recording} loadingText="Recording the demo" onClick={() => onRecordDemo?.(false)}>Record Demo</Button>
        : simulate ? <Button variant="primary" onClick={onSimulate}>Run it in the simulator</Button> : undefined}>
      Demo result</Header>}>
      <SpaceBetween size="l">
        <ColumnLayout columns={2} variant="text-grid">
          <Box>
            {(urls.reel ?? (walking ? urls.final : null))
              ? <SpaceBetween size="xs">
                <video src={(urls.reel ?? urls.final)!} controls muted playsInline style={{ width: "100%", borderRadius: 8, background: "#000" }} />
                {walking && !urls.reel && (
                  <Box variant="small" color="text-body-secondary">
                    A 10 s demo: the robot is commanded to stand, walk forward, walk and turn, step sideways and walk forward, inside the
                    evaluation's command ranges{demo?.movedM != null ? `; it moved ${demo.movedM.toFixed(1)} m` : ""}.{" "}
                    {demo?.note && <StatusIndicator type="warning">{demo.note}</StatusIndicator>}{" "}
                    {canRecord && (recording
                      ? <StatusIndicator type="in-progress">Recording again</StatusIndicator>
                      : <Button variant="inline-link" onClick={() => onRecordDemo?.(true)}>Record again</Button>)}
                  </Box>)}
              </SpaceBetween>
              : <Box color="text-status-inactive">{walking ? (recording
                ? `Recording the demo${demo?.status === "waiting" ? ` (waiting for an instance: ${demo.waitingReason ?? "all are busy"})` : demo?.message ? `: ${demo.message.replace(/\.$/, "")}` : ""}. It appears here when it is done (about 10 to 20 minutes); you can leave the page.`
                : demo?.status === "failed" ? `The demo could not be recorded: ${demo.failureReason ?? "unknown reason"}. Record Demo tries again.`
                : canRecord ? "No demo video yet. Record Demo renders one from the trained policy; the scores below do not depend on it."
                : "No demo video for this job; a walking policy is also shown by its scores here.") : `No reel was produced${m.errors.length ? " (see the notes below)" : ""}.`}</Box>}
          </Box>
          <KeyValuePairs columns={1} items={[
            { label: "Ours (evaluation episodes)", value: <Box fontSize="heading-l">{evalText(ev?.ours, ev?.success)}</Box> },
            ...(walking && !m.reference?.available ? [] : [{ label: m.reference?.kind === "shipped" ? "Fauna's shipped policy" : "Isaac Lab pretrained", value: m.reference?.available && !m.reference.unreliable
              ? <Box fontSize="heading-m">{evalText(ev?.reference, ev?.success)}</Box>
              : <Box color="text-status-inactive">{m.reference?.note ?? "not requested by the recipe"}</Box> }]),
            ...terrains.map(([name, e]) => ({ label: `Ours on ${name} terrain`, value: <Box fontSize="heading-m">{evalText(e, null)}</Box> })),
            ...(walking && ev?.newton ? [{ label: "Second physics engine (Newton)", value: <Box color="text-status-inactive">{evalText(ev.newton, null)}: an example for comparison, not a score</Box> }] : []),
            ...(walking && trainS == null ? [] : [{ label: "Training time", value: minutes(trainS) }]),
            { label: "Cost of this job", value: <span title={t.cost?.basis}>{usd(t.cost)}</span> },
          ]} />
        </ColumnLayout>
        {ev && (
          <Box variant="small" color="text-body-secondary">
            {walking
              ? `Tracking score ± 95 % interval over ${ev.ours?.episodes ?? ev.episodes} seeded 20 s episodes (commands change every 5 s, two pushes): the share of control steps within 0.25 m/s and 0.35 rad/s of the command, zero after a fall. Every policy meets the same episodes (seed ${ev.seed}).`
              : `Mean return ± 95 % interval over ${ev.episodes} episodes, one per environment, all policies from seed ${ev.seed}.`}
            {ev.success ? ` ${SUCCESS_LABEL[ev.success] ?? ""}` : ""}
          </Box>
        )}
        {!(walking && reelRows.length === 0) && <Table variant="embedded" header={<Header variant="h3">Progression</Header>} items={reelRows} trackBy="iteration"
          columnDefinitions={[
            { id: "it", header: "Iteration", cell: (r) => `${(r.iteration + 1).toLocaleString()} / ${(r.of ?? t.iterations ?? 0).toLocaleString()}` },
            { id: "ret", header: "Mean return", cell: (r) => r.eval?.mean_return != null ? `${r.eval.mean_return.toFixed(1)} ± ${(r.eval.ci95 ?? 0).toFixed(1)}` : "–" },
            { id: "succ", header: "Success", cell: (r) => r.eval?.success_rate != null ? `${(r.eval.success_rate * 100).toFixed(0)} %` : "–" },
            { id: "end", header: "Episodes ended by", cell: (r) => r.eval?.terminations
              ? Object.entries(r.eval.terminations).filter(([, n]) => n > 0).map(([k, n]) => `${k} ${n}`).join(", ") || "–" : "–" },
            { id: "clip", header: "Clip", cell: (r) => r.url ? <Link external href={r.url}>play</Link> : "–" },
          ]} />}
        <SpaceBetween direction="horizontal" size="m">
          {urls.final && <Link external href={urls.final}>Final policy clip</Link>}
          {urls.reference && <Link external href={urls.reference}>Isaac Lab pretrained clip</Link>}
          {(urls.train ?? []).map((u, i) => u ? <Link key={u} external href={u}>Training clip {i + 1}</Link> : null)}
        </SpaceBetween>
        {robot && (robot.usd || robot.missing_camera_parents) && (
          <Box variant="small">
            <StatusIndicator type={robot.matches_package === false || (robot.missing_camera_parents ?? []).length ? "error" : "success"}>
              {robot.matches_package === false ? "The task's robot is not the robot package's"
                : robot.equivalent_asset ? `Same robot as the simulator (Isaac Lab trains on its simplified ${robot.equivalent_asset})` : "Same robot as the simulator"}
            </StatusIndicator>{" "}
            <span title={robot.usd}>{robot.library_asset ?? robot.usd?.split("/").slice(-2).join("/")}</span>
            {(robot.camera_parents ?? []).length ? ` · cameras on ${robot.camera_parents!.join(", ")}` : ""}
          </Box>
        )}
        {m.errors.length > 0 && (
          <ExpandableSection headerText={`Notes (${m.errors.length})`}>
            <Alert type="warning">{m.errors.map((e) => <div key={e}>{e}</div>)}</Alert>
          </ExpandableSection>
        )}
      </SpaceBetween>
    </Container>
  );
}

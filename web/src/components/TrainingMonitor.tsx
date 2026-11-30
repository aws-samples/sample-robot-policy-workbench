// Training observability (design §5.10): what a training job's stage is doing, from GET /v1/trainings/{id}/monitor.
// Health findings first, then progress, the training curves (loss, gradient norm, learning rate), throughput, the
// instance's GPU/CPU/memory, the SageMaker timeline and the trainer's own phases, the dataset check, checkpoints, the
// held-out evaluation of every evaluated checkpoint (overall and per joint), and the log tail.
import { useCallback, useEffect, useRef, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import BarChart from "@cloudscape-design/components/bar-chart";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ExpandableSection from "@cloudscape-design/components/expandable-section";
import Header from "@cloudscape-design/components/header";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import LineChart from "@cloudscape-design/components/line-chart";
import Link from "@cloudscape-design/components/link";
import ProgressBar from "@cloudscape-design/components/progress-bar";
import SegmentedControl from "@cloudscape-design/components/segmented-control";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { MetricsPoint, Training, TrainingMonitor as Monitor } from "../api/types";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export function dur(s?: number | null): string {
  if (s == null) return "–";
  if (s < 90) return `${Math.round(s)} s`;
  if (s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
const gb = (b: number) => `${(b / 1e9).toFixed(2)} GB`;
const clock = (t?: number | null) => (t ? new Date(t * 1000).toLocaleTimeString() : "–");
const num = (v: number | null | undefined, d = 3) => (v == null ? "–" : Math.abs(v) < 1e-3 && v !== 0 ? v.toExponential(1) : v.toFixed(d));

type Key = keyof MetricsPoint;
function seriesOf(points: MetricsPoint[], key: Key, title: string) {
  return { title, type: "line" as const,
    data: points.filter((p) => typeof p[key] === "number" && Number.isFinite(p[key] as number)).map((p) => ({ x: p.step, y: p[key] as number })) };
}

function StepChart({ points, keys, yTitle, height = 180 }: { points: MetricsPoint[]; keys: [Key, string][]; yTitle: string; height?: number }) {
  const series = keys.map(([k, t]) => seriesOf(points, k, t)).filter((s) => s.data.length);
  return (
    <LineChart series={series} xScaleType="linear" xTitle="step" yTitle={yTitle} height={height} hideFilter
      empty={<Box textAlign="center" color="inherit">No points yet</Box>}
      i18nStrings={{ xTickFormatter: (x) => (x >= 1000 ? `${(x as number) / 1000}k` : String(x)) }}
      ariaLabel={yTitle} />
  );
}

function HardwareChart({ hw, start }: { hw: Record<string, [number, number][]>; start: number }) {
  const names: [string, string][] = [["GPUUtilization", "GPU"], ["GPUMemoryUtilization", "GPU memory"],
    ["MemoryUtilization", "Memory"], ["DiskUtilization", "Disk"]];
  const series = names.filter(([n]) => hw[n]?.length).map(([n, title]) => ({
    title, type: "line" as const, data: hw[n].map(([t, v]) => ({ x: (t - start) / 60, y: v })) }));
  const cpu = hw.CPUUtilization?.length ? [{ title: "CPU (% of one vCPU)", type: "line" as const,
    data: hw.CPUUtilization.map(([t, v]) => ({ x: (t - start) / 60, y: v })) }] : [];
  return (
    <ColumnLayout columns={2}>
      <LineChart series={series} xScaleType="linear" xTitle="minutes since the job started" yTitle="%" height={180}
        yDomain={[0, 100]} hideFilter empty={<Box textAlign="center">No host metrics yet (published every minute)</Box>}
        ariaLabel="GPU, memory and disk utilisation" />
      <LineChart series={cpu} xScaleType="linear" xTitle="minutes since the job started" yTitle="%" height={180}
        hideFilter empty={<Box textAlign="center">No host metrics yet</Box>} ariaLabel="CPU utilisation" />
    </ColumnLayout>
  );
}

function LogTail({ trainingId, stage, live }: { trainingId: string; stage: string; live: boolean }) {
  const [open, setOpen] = useState(false);
  const [lines, setLines] = useState<{ t: number; message: string }[] | null>(null);
  const [url, setUrl] = useState<string | undefined>();
  const [error, setError] = useState<string | null>(null);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => { if (box.current) box.current.scrollTop = box.current.scrollHeight; }, [lines]);   // newest at the bottom
  const load = useCallback(() => {
    api.trainingLogs(trainingId, stage, 300).then((r) => { setLines(r.lines); setUrl(r.logsUrl); setError(null); })
      .catch((e) => setError(errText(e)));
  }, [trainingId, stage]);
  useEffect(() => {
    if (!open) return;
    load();
    if (!live) return;
    const t = setInterval(load, 20000);
    return () => clearInterval(t);
  }, [open, load, live]);
  return (
    <ExpandableSection variant="container" expanded={open} onChange={({ detail }) => setOpen(detail.expanded)}
      headerText="Log tail" headerDescription="The last 300 lines of the job's log (progress bars left out)"
      headerActions={open ? <SpaceBetween direction="horizontal" size="xs">
        <Button iconName="refresh" ariaLabel="Refresh the log" onClick={load} />
        {url && <Button iconName="external" href={url} target="_blank">CloudWatch</Button>}
      </SpaceBetween> : undefined}>
      {error && <Alert type="error">{error}</Alert>}
      {!lines && !error && <Spinner />}
      {lines && (
        <div ref={box} style={{ maxHeight: 420, overflow: "auto", background: "#0f141a", color: "#d1d5db", padding: 12, borderRadius: 8 }}>
          <pre style={{ margin: 0, fontSize: 12, lineHeight: 1.45, whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
            {lines.length ? lines.map((l) => `${clock(l.t)}  ${l.message}`).join("\n") : "(no log yet)"}
          </pre>
        </div>
      )}
    </ExpandableSection>
  );
}

export default function TrainingMonitor({ t }: { t: Training }) {
  const ran = (["smoke", "train", "stage"] as const).filter((s) => t.stages[s]);
  const [stage, setStage] = useState<string>(t.stage && t.stages[t.stage] ? t.stage : ran.includes("train") ? "train" : ran[0] ?? "train");
  const [m, setM] = useState<Monitor | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const live = t.stage === stage && t.status === "running";
  const load = useCallback(() => {
    setBusy(true);
    api.trainingMonitor(t.trainingId, stage).then((x) => { setM(x); setError(null); }).catch((e) => setError(errText(e)))
      .finally(() => setBusy(false));
  }, [t.trainingId, stage]);
  useEffect(() => {
    setM(null);
    load();
    if (!live) return;
    const timer = setInterval(load, 30000);
    return () => clearInterval(timer);
  }, [load, live]);
  useEffect(() => { if (t.stage && t.stages[t.stage]) setStage(t.stage); }, [t.stage]);   // follow the job to its next stage
  if (!ran.length) return null;
  const job = m?.job;
  const pts = m?.series ?? [];
  const p = m?.progress;
  const evals = m?.evals ?? [];
  const lastEval = evals.length ? evals[evals.length - 1] : undefined;
  return (
    <Container header={<Header variant="h2" description="Live from SageMaker, CloudWatch Logs and metrics, and the checkpoints in S3; refreshed every 30 s while the stage runs."
      actions={<SpaceBetween direction="horizontal" size="xs">
        <SegmentedControl selectedId={stage} onChange={({ detail }) => setStage(detail.selectedId)}
          options={(t.kind === "component" ? ["train"] as const : ["stage", "smoke", "train"] as const).map((s) => ({ id: s, text: { stage: "Stage weights", smoke: "Smoke test", train: "Train" }[s], disabled: !t.stages[s] }))} />
        <Button iconName="refresh" ariaLabel="Refresh the monitoring" loading={busy} onClick={load} />
      </SpaceBetween>}>Monitoring</Header>}>
      {error && <Alert type="error">{error}</Alert>}
      {!m && !error && <Spinner size="large" />}
      {m && !m.available && <Box color="text-status-inactive">This stage has not started.</Box>}
      {m?.available && (
        <SpaceBetween size="l">
          {!!m.health?.length && (
            <SpaceBetween size="xs">
              {m.health.map((h) => <Alert key={h.code + h.message} type={h.level === "error" ? "error" : h.level === "warning" ? "warning" : "info"}>{h.message}</Alert>)}
            </SpaceBetween>
          )}
          {m.health && !m.health.length && pts.length > 0 && <StatusIndicator type="success">No problems found in the metrics, logs and evaluations</StatusIndicator>}
          {p && (
            <ProgressBar value={p.pct ?? 0} label={`${t.kind === "rl" ? "Iteration" : "Step"} ${p.step.toLocaleString()} of ${p.total.toLocaleString()}`}
              description={`${p.rate ? `${p.rate.toFixed(2)} ${t.kind === "rl" ? "iterations" : "steps"}/s` : "rate unknown"}${p.etaS ? ` · ETA ${dur(p.etaS)}` : ""}${p.lastPointAgeS != null && live ? ` · last update ${dur(p.lastPointAgeS)} ago` : ""}`}
              additionalInfo={pts.length && t.kind === "rl" ? `mean reward ${num(pts[pts.length - 1].reward, 2)} · value loss ${num(pts[pts.length - 1].loss)}` : pts.length ? `loss ${num(pts[pts.length - 1].loss)} · gradient norm ${num(pts[pts.length - 1].grad_norm)} · learning rate ${num(pts[pts.length - 1].lr)}` : undefined} />
          )}
          {job && (
            <KeyValuePairs columns={4} items={[
              { label: "SageMaker status", value: `${job.status} · ${job.secondaryStatus}` },
              { label: "Instance", value: `${job.instanceType}${job.spot ? " (Spot)" : ""}` },
              { label: "Elapsed / limit", value: `${dur(job.elapsedS)} / ${dur(job.maxRuntimeS)}${job.remainingS != null ? ` (${dur(job.remainingS)} left)` : ""}` },
              { label: "Billable", value: job.billableS != null ? `${dur(job.billableS)}${job.spotSavingsPct != null ? ` (Spot saved ${job.spotSavingsPct} %)` : ""}` : "while running: elapsed" },
            ]} />
          )}
          {t.kind === "rl" ? (
            <ColumnLayout columns={2}>
              <Box><Box variant="h4">Mean reward</Box><StepChart points={pts} keys={[["reward", "mean reward"]]} yTitle="reward" /></Box>
              <Box><Box variant="h4">Mean episode length</Box><StepChart points={pts} keys={[["ep_len", "steps"]]} yTitle="steps" /></Box>
              <Box><Box variant="h4">Value-function loss</Box><StepChart points={pts} keys={[["loss", "value loss"]]} yTitle="loss" /></Box>
              <Box><Box variant="h4">Velocity tracking error</Box><StepChart points={pts} keys={[["error_vel_xy", "xy (m/s)"]]} yTitle="m/s" /></Box>
              <Box><Box variant="h4">Fall rate (body contact terminations)</Box><StepChart points={pts} keys={[["body_contact", "share of episodes"]]} yTitle="share" /></Box>
              <Box><Box variant="h4">Simulation throughput</Box><StepChart points={pts} keys={[["env_steps_per_s", "environment steps/s"]]} yTitle="steps/s" /></Box>
            </ColumnLayout>
          ) : (
          <ColumnLayout columns={2}>
            <Box><Box variant="h4">Loss</Box><StepChart points={pts} keys={[["loss", "training loss"]]} yTitle="loss" /></Box>
            <Box><Box variant="h4">Gradient norm</Box><StepChart points={pts} keys={[["grad_norm", "gradient norm"]]} yTitle="norm" /></Box>
            <Box><Box variant="h4">Learning rate</Box><StepChart points={pts} keys={[["lr", "learning rate"]]} yTitle="lr" /></Box>
            <Box><Box variant="h4">Time per step</Box><StepChart points={pts} keys={[["update_s", "compute (update)"], ["data_s", "data loading"]]} yTitle="seconds" /></Box>
            <Box><Box variant="h4">Throughput</Box><StepChart points={pts} keys={[["rate", "steps/s"]]} yTitle="steps/s" /></Box>
            <Box><Box variant="h4">GPU memory allocated</Box><StepChart points={pts} keys={[["gpu_mem_gb", "GB"]]} yTitle="GB" /></Box>
          </ColumnLayout>
          )}
          {job?.startedAt && <Box><Box variant="h4">Instance (SageMaker host metrics)</Box><HardwareChart hw={m.hardware ?? {}} start={job.startedAt} /></Box>}
          <ColumnLayout columns={2}>
            <Table variant="embedded" header={<Header variant="h3" description="SageMaker's own record of the job">Job timeline</Header>}
              items={job?.transitions ?? []} trackBy={(x) => `${x.status}-${x.start}`} wrapLines
              columnDefinitions={[
                { id: "s", header: "Status", cell: (x) => x.status },
                { id: "m", header: "Message", cell: (x) => x.message ?? "–" },
                { id: "a", header: "From", cell: (x) => clock(x.start) },
                { id: "d", header: "Duration", cell: (x) => dur(x.durationS) },
              ]} />
            <Table variant="embedded" header={<Header variant="h3" description="The trainer's own sections, from its log">Inside the job</Header>}
              items={m.phases ?? []} trackBy="label" wrapLines empty={<Box>No section logged yet</Box>}
              columnDefinitions={[
                { id: "l", header: "Phase", cell: (x) => x.label },
                { id: "a", header: "From", cell: (x) => clock(x.t) },
                { id: "d", header: "Duration", cell: (x) => dur(x.durationS) },
              ]} />
          </ColumnLayout>
          <Table variant="embedded" header={<Header variant="h3" counter={`(${evals.length})`}
            description="Mean absolute joint error on the held-out episodes, per evaluated checkpoint, against a robot that holds still (below 1.0 beats it). A rising error over later checkpoints means overfitting.">Held-out evaluation</Header>}
            items={evals} trackBy="checkpoint" empty={<Box>Evaluated when the stage's training finishes</Box>}
            columnDefinitions={[
              { id: "c", header: "Checkpoint", cell: (e) => (e.step != null ? `step ${e.step.toLocaleString()}` : e.checkpoint) },
              { id: "r", header: "vs hold still", cell: (e) => <b>{e.ratio != null ? `${e.ratio.toFixed(3)}×` : "–"}</b> },
              { id: "m", header: "Error (motor units)", cell: (e) => `${num(e.mae, 2)} (hold ${num(e.hold, 2)})` },
              { id: "j", header: "Joints better than holding still", cell: (e) => `${e.joints.filter((j) => j.ratio != null && j.ratio < 1).length}/${e.joints.length}` },
              { id: "e", header: "Episodes", cell: (e) => e.episodes?.join(", ") ?? "–" },
            ]} />
          {lastEval && lastEval.joints.length > 0 && (
            <Box>
              <Box variant="h4">Per joint, {lastEval.step != null ? `step ${lastEval.step.toLocaleString()}` : lastEval.checkpoint}</Box>
              <BarChart height={200} hideFilter xScaleType="categorical" yTitle="mean absolute error" ariaLabel="Per-joint held-out error"
                series={[{ title: "model", type: "bar", data: lastEval.joints.map((j) => ({ x: j.name, y: j.mae })) },
                  { title: "hold still", type: "bar", data: lastEval.joints.map((j) => ({ x: j.name, y: j.hold ?? 0 })) }]} />
            </Box>
          )}
          <ColumnLayout columns={2}>
            <Table variant="embedded" header={<Header variant="h3" counter={`(${m.checkpoints?.length ?? 0})`} description="Mirrored to S3 as they are written; the newest 3 are kept">Checkpoints</Header>}
              items={m.checkpoints ?? []} trackBy="name" empty={<Box>No checkpoint yet</Box>}
              columnDefinitions={[
                { id: "s", header: "Step", cell: (c) => c.step.toLocaleString() },
                { id: "b", header: "Size", cell: (c) => gb(c.bytes) },
                { id: "w", header: "Complete", cell: (c) => <StatusIndicator type={c.weights && c.optimizerState ? "success" : "in-progress"}>{c.weights && c.optimizerState ? "weights + optimiser" : "uploading"}</StatusIndicator> },
                { id: "t", header: "Written", cell: (c) => clock(c.modified) },
              ]} />
            <Table variant="embedded" header={<Header variant="h3" description="Run by the trainer on the dataset before training">Dataset check</Header>}
              items={m.datasetCheck ?? []} trackBy="message" wrapLines empty={<Box>Not run yet</Box>}
              columnDefinitions={[
                { id: "l", header: "", width: 90, cell: (c) => <StatusIndicator type={c.level === "OK" ? "success" : c.level === "WARN" ? "warning" : "error"}>{c.level}</StatusIndicator> },
                { id: "m", header: "Check", cell: (c) => c.message },
              ]} />
          </ColumnLayout>
          {!!m.errors?.length && (
            <ExpandableSection headerText={`Errors in the log (${m.errors.length})`}>
              <pre style={{ fontSize: 12, whiteSpace: "pre-wrap" }}>{m.errors.map((e) => `${clock(e.t)}  ${e.message}`).join("\n")}</pre>
            </ExpandableSection>
          )}
          <LogTail trainingId={t.trainingId} stage={stage} live={live} />
          {t.stages[stage as "train"]?.consoleUrl && (
            <Box variant="small">More in the <Link external href={t.stages[stage as "train"]!.consoleUrl!}>SageMaker console</Link> (metrics train:loss, train:grad_norm, ... are also in CloudWatch).</Box>
          )}
        </SpaceBetween>
      )}
    </Container>
  );
}

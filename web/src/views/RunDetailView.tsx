import { useCallback, useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import BreadcrumbGroup from "@cloudscape-design/components/breadcrumb-group";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import Header from "@cloudscape-design/components/header";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Link from "@cloudscape-design/components/link";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { Catalog, Episode, EpisodeArtifacts, LiveStatus, RunDetail } from "../api/types";
import ChatPanel from "../components/ChatPanel";
import LaunchTimeline, { formatDuration, useTicker } from "../components/LaunchTimeline";
import LiveViewPlayer from "../components/LiveViewPlayer";
import { formatRunTime, phaseLabel, statusType, TERMINAL } from "../components/labels";
import { go } from "../nav";
import { displayName } from "../useCatalog";

const ARTIFACT_LABEL: Record<string, string> = {
  video: "Robot camera (MP4)", trajectory: "Trajectory plot", trace: "Ground-truth trace (JSONL)", mcap: "ROS 2 recording (MCAP)",
  controller_log: "Control stack log", director: "Overhead view (MP4)", nav2_log: "Nav2 log", verdict: "Verdict (JSON)", transcript: "Agent transcript (JSONL)",
};

function LivePanel({ runId, waitingFor }: { runId: string; waitingFor?: string }) {
  const [live, setLive] = useState<LiveStatus | null>(null);
  useEffect(() => {
    let stop = false;
    const tick = () => api.live(runId).then((l) => !stop && setLive(l)).catch(() => undefined);
    tick();
    const t = setInterval(tick, 3000);
    return () => { stop = true; clearInterval(t); };
  }, [runId]);
  if (!live?.active) return null;
  return (
    <Container header={<Header variant="h2" description={live.episodeId ? `Episode ${live.episodeId}` : phaseLabel(live.phase)}>Live view</Header>}>
      {live.liveChannel
        ? <LiveViewPlayer channel={live.liveChannel} active waitingFor={waitingFor} />
        : <Box color="text-status-inactive">No live video for this run (live view was off, or every live-view channel was in use when it started).</Box>}
    </Container>
  );
}

function ManipulationDetail({ ep }: { ep: Episode }) {
  const v = ep.verdict;
  const items = new Map((v?.items ?? []).map((i) => [i.name, i]));
  return (
    <ColumnLayout columns={2}>
      <Table
        variant="embedded"
        header={<Header variant="h3">Objects</Header>}
        items={ep.instance.objects ?? []}
        columnDefinitions={[
          { id: "n", header: "Object", cell: (o) => o.name },
          { id: "xyz", header: "Start (x, y)", cell: (o) => `${o.xyz[0].toFixed(3)}, ${o.xyz[1].toFixed(3)}` },
          { id: "r", header: "Result", cell: (o) => { const i = items.get(o.name); if (!v) return "–"; if (!i) return "container";
            return i.inContainerAtEnd ? "in place" : i.everInContainer ? "placed, then moved out" : "not placed"; } },
        ]}
      />
      <KeyValuePairs
        columns={2}
        items={[
          { label: "Status", value: <StatusIndicator type={statusType(ep.status)}>{ep.status}</StatusIndicator> },
          { label: "Items in place", value: v ? `${v.itemsInContainer} / ${v.itemsTotal} (at most ${v.itemsPeak} at once)` : "–" },
          { label: "Arm at rest at the end", value: v ? (v.endedAtRest ? "yes" : "no") : "–" },
          { label: "Simulated time", value: v ? `${v.episodeSimS} s` : "–" },
          { label: "Ended by", value: v?.endReason ?? "–" },
          { label: "Timeout", value: `${ep.instance.timeout_s} s` },
        ]}
      />
    </ColumnLayout>
  );
}

function EpisodePanel({ runId, ep }: { runId: string; ep: Episode }) {
  const [art, setArt] = useState<EpisodeArtifacts | null>(null);
  useEffect(() => {
    setArt(null);
    if (ep.artifacts && Object.keys(ep.artifacts).length) api.episodeArtifacts(runId, ep.itemId).then(setArt).catch(() => undefined);
  }, [runId, ep.itemId, ep.artifacts && Object.keys(ep.artifacts).join(",")]);
  const v = ep.verdict;
  const reached = new Map((v?.waypoints ?? []).map((w) => [w.name, w]));
  return (
    <Container header={<Header variant="h2" description={ep.instance.instruction}>{`Episode ${ep.itemId}`}</Header>}>
      <SpaceBetween size="l">
        {v && (
          v.mode === "manipulation" ? (
            <Alert type={v.success ? "success" : "error"} header={v.success ? "Succeeded (ground truth)" : "Failed (ground truth)"}>
              {v.failureReason ?? `All ${v.itemsTotal} items placed and the arm back at rest in ${v.durationS} s simulated time.`}
            </Alert>
          ) : v.mode === "session" ? (
            <Alert type={v.success ? "success" : "error"} header={v.success ? "Session ended safely (ground truth)" : "Safety incident (ground truth)"}>
              {v.failureReason ?? `No collision or fall in ${v.episodeSimS} s of simulated time, ${v.pathLengthM} m driven.`}
              {v.visited && ` Places reached: ${v.visited.length ? v.visited.map((x) => x.name).join(", ") : "none"}.`}
            </Alert>
          ) : (
          <Alert type={v.success ? "success" : "error"} header={v.success ? "Succeeded (ground truth)" : "Failed (ground truth)"}>
            {v.failureReason ?? `All ${v.waypointsTotal} waypoints reached in ${v.durationS} s simulated time.`}
            {v.claimConsistent === false && " The control stack's own claim disagrees with ground truth."}
          </Alert>
          )
        )}
        {!v && ep.failureReason && <Alert type="error">{ep.failureReason}</Alert>}
        {ep.instance.kind === "manipulation" ? <ManipulationDetail ep={ep} /> : <ColumnLayout columns={2}>
          {ep.instance.waypoints.length === 0 ? <Box color="text-status-inactive">Operator session: no fixed waypoints.</Box> : <Table
            variant="embedded"
            header={<Header variant="h3">Waypoints</Header>}
            items={ep.instance.waypoints}
            columnDefinitions={[
              { id: "n", header: "Location", cell: (w) => w.name },
              { id: "xy", header: "Target (x, y)", cell: (w) => `${w.x.toFixed(1)}, ${w.y.toFixed(1)}` },
              { id: "t", header: "Reached at", cell: (w) => { const r = reached.get(w.name); return r?.t != null ? `${r.t} s (±${r.error_m} m)` : v ? "not reached" : "–"; } },
            ]}
          />}
          <KeyValuePairs
            columns={2}
            items={[
              { label: "Status", value: <StatusIndicator type={statusType(ep.status)}>{ep.status}</StatusIndicator> },
              { label: "Start pose", value: `${ep.instance.start.x.toFixed(2)}, ${ep.instance.start.y.toFixed(2)}, ${Math.round((ep.instance.start.yaw * 180) / Math.PI)}°` },
              { label: "Path length", value: v ? `${v.pathLengthM} m` : "–" },
              { label: "Simulated time", value: v ? `${v.episodeSimS} s` : "–" },
              { label: "Min clearance", value: v?.minClearanceM != null ? `${v.minClearanceM} m` : "–" },
              { label: "Collisions / falls", value: v ? `${v.collisions} / ${v.falls}` : "–" },
              { label: "Controller claim", value: v?.controllerClaim ?? "–" },
              { label: "Timeout", value: `${ep.instance.timeout_s} s` },
            ]}
          />
        </ColumnLayout>}
        {art && (
          <SpaceBetween size="m">
            <ColumnLayout columns={2}>
              {art.urls.video && <video controls src={art.urls.video} style={{ width: "100%", borderRadius: 8 }} aria-label="Robot camera recording" />}
              {art.urls.trajectory && <img src={art.urls.trajectory} alt="Ground-truth trajectory over the map" style={{ width: "100%", borderRadius: 8 }} />}
            </ColumnLayout>
            <SpaceBetween direction="horizontal" size="m">
              {Object.entries(art.urls).map(([k, url]) => (
                <Link key={k} href={url} external>{ARTIFACT_LABEL[k] ?? k}</Link>
              ))}
            </SpaceBetween>
          </SpaceBetween>
        )}
      </SpaceBetween>
    </Container>
  );
}

export default function RunDetailView({ runId, catalog }: { runId: string; catalog: Catalog | null }) {
  const [run, setRun] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [readAt, setReadAt] = useState(() => Date.now());

  const refresh = useCallback(() => {
    api.getRun(runId).then((r) => { setRun(r); setReadAt(Date.now()); setError(null); })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [runId]);
  const active = run ? !TERMINAL.has(run.status) : true;
  const since = useTicker(active, readAt);
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, active ? 4000 : 30000);
    return () => clearInterval(t);
  }, [refresh, active]);
  useEffect(() => {
    if (run && !selected) setSelected(run.episodes.find((e) => e.status === "running")?.itemId ?? run.episodes[0]?.itemId ?? null);
  }, [run, selected]);

  const act = async (fn: () => Promise<RunDetail>) => {
    setBusy(true);
    try { setRun(await fn()); } catch (e) { setError(e instanceof Error ? e.message : String(e)); } finally { setBusy(false); }
  };

  const m = run?.metrics;
  const ep = run?.episodes.find((e) => e.itemId === selected);
  const current = run?.launch?.current;
  const launching = active && !!current && current.id !== "episodes";
  // what the camera stream waits for (it starts with the control stack, before the first episode)
  const waitingFor = launching && current ? `${current.label}: ${current.detail ?? "in progress"}` : undefined;
  // LeRobot export: a finished run of a robot that exports datasets, recorded with what the export reads
  const dsSpec = catalog?.robots.find((r) => r.name === run?.robot)?.dataset;
  const exportable = !!run && TERMINAL.has(run.status) && !!dsSpec && run.episodes.some((e) => e.verdict)
    && (!dsSpec.needs_record_dataset || !!run.recordDataset);
  const exportDataset = async () => {
    setBusy(true);
    try {
      const ds = await api.createDataset({ runs: [runId], name: run?.name || undefined });
      go(`#/datasets/${ds.datasetId}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Simulation", href: "#/simulation" }, { text: run?.name || formatRunTime(runId), href: `#/simulation/${runId}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={
        <Header variant="h1"
          description={run ? `${displayName(catalog?.robots, run.robot)} · ${displayName(catalog?.controllers, run.controller)}`
            + `${run.model ? ` · model ${displayName(catalog?.models, run.model)}` : ""}`
            + `${run.component ? ` · component ${run.component.name ?? ""} ${run.component.git?.commit ? `${run.component.git.url ?? ""} ${run.component.git.path ?? ""}@${run.component.git.commit.slice(0, 10)}` : run.component.bundle.slice(0, 8)}` : ""} · `
            + `${run.scene} · ${run.task} · seed ${run.seed}` : undefined}
          actions={
            <SpaceBetween direction="horizontal" size="xs">
              <Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />
              {run && !TERMINAL.has(run.status) && <Button loading={busy} onClick={() => void act(() => api.cancelRun(runId))}>Cancel run</Button>}
              {run && TERMINAL.has(run.status) && run.episodes.some((e) => !e.verdict) && (
                <Button loading={busy} onClick={() => void act(() => api.retryRun(runId))}>Retry unscored episodes</Button>)}
              {exportable && <Button loading={busy} onClick={() => void exportDataset()}>Export LeRobot dataset</Button>}
            </SpaceBetween>
          }
        >
          {run?.name || `Run ${formatRunTime(runId)}`}
        </Header>
      }
    >
      <SpaceBetween size="l">
        {error && <Alert type="error">{error}</Alert>}
        {!run && !error && <Spinner size="large" />}
        {run && (
          <>
            {(run.note || run.failureReason) && (
              <Alert type={run.status === "failed" ? "error" : "info"}>{[run.failureReason, run.note].filter(Boolean).join(" — ")}</Alert>
            )}
            {launching && run.launch && (
              <Container header={<Header variant="h2"
                description={`${current?.label}${current?.elapsedS != null ? ` · ${formatDuration(current.elapsedS + since)}` : ""}` +
                  (run.launch.elapsedS != null ? ` · ${formatDuration(run.launch.elapsedS + since)} since the run was started` : "")}>
                Starting the simulation</Header>}>
                <LaunchTimeline launch={run.launch} readAt={readAt} active />
              </Container>
            )}
            <Container header={<Header variant="h2">Summary</Header>}
              footer={!launching && run.launch?.steps ? <LaunchTimeline launch={run.launch} readAt={readAt} active={false} /> : undefined}>
              <KeyValuePairs
                columns={4}
                items={[
                  { label: "Status", value: <StatusIndicator type={statusType(run.status)}>{TERMINAL.has(run.status) ? run.status : current?.label ?? phaseLabel(run.phase)}</StatusIndicator> },
                  { label: "Episodes done", value: `${m?.done ?? 0} / ${m?.total ?? 0}` },
                  { label: "Success rate", value: m?.successRate == null ? "–" : `${Math.round(m.successRate * 100)}% (95% CI ${Math.round((m.successRateCI95?.[0] ?? 0) * 100)}–${Math.round((m.successRateCI95?.[1] ?? 0) * 100)}%)` },
                  ...(m?.itemsPlacedMean != null ? [{ label: "Items in the container (mean per episode)",
                    value: `${m.itemsPlacedMean}${m.itemsTotal ? ` of ${m.itemsTotal}` : ""} (95% CI ${m.itemsPlacedCI95?.[0] ?? "–"}–${m.itemsPlacedCI95?.[1] ?? "–"})` }] : []),
                  { label: "Mean time to complete", value: m?.meanDurationS != null ? `${m.meanDurationS} s` : "–" },
                  { label: "Collisions / falls", value: `${m?.collisions ?? 0} / ${m?.falls ?? 0}` },
                  { label: "Claims contradicting ground truth", value: String(m?.claimInconsistencies ?? 0) },
                  { label: "Started", value: `${new Date(run.createdAt).toLocaleString()} by ${run.createdBy ?? "?"}` },
                  { label: "Waiting for capacity", value: run.status === "queued" && run.queuedForS != null ? `${Math.round(run.queuedForS / 60)} min` : "–" },
                  { label: "GPU instance", value: run.instanceType
                    ? `${run.instanceType}${run.instanceAz ? ` in ${run.instanceAz}` : ""}${run.instanceId ? ` (${run.instanceId})` : ""}` : "–" },
                  { label: "Cost (estimate)", value: run.cost?.usd != null
                    ? <span title={`${run.cost.basis}; ${run.cost.region} list prices of ${run.cost.pricesChecked}`}>${run.cost.usd.toFixed(2)}</span> : "–" },
                ]}
              />
            </Container>
            {run.interactive && <ChatPanel runId={runId} active={!TERMINAL.has(run.status)} />}
            <LivePanel runId={runId} waitingFor={waitingFor} />
            <Table
              header={<Header variant="h2" counter={`(${run.episodes.length})`}>Episodes</Header>}
              items={run.episodes}
              trackBy="itemId"
              selectionType="single"
              selectedItems={ep ? [ep] : []}
              onSelectionChange={({ detail }) => setSelected(detail.selectedItems[0]?.itemId ?? null)}
              columnDefinitions={[
                { id: "id", header: "Episode", cell: (e) => e.itemId },
                { id: "status", header: "Status", cell: (e) => <StatusIndicator type={statusType(e.status)}>{e.status}</StatusIndicator> },
                { id: "wp", header: run.episodes[0]?.instance.kind === "manipulation" ? "Objects" : "Waypoints",
                  cell: (e) => e.instance.kind === "manipulation" ? (e.instance.objects ?? []).map((o) => o.name).join(", ")
                    : e.instance.waypoints.map((w) => w.name).join(" → ") || "operator session" },
                { id: "res", header: "Result", cell: (e) => !e.verdict ? e.failureReason ?? "–" : e.verdict.mode === "manipulation"
                  ? `${e.verdict.itemsInContainer}/${e.verdict.itemsTotal} in place` + (e.verdict.success ? ` in ${e.verdict.durationS} s` : "")
                  : e.verdict.mode === "session"
                  ? (e.verdict.success ? "no incident" : e.verdict.failureReason ?? "incident")
                  : `${e.verdict.waypointsReached}/${e.verdict.waypointsTotal} reached` + (e.verdict.success ? ` in ${e.verdict.durationS} s` : "") },
              ]}
            />
            {ep && <EpisodePanel runId={runId} ep={ep} />}
          </>
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

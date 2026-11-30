import { useCallback, useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import ContentLayout from "@cloudscape-design/components/content-layout";
import Header from "@cloudscape-design/components/header";
import Link from "@cloudscape-design/components/link";
import Modal from "@cloudscape-design/components/modal";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { Run } from "../api/types";
import { formatRunTime, phaseLabel, statusType, TERMINAL } from "../components/labels";
import { formatDuration } from "../components/LaunchTimeline";
import { go, type Route } from "../nav";
import { displayName, useCatalog } from "../useCatalog";
import NewRunForm from "./NewRunForm";

function DeleteRunModal({ run, onClose, onDone }: { run: Run; onClose: () => void; onDone: (message: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const active = !TERMINAL.has(run.status);
  const label = run.name || formatRunTime(run.runId);
  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await api.deleteRun(run.runId);
      onDone(r.deleting
        ? `Stopping "${label}"; it is deleted as soon as its task has stopped.`
        : `Deleted "${label}" (${r.items ?? 0} records, ${r.objects ?? 0} files, ${r.logStreams ?? 0} log streams).`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  };
  return (
    <Modal visible onDismiss={onClose} header={`Delete run "${label}"?`}
      footer={<Box float="right"><SpaceBetween direction="horizontal" size="xs">
        <Button variant="link" onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" onClick={confirm} loading={busy}>Delete</Button>
      </SpaceBetween></Box>}>
      <SpaceBetween size="m">
        <Box>This permanently deletes the run and everything it produced: its episodes and verdicts, the chat
          transcript, videos, ROS bags, ground-truth traces, trajectory plots and the logs of its tasks.
          This can't be undone.</Box>
        {active && <Alert type="warning">This run is still {run.status}. Its task is stopped first; the data is
          deleted as soon as the task has stopped.</Alert>}
        {error && <Alert type="error">{error}</Alert>}
      </SpaceBetween>
    </Modal>
  );
}
import RunDetailView from "./RunDetailView";

export default function SimulationView({ route }: { route: Route }) {
  const { catalog, error: catError } = useCatalog();
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [fleet, setFleet] = useState<"stub" | "live" | null>(null);
  const prefilled = ["robot", "scene", "controller", "task", "model"].some((k) => route.query.has(k));
  const [showForm, setShowForm] = useState(prefilled);
  const [toDelete, setToDelete] = useState<Run | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  useEffect(() => {
    setShowForm(prefilled);
  }, [prefilled, route.query.toString()]);
  useEffect(() => {
    api.me().then((m) => setFleet(m.fleet)).catch(() => setFleet(null));
  }, []);

  const refresh = useCallback(() => {
    api.listRuns().then((r) => { setRuns(r); setError(null); }).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);
  const active = runs?.some((r) => !TERMINAL.has(r.status) || r.deleting) ?? false;
  useEffect(() => {
    if (route.runId) return;
    refresh();
    const t = setInterval(refresh, active ? 5000 : 20000);
    return () => clearInterval(t);
  }, [refresh, active, route.runId]);

  if (route.runId) return <RunDetailView runId={route.runId} catalog={catalog} />;

  return (
    <ContentLayout header={<Header variant="h1" description="Run a robot with a control stack on a task, N episodes per simulator boot, scored from ground truth the controller never sees."
      actions={<Button variant="primary" onClick={() => setShowForm(true)} disabled={!catalog}>New simulation</Button>}>Simulation</Header>}>
      <SpaceBetween size="l">
        {(catError || error) && <Alert type="error">{catError ?? error}</Alert>}
        {notice && <Alert type="success" dismissible onDismiss={() => setNotice(null)}>{notice}</Alert>}
        {toDelete && <DeleteRunModal run={toDelete} onClose={() => setToDelete(null)}
          onDone={(m) => { setToDelete(null); setNotice(m); refresh(); }} />}
        {showForm && catalog && (
          <NewRunForm catalog={catalog} initial={route.query} fleet={fleet}
            onCancel={() => { setShowForm(false); go("#/simulation"); }}
            onCreated={(run) => { setShowForm(false); go(`#/simulation/${run.runId}`); }} />
        )}
        <Table
          header={<Header variant="h2" counter={runs ? `(${runs.length})` : undefined}
            actions={<Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />}>Runs</Header>}
          loading={!runs && !error}
          loadingText="Loading runs"
          items={runs ?? []}
          trackBy="runId"
          empty={<Box textAlign="center" color="inherit">No simulations yet.</Box>}
          columnDefinitions={[
            { id: "run", header: "Run", cell: (r) => <Link href={`#/simulation/${r.runId}`}>{r.name || formatRunTime(r.runId)}</Link> },
            { id: "status", header: "Status", cell: (r) => r.deleting
              ? <StatusIndicator type="in-progress">Deleting</StatusIndicator>
              : TERMINAL.has(r.status) || !r.launch?.current
                ? <StatusIndicator type={statusType(r.status)}>{TERMINAL.has(r.status) ? r.status : phaseLabel(r.phase) || r.status}</StatusIndicator>
                : <StatusIndicator type={r.launch.current.id === "episodes" ? "in-progress" : "loading"}>
                    {r.launch.current.label}{r.launch.current.elapsedS != null ? ` (${formatDuration(r.launch.current.elapsedS)})` : ""}
                  </StatusIndicator> },
            { id: "robot", header: "Robot", cell: (r) => displayName(catalog?.robots, r.robot) },
            { id: "stack", header: "Control stack", cell: (r) => displayName(catalog?.controllers, r.controller) },
            { id: "model", header: "Model", cell: (r) => r.model ? displayName(catalog?.models, r.model) : "–" },
            { id: "scene", header: "Scene / task", cell: (r) => `${r.scene} / ${r.task}` },
            { id: "progress", header: "Episodes", cell: (r) => `${r.metrics.done}/${r.metrics.total}` },
            { id: "success", header: "Success rate", cell: (r) => r.metrics.successRate == null ? "–"
              : `${Math.round(r.metrics.successRate * 100)}% (${r.metrics.successes}/${r.metrics.episodes})` },
            { id: "by", header: "Started by", cell: (r) => r.createdBy ?? "" },
            { id: "actions", header: "Actions", cell: (r) => (
              <Button variant="inline-link" disabled={r.deleting} onClick={() => setToDelete(r)}
                ariaLabel={`Delete run ${r.name || formatRunTime(r.runId)}`}>Delete</Button>) },
          ]}
        />
        {!runs && !error && <Spinner />}
      </SpaceBetween>
    </ContentLayout>
  );
}

// LeRobot v3 datasets (design §5.8): scored episodes of finished runs, converted by a job and labelled by their
// ground-truth verdicts. List, create (from runs of one robot), detail with downloads, delete.
import { useCallback, useEffect, useMemo, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import BreadcrumbGroup from "@cloudscape-design/components/breadcrumb-group";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import CopyToClipboard from "@cloudscape-design/components/copy-to-clipboard";
import Form from "@cloudscape-design/components/form";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Link from "@cloudscape-design/components/link";
import Modal from "@cloudscape-design/components/modal";
import Multiselect from "@cloudscape-design/components/multiselect";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import Toggle from "@cloudscape-design/components/toggle";
import { api } from "../api/client";
import type { Catalog, Dataset, DatasetSource, ExpertSource, Run } from "../api/types";
import { formatRunTime, statusType, TERMINAL } from "../components/labels";
import { go } from "../nav";
import { displayName, useCatalog } from "../useCatalog";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

function formatBytes(n?: number): string {
  if (n == null) return "–";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${v.toFixed(i ? 1 : 0)} ${units[i]}`;
}

const isImport = (d: Dataset) => d.origin === "huggingface";
const isExpert = (d: Dataset) => d.origin === "isaaclab_expert";
const hubSource = (d: Dataset) => (isImport(d) ? d.source as DatasetSource | undefined : undefined);
const expertSource = (d: Dataset) => (isExpert(d) ? d.source as ExpertSource | undefined : undefined);
const mib = (n?: number) => (n == null ? "?" : formatBytes(n));

function progress(d: Dataset): string {
  if (isImport(d)) {
    if (d.summary) return `${d.summary.episodes} episodes, ${d.summary.frames} frames, ${d.summary.tasks} task(s)`;
    if (d.status === "running" && d.phase === "downloading") return `downloading ${mib(d.bytesDone)} of ${mib(d.bytesTotal)}`;
    if (d.status === "running" && d.phase) return `${d.phase}…`;
    return `${d.expected?.episodes ?? "?"} episodes, ${mib(d.expected?.bytes)} on the Hub`;
  }
  if (d.summary) return `${d.summary.episodes} episodes (${d.summary.successes ?? "?"} successes), ${d.summary.frames} frames`;
  if (d.status === "running") return `${d.episodesDone ?? 0} converted, ${d.episodesSkipped ?? 0} skipped`;
  return `${d.scoredEpisodes ?? 0} scored episodes in ${d.runs?.length ?? 0} run(s)`;
}

function SourceCell({ d }: { d: Dataset }) {
  const hub = hubSource(d);
  if (hub) return <Link external href={hub.url}>{`${hub.hub} @ ${hub.commit.slice(0, 7)}`}</Link>;
  const ex = expertSource(d);
  if (ex) return <Link href={`#/training/${ex.training}`} onFollow={(e) => { e.preventDefault(); go(`#/training/${ex.training}`); }}>{`RL expert ${ex.model}`}</Link>;
  const n = d.runs?.length ?? 0;
  return <>{`${n} simulation run${n === 1 ? "" : "s"}`}</>;
}

/** Hugging Face datasets the published models were trained on: the first ones worth mirroring. */
function suggestedImports(catalog: Catalog): { repo: string; models: string[] }[] {
  const by = new Map<string, string[]>();
  for (const m of catalog.models) {
    for (const d of m.training.datasets ?? []) by.set(d, [...(by.get(d) ?? []), m.display_name]);
  }
  return [...by.entries()].map(([repo, models]) => ({ repo, models })).sort((a, b) => a.repo.localeCompare(b.repo));
}

function ImportDatasetForm({ catalog, existing, initial, onCancel, onCreated }: {
  catalog: Catalog; existing: Dataset[]; initial?: string; onCancel: () => void; onCreated: (d: Dataset) => void;
}) {
  const [repo, setRepo] = useState(initial ?? "");
  const [revision, setRevision] = useState("");
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mirrored = useMemo(() => new Map(existing.filter((d) => hubSource(d) && d.status !== "failed")
    .map((d) => [hubSource(d)!.hub, d])), [existing]);
  const suggestions = suggestedImports(catalog);
  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      onCreated(await api.createDataset({ hub: repo.trim(), revision: revision.trim() || undefined, name: name || undefined }));
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  return (
    <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <Form errorText={error ?? undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button formAction="none" variant="link" onClick={onCancel}>Cancel</Button>
          <Button variant="primary" formAction="submit" loading={busy} disabled={!repo.trim()}>Import dataset</Button>
        </SpaceBetween>}>
        <Container header={<Header variant="h2"
          description="Mirror a public LeRobot dataset (v2.1 or v3.0) into this deployment, pinned to one commit. A v2.1 dataset is converted to v3.0; its data and videos are copied unchanged. The dataset's own licence applies.">
          Import from Hugging Face</Header>}>
          <SpaceBetween size="l">
            <ColumnLayout columns={3}>
              <FormField label="Dataset" description="owner/name, or its huggingface.co URL">
                <Input value={repo} onChange={({ detail }) => setRepo(detail.value)} placeholder="LightwheelAI/leisaac-pick-orange" />
              </FormField>
              <FormField label="Revision" description="Branch, tag or commit; resolved to a commit now." constraintText="Optional (default: main)">
                <Input value={revision} onChange={({ detail }) => setRevision(detail.value)} placeholder="main" />
              </FormField>
              <FormField label="Name" constraintText="Optional: letters, digits, . _ -">
                <Input value={name} onChange={({ detail }) => setName(detail.value)} placeholder={repo.split("/").pop() || "dataset"} />
              </FormField>
            </ColumnLayout>
            {suggestions.length > 0 && (
              <FormField label="Training data of the published models">
                <Table variant="embedded" items={suggestions} trackBy="repo"
                  columnDefinitions={[
                    { id: "repo", header: "Dataset", cell: (s) => <Link external href={`https://huggingface.co/datasets/${s.repo}`}>{s.repo}</Link> },
                    { id: "models", header: "Trained", cell: (s) => s.models.join(", ") },
                    { id: "act", header: "", cell: (s) => {
                      const m = mirrored.get(s.repo);
                      return m ? <Link href={`#/datasets/${m.datasetId}`}>Imported ({m.status})</Link>
                        : <Button variant="inline-link" formAction="none" onClick={() => setRepo(s.repo)}>Use</Button>;
                    } },
                  ]} />
              </FormField>
            )}
          </SpaceBetween>
        </Container>
      </Form>
    </form>
  );
}

function NewDatasetForm({ catalog, onCancel, onCreated }: { catalog: Catalog; onCancel: () => void; onCreated: (d: Dataset) => void }) {
  const robots = catalog.robots.filter((r) => r.dataset);
  const [robot, setRobot] = useState(robots[0]?.name ?? "");
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [name, setName] = useState("");
  const [onlySuccess, setOnlySuccess] = useState(false);
  const [vcodec, setVcodec] = useState<"libsvtav1" | "h264">("libsvtav1");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const spec = robots.find((r) => r.name === robot)?.dataset;
  useEffect(() => { api.listRuns(200).then(setRuns).catch((e) => setError(errText(e))); }, []);
  useEffect(() => setPicked([]), [robot]);
  // finished runs of this robot with scored episodes (and, for an arm, recorded with recordDataset)
  const candidates = useMemo(() => (runs ?? []).filter((r) => r.robot === robot && TERMINAL.has(r.status) && !r.deleting
    && r.metrics.episodes > 0 && (!spec?.needs_record_dataset || r.recordDataset)), [runs, robot, spec]);
  const label = (r: Run) => `${r.name || formatRunTime(r.runId)} · ${r.task} · ${r.metrics.successes}/${r.metrics.episodes} successes`;

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      onCreated(await api.createDataset({ runs: picked, name: name || undefined, onlySuccess, vcodec }));
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  return (
    <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <Form errorText={error ?? undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button formAction="none" variant="link" onClick={onCancel}>Cancel</Button>
          <Button variant="primary" formAction="submit" loading={busy} disabled={!picked.length}>Create dataset</Button>
        </SpaceBetween>}>
        <Container header={<Header variant="h2" description={spec
          ? `${spec.robot_type} at ${spec.fps} fps: observation.state (${spec.state.length}), action (${spec.action.length}), ${spec.cameras.join(", ")}; every episode labelled by its ground-truth verdict.`
          : undefined}>New LeRobot dataset</Header>}>
          <SpaceBetween size="l">
            <ColumnLayout columns={2}>
              <FormField label="Robot" description="A dataset has one embodiment.">
                <Select selectedOption={robot ? { value: robot, label: displayName(catalog.robots, robot) } : null}
                  onChange={({ detail }) => setRobot(detail.selectedOption.value!)}
                  options={robots.map((r) => ({ value: r.name, label: r.display_name }))} />
              </FormField>
              <FormField label="Dataset name" constraintText="Optional: letters, digits, . _ -">
                <Input value={name} onChange={({ detail }) => setName(detail.value)} placeholder={`${robot}_<task>`} />
              </FormField>
            </ColumnLayout>
            <FormField label="Runs" description={spec?.needs_record_dataset
              ? "Finished runs with scored episodes. This robot's cameras are bagged only in runs started with \"Record for a LeRobot dataset\"."
              : "Finished runs with scored episodes."}>
              <Multiselect
                selectedOptions={candidates.filter((r) => picked.includes(r.runId)).map((r) => ({ value: r.runId, label: label(r) }))}
                onChange={({ detail }) => setPicked(detail.selectedOptions.map((o) => o.value!))}
                options={candidates.map((r) => ({ value: r.runId, label: label(r) }))}
                statusType={runs ? "finished" : "loading"} loadingText="Loading runs" filteringType="auto"
                empty="No finished run of this robot can be exported yet" placeholder="Choose runs" />
            </FormField>
            <ColumnLayout columns={2}>
              <FormField label="Video codec">
                <Select selectedOption={{ value: vcodec, label: vcodec === "libsvtav1" ? "AV1 (LeRobot's default)" : "H.264" }}
                  onChange={({ detail }) => setVcodec(detail.selectedOption.value as "libsvtav1" | "h264")}
                  options={[{ value: "libsvtav1", label: "AV1 (LeRobot's default)" }, { value: "h264", label: "H.264" }]} />
              </FormField>
              <FormField label="Episodes">
                <Toggle checked={onlySuccess} onChange={({ detail }) => setOnlySuccess(detail.checked)}
                  description="Off: every scored episode, labelled success or failure (meta/episodes, next.success).">
                  Ground-truth successes only
                </Toggle>
              </FormField>
            </ColumnLayout>
          </SpaceBetween>
        </Container>
      </Form>
    </form>
  );
}

function DeleteDatasetModal({ ds, onClose, onDone }: { ds: Dataset; onClose: () => void; onDone: (m: string) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const confirm = async () => {
    setBusy(true);
    try {
      const r = await api.deleteDataset(ds.datasetId);
      onDone(r.deleting ? `Stopping the conversion of "${ds.name}"; it is deleted once its job has stopped.`
        : `Deleted dataset "${ds.name}" (${r.objects ?? 0} files).`);
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  return (
    <Modal visible onDismiss={onClose} header={`Delete dataset "${ds.name}"?`}
      footer={<Box float="right"><SpaceBetween direction="horizontal" size="xs">
        <Button variant="link" onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" onClick={confirm} loading={busy}>Delete</Button>
      </SpaceBetween></Box>}>
      <SpaceBetween size="m">
        <Box>This deletes the dataset's files (parquet, videos, metadata, archive). The runs it was made from are
          kept. This can't be undone.</Box>
        {!TERMINAL.has(ds.status) && <Alert type="warning">The conversion is still {ds.status}: its job is stopped
          first, and the dataset is deleted once it has stopped.</Alert>}
        {error && <Alert type="error">{error}</Alert>}
      </SpaceBetween>
    </Modal>
  );
}

function DatasetDetail({ datasetId, catalog }: { datasetId: string; catalog: Catalog | null }) {
  const [ds, setDs] = useState<Dataset | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [del, setDel] = useState(false);
  const refresh = useCallback(() => {
    api.getDataset(datasetId).then((d) => { setDs(d); setError(null); }).catch((e) => setError(errText(e)));
  }, [datasetId]);
  const active = ds ? !TERMINAL.has(ds.status) : true;
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, active ? 5000 : 60000);
    return () => clearInterval(t);
  }, [refresh, active]);
  const s = ds?.summary;
  const imp = ds ? isImport(ds) : false;
  const hub = ds ? hubSource(ds) : undefined;
  const ex = ds ? expertSource(ds) : undefined;
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Datasets", href: "#/datasets" }, { text: ds?.name ?? datasetId, href: `#/datasets/${datasetId}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1" description={ds ? (imp
        ? `Imported from Hugging Face · ${ds.robot ? displayName(catalog?.robots, ds.robot) : "no matching robot"} · LeRobot v3`
        : `${displayName(catalog?.robots, ds.robot ?? "")} · ${(ds.tasks ?? []).join(", ")} · ${ex ? "recorded by an Isaac Lab RL expert · " : ""}LeRobot v3`) : undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />
          {ds?.urls?.archive && <Button iconName="download" href={ds.urls.archive} target="_blank">Download (.tar)</Button>}
          {ds && <Button onClick={() => setDel(true)}>Delete</Button>}
          {ds?.status === "succeeded" && (ds.compatibleRobots?.length || (!imp && ds.robot)) && (
            <Button variant="primary" onClick={() => go(`#/training?new=1&dataset=${ds.datasetId}`)}>Train a model</Button>)}
        </SpaceBetween>}>{ds?.name ?? "Dataset"}</Header>}>
      <SpaceBetween size="l">
        {error && <Alert type="error">{error}</Alert>}
        {!ds && !error && <Spinner size="large" />}
        {del && ds && <DeleteDatasetModal ds={ds} onClose={() => setDel(false)} onDone={() => go("#/datasets")} />}
        {ds && (
          <>
            {ds.failureReason && <Alert type="error" header={imp ? "Import failed" : "Conversion failed"}>{ds.failureReason}</Alert>}
            {!!s?.warnings?.length && (
              <Alert type="warning" header="Checks that did not pass">
                <ul>{s.warnings.map((w) => <li key={w}>{w}</li>)}</ul>
              </Alert>
            )}
            <Container header={<Header variant="h2">Summary</Header>}>
              <KeyValuePairs columns={4} items={[
                { label: "Status", value: <StatusIndicator type={statusType(ds.status)}>{ds.status}</StatusIndicator> },
                { label: "Content", value: progress(ds) },
                { label: "Frame rate / codec", value: `${s?.fps ?? ds.fps ?? "?"} fps · ${s?.vcodec ?? ds.vcodec ?? "?"}` },
                { label: "Size", value: formatBytes(s?.bytes ?? (imp ? ds.expected?.bytes : undefined)) },
                { label: "Robot type", value: s?.robotType ?? ds.expected?.robotType ?? "–" },
                imp
                  ? { label: "Cameras", value: (s?.cameras?.map((c) => c.key) ?? ds.expected?.cameras ?? []).join(", ") || "–" }
                  : { label: "Episodes kept", value: ds.onlySuccess ? "ground-truth successes only" : "all scored episodes, labelled" },
                { label: "Created", value: `${new Date(ds.createdAt).toLocaleString()} by ${ds.createdBy ?? "?"}` },
                { label: "Location", value: ds.s3Uri ? <CopyToClipboard variant="inline" textToCopy={ds.s3Uri} copyButtonAriaLabel="Copy S3 URI"
                  copySuccessText="S3 URI copied" copyErrorText="Could not copy" /> : "–" },
              ]} />
            </Container>
            {ex && (
              <Container header={<Header variant="h2" description="Demonstrations the trained expert policy recorded in Isaac Lab at the end of its training job.">Source</Header>}>
                <KeyValuePairs columns={3} items={[
                  { label: "Training job", value: <Link href={`#/training/${ex.training}`} onFollow={(e) => { e.preventDefault(); go(`#/training/${ex.training}`); }}>{ex.training}</Link> },
                  { label: "Recipe", value: ex.recipe },
                  { label: "Expert model", value: ex.model },
                ]} />
              </Container>
            )}
            {imp && hub && (
              <Container header={<Header variant="h2" description="The mirror is byte-identical to the Hub's files at this commit (every file verified), apart from the v3.0 metadata of a converted v2.1 dataset.">Source</Header>}>
                <KeyValuePairs columns={3} items={[
                  { label: "Hugging Face dataset", value: <Link external href={`https://huggingface.co/datasets/${hub.hub}`}>{hub.hub}</Link> },
                  { label: "Commit", value: <Link external href={hub.url}><Box variant="code">{hub.commit.slice(0, 12)}</Box></Link> },
                  { label: "Requested revision", value: hub.revision },
                  { label: "Licence (as declared on the Hub)", value: hub.licence ?? "none declared: check the dataset card" },
                  { label: "Format", value: ds.format === "v2.1" ? "LeRobot v2.1, converted to v3.0" : `LeRobot ${ds.format ?? "?"}` },
                  { label: "Tasks", value: (s?.taskNames ?? ds.tasks ?? []).map((t) => `“${t}”`).join(", ") || "–" },
                  { label: "Fits robots", value: ds.compatibleRobots?.length
                    ? <SpaceBetween direction="horizontal" size="xs">{ds.compatibleRobots.map((r) => (
                        <Link key={r} href={`#/robots/${r}`}>{displayName(catalog?.robots, r)}</Link>))}</SpaceBetween>
                    : "none: its state, action or camera layout differs from every robot here" },
                ]} />
                {ds.robotFit && Object.keys(ds.robotFit).length > 0 && (
                  <Box margin={{ top: "s" }} color="text-body-secondary" fontSize="body-s">
                    {Object.entries(ds.robotFit).map(([r, why]) => (
                      <div key={r}>{displayName(catalog?.robots, r)}: {why.join("; ")}</div>))}
                  </Box>
                )}
              </Container>
            )}
            {ds.status === "succeeded" && ds.s3Uri && (
              <Container header={<Header variant="h2">Use it</Header>}>
                <Box variant="code">
                  {`aws s3 sync ${ds.s3Uri} ./${ds.name}`}<br />
                  {`LeRobotDataset("local/${ds.name}", root="./${ds.name}")`}
                </Box>
              </Container>
            )}
            {(ds.runs?.length ?? 0) > 0 && (
              <Table header={<Header variant="h2" counter={`(${ds.runs.length})`}>Source runs</Header>}
                items={ds.runs.map((r) => ({ runId: r }))} trackBy="runId" variant="container"
                columnDefinitions={[{ id: "r", header: "Run", cell: (r) => <Link href={`#/simulation/${r.runId}`}>{formatRunTime(r.runId)}</Link> }]} />
            )}
            {!!s?.skipped?.length && (
              <Table header={<Header variant="h2" counter={`(${s.skipped.length})`} description="Episodes left out of the dataset, and why.">Skipped episodes</Header>}
                items={s.skipped} trackBy={(e) => `${e.run}/${e.episode}`} variant="container"
                columnDefinitions={[
                  { id: "r", header: "Run", cell: (e) => <Link href={`#/simulation/${e.run}`}>{formatRunTime(e.run)}</Link> },
                  { id: "e", header: "Episode", cell: (e) => e.episode },
                  { id: "why", header: "Reason", cell: (e) => e.skipped },
                ]} />
            )}
          </>
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function DatasetsView({ itemId, query }: { itemId?: string; query?: URLSearchParams }) {
  const { catalog, error: catError } = useCatalog();
  const [items, setItems] = useState<Dataset[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const importRepo = query?.get("import") ?? undefined;
  const [form, setForm] = useState<"runs" | "import" | null>(importRepo !== undefined ? "import" : null);
  useEffect(() => { if (importRepo !== undefined) setForm("import"); }, [importRepo]);
  const refresh = useCallback(() => {
    api.listDatasets().then((d) => { setItems(d); setError(null); }).catch((e) => setError(errText(e)));
  }, []);
  const active = items?.some((d) => !TERMINAL.has(d.status)) ?? false;
  useEffect(() => {
    if (itemId) return;
    refresh();
    const t = setInterval(refresh, active ? 5000 : 30000);
    return () => clearInterval(t);
  }, [refresh, active, itemId]);
  if (itemId) return <DatasetDetail datasetId={itemId} catalog={catalog} />;
  const close = () => { setForm(null); if (importRepo !== undefined) go("#/datasets"); };
  return (
    <ContentLayout header={<Header variant="h1"
      description="LeRobot v3 datasets: exported from simulation runs (what the robot saw and was commanded, labelled by the ground-truth outcome of every episode) or imported from the Hugging Face Hub."
      actions={<SpaceBetween direction="horizontal" size="xs">
        <Button onClick={() => setForm("import")} disabled={!catalog}>Import from Hugging Face</Button>
        <Button variant="primary" onClick={() => setForm("runs")} disabled={!catalog}>New dataset from runs</Button>
      </SpaceBetween>}>Datasets</Header>}>
      <SpaceBetween size="l">
        {(catError || error) && <Alert type="error">{catError ?? error}</Alert>}
        {form === "runs" && catalog && <NewDatasetForm catalog={catalog} onCancel={close}
          onCreated={(d) => go(`#/datasets/${d.datasetId}`)} />}
        {form === "import" && catalog && <ImportDatasetForm catalog={catalog} existing={items ?? []} initial={importRepo || undefined}
          onCancel={close} onCreated={(d) => go(`#/datasets/${d.datasetId}`)} />}
        <Table
          header={<Header variant="h2" counter={items ? `(${items.length})` : undefined}
            actions={<Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />}>Datasets</Header>}
          loading={!items && !error} loadingText="Loading datasets" items={items ?? []} trackBy="datasetId"
          empty={<Box textAlign="center" color="inherit">No datasets yet. Export one from a finished run, or import one from Hugging Face.</Box>}
          columnDefinitions={[
            { id: "name", header: "Dataset", cell: (d) => <Link href={`#/datasets/${d.datasetId}`}>{d.name}</Link> },
            { id: "status", header: "Status", cell: (d) => <StatusIndicator type={statusType(d.status)}>{d.status}</StatusIndicator> },
            { id: "source", header: "Source", cell: (d) => <SourceCell d={d} /> },
            { id: "robot", header: "Robot", cell: (d) => (d.robot ? displayName(catalog?.robots, d.robot) : "–") },
            { id: "tasks", header: "Tasks", cell: (d) => (d.tasks ?? []).join(", ") || "–" },
            { id: "content", header: "Content", cell: (d) => progress(d) },
            { id: "created", header: "Created", cell: (d) => new Date(d.createdAt).toLocaleString() },
          ]}
        />
      </SpaceBetween>
    </ContentLayout>
  );
}

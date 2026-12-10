// Model training (design §5.10): fine-tune a policy on a dataset as SageMaker training jobs. A training job runs up
// to three stages (stage base weights, a 200-step smoke test that gates the run, the training itself) and ends as a
// model the control stack that runs its policy can load: "Simulate with this model" closes the loop.
import { useCallback, useEffect, useMemo, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import BreadcrumbGroup from "@cloudscape-design/components/breadcrumb-group";
import Button from "@cloudscape-design/components/button";
import Checkbox from "@cloudscape-design/components/checkbox";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import Form from "@cloudscape-design/components/form";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Link from "@cloudscape-design/components/link";
import Modal from "@cloudscape-design/components/modal";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator, { type StatusIndicatorProps } from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import Tiles from "@cloudscape-design/components/tiles";
import Toggle from "@cloudscape-design/components/toggle";
import { api } from "../api/client";
import type { Catalog, Dataset, DatasetSource, ExpertSource, HeldOutResult, RlRecipe, Training, TrainingRecipe, TrainingStage } from "../api/types";
import DemoResult, { usd } from "../components/DemoResult";
import TransferPanel from "../components/TransferPanel";
import { statusType, TERMINAL } from "../components/labels";
import NewRlTrainingForm from "../components/NewRlTrainingForm";
import TrainingMonitor, { dur } from "../components/TrainingMonitor";
import { go } from "../nav";
import { displayName, useCatalog } from "../useCatalog";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const follow = (href: string) => (e: CustomEvent) => { e.preventDefault(); go(href); };
const STAGES: { id: "stage" | "smoke" | "train"; label: string; what: string }[] = [
  { id: "stage", label: "Stage base weights", what: "CPU job with network access: copies the recipe's base weights from Hugging Face to S3 (once per recipe)" },
  { id: "smoke", label: "Smoke test", what: "200 steps on the training instance, no network. Gate: clean exit, weights moved, no bf16 trainable parameter, finite held-out error, offline reload" },
  { id: "train", label: "Train", what: "the full run, no network, checkpoints mirrored to S3; evaluated on held-out episodes; the model is registered when it completes" },
];

function duration(a?: string, b?: string): string {
  if (!a) return "–";
  const s = Math.max(0, ((b ? Date.parse(b) : Date.now()) - Date.parse(a)) / 1000);
  return s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`;
}

function stageIndicator(s?: TrainingStage, skipped?: boolean): { type: StatusIndicatorProps.Type; text: string } {
  if (!s) return skipped ? { type: "stopped", text: "skipped" } : { type: "pending", text: "waiting" };
  switch (s.status) {
    case "Completed": return { type: "success", text: "completed" };
    case "Failed": return { type: "error", text: "failed" };
    case "Stopped": return { type: "stopped", text: "stopped" };
    case "Waiting": return { type: "pending", text: "waiting for an instance" };
    default: return { type: "in-progress", text: s.secondaryStatus ? s.secondaryStatus.toLowerCase() : "running" };
  }
}

export function ratioText(r?: Partial<HeldOutResult> | null): string {
  if (!r) return "–";
  if (r.ratio == null) return r.mae != null ? `MAE ${r.mae.toFixed(2)}` : "–";
  return `${r.ratio.toFixed(2)}× hold still${r.beatsHold ? ` (${r.beatsHold} joints better)` : ""}`;
}

/** a recipe component's own metrics (whatever its train() returned): the numbers, as "name value" */
function metricEntries(r?: Record<string, unknown> | null): [string, string][] {
  return Object.entries(r ?? {}).filter(([, v]) => typeof v === "number" || typeof v === "string")
    .map(([k, v]) => [k, typeof v === "number" ? (Number.isInteger(v) ? v.toLocaleString() : v.toPrecision(4)) : String(v)]);
}

function resultText(t: Training): string {
  if (t.kind === "rl") return t.result?.lastReward != null ? `reward ${t.result.lastReward.toFixed(1)}` : "–";
  if (t.kind === "component") return metricEntries(t.result).map(([k, v]) => `${k} ${v}`).join(", ") || "–";
  return ratioText(t.result);
}

function stageSummary(t: Training): string {
  if (t.status === "succeeded") return "registered";
  if (TERMINAL.has(t.status)) return t.stage ? `${t.status} in ${t.stage}` : t.status;
  const s = t.stage ? t.stages[t.stage] : undefined;
  const label = STAGES.find((x) => x.id === t.stage)?.label ?? "starting";
  const p = t.progress && t.progress.stage === t.stage ? t.progress : undefined;
  if (p?.pct != null && s?.secondaryStatus === "Training") return `${label}: ${p.pct.toFixed(0)} %${p.etaS ? `, ETA ${dur(p.etaS)}` : ""}`;
  return `${label}${s?.secondaryStatus ? `: ${s.secondaryStatus}` : ""}`;
}

function suggestName(ds?: Dataset, recipe?: string): string {
  const base = `${ds?.name ?? "model"}_${recipe === "smolvla" ? "smolvla_scratch" : "smolvla_ft"}`;
  const s = base.toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^[^a-z]+/, "").replace(/_+/g, "_").slice(0, 60);
  return s.length >= 3 ? s : `model_${s}`;
}

function datasetIssues(ds: Dataset, r?: TrainingRecipe): string[] {
  const why: string[] = [];
  const s = ds.summary;
  if (r?.requires_language && !(s?.tasks || ds.tasks?.length)) why.push("no task string");
  const robots = ds.compatibleRobots ?? (ds.robot ? [ds.robot] : []);
  if (!robots.length) why.push("matches no robot here");
  if (r?.max_cameras && (s?.cameras?.length ?? 0) > r.max_cameras) why.push(`more than ${r.max_cameras} cameras`);
  return why;
}

function NewTrainingForm({ catalog, recipes, datasets, initial, onCancel }: {
  catalog: Catalog; recipes: TrainingRecipe[]; datasets: Dataset[];
  initial: { dataset?: string; recipe?: string }; onCancel: () => void;
}) {
  const usable = datasets.filter((d) => d.status === "succeeded");
  const [recipe, setRecipe] = useState(initial.recipe && recipes.some((r) => r.name === initial.recipe) ? initial.recipe : recipes[0]?.name);
  const r = recipes.find((x) => x.name === recipe);
  const [datasetId, setDatasetId] = useState(initial.dataset ?? usable[0]?.datasetId);
  const ds = usable.find((d) => d.datasetId === datasetId);
  const [name, setName] = useState(suggestName(ds, recipe));
  const [nameTouched, setNameTouched] = useState(false);
  const [steps, setSteps] = useState(String(r?.defaults.steps ?? 20000));
  const [batch, setBatch] = useState(String(r?.defaults.batch_size ?? 16));
  const [instance, setInstance] = useState(r?.instanceTypes[0]?.name);
  const [spot, setSpot] = useState(false);
  const [smoke, setSmoke] = useState(true);
  const [accept, setAccept] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { if (!nameTouched) setName(suggestName(ds, recipe)); }, [ds, recipe, nameTouched]);
  useEffect(() => {
    if (!r) return;
    setSteps(String(r.defaults.steps)); setBatch(String(r.defaults.batch_size));
    setInstance((cur) => (r.instanceTypes.some((i) => i.name === cur) ? cur : r.instanceTypes[0]?.name));
    setAccept(false);
  }, [r]);
  const it = r?.instanceTypes.find((i) => i.name === instance);
  const hours = it?.stepRate ? (Number(steps) / it.stepRate + 35 * 60) / 3600 : null;
  const issues = ds ? datasetIssues(ds, r) : [];
  const robots = ds ? (ds.compatibleRobots ?? (ds.robot ? [ds.robot] : [])) : [];
  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const t = await api.createTraining({ dataset: datasetId!, recipe: recipe!, modelName: name, steps: Number(steps),
        batchSize: Number(batch), instanceType: instance, spot, smoke, acceptLicence: accept || undefined });
      go(`#/training/${t.trainingId}`);
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  const blocked = !ds || !r || !!issues.length || (r.licence.requires_accept && !accept) || !/^[a-z][a-z0-9_]{2,62}$/.test(name);
  return (
    <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <Form errorText={error ?? undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button formAction="none" variant="link" onClick={onCancel}>Cancel</Button>
          <Button variant="primary" formAction="submit" loading={busy} disabled={blocked}>Start training</Button>
        </SpaceBetween>}>
        <SpaceBetween size="l">
          <Container header={<Header variant="h2" description="What the model learns from, and how.">New training job</Header>}>
            <SpaceBetween size="l">
              <FormField label="Dataset" description="A finished dataset: exported from runs or imported from Hugging Face."
                errorText={issues.length ? `This dataset can't train this recipe: ${issues.join("; ")}` : undefined}>
                <Select selectedOption={ds ? { value: ds.datasetId, label: ds.name } : null}
                  onChange={({ detail }) => setDatasetId(detail.selectedOption.value!)} filteringType="auto"
                  empty="No finished dataset yet: export one from runs or import one on the Datasets page"
                  options={usable.map((d) => ({ value: d.datasetId, label: d.name,
                    description: `${d.summary?.episodes ?? "?"} episodes · ${d.origin === "huggingface" ? (d.source as DatasetSource | undefined)?.hub
                      : d.origin === "isaaclab_expert" ? `RL expert ${(d.source as ExpertSource | undefined)?.model ?? ""}` : `${d.runs?.length ?? 0} run(s)`}`,
                    tags: [(d.compatibleRobots ?? (d.robot ? [d.robot] : [])).map((x) => displayName(catalog.robots, x)).join(", ") || "no robot"] }))} />
              </FormField>
              <FormField label="Recipe" description="Both train SmolVLA (450M): one fine-tunes a robot-pretrained base, the other trains the action expert from scratch.">
                <Tiles value={recipe ?? null} onChange={({ detail }) => setRecipe(detail.value)} columns={2}
                  items={recipes.map((x) => ({ value: x.name, label: x.display_name, description:
                    <SpaceBetween size="xxs"><span>{x.description}</span>
                      <StatusIndicator type={x.licence.class === "clean" ? "success" : "warning"}>
                        licence {x.licence.class === "clean" ? "clean" : `${x.licence.class}: acknowledgement needed`}</StatusIndicator></SpaceBetween> }))} />
              </FormField>
              {r?.licence.requires_accept && (
                <Alert type="warning" header="Licence of the base weights">
                  <SpaceBetween size="xs">
                    <span>{r.licence.summary} <Link external href={r.licence.url}>Read the terms</Link>.</span>
                    <Checkbox checked={accept} onChange={({ detail }) => setAccept(detail.checked)}>
                      I have read the terms; the model inherits them (recorded on the training job and in its licence notice).
                    </Checkbox>
                  </SpaceBetween>
                </Alert>
              )}
              <ColumnLayout columns={2}>
                <FormField label="Model name" description="The trained model's package name: what you pick when you start a run."
                  constraintText="lower-case letters, digits and underscores, starting with a letter">
                  <Input value={name} onChange={({ detail }) => { setName(detail.value); setNameTouched(true); }} />
                </FormField>
                <FormField label="Robot" description="The embodiment the dataset's layout matches.">
                  <Box padding={{ top: "xs" }}>{robots.map((x) => displayName(catalog.robots, x)).join(", ") || "–"}</Box>
                </FormField>
              </ColumnLayout>
            </SpaceBetween>
          </Container>
          <Container header={<Header variant="h2" description="One GPU, one process: a larger instance only adds memory.">Compute</Header>}>
            <SpaceBetween size="l">
              <ColumnLayout columns={3}>
                <FormField label="Training steps" constraintText={`default ${r?.defaults.steps ?? "?"}`}>
                  <Input type="number" value={steps} onChange={({ detail }) => setSteps(detail.value)} />
                </FormField>
                <FormField label="Batch size" constraintText={`default ${r?.defaults.batch_size ?? "?"}`}>
                  <Input type="number" value={batch} onChange={({ detail }) => setBatch(detail.value)} />
                </FormField>
                <FormField label="Instance type">
                  <Select selectedOption={it ? { value: it.name, label: it.name, description: `${it.gpu}, ${it.gpuMemoryGb} GB` } : null}
                    onChange={({ detail }) => setInstance(detail.selectedOption.value!)}
                    options={(r?.instanceTypes ?? []).map((i) => ({ value: i.name, label: i.name, description: `${i.gpu}, ${i.gpuMemoryGb} GB` }))} />
                </FormField>
              </ColumnLayout>
              <ColumnLayout columns={3}>
                <Toggle checked={smoke} onChange={({ detail }) => setSmoke(detail.checked)}
                  description="200 steps first, on the same instance; the training job starts only if it passes.">Smoke test (recommended)</Toggle>
                <Toggle checked={spot} onChange={({ detail }) => setSpot(detail.checked)}
                  description="Cheaper; an interruption resumes from the last checkpoint.">Managed Spot</Toggle>
                <Box>
                  <Box variant="awsui-key-label">Estimated training time</Box>
                  <div>{hours ? `≈ ${hours.toFixed(1)} h` : "measured by the smoke test"}</div>
                  <Box variant="small">Billed per second of the instance; see the <Link external href="https://aws.amazon.com/sagemaker/pricing/">SageMaker pricing</Link> page for rates.</Box>
                </Box>
              </ColumnLayout>
            </SpaceBetween>
          </Container>
        </SpaceBetween>
      </Form>
    </form>
  );
}

function DeleteTrainingModal({ t, onClose }: { t: Training; onClose: () => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const confirm = async () => {
    setBusy(true);
    try {
      await api.deleteTraining(t.trainingId);
      go("#/training");
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  return (
    <Modal visible onDismiss={onClose} header={`Delete training job "${t.displayName}"?`}
      footer={<Box float="right"><SpaceBetween direction="horizontal" size="xs">
        <Button variant="link" onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="primary" onClick={confirm} loading={busy}>Delete</Button>
      </SpaceBetween></Box>}>
      <SpaceBetween size="m">
        <Box>This deletes its checkpoints, outputs and logs in S3{t.model ? <>, and the model <b>{t.model.name}</b>: runs can no longer pick it</> : null}.
          The dataset is kept. This can't be undone.</Box>
        {error && <Alert type="error">{error}</Alert>}
      </SpaceBetween>
    </Modal>
  );
}

function TrainingDetail({ id, catalog }: { id: string; catalog: Catalog | null }) {
  const [t, setT] = useState<Training | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [del, setDel] = useState(false);
  const [busy, setBusy] = useState(false);
  const refresh = useCallback(() => {
    api.getTraining(id).then((x) => { setT(x); setError(null); }).catch((e) => setError(errText(e)));
  }, [id]);
  const recording = t?.demo?.status === "running" || t?.demo?.status === "waiting";
  const active = t ? (!TERMINAL.has(t.status) || recording) : true;
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, active ? 15000 : 120000);
    return () => clearInterval(timer);
  }, [refresh, active]);
  const model = t?.model ? catalog?.models.find((m) => m.name === t.model!.name) : undefined;
  const cancel = async () => {
    setBusy(true);
    try { setT(await api.cancelTraining(id)); } catch (e) { setError(errText(e)); }
    setBusy(false);
  };
  const recordDemo = async (force = false) => {
    setError(null);
    try { setT(await api.recordDemo(id, force)); } catch (e) { setError(errText(e)); }
  };
  const rl = t?.kind === "rl";
  const stages = rl ? STAGES.filter((s) => s.id !== "stage").map((s) => s.id === "smoke"
    ? { ...s, what: "A few iterations on the training instance. Gate: clean exit, finite reward, the exported policy bundle loads and gives an action of the declared width" } : s)
    : t?.kind === "component" ? STAGES.filter((s) => s.id === "train").map((s) => ({ ...s,
      what: "the recipe component's train() on the dataset, with its bundle as the code channel; the model is registered when it completes" }))
    : STAGES;
  const ran = (s: "stage" | "smoke" | "train") => !!t?.stages[s];
  const sm = t?.smokeResult;
  const comp = (t as { component?: { name?: string; bundle?: string; git?: { path?: string; commit?: string } } } | null)?.component;
  const simulate = model ? `#/simulation?robot=${model.robots?.[0] ?? ""}&controller=${model.control_stacks?.[0] ?? ""}&model=${model.name}${model.tasks?.[0] ? `&task=${model.tasks[0]}` : ""}` : null;
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Training", href: "#/training" }, { text: t?.displayName ?? id, href: `#/training/${id}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1"
        description={t ? (t.kind === "rl"
          ? `Reinforcement learning (Isaac Lab ${t.task ?? ""}) · ${t.robot ? `policy for ${displayName(catalog?.robots, t.robot)}` : "platform test"} · recipe ${t.recipe}`
          : t.kind === "component"
          ? `Recipe component ${comp?.name ?? ""} · model for ${displayName(catalog?.robots, t.robot ?? "")} · dataset ${t.datasetName ?? t.datasetId}`
          : `${displayName(catalog?.controllers, t.controlStacks?.[0] ?? "")} model for ${displayName(catalog?.robots, t.robot ?? "")} · recipe ${t.recipe} · dataset ${t.datasetName ?? t.datasetId}`) : undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />
          {t && !TERMINAL.has(t.status) && <Button onClick={cancel} loading={busy} disabled={t.stopRequested}>{t.stopRequested ? "Stopping…" : "Cancel"}</Button>}
          {t && TERMINAL.has(t.status) && <Button onClick={() => setDel(true)}>Delete</Button>}
          {t && t.kind === "rl" && TERMINAL.has(t.status) && t.iterations && (
            <Button loading={busy} onClick={async () => {
              setBusy(true);
              try {
                const n = await api.createTraining({ recipe: t.recipe, modelName: `${t.modelName}_x2`.slice(0, 63), iterations: t.iterations! * 2,
                  numEnvs: t.numEnvs, seed: t.seed, smoke: false, acceptLicence: true, resumeFrom: t.trainingId });
                go(`#/training/${n.trainingId}`);
              } catch (e) { setError(errText(e)); }
              setBusy(false);
            }}>Continue training (×2 iterations)</Button>
          )}
          {simulate && <Button variant="primary" onClick={() => go(simulate)}>Simulate with this model</Button>}
        </SpaceBetween>}>{t?.displayName ?? "Training job"}</Header>}>
      <SpaceBetween size="l">
        {error && <Alert type="error">{error}</Alert>}
        {!t && !error && <Spinner size="large" />}
        {del && t && <DeleteTrainingModal t={t} onClose={() => setDel(false)} />}
        {t && (
          <>
            {t.failureReason && <Alert type="error" header="Training failed">{t.failureReason}</Alert>}
            {t.status === "waiting" && (
              <Alert type="info" header="Waiting for an instance">
                No instance type this recipe can use can start the {t.waitingStage ?? "next"} stage now; it starts by itself when one is free.
                {t.waitingReason ? <Box variant="small">{t.waitingReason}</Box> : null}
              </Alert>
            )}
            {t.status === "succeeded" && t.model && (
              <Alert type="success" header={`Model ${t.model.name} is registered`}>
                {t.kind === "rl"
                  ? "It is a locomotion policy bundle: the simulator's robot adapter loads it in place of the bundled policy. The reward is the training reward, not a simulated episode verdict; run it to measure that."
                  : <>Pick it when you start a run with {(t.controlStacks ?? []).map((c) => displayName(catalog?.controllers, c)).join(", ")}.
                {t.kind === "component" ? " The metrics are the component's own; simulate it to measure task success."
                  : " The held-out error measures open-loop predictions on recorded episodes; simulate it to measure task success."}</>}
              </Alert>
            )}
            {rl && t.media && <DemoResult t={t} simulate={simulate} onSimulate={() => simulate && go(simulate)} onRecordDemo={(force) => recordDemo(!!force)} />}
            {rl && t.status === "succeeded" && <TransferPanel trainingId={t.trainingId} />}
            <Table variant="container" header={<Header variant="h2" description="Each stage is one SageMaker training job; the next starts when it completes.">Stages</Header>}
              items={stages} trackBy="id" wrapLines
              columnDefinitions={[
                { id: "s", header: "Stage", cell: (s) => <SpaceBetween size="xxxs"><b>{s.label}</b><Box variant="small">{s.what}</Box></SpaceBetween> },
                { id: "st", header: "Status", minWidth: 130, cell: (s) => {
                  const ind = stageIndicator(t.stages[s.id], (s.id === "stage" && ran("smoke")) || (s.id === "smoke" && !t.smoke && ran("train")));
                  return <StatusIndicator type={ind.type}>{ind.text}</StatusIndicator>;
                } },
                { id: "m", header: "Detail", cell: (s) => t.stages[s.id]?.failureReason ?? t.stages[s.id]?.message ?? "–" },
                { id: "d", header: "Duration", cell: (s) => duration(t.stages[s.id]?.startedAt, t.stages[s.id]?.endedAt) },
                { id: "i", header: "Instance", cell: (s) => {
                  const st = t.stages[s.id];
                  if (!st?.instanceType) return "–";
                  const moved = (st.attempts ?? []).map((a) => a.instanceType).join(", ");
                  const c = t.cost?.stages?.[s.id];
                  return <span title={moved ? `tried first: ${moved}` : undefined}>{st.instanceType}{moved ? " (fallback)" : ""}{c?.usd != null ? ` · $${c.usd.toFixed(2)}` : ""}</span>;
                } },
                { id: "l", header: "Job", minWidth: 170, cell: (s) => t.stages[s.id]?.consoleUrl
                  ? <SpaceBetween direction="horizontal" size="xs"><Link external href={t.stages[s.id]!.consoleUrl!}>SageMaker</Link>
                      <Link external href={t.stages[s.id]!.logsUrl!}>Logs</Link></SpaceBetween> : "–" },
              ]} />
            <ColumnLayout columns={t.kind === "component" ? 1 : 2}>
              {t.kind !== "component" && <Container header={<Header variant="h2" description={rl ? "Not a score: a few iterations learn nothing. It checks that the run works end to end." : "Not a score: after 200 steps a policy is expected to lose to holding still. It checks that the run works end to end."}>Smoke test</Header>}>
                {sm ? (
                  <KeyValuePairs columns={2} items={[
                    { label: "Gate", value: <StatusIndicator type={sm.passed ? "success" : "error"}>{sm.passed ? "passed" : "failed"}</StatusIndicator> },
                    ...(rl ? [
                      { label: "Iteration time", value: sm.iterationS ? `${sm.iterationS.toFixed(2)} s` : "–" },
                      { label: "Exported policy", value: sm.bundleCheck ? (sm.bundleCheck.ok ? `loads (${sm.bundleCheck.obs_dim} → ${sm.bundleCheck.action_dim})` : `failed: ${sm.bundleCheck.error ?? ""}`) : "–" },
                    ] : [
                      { label: "Step rate", value: sm.stepRate ? `${sm.stepRate.toFixed(2)} steps/s` : "–" },
                      { label: "Offline reload", value: sm.reloadOk === false ? "failed" : sm.reloadOk ? "ok" : "–" },
                      { label: "Held-out error", value: ratioText(sm.heldOut) },
                    ]),
                    ...(sm.reasons.length ? [{ label: "Why it failed", value: <ul>{sm.reasons.map((x) => <li key={x}>{x}</li>)}</ul> }] : []),
                  ]} />
                ) : <Box color="text-status-inactive">{t.smoke ? "Not run yet." : "Skipped for this training job."}</Box>}
              </Container>}
              <Container header={<Header variant="h2" description={rl ? "Isaac Lab's mean training reward (higher is better); not comparable across recipes." : t.kind === "component" ? "The metrics the recipe component's train() reported." : "Mean absolute joint error on held-out episodes, against a policy that holds the arm still. Below 1.0 beats holding still."}>Result</Header>}>
                {t.result && rl ? (
                  <KeyValuePairs columns={2} items={[
                    { label: "Mean reward", value: <Box fontSize="heading-m">{t.result.firstReward?.toFixed(1) ?? "–"} → {t.result.lastReward?.toFixed(1) ?? "–"}</Box> },
                    { label: "Iterations", value: t.result.iterations?.toLocaleString() ?? "–" },
                    { label: "Seconds per iteration", value: t.result.iterationS?.toFixed(2) ?? "–" },
                    { label: "Model", value: model ? <Link href={`#/models/${model.name}`} onFollow={follow(`#/models/${model.name}`)}>{model.display_name}</Link> : t.model?.name ?? "–" },
                  ]} />
                ) : t.result && t.kind === "component" ? (
                  <KeyValuePairs columns={2} items={[
                    ...metricEntries(t.result).map(([k, v]) => ({ label: k, value: v })),
                    { label: "Model", value: model ? <Link href={`#/models/${model.name}`} onFollow={follow(`#/models/${model.name}`)}>{model.display_name}</Link> : t.model?.name ?? "–" },
                  ]} />
                ) : t.result ? (
                  <KeyValuePairs columns={2} items={[
                    { label: "Held-out error", value: <Box fontSize="heading-m">{ratioText(t.result)}</Box> },
                    { label: "Episodes held out", value: t.result.episodes?.join(", ") ?? "–" },
                    { label: "Checkpoint", value: t.result.checkpointStep != null ? `step ${t.result.checkpointStep}` : "–" },
                    { label: "Model", value: model ? <Link href={`#/models/${model.name}`} onFollow={follow(`#/models/${model.name}`)}>{model.display_name}</Link> : t.model?.name ?? "–" },
                  ]} />
                ) : <Box color="text-status-inactive">{t.status === "succeeded" ? "No evaluation recorded." : "Available when training completes."}</Box>}
              </Container>
            </ColumnLayout>
            {t.parity && (
              <Table variant="container" items={t.parity.segments} trackBy={(x) => x.cmd.join(",")}
                header={<Header variant="h2" description={`The trained policy and Isaac Sim's bundled ${t.parity.spec ?? ""} policy, run by the simulator's own policy runner on a flat plane. Mean tracking error per command (m/s or rad/s); the gate allows ours up to ${t.parity.tolerance} above the bundled one, and no fall.`}
                  info={<StatusIndicator type={t.parity.ok ? "success" : "error"}>{t.parity.ok ? "passed" : `failed: ${t.parity.why ?? ""}`}</StatusIndicator>}>Parity gate</Header>}
                columnDefinitions={[
                  { id: "c", header: "Command [vx, vy, wz]", cell: (x) => `[${x.cmd.join(", ")}]` },
                  { id: "b", header: "Bundled policy error", cell: (x) => x.bundled?.toFixed(3) ?? "–" },
                  { id: "o", header: "Ours error", cell: (x) => x.ours?.toFixed(3) ?? "–" },
                ]} />
            )}
            {t.parity?.terrain && (
              <Container header={<Header variant="h2" description={`Three walks from the start to the far end of ${t.parity.terrain.scene ?? "the terrain scene"} in the simulator's policy runner, with the height scan. Measured, not gated: the fleet suite on the scene is the measurement.`}>Terrain walks</Header>}>
                <KeyValuePairs columns={2} items={(["ours", "bundled"] as const).map((k) => {
                  const w = t.parity?.terrain?.[k];
                  return {
                    label: k === "ours" ? "Trained policy" : `Bundled ${t.parity?.spec ?? ""} policy (flat)`,
                    value: !w ? "–" : w.error ? `error: ${w.error}` :
                      `${w.reached_walks ?? (w.reached ? 1 : 0)} of ${w.of ?? 1} walks reached the far end; farthest x = ${w.max_x ?? "–"} m${w.fell ? `; fell at x = ${w.fell_at?.[0] ?? "?"} m` : ""}`,
                  };
                })} />
              </Container>
            )}
            <TrainingMonitor key={t.trainingId} t={t} />
            <Container header={<Header variant="h2">Configuration</Header>}>
              <KeyValuePairs columns={4} items={[
                { label: "Recipe", value: t.recipe },
                { label: "Policy", value: t.policyType ?? "–" },
                ...(rl ? [
                  { label: "Task", value: t.task ?? "–" },
                  { label: "Robot", value: t.robot ? <Link href={`#/robots/${t.robot}`} onFollow={follow(`#/robots/${t.robot}`)}>{displayName(catalog?.robots, t.robot)}</Link> : "–" },
                  { label: "Iterations × environments", value: `${(t.iterations ?? 0).toLocaleString()} × ${(t.numEnvs ?? 0).toLocaleString()}` },
                  { label: "Seed", value: String(t.seed ?? "–") },
                ] : t.kind === "component" ? [
                  { label: "Component", value: comp?.name ?? "–" },
                  { label: "Bundle", value: comp?.bundle ? <Box variant="code">{comp.bundle.slice(0, 12)}</Box> : "–" },
                  { label: "Source", value: comp?.git?.path ? `${comp.git.path}${comp.git.commit ? ` @ ${comp.git.commit.slice(0, 7)}` : ""}` : "uploaded folder" },
                  { label: "Dataset", value: <Link href={`#/datasets/${t.datasetId}`} onFollow={follow(`#/datasets/${t.datasetId}`)}>{t.datasetName ?? t.datasetId}</Link> },
                  { label: "Robot", value: t.robot ? <Link href={`#/robots/${t.robot}`} onFollow={follow(`#/robots/${t.robot}`)}>{displayName(catalog?.robots, t.robot)}</Link> : "–" },
                ] : [
                  { label: "Dataset", value: <Link href={`#/datasets/${t.datasetId}`} onFollow={follow(`#/datasets/${t.datasetId}`)}>{t.datasetName ?? t.datasetId}</Link> },
                  { label: "Robot", value: <Link href={`#/robots/${t.robot}`} onFollow={follow(`#/robots/${t.robot}`)}>{displayName(catalog?.robots, t.robot ?? "")}</Link> },
                  { label: "Steps × batch", value: `${t.steps?.toLocaleString() ?? "–"} × ${t.batchSize ?? "–"}` },
                  { label: "Action chunk", value: String(t.chunk ?? "–") },
                ]),
                { label: "Instance", value: `${t.instanceType}${t.spot ? " (Spot)" : ""}${t.preferredInstanceType && t.preferredInstanceType !== t.instanceType ? ` (recipe's first choice ${t.preferredInstanceType} had no capacity)` : ""}` },
                { label: "Cost", value: <span title={t.cost ? `${t.cost.basis}; ${t.cost.region} list prices of ${t.cost.pricesChecked}` : undefined}>{usd(t.cost)}</span> },
                { label: "Estimated time", value: t.estimatedHours ? `≈ ${t.estimatedHours.toFixed(1)} h` : "–" },
                { label: "Time limit", value: t.trainMaxRuntimeS ? `${(t.trainMaxRuntimeS / 3600).toFixed(1)} h` : "–" },
                { label: "Licence", value: `${t.licenceClass ?? "–"}${t.acceptLicence ? " (acknowledged)" : ""}` },
                { label: "Created", value: `${new Date(t.createdAt).toLocaleString()} by ${t.createdBy ?? "?"}` },
                { label: "Mode", value: t.mode },
              ]} />
            </Container>
          </>
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function TrainingView({ itemId, query }: { itemId?: string; query?: URLSearchParams }) {
  const { catalog, error: catError } = useCatalog();
  const [items, setItems] = useState<Training[] | null>(null);
  const [recipes, setRecipes] = useState<{ items: (TrainingRecipe | RlRecipe)[]; mode: string } | null>(null);
  const [showRl, setShowRl] = useState(false);
  const [datasets, setDatasets] = useState<Dataset[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const wantNew = query?.get("new") === "1";
  const [showForm, setShowForm] = useState(wantNew);
  useEffect(() => { if (wantNew) setShowForm(true); }, [wantNew]);
  const refresh = useCallback(() => {
    api.listTrainings().then((x) => { setItems(x); setError(null); }).catch((e) => setError(errText(e)));
  }, []);
  const active = items?.some((x) => !TERMINAL.has(x.status)) ?? false;
  useEffect(() => {
    if (itemId) return;
    refresh();
    const timer = setInterval(refresh, active ? 15000 : 60000);
    return () => clearInterval(timer);
  }, [refresh, active, itemId]);
  useEffect(() => {
    if (itemId || !(showForm || showRl)) return;
    api.trainingRecipes().then(setRecipes).catch((e) => setError(errText(e)));
    if (showForm) api.listDatasets(200).then(setDatasets).catch((e) => setError(errText(e)));
  }, [itemId, showForm, showRl]);
  const vlaRecipes = useMemo(() => (recipes?.items ?? []).filter((r): r is TrainingRecipe => !("kind" in r)), [recipes]);
  // a recipe without a robot (the Cartpole pipeline test) trains no model a run can load: not offered here
  const rlRecipes = useMemo(() => (recipes?.items ?? []).filter((r): r is RlRecipe => "kind" in r && (r as RlRecipe).kind === "rl" && (r as RlRecipe).robot != null), [recipes]);
  const policyRecipes = useMemo(() => vlaRecipes.filter((r) => !query?.get("policy") || r.policy_type === query.get("policy")),
    [vlaRecipes, query]);
  if (itemId) return <TrainingDetail id={itemId} catalog={catalog} />;
  const close = () => { setShowForm(false); if (wantNew) go("#/training"); };
  return (
    <ContentLayout header={<Header variant="h1"
      description="Fine-tune a policy on a dataset as SageMaker training jobs. The result is a model the matching control stack runs, so it can be simulated on the same episodes as the published models."
      actions={<SpaceBetween direction="horizontal" size="xs">
        <Button onClick={() => { setShowRl(true); setShowForm(false); }} disabled={!catalog}>New RL job</Button>
        <Button variant="primary" onClick={() => { setShowForm(true); setShowRl(false); }} disabled={!catalog}>New training job</Button>
      </SpaceBetween>}>Training</Header>}>
      <SpaceBetween size="l">
        {(catError || error) && <Alert type="error">{catError ?? error}</Alert>}
        {recipes?.mode === "stub" && (showForm || showRl) && (
          <Alert type="info" header="Training is not deployed">This deployment has no RobotsSimTraining stack: a training job is
            recorded and fails at once. Deploy the stack and build the training image first (README, "Training").</Alert>
        )}
        {showForm && catalog && recipes && datasets && (
          <NewTrainingForm catalog={catalog} recipes={policyRecipes.length ? policyRecipes : vlaRecipes} datasets={datasets}
            initial={{ dataset: query?.get("dataset") ?? undefined, recipe: query?.get("recipe") ?? undefined }} onCancel={close} />
        )}
        {showForm && (!recipes || !datasets) && !error && <Spinner />}
        {showRl && recipes && <NewRlTrainingForm recipes={rlRecipes} onCancel={() => setShowRl(false)} />}
        {showRl && !recipes && !error && <Spinner />}
        <Table
          header={<Header variant="h2" counter={items ? `(${items.length})` : undefined}
            actions={<Button iconName="refresh" ariaLabel="Refresh" onClick={refresh} />}>Training jobs</Header>}
          loading={!items && !error} loadingText="Loading training jobs" items={items ?? []} trackBy="trainingId" wrapLines
          empty={<Box textAlign="center" color="inherit">No training jobs yet. Start one from a dataset, or an RL job.</Box>}
          columnDefinitions={[
            { id: "name", header: "Model", isRowHeader: true,
              cell: (x) => <Link href={`#/training/${x.trainingId}`} onFollow={follow(`#/training/${x.trainingId}`)}>{x.displayName}</Link> },
            { id: "status", header: "Status", minWidth: 140, cell: (x) => <StatusIndicator type={statusType(x.status)}>{stageSummary(x)}</StatusIndicator> },
            { id: "recipe", header: "Recipe", cell: (x) => x.recipe },
            { id: "dataset", header: "Dataset", cell: (x) => x.datasetId ? <Link href={`#/datasets/${x.datasetId}`} onFollow={follow(`#/datasets/${x.datasetId}`)}>{x.datasetName ?? x.datasetId}</Link> : "–" },
            { id: "robot", header: "Robot", cell: (x) => x.robot ? displayName(catalog?.robots, x.robot) : "–" },
            { id: "result", header: "Result", cell: (x) => resultText(x) },
            { id: "cost", header: "Cost", cell: (x) => usd(x.cost) },
            { id: "created", header: "Created", cell: (x) => new Date(x.createdAt).toLocaleString() },
          ]}
        />
      </SpaceBetween>
    </ContentLayout>
  );
}

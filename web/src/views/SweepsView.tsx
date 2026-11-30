// Sweeps (design §5.11): several RL training jobs of one recipe that differ in seed and one PPO setting, started from
// the web app; a sweep page with one row per member and the reward curves overlaid. Members run one per instance type
// at a time and wait for a free one (capacity fallback).
import { useEffect, useMemo, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import LineChart from "@cloudscape-design/components/line-chart";
import Link from "@cloudscape-design/components/link";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import Checkbox from "@cloudscape-design/components/checkbox";
import { api } from "../api/client";
import type { Catalog, Dataset, RlRecipe, RunDetail, Training } from "../api/types";
import { useCatalog } from "../useCatalog";
import { usd } from "../components/DemoResult";
import { statusType } from "../components/labels";
import { go } from "../nav";

const PARAMS = [
  { value: "", label: "Seeds only" },
  { value: "agent.algorithm.learning_rate", label: "Learning rate" },
  { value: "agent.algorithm.entropy_coef", label: "Entropy coefficient" },
  { value: "agent.algorithm.gamma", label: "Discount (gamma)" },
  { value: "agent.num_steps_per_env", label: "Steps per environment" },
  { value: "env.events.reset_object_position.params.prob", label: "Reset curriculum share (SO-101 lift)" },
];

function NewSweep({ recipes, onCreated }: { recipes: RlRecipe[]; onCreated: (id: string) => void }) {
  const [recipe, setRecipe] = useState(recipes.find((r) => r.name === "isaaclab_cartpole")?.name ?? recipes[0]?.name ?? "");
  const r = recipes.find((x) => x.name === recipe);
  const [prefix, setPrefix] = useState("sweep");
  const [seeds, setSeeds] = useState("1, 2, 3");
  const [param, setParam] = useState("");
  const [values, setValues] = useState("");
  const [iters, setIters] = useState("");
  const [ack, setAck] = useState(false);
  const [arm, setArm] = useState("");
  const [replay, setReplay] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const nums = (s: string) => s.split(",").map((x) => x.trim()).filter(Boolean).map(Number);
  const count = nums(seeds).length * (param ? Math.max(1, nums(values).length) : 1);
  const params = PARAMS.filter((p) => !p.value.startsWith("env.") || (r?.overrides ?? []).includes(p.value));
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.createSweep({
        recipe, modelName: prefix, acceptLicence: ack, smoke: false, seeds: nums(seeds),
        ...(iters ? { iterations: Number(iters) } : {}),
        ...(param ? { grid: { [param]: nums(values) } } : {}),
        ...(arm ? { armAction: arm } : {}),
        // an expert's metric: the replay of its own demonstrations in robots-sim (design §5.11)
        ...(r?.records && replay ? { evaluate: { scene: "so101_table_lift", task: "lift_cube", episodes: 20, replay: true } } : {}),
      });
      onCreated(res.sweepId);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    setBusy(false);
  };
  return (
    <Container header={<Header variant="h2" description="Training jobs of one recipe that differ in their seed and, optionally, one PPO setting (at most 12).">New sweep</Header>}>
      <SpaceBetween size="m">
        {error && <Alert type="error">{error}</Alert>}
        <ColumnLayout columns={3}>
          <FormField label="Recipe"><Select selectedOption={{ value: recipe, label: r?.display_name ?? recipe }}
            options={recipes.map((x) => ({ value: x.name, label: x.display_name }))} onChange={({ detail }) => setRecipe(detail.selectedOption.value!)} /></FormField>
          <FormField label="Model name prefix" description="members are <prefix>_1, _2, ..."><Input value={prefix} onChange={({ detail }) => setPrefix(detail.value)} /></FormField>
          <FormField label="Iterations" description={`default ${r?.defaults.iterations ?? ""}`}><Input value={iters} inputMode="numeric" onChange={({ detail }) => setIters(detail.value)} /></FormField>
          <FormField label="Seeds" description="comma-separated"><Input value={seeds} onChange={({ detail }) => setSeeds(detail.value)} /></FormField>
          <FormField label="Also vary"><Select selectedOption={params.find((p) => p.value === param) ?? params[0]} options={params} onChange={({ detail }) => setParam(detail.selectedOption.value!)} /></FormField>
          <FormField label="Values" description="comma-separated"><Input value={values} disabled={!param} onChange={({ detail }) => setValues(detail.value)} /></FormField>
          {(r?.armActions ?? []).length > 0 && (
            <FormField label="Arm action" description="limited: absolute targets at most 1.5 rad/s (transfers to robots-sim)">
              <Select selectedOption={{ value: arm, label: arm || "recipe default" }}
                options={[{ value: "", label: "recipe default" }, ...(r?.armActions ?? []).map((a) => ({ value: a, label: a }))]}
                onChange={({ detail }) => setArm(detail.selectedOption.value!)} />
            </FormField>
          )}
        </ColumnLayout>
        {r?.records && (
          <Checkbox checked={replay} onChange={({ detail }) => setReplay(detail.checked)}>
            Replay each member's demonstrations in robots-sim when it finishes (so101_table_lift, lift_cube, 20 episodes)
          </Checkbox>
        )}
        <Checkbox checked={ack} onChange={({ detail }) => setAck(detail.checked)}>I accept the NVIDIA Omniverse License Agreement for the training image.</Checkbox>
        <Button variant="primary" loading={busy} disabled={!ack || count < 1 || count > 12 || !prefix} onClick={start}>Start {count} training jobs</Button>
      </SpaceBetween>
    </Container>
  );
}

// A data-size sweep (design §5.11): SmolVLA trained on the first N episodes of one dataset for several N, each model
// evaluated open loop on the same held-out episodes and in robots-sim on the same seeded episodes.
function NewDataSizeSweep({ catalog, onCreated }: { catalog: Catalog; onCreated: (id: string) => void }) {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [sizes, setSizes] = useState("10, 25, 50");
  const [steps, setSteps] = useState("8000");
  const [prefix, setPrefix] = useState("data_size");
  const [episodes, setEpisodes] = useState("30");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.listDatasets(100).then((d) => setDatasets(d.filter((x) => x.status === "succeeded" && (x.compatibleRobots ?? []).length))).catch(() => undefined); }, []);
  const ds = datasets.find((d) => d.datasetId === dataset);
  const robot = ds?.compatibleRobots?.[0] ?? ds?.robot ?? "";
  const scenes = catalog.scenes.filter((x) => x.kind === "manipulation");
  const tasks = catalog.tasks.filter((x) => x.kind === "manipulation");
  const [scene, setScene] = useState(scenes.find((x) => x.name === "so101_table_lift")?.name ?? scenes[0]?.name ?? "");
  const [task, setTask] = useState(tasks.find((x) => x.name === "lift_cube")?.name ?? tasks[0]?.name ?? "");
  const ns = sizes.split(/[ ,]+/).filter(Boolean).map(Number).filter((x) => Number.isInteger(x) && x > 0);
  const start = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.createSweep({
        recipe: "smolvla_base", dataset, robot, modelName: prefix, steps: Number(steps), smoke: false, acceptLicence: true,
        grid: { datasetEpisodes: ns }, evaluate: { scene, task, episodes: Number(episodes), seed: 42 },
      }) as { sweepId: string };
      onCreated(res.sweepId);
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    setBusy(false);
  };
  return (
    <Container header={<Header variant="h2" description="How many demonstrations does the VLA need? SmolVLA is fine-tuned on the first N episodes of one dataset for each N; every model is evaluated on the same held-out episodes and then run in robots-sim on the same seeded episodes.">New data-size sweep</Header>}>
      <SpaceBetween size="m">
        {error && <Alert type="error">{error}</Alert>}
        <ColumnLayout columns={3}>
          <FormField label="Dataset"><Select selectedOption={ds ? { value: ds.datasetId, label: ds.name, description: `${ds.summary?.episodes ?? "?"} episodes` } : null}
            placeholder="Pick a dataset" options={datasets.map((d) => ({ value: d.datasetId, label: d.name, description: `${d.summary?.episodes ?? "?"} episodes · ${d.datasetId}` }))}
            onChange={({ detail }) => setDataset(detail.selectedOption.value!)} /></FormField>
          <FormField label="Episodes per model" description="the last 10 % are held out"><Input value={sizes} onChange={({ detail }) => setSizes(detail.value)} /></FormField>
          <FormField label="Steps per model"><Input value={steps} inputMode="numeric" onChange={({ detail }) => setSteps(detail.value)} /></FormField>
          <FormField label="Evaluation scene"><Select selectedOption={{ value: scene, label: scenes.find((x) => x.name === scene)?.display_name ?? scene }}
            options={scenes.map((x) => ({ value: x.name, label: x.display_name }))} onChange={({ detail }) => setScene(detail.selectedOption.value!)} /></FormField>
          <FormField label="Evaluation task"><Select selectedOption={{ value: task, label: tasks.find((x) => x.name === task)?.display_name ?? task }}
            options={tasks.map((x) => ({ value: x.name, label: x.display_name }))} onChange={({ detail }) => setTask(detail.selectedOption.value!)} /></FormField>
          <FormField label="Evaluation episodes"><Input value={episodes} inputMode="numeric" onChange={({ detail }) => setEpisodes(detail.value)} /></FormField>
          <FormField label="Model name prefix"><Input value={prefix} onChange={({ detail }) => setPrefix(detail.value)} /></FormField>
        </ColumnLayout>
        <Button variant="primary" loading={busy} disabled={!dataset || ns.length < 2 || ns.length > 12 || !prefix} onClick={start}>Start {ns.length} fine-tuning jobs</Button>
      </SpaceBetween>
    </Container>
  );
}

function DataSizeCurve({ members }: { members: Training[] }) {
  const [runs, setRuns] = useState<Record<string, RunDetail>>({});
  useEffect(() => {
    let live = true;
    Promise.all(members.filter((t) => t.evaluationRunId).map((t) => api.getRun(t.evaluationRunId!).then((r) => [t.trainingId, r] as const).catch(() => null)))
      .then((xs) => { if (live) setRuns(Object.fromEntries(xs.filter((x): x is readonly [string, RunDetail] => !!x))); });
    return () => { live = false; };
  }, [members]);
  const pts = members.filter((t) => t.datasetEpisodes).sort((a, b) => a.datasetEpisodes! - b.datasetEpisodes!);
  const sim = pts.flatMap((t) => { const m = runs[t.trainingId]?.metrics; return m?.successRate != null ? [{ x: t.datasetEpisodes!, y: m.successRate * 100 }] : []; });
  const lo = pts.flatMap((t) => { const ci = runs[t.trainingId]?.metrics?.successRateCI95; return ci ? [{ x: t.datasetEpisodes!, y: ci[0] * 100 }] : []; });
  const hi = pts.flatMap((t) => { const ci = runs[t.trainingId]?.metrics?.successRateCI95; return ci ? [{ x: t.datasetEpisodes!, y: ci[1] * 100 }] : []; });
  const held = pts.flatMap((t) => { const r = (t.result as { ratio?: number } | undefined)?.ratio; return r != null ? [{ x: t.datasetEpisodes!, y: r * 100 }] : []; });
  return (
    <Container header={<Header variant="h2" description="Success in robots-sim (with its 95 % interval) and the held-out joint error (% of holding still: lower is better), against the number of training episodes.">Data-size curve</Header>}>
      <LineChart xScaleType="linear" xTitle="training episodes" yTitle="%" height={280} hideFilter
        series={[{ title: "robots-sim success", type: "line", data: sim }, { title: "95 % interval low", type: "line", data: lo },
                 { title: "95 % interval high", type: "line", data: hi }, { title: "held-out error vs holding still", type: "line", data: held }]}
        empty="The points appear as the members finish their evaluation runs." />
    </Container>
  );
}

function SweepDetail({ id, members }: { id: string; members: Training[] }) {
  const [curves, setCurves] = useState<Record<string, { x: number; y: number }[]>>({});
  useEffect(() => {
    let live = true;
    Promise.all(members.map((t) => api.trainingMonitor(t.trainingId, "train").then((m) => [t.trainingId, m.series ?? []] as const).catch(() => [t.trainingId, []] as const)))
      .then((xs) => { if (live) setCurves(Object.fromEntries(xs.map(([k, pts]) => [k, pts.filter((p) => p.reward != null).map((p) => ({ x: p.step, y: p.reward as number }))]))); });
    return () => { live = false; };
  }, [members]);
  const series = members.filter((t) => curves[t.trainingId]?.length).map((t) => ({ title: t.modelName, type: "line" as const, data: curves[t.trainingId] }));
  return (
    <SpaceBetween size="l">
      <Table header={<Header variant="h2">Sweep {id}</Header>} items={members} trackBy="trainingId"
        columnDefinitions={[
          { id: "n", header: "Member", cell: (t) => <Link href={`#/training/${t.trainingId}`} onFollow={(e) => { e.preventDefault(); go(`#/training/${t.trainingId}`); }}>{t.modelName}</Link> },
          { id: "s", header: "Status", cell: (t) => <StatusIndicator type={statusType(t.status)}>{t.status}</StatusIndicator> },
          { id: "seed", header: "Seed", cell: (t) => t.seed ?? "–" },
          { id: "de", header: "Training episodes", cell: (t) => t.datasetEpisodes ?? "–" },
          { id: "ev", header: "robots-sim run", cell: (t) => t.evaluationRunId
            ? <Link href={`#/simulation/${t.evaluationRunId}`} onFollow={(e) => { e.preventDefault(); go(`#/simulation/${t.evaluationRunId}`); }}>open</Link>
            : t.evaluationError ?? "–" },
          { id: "o", header: "Setting", cell: (t) => (t as Training & { overrides?: string[] }).overrides?.join(" ") || "–" },
          { id: "i", header: "Instance", cell: (t) => t.instanceType },
          { id: "r", header: "Final reward", cell: (t) => t.result?.lastReward?.toFixed(2) ?? "–" },
          { id: "e", header: "Evaluation return", cell: (t) => t.media?.evaluation?.ours?.mean_return?.toFixed(2) ?? "–" },
          { id: "c", header: "Cost", cell: (t) => usd(t.cost) },
        ]} />
      {members.some((t) => t.datasetEpisodes) && <DataSizeCurve members={members} />}
      <Container header={<Header variant="h2" description="Mean training reward per iteration, every member on one chart.">Reward curves</Header>}>
        <LineChart series={series} xScaleType="linear" xTitle="iteration" yTitle="mean reward" height={260} hideFilter
          empty="The curves appear once the members train." />
      </Container>
    </SpaceBetween>
  );
}

export default function SweepsPanel({ sweepId }: { sweepId?: string }) {
  const [recipes, setRecipes] = useState<RlRecipe[]>([]);
  const [all, setAll] = useState<Training[]>([]);
  const [selected, setSelected] = useState<string | undefined>(sweepId);
  const { catalog } = useCatalog();
  useEffect(() => {
    api.trainingRecipes().then((r) => setRecipes(r.items.filter((x): x is RlRecipe => (x as RlRecipe).kind === "rl"))).catch(() => undefined);
    const load = () => api.listTrainings(200).then(setAll).catch(() => undefined);
    load();
    const t = setInterval(load, 60000);
    return () => clearInterval(t);
  }, []);
  const sweeps = useMemo(() => {
    const by: Record<string, Training[]> = {};
    for (const t of all) {
      const s = (t as Training & { sweepId?: string }).sweepId;
      if (s) (by[s] ??= []).push(t);
    }
    return by;
  }, [all]);
  const ids = Object.keys(sweeps).sort().reverse();
  return (
    <ContentLayout header={<Header variant="h1" description="Several training jobs that differ in one setting (seeds and a PPO setting for RL; the number of training episodes for SmolVLA), compared on one page.">Training sweeps</Header>}>
    <SpaceBetween size="l">
      <NewSweep recipes={recipes} onCreated={(id) => setSelected(id)} />
      {catalog && <NewDataSizeSweep catalog={catalog} onCreated={(id) => setSelected(id)} />}
      <Table header={<Header variant="h2">Sweeps</Header>} items={ids} trackBy={(x) => x} empty="No sweep yet."
        columnDefinitions={[
          { id: "i", header: "Sweep", cell: (x) => <Link onFollow={(e) => { e.preventDefault(); setSelected(x); }} href="#">{x}</Link> },
          { id: "m", header: "Members", cell: (x) => sweeps[x].length },
          { id: "r", header: "Recipe", cell: (x) => sweeps[x][0]?.recipe },
          { id: "d", header: "Done", cell: (x) => sweeps[x].filter((t) => ["succeeded", "failed", "cancelled"].includes(t.status)).length },
        ]} />
      {selected && sweeps[selected] && <SweepDetail id={selected} members={[...sweeps[selected]].sort((a, b) => a.trainingId.localeCompare(b.trainingId))} />}
    </SpaceBetween>
    </ContentLayout>
  );
}

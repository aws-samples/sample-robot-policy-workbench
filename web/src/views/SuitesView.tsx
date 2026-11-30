// Run suites: the same episodes for several variants of a robot (bundled locomotion policy, Isaac Lab's pretrained one,
// one trained here) or of an arm's policies (a VLA model, the replay of recorded demonstrations), every pair compared
// episode by episode.
import { useCallback, useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import Link from "@cloudscape-design/components/link";
import Multiselect from "@cloudscape-design/components/multiselect";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { Catalog, ComponentBundle, Dataset, Suite } from "../api/types";
import { statusType } from "../components/labels";
import { go } from "../nav";
import { useCatalog } from "../useCatalog";

const BUNDLED = "__bundled__";
const pct = (ci?: [number, number] | null) => (ci ? `${Math.round(ci[0] * 100)}–${Math.round(ci[1] * 100)} %` : "–");

function NewSuite({ catalog, onCreated }: { catalog: Catalog; onCreated: (s: Suite) => void }) {
  const legged = catalog.robots.filter((r) => (r.firmware_models ?? []).length > 0 || r.name === "quadruped" || r.name === "h1" || r.name === "go2");
  const [robot, setRobot] = useState(legged[0]?.name ?? catalog.robots[0]?.name ?? "");
  const robotDoc = catalog.robots.find((r) => r.name === robot);
  const models = catalog.models.filter((m) => robotDoc?.firmware_models?.includes(m.name));
  const [picked, setPicked] = useState<string[]>([BUNDLED]);
  const [episodes, setEpisodes] = useState("30");
  const [seed, setSeed] = useState("42");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const opts = [{ value: BUNDLED, label: "Bundled policy (NVIDIA, Isaac Sim)" },
    ...models.map((m) => ({ value: m.name, label: m.display_name, description: m.name }))];
  const create = async () => {
    setBusy(true);
    setError(null);
    try {
      onCreated(await api.createSuite({
        name: `patrol ${robot}`, robot, scene: "warehouse_demo", task: "waypoint_nav", controller: "nav2_waypoints",
        episodes: Number(episodes), seed: Number(seed),
        variants: picked.map((v) => (v === BUNDLED ? { label: "bundled" } : { label: v, model: v })),
      }));
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    setBusy(false);
  };
  return (
    <Container header={<Header variant="h2" description="A Nav2 waypoint patrol in the warehouse: one run per locomotion policy, all on the same seeded episodes.">New patrol suite</Header>}>
      <SpaceBetween size="m">
        {error && <Alert type="error">{error}</Alert>}
        <ColumnLayout columns={4}>
          <FormField label="Robot"><Select selectedOption={{ value: robot, label: robotDoc?.display_name ?? robot }}
            options={legged.map((r) => ({ value: r.name, label: r.display_name }))}
            onChange={({ detail }) => { setRobot(detail.selectedOption.value!); setPicked([BUNDLED]); }} /></FormField>
          <FormField label="Locomotion policies" description="2 to 6"><Multiselect options={opts}
            selectedOptions={opts.filter((o) => picked.includes(o.value))}
            onChange={({ detail }) => setPicked(detail.selectedOptions.map((o) => o.value!))} /></FormField>
          <FormField label="Episodes per policy" description="30 tells 90 % from 60 % apart"><Input value={episodes} inputMode="numeric" onChange={({ detail }) => setEpisodes(detail.value)} /></FormField>
          <FormField label="Seed"><Input value={seed} inputMode="numeric" onChange={({ detail }) => setSeed(detail.value)} /></FormField>
        </ColumnLayout>
        <Button variant="primary" loading={busy} disabled={picked.length < 2} onClick={create}>Start suite</Button>
      </SpaceBetween>
    </Container>
  );
}

const REPLAY = "__replay__";

const COMPONENT = "component:";

function NewArmSuite({ catalog, onCreated }: { catalog: Catalog; onCreated: (s: Suite) => void }) {
  const arms = catalog.robots.filter((r) => r.base_type === "arm");
  const [robot, setRobot] = useState(arms[0]?.name ?? "");
  const scenes = catalog.scenes.filter((x) => x.kind === "manipulation");
  const tasks = catalog.tasks.filter((x) => x.kind === "manipulation");
  const [scene, setScene] = useState(scenes.find((x) => x.name === "so101_table_lift")?.name ?? scenes[0]?.name ?? "");
  const [task, setTask] = useState(tasks.find((x) => x.name === "lift_cube")?.name ?? tasks[0]?.name ?? "");
  // policies: every model a stack runs for this arm, and the replay of a dataset's recorded actions
  const vla = catalog.controllers.filter((c) => (c.models ?? []).length > 0 && (c.robots ?? [robot]).includes(robot));
  const models = vla.flatMap((c) => catalog.models.filter((m) => c.models!.includes(m.name) && m.robots.includes(robot))
    .map((m) => ({ controller: c.name, model: m })));
  const [picked, setPicked] = useState<string[]>([REPLAY]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState("");
  const [episodes, setEpisodes] = useState("20");
  // robustness curve (design §5.7): every policy at each randomisation level of the task (RANDOMISATION)
  const taskDoc = tasks.find((x) => x.name === task);
  const [levels, setLevels] = useState<string[]>(["0"]);
  const lv = taskDoc?.randomisation ? levels : ["0"];
  const nVariants = picked.length * lv.length;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.listDatasets(100).then(setDatasets).catch(() => setDatasets([])); }, []);
  // components pushed with `rs push` (design §5.13): policies from folders, compared like models
  const [components, setComponents] = useState<ComponentBundle[]>([]);
  useEffect(() => { api.listComponents(robot).then(setComponents).catch(() => setComponents([])); }, [robot]);
  const usable = datasets.filter((d) => d.status === "succeeded" && (d.robot === robot || d.compatibleRobots?.includes(robot)));
  const opts = [{ value: REPLAY, label: "Replay of the dataset's recorded actions", description: "control stack replay" },
    ...models.map(({ controller, model }) => ({ value: `${controller}:${model.name}`, label: model.display_name, description: `${controller} · ${model.name}` })),
    ...components.map((c) => ({ value: `${COMPONENT}${c.bundle}`, label: `${c.name} (component)`,
      description: `${c.git?.commit ? `${c.git.path ?? ""}@${c.git.commit.slice(0, 10)}` : "local folder"} · ${c.bundle.slice(0, 8)}` }))];
  const create = async () => {
    setBusy(true);
    setError(null);
    try {
      const paramsAt = (level: string) => (dataset || level !== "0"
        ? { ...(dataset ? { REPLAY_DATASET: dataset } : {}), ...(level !== "0" ? { RANDOMISATION: level } : {}) }
        : undefined);
      const tag = (label: string, level: string) => (lv.length > 1 ? `${label} @${level}` : label);
      onCreated(await api.createSuite({
        name: `${task} ${robot}`, robot, scene, task, controller: vla[0]?.name ?? "replay",
        episodes: Number(episodes), seed: 42,
        variants: picked.flatMap((v) => lv.map((level) => {
          if (v === REPLAY) return { label: tag("replay", level), controller: "replay", params: paramsAt(level) };
          if (v.startsWith(COMPONENT)) {
            const c = components.find((x) => x.bundle === v.slice(COMPONENT.length))!;
            return { label: tag(`${c.name} ${c.bundle.slice(0, 6)}`, level), component: { bundle: c.bundle, git: c.git },
              params: paramsAt(level) };
          }
          const [controller, model] = v.split(":");
          return { label: tag(model, level), controller, model, params: paramsAt(level) };
        })),
      }));
    } catch (e) { setError(e instanceof Error ? e.message : String(e)); }
    setBusy(false);
  };
  if (!arms.length) return null;
  return (
    <Container header={<Header variant="h2" description="Arm policies on the same episodes. With recorded starts, every episode starts where a dataset's recorded episode started, so a policy is compared with the demonstrations it was trained on.">New arm suite</Header>}>
      <SpaceBetween size="m">
        <ColumnLayout columns={3}>
          <FormField label="Arm"><Select selectedOption={{ value: robot, label: arms.find((r) => r.name === robot)?.display_name ?? robot }}
            options={arms.map((r) => ({ value: r.name, label: r.display_name }))}
            onChange={({ detail }) => { setRobot(detail.selectedOption.value!); setPicked([REPLAY]); }} /></FormField>
          <FormField label="Scene"><Select selectedOption={{ value: scene, label: scenes.find((x) => x.name === scene)?.display_name ?? scene }}
            options={scenes.map((x) => ({ value: x.name, label: x.display_name }))} onChange={({ detail }) => setScene(detail.selectedOption.value!)} /></FormField>
          <FormField label="Task"><Select selectedOption={{ value: task, label: tasks.find((x) => x.name === task)?.display_name ?? task }}
            options={tasks.map((x) => ({ value: x.name, label: x.display_name }))} onChange={({ detail }) => setTask(detail.selectedOption.value!)} /></FormField>
          <FormField label="Policies" description="2 to 6"><Multiselect options={opts}
            selectedOptions={opts.filter((o) => picked.includes(o.value))}
            onChange={({ detail }) => setPicked(detail.selectedOptions.map((o) => o.value!))} /></FormField>
          <FormField label="Recorded starts" description="The replay needs a dataset"
            errorText={picked.includes(REPLAY) && !dataset ? "Pick the dataset to replay" : undefined}>
            <Select selectedOption={dataset ? { value: dataset, label: usable.find((d) => d.datasetId === dataset)?.name ?? dataset } : { value: "", label: "Task's own starts (seeded)" }}
              options={[{ value: "", label: "Task's own starts (seeded)" }, ...usable.map((d) => ({ value: d.datasetId, label: d.name, description: d.datasetId }))]}
              onChange={({ detail }) => setDataset(detail.selectedOption.value ?? "")} /></FormField>
          <FormField label="Episodes per policy"><Input value={episodes} inputMode="numeric" onChange={({ detail }) => setEpisodes(detail.value)} /></FormField>
          {taskDoc?.randomisation && (
            <FormField label="Randomisation levels" description="Each policy at each level: a robustness curve (0 none, 1 the task's ranges)"
              errorText={nVariants > 6 ? `${nVariants} variants: at most 6` : undefined}>
              <Multiselect options={["0", "0.5", "1", "1.5"].map((x) => ({ value: x, label: x }))}
                selectedOptions={levels.map((x) => ({ value: x, label: x }))}
                onChange={({ detail }) => setLevels(detail.selectedOptions.map((o) => o.value!).sort())} /></FormField>
          )}
        </ColumnLayout>
        {error && <Alert type="error">{error}</Alert>}
        <Button variant="primary" loading={busy} disabled={nVariants < 2 || nVariants > 6 || !lv.length || (picked.includes(REPLAY) && !dataset)} onClick={create}>Start suite</Button>
      </SpaceBetween>
    </Container>
  );
}

function SuiteDetail({ id }: { id: string }) {
  const [s, setS] = useState<Suite | null>(null);
  const [error, setError] = useState<string | null>(null);
  const refresh = useCallback(() => { api.getSuite(id).then(setS).catch((e) => setError(String(e))); }, [id]);
  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 30000);
    return () => clearInterval(t);
  }, [refresh]);
  if (error) return <Alert type="error">{error}</Alert>;
  if (!s) return null;
  return (
    <SpaceBetween size="l">
      <Table header={<Header variant="h2" description={`${s.scene} · ${s.task} · ${s.episodes} episodes · seed ${s.seed} · ${s.status} · $${(s.costUsd ?? 0).toFixed(2)} (estimate)`}>{s.name}</Header>}
        items={s.runs} trackBy="runId"
        columnDefinitions={[
          { id: "l", header: "Variant", cell: (r) => <Link href={`#/simulation/${r.runId}`} onFollow={(e) => { e.preventDefault(); go(`#/simulation/${r.runId}`); }}>{r.label}</Link> },
          { id: "s", header: "Status", cell: (r) => <StatusIndicator type={statusType(r.status ?? "")}>{r.status}</StatusIndicator> },
          { id: "k", header: "Succeeded", cell: (r) => r.metrics ? `${r.metrics.successes ?? 0}/${r.metrics.done ?? 0} of ${r.metrics.total ?? "?"}` : "–" },
          { id: "c", header: "95 % interval", cell: (r) => pct(r.metrics?.successRateCI95) },
          { id: "f", header: "Falls", cell: (r) => r.metrics?.falls ?? "–" },
          { id: "x", header: "Collisions", cell: (r) => r.metrics?.collisions ?? "–" },
          { id: "d", header: "Mean duration", cell: (r) => r.metrics?.meanDurationS != null ? `${r.metrics.meanDurationS.toFixed(0)} s` : "–" },
        ]} />
      <Table header={<Header variant="h2" description="Paired McNemar test on the shared episodes (Fisher on the totals when nothing pairs).">Pairwise comparison</Header>}
        items={s.pairs ?? []} trackBy={(p) => `${p.a}|${p.b}`} empty="Available when two runs have finished."
        columnDefinitions={[
          { id: "p", header: "Pair", cell: (p) => `${p.a} vs ${p.b}` },
          { id: "v", header: "Verdict", cell: (p) => p.error ?? <StatusIndicator type={p.verdict === "no difference" ? "info" : "success"}>{p.verdict}</StatusIndicator> },
          { id: "n", header: "Paired", cell: (p) => p.paired ?? "–" },
          { id: "o", header: "Only A / only B", cell: (p) => p.discordant ? `${p.discordant.onlyA} / ${p.discordant.onlyB}` : "–" },
          { id: "m", header: "p (McNemar)", cell: (p) => p.pMcNemar ?? "–" },
          { id: "e", header: "Episodes to tell apart", cell: (p) => p.episodesNeeded ? `≈ ${p.episodesNeeded}` : "–" },
        ]} />
    </SpaceBetween>
  );
}

export default function SuitesView({ itemId }: { itemId?: string }) {
  const { catalog } = useCatalog();
  const [items, setItems] = useState<Suite[]>([]);
  useEffect(() => { api.listSuites().then(setItems).catch(() => setItems([])); }, [itemId]);
  return (
    <ContentLayout header={<Header variant="h1" description="Several policies or control stacks on the same seeded episodes, compared pairwise.">Run suites</Header>}>
      <SpaceBetween size="l">
        {itemId ? <SuiteDetail id={itemId} /> : catalog && (
          <SpaceBetween size="l">
            <NewSuite catalog={catalog} onCreated={(s) => go(`#/suites/${s.suiteId}`)} />
            <NewArmSuite catalog={catalog} onCreated={(s) => go(`#/suites/${s.suiteId}`)} />
          </SpaceBetween>)}
        <Table header={<Header variant="h2">Suites</Header>} items={items} trackBy="suiteId" empty="No suite yet."
          columnDefinitions={[
            { id: "n", header: "Name", cell: (s) => <Link href={`#/suites/${s.suiteId}`} onFollow={(e) => { e.preventDefault(); go(`#/suites/${s.suiteId}`); }}>{s.name}</Link> },
            { id: "r", header: "Variants", cell: (s) => s.runs.map((r) => r.label).join(", ") },
            { id: "e", header: "Episodes", cell: (s) => s.episodes },
            { id: "c", header: "Created", cell: (s) => <Box>{new Date(s.createdAt).toLocaleString()}</Box> },
          ]} />
      </SpaceBetween>
    </ContentLayout>
  );
}

// Models: trained checkpoints of a policy (model packages, or trained here, design §5.10) that a control stack loads.
// Vocabulary: a *policy* is the architecture and its code (SmolVLA, ACT, pi0.5): what a control stack runs and what a
// training recipe trains. A *model* is one trained checkpoint of a policy, pinned to its weights: what a run picks.
// Models are grouped by policy, because only models of one policy are interchangeable in a control stack; a run
// picks the model, so models are compared on identical episodes (same robot, scene, task, seed).
import { useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import BreadcrumbGroup from "@cloudscape-design/components/breadcrumb-group";
import Button from "@cloudscape-design/components/button";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import Header from "@cloudscape-design/components/header";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Link from "@cloudscape-design/components/link";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { Catalog, ModelSummary, TransferTotal } from "../api/types";
import { go } from "../nav";
import { displayName, useCatalog } from "../useCatalog";

const follow = (href: string) => (e: CustomEvent) => { e.preventDefault(); go(href); };
const gb = (b?: number | null) => (b ? `${(b / 1e9).toFixed(2)} GB` : "–");

const POLICY_NAMES: Record<string, string> = { smolvla: "SmolVLA", act: "ACT", diffusion: "Diffusion Policy", pi0: "π0",
  pi05: "π0.5", xvla: "X-VLA", groot: "GR00T" };
export const policyName = (t: string) => POLICY_NAMES[t] ?? t;

function sourceLabel(m: ModelSummary): string {
  const s = m.source;
  if (m.trained) return "trained in robots-sim";
  if (!s.hub) return "–";
  return `${s.hub}${s.branch && s.branch !== "main" ? ` (${s.branch})` : ""}`;
}

function SourceCell({ m }: { m: ModelSummary }) {
  if (m.trained && m.training_id) {
    return <Link href={`#/training/${m.training_id}`} onFollow={follow(`#/training/${m.training_id}`)}>Trained here</Link>;
  }
  return m.source.url ? <Link external href={m.source.url}>{sourceLabel(m)}</Link> : <>{sourceLabel(m)}</>;
}

function simulateHref(m: ModelSummary): string {
  if (!m.control_stacks.length && m.firmware_robots?.length) return `#/simulation?robot=${m.firmware_robots[0]}&model=${m.name}`;
  const stack = m.control_stacks[0];
  return `#/simulation?robot=${m.robots[0]}${stack ? `&controller=${stack}` : ""}&model=${m.name}${m.tasks[0] ? `&task=${m.tasks[0]}` : ""}`;
}

function PolicyTable({ policy, models, catalog, transfer }: { policy: string; models: ModelSummary[]; catalog: Catalog;
  transfer: Record<string, TransferTotal> }) {
  const stacks = catalog.controllers.filter((c) => c.policy_types?.includes(policy));
  return (
    <Table
      variant="container"
      wrapLines
      header={<Header variant="h2" counter={`(${models.length})`}
        description={stacks.length
          ? <>Run by {stacks.map((c, i) => <span key={c.name}>{i ? ", " : ""}<Link href={`#/stacks/${c.name}`} onFollow={follow(`#/stacks/${c.name}`)}>{c.display_name}</Link></span>)}: any of these models can be picked for a run of it.</>
          : models.some((m) => m.firmware_robots?.length)
            ? "Run by the simulated firmware of the robot it was trained for: pick it as the robot's locomotion policy when you start a run."
            : "No control stack runs this policy yet."}
        actions={<Button onClick={() => go(`#/training?new=1&policy=${policy}`)}>Fine-tune a new model</Button>}>
        {policyName(policy)}</Header>}
      items={models}
      trackBy="name"
      columnDefinitions={[
        { id: "name", header: "Model", isRowHeader: true,
          cell: (m) => <Link href={`#/models/${m.name}`} onFollow={follow(`#/models/${m.name}`)}>{m.display_name}</Link> },
        { id: "source", header: "Source", cell: (m) => <SourceCell m={m} /> },
        { id: "robots", header: "Robot", cell: (m) => m.robots.map((r) => displayName(catalog.robots, r)).join(", ") },
        { id: "data", header: "Trained on", cell: (m) => (m.training.datasets ?? []).join(", ") || "–" },
        { id: "rep", header: "Reported result", cell: (m) => m.reported.result ?? "–" },
        { id: "rs", header: "In robots-sim", cell: (m) => {
          const t = transfer[m.name];
          return t?.episodes ? `${t.successes}/${t.episodes} episodes${t.falls ? `, ${t.falls} falls` : ""}` : "–";
        } },
      ]}
    />
  );
}

function ModelList({ catalog }: { catalog: Catalog }) {
  // every model's robots-sim result (all its runs): next to what it reported where it was trained
  const [transfer, setTransfer] = useState<Record<string, TransferTotal>>({});
  useEffect(() => { api.modelsTransfer().then((r) => setTransfer(r.models)).catch(() => undefined); }, []);
  const groups = new Map<string, ModelSummary[]>();
  for (const m of catalog.models) groups.set(m.policy_type, [...(groups.get(m.policy_type) ?? []), m]);
  return (
    <ContentLayout header={<Header variant="h1" counter={`(${catalog.models.length})`}
      description="Trained checkpoints of a policy, grouped by policy. Each model is pinned to its weights: published on Hugging Face, or trained here (Training). A control stack that runs a policy loads the model you pick when you start a run."
      actions={<Button variant="primary" onClick={() => go("#/training?new=1")}>Fine-tune a new model</Button>}>Models</Header>}>
      <SpaceBetween size="l">
        {!catalog.models.length && <Box>No models published yet.</Box>}
        {[...groups.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([policy, models]) => (
          <PolicyTable key={policy} policy={policy} models={models} catalog={catalog} transfer={transfer} />))}
      </SpaceBetween>
    </ContentLayout>
  );
}

function ModelDetail({ model, catalog }: { model: ModelSummary; catalog: Catalog }) {
  const i = model.interface;
  const tr = model.training;
  const rep = model.reported;
  const cams = Object.entries(i.cameras ?? {});
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Models", href: "#/models" }, { text: model.display_name, href: `#/models/${model.name}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1" description={model.description}
        actions={model.control_stacks.length > 0 && <Button variant="primary" onClick={() => go(simulateHref(model))}>Simulate with this model</Button>}>
        {model.display_name}</Header>}
    >
      <SpaceBetween size="l">
        <Container header={<Header variant="h2">Details</Header>}>
          <KeyValuePairs columns={3} items={[
            { label: "Package", value: <Box variant="code">{model.name}</Box> },
            { label: "Policy", value: policyName(model.policy_type) },
            { label: "Control stacks", value: model.control_stacks.length
              ? <SpaceBetween direction="horizontal" size="xs">{model.control_stacks.map((s) => (
                  <Link key={s} href={`#/stacks/${s}`} onFollow={follow(`#/stacks/${s}`)}>{displayName(catalog.controllers, s)}</Link>))}</SpaceBetween>
              : "none runs this policy type" },
            { label: "Robot", value: <SpaceBetween direction="horizontal" size="xs">{model.robots.map((r) => (
              <Link key={r} href={`#/robots/${r}`} onFollow={follow(`#/robots/${r}`)}>{displayName(catalog.robots, r)}</Link>))}</SpaceBetween> },
            { label: "Trained for", value: model.tasks.map((t) => displayName(catalog.tasks, t)).join(", ") || "–" },
            { label: "Source", value: <SourceCell m={model} /> },
            { label: "Revision", value: model.trained ? "the training job's published checkpoint"
              : <Box variant="code">{model.source.revision?.slice(0, 12) ?? "–"}</Box> },
            { label: "Licence", value: model.licence ?? "–" },
            { label: "Checkpoint size", value: gb(model.size_bytes) },
          ]} />
        </Container>
        <Container header={<Header variant="h2" description="What the control stack feeds the model and what it expects back.">Interface</Header>}>
          <KeyValuePairs columns={3} items={[
            { label: "Cameras", value: cams.map(([cam, key]) => `${cam} → ${key}`).join(", ") || "–" },
            { label: "Image size", value: i.image_shape ? `${i.image_shape[2]}×${i.image_shape[1]}` : "–" },
            { label: "State", value: i.state ? `${i.state.dim} joint positions (${i.state.units === "motor" ? "motor units" : i.state.units})` : "–" },
            { label: "Action", value: i.action ? `${i.action.dim} joint targets (${i.action.units === "motor" ? "motor units" : i.action.units})` : "–" },
            { label: "Actions per inference", value: model.inference.action_steps != null
              ? `${model.inference.action_steps} (one per ${model.inference.step_s ? `${(1 / model.inference.step_s).toFixed(0)} Hz` : "physics"} step)` : "–" },
            { label: "Prompt", value: i.prompt === "task" || !i.prompt ? "the task's instruction" : `“${i.prompt}”` },
          ]} />
        </Container>
        <Container header={<Header variant="h2">Training</Header>}>
          <KeyValuePairs columns={3} items={[
            { label: "Base model", value: tr.base_model ?? "–" },
            ...(tr.recipe ? [{ label: "Recipe", value: tr.recipe }] : []),
            ...(tr.dataset_id ? [{ label: "Dataset here", value: <Link href={`#/datasets/${tr.dataset_id}`} onFollow={follow(`#/datasets/${tr.dataset_id}`)}>{tr.dataset_id}</Link> }] : []),
            { label: "Data", value: (tr.datasets ?? []).map((d) => (d.includes("/")
              ? <div key={d}><Link external href={`https://huggingface.co/datasets/${d}`}>{d}</Link>
                {" · "}<Link href={`#/datasets?import=${encodeURIComponent(d)}`} onFollow={follow(`#/datasets?import=${encodeURIComponent(d)}`)}>Mirror it here</Link></div>
              : <div key={d}>{d} (exported from runs)</div>)) },
            { label: "Demonstrations", value: tr.episodes != null ? String(tr.episodes) : "–" },
            { label: "Training steps", value: tr.steps != null ? tr.steps.toLocaleString() : "–" },
            { label: "Framework", value: tr.framework ?? "–" },
            ...(tr.notes ? [{ label: "Notes", value: tr.notes }] : []),
          ]} />
        </Container>
        <Container header={<Header variant="h2" description="As published by the model's author; not measured by robots-sim unless stated.">Reported results</Header>}>
          <KeyValuePairs columns={2} items={[
            { label: "Result", value: rep.result ?? "–" },
            { label: "Setting", value: rep.setting ?? "–" },
            ...(rep.robots_sim ? [{ label: "Measured in robots-sim", value: rep.robots_sim }] : []),
            { label: "Source", value: rep.source ? <Link external href={rep.source}>{rep.source}</Link> : "–" },
          ]} />
        </Container>
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function ModelsView({ itemId }: { itemId?: string }) {
  const { catalog, error } = useCatalog();
  if (error) return <Alert type="error" header="Could not load the catalog">{error}</Alert>;
  if (!catalog) return <Spinner size="large" />;
  if (!itemId) return <ModelList catalog={catalog} />;
  const model = catalog.models.find((m) => m.name === itemId);
  if (!model) return <Alert type="warning" header="Model not found">No published model is called {itemId}. <Link href="#/models">All models</Link></Alert>;
  return <ModelDetail model={model} catalog={catalog} />;
}

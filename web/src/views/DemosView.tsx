// Demos (design §5.11): the "Watch it learn" recipes with a one-click start, their recent runs, and Isaac Lab's
// browser gallery as a no-cost teaser. A demo is an ordinary RL training job; its page is the training job's page.
import { useCallback, useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import Button from "@cloudscape-design/components/button";
import Cards from "@cloudscape-design/components/cards";
import Checkbox from "@cloudscape-design/components/checkbox";
import ContentLayout from "@cloudscape-design/components/content-layout";
import Header from "@cloudscape-design/components/header";
import Link from "@cloudscape-design/components/link";
import SpaceBetween from "@cloudscape-design/components/space-between";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { RlRecipe, Training, TrainingRecipe } from "../api/types";
import { usd } from "../components/DemoResult";
import { statusType } from "../components/labels";
import { go } from "../nav";

const GALLERY = "https://isaac-sim.github.io/IsaacLab-Web-Demos/";
const ACK_KEY = "robots-sim:isaac-licence-ack";

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e);
}

function stamp(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getUTCFullYear()}${p(d.getUTCMonth() + 1)}${p(d.getUTCDate())}_${p(d.getUTCHours())}${p(d.getUTCMinutes())}`;
}

function estimate(r: RlRecipe): string {
  const it = r.instanceTypes[0];
  if (!it) return "no instance type available";
  const h = it.estimatedHours;
  const price = h != null && it.hourlyUsd != null ? ` · ≈ $${(h * it.hourlyUsd).toFixed(2)}` : "";
  return `${it.name}${h != null ? ` · ≈ ${Math.round(h * 60)} min` : " · time measured on the first run"}${price}`;
}

export default function DemosView() {
  const [recipes, setRecipes] = useState<RlRecipe[] | null>(null);
  const [jobs, setJobs] = useState<Training[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [ack, setAck] = useState(() => localStorage.getItem(ACK_KEY) === "1");
  const refresh = useCallback(() => {
    api.trainingRecipes().then((r) => setRecipes(r.items.filter((x): x is RlRecipe => (x as RlRecipe).kind === "rl" && !!(x as RlRecipe).demo)))
      .catch((e) => setError(errText(e)));
    api.listTrainings(100).then((items) => setJobs(items.filter((t) => t.kind === "rl"))).catch((e) => setError(errText(e)));
  }, []);
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 30000);
    return () => clearInterval(timer);
  }, [refresh]);
  const demoNames = new Set((recipes ?? []).map((r) => r.name));
  const recent = jobs.filter((t) => demoNames.has(t.recipe)).slice(0, 20);
  const start = async (r: RlRecipe | TrainingRecipe) => {
    if (!ack) { setError("Acknowledge the NVIDIA Omniverse licence first (the training image contains Isaac Sim)."); return; }
    setBusy(r.name);
    setError(null);
    try {
      const t = await api.createTraining({ recipe: r.name, modelName: `demo_${r.name.replace(/^isaaclab_/, "")}_${stamp()}`,
        displayName: `${r.display_name} (demo)`, acceptLicence: true, smoke: false });
      go(`#/training/${t.trainingId}`);
    } catch (e) { setError(errText(e)); }
    setBusy(null);
  };
  return (
    <ContentLayout header={<Header variant="h1"
      description="Watch a robot learn a skill: each demo trains a classic Isaac Lab task on a SageMaker GPU, records the policy at stages of training, and compares it with NVIDIA's pretrained policy on the same evaluation episodes.">
      Demos: watch it learn</Header>}>
      <SpaceBetween size="l">
        {error && <Alert type="error" dismissible onDismiss={() => setError(null)}>{error}</Alert>}
        <Alert type="info" header="No-cost preview">
          Isaac Lab's <Link external href={GALLERY}>interactive demo gallery</Link> plays NVIDIA's pretrained Cartpole, G1 and
          ANYmal-D controllers in your browser (simplified scenes, NVIDIA content). The demos below train the policies
          yourself on AWS.
        </Alert>
        <Checkbox checked={ack} onChange={({ detail }) => { setAck(detail.checked); localStorage.setItem(ACK_KEY, detail.checked ? "1" : "0"); }}>
          I accept the <Link external href={recipes?.[0]?.licence.url ?? "#"}>NVIDIA Omniverse License Agreement</Link> for
          the training image (remembered in this browser). The policies you train are yours.
        </Checkbox>
        <Cards items={recipes ?? []} loading={!recipes} trackBy="name" cardsPerRow={[{ cards: 1 }, { minWidth: 700, cards: 3 }]}
          cardDefinition={{
            header: (r) => r.display_name,
            sections: [
              { id: "d", content: (r) => r.description },
              { id: "n", content: (r) => r.note ? <Alert type="warning">{r.note}</Alert> : null },
              { id: "t", header: "Task", content: (r) => <Box variant="code">{r.task}</Box> },
              { id: "e", header: "Default run", content: (r) => `${r.defaults.iterations.toLocaleString()} iterations × ${r.defaults.num_envs.toLocaleString()} environments` },
              { id: "c", header: "Estimate", content: (r) => estimate(r) },
              { id: "go", content: (r) => <Button variant="primary" loading={busy === r.name} disabled={!ack || !r.instanceTypes.length}
                onClick={() => start(r)}>Start this demo</Button> },
            ],
          }} />
        <Table header={<Header variant="h2" description="Each opens its training page: reel, reward curve, comparison with the pretrained policy, time and cost.">Recent demo runs</Header>}
          items={recent} trackBy="trainingId" empty="No demo has run yet."
          columnDefinitions={[
            { id: "n", header: "Demo", cell: (t) => <Link href={`#/training/${t.trainingId}`} onFollow={(e) => { e.preventDefault(); go(`#/training/${t.trainingId}`); }}>{t.displayName}</Link> },
            { id: "s", header: "Status", cell: (t) => <StatusIndicator type={statusType(t.status)}>{t.status}{t.stage && t.status === "running" ? ` (${t.stage})` : ""}</StatusIndicator> },
            { id: "r", header: "Mean return (ours / pretrained)", cell: (t) => {
              const ev = t.media?.evaluation;
              const o = ev?.ours?.mean_return, p = ev?.reference?.mean_return;
              return o != null ? `${o.toFixed(1)} / ${p != null ? p.toFixed(1) : "–"}` : "–";
            } },
            { id: "c", header: "Cost", cell: (t) => usd(t.cost) },
            { id: "w", header: "Started", cell: (t) => new Date(t.createdAt).toLocaleString() },
          ]} />
      </SpaceBetween>
    </ContentLayout>
  );
}

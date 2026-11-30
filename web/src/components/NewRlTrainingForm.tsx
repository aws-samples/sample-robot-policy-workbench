// New reinforcement-learning training job (design §5.11): an Isaac Lab recipe, no dataset. The job trains a policy
// bundle with PPO on the training instance and registers it as a model the simulator's robot adapter can load.
import { useEffect, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Button from "@cloudscape-design/components/button";
import Checkbox from "@cloudscape-design/components/checkbox";
import Container from "@cloudscape-design/components/container";
import Form from "@cloudscape-design/components/form";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import Link from "@cloudscape-design/components/link";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Tiles from "@cloudscape-design/components/tiles";
import Toggle from "@cloudscape-design/components/toggle";
import { api } from "../api/client";
import type { RlRecipe } from "../api/types";
import { go } from "../nav";

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export default function NewRlTrainingForm({ recipes, onCancel }: { recipes: RlRecipe[]; onCancel: () => void }) {
  const [recipe, setRecipe] = useState(recipes[0]?.name);
  const r = recipes.find((x) => x.name === recipe);
  const [name, setName] = useState("");
  const [iterations, setIterations] = useState(String(r?.defaults.iterations ?? 4000));
  const [envs, setEnvs] = useState(String(r?.defaults.num_envs ?? 4096));
  const [seed, setSeed] = useState(String(r?.defaults.seed ?? 42));
  const [instance, setInstance] = useState(r?.instanceTypes[0]?.name);
  const [smoke, setSmoke] = useState(true);
  const [spot, setSpot] = useState(false);
  const [accept, setAccept] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!r) return;
    setIterations(String(r.defaults.iterations)); setEnvs(String(r.defaults.num_envs)); setSeed(String(r.defaults.seed));
    setInstance((cur) => (r.instanceTypes.some((i) => i.name === cur) ? cur : r.instanceTypes[0]?.name));
    setName(r.robot ? `${r.robot}_${r.name.replace("isaaclab_", "")}` : r.name);
    setAccept(false);
  }, [r]);
  const it = r?.instanceTypes.find((i) => i.name === instance);
  const hours = it?.iterationS ? (Number(iterations) * it.iterationS + 20 * 60) / 3600 : null;
  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const t = await api.createTraining({ recipe: recipe!, modelName: name, iterations: Number(iterations), numEnvs: Number(envs),
        seed: Number(seed), instanceType: instance, smoke, spot, acceptLicence: accept || undefined });
      go(`#/training/${t.trainingId}`);
    } catch (e) {
      setError(errText(e));
      setBusy(false);
    }
  };
  const blocked = !r || (r.licence.requires_accept && !accept) || !/^[a-z][a-z0-9_]{2,62}$/.test(name);
  return (
    <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <Form errorText={error ?? undefined}
        actions={<SpaceBetween direction="horizontal" size="xs">
          <Button formAction="none" variant="link" onClick={onCancel}>Cancel</Button>
          <Button variant="primary" formAction="submit" loading={busy} disabled={blocked}>Start RL training</Button>
        </SpaceBetween>}>
        <Container header={<Header variant="h2" description="Trains a policy with PPO in Isaac Lab on one GPU instance; no dataset.">New reinforcement-learning job</Header>}>
          <SpaceBetween size="l">
            <FormField label="Recipe">
              <Tiles value={recipe ?? null} onChange={({ detail }) => setRecipe(detail.value)} columns={2}
                items={recipes.map((x) => ({ value: x.name, label: x.display_name, description: `${x.description} Task ${x.task}.` }))} />
            </FormField>
            {r?.note && <Alert type="warning">{r.note}</Alert>}
            <FormField label="Model name" description="The registered model's name; a-z, 0-9 and underscores."
              errorText={name && !/^[a-z][a-z0-9_]{2,62}$/.test(name) ? "3-63 characters, starting with a letter" : undefined}>
              <Input value={name} onChange={({ detail }) => setName(detail.value)} />
            </FormField>
            <SpaceBetween direction="horizontal" size="l">
              <FormField label="Iterations" constraintText={`default ${r?.defaults.iterations ?? "?"}`}>
                <Input type="number" value={iterations} onChange={({ detail }) => setIterations(detail.value)} />
              </FormField>
              <FormField label="Parallel environments" constraintText={`default ${r?.defaults.num_envs ?? "?"}`}>
                <Input type="number" value={envs} onChange={({ detail }) => setEnvs(detail.value)} />
              </FormField>
              <FormField label="Seed">
                <Input type="number" value={seed} onChange={({ detail }) => setSeed(detail.value)} />
              </FormField>
              <FormField label="Instance" description={hours ? `≈ ${hours.toFixed(1)} h` : "duration not measured on this GPU"}>
                <Select selectedOption={instance ? { value: instance, label: `${instance} (${it?.gpu})` } : null}
                  onChange={({ detail }) => setInstance(detail.selectedOption.value)}
                  options={(r?.instanceTypes ?? []).map((i) => ({ value: i.name, label: `${i.name} (${i.gpu}, ${i.gpuMemoryGb} GB)` }))} />
              </FormField>
            </SpaceBetween>
            <Toggle checked={smoke} onChange={({ detail }) => setSmoke(detail.checked)}
              description="A few iterations first, on the same instance; the full job starts only if the exported policy loads.">Smoke test (recommended)</Toggle>
            <Toggle checked={spot} onChange={({ detail }) => setSpot(detail.checked)}
              description="Spot capacity for the training stage: cheaper; an interruption resumes from the checkpoints the job uploads every 5 minutes (needs a Spot training quota).">Managed Spot</Toggle>
            {r?.licence.requires_accept && (
              <Alert type="info" header="Licence">
                <SpaceBetween size="xs">
                  <span>{r.licence.summary}</span>
                  <Checkbox checked={accept} onChange={({ detail }) => setAccept(detail.checked)}>
                    I have read the <Link external href={r.licence.url}>NVIDIA Omniverse License Agreement</Link>.
                  </Checkbox>
                </SpaceBetween>
              </Alert>
            )}
          </SpaceBetween>
        </Container>
      </Form>
    </form>
  );
}

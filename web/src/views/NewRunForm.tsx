import { useEffect, useMemo, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Button from "@cloudscape-design/components/button";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import Form from "@cloudscape-design/components/form";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import Input from "@cloudscape-design/components/input";
import Select, { type SelectProps } from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Textarea from "@cloudscape-design/components/textarea";
import Toggle from "@cloudscape-design/components/toggle";
import { api } from "../api/client";
import type { Catalog, ComponentBundle, Dataset, RunDetail } from "../api/types";

const opt = (name: string, label: string, description?: string): SelectProps.Option => ({ value: name, label, description });

interface Props {
  catalog: Catalog;
  initial: URLSearchParams;
  fleet: "stub" | "live" | null;
  onCreated: (run: RunDetail) => void;
  onCancel: () => void;
}

export default function NewRunForm({ catalog, initial, fleet, onCreated, onCancel }: Props) {
  const [scene, setScene] = useState(initial.get("scene") ?? catalog.scenes[0]?.name ?? "");
  const [robot, setRobot] = useState(initial.get("robot") ?? catalog.robots[0]?.name ?? "");
  const robotDoc = catalog.robots.find((r) => r.name === robot);
  const allStacks = catalog.controllers.filter((c) => robotDoc?.control_stacks.includes(c.name));
  const [controller, setController] = useState(initial.get("controller") ?? allStacks[0]?.name ?? "");
  const tasks = catalog.tasks.filter((t) => t.compatible_profiles.some((p) => robotDoc?.profiles.includes(p)));
  const [task, setTask] = useState(initial.get("task") ?? tasks[0]?.name ?? "");
  const taskIsChat = !!catalog.tasks.find((t) => t.name === task)?.interactive;
  // navigation tasks run in navigation scenes, manipulation tasks in table-top scenes
  const taskKind = catalog.tasks.find((t) => t.name === task)?.kind ?? "navigation";
  const scenes = catalog.scenes.filter((s) => (s.kind ?? "navigation") === taskKind);
  const [message, setMessage] = useState("");
  // a conversation needs a control stack with a language model
  const stacks = taskIsChat ? allStacks.filter((c) => c.uses_llm) : allStacks;
  const [episodes, setEpisodes] = useState("3");
  const [seed, setSeed] = useState("");
  const [name, setName] = useState("");
  const [video, setVideo] = useState(true);
  const [live, setLive] = useState(true);
  const [forDataset, setForDataset] = useState(initial.get("recordDataset") === "1");
  // only robots that bag their cameras for a dataset on request (arms) need the option
  const datasetOption = !!robotDoc?.dataset?.needs_record_dataset;
  const stackDoc = catalog.controllers.find((c) => c.name === controller);
  const [model, setModel] = useState("");
  // a stack that runs trained policies: the model it loads for this run (same stack, different weights)
  const policyModels = catalog.models.filter((m) => stackDoc?.models?.includes(m.name) && m.robots.includes(robot));
  const [policyModel, setPolicyModel] = useState(initial.get("model") ?? "");
  const policyModelDoc = policyModels.find((m) => m.name === policyModel);
  // a robot whose own firmware takes a policy (a legged robot's locomotion): "" = the bundled one
  const firmwareModels = catalog.models.filter((m) => robotDoc?.firmware_models?.includes(m.name));
  const [firmwareModel, setFirmwareModel] = useState(initial.get("model") ?? "");
  const firmwareModelDoc = firmwareModels.find((m) => m.name === firmwareModel);
  const [busy, setBusy] = useState(false);
  // recorded starts (REPLAY_DATASET): the objects start where a dataset's episodes started; the replay stack plays
  // its recorded actions, any other stack meets the same starts (a policy against its own demonstrations)
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [replayDataset, setReplayDataset] = useState(initial.get("replayDataset") ?? "");
  // robustness randomisation (RANDOMISATION, design §5.7): the task's ranges scaled by the level
  const [level, setLevel] = useState(initial.get("randomisation") ?? "0");
  // a model behind a policy server (POLICY_SERVER_URL, design §5.9)
  const [serverUrl, setServerUrl] = useState(initial.get("serverUrl") ?? "");
  const needsServer = controller === "policy_server";
  const serverError = needsServer && !/^wss?:\/\/[A-Za-z0-9.-]+(:\d{1,5})?(\/[A-Za-z0-9._~/-]*)?$/.test(serverUrl)
    ? "A ws:// or wss:// URL the fleet's private network reaches" : undefined;
  useEffect(() => {
    api.listDatasets(100).then(setDatasets).catch(() => setDatasets([]));
  }, []);
  const replayable = datasets.filter((d) => d.status === "succeeded" && (d.robot === robot || d.compatibleRobots?.includes(robot)));
  const [error, setError] = useState<string | null>(null);
  // a component (a policy from a folder, pushed with `rs push`): the "component" control stack runs it
  const isComponent = controller === "component";
  const [components, setComponents] = useState<ComponentBundle[]>([]);
  const [bundle, setBundle] = useState(initial.get("component") ?? "");
  useEffect(() => {
    if (!isComponent) return;
    api.listComponents(robot).then((items) => {
      setComponents(items);
      if (!items.some((c) => c.bundle === bundle)) setBundle(items[0]?.bundle ?? "");
    }).catch(() => setComponents([]));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isComponent, robot]);
  const chosen = components.find((c) => c.bundle === bundle);
  // the physics engine: Isaac Sim (default) or MuJoCo on Fargate (an arm policy on a lift task: starts in about a minute)
  const [engine, setEngine] = useState(initial.get("engine") ?? "isaac");
  const canMujoco = isComponent && robotDoc?.base_type === "arm" && task === "lift_cube";

  // keep dependent choices valid when the robot or task changes
  useEffect(() => {
    if (!stacks.some((s) => s.name === controller)) setController(stacks[0]?.name ?? "");
    if (!tasks.some((t) => t.name === task)) setTask(tasks[0]?.name ?? "");
    if (!scenes.some((s) => s.name === scene)) setScene(scenes[0]?.name ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robot, task]);
  useEffect(() => {
    if (firmwareModel && !firmwareModels.some((m) => m.name === firmwareModel)) setFirmwareModel("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [robot, catalog]);
  useEffect(() => {
    if (stackDoc?.models_optional) {             // the component stack: no model unless one is picked
      if (policyModel && !policyModels.some((m) => m.name === policyModel)) setPolicyModel("");
    } else if (!policyModels.some((m) => m.name === policyModel))
      setPolicyModel(stackDoc?.default_model && policyModels.some((m) => m.name === stackDoc.default_model)
        ? stackDoc.default_model : policyModels[0]?.name ?? "");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [controller, robot, catalog]);

  const taskDoc = catalog.tasks.find((t) => t.name === task);
  const nEpisodes = taskIsChat ? 1 : Number(episodes);
  // the component stack runs a pushed component, or a model one of them trained: the model is optional there
  const needsModel = !!stackDoc?.policy_types?.length && !stackDoc?.models_optional;
  const modelOrComponent = isComponent && !!policyModel && !chosen;
  const levelNum = Number(level);
  const levelError = taskDoc?.randomisation && !(level !== "" && levelNum >= 0 && levelNum <= 2) ? "A level from 0 to 2" : undefined;
  const randomised = !!taskDoc?.randomisation && !levelError && levelNum > 0;
  const valid = !!scene && !!robot && !!controller && !!task && Number.isInteger(nEpisodes) && nEpisodes >= 1 && nEpisodes <= 20
    && (!needsModel || !!policyModel)
    && !levelError && !serverError
    && (seed === "" || /^\d+$/.test(seed))
    && (controller !== "replay" || !!replayDataset)
    && (!isComponent || !!chosen || modelOrComponent);
  const sel = (items: { name: string; display_name: string; description?: string }[], v: string) => {
    const i = items.find((x) => x.name === v);
    return i ? opt(i.name, i.display_name) : null;
  };
  const summary = useMemo(
    () => taskIsChat
      ? "A live session: you chat with the robot's agent while the simulation runs. It ends when you end it, or after 15 idle minutes."
      : `${nEpisodes || "?"} episode(s) of "${taskDoc?.display_name ?? task}" in one simulator boot; the simulator is reset between episodes.`,
    [nEpisodes, taskDoc, task, taskIsChat],
  );

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      const run = await api.createRun({
        name: name || undefined, scene, robot, controller, task, episodes: nEpisodes,
        component: isComponent && chosen && !policyModel ? { bundle: chosen.bundle, git: chosen.git } : undefined,
        seed: seed === "" ? undefined : Number(seed), recordVideo: video, liveView: live,
        model: needsModel || (isComponent && policyModel) ? policyModel : (!needsModel && firmwareModel) || undefined,
        recordDataset: datasetOption && forDataset ? true : undefined,
        message: taskIsChat && message.trim() ? message.trim() : undefined,
        params: (stackDoc?.uses_llm && model) || replayDataset || randomised || needsServer || (canMujoco && engine === "mujoco")
          ? { ...(stackDoc?.uses_llm && model ? { AGENT_MODEL_ID: model } : {}),
              ...(canMujoco && engine === "mujoco" ? { ENGINE: "mujoco" } : {}),
              ...(needsServer ? { POLICY_SERVER_URL: serverUrl } : {}),
              ...(replayDataset && taskKind === "manipulation" ? { REPLAY_DATASET: replayDataset } : {}),
              ...(randomised ? { RANDOMISATION: level } : {}) }
          : undefined,
      });
      onCreated(run);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      <Form
        actions={
          <SpaceBetween direction="horizontal" size="xs">
            <Button formAction="none" variant="link" onClick={onCancel}>Cancel</Button>
            <Button variant="primary" formAction="submit" loading={busy} disabled={!valid}>Start simulation</Button>
          </SpaceBetween>
        }
        errorText={error ?? undefined}
      >
        <Container header={<Header variant="h2" description={summary}>New simulation</Header>}>
          <SpaceBetween size="l">
            {fleet === "stub" && (
              <Alert type="warning" header="No simulation fleet on this deployment">
                Runs are recorded but fail immediately (fail-closed) until the GPU fleet is deployed.
              </Alert>
            )}
            <ColumnLayout columns={2}>
              <FormField label="Scene">
                <Select selectedOption={sel(scenes, scene)} onChange={({ detail }) => setScene(detail.selectedOption.value!)}
                  options={scenes.map((s) => opt(s.name, s.display_name))} />
              </FormField>
              <FormField label="Robot">
                <Select selectedOption={sel(catalog.robots, robot)} onChange={({ detail }) => setRobot(detail.selectedOption.value!)}
                  options={catalog.robots.map((r) => opt(r.name, r.display_name, r.base_type))} />
              </FormField>
              <FormField label="Control stack" description="Only the stacks this robot supports are listed.">
                <Select selectedOption={sel(stacks, controller)} onChange={({ detail }) => setController(detail.selectedOption.value!)}
                  options={stacks.map((c) => opt(c.name, c.display_name, c.uses_llm ? "LLM agent on Amazon Bedrock" : "deterministic"))} />
              </FormField>
              {needsModel && (
                <FormField label="Model" description="The trained policy this control stack loads. Keep the rest and the seed fixed to compare models on the same episodes."
                  constraintText={policyModelDoc ? `${policyModelDoc.policy_type} · trained on ${(policyModelDoc.training.datasets ?? []).join(", ") || "?"}`
                    + (policyModelDoc.reported.result ? ` · reported: ${policyModelDoc.reported.result}` : "") : undefined}>
                  <Select selectedOption={policyModelDoc ? opt(policyModelDoc.name, policyModelDoc.display_name) : null}
                    onChange={({ detail }) => setPolicyModel(detail.selectedOption.value!)}
                    empty="No model package fits this control stack and robot"
                    options={policyModels.map((m) => opt(m.name, m.display_name,
                      `${m.name === stackDoc?.default_model ? "default · " : ""}${m.training.steps ? `${m.training.steps.toLocaleString()} steps · ` : ""}${(m.training.datasets ?? []).join(", ")}`))} />
                </FormField>
              )}
              {!needsModel && firmwareModels.length > 0 && (
                <FormField label="Locomotion policy" description="What the robot's simulated firmware runs. Keep the rest and the seed fixed to compare policies on the same episodes."
                  constraintText={firmwareModelDoc?.reported.result ? `reported: ${firmwareModelDoc.reported.result}` : undefined}>
                  <Select selectedOption={firmwareModelDoc ? opt(firmwareModelDoc.name, firmwareModelDoc.display_name) : opt("", "Bundled policy (NVIDIA)")}
                    onChange={({ detail }) => setFirmwareModel(detail.selectedOption.value ?? "")}
                    options={[opt("", "Bundled policy (NVIDIA)", "the policy that ships with Isaac Sim"),
                      ...firmwareModels.map((m) => opt(m.name, m.display_name, m.trained ? "trained here" : "packaged"))]} />
                </FormField>
              )}
              {isComponent && (
                <FormField label="Component" description="A policy from a folder, pushed with `rs push <folder>`; the run records its repository and commit."
                  errorText={!components.length && !policyModels.length ? "No component for this robot yet: run `rs push <folder>` first" : undefined}>
                  <Select selectedOption={policyModel ? opt(`model:${policyModel}`, policyModelDoc?.display_name ?? policyModel, "a model trained by a recipe component")
                    : chosen ? opt(chosen.bundle, chosen.name,
                    `${chosen.git?.commit ? `${chosen.git.path ?? ""}@${chosen.git.commit.slice(0, 10)}` : "local folder"} · ${chosen.bundle.slice(0, 8)}`) : null}
                    onChange={({ detail }) => {
                      const v = detail.selectedOption.value!;
                      if (v.startsWith("model:")) { setPolicyModel(v.slice(6)); } else { setPolicyModel(""); setBundle(v); }
                    }}
                    options={[...components.filter((c) => c.kind !== "recipe").map((c) => opt(c.bundle, c.name,
                      `${c.git?.commit ? `${c.git.path ?? ""}@${c.git.commit.slice(0, 10)}` : "local folder"} · ${c.bundle.slice(0, 8)}${c.pushedAt ? ` · ${c.pushedAt.slice(0, 16)}` : ""}`)),
                      ...policyModels.map((m) => opt(`model:${m.name}`, m.display_name, "a model trained by a recipe component"))]}
                    empty="No pushed component" />
                </FormField>
              )}
              {canMujoco && (
                <FormField label="Physics engine" description="MuJoCo runs on Fargate (no GPU, about a minute to start, no cameras): a quick check; Isaac Sim is the reference.">
                  <Select selectedOption={opt(engine, engine === "mujoco" ? "MuJoCo (Fargate)" : "Isaac Sim (GPU)")}
                    onChange={({ detail }) => setEngine(detail.selectedOption.value!)}
                    options={[opt("isaac", "Isaac Sim (GPU)"), opt("mujoco", "MuJoCo (Fargate)")]} />
                </FormField>
              )}
              <FormField label="Task">
                <Select selectedOption={sel(tasks, task)} onChange={({ detail }) => setTask(detail.selectedOption.value!)}
                  options={tasks.map((t) => opt(t.name, t.display_name, `timeout ${t.timeout_s} s`))} />
              </FormField>
              {taskKind === "manipulation" && (
                <FormField label="Recorded starts" description="Start every episode where a dataset's recorded episode started. The Replay stack plays its recorded actions; another stack meets the same starts."
                  errorText={controller === "replay" && !replayDataset ? "The Replay stack needs a dataset" : undefined}>
                  <Select selectedOption={replayDataset ? opt(replayDataset, replayable.find((d) => d.datasetId === replayDataset)?.name ?? replayDataset) : opt("", "Task's own starts (seeded)")}
                    onChange={({ detail }) => setReplayDataset(detail.selectedOption.value ?? "")}
                    options={[opt("", "Task's own starts (seeded)"), ...replayable.map((d) => opt(d.datasetId, d.name, d.datasetId))]} />
                </FormField>
              )}
              {needsServer && (
                <FormField label="Policy server URL" description="The openpi WebSocket server of the model (for example robots-sim's serve_policy)."
                  errorText={serverError}>
                  <Input value={serverUrl} placeholder="ws://10.0.1.5:8000" onChange={({ detail }) => setServerUrl(detail.value)} />
                </FormField>
              )}
              {taskDoc?.randomisation && (
                <FormField label="Randomisation level"
                  description={`0: none. 1: cube yaw ±${taskDoc.randomisation.object_yaw_rad ?? 0} rad, light ×${(taskDoc.randomisation.light_intensity ?? [1, 1]).join("–")}, camera mounts ±${taskDoc.randomisation.camera_xyz_m ?? 0} m / ±${taskDoc.randomisation.camera_rpy_rad ?? 0} rad. The same seed and level give the same episodes.`}
                  errorText={levelError}>
                  <Input type="number" inputMode="decimal" value={level} onChange={({ detail }) => setLevel(detail.value)} />
                </FormField>
              )}
              <FormField label="Episodes" constraintText={taskIsChat ? "A chat session is one episode" : "1–20"}>
                <Input type="number" inputMode="numeric" value={taskIsChat ? "1" : episodes} disabled={taskIsChat}
                  onChange={({ detail }) => setEpisodes(detail.value)} />
              </FormField>
              <FormField label="Seed" constraintText="Optional. The same seed reproduces the same start poses and waypoints.">
                <Input inputMode="numeric" value={seed} placeholder="random" onChange={({ detail }) => setSeed(detail.value)} />
              </FormField>
              <FormField label="Run name" constraintText="Optional">
                <Input value={name} onChange={({ detail }) => setName(detail.value)} />
              </FormField>
              {stackDoc?.uses_llm && (
                <FormField label="Bedrock model / inference profile" constraintText={`Default: ${stackDoc.model_id_default ?? "–"}`}>
                  <Input value={model} placeholder={stackDoc.model_id_default} onChange={({ detail }) => setModel(detail.value)} />
                </FormField>
              )}
            </ColumnLayout>
            {taskDoc && taskIsChat && (
              <FormField label="First message to the robot" constraintText="Optional; you can also start typing once the session page opens.">
                <Textarea value={message} rows={3} placeholder="e.g. Drive to the loading bay and tell me what you see."
                  onChange={({ detail }) => setMessage(detail.value)} />
              </FormField>
            )}
            {taskDoc && !taskIsChat && (
              <FormField label={taskKind === "manipulation" ? "Instruction" : "Instruction template"} description={taskKind === "manipulation" ? "Given verbatim to the control stack; each episode randomises the object poses." : "Each episode fills in its own waypoints."}>
                <Textarea value={taskDoc.instruction} readOnly rows={2} />
              </FormField>
            )}
            <SpaceBetween direction="horizontal" size="l">
              <Toggle checked={video} onChange={({ detail }) => setVideo(detail.checked)}>Record the robot camera (MP4 per episode)</Toggle>
              <Toggle checked={live} onChange={({ detail }) => setLive(detail.checked)}>Live view while running</Toggle>
              {datasetOption && (
                <Toggle checked={forDataset} onChange={({ detail }) => setForDataset(detail.checked)}
                  description="Bags every camera so the run can be exported as a LeRobot dataset (about 5 MB per simulated second).">
                  Record for a LeRobot dataset
                </Toggle>
              )}
            </SpaceBetween>
          </SpaceBetween>
        </Container>
      </Form>
    </form>
  );
}

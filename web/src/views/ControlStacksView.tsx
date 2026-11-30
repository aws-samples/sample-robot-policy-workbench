// Control stacks: what drives a robot. A stack that runs trained policies lists the models it can load; a run
// picks one, so the same stack is compared across models.
import Alert from "@cloudscape-design/components/alert";
import Badge from "@cloudscape-design/components/badge";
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
import type { Catalog, ControlStack } from "../api/types";
import { go } from "../nav";
import { displayName, useCatalog } from "../useCatalog";

const follow = (href: string) => (e: CustomEvent) => { e.preventDefault(); go(href); };

export function stackKind(s: ControlStack): string {
  if (s.uses_llm) return "Foundation-model agent";
  if (s.policy_types?.length) return `Learned policy (${s.policy_types.join(", ")})`;
  return "Deterministic";
}

function StackList({ catalog }: { catalog: Catalog }) {
  return (
    <Table
      variant="full-page"
      wrapLines
      header={<Header variant="h1" counter={`(${catalog.controllers.length})`}
        description="A control stack is the software on the robot's companion computer: it drives the robot through its ROS 2 contract only. Stacks that run trained policies load a model you choose per run.">
        Control stacks</Header>}
      items={catalog.controllers}
      trackBy="name"
      columnDefinitions={[
        { id: "name", header: "Control stack", isRowHeader: true,
          cell: (s) => <Link href={`#/stacks/${s.name}`} onFollow={follow(`#/stacks/${s.name}`)}>{s.display_name}</Link> },
        { id: "kind", header: "Kind", cell: stackKind },
        { id: "robots", header: "Robots", cell: (s) => (s.robots ?? []).map((r) => displayName(catalog.robots, r)).join(", ") || "–" },
        { id: "models", header: "Models", cell: (s) => s.policy_types?.length ? `${s.models?.length ?? 0} available` : "–" },
        { id: "runtime", header: "Runs on", cell: hostLabel },
      ]}
    />
  );
}

/** where the stack's control task runs (design §3.8) */
function hostLabel(s: ControlStack): string {
  return s.host?.label ?? (s.requires.includes("gpu") ? "GPU" : "CPU");
}

function StackDetail({ stack, catalog }: { stack: ControlStack; catalog: Catalog }) {
  const models = catalog.models.filter((m) => stack.models?.includes(m.name));
  const robot = stack.robots?.[0];
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Control stacks", href: "#/stacks" }, { text: stack.display_name, href: `#/stacks/${stack.name}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1" description={stack.description}
        actions={robot && <Button variant="primary" onClick={() => go(`#/simulation?robot=${robot}&controller=${stack.name}`)}>Simulate with this stack</Button>}>
        {stack.display_name}</Header>}
    >
      <SpaceBetween size="l">
        <Container header={<Header variant="h2">Details</Header>}>
          <KeyValuePairs columns={3} items={[
            { label: "Package", value: <Box variant="code">{stack.name}</Box> },
            { label: "Kind", value: stackKind(stack) },
            { label: "Robots", value: (stack.robots ?? []).length
              ? <SpaceBetween direction="horizontal" size="xs">{(stack.robots ?? []).map((r) => (
                  <Link key={r} href={`#/robots/${r}`} onFollow={follow(`#/robots/${r}`)}>{displayName(catalog.robots, r)}</Link>))}</SpaceBetween>
              : "none" },
            { label: "Profiles", value: stack.compatible_profiles.join(", ") || "–" },
            { label: "Runs on", value: `${hostLabel(stack)}: its own control task, next to the simulator`
              + (stack.host?.memory_mib ? ` (needs ${(stack.host.memory_mib / 1024).toFixed(0)} GiB` +
                 (stack.host.gpu_memory_gb ? `, ${stack.host.gpu_memory_gb} GB GPU memory)` : ")") : "") },
            { label: "Python environment", value: stack.runtime === "vla" ? "VLA (PyTorch + LeRobot)" : "default (ROS 2, agents)" },
            { label: "Entrypoint", value: <Box variant="code">{stack.entrypoint ?? "–"}</Box> },
            ...(stack.uses_llm ? [{ label: "Language model", value: `Amazon Bedrock (${stack.model_id_default ?? "default"})` }] : []),
          ]} />
        </Container>
        {!!stack.policy_types?.length && (
          <Table
            header={<Header variant="h2" counter={`(${models.length})`}
              description={`Trained ${stack.policy_types.join(", ")} policies this stack can load. Pick one when you start a run: the stack, robot, scene and task stay the same, only the weights change.`}>
              Models</Header>}
            items={models}
            trackBy="name"
            wrapLines
            empty={<Box>No model package fits this stack yet.</Box>}
            columnDefinitions={[
              { id: "name", header: "Model", isRowHeader: true, cell: (m) => (
                <SpaceBetween direction="horizontal" size="xs">
                  <Link href={`#/models/${m.name}`} onFollow={follow(`#/models/${m.name}`)}>{m.display_name}</Link>
                  {m.name === stack.default_model && <Badge>default</Badge>}
                </SpaceBetween>) },
              { id: "data", header: "Trained on", cell: (m) => (m.training.datasets ?? []).join(", ") || "–" },
              { id: "steps", header: "Steps", cell: (m) => m.training.steps?.toLocaleString() ?? "–" },
              { id: "rep", header: "Reported result", cell: (m) => m.reported.result ?? "–" },
              { id: "run", header: "", cell: (m) => (
                <Button variant="inline-link" onClick={() => go(`#/simulation?robot=${m.robots[0]}&controller=${stack.name}&model=${m.name}${m.tasks[0] ? `&task=${m.tasks[0]}` : ""}`)}
                  ariaLabel={`Simulate with ${m.display_name}`}>Simulate</Button>) },
            ]}
          />
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function ControlStacksView({ itemId }: { itemId?: string }) {
  const { catalog, error } = useCatalog();
  if (error) return <Alert type="error" header="Could not load the catalog">{error}</Alert>;
  if (!catalog) return <Spinner size="large" />;
  if (!itemId) return <StackList catalog={catalog} />;
  const stack = catalog.controllers.find((s) => s.name === itemId);
  if (!stack) return <Alert type="warning" header="Control stack not found">No published control stack is called {itemId}. <Link href="#/stacks">All control stacks</Link></Alert>;
  return <StackDetail stack={stack} catalog={catalog} />;
}

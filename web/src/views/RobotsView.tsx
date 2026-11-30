import { useState } from "react";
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
import Tiles from "@cloudscape-design/components/tiles";
import type { Catalog, ControlStack, RobotSummary } from "../api/types";
import ModelPreview from "../components/ModelPreview";
import { go } from "../nav";
import { useCatalog } from "../useCatalog";

const BASE_LABEL: Record<string, string> = { wheeled: "Wheeled", legged: "Legged", arm: "Fixed-base arm" };
const deg = (rad: number) => `${((rad * 180) / Math.PI).toFixed(0)}°`;
const stackName = (catalog: Catalog, n: string) => catalog.controllers.find((c) => c.name === n)?.display_name ?? n;

function RobotList({ catalog }: { catalog: Catalog }) {
  return (
    <Table
      variant="full-page"
      wrapLines
      header={<Header variant="h1" counter={`(${catalog.robots.length})`}
        description="Robots are data packages described by capability profiles. Each lists the control stacks that drive it through the same ROS 2 contract it would use on hardware.">
        Robots</Header>}
      items={catalog.robots}
      trackBy="name"
      empty={<Box>No robots published yet.</Box>}
      columnDefinitions={[
        { id: "name", header: "Robot", isRowHeader: true,
          cell: (r) => <Link href={`#/robots/${r.name}`} onFollow={(e) => { e.preventDefault(); go(`#/robots/${r.name}`); }}>{r.display_name}</Link> },
        { id: "base", header: "Base", cell: (r) => BASE_LABEL[r.base_type] ?? r.base_type },
        { id: "sensors", header: "Sensors", cell: (r) => r.sensors.map((s) => s.type).join(", ") || "–" },
        { id: "stacks", header: "Control stacks", cell: (r) => r.control_stacks.map((n) => stackName(catalog, n)).join(", ") || "–" },
      ]}
    />
  );
}

function ControlStacks({ robot, stacks }: { robot: RobotSummary; stacks: ControlStack[] }) {
  const available = stacks.filter((s) => robot.control_stacks.includes(s.name));
  const [stack, setStack] = useState(available[0]?.name ?? "");
  return (
    <Container header={<Header variant="h2" description="The stacks whose profiles match this robot.">Control stacks</Header>}>
      <SpaceBetween size="m">
        {available.length ? (
          <Tiles value={stack} onChange={({ detail }) => setStack(detail.value)} columns={1}
            items={available.map((s) => ({
              value: s.name, label: s.display_name,
              description: `${s.description}${s.uses_llm ? ` Uses Amazon Bedrock (${s.model_id_default ?? "default model"}).` : ""}`,
            }))} />
        ) : <Box color="text-status-inactive">No control stack is compatible with this robot.</Box>}
        <SpaceBetween direction="horizontal" size="xs">
          <Button variant="primary" disabled={!stack} onClick={() => go(`#/simulation?robot=${robot.name}&controller=${stack}`)}>
            Simulate with this control stack
          </Button>
          {stacks.find((s) => s.name === stack)?.uses_llm && (
            <Button iconName="contact" onClick={() => go(`#/simulation?robot=${robot.name}&controller=${stack}&task=operator_chat`)}>
              Chat with this robot
            </Button>
          )}
        </SpaceBetween>
      </SpaceBetween>
    </Container>
  );
}

function RobotDetail({ robot, catalog }: { robot: RobotSummary; catalog: Catalog }) {
  const b = robot.base;
  const arm = robot.base_type === "arm";
  const sim = robot.simulation;
  const motion = arm
    ? [{ label: "Joints", value: (b.joints ?? []).join(", ") },
       { label: "Gripper joint", value: b.gripper_joint ?? "–" },
       { label: "Drives", value: b.drive ? `PD position: stiffness ${b.drive.stiffness} N·m/rad, damping ${b.drive.damping} N·m·s/rad, ≤ ${b.drive.max_effort} N·m, ≤ ${b.drive.max_velocity} rad/s` : "–" }]
    : [{ label: "Kinematics", value: b.kinematics ?? (robot.base_type === "legged" ? "RL locomotion policy" : "–") },
       { label: "Max speed", value: `${b.max_linear} m/s, ${b.max_angular} rad/s` },
       ...(b.wheel_radius ? [{ label: "Wheels", value: `radius ${b.wheel_radius} m, track ${b.track_width} m` }] : []),
       { label: "Footprint", value: robot.footprint ? `radius ${robot.footprint.radius} m` : "–" }];
  const joints = arm ? (b.joints ?? []).map((j, i) => ({ j, init: b.init_joint_positions?.[i], rest: b.rest_pose_deg?.[j] })) : [];
  const io = robot.io;
  const ioRows = io ? [
    ...io.provides.map((t) => ({ ...t, dir: "robot → control stack" })),
    ...io.consumes.map((t) => ({ ...t, dir: "control stack → robot" })),
    ...io.services.map((t) => ({ ...t, dir: "service" })),
  ] : robot.topics.map((name) => ({ name, type: undefined, dir: "robot → control stack" }));
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Robots", href: "#/robots" }, { text: robot.display_name, href: `#/robots/${robot.name}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1" description={robot.description}>{robot.display_name}</Header>}
    >
      <SpaceBetween size="l">
        <Container header={<Header variant="h2" description="Rendered in the browser from the robot's USD (geometry and flat colours, joints at their default positions).">3D preview</Header>}>
          <ModelPreview kind="robots" name={robot.name} displayName={robot.display_name} hasModel={robot.has_model} note={robot.model_note} />
        </Container>
        <Container header={<Header variant="h2">Details</Header>}>
          <KeyValuePairs
            columns={3}
            items={[
              { label: "Package", value: <Box variant="code">{robot.name}</Box> },
              { label: "ROS namespace", value: <Box variant="code">/{robot.namespace}</Box> },
              { label: "Base", value: BASE_LABEL[robot.base_type] ?? robot.base_type },
              { label: "Profiles", value: robot.profiles.join(", ") },
              ...motion,
              { label: "Physics", value: `${Math.round(1 / sim.physics_dt)} Hz${sim.physics_device ? ` on ${sim.physics_device === "cuda" ? "the GPU" : "the CPU"}` : ""}, frames every ${sim.render_dt.toFixed(3)} s` },
              { label: "Model", value: sim.usd ?? (sim.policy ? `Isaac Sim policy spec ${sim.policy}` : "–") },
              ...(robot.asset_note ? [{ label: "Assets", value: robot.asset_note }] : []),
            ]}
          />
        </Container>
        {arm && (
          <Table
            header={<Header variant="h2" counter={`(${joints.length})`} description="Controller order of base.joints.">Joints</Header>}
            items={joints}
            columnDefinitions={[
              { id: "j", header: "Joint", cell: (r) => r.j, isRowHeader: true },
              { id: "init", header: "Initial position", cell: (r) => (r.init != null ? deg(r.init) : "–") },
              { id: "rest", header: "Rest pose", cell: (r) => (r.rest != null ? `${r.rest}°` : "–") },
            ]}
          />
        )}
        <Table
          header={<Header variant="h2" counter={`(${robot.sensors.length})`}>Sensors</Header>}
          items={robot.sensors}
          columnDefinitions={[
            { id: "t", header: "Sensor", cell: (s) => s.type, isRowHeader: true },
            { id: "d", header: "Detail", cell: (s) => s.detail },
          ]}
        />
        <ControlStacks robot={robot} stacks={catalog.controllers} />
        <Table
          header={<Header variant="h2" counter={`(${ioRows.length})`}
            description="The robot I/O contract: all a control stack can see or command. Ground truth and simulator control are on a graph it cannot reach.">
            Robot I/O contract</Header>}
          items={ioRows}
          columnDefinitions={[
            { id: "n", header: "Name", cell: (t) => <Box variant="code">{t.name}</Box>, isRowHeader: true },
            { id: "type", header: "Type", cell: (t) => t.type ?? "–" },
            { id: "dir", header: "Direction", cell: (t) => t.dir },
          ]}
        />
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function RobotsView({ itemId }: { itemId?: string }) {
  const { catalog, error } = useCatalog();
  if (error) return <Alert type="error" header="Could not load the catalog">{error}</Alert>;
  if (!catalog) return <Spinner size="large" />;
  if (!itemId) return <RobotList catalog={catalog} />;
  const robot = catalog.robots.find((r) => r.name === itemId);
  if (!robot) return <Alert type="warning" header="Robot not found">No published robot is called {itemId}. <Link href="#/robots">All robots</Link></Alert>;
  return <RobotDetail robot={robot} catalog={catalog} />;
}

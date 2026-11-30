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
import type { SceneSummary } from "../api/types";
import ModelPreview from "../components/ModelPreview";
import { go } from "../nav";
import { useCatalog } from "../useCatalog";

const deg = (rad: number) => `${Math.round((rad * 180) / Math.PI)}°`;
const fmt = (v: number, d = 2) => v.toFixed(d);
const isManip = (s: SceneSummary) => s.kind === "manipulation";

function MapPreview({ name }: { name: string }) {
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    api.scenePreview(name).then((r) => setUrl(r.url)).catch(() => setFailed(true));
  }, [name]);
  if (failed) return <Box color="text-status-inactive">No map preview</Box>;
  if (!url) return <Spinner />;
  return <img src={url} alt={`Occupancy map of ${name}: obstacles dark, named locations orange, spawn points green`}
    style={{ width: "100%", maxWidth: 720, border: "1px solid #d1d5db", borderRadius: 8 }} />;
}

function SceneList({ scenes }: { scenes: SceneSummary[] }) {
  return (
    <Table
      variant="full-page"
      wrapLines
      header={<Header variant="h1" counter={`(${scenes.length})`}
        description="USD stages: navigation scenes (occupancy map, named locations) and table-top manipulation scenes (tracked objects). Scenes are data packages: adding one needs no image rebuild.">
        Scenes</Header>}
      items={scenes}
      trackBy="name"
      empty={<Box>No scenes published yet.</Box>}
      columnDefinitions={[
        { id: "name", header: "Scene", isRowHeader: true,
          cell: (s) => <Link href={`#/scenes/${s.name}`} onFollow={(e) => { e.preventDefault(); go(`#/scenes/${s.name}`); }}>{s.display_name}</Link> },
        { id: "kind", header: "Kind", cell: (s) => (isManip(s) ? "Manipulation" : "Navigation") },
        { id: "contents", header: "Contents", cell: (s) => isManip(s)
          ? `${s.objects?.length ?? 0} tracked objects`
          : `${s.locations.length} named locations, ${s.obstacles} obstacles` },
        { id: "spawns", header: "Spawn points", cell: (s) => s.spawns.join(", ") },
      ]}
    />
  );
}

function SceneDetail({ scene }: { scene: SceneSummary }) {
  const spawns = Object.entries(scene.spawn_poses).map(([name, p]) => ({ name, ...p }));
  const locations = Object.entries(scene.location_poses).map(([name, p]) => ({ name, ...p, spawn: name in scene.spawn_poses }));
  return (
    <ContentLayout
      breadcrumbs={<BreadcrumbGroup items={[{ text: "Scenes", href: "#/scenes" }, { text: scene.display_name, href: `#/scenes/${scene.name}` }]}
        onFollow={(e) => { e.preventDefault(); go(e.detail.href); }} />}
      header={<Header variant="h1" description={scene.description}
        actions={<Button variant="primary" onClick={() => go(`#/simulation?scene=${scene.name}`)}>Simulate in this scene</Button>}>
        {scene.display_name}</Header>}
    >
      <SpaceBetween size="l">
        <Container header={<Header variant="h2" description="Rendered in the browser from the scene's USD stage (geometry and flat colours; no textures or lighting of the simulator).">3D preview</Header>}>
          <ModelPreview kind="scenes" name={scene.name} displayName={scene.display_name} hasModel={scene.has_model} note={scene.model_note} />
        </Container>
        <Container header={<Header variant="h2">Details</Header>}>
          <KeyValuePairs
            columns={3}
            items={[
              { label: "Package", value: <Box variant="code">{scene.name}</Box> },
              { label: "Kind", value: isManip(scene) ? "Table-top manipulation (tracked objects, no occupancy map)" : "Navigation (occupancy map, named locations)" },
              { label: "Stage", value: scene.stage ?? "–" },
              ...(isManip(scene) ? [{ label: "Tracked objects", value: String(scene.objects?.length ?? 0) }] : [
                { label: "Extent", value: scene.bounds ? `${scene.bounds.x[1] - scene.bounds.x[0]} × ${scene.bounds.y[1] - scene.bounds.y[0]} m` : "–" },
                { label: "Static obstacles", value: String(scene.obstacles) },
                { label: "Named locations", value: String(scene.locations.length) },
                { label: "Map frame", value: "Identical to the world frame; the occupancy map is rasterised from the stage geometry" },
              ]),
              { label: "Spawn points", value: scene.spawns.join(", ") },
              ...(scene.asset_note ? [{ label: "Assets", value: scene.asset_note }] : []),
            ]}
          />
        </Container>
        {isManip(scene) ? (
          <>
            <Table
              header={<Header variant="h2" counter={`(${spawns.length})`} description="Where an arm's root link is bolted to the world.">Arm mounts</Header>}
              items={spawns}
              columnDefinitions={[
                { id: "n", header: "Mount", cell: (m) => m.name, isRowHeader: true },
                { id: "xyz", header: "Position x, y, z (m)", cell: (m) => `${fmt(m.x)}, ${fmt(m.y)}, ${fmt(m.z ?? 0)}` },
                { id: "yaw", header: "Heading", cell: (m) => deg(m.yaw) },
              ]}
            />
            <Table
              header={<Header variant="h2" counter={`(${scene.objects?.length ?? 0})`}
                description="Rigid bodies whose true poses are recorded as ground truth and randomised between episodes; never visible to a control stack.">Tracked objects</Header>}
              items={scene.objects ?? []}
              columnDefinitions={[
                { id: "n", header: "Object", cell: (o) => o.name, isRowHeader: true },
                { id: "role", header: "Role", cell: (o) => o.role },
                { id: "mass", header: "Mass (kg)", cell: (o) => String(o.mass) },
                { id: "pose", header: "Position x, y, z (m)", cell: (o) => (o.pose ? o.pose.xyz.map((v) => fmt(v, 3)).join(", ") : "–") },
              ]}
            />
          </>
        ) : (
          <>
            <Container header={<Header variant="h2" description="What Nav2 localises and plans on. Obstacles dark, named locations orange, spawn points green.">Occupancy map</Header>}>
              <MapPreview name={scene.name} />
            </Container>
            <Table
              header={<Header variant="h2" counter={`(${locations.length})`} description="Places tasks pick their waypoints from, by name.">Named locations</Header>}
              items={locations}
              columnDefinitions={[
                { id: "name", header: "Location", cell: (l) => l.name, isRowHeader: true },
                { id: "x", header: "x (m)", cell: (l) => fmt(l.x, 1) },
                { id: "y", header: "y (m)", cell: (l) => fmt(l.y, 1) },
                { id: "yaw", header: "Heading", cell: (l) => deg(l.yaw) },
                { id: "spawn", header: "Spawn point", cell: (l) => (l.spawn ? "yes" : "") },
              ]}
            />
          </>
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

export default function ScenesView({ itemId }: { itemId?: string }) {
  const { catalog, error } = useCatalog();
  if (error) return <Alert type="error" header="Could not load the catalog">{error}</Alert>;
  if (!catalog) return <Spinner size="large" />;
  if (!itemId) return <SceneList scenes={catalog.scenes} />;
  const scene = catalog.scenes.find((s) => s.name === itemId);
  if (!scene) return <Alert type="warning" header="Scene not found">No published scene is called {itemId}. <Link href="#/scenes">All scenes</Link></Alert>;
  return <SceneDetail scene={scene} />;
}

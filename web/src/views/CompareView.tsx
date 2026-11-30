// Compare two runs on the same episodes (design §5.11): same scene, task and seed, so the episodes pair one to one.
// GET /v1/compare?runs=a,b: paired McNemar exact test, Fisher on the totals, Wilson intervals, falls, durations.
import { useEffect, useMemo, useState } from "react";
import Alert from "@cloudscape-design/components/alert";
import Box from "@cloudscape-design/components/box";
import ColumnLayout from "@cloudscape-design/components/column-layout";
import Container from "@cloudscape-design/components/container";
import ContentLayout from "@cloudscape-design/components/content-layout";
import FormField from "@cloudscape-design/components/form-field";
import Header from "@cloudscape-design/components/header";
import KeyValuePairs from "@cloudscape-design/components/key-value-pairs";
import Select from "@cloudscape-design/components/select";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Spinner from "@cloudscape-design/components/spinner";
import StatusIndicator from "@cloudscape-design/components/status-indicator";
import { api } from "../api/client";
import type { Comparison, Run } from "../api/types";
import { go } from "../nav";

const label = (r: Run) => `${r.name || r.runId} · ${r.robot}${r.model ? ` · ${r.model}` : ""} · seed ${r.seed}`;
const pct = (lo: number, hi: number) => `${Math.round(lo * 100)}–${Math.round(hi * 100)} %`;

export default function CompareView({ query }: { query?: URLSearchParams }) {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const init = (query?.get("runs") ?? "").split(",");
  const [a, setA] = useState(init[0] ?? "");
  const [b, setB] = useState(init[1] ?? "");
  const [c, setC] = useState<Comparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { api.listRuns(200).then(setRuns).catch((e) => setError(String(e))); }, []);
  const ra = runs?.find((r) => r.runId === a);
  // only runs of the same scene, task and seed are comparable
  const partners = useMemo(() => (runs ?? []).filter((r) => r.runId !== a && (!ra || (r.scene === ra.scene && r.task === ra.task && r.seed === ra.seed))), [runs, a, ra]);
  useEffect(() => {
    setC(null);
    setError(null);
    if (!a || !b) return;
    go(`#/compare?runs=${a},${b}`);
    api.compareRuns(a, b).then(setC).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [a, b]);
  const opt = (r: Run) => ({ value: r.runId, label: label(r), description: `${r.scene} · ${r.task} · ${r.status}` });
  return (
    <ContentLayout header={<Header variant="h1" description="Two runs of the same scene, task and seed run the same episodes: compare what differs (robot, control stack, model) episode by episode.">Compare runs</Header>}>
      <SpaceBetween size="l">
        {error && <Alert type="error">{error}</Alert>}
        {!runs && !error && <Spinner />}
        {runs && (
          <Container>
            <ColumnLayout columns={2}>
              <FormField label="Run A"><Select filteringType="auto" selectedOption={ra ? opt(ra) : null} options={runs.map(opt)}
                onChange={({ detail }) => { setA(detail.selectedOption.value!); setB(""); }} /></FormField>
              <FormField label="Run B" description="Runs of the same scene, task and seed as A"><Select filteringType="auto"
                selectedOption={partners.find((r) => r.runId === b) ? opt(partners.find((r) => r.runId === b)!) : null}
                options={partners.map(opt)} onChange={({ detail }) => setB(detail.selectedOption.value!)} empty="No comparable run" /></FormField>
            </ColumnLayout>
          </Container>
        )}
        {c && (
          <Container header={<Header variant="h2" description={`Same: ${Object.entries(c.same).map(([k, v]) => `${k} ${v}`).join(", ")}. Differs: ${c.differs.join(", ") || "nothing"}.`}>Result</Header>}>
            <SpaceBetween size="m">
              <Box fontSize="heading-l"><StatusIndicator type={c.verdict === "no difference" ? "info" : "success"}>{c.verdict}</StatusIndicator></Box>
              <KeyValuePairs columns={4} items={[
                { label: "A succeeded", value: `${c.a.successes}/${c.a.episodes} (95 %: ${pct(...c.a.successRateCI95)})` },
                { label: "B succeeded", value: `${c.b.successes}/${c.b.episodes} (95 %: ${pct(...c.b.successRateCI95)})` },
                { label: "Paired episodes", value: `${c.paired} (only A: ${c.discordant.onlyA}, only B: ${c.discordant.onlyB})` },
                { label: "p (McNemar, paired)", value: c.pMcNemar ?? "–" },
                { label: "p (Fisher, totals)", value: c.pFisher ?? "–" },
                { label: "Falls A / B", value: `${c.a.falls} / ${c.b.falls}` },
                { label: "Collisions A / B", value: `${c.a.collisions} / ${c.b.collisions}` },
                { label: "Mean duration, both succeeded", value: `${c.meanDurationBothS.a ?? "–"} s / ${c.meanDurationBothS.b ?? "–"} s` },
                { label: "Episodes to tell these rates apart", value: c.episodesNeeded ? `≈ ${c.episodesNeeded} per run (80 % power)` : "–" },
              ]} />
            </SpaceBetween>
          </Container>
        )}
      </SpaceBetween>
    </ContentLayout>
  );
}

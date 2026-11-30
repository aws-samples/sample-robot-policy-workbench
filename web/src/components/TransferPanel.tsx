// The transfer report of a training job (design §5.11): what each policy showed in Isaac Lab next to what it does in
// robots-sim, the evaluation simulator, with its runs and suites; for an expert's dataset, the replay and the policies
// started on its recorded starts.
import { useEffect, useState } from "react";
import Box from "@cloudscape-design/components/box";
import Header from "@cloudscape-design/components/header";
import Link from "@cloudscape-design/components/link";
import SpaceBetween from "@cloudscape-design/components/space-between";
import Table from "@cloudscape-design/components/table";
import { api } from "../api/client";
import type { TrainingTransfer, TransferRun, TransferTotal } from "../api/types";
import { go } from "../nav";

const pct = (v?: number | null) => (v == null ? "–" : `${Math.round(v * 100)} %`);
const total = (t: TransferTotal) => (t.episodes ? `${t.successes}/${t.episodes} (${pct(t.successRate)})${t.falls ? `, ${t.falls} falls` : ""}` : "not run yet");
const follow = (href: string) => (e: CustomEvent) => { e.preventDefault(); go(href); };

function Runs({ runs }: { runs: TransferRun[] }) {
  if (!runs.length) return <Box color="text-status-inactive">–</Box>;
  return (
    <SpaceBetween size="xxs">
      {runs.slice(0, 4).map((r) => (
        <Box key={r.runId} fontSize="body-s">
          <Link href={r.suiteId ? `#/suites/${r.suiteId}` : `#/simulation/${r.runId}`}
            onFollow={follow(r.suiteId ? `#/suites/${r.suiteId}` : `#/simulation/${r.runId}`)}>{r.suiteId ? `suite ${r.suiteLabel ?? ""}` : r.name ?? r.runId}</Link>
          {` · ${r.scene ?? ""}: ${r.successes ?? 0}/${r.episodes}`}{r.successRateCI95 ? ` (${pct(r.successRateCI95[0])}–${pct(r.successRateCI95[1])})` : ""}
        </Box>
      ))}
      {runs.length > 4 && <Box fontSize="body-s" color="text-status-inactive">and {runs.length - 4} more</Box>}
    </SpaceBetween>
  );
}

export default function TransferPanel({ trainingId }: { trainingId: string }) {
  const [tr, setTr] = useState<TrainingTransfer | null>(null);
  useEffect(() => { api.trainingTransfer(trainingId).then(setTr).catch(() => setTr(null)); }, [trainingId]);
  if (!tr || (!tr.policies.length && !tr.dataset)) return null;
  return (
    <SpaceBetween size="l">
      {tr.policies.length > 0 && (
        <Table variant="container" wrapLines
          header={<Header variant="h2" description="What each policy showed in Isaac Lab, and what it does in robots-sim (ground truth, seeded episodes). A policy can score well in one simulator and fail in the other.">Transfer to robots-sim</Header>}
          items={tr.policies} trackBy="label"
          columnDefinitions={[
            { id: "p", header: "Policy", cell: (p) => <>{p.label}{p.model && <Box fontSize="body-s" color="text-body-secondary">{p.model}</Box>}</> },
            { id: "il", header: "Isaac Lab evaluation", cell: (p) => p.isaacLab?.mean_return != null
              ? `return ${p.isaacLab.mean_return.toFixed(1)}${p.isaacLab.ci95 != null ? ` ± ${p.isaacLab.ci95.toFixed(1)}` : ""}` : "–" },
            { id: "par", header: "Parity gate", cell: (p) => p.parity ? ((p.parity as { ok?: boolean }).ok ? "passed" : "failed") : "–" },
            { id: "rs", header: "robots-sim (all runs)", cell: (p) => total(p.total) },
            { id: "runs", header: "Runs and suites", cell: (p) => <Runs runs={p.robotsSim} /> },
          ]} />
      )}
      {tr.dataset && (
        <Table variant="container" wrapLines
          header={<Header variant="h2" description="The demonstrations replayed open loop in robots-sim, and policies started on the same recorded starts: a policy cannot do better here than the demonstrations it learnt from.">Demonstrations in robots-sim</Header>}
          items={tr.dataset.groups} trackBy="label" empty={<Box>Not replayed yet: Simulation → New run → control stack Replay, Recorded starts {tr.dataset.datasetId}.</Box>}
          columnDefinitions={[
            { id: "g", header: "On the recorded starts", cell: (g) => g.label },
            { id: "t", header: "Success", cell: (g) => total(g.total) },
            { id: "r", header: "Runs and suites", cell: (g) => <Runs runs={g.runs} /> },
          ]} />
      )}
    </SpaceBetween>
  );
}

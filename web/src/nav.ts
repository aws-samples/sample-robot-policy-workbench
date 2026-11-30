// Hash routing: #/scenes, #/scenes/<name>, #/robots, #/robots/<name>, #/simulation, #/simulation/<runId>,
// #/datasets, #/datasets/<datasetId>, #/stacks, #/stacks/<name>, #/models, #/models/<name>, #/training,
// #/training/<trainingId>, with optional ?query for
// prefilled forms.
import { useEffect, useState } from "react";

export interface Route {
  section: "scenes" | "robots" | "stacks" | "models" | "simulation" | "datasets" | "training" | "compare" | "demos" | "suites" | "sweeps";
  runId?: string;
  /** a scene or robot package name, or a dataset id: its detail page */
  itemId?: string;
  query: URLSearchParams;
}

export function parse(hash: string): Route {
  const [path, qs] = hash.replace(/^#/, "").split("?");
  const parts = path.split("/").filter(Boolean);
  const section = (["scenes", "robots", "stacks", "models", "simulation", "datasets", "training", "compare", "demos", "suites", "sweeps"].includes(parts[0]) ? parts[0] : "scenes") as Route["section"];
  return {
    section,
    runId: section === "simulation" ? parts[1] : undefined,
    itemId: section !== "simulation" && parts[1] ? decodeURIComponent(parts[1]) : undefined,
    query: new URLSearchParams(qs ?? ""),
  };
}

export function useRoute(): Route {
  const [route, setRoute] = useState(() => parse(window.location.hash));
  useEffect(() => {
    const on = () => setRoute(parse(window.location.hash));
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return route;
}

export function go(href: string): void {
  window.location.hash = href.replace(/^#/, "");
}

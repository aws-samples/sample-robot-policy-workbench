import { useEffect, useState } from "react";
import { api } from "./api/client";
import type { Catalog } from "./api/types";

let cached: Catalog | null = null;

export function useCatalog(): { catalog: Catalog | null; error: string | null } {
  const [catalog, setCatalog] = useState<Catalog | null>(cached);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (cached) return;
    api
      .catalog()
      .then((c) => {
        c = { ...c, models: c.models ?? [] };        // a catalog published before model packages existed
        cached = c;
        setCatalog(c);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);
  return { catalog, error };
}

export function displayName<T extends { name: string; display_name: string }>(items: T[] | undefined, name: string): string {
  return items?.find((i) => i.name === name)?.display_name ?? name;
}

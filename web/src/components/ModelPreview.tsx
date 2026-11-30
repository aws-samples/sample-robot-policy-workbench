import { lazy, Suspense, useEffect, useState } from "react";
import Box from "@cloudscape-design/components/box";
import Spinner from "@cloudscape-design/components/spinner";
import { api } from "../api/client";

// three.js is only downloaded when a detail page shows a preview
const ModelViewer = lazy(() => import("./ModelViewer"));

interface Props {
  kind: "robots" | "scenes";
  name: string;
  displayName: string;
  hasModel?: boolean;
  note?: string;
}

/** The package's USD stage, previewed in 3D (flat colours) from the GLB the publish step derived from it. */
export default function ModelPreview({ kind, name, displayName, hasModel, note }: Props) {
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setUrl(null);
    setError(null);
    if (hasModel) api.model(kind, name).then((r) => setUrl(r.url)).catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, [kind, name, hasModel]);
  if (!hasModel) return <Box color="text-status-inactive">{note ?? "No 3D preview for this package."}</Box>;
  if (error) return <Box color="text-status-error">Could not load the 3D preview: {error}</Box>;
  if (!url) return <Spinner />;
  return (
    <Suspense fallback={<Spinner />}>
      <ModelViewer url={url} label={`3D preview of ${displayName}, from its USD stage. Drag to rotate, scroll to zoom.`} />
    </Suspense>
  );
}

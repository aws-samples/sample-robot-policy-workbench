// Thin client for the robots-sim HTTP API. Every call carries the Cognito ID token; the API rejects anything else.
import { getConfig } from "../config";
import type { ComponentBundle, CreateSuiteRequest, Suite, Catalog, ChatMessage, Comparison, ChatState, CreateDatasetRequest, CreateRlTrainingRequest, CreateRunRequest, CreateTrainingRequest, Dataset, DeleteRunResult, EpisodeArtifacts, LiveStatus, LiveViewCredentials, RlRecipe, Run, RunDetail, Training, TrainingMonitor, TrainingRecipe, TrainingTransfer, TransferTotal } from "./types";

let tokenProvider: () => Promise<string | null> = async () => null;
export function setTokenProvider(p: () => Promise<string | null>): void {
  tokenProvider = p;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  const token = await tokenProvider();
  if (token) headers.Authorization = `Bearer ${token}`;
  const res = await fetch(`${getConfig().apiUrl.replace(/\/$/, "")}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) {
    let message = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (data?.error) message = data.error;
      else if (data?.message) message = data.message;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, message);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  me: () => request<{ user: string; fleet: "stub" | "live"; training?: "stub" | "live" }>("GET", "/v1/me"),
  catalog: () => request<Catalog>("GET", "/v1/catalog"),
  scenePreview: (name: string) => request<{ url: string }>("GET", `/v1/catalog/scenes/${name}/preview`),
  model: (kind: "robots" | "scenes", name: string) =>
    request<{ url: string; bytes?: number }>("GET", `/v1/catalog/${kind}/${encodeURIComponent(name)}/model`),
  listRuns: (limit = 50) => request<{ items: Run[] }>("GET", `/v1/runs?limit=${limit}`).then((r) => r.items),
  getRun: (runId: string) => request<RunDetail>("GET", `/v1/runs/${runId}`),
  compareRuns: (a: string, b: string) => request<Comparison>("GET", `/v1/compare?runs=${a},${b}`),
  createRun: (body: CreateRunRequest) => request<RunDetail>("POST", "/v1/runs", body),
  listComponents: (robot?: string) =>
    request<{ items: ComponentBundle[] }>("GET", `/v1/components${robot ? `?robot=${encodeURIComponent(robot)}` : ""}`)
      .then((r) => r.items),
  cancelRun: (runId: string) => request<RunDetail>("POST", `/v1/runs/${runId}/cancel`),
  retryRun: (runId: string) => request<RunDetail>("POST", `/v1/runs/${runId}/retry`),
  deleteRun: (runId: string) => request<DeleteRunResult>("DELETE", `/v1/runs/${runId}`),
  chat: (runId: string, after?: string) =>
    request<ChatState>("GET", `/v1/runs/${runId}/chat${after ? `?after=${encodeURIComponent(after)}` : ""}`),
  sendChat: (runId: string, text: string) => request<ChatMessage>("POST", `/v1/runs/${runId}/chat`, { text }),
  live: (runId: string) => request<LiveStatus>("GET", `/v1/runs/${runId}/live`),
  episodeArtifacts: (runId: string, episodeId: string) =>
    request<EpisodeArtifacts>("GET", `/v1/runs/${runId}/episodes/${episodeId}/artifacts`),
  liveViewCredentials: (channel: string) => request<LiveViewCredentials>("GET", `/v1/live-view/${channel}/credentials`),
  listDatasets: (limit = 50) => request<{ items: Dataset[] }>("GET", `/v1/datasets?limit=${limit}`).then((r) => r.items),
  getDataset: (datasetId: string) => request<Dataset>("GET", `/v1/datasets/${datasetId}`),
  createDataset: (body: CreateDatasetRequest) => request<Dataset>("POST", "/v1/datasets", body),
  deleteDataset: (datasetId: string) =>
    request<{ datasetId: string; deleted?: boolean; deleting?: boolean; objects?: number; note?: string }>("DELETE", `/v1/datasets/${datasetId}`),
  trainingRecipes: () => request<{ items: (TrainingRecipe | RlRecipe)[]; mode: "stub" | "live" }>("GET", "/v1/training/recipes"),
  createSweep: (body: Record<string, unknown>) =>
    request<{ sweepId: string; trainings: Training[] }>("POST", "/v1/training-sweeps", body),
  listSuites: () => request<{ items: Suite[] }>("GET", "/v1/suites").then((r) => r.items),
  getSuite: (id: string) => request<Suite>("GET", `/v1/suites/${id}`),
  createSuite: (body: CreateSuiteRequest) => request<Suite>("POST", "/v1/suites", body),
  listTrainings: (limit = 50) => request<{ items: Training[] }>("GET", `/v1/trainings?limit=${limit}`).then((r) => r.items),
  getTraining: (id: string) => request<Training>("GET", `/v1/trainings/${id}`),
  trainingTransfer: (id: string) => request<TrainingTransfer>("GET", `/v1/trainings/${id}/transfer`),
  modelsTransfer: () => request<{ models: Record<string, TransferTotal> }>("GET", "/v1/models-transfer"),
  createTraining: (body: CreateTrainingRequest | CreateRlTrainingRequest) => request<Training>("POST", "/v1/trainings", body),
  trainingMonitor: (id: string, stage?: string) =>
    request<TrainingMonitor>("GET", `/v1/trainings/${id}/monitor${stage ? `?stage=${stage}` : ""}`),
  trainingLogs: (id: string, stage?: string, limit = 200) =>
    request<{ stage: string; job: string | null; lines: { t: number; message: string }[]; logsUrl?: string }>(
      "GET", `/v1/trainings/${id}/logs?limit=${limit}${stage ? `&stage=${stage}` : ""}`),
  cancelTraining: (id: string) => request<Training>("POST", `/v1/trainings/${id}/cancel`),
  /** Record the demo clip of a finished Sprout training (the same clip ``video: true`` records at training time). */
  recordDemo: (id: string, force = false) => request<Training>("POST", `/v1/trainings/${id}/demo`, force ? { force: true } : {}),
  deleteTraining: (id: string) =>
    request<{ trainingId: string; deleted: boolean; objects?: number; model?: string }>("DELETE", `/v1/trainings/${id}`),
};

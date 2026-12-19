import type {
  AlignmentReport,
  EvalRunSummary,
  HealthInfo,
  RecipeSummary,
  Trajectory,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {})
    },
    ...init
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `HTTP ${response.status}`);
  }
  return (await response.json()) as T;
}

export const api = {
  getHealth: () => request<HealthInfo>("/api/health"),
  listRecipes: () => request<{ recipes: RecipeSummary[] }>("/api/recipes"),
  listEvalRuns: () => request<EvalRunSummary[]>("/api/evals/runs"),
  getEvalRun: (runId: string) => request<EvalRunSummary>(`/api/evals/runs/${runId}`),
  getTrajectory: (trajectoryId: string) =>
    request<Trajectory>(`/api/trajectories/${trajectoryId}`),
  triggerEvalRun: (payload: {
    recipe_filename: string;
    strict_policy_override?: boolean;
  }) =>
    request<EvalRunSummary>("/api/evals/run", {
      method: "POST",
      body: JSON.stringify(payload)
    }),
  parseLogs: (payload: { raw_logs: string; validators: unknown[] }) =>
    request<EvalRunSummary>("/api/evals/parse-logs", {
      method: "POST",
      body: JSON.stringify(payload)
    }),
  listAlignmentRuns: () => request<AlignmentReport[]>("/api/alignment/runs"),
  triggerAlignment: (payload: { dataset_filename: string; threshold: number }) =>
    request<AlignmentReport>("/api/alignment/run", {
      method: "POST",
      body: JSON.stringify(payload)
    })
};

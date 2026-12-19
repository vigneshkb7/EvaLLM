export interface ToolCallRecord {
  name: string;
  arguments: Record<string, unknown>;
  output: unknown;
  latency_ms: number;
  success: boolean;
  error: string | null;
}

export interface TrajectoryStep {
  turn_index: number;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls: ToolCallRecord[];
  latency_ms: number;
  tokens_in: number;
  tokens_out: number;
  timestamp: string;
}

export interface ValidatorResult {
  validator_id: string;
  validator_type: string;
  track: string;
  passed: boolean;
  score: number;
  weight: number;
  confidence: number;
  reasoning: string;
  details: Record<string, unknown>;
}

export interface Trajectory {
  id: string;
  scenario_id: string;
  scenario_name: string;
  profile_id: string;
  trial_index: number;
  status: "completed" | "failed" | "timeout";
  steps: TrajectoryStep[];
  total_latency_ms: number;
  total_tokens: number;
  validator_results: ValidatorResult[];
  track_scores: Record<string, number>;
  overall_score: number;
  passed: boolean;
  trace_id: string | null;
  error: string | null;
  metadata: Record<string, unknown>;
}

export interface EvalRunSummary {
  id: string;
  recipe_name: string;
  recipe_version: string;
  agent_name: string;
  status: "running" | "completed" | "failed";
  total_trajectories: number;
  passed_trajectories: number;
  pass_rate: number;
  overall_score: number;
  track_scores: Record<string, number>;
  avg_latency_ms: number;
  total_tokens: number;
  created_at: string;
  completed_at: string | null;
  trajectories: Trajectory[];
}

export interface RecipeSummary {
  filename: string;
  name: string;
  kind: "evaluation" | "alignment";
  description: string;
}

export interface AlignmentDisagreement {
  case_id: string;
  human_passed: boolean;
  judge_passed: boolean;
  human_score: number;
  judge_score: number;
  human_rationale: string;
  judge_reasoning: string;
}

export interface AlignmentReport {
  id: string;
  dataset_name: string;
  judge_model: string;
  total_cases: number;
  agreement_rate: number;
  cohens_kappa: number;
  precision: number;
  recall: number;
  f1_score: number;
  pearson_r: number;
  mean_absolute_error: number;
  confusion_matrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  disagreements: AlignmentDisagreement[];
  created_at: string;
}

export interface HealthInfo {
  status: string;
  service: string;
  llm_provider: string;
  judge_model: string;
  database_backend: string;
  langfuse_enabled: boolean;
}

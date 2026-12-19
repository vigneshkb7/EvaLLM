import { useState } from "react";
import { api } from "../api/client";
import type { EvalRunSummary, RecipeSummary, Trajectory } from "../types";

interface Props {
  recipes: RecipeSummary[];
  runs: EvalRunSummary[];
  selectedRun: EvalRunSummary | null;
  onRunCreated: (run: EvalRunSummary) => void;
  onSelectRun: (runId: string) => void;
  onAnnounce: (message: string) => void;
}

export function EvalRunsPanel({
  recipes,
  runs,
  selectedRun,
  onRunCreated,
  onSelectRun,
  onAnnounce
}: Props) {
  const evalRecipes = recipes.filter((r) => r.kind === "evaluation");
  const [selectedRecipe, setSelectedRecipe] = useState<string>(
    evalRecipes[0]?.filename ?? "sample_evals.yaml"
  );
  const [strictPolicy, setStrictPolicy] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedTrajectory, setSelectedTrajectory] = useState<Trajectory | null>(null);

  const activeTrajectories = selectedRun?.trajectories ?? [];
  const inspectedTrajectory =
    selectedTrajectory &&
    activeTrajectories.some((t) => t.id === selectedTrajectory.id)
      ? selectedTrajectory
      : activeTrajectories[0] ?? null;

  async function handleRunEval() {
    setRunning(true);
    setError(null);
    try {
      const result = await api.triggerEvalRun({
        recipe_filename: selectedRecipe,
        strict_policy_override: strictPolicy
      });
      onRunCreated(result);
      setSelectedTrajectory(result.trajectories[0] ?? null);
      onAnnounce(
        `Evaluation run completed: ${result.passed_trajectories} of ${result.total_trajectories} trajectories passed.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run evaluation.");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="panel-body">
      <section className="card" aria-labelledby="launcher-heading">
        <h2 id="launcher-heading">Parallel Simulation Launcher</h2>
        <div className="controls-row">
          <div className="field">
            <label htmlFor="recipe-select">Evaluation Recipe</label>
            <select
              id="recipe-select"
              value={selectedRecipe}
              onChange={(e) => setSelectedRecipe(e.target.value)}
            >
              {(evalRecipes.length > 0
                ? evalRecipes
                : [{ filename: "sample_evals.yaml", name: "sample_evals.yaml", kind: "evaluation" as const, description: "" }]
              ).map((r) => (
                <option key={r.filename} value={r.filename}>
                  {r.name} ({r.filename})
                </option>
              ))}
            </select>
          </div>

          <label className="checkbox-label" htmlFor="strict-policy-toggle">
            <input
              id="strict-policy-toggle"
              type="checkbox"
              checked={strictPolicy}
              onChange={(e) => setStrictPolicy(e.target.checked)}
            />
            Enforce strict agent policy (uncheck to simulate regression)
          </label>

          <button
            type="button"
            className="btn btn--primary"
            onClick={handleRunEval}
            disabled={running}
          >
            {running ? "Running Simulations..." : "Run Parallel Evaluation"}
          </button>
        </div>
        {error ? (
          <p className="error-banner" role="alert">
            {error}
          </p>
        ) : null}
      </section>

      {selectedRun ? (
        <section className="card" aria-labelledby="run-summary-heading">
          <h2 id="run-summary-heading">
            Run Summary: {selectedRun.recipe_name} ({selectedRun.agent_name})
          </h2>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Pass Rate</div>
              <div className="kpi-value">{(selectedRun.pass_rate * 100).toFixed(1)}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Overall Score</div>
              <div className="kpi-value">{selectedRun.overall_score.toFixed(2)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Trajectories</div>
              <div className="kpi-value">
                {selectedRun.passed_trajectories}/{selectedRun.total_trajectories}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Avg Latency</div>
              <div className="kpi-value">{selectedRun.avg_latency_ms.toFixed(1)} ms</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Total Tokens</div>
              <div className="kpi-value">{selectedRun.total_tokens}</div>
            </div>
          </div>

          <h3>Score Tracks</h3>
          <div className="tracks-grid">
            {Object.entries(selectedRun.track_scores).map(([track, score]) => (
              <div key={track} className="kpi-card">
                <div className="kpi-label">{track.replace(/_/g, " ")}</div>
                <div className="kpi-value">{(score * 100).toFixed(1)}%</div>
                <div className="track-bar-outer" aria-hidden="true">
                  <div
                    className="track-bar-inner"
                    style={{ width: `${Math.min(100, Math.max(0, score * 100))}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      ) : null}

      <section className="card" aria-labelledby="history-heading">
        <h2 id="history-heading">Evaluation Run History</h2>
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="runs-table-caption"
          className="table-wrapper"
        >
          <table className="responsive-table">
            <caption id="runs-table-caption">
              Persisted PostgreSQL / SQLite evaluation runs
            </caption>
            <thead>
              <tr>
                <th scope="col">Run ID</th>
                <th scope="col">Agent</th>
                <th scope="col">Pass Rate</th>
                <th scope="col">Score</th>
                <th scope="col">Latency</th>
                <th scope="col">Action</th>
              </tr>
            </thead>
            <tbody>
              {runs.length === 0 ? (
                <tr>
                  <td colSpan={6}>No evaluation runs recorded yet. Launch one above.</td>
                </tr>
              ) : (
                runs.map((run) => (
                  <tr
                    key={run.id}
                    className={selectedRun?.id === run.id ? "is-selected" : undefined}
                  >
                    <th scope="row">{run.id}</th>
                    <td data-label="Agent">{run.agent_name || run.recipe_name}</td>
                    <td data-label="Pass Rate">
                      <span
                        className={`badge ${
                          run.pass_rate >= 0.99 ? "badge--pass" : "badge--fail"
                        }`}
                      >
                        {(run.pass_rate * 100).toFixed(0)}% ({run.passed_trajectories}/
                        {run.total_trajectories})
                      </span>
                    </td>
                    <td data-label="Score">{run.overall_score.toFixed(2)}</td>
                    <td data-label="Latency">{run.avg_latency_ms.toFixed(1)} ms</td>
                    <td data-label="Action">
                      <button
                        type="button"
                        className="btn"
                        onClick={() => onSelectRun(run.id)}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {selectedRun && activeTrajectories.length > 0 ? (
        <section className="split-grid" aria-label="Trajectory inspector">
          <div className="card">
            <h2>Trajectories ({activeTrajectories.length})</h2>
            <div
              tabIndex={0}
              role="region"
              aria-labelledby="traj-table-caption"
              className="table-wrapper"
            >
              <table className="responsive-table">
                <caption id="traj-table-caption">
                  Simulated scenario trajectories and verdicts
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Scenario</th>
                    <th scope="col">Profile</th>
                    <th scope="col">Verdict</th>
                    <th scope="col">Score</th>
                    <th scope="col">Inspect</th>
                  </tr>
                </thead>
                <tbody>
                  {activeTrajectories.map((traj) => (
                    <tr
                      key={traj.id}
                      className={
                        inspectedTrajectory?.id === traj.id ? "is-selected" : undefined
                      }
                    >
                      <th scope="row">
                        {traj.scenario_name || traj.scenario_id} #{traj.trial_index + 1}
                      </th>
                      <td data-label="Profile">{traj.profile_id}</td>
                      <td data-label="Verdict">
                        <span
                          className={`badge ${traj.passed ? "badge--pass" : "badge--fail"}`}
                        >
                          {traj.passed ? "PASS" : "FAIL"}
                        </span>
                      </td>
                      <td data-label="Score">{traj.overall_score.toFixed(2)}</td>
                      <td data-label="Inspect">
                        <button
                          type="button"
                          className="btn"
                          onClick={() => setSelectedTrajectory(traj)}
                        >
                          View
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {inspectedTrajectory ? (
            <div className="card">
              <h2>
                Trajectory Trace: {inspectedTrajectory.scenario_name || inspectedTrajectory.scenario_id}
              </h2>
              <h3>Conversation & Tool-Execution Track</h3>
              {inspectedTrajectory.steps.map((step, idx) => (
                <div
                  key={`${step.turn_index}-${step.role}-${idx}`}
                  className={`step-card step-card--${step.role}`}
                >
                  <strong>
                    Turn {step.turn_index + 1} · {step.role.toUpperCase()}
                  </strong>
                  <p>{step.content}</p>
                  {step.tool_calls.map((tc, tIdx) => (
                    <div key={`${tc.name}-${tIdx}`} className="tool-box">
                      <div>
                        TOOL: <strong>{tc.name}</strong> ({tc.latency_ms.toFixed(1)} ms)
                      </div>
                      <div>args: {JSON.stringify(tc.arguments)}</div>
                      <div>out: {JSON.stringify(tc.output)}</div>
                    </div>
                  ))}
                </div>
              ))}

              <h3>Validator & LLM-Judge Verdicts</h3>
              <ul>
                {inspectedTrajectory.validator_results.map((res) => (
                  <li key={res.validator_id}>
                    <span
                      className={`badge ${res.passed ? "badge--pass" : "badge--fail"}`}
                    >
                      {res.passed ? "PASS" : "FAIL"}
                    </span>{" "}
                    <strong>{res.validator_id}</strong> ({res.validator_type} · {res.track}) —{" "}
                    score {res.score.toFixed(2)}: {res.reasoning}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}

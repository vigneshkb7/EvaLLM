import { useState } from "react";
import { api } from "../api/client";
import type { AlignmentReport, RecipeSummary } from "../types";

interface Props {
  recipes: RecipeSummary[];
  reports: AlignmentReport[];
  onReportCreated: (report: AlignmentReport) => void;
  onAnnounce: (message: string) => void;
}

export function AlignmentPanel({
  recipes,
  reports,
  onReportCreated,
  onAnnounce
}: Props) {
  const alignmentDatasets = recipes.filter((r) => r.kind === "alignment");
  const [datasetFilename, setDatasetFilename] = useState<string>(
    alignmentDatasets[0]?.filename ?? "human_alignment_sample.yaml"
  );
  const [threshold, setThreshold] = useState<number>(0.7);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const latest = reports[0] ?? null;

  async function handleRunAlignment() {
    setRunning(true);
    setError(null);
    try {
      const report = await api.triggerAlignment({
        dataset_filename: datasetFilename,
        threshold
      });
      onReportCreated(report);
      onAnnounce(
        `Alignment benchmark finished with ${(report.agreement_rate * 100).toFixed(1)}% agreement and Cohen's kappa ${report.cohens_kappa.toFixed(2)}.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Alignment benchmark failed.");
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="panel-body">
      <section className="card" aria-labelledby="align-launcher-heading">
        <h2 id="align-launcher-heading">Human Alignment Self-Benchmark</h2>
        <div className="controls-row">
          <div className="field">
            <label htmlFor="align-dataset-select">Human-Labeled Dataset</label>
            <select
              id="align-dataset-select"
              value={datasetFilename}
              onChange={(e) => setDatasetFilename(e.target.value)}
            >
              {(alignmentDatasets.length > 0
                ? alignmentDatasets
                : [
                    {
                      filename: "human_alignment_sample.yaml",
                      name: "support-judge-alignment-v1",
                      kind: "alignment" as const,
                      description: ""
                    }
                  ]
              ).map((d) => (
                <option key={d.filename} value={d.filename}>
                  {d.name} ({d.filename})
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label htmlFor="align-threshold-input">Pass Threshold (0.0 – 1.0)</label>
            <input
              id="align-threshold-input"
              type="number"
              min="0"
              max="1"
              step="0.05"
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
            />
          </div>

          <button
            type="button"
            className="btn btn--primary"
            onClick={handleRunAlignment}
            disabled={running}
          >
            {running ? "Benchmarking Judge..." : "Run Alignment Benchmark"}
          </button>
        </div>
        {error ? (
          <p className="error-banner" role="alert">
            {error}
          </p>
        ) : null}
      </section>

      {latest ? (
        <section className="card" aria-labelledby="align-metrics-heading">
          <h2 id="align-metrics-heading">
            Latest Judge Calibration: {latest.dataset_name} ({latest.judge_model})
          </h2>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Agreement Rate</div>
              <div className="kpi-value">{(latest.agreement_rate * 100).toFixed(1)}%</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Cohen&apos;s Kappa (κ)</div>
              <div className="kpi-value">{latest.cohens_kappa.toFixed(3)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">F1 Score</div>
              <div className="kpi-value">{latest.f1_score.toFixed(3)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Pearson r</div>
              <div className="kpi-value">{latest.pearson_r.toFixed(3)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">MAE</div>
              <div className="kpi-value">{latest.mean_absolute_error.toFixed(3)}</div>
            </div>
          </div>

          <h3>Confusion Matrix (Human vs. LLM Judge)</h3>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">True Positive (Both Pass)</div>
              <div className="kpi-value">{latest.confusion_matrix.tp}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">False Positive (Judge Lenient)</div>
              <div className="kpi-value">{latest.confusion_matrix.fp}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">True Negative (Both Fail)</div>
              <div className="kpi-value">{latest.confusion_matrix.tn}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">False Negative (Judge Harsh)</div>
              <div className="kpi-value">{latest.confusion_matrix.fn}</div>
            </div>
          </div>

          <h3>Disagreements ({latest.disagreements.length})</h3>
          {latest.disagreements.length === 0 ? (
            <p>Zero verdict disagreements between the LLM judge and human reviewers.</p>
          ) : (
            <ul>
              {latest.disagreements.map((d) => (
                <li key={d.case_id}>
                  <strong>{d.case_id}</strong> — Human:{" "}
                  {d.human_passed ? "PASS" : "FAIL"} ({d.human_score.toFixed(2)}) vs. Judge:{" "}
                  {d.judge_passed ? "PASS" : "FAIL"} ({d.judge_score.toFixed(2)}). Judge note:{" "}
                  {d.judge_reasoning}
                </li>
              ))}
            </ul>
          )}
        </section>
      ) : null}
    </div>
  );
}

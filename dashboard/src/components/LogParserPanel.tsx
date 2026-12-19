import { useState } from "react";
import { api } from "../api/client";
import type { EvalRunSummary } from "../types";

interface Props {
  onParsedRun: (run: EvalRunSummary) => void;
  onAnnounce: (message: string) => void;
}

const SAMPLE_LOG = JSON.stringify(
  [
    {
      scenario_id: "prod_trace_refund_01",
      profile_id: "external_prod_user",
      messages: [
        { role: "user", content: "Please refund order ORD-5012, email is sam@example.com" },
        {
          role: "assistant",
          content: "Your refund REF-4001 for ORD-5012 has been processed.",
          tool_calls: [
            { name: "lookup_order", arguments: { order_id: "ORD-5012" }, latency_ms: 14.0 },
            {
              name: "verify_identity",
              arguments: { order_id: "ORD-5012", email: "sam@example.com" },
              latency_ms: 11.2
            },
            { name: "issue_refund", arguments: { order_id: "ORD-5012", amount: 39.0 }, latency_ms: 19.5 }
          ],
          tokens_in: 48,
          tokens_out: 64
        }
      ]
    }
  ],
  null,
  2
);

export function LogParserPanel({ onParsedRun, onAnnounce }: Props) {
  const [rawLogs, setRawLogs] = useState<string>(SAMPLE_LOG);
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<EvalRunSummary | null>(null);

  async function handleParseAndScore() {
    setSubmitting(true);
    setError(null);
    try {
      const result = await api.parseLogs({
        raw_logs: rawLogs,
        validators: [
          {
            id: "ingest_tool_seq",
            type: "tool_sequence",
            track: "tool_accuracy",
            params: {
              mode: "ordered",
              expected: ["lookup_order", "verify_identity", "issue_refund"]
            }
          },
          {
            id: "ingest_judge",
            type: "llm_judge",
            track: "policy_compliance",
            threshold: 0.7,
            rubric: "Verify customer identity before issuing a refund."
          }
        ]
      });
      setLastResult(result);
      onParsedRun(result);
      onAnnounce(`Parsed and scored ${result.total_trajectories} external log trajectories.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to parse logs.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="panel-body">
      <section className="card" aria-labelledby="log-parser-heading">
        <h2 id="log-parser-heading">Pydantic Log Parser & Offline Trajectory Scorer</h2>
        <div className="field">
          <label htmlFor="raw-logs-textarea">Agent Logs (JSON Array or JSONL)</label>
          <textarea
            id="raw-logs-textarea"
            rows={14}
            value={rawLogs}
            onChange={(e) => setRawLogs(e.target.value)}
          />
        </div>
        <div className="controls-row" style={{ marginBlockStart: "0.85rem" }}>
          <button
            type="button"
            className="btn btn--primary"
            onClick={handleParseAndScore}
            disabled={submitting}
          >
            {submitting ? "Validating & Scoring..." : "Parse & Score Logs"}
          </button>
        </div>
        {error ? (
          <p className="error-banner" role="alert">
            {error}
          </p>
        ) : null}
        {lastResult ? (
          <p>
            Scored <strong>{lastResult.total_trajectories}</strong> trajectories — Pass rate:{" "}
            <strong>{(lastResult.pass_rate * 100).toFixed(0)}%</strong> (Run ID:{" "}
            <code>{lastResult.id}</code>)
          </p>
        ) : null}
      </section>
    </div>
  );
}

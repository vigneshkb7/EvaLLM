import { useEffect, useState, type KeyboardEvent } from "react";
import { api } from "./api/client";
import { AlignmentPanel } from "./components/AlignmentPanel";
import { EvalRunsPanel } from "./components/EvalRunsPanel";
import { LogParserPanel } from "./components/LogParserPanel";
import type { AlignmentReport, EvalRunSummary, HealthInfo, RecipeSummary } from "./types";

type TabId = "evals" | "alignment" | "logs";

const TABS: { id: TabId; label: string }[] = [
  { id: "evals", label: "Evaluation Runs" },
  { id: "alignment", label: "Human Alignment" },
  { id: "logs", label: "Pydantic Log Ingestion" }
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>("evals");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [recipes, setRecipes] = useState<RecipeSummary[]>([]);
  const [runs, setRuns] = useState<EvalRunSummary[]>([]);
  const [selectedRun, setSelectedRun] = useState<EvalRunSummary | null>(null);
  const [alignmentReports, setAlignmentReports] = useState<AlignmentReport[]>([]);
  const [announcement, setAnnouncement] = useState<string>("");

  useEffect(() => {
    void loadInitialData();
  }, []);

  async function loadInitialData() {
    try {
      const [h, r, evalRuns, alignRuns] = await Promise.all([
        api.getHealth(),
        api.listRecipes(),
        api.listEvalRuns(),
        api.listAlignmentRuns()
      ]);
      setHealth(h);
      setRecipes(r.recipes);
      setRuns(evalRuns);
      setAlignmentReports(alignRuns);
      if (evalRuns[0]) {
        const detail = await api.getEvalRun(evalRuns[0].id);
        setSelectedRun(detail);
      }
    } catch {
      // Backend may not be running yet during initial page boot
    }
  }

  async function handleSelectRun(runId: string) {
    const detail = await api.getEvalRun(runId);
    setSelectedRun(detail);
  }

  function handleTabKeyDown(event: KeyboardEvent<HTMLDivElement>) {
    const idx = TABS.findIndex((t) => t.id === activeTab);
    if (event.key === "ArrowRight") {
      event.preventDefault();
      setActiveTab(TABS[(idx + 1) % TABS.length].id);
    } else if (event.key === "ArrowLeft") {
      event.preventDefault();
      setActiveTab(TABS[(idx - 1 + TABS.length) % TABS.length].id);
    }
  }

  return (
    <div className="app-shell">
      <a href="#main-heading" className="skip-link">
        Skip to main content
      </a>

      <header className="site-header">
        <div>
          <h1 id="main-heading" tabIndex={-1} className="brand-title">
            EvaLLM
          </h1>
          <p className="brand-subtitle">
            Automated Agent Evaluation Engine · Parallel Simulation, Hybrid Validators & Judge Alignment
          </p>
        </div>

        <div className="health-pills" aria-label="Backend system status">
          <span className={`pill ${health?.status === "ok" ? "pill--ok" : ""}`}>
            API: {health?.status ?? "offline"}
          </span>
          <span className="pill">DB: {health?.database_backend ?? "—"}</span>
          <span className="pill">Judge: {health?.llm_provider ?? "—"}</span>
          <span className="pill">
            Langfuse: {health?.langfuse_enabled ? "active" : "standby"}
          </span>
        </div>
      </header>

      <div aria-live="polite" className="visually-hidden">
        {announcement}
      </div>

      <main>
        <div
          className="tablist"
          role="tablist"
          aria-label="EvaLLM views"
          onKeyDown={handleTabKeyDown}
        >
          {TABS.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              id={`tab-${tab.id}`}
              aria-selected={activeTab === tab.id}
              tabIndex={activeTab === tab.id ? 0 : -1}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-evals"
          hidden={activeTab !== "evals"}
          tabIndex={activeTab === "evals" ? 0 : undefined}
        >
          <EvalRunsPanel
            recipes={recipes}
            runs={runs}
            selectedRun={selectedRun}
            onRunCreated={(run) => {
              setRuns((prev) => [run, ...prev]);
              setSelectedRun(run);
            }}
            onSelectRun={handleSelectRun}
            onAnnounce={setAnnouncement}
          />
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-alignment"
          hidden={activeTab !== "alignment"}
          tabIndex={activeTab === "alignment" ? 0 : undefined}
        >
          <AlignmentPanel
            recipes={recipes}
            reports={alignmentReports}
            onReportCreated={(report) =>
              setAlignmentReports((prev) => [report, ...prev])
            }
            onAnnounce={setAnnouncement}
          />
        </div>

        <div
          role="tabpanel"
          aria-labelledby="tab-logs"
          hidden={activeTab !== "logs"}
          tabIndex={activeTab === "logs" ? 0 : undefined}
        >
          <LogParserPanel
            onParsedRun={(run) => {
              setRuns((prev) => [run, ...prev]);
              setSelectedRun(run);
            }}
            onAnnounce={setAnnouncement}
          />
        </div>
      </main>
    </div>
  );
}

export default App;

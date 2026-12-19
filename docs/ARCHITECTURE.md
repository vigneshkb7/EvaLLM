# EvaLLM System Architecture

This document illustrates the runtime architecture, data flow, and self-benchmarking alignment pipeline of **EvaLLM**.

## High-Level System Architecture

![EvaLLM Architecture Diagram](./evallm-architecture.jpg)

```mermaid
flowchart TB
    subgraph Client["Frontend (Vercel)"]
        UI["React + TypeScript Dashboard (dashboard/src/App.tsx)"]
    end

    subgraph Compute["Backend API & Worker (AWS ECS Fargate / AWS Lambda + Mangum)"]
        API["FastAPI Application (api/main.py & api/routes.py)"]
        Engine["EvaluationEngine (asyncio Semaphore Pool · core/evaluator.py)"]
        Sim["Multi-Turn UserSimulator & AgentAdapter (core/simulator.py)"]
        Parser["Pydantic Log Parser (parse_agent_logs · core/schemas.py)"]
        Align["Alignment Self-Benchmark (core/alignment.py)"]
    end

    subgraph Recipes["Configuration & Golden Datasets"]
        EvalYAML["Eval Recipes (recipes/sample_evals.yaml)"]
        AlignYAML["Human Alignment Dataset (recipes/human_alignment_sample.yaml)"]
    end

    subgraph Validators["Hybrid Validation Layer (core/validators/)"]
        Reg["ValidatorRegistry (base.py)"]
        Det["Deterministic Validators (tool_sequence, tool_args, forbidden_tools, output_regex, json_schema, budget)"]
        Judge["LLMJudgeValidator (Rubric Judge + Heuristic Mock)"]
    end

    subgraph External["Target Agents & LLM Providers"]
        Target["Target Agent (Demo / OpenAI-Compatible / HTTP Webhook)"]
        LLMAPI["Judge & Simulator LLM Endpoint (OpenAI-Compatible or Mock)"]
    end

    subgraph Storage["Persistence & Telemetry"]
        PG[("PostgreSQL / SQLite (db/models.py & db/repository.py)")]
        LF["Langfuse SDK Observer (core/observability.py)"]
    end

    UI -->|"REST JSON (/api/*)"| API
    API -->|"Trigger Eval"| Engine
    API -->|"Ingest Raw Logs"| Parser
    API -->|"Trigger Calibration"| Align
    API -->|"Query Runs & Trajectories"| PG

    EvalYAML --> Engine
    AlignYAML --> Align

    Engine -->|"Concurrent (Scenario x Trial)"| Sim
    Sim <-->|"Multi-Turn Messages & Tool Calls"| Target
    Sim -->|"Validated Trajectory"| Reg
    Parser -->|"Validated Trajectory"| Reg

    Reg --> Det
    Reg --> Judge
    Judge <-->|"Rubric Scoring"| LLMAPI
    Align -->|"Benchmark Judge Verdicts"| Judge

    Engine -->|"Weighted Score Tracks"| PG
    Engine -->|"Traces, Spans & Scores"| LF
    Align -->|"Kappa, F1 & Disagreements"| PG
```

---

## Execution & Self-Benchmarking Flows

```mermaid
sequenceDiagram
    autonumber
    actor User as Engineer / CI
    participant API as FastAPI (api/routes.py)
    participant Engine as EvaluationEngine
    participant Sim as UserSimulator + AgentAdapter
    participant Reg as ValidatorRegistry
    participant DB as PostgreSQL (EvalRepository)
    participant LF as LangfuseObserver

    rect rgb(22, 32, 60)
        Note over User,LF: Parallel Agent Evaluation Flow
        User->>API: POST /api/evals/run (recipe_filename)
        API->>Engine: run_recipe(EvaluationRecipe)
        par Concurrent Scenario x Trial Jobs
            Engine->>Sim: run_simulation(scenario, profile)
            Sim-->>Engine: Pydantic Trajectory + ToolCallRecords
            Engine->>Reg: validate(trajectory, validators)
            Reg-->>Engine: Deterministic + LLMJudge ValidatorResults
            Engine->>LF: record_trajectory(trace, spans, scores)
        end
        Engine->>DB: save_eval_run(EvalRunSummary)
        API-->>User: 201 Created (Pass Rate, Track Scores, Trajectories)
    end

    rect rgb(20, 45, 52)
        Note over User,DB: Judge Human-Alignment Calibration Flow
        User->>API: POST /api/alignment/run (human_alignment_sample.yaml)
        API->>Engine: run_alignment_benchmark(AlignmentDataset)
        Engine->>Reg: Score golden trajectories with LLMJudgeValidator
        Engine->>DB: save_alignment_report(kappa, F1, Pearson r, matrix)
        API-->>User: 201 Created (AlignmentReport & Disagreements)
    end
```

---

## Module Responsibility Matrix

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **API & Serverless** | [api/main.py](../api/main.py), [api/routes.py](../api/routes.py), [api/lambda_handler.py](../api/lambda_handler.py) | REST endpoints, CORS, lifespan DB init, AWS Lambda Mangum entrypoint |
| **Simulation & Parsing** | [core/schemas.py](../core/schemas.py), [core/simulator.py](../core/simulator.py) | Pydantic v2 trajectory models, external log parsing, synthetic user simulator, agent adapters |
| **Evaluation Engine** | [core/evaluator.py](../core/evaluator.py) | Async concurrency pool (`asyncio.Semaphore`), weighted score-track aggregation |
| **Validators** | [core/validators/deterministic.py](../core/validators/deterministic.py), [core/validators/llm_judge.py](../core/validators/llm_judge.py) | Tool-track, schema, regex, budget assertions, and structured LLM-as-a-Judge |
| **Alignment** | [core/alignment.py](../core/alignment.py) | Self-benchmarking against human datasets (Cohen's kappa, Precision/Recall/F1, Pearson r, MAE) |
| **Persistence & Telemetry** | [db/models.py](../db/models.py), [db/repository.py](../db/repository.py), [core/observability.py](../core/observability.py) | Async PostgreSQL/SQLite trajectory histories and Langfuse trace/score reporting |
| **Dashboard** | [dashboard/src/App.tsx](../dashboard/src/App.tsx) | React + TypeScript UI for run tracking, tool-track timelines, alignment, and log ingestion |

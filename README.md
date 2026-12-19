# EvaLLM — Automated Agent Evaluation Engine

**EvaLLM** is an automated evaluation framework for AI agents. It replaces ad-hoc manual prompt checking with parallel multi-turn simulation loops, deterministic tool-execution assertions, rubric-based LLM-as-a-Judge scoring, PostgreSQL trajectory persistence, Langfuse observability, and human-alignment self-benchmarking.

See [PLAN.md](./PLAN.md) for the engineering blueprint and [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for detailed sequence flows and module mappings.

## Architecture

![EvaLLM Architecture Diagram](./docs/evallm-architecture.jpg)

```mermaid
flowchart TB
    UI["React + TypeScript Dashboard (Vercel · dashboard/)"] -->|"REST JSON (/api/*)"| API["FastAPI Backend (AWS ECS / Lambda · api/routes.py)"]

    API --> Engine["EvaluationEngine (Async Semaphore Pool · core/evaluator.py)"]
    API --> Parser["Pydantic Log Parser (parse_agent_logs · core/schemas.py)"]
    API --> Align["Alignment Self-Benchmark (core/alignment.py)"]

    Recipes["YAML Recipes & Human Datasets (recipes/)"] --> Engine
    Recipes --> Align

    Engine --> Sim["UserSimulator & AgentAdapter (core/simulator.py)"]
    Sim <-->|"Multi-Turn + Tool Calls"| Target["Target Agent (Demo / OpenAI-Compatible / Webhook)"]

    Sim --> Reg["ValidatorRegistry (core/validators/)"]
    Parser --> Reg

    Reg --> Det["Deterministic Validators (tool_sequence, tool_args, forbidden_tools, output_regex, json_schema, budget)"]
    Reg --> Judge["LLMJudgeValidator (Rubric Judge + Mock Fallback)"]
    Align -->|"Cohen's kappa, F1, Pearson r"| Judge

    Engine --> DB[("PostgreSQL / SQLite (db/models.py & db/repository.py)")]
    Engine --> LF["Langfuse SDK Observer (core/observability.py)"]
    Align --> DB
    API -->|"Run & Trajectory Queries"| DB
```

## Features
- **Parallel Simulation Engine (`core/evaluator.py`, `core/simulator.py`)**: Concurrently runs synthetic user profiles against target agents with configurable concurrency and multi-trial support.
- **Pydantic Log Parsing (`core/schemas.py`)**: Strongly-typed schema validation for multi-turn agent trajectories, tool calls, token metrics, and external JSON log ingestion.
- **Hybrid Validators (`core/validators/`)**:
  - *Deterministic*: Tool sequence (exact / in-order / subset), tool argument assertions, forbidden-tool guards, output regex/JSON checks, latency/turn/token budgets.
  - *LLM-as-a-Judge*: Rubric-based scoring with structured `reasoning` and `criteria_scores` (supports OpenAI-compatible endpoints and offline deterministic rubric mode).
- **PostgreSQL Trajectory Storage (`db/`)**: Persists full evaluation runs, step-by-step tool calls, and validator results via SQLAlchemy 2.0 async (`postgresql+asyncpg`, with `sqlite+aiosqlite` fallback for local dev).
- **Langfuse SDK Integration (`core/observability.py`)**: Emits traces, turn spans, and per-validator evaluation scores when configured.
- **Human Alignment Benchmarking (`core/alignment.py`)**: Self-benchmarks the LLM judge against labeled human alignment datasets using Cohen's $\kappa$, Precision/Recall/F1, Pearson correlation, and disagreement analysis.
- **Visual Tracking Dashboard (`dashboard/`)**: React + TypeScript interface for run analytics, tool-track inspection, and alignment calibration.

## Quickstart

### 1. Backend Setup
```bash
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
uvicorn api.main:app --reload --port 8000
```

### 2. Frontend Dashboard
```bash
cd dashboard
npm install
npm run dev
```

### 3. Run Tests
```bash
pytest -v
```

## Deployment
- **Frontend**: Deploy `dashboard/` to **Vercel** using `dashboard/vercel.json`.
- **Backend / Workers**: Deploy `deploy/Dockerfile.worker` to **AWS ECS Fargate** (`deploy/ecs-task-def.json`) or run serverless via **AWS Lambda** (`api.lambda_handler.handler`).

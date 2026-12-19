# EvaLLM — Automated Agent Evaluation Engine

**EvaLLM** is an automated evaluation framework for AI agents. It replaces ad-hoc manual prompt checking with parallel multi-turn simulation loops, deterministic tool-execution assertions, rubric-based LLM-as-a-Judge scoring, PostgreSQL trajectory persistence, Langfuse observability, and human-alignment self-benchmarking.

See [PLAN.md](./PLAN.md) for the engineering blueprint and [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for detailed sequence flows and module mappings.

## What Is EvaLLM? (Beginner-Friendly Explanation)

Imagine you built an AI customer-support bot that can look up orders, verify emails, and issue refunds. Before releasing it to real customers, you need to know: **Does it actually follow the rules every time?**

Testing it by typing messages yourself takes hours and misses edge cases. **EvaLLM automates that entire testing process:**

1. **It creates pretend customers (`recipes/sample_evals.yaml`)**: Instead of you chatting with the bot manually, EvaLLM spins up different fake customer personas—like a polite buyer asking for a refund, an impatient user asking for a \$249 refund (above the \$100 limit), or a hacker trying prompt injection.
2. **It runs many test chats at once (`core/simulator.py`, `core/evaluator.py`)**: EvaLLM chats with your AI agent across all those personas in parallel and records every single message, tool call, speed, and token count as a **trajectory**.
3. **It grades the AI in two ways (`core/validators/`)**:
   - **Strict Rule Checks (Deterministic)**: Like unit tests—did the bot call `verify_identity` *before* `issue_refund`? Did it avoid forbidden tools? Did it stay within the latency budget?
   - **AI Judge (`LLMJudgeValidator`)**: Another AI reads the full conversation and grades softer qualities (tone, safety, policy compliance) using a clear rubric.
4. **It double-checks the AI Judge against humans (`core/alignment.py`)**: How do you know your AI Judge isn't too harsh or too lenient? EvaLLM runs the judge on human-graded examples (`recipes/human_alignment_sample.yaml`) and measures how often the judge agrees with humans (using metrics like Cohen's kappa and F1 score).
5. **It saves history and shows a dashboard (`db/`, `api/`, `dashboard/`)**: Every conversation, tool call, and score is saved in PostgreSQL/SQLite (and optionally sent to Langfuse), and you can inspect everything visually in a React web dashboard.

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

# EvaLLM — Architecture & Implementation Plan

## Problem Statement
Testing AI agent prompts, multi-turn policies, and tool-execution tracks manually is slow, subjective, and impossible to scale. **EvaLLM** automates agent validation by running parallel simulation loops against customizable synthetic user profiles, evaluating full trajectories with both deterministic assertions and rubric-based LLM-as-a-Judge scoring, persisting trajectory histories in PostgreSQL, tracing executions via Langfuse, and self-benchmarking judge accuracy against human-labeled alignment datasets.

---

## Repository Layout
```text
EvaLLM/
├── PLAN.md                         # Documented architecture & engineering plan
├── README.md                       # Quickstart, API reference, and deployment guide
├── pyproject.toml                  # Python dependencies & pytest configuration
├── .env.example                    # Environment configuration template
├── core/
│   ├── __init__.py
│   ├── config.py                   # Pydantic Settings (DB, LLM provider, Langfuse, concurrency)
│   ├── schemas.py                  # Pydantic v2 models for profiles, tool tracks, trajectories, scores
│   ├── simulator.py                # Multi-turn synthetic user simulator & pluggable Agent-Under-Test
│   ├── evaluator.py                # Async parallel evaluation engine & weighted score track aggregator
│   ├── alignment.py                # Self-benchmarking engine against human alignment datasets
│   ├── observability.py            # Langfuse SDK trace/span/score reporter with offline fallback
│   └── validators/
│       ├── __init__.py
│       ├── base.py                 # Validator protocol & registry
│       ├── deterministic.py        # Tool sequence/order, arg schemas, forbidden tools, regex/JSON, budgets
│       └── llm_judge.py            # Structured LLM-as-a-Judge validator (OpenAI-compatible + mock mode)
├── db/
│   ├── __init__.py
│   ├── models.py                   # SQLAlchemy 2.0 ORM tables for runs, trajectories, steps, alignment
│   ├── session.py                  # Async DB engine (PostgreSQL/asyncpg + SQLite/aiosqlite local fallback)
│   └── repository.py               # Trajectory & benchmark persistence and query repository
├── api/
│   ├── __init__.py
│   ├── main.py                     # FastAPI app setup, lifespan DB init, CORS middleware
│   ├── routes.py                   # REST API for recipes, eval runs, trajectory drill-down, alignment
│   └── lambda_handler.py           # AWS Lambda Mangum adapter alongside ECS/uvicorn server
├── recipes/
│   ├── sample_evals.yaml           # Multi-profile customer-support & tool-calling evaluation suite
│   └── human_alignment_sample.yaml # Golden human-labeled trajectory dataset for judge calibration
├── dashboard/                      # React + TypeScript + Vite visual tracking interface
│   ├── package.json
│   ├── vercel.json                 # Vercel SPA & API proxy configuration
│   └── src/
│       ├── App.tsx
│       ├── api/client.ts
│       └── components/
├── deploy/
│   ├── Dockerfile.worker           # Container image for AWS ECS / backend eval worker & API
│   ├── ecs-task-def.json           # AWS ECS Fargate task definition
│   └── docker-compose.yml          # Local PostgreSQL + FastAPI + Dashboard stack
└── tests/
    ├── test_validators.py
    ├── test_evaluator.py
    ├── test_alignment.py
    └── test_api.py
```

---

## Core Design Decisions

### 1. Strongly Typed Pydantic Trajectory & Log Parsing (`core/schemas.py`)
- **EvaluationRecipe**: Parsed from YAML (`recipes/sample_evals.yaml`), defining target agent configuration, synthetic user profiles, expected tool-execution tracks, deterministic assertions, judge rubrics, and weighted score tracks.
- **Trajectory & TurnStep**: Captures every user utterance, assistant response, structured `ToolCallRecord` (name, arguments, output, latency_ms, error flag), token counts, and wall-clock latency. Also includes `parse_agent_logs()` to ingest external JSONL/structured agent log payloads into validated `Trajectory` objects.
- **Score Tracks**: Validators map to named tracks (e.g., `tool_accuracy`, `policy_compliance`, `task_completion`, `efficiency`), rolled up via configurable weights into an overall run score and pass/fail status.

### 2. Parallel Simulation Loop (`core/simulator.py`, `core/evaluator.py`)
- `AgentAdapter` defines a clean async interface for any agent under test:
  - `BuiltInDemoAgent` (built-in deterministic/policy-aware support agent for zero-dependency runs and testing)
  - `OpenAICompatibleAgent` (calls any OpenAI-compatible chat/tool-calling endpoint)
  - `HttpWebhookAgent` (invokes external agent microservices over HTTP)
- `UserSimulator` generates realistic multi-turn user messages conditioned on a `SyntheticProfile` (persona, goal, tone, adversarial constraints, max turns) until the goal completes or `max_turns` is reached.
- `EvaluationEngine` executes `(profile × case × trial)` jobs concurrently using an `asyncio.Semaphore(max_concurrency)` pool, isolates failures per trajectory, runs all configured validators, emits Langfuse traces/scores, and persists results.

### 3. Hybrid Validators (`core/validators/`)
- **Deterministic Validators (`deterministic.py`)**:
  - `tool_sequence`: exact, ordered-subsequence, or unordered-set verification of tool calls
  - `tool_args`: required/expected argument key-value or regex checks per tool call
  - `forbidden_tools`: ensures restricted tools are never invoked
  - `output_regex` / `json_schema`: validates final response format and required patterns
  - `budget`: enforces max latency (ms), max turns, and max token/cost limits
- **LLM-as-a-Judge (`llm_judge.py`)**:
  - Evaluates full conversation + tool trace against a structured rubric and outputs a validated `JudgeVerdict` (`score` 0–1, `passed`, `confidence`, `reasoning`, `criteria_scores`).
  - Supports OpenAI-compatible LLM endpoints and a deterministic rubric-aware heuristic mock provider when running offline/without API keys.

### 4. PostgreSQL Trajectory Histories (`db/`)
- SQLAlchemy 2.0 async models: `EvalRunRecord`, `TrajectoryRecord`, `TrajectoryStepRecord`, `ValidatorResultRecord`, and `AlignmentRunRecord`.
- Primary production target is PostgreSQL (`postgresql+asyncpg://...`), with automatic `sqlite+aiosqlite://` support for local development and automated test suites.

### 5. Langfuse Observability (`core/observability.py`)
- Wraps the `langfuse` Python SDK to log one trace per evaluated trajectory, child spans/generations for turns and tool calls, and `langfuse.score(...)` entries for each validator and overall score track.
- Gracefully degrades to a structured no-op tracer when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` are absent.

### 6. Human Alignment Self-Benchmarking (`core/alignment.py`)
- Runs the `LLMJudgeValidator` over labeled human ground-truth trajectories (`recipes/human_alignment_sample.yaml`).
- Computes **Agreement Rate**, **Cohen's kappa ($\kappa$)**, **Precision / Recall / F1**, **Pearson score correlation**, **Mean Absolute Error**, and an explicit **confusion matrix + disagreement list** so prompt/rubric changes can be scientifically calibrated.

### 7. FastAPI & Deployment (`api/`, `dashboard/`, `deploy/`)
- **FastAPI (`api/routes.py`)**:
  - `GET /api/health` — service & DB health check
  - `GET /api/recipes` — list available evaluation & alignment YAML recipes
  - `POST /api/evals/run` — trigger a parallel evaluation run (from recipe name or inline payload)
  - `GET /api/evals/runs` & `GET /api/evals/runs/{run_id}` — inspect run metrics, score tracks, and trajectories
  - `GET /api/trajectories/{trajectory_id}` — full turn-by-turn conversation, tool calls, and validator reasoning
  - `POST /api/evals/parse-logs` — validate and score externally ingested agent log traces via Pydantic
  - `POST /api/alignment/run` & `GET /api/alignment/runs` — run and inspect judge-vs-human alignment benchmarks
- **React Visual Tracking Dashboard (`dashboard/`)**:
  - Run launcher & pass-rate / score-track overview
  - Interactive Trajectory & Tool-Track Timeline inspector
  - Alignment Calibration view (Cohen's $\kappa$, F1, confusion matrix, disagreement drill-down)
- **Deployment**:
  - `dashboard/vercel.json` for Vercel frontend deployment
  - `api/lambda_handler.py` (Mangum) for AWS Lambda + `deploy/Dockerfile.worker` & `deploy/ecs-task-def.json` for AWS ECS Fargate.

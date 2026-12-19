"""Integration tests for FastAPI endpoints and SQLAlchemy persistence."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.config import get_settings
from db.session import configure_database


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "test_evallm.db"
    recipes_dir = Path(__file__).resolve().parent.parent / "recipes"
    monkeypatch.setenv("EVALLM_DATABASE_URL", f"sqlite+aiosqlite:///{db_path}")
    monkeypatch.setenv("EVALLM_LLM_PROVIDER", "mock")
    monkeypatch.setenv("EVALLM_RECIPES_DIR", str(recipes_dir))
    get_settings.cache_clear()
    configure_database(f"sqlite+aiosqlite:///{db_path}")

    app = create_app()
    with TestClient(app) as test_client:
        yield test_client

    get_settings.cache_clear()


def test_api_end_to_end_eval_and_alignment(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    recipes = client.get("/api/recipes")
    assert recipes.status_code == 200
    filenames = [r["filename"] for r in recipes.json()["recipes"]]
    assert "sample_evals.yaml" in filenames
    assert "human_alignment_sample.yaml" in filenames

    run_resp = client.post("/api/evals/run", json={"recipe_filename": "sample_evals.yaml"})
    assert run_resp.status_code == 201
    run_data = run_resp.json()
    assert run_data["total_trajectories"] == 6
    assert run_data["pass_rate"] == 1.0

    run_id = run_data["id"]
    traj_id = run_data["trajectories"][0]["id"]

    runs_list = client.get("/api/evals/runs")
    assert runs_list.status_code == 200
    assert any(item["id"] == run_id for item in runs_list.json())

    traj_detail = client.get(f"/api/trajectories/{traj_id}")
    assert traj_detail.status_code == 200
    assert len(traj_detail.json()["steps"]) >= 2

    align_resp = client.post(
        "/api/alignment/run",
        json={"dataset_filename": "human_alignment_sample.yaml", "threshold": 0.7},
    )
    assert align_resp.status_code == 201
    align_data = align_resp.json()
    assert align_data["total_cases"] == 8
    assert align_data["cohens_kappa"] >= 0.75

    parse_resp = client.post(
        "/api/evals/parse-logs",
        json={
            "raw_logs": [
                {
                    "scenario_id": "log_1",
                    "messages": [
                        {"role": "user", "content": "Track ORD-3099"},
                        {
                            "role": "assistant",
                            "content": "Order ORD-3099 is in_transit.",
                            "tool_calls": [{"name": "lookup_order", "arguments": {"order_id": "ORD-3099"}}],
                        },
                    ],
                }
            ],
            "validators": [
                {
                    "id": "check_lookup",
                    "type": "tool_sequence",
                    "track": "tool_accuracy",
                    "params": {"mode": "exact", "expected": ["lookup_order"]},
                }
            ],
        },
    )
    assert parse_resp.status_code == 200
    assert parse_resp.json()["passed_trajectories"] == 1

from fastapi.testclient import TestClient

from app.db.base import Base
from app.main import app


def test_discovery_routes_are_registered():
    route_paths = {route.path for route in app.routes}

    assert "/health" in route_paths
    assert "/ready" in route_paths
    assert "/api/v1/discovery-runs" in route_paths
    assert "/api/v1/discovery-runs/{discovery_run_id}" in route_paths
    assert "/api/v1/papers" in route_paths


def test_discovery_endpoints_are_scaffold_only():
    client = TestClient(app)

    create_response = client.post(
        "/api/v1/discovery-runs",
        json={"research_question": "What methods reduce hallucination in literature synthesis?"},
    )
    assert create_response.status_code == 501

    get_run_response = client.get("/api/v1/discovery-runs/DR-001")
    assert get_run_response.status_code == 501

    get_paper_response = client.get("/api/v1/papers", params={"doi": "10.1234/example"})
    assert get_paper_response.status_code == 501


def test_layer1_tables_are_registered_on_metadata():
    expected_tables = {
        "discovery_runs",
        "discovery_queries",
        "papers",
        "paper_authors",
        "paper_retrievals",
        "discovery_papers",
    }

    assert expected_tables.issubset(Base.metadata.tables.keys())

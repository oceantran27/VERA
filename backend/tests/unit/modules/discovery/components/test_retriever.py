from fastapi.testclient import TestClient

from app.main import app


def test_discovery_routes_are_registered():
    route_paths = {route.path for route in app.routes}

    assert "/health" in route_paths
    assert "/ready" in route_paths
    assert "/api/v1/discovery-runs" in route_paths
    assert "/api/v1/discovery-runs/{discovery_run_id}" in route_paths
    assert "/api/v1/papers" in route_paths


def test_discovery_run_endpoint_returns_structured_response(capsys):
    client = TestClient(app)

    create_response = client.post(
        "/api/v1/discovery-runs",
        json={
            "research_question": "   What methods reduce hallucination in scientific literature synthesis?   "
        },
    )
    assert create_response.status_code == 201

    payload = create_response.json()
    assert payload["status"] == "COMPLETED"
    assert payload["research_question"] == "What methods reduce hallucination in scientific literature synthesis?"
    assert payload["discovery_run_id"].startswith("DR-")
    assert payload["total_papers"] >= 1
    assert len(payload["queries"]) == 1
    assert len(payload["papers"]) >= 1
    assert payload["queries"][0]["query_id"] == "Q1"
    assert (
        payload["queries"][0]["query_text"]
        == "What methods reduce hallucination in scientific literature synthesis?"
    )

    captured = capsys.readouterr().out
    assert "[discovery] request received" in captured
    assert "[discovery] validation passed" in captured
    assert "[discovery] generated queries" in captured
    assert "[discovery] retrieval stage start" in captured
    assert "[discovery] retrieval stage end" in captured
    assert "[discovery] consolidation stage start" in captured
    assert "[discovery] consolidation stage end" in captured
    assert "[discovery] ranking stage start" in captured
    assert "[discovery] ranking stage end" in captured
    assert "[discovery] final response payload" in captured


def test_long_question_is_not_split_into_subqueries():
    client = TestClient(app)

    response = client.post(
        "/api/v1/discovery-runs",
        json={
            "research_question": (
                "What methods reduce hallucination in scientific literature synthesis "
                "when combining retrieval augmentation with evidence-grounded generation "
                "for long-form scientific summarization pipelines?"
            )
        },
    )

    assert response.status_code == 201
    payload = response.json()
    assert len(payload["queries"]) == 1
    assert payload["queries"][0]["query_id"] == "Q1"
    assert payload["queries"][0]["query_text"] == payload["research_question"]


def test_discovery_run_endpoint_rejects_empty_question():
    client = TestClient(app)

    response = client.post(
        "/api/v1/discovery-runs",
        json={"research_question": "   "},
    )

    assert response.status_code == 400
    assert "research_question must contain at least one non-whitespace character" in response.json()[
        "detail"
    ]


def test_existing_discovery_routes_remain_unimplemented():
    client = TestClient(app)

    get_run_response = client.get("/api/v1/discovery-runs/DR-001")
    assert get_run_response.status_code == 501

    get_paper_response = client.get("/api/v1/papers", params={"doi": "10.1234/example"})
    assert get_paper_response.status_code == 501

"""
Integration and E2E tests for Layer 3 Verification REST API Router (POST /api/v1/verification/runs).
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.verification.router import get_verification_service
from app.modules.verification.service import VerificationService


def test_verification_routes_are_registered():
    """Verify Layer 3 API route /api/v1/verification/runs is registered in FastAPI app."""
    route_paths = {route.path for route in app.routes}
    assert "/api/v1/verification/runs" in route_paths


def test_verification_run_endpoint_returns_structured_response():
    """Verify POST /api/v1/verification/runs executes verification pipeline and returns 200 OK."""
    client = TestClient(app)

    request_payload = {
        "process_id": "proc_e2e_001",
        "narrative_text": "AlphaFold predicts 3D protein structures with high accuracy [P1]. ESM-2 predicts variant effects across benchmarks [P2].",
        "paper_ref_map": {
            "P1": "10.1038/s41586-021-03819-2",
            "P2": "10.1101/2022.07.20.500902"
        },
        "doi_paper_map": {
            "10.1038/s41586-021-03819-2": {
                "paper_id": "P1",
                "doi": "10.1038/s41586-021-03819-2",
                "title": "Highly accurate protein structure prediction with AlphaFold",
                "abstract": "AlphaFold predicts 3D protein structures with high accuracy on CASP14 targets.",
                "published_date": "2021-07-15",
                "citation_count": 5000
            },
            "10.1101/2022.07.20.500902": {
                "paper_id": "P2",
                "doi": "10.1101/2022.07.20.500902",
                "title": "Evolutionary Scale Modeling for Protein Variant Prediction",
                "abstract": "ESM-2 predicts protein variant effects across 41 benchmark datasets.",
                "published_date": "2022-07-20",
                "citation_count": 1200
            }
        }
    }

    response = client.post("/api/v1/verification/runs", json=request_payload)

    assert response.status_code == 200
    data = response.json()

    assert data["process_id"] == "proc_e2e_001"
    assert len(data["claims"]) >= 1
    assert data["claims"][0]["process_id"] == "proc_e2e_001"
    assert data["claims"][0]["label"] in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"]
    assert "explanation" in data["claims"][0]
    assert data["status"] in ["COMPLETED", "COMPLETED_WITH_WARNINGS"]


def test_verification_run_endpoint_handles_unmapped_citations():
    """Verify unmapped citations populate integrity_warnings without failing the pipeline."""
    client = TestClient(app)

    request_payload = {
        "process_id": "proc_warn_001",
        "narrative_text": "Known fact [P1], but unmapped citation [P99].",
        "paper_ref_map": {
            "P1": "10.1038/s41586-021-03819-2"
        },
        "doi_paper_map": {
            "10.1038/s41586-021-03819-2": {
                "paper_id": "P1",
                "doi": "10.1038/s41586-021-03819-2",
                "title": "AlphaFold paper",
                "abstract": "Known fact paper abstract.",
                "published_date": "2021-07-15",
                "citation_count": 100
            }
        }
    }

    response = client.post("/api/v1/verification/runs", json=request_payload)

    assert response.status_code == 200
    data = response.json()

    assert len(data["integrity_warnings"]) >= 1
    assert data["integrity_warnings"][0]["label"] == "INVALID_CITATION"
    assert data["integrity_warnings"][0]["p_id"] == "P99"
    assert data["integrity_warnings"][0]["reason"] == "id_not_found"

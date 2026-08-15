"""
Unit and integration tests for Layer 3 Verification Phase Isolation Testing Endpoints.
"""
from fastapi.testclient import TestClient
from app.main import app


def test_phase_step0_bibliographic_endpoint():
    """Verify POST /api/v1/verification/test/step0-bibliographic returns valid sentences and warnings."""
    client = TestClient(app)

    payload = {
        "process_id": "proc_test_0",
        "narrative_text": "Valid citation [P1], but unmapped citation [P99].",
        "paper_ref_map": {"P1": "10.1038/s41586-021-03819-2"}
    }

    response = client.post("/api/v1/verification/test/step0-bibliographic", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "valid_sentences" in data
    assert "integrity_warnings" in data
    assert len(data["integrity_warnings"]) >= 1
    assert data["integrity_warnings"][0]["p_id"] == "P99"
    assert data["integrity_warnings"][0]["label"] == "INVALID_CITATION"


def test_phase_step1_decontextualize_endpoint():
    """Verify POST /api/v1/verification/test/step1-decontextualize decomposes narrative text into atomic claims."""
    client = TestClient(app)

    payload = {
        "process_id": "proc_test_1",
        "narrative_text": "AlphaFold predicts 3D protein structures with 92.4% accuracy on CASP14 targets [P1].",
        "paper_ref_map": {"P1": "10.1038/s41586-021-03819-2"}
    }

    response = client.post("/api/v1/verification/test/step1-decontextualize", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "atomic_claims" in data
    assert len(data["atomic_claims"]) >= 1
    assert "AlphaFold" in data["atomic_claims"][0]["text"]


def test_phase_step2_retrieve_evidence_endpoint():
    """Verify POST /api/v1/verification/test/step2-retrieve-evidence ranks sentence passages."""
    client = TestClient(app)

    payload = {
        "process_id": "proc_test_2",
        "claim": {
            "claim_id": "c1",
            "process_id": "proc_test_2",
            "text": "AlphaFold predicts 3D protein structures with high accuracy.",
            "p_ids": ["P1"]
        },
        "paper_ref_map": {"P1": "10.1038/s41586-021-03819-2"},
        "doi_paper_map": {
            "10.1038/s41586-021-03819-2": {
                "paper_id": "P1",
                "doi": "10.1038/s41586-021-03819-2",
                "title": "AlphaFold Paper",
                "abstract": "AlphaFold predicts 3D protein structures with high accuracy on CASP14 targets."
            }
        }
    }

    response = client.post("/api/v1/verification/test/step2-retrieve-evidence", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "passages" in data
    assert len(data["passages"]) >= 1
    assert data["passages"][0]["paper_id"] == "P1"


def test_phase_step3_entailment_judge_endpoint():
    """Verify POST /api/v1/verification/test/step3-entailment-judge returns entailment verdict."""
    client = TestClient(app)

    payload = {
        "claim": {
            "claim_id": "c1",
            "process_id": "proc_test_3",
            "text": "AlphaFold predicts 3D protein structure.",
            "p_ids": ["P1"]
        },
        "passages": [
            {
                "sentence_id": 0,
                "text": "AlphaFold predicts 3D protein structure with high accuracy.",
                "paper_doi": "10.1038/s41586-021-03819-2",
                "paper_id": "P1",
                "similarity_score": 0.88
            }
        ]
    }

    response = client.post("/api/v1/verification/test/step3-entailment-judge", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "entailment" in data
    assert data["entailment"]["label"] in ["SUPPORTED", "PARTIALLY_SUPPORTED", "UNSUPPORTED", "CONFLICTING"]


def test_phase_step4_conflict_detector_endpoint():
    """Verify POST /api/v1/verification/test/step4-conflict-detector returns None for 1 paper."""
    client = TestClient(app)

    payload = {
        "claim": {
            "claim_id": "c1",
            "process_id": "proc_test_4",
            "text": "AlphaFold predicts 3D protein structure.",
            "p_ids": ["P1"]
        },
        "passages": [
            {
                "sentence_id": 0,
                "text": "AlphaFold predicts 3D protein structure with high accuracy.",
                "paper_doi": "10.1038/s41586-021-03819-2",
                "paper_id": "P1",
                "similarity_score": 0.88
            }
        ]
    }

    response = client.post("/api/v1/verification/test/step4-conflict-detector", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert data["conflict_flag"] is None


def test_phase_step5_explanation_builder_endpoint():
    """Verify POST /api/v1/verification/test/step5-explanation-builder builds VerificationClaimView."""
    client = TestClient(app)

    payload = {
        "claim": {
            "claim_id": "c1",
            "process_id": "proc_test_5",
            "text": "AlphaFold predicts 3D protein structure.",
            "p_ids": ["P1"]
        },
        "entailment": {
            "claim_id": "c1",
            "label": "SUPPORTED",
            "confidence": 0.95,
            "judge_path": "nli_gate"
        },
        "passages": [
            {
                "sentence_id": 0,
                "text": "AlphaFold predicts 3D protein structure with high accuracy.",
                "paper_doi": "10.1038/s41586-021-03819-2",
                "paper_id": "P1",
                "similarity_score": 0.88
            }
        ]
    }

    response = client.post("/api/v1/verification/test/step5-explanation-builder", json=payload)
    assert response.status_code == 200
    data = response.json()

    assert "claim_view" in data
    assert data["claim_view"]["claim_id"] == "c1"
    assert data["claim_view"]["label"] == "SUPPORTED"
    assert "explanation" in data["claim_view"]

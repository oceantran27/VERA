"""
Unit tests for Synthesis Phase-Isolation Test Endpoints (/api/v1/synthesis/test/*).
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_phase_a_cluster_endpoint():
    payload = {
        "papers": [
            {
                "paper_doi": "10.1234/p1",
                "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                "abstract": "We present LoRA for efficient fine-tuning.",
                "public_paper_ref": "P1"
            },
            {
                "paper_doi": "10.1234/p2",
                "title": "QLoRA: Efficient Finetuning of Quantized LLMs",
                "abstract": "We present QLoRA for quantized fine-tuning.",
                "public_paper_ref": "P2"
            }
        ]
    }
    response = client.post("/api/v1/synthesis/test/phase-a-cluster", json=payload)
    assert response.status_code == 200
    clusters = response.json()
    assert isinstance(clusters, list)
    assert len(clusters) > 0


def test_phase_c_table_endpoint():
    payload = {
        "extractions": [
            {
                "paper_doi": "10.1234/p1",
                "public_paper_ref": "P1",
                "method": "LoRA",
                "dataset": "GLUE",
                "metric": "Accuracy",
                "results": [
                    {
                        "metric_name": "Accuracy",
                        "value": "88.5%",
                        "dataset": "GLUE",
                        "condition": None,
                        "sentence_id": 0
                    }
                ]
            }
        ],
        "clusters": [
            {
                "cluster_label": "Parameter Efficient Tuning",
                "cluster_order": 1,
                "members": [{"paper_doi": "10.1234/p1", "public_paper_ref": "P1"}]
            }
        ]
    }
    response = client.post("/api/v1/synthesis/test/phase-c-table", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "clusters" in data
    assert len(data["clusters"]) == 1


def test_phase_d_relink_endpoint():
    payload = {
        "clusters": [
            {
                "cluster_label": "Parameter Efficient Tuning",
                "cluster_order": 1,
                "members": [{"paper_doi": "10.1234/p1", "public_paper_ref": "P1"}]
            }
        ],
        "comparison_table": {
            "clusters": [
                {
                    "cluster_label": "Parameter Efficient Tuning",
                    "sub_groups": []
                }
            ]
        }
    }
    response = client.post("/api/v1/synthesis/test/phase-d-relink", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "section_papers" in data
    assert "Parameter Efficient Tuning" in data["section_papers"]

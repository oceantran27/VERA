from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.models import ClaimPair, ClaimRelationEnum
from app.services.rq2_claim_classifier import RQ2ClaimClassifier

pytestmark = pytest.mark.anyio


def _fake_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])


def _pair() -> ClaimPair:
    return ClaimPair(claim_a="A", claim_b="B", paper_a_id="p1", paper_b_id="p2", concept="X")


async def test_high_confidence_does_not_escalate() -> None:
    classifier = RQ2ClaimClassifier()
    mock_call = AsyncMock(
        return_value=_fake_response({"predicted_label": "SUPPORTS", "confidence": 0.95, "reasoning": "r"})
    )

    with patch("app.services.rq2_claim_classifier.litellm.acompletion", mock_call):
        prediction = await classifier.classify(_pair())

    assert prediction.predicted_label == ClaimRelationEnum.SUPPORTS
    assert mock_call.call_count == 1


async def test_low_confidence_escalates_to_self_consistency_majority_vote() -> None:
    classifier = RQ2ClaimClassifier()
    responses = [
        _fake_response({"predicted_label": "EXTENDS", "confidence": 0.4, "reasoning": "r0"}),
        _fake_response({"predicted_label": "EXTENDS", "confidence": 0.6, "reasoning": "r1"}),
        _fake_response({"predicted_label": "CONTRADICTS", "confidence": 0.5, "reasoning": "r2"}),
    ]
    mock_call = AsyncMock(side_effect=responses)

    with patch("app.services.rq2_claim_classifier.litellm.acompletion", mock_call):
        prediction = await classifier.classify(_pair())

    assert prediction.predicted_label == ClaimRelationEnum.EXTENDS
    assert mock_call.call_count == 3
    assert "Self-consistency majority" in prediction.reasoning


async def test_model_string_gets_gemini_prefix() -> None:
    classifier = RQ2ClaimClassifier(model="gemini-2.5-flash")
    assert classifier.model == "gemini/gemini-2.5-flash"

    already_prefixed = RQ2ClaimClassifier(model="gemini/gemini-2.5-flash")
    assert already_prefixed.model == "gemini/gemini-2.5-flash"

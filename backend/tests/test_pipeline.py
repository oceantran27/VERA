"""
Integration tests for VERA end-to-end pipeline.
"""

import asyncio

from vera.pipeline import PipelineService


def test_pipeline_service_e2e(mock_llm, mock_embeddings, tmp_path):
    pipeline = PipelineService(llm_client=mock_llm, embedding_client=mock_embeddings)

    out_file = tmp_path / "report.json"
    result = asyncio.run(
        pipeline.run(
            query="Impact of deep learning on genomics",
            max_papers=2,
            output_path=str(out_file),
        )
    )

    assert result.status == "COMPLETED"
    assert result.run_id.startswith("RUN-")
    assert len(result.discovery.papers) > 0
    assert len(result.synthesis.narrative.sentences) > 0
    assert len(result.verification.claims) > 0

    assert out_file.exists()
    assert (tmp_path / "report.md").exists()

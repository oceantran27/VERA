"""
Unit tests for Layer 2 Synthesis module (Phases A-E).
"""
import asyncio
from vera.schemas import PaperExtraction, PaperInputSchema
from vera.synthesis import (
    ClusterSchemaGenerator,
    ComparisonTableBuilder,
    PaperClusterer,
    PaperSectionRelinker,
    StructuredExtractor,
    SynthesisService,
)


def test_paper_clusterer_phase_a(mock_embeddings, sample_paper_inputs):
    clusterer = PaperClusterer(embedding_client=mock_embeddings)
    clusters = clusterer.cluster(sample_paper_inputs)
    assert len(clusters) >= 1
    assert all(len(c.members) > 0 for c in clusters)


def test_cluster_schema_generator_phase_b(mock_llm, sample_paper_inputs):
    generator = ClusterSchemaGenerator(llm_client=mock_llm)
    label, fields = generator.generate_cluster_schema(sample_paper_inputs)
    assert label
    assert isinstance(fields, list)
    assert len(fields) >= 1


def test_comparison_table_builder_phase_c(mock_embeddings, sample_paper_inputs):
    clusterer = PaperClusterer(embedding_client=mock_embeddings)
    clusters = clusterer.cluster(sample_paper_inputs)

    builder = ComparisonTableBuilder()
    extractions = [
        PaperExtraction(
            paper_doi=sample_paper_inputs[0].paper_doi,
            metric_name="accuracy",
            metric_value="92.4%",
            dataset="CASP14",
            method="AlphaFold",
        ),
        PaperExtraction(
            paper_doi=sample_paper_inputs[1].paper_doi,
            metric_name="accuracy",
            metric_value="89.1%",
            dataset="CASP14",
            method="ESM-2",
        ),
    ]

    table = builder.build_table(extractions, clusters)
    assert table is not None


def test_paper_section_relinker_phase_d(mock_embeddings, sample_paper_inputs):
    clusterer = PaperClusterer(embedding_client=mock_embeddings)
    clusters = clusterer.cluster(sample_paper_inputs)

    relinker = PaperSectionRelinker()
    relink_map = relinker.relink(clusters)
    assert relink_map is not None
    assert len(relink_map.mapping) == len(clusters)


def test_synthesis_service_full_run(mock_llm, mock_embeddings, sample_paper_inputs):
    service = SynthesisService(llm_client=mock_llm, embedding_client=mock_embeddings)
    res = asyncio.run(service.run(sample_paper_inputs))
    assert res.status in ["COMPLETED", "COMPLETED_WITH_WARNINGS"]
    assert len(res.extractions) > 0
    assert len(res.narrative.sentences) > 0

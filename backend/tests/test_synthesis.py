"""
Unit tests for Layer 2 Synthesis module (Phases A-E).
"""

import asyncio

from vera.schemas import PaperExtraction, PaperInputSchema, SynthesisStatus
from vera.synthesis import (
    ClusterSchemaGenerator,
    ComparisonTableBuilder,
    PaperClusterer,
    PaperSectionRelinker,
    StructuredExtractor,
    SynthesisService,
    build_comparison_table,
    cluster_papers,
    generate_cluster_schema,
    relink_paper_sections,
)


def test_paper_clusterer_phase_a(mock_embeddings, sample_paper_inputs):
    # Direct function
    clusters = cluster_papers(sample_paper_inputs, embedding_client=mock_embeddings)
    assert len(clusters) >= 1
    assert all(len(c.members) > 0 for c in clusters)

    # Shim class
    clusterer = PaperClusterer(embedding_client=mock_embeddings)
    clusters_shim = clusterer.cluster(sample_paper_inputs)
    assert len(clusters_shim) >= 1


def test_cluster_schema_generator_phase_b(mock_llm, sample_paper_inputs):
    # Direct function
    label, fields = generate_cluster_schema(sample_paper_inputs, llm_client=mock_llm)
    assert label
    assert isinstance(fields, list)
    assert len(fields) >= 1

    # Shim class
    generator = ClusterSchemaGenerator(llm_client=mock_llm)
    label_shim, fields_shim = generator.generate_cluster_schema(sample_paper_inputs)
    assert label_shim
    assert len(fields_shim) >= 1


def test_comparison_table_builder_phase_c(mock_embeddings, sample_paper_inputs):
    clusters = cluster_papers(sample_paper_inputs, embedding_client=mock_embeddings)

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

    # Direct function
    table = build_comparison_table(extractions, clusters)
    assert table is not None
    assert len(table.clusters) == len(clusters)

    # Shim class
    builder = ComparisonTableBuilder()
    table_shim = builder.build_table(extractions, clusters)
    assert table_shim is not None


def test_paper_section_relinker_phase_d(mock_embeddings, sample_paper_inputs):
    clusters = cluster_papers(sample_paper_inputs, embedding_client=mock_embeddings)

    # Direct function
    relink_map = relink_paper_sections(clusters)
    assert relink_map is not None
    assert len(relink_map.mapping) == len(clusters)

    # Shim class
    relinker = PaperSectionRelinker()
    relink_map_shim = relinker.relink(clusters)
    assert relink_map_shim is not None
    assert len(relink_map_shim.mapping) == len(clusters)


def test_synthesis_service_full_run(mock_llm, mock_embeddings, sample_paper_inputs):
    service = SynthesisService(llm_client=mock_llm, embedding_client=mock_embeddings)
    res = asyncio.run(service.run(sample_paper_inputs))
    assert res.status in [
        SynthesisStatus.COMPLETED,
        SynthesisStatus.COMPLETED_WITH_WARNINGS,
    ]
    assert len(res.extractions) > 0
    assert len(res.narrative.sentences) > 0

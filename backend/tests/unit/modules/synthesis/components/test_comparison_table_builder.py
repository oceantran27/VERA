"""
Unit tests for Phase C: Comparison Table Builder component in Layer 2 Synthesis.
"""
import pytest
from app.modules.synthesis.components.comparison_table_builder import ComparisonTableBuilder
from app.modules.synthesis.schemas import (
    PaperExtraction,
    PaperExtractionResult,
    ExtractionCluster,
    ExtractionClusterMember,
    ComparisonTable,
)


def test_build_table_empty_inputs():
    builder = ComparisonTableBuilder()
    table = builder.build_table(extractions=[], clusters=[])
    assert isinstance(table, ComparisonTable)
    assert len(table.clusters) == 0


def test_build_table_subgroups_and_comparable_flags():
    builder = ComparisonTableBuilder()

    extractions = [
        PaperExtraction(
            paper_doi="10.1234/p1",
            public_paper_ref="P1",
            method="Method 1",
            approach_type="Transformer",
            results=[
                PaperExtractionResult(
                    metric_name="F1-Score",
                    value="88.5%",
                    dataset="FEVER",
                    condition="zero-shot",
                    sentence_id=2,
                )
            ],
        ),
        PaperExtraction(
            paper_doi="10.1234/p2",
            public_paper_ref="P2",
            method="Method 2",
            approach_type="Transformer",
            results=[
                PaperExtractionResult(
                    metric_name="f1-score",  # Case-insensitive match with P1
                    value="89.2%",
                    dataset="fever",
                    condition=None,
                    sentence_id=1,
                )
            ],
        ),
        PaperExtraction(
            paper_doi="10.1234/p3",
            public_paper_ref="P3",
            method="Method 3",
            approach_type="Transformer",
            results=[
                PaperExtractionResult(
                    metric_name="Accuracy",
                    value="92.1%",
                    dataset="PubMed",
                    condition=None,
                    sentence_id=1,
                )
            ],
        ),
    ]

    clusters = [
        ExtractionCluster(
            cluster_label="Transformer-based approaches",
            cluster_order=1,
            members=[
                ExtractionClusterMember(paper_doi="10.1234/p1", public_paper_ref="P1"),
                ExtractionClusterMember(paper_doi="10.1234/p2", public_paper_ref="P2"),
                ExtractionClusterMember(paper_doi="10.1234/p3", public_paper_ref="P3"),
            ],
        )
    ]

    table = builder.build_table(extractions, clusters)
    assert len(table.clusters) == 1

    cluster_table = table.clusters[0]
    assert cluster_table.cluster_label == "Transformer-based approaches"
    assert len(cluster_table.sub_groups) == 2

    # Find F1-Score sub-group
    f1_subgroup = next(
        sg for sg in cluster_table.sub_groups if sg.metric_name.lower() == "f1-score"
    )
    assert f1_subgroup.comparable is True
    assert len(f1_subgroup.entries) == 2
    assert {e.public_paper_ref for e in f1_subgroup.entries} == {"P1", "P2"}

    # Find Accuracy sub-group
    acc_subgroup = next(
        sg for sg in cluster_table.sub_groups if sg.metric_name.lower() == "accuracy"
    )
    assert acc_subgroup.comparable is False
    assert len(acc_subgroup.entries) == 1
    assert acc_subgroup.entries[0].public_paper_ref == "P3"


def test_build_table_paper_with_multiple_results():
    builder = ComparisonTableBuilder()

    extractions = [
        PaperExtraction(
            paper_doi="10.1234/p1",
            public_paper_ref="P1",
            method="Multi-task model",
            results=[
                PaperExtractionResult(
                    metric_name="Accuracy",
                    value="90.0%",
                    dataset="DatasetA",
                    sentence_id=1,
                ),
                PaperExtractionResult(
                    metric_name="F1",
                    value="0.85",
                    dataset="DatasetB",
                    sentence_id=2,
                ),
            ],
        )
    ]

    clusters = [
        ExtractionCluster(
            cluster_label="Multi-task approaches",
            cluster_order=1,
            members=[
                ExtractionClusterMember(paper_doi="10.1234/p1", public_paper_ref="P1")
            ],
        )
    ]

    table = builder.build_table(extractions, clusters)
    assert len(table.clusters) == 1
    sub_groups = table.clusters[0].sub_groups
    assert len(sub_groups) == 2
    assert all(sg.comparable is False for sg in sub_groups)

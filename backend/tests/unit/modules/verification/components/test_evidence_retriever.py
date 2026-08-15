"""
Unit tests for Step 2: EvidenceRetriever.
"""
import pytest
from app.modules.verification.schemas import ProcessContext, AtomicClaim
from app.modules.verification.components.evidence_retriever import EvidenceRetriever
from app.modules.synthesis.schemas import ComparisonTable, ClusterComparisonTable, ComparisonSubGroup, ComparisonTableEntry


@pytest.fixture
def sample_process_context():
    return ProcessContext(
        process_id="proc_112233",
        paper_ref_map={"P1": "10.1038/s41586-020-2649-2"},
        doi_paper_map={
            "10.1038/s41586-020-2649-2": {
                "doi": "10.1038/s41586-020-2649-2",
                "title": "AlphaFold Paper",
                "abstract": "Proteins are critical to life. AlphaFold predicts 3D protein structures accurately. It achieved high GDT scores on CASP14 targets. The method relies on deep learning transformers."
            }
        }
    )


def test_evidence_retriever_sentence_chunking_and_top_3_cap(sample_process_context):
    retriever = EvidenceRetriever()
    claim = AtomicClaim(
        claim_id="c1",
        process_id="proc_112233",
        text="AlphaFold predicts 3D protein structures accurately on CASP14",
        p_ids=["P1"]
    )

    passages, structured_ref = retriever.retrieve_evidence(
        claim=claim,
        process_context=sample_process_context,
        top_k=3
    )

    # Max 3 passages retrieved
    assert len(passages) <= 3
    assert len(passages) > 0
    assert passages[0].paper_id == "P1"
    assert passages[0].paper_doi == "10.1038/s41586-020-2649-2"
    assert passages[0].similarity_score > 0.0


def test_evidence_retriever_comparison_table_matching(sample_process_context):
    retriever = EvidenceRetriever()
    claim = AtomicClaim(
        claim_id="c2",
        process_id="proc_112233",
        text="AlphaFold achieved 92.4% accuracy on CASP14 benchmark",
        p_ids=["P1"]
    )

    comp_table = ComparisonTable(
        clusters=[
            ClusterComparisonTable(
                cluster_label="Protein Structure Prediction",
                sub_groups=[
                    ComparisonSubGroup(
                        metric_name="Accuracy",
                        dataset="CASP14",
                        comparable=True,
                        entries=[
                            ComparisonTableEntry(
                                value="92.4%",
                                source_sentence_id=2,
                                source_paper_doi="10.1038/s41586-020-2649-2",
                                public_paper_ref="P1"
                            )
                        ]
                    )
                ]
            )
        ]
    )

    passages, structured_ref = retriever.retrieve_evidence(
        claim=claim,
        process_context=sample_process_context,
        comparison_table=comp_table,
        top_k=3
    )

    assert structured_ref is not None
    assert structured_ref.metric_name == "Accuracy"
    assert structured_ref.dataset == "CASP14"
    assert structured_ref.value == "92.4%"
    assert structured_ref.source_paper_id == "P1"

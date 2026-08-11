"""
Unit tests for Phase D: Paper-Section Relinker component in Layer 2 Synthesis.
"""
from app.modules.synthesis.components.paper_section_relinker import PaperSectionRelinker
from app.modules.synthesis.schemas import (
    ExtractionCluster,
    ExtractionClusterMember,
)


def test_relink_maps_clusters_to_paper_dois():
    relinker = PaperSectionRelinker()
    clusters = [
        ExtractionCluster(
            cluster_label="Transformer Approaches",
            cluster_order=1,
            members=[
                ExtractionClusterMember(paper_doi="10.1234/p1", public_paper_ref="P1"),
                ExtractionClusterMember(paper_doi="10.1234/p2", public_paper_ref="P2"),
            ],
            schema_used="generic",
        ),
        ExtractionCluster(
            cluster_label="Graph Neural Networks",
            cluster_order=2,
            members=[
                ExtractionClusterMember(paper_doi="10.1234/p3", public_paper_ref="P3"),
                ExtractionClusterMember(paper_doi="10.1234/p4", public_paper_ref="P4"),
            ],
            schema_used="generic",
        ),
    ]

    relink_map = relinker.relink(clusters=clusters)

    assert "Transformer Approaches" in relink_map.section_papers
    assert relink_map.section_papers["Transformer Approaches"] == ["10.1234/p1", "10.1234/p2"]

    assert "Graph Neural Networks" in relink_map.section_papers
    assert relink_map.section_papers["Graph Neural Networks"] == ["10.1234/p3", "10.1234/p4"]

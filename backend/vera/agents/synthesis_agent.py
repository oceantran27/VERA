"""
SynthesisAgent for VERA.
Performs HDBSCAN thematic clustering over candidate papers and cross-paper synthesis
(consensus, contradictions, open gaps) via DSPy modules.
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

import dspy
import numpy as np
from pydantic import BaseModel, Field
from sklearn.cluster import HDBSCAN

from vera.embeddings import EmbeddingClient
from vera.llm import parse_json_payload
from vera.schemas import Paper, PaperExtraction, SynthesisOutput, ThematicCluster

logger = logging.getLogger(__name__)


class SynthesisSchema(BaseModel):
    consensus: List[str] = Field(default_factory=list)
    contradictions: List[str] = Field(default_factory=list)
    open_gaps: List[str] = Field(default_factory=list)


class SynthesisSignature(dspy.Signature):
    """Synthesize cross-paper scientific findings. Return JSON only."""

    question = dspy.InputField(desc="The core research question.")
    extractions_json = dspy.InputField(
        desc="JSON list of extracted paper summaries with claims, methods, datasets, results, limitations."
    )
    clusters_json = dspy.InputField(
        desc="JSON list of thematic clusters grouping the papers by topic."
    )
    synthesis_json = dspy.OutputField(
        desc="JSON object with string arrays: consensus, contradictions, open_gaps."
    )


def cluster_papers_thematic(
    papers: List[Paper],
    embedding_client: Optional[EmbeddingClient] = None,
) -> List[ThematicCluster]:
    """
    Cluster papers into thematic groups using HDBSCAN over dense text embeddings.
    """
    if not papers:
        return []

    eligible = [p for p in papers if p.abstract and p.abstract.strip()]
    if len(eligible) < 3:
        return [
            ThematicCluster(
                cluster_id="cluster_1",
                cluster_label="Core Literature",
                paper_ids=[p.id for p in papers],
            )
        ]

    client = embedding_client or EmbeddingClient()
    texts = [f"{p.title}. {p.abstract.strip()}" for p in eligible]
    raw_embs = client.get_embeddings(texts)
    embeddings = np.array(raw_embs, dtype=np.float32)

    try:
        hdb = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=0.15,
            metric="cosine",
            copy=True,
        )
        labels = hdb.fit_predict(embeddings)
    except Exception as exc:
        logger.warning(
            f"HDBSCAN clustering failed: {exc}. Defaulting to single cluster."
        )
        labels = np.zeros(len(eligible), dtype=int)

    clusters_map: Dict[int, List[str]] = {}
    for idx, label in enumerate(labels):
        target_label = label if label != -1 else 999  # 999 for ungrouped
        clusters_map.setdefault(target_label, []).append(eligible[idx].id)

    thematic_clusters: List[ThematicCluster] = []
    cluster_num = 1

    for label in sorted(clusters_map.keys()):
        p_ids = clusters_map[label]
        c_label = f"Theme {cluster_num}" if label != 999 else "Supplementary Research"
        thematic_clusters.append(
            ThematicCluster(
                cluster_id=f"cluster_{cluster_num}",
                cluster_label=c_label,
                paper_ids=p_ids,
            )
        )
        cluster_num += 1

    return thematic_clusters


class SynthesisAgent(dspy.Module):
    """
    SynthesisAgent performs thematic clustering and synthesizes cross-paper
    consensus, contradictions, and open gaps.
    """

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        super().__init__()
        self.embedding_client = embedding_client or EmbeddingClient()
        self.predictor = dspy.Predict(SynthesisSignature)

    def forward(
        self,
        question: str,
        extractions: List[PaperExtraction],
        papers: List[Paper],
    ) -> SynthesisOutput:
        """
        Synthesize extractions and paper metadata into cross-paper findings.
        """
        # 1. Thematic clustering
        clusters = cluster_papers_thematic(
            papers, embedding_client=self.embedding_client
        )

        # 2. LLM Synthesis over extractions & clusters
        try:
            extractions_json = json.dumps(
                [e.model_dump(mode="json") for e in extractions], indent=2
            )
            clusters_json = json.dumps(
                [c.model_dump(mode="json") for c in clusters], indent=2
            )
            prediction = self.predictor(
                question=question,
                extractions_json=extractions_json,
                clusters_json=clusters_json,
            )
            parsed = parse_json_payload(prediction.synthesis_json, SynthesisSchema)
            return SynthesisOutput(
                clusters=clusters,
                consensus=parsed.consensus,
                contradictions=parsed.contradictions,
                open_gaps=parsed.open_gaps,
            )
        except Exception as exc:
            logger.warning(f"SynthesisAgent prediction failed: {exc}")
            return SynthesisOutput(
                clusters=clusters,
                consensus=["Synthesis could not be generated due to a model error."],
                contradictions=[],
                open_gaps=[],
            )

"""
Layer 2: Synthesis Module.
Implements the 5-Phase synthesis pipeline:
- Phase A: Raw-Abstract Thematic Clustering (HDBSCAN + text embeddings)
- Phase B: Cluster Schema Generation & Structured Extraction (with Heterogeneity Safeguard)
- Phase C: Comparison Table Building (100% Rule-Based Deterministic Transform)
- Phase D: Paper-Section Relinking (0-LLM Relational Join)
- Phase E: Scoped Narrative Synthesis (Abstract Passthrough + Context Continuity)
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
from sklearn.cluster import HDBSCAN

from vera.embeddings import EmbeddingClient
from vera.llm import LLMClient
from vera.prompts import (
    CLUSTER_EXTRACTION_SYSTEM,
    CLUSTER_SCHEMA_SYSTEM,
    NARRATIVE_SYNTHESIS_SYSTEM,
)
from vera.schemas import (
    ClusterComparisonTable,
    ClusterMember,
    ClusterSchemaType,
    ComparisonCell,
    ComparisonSubGroup,
    ComparisonTable,
    DynamicField,
    ExtractionCluster,
    ExtractionConfidence,
    NarrativeSentence,
    NarrativeSynthesis,
    PaperExtraction,
    PaperInputSchema,
    SectionRelinkMap,
    SynthesisResponse,
    SynthesisStatus,
)

logger = logging.getLogger(__name__)

CLUSTER_SELECTION_EPSILON = 0.15
BOUNDARY_DELTA_THRESHOLD = 0.05
UNGROUPED_LABEL = "Ungrouped"
DEFAULT_FALLBACK_FIELDS = ["method", "dataset", "metric", "architecture", "finding"]


def tokenize_sentences(text: str) -> List[Tuple[str, str]]:
    """
    Split text into sentences with IDs (e.g. S1, S2, ...).
    Returns a list of tuples: (sentence_id, sentence_text).
    """
    if not text:
        return []
    raw_sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    results: List[Tuple[str, str]] = []
    for idx, s in enumerate(raw_sentences, start=1):
        cleaned = s.strip()
        if cleaned:
            results.append((f"S{idx}", cleaned))
    return results


def select_representative_papers(
    papers: List[PaperInputSchema], top_k: int = 5
) -> List[PaperInputSchema]:
    """
    Select top-k representative papers within a cluster based on citation and recency scores.
    """
    if len(papers) <= top_k:
        return papers

    max_citations = max([p.citation_count for p in papers] + [1])
    scored: List[Tuple[float, int, PaperInputSchema]] = []

    for p in papers:
        s_citation = math.log1p(max(0, p.citation_count)) / math.log1p(max_citations)
        s_recency = 0.5
        if p.published_date:
            try:
                pub_year = int(str(p.published_date)[:4])
                s_recency = max(0.0, 1.0 - (max(0, 2026 - pub_year) / 15.0))
            except Exception:
                s_recency = 0.5

        composite = 0.5 * s_recency + 0.5 * s_citation
        scored.append((composite, p.rank_position, p))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return [item[2] for item in scored[:top_k]]


def cluster_papers(
    raw_papers: List[PaperInputSchema],
    embedding_client: Optional[EmbeddingClient] = None,
) -> List[ExtractionCluster]:
    """
    Phase A: Thematic paper clustering using HDBSCAN over text embeddings.

    Parameters
    ----------
    raw_papers : List[PaperInputSchema]
        Candidate papers with titles and abstracts.
    embedding_client : Optional[EmbeddingClient]
        Client to generate dense embeddings.

    Returns
    -------
    List[ExtractionCluster]
        List of extraction clusters with member assignments.
    """
    if not raw_papers:
        return []

    client = embedding_client or EmbeddingClient()
    eligible = [p for p in raw_papers if p.abstract and p.abstract.strip()]
    ungrouped = [p for p in raw_papers if not (p.abstract and p.abstract.strip())]

    if len(eligible) < 3:
        all_members = [
            ClusterMember(
                paper_doi=p.paper_doi,
                rank_position=p.rank_position,
                is_representative=True,
            )
            for p in raw_papers
        ]
        return [
            ExtractionCluster(
                cluster_id="cluster_1",
                cluster_label=UNGROUPED_LABEL,
                schema_used=ClusterSchemaType.GENERIC,
                members=all_members,
            )
        ]

    # Embed concatenated title + abstract
    texts = [f"{p.title}. {p.abstract.strip()}" for p in eligible if p.abstract]
    raw_embs = client.get_embeddings(texts)
    embeddings = np.array(raw_embs, dtype=np.float32)

    # HDBSCAN clustering
    try:
        hdb = HDBSCAN(
            min_cluster_size=2,
            min_samples=1,
            cluster_selection_epsilon=CLUSTER_SELECTION_EPSILON,
            metric="cosine",
            copy=True,
        )
        labels = hdb.fit_predict(embeddings)
    except Exception as e:
        logger.warning(f"HDBSCAN clustering failed: {e}. Defaulting to single cluster.")
        labels = np.zeros(len(eligible), dtype=int)

    clusters_map: Dict[int, List[int]] = {}
    noise_indices: List[int] = []

    for idx, label in enumerate(labels):
        if label == -1:
            noise_indices.append(idx)
        else:
            clusters_map.setdefault(label, []).append(idx)

    # Boundary detection using centroid cosine similarity
    cluster_centroids: Dict[int, np.ndarray] = {}
    for label, idx_list in clusters_map.items():
        vecs = embeddings[idx_list]
        mean_vec = np.mean(vecs, axis=0)
        norm = np.linalg.norm(mean_vec)
        cluster_centroids[label] = mean_vec / (norm if norm != 0 else 1e-9)

    boundary_assignments: Dict[int, Set[str]] = {label: set() for label in clusters_map}

    for idx, label in enumerate(labels):
        if label == -1:
            continue
        paper_vec = embeddings[idx]
        norm = np.linalg.norm(paper_vec)
        norm_vec = paper_vec / (norm if norm != 0 else 1e-9)

        best_sim = float(np.dot(norm_vec, cluster_centroids[label]))
        second_best_sim = -1.0
        second_best_cluster = -1

        for other_label, centroid in cluster_centroids.items():
            if other_label == label:
                continue
            sim = float(np.dot(norm_vec, centroid))
            if sim > second_best_sim:
                second_best_sim = sim
                second_best_cluster = other_label

        if second_best_cluster != -1 and (
            best_sim - second_best_sim <= BOUNDARY_DELTA_THRESHOLD
        ):
            p = eligible[idx]
            boundary_assignments[label].add(p.paper_doi)
            boundary_assignments[second_best_cluster].add(p.paper_doi)

    final_clusters: List[ExtractionCluster] = []
    cluster_counter = 1

    for label in sorted(clusters_map.keys()):
        idx_list = clusters_map[label]
        cluster_papers = [eligible[i] for i in idx_list]
        rep_papers = select_representative_papers(cluster_papers)
        rep_dois = {p.paper_doi for p in rep_papers}

        members: List[ClusterMember] = []
        seen_dois: Set[str] = set()

        for p in cluster_papers:
            members.append(
                ClusterMember(
                    paper_doi=p.paper_doi,
                    rank_position=p.rank_position,
                    is_representative=(p.paper_doi in rep_dois),
                )
            )
            seen_dois.add(p.paper_doi)

        for idx in range(len(eligible)):
            p = eligible[idx]
            if (
                p.paper_doi not in seen_dois
                and p.paper_doi in boundary_assignments[label]
            ):
                members.append(
                    ClusterMember(
                        paper_doi=p.paper_doi,
                        rank_position=p.rank_position,
                        is_representative=False,
                    )
                )
                seen_dois.add(p.paper_doi)

        final_clusters.append(
            ExtractionCluster(
                cluster_id=f"cluster_{cluster_counter}",
                cluster_label=f"Cluster {cluster_counter}",
                schema_used=ClusterSchemaType.CLUSTER_CONDITIONED,
                members=members,
                is_boundary_case=bool(boundary_assignments[label]),
            )
        )
        cluster_counter += 1

    ungrouped_members = [
        ClusterMember(
            paper_doi=eligible[i].paper_doi,
            rank_position=eligible[i].rank_position,
            is_representative=False,
        )
        for i in noise_indices
    ] + [
        ClusterMember(
            paper_doi=p.paper_doi,
            rank_position=p.rank_position,
            is_representative=False,
        )
        for p in ungrouped
    ]

    if ungrouped_members:
        final_clusters.append(
            ExtractionCluster(
                cluster_id=f"cluster_{cluster_counter}",
                cluster_label=UNGROUPED_LABEL,
                schema_used=ClusterSchemaType.GENERIC,
                members=ungrouped_members,
            )
        )

    return final_clusters


def generate_cluster_schema(
    rep_papers: List[PaperInputSchema],
    llm_client: Optional[LLMClient] = None,
) -> Tuple[str, List[str]]:
    """
    Phase B: Generate cluster label and 3-6 cluster fields via 1 LLM call.
    """
    if not rep_papers:
        return UNGROUPED_LABEL, DEFAULT_FALLBACK_FIELDS

    client = llm_client or LLMClient()
    rep_text = "\n".join(
        [
            f"- Title: {p.title}\n  Abstract: {(p.abstract or '')[:300]}"
            for p in rep_papers
        ]
    )

    try:
        res = client.generate_json(
            prompt=f"Representative Papers:\n{rep_text}",
            system_prompt=CLUSTER_SCHEMA_SYSTEM,
            temperature=0.0,
        )
        label = str(res.get("cluster_label") or "Thematic Cluster").strip()
        fields = res.get("cluster_fields") or DEFAULT_FALLBACK_FIELDS
        cleaned_fields = [
            str(f).strip().lower().replace(" ", "_")
            for f in fields
            if f and str(f).strip().lower() != "limitation"
        ]
        return label, cleaned_fields or DEFAULT_FALLBACK_FIELDS
    except Exception as e:
        logger.warning(f"Cluster schema generation LLM call failed: {e}")
        return "Thematic Cluster", DEFAULT_FALLBACK_FIELDS


def extract_cluster_batch(
    cluster: ExtractionCluster,
    papers_map: Dict[str, PaperInputSchema],
    llm_client: Optional[LLMClient] = None,
    fallback_threshold: float = 0.5,
) -> Tuple[List[PaperExtraction], bool]:
    """
    Phase B: Extract structured dynamic fields with Heterogeneity Safeguard.
    """
    client = llm_client or LLMClient()
    extractions: List[PaperExtraction] = []
    low_confidence_count = 0

    target_fields = cluster.cluster_fields or ["method", "dataset", "metric", "finding"]

    for member in cluster.members:
        paper = papers_map.get(member.paper_doi)
        if not paper:
            continue

        tokenized = tokenize_sentences(paper.abstract or "")
        numbered_abstract = "\n".join([f"[{sid}] {stext}" for sid, stext in tokenized])

        prompt = (
            f"Paper Title: {paper.title}\n"
            f"Target Cluster Fields: {target_fields}\n"
            f"Numbered Abstract Sentences:\n{numbered_abstract or 'None'}"
        )

        try:
            data = client.generate_json(
                prompt=prompt,
                system_prompt=CLUSTER_EXTRACTION_SYSTEM,
                temperature=0.0,
            )
            dyn_fields = []
            for df in data.get("dynamic_fields", []):
                dyn_fields.append(
                    DynamicField(
                        field_name=df.get("field_name", ""),
                        field_value=df.get("field_value"),
                        sentence_id=df.get("sentence_id"),
                        confidence=(
                            ExtractionConfidence.LOW
                            if str(df.get("confidence")).upper() == "LOW"
                            else ExtractionConfidence.HIGH
                        ),
                    )
                )

            null_count = sum(1 for df in dyn_fields if not df.field_value)
            raw_conf = str(data.get("extraction_confidence", "HIGH")).upper()
            conf: ExtractionConfidence = (
                ExtractionConfidence.LOW
                if (null_count >= 3 or not dyn_fields or raw_conf == "LOW")
                else ExtractionConfidence.HIGH
            )
            if conf == ExtractionConfidence.LOW:
                low_confidence_count += 1

            extractions.append(
                PaperExtraction(
                    paper_doi=paper.paper_doi,
                    cluster_id=cluster.cluster_id,
                    finding=data.get("finding"),
                    metric_name=data.get("metric_name"),
                    metric_value=data.get("metric_value"),
                    dataset=data.get("dataset"),
                    method=data.get("method"),
                    dynamic_fields=dyn_fields,
                    extraction_confidence=conf,
                )
            )
        except Exception as e:
            logger.warning(f"Structured extraction failed for {paper.paper_doi}: {e}")
            extractions.append(
                PaperExtraction(
                    paper_doi=paper.paper_doi,
                    cluster_id=cluster.cluster_id,
                    finding=paper.title,
                    extraction_confidence=ExtractionConfidence.LOW,
                )
            )
            low_confidence_count += 1

    triggered_safeguard = False
    if extractions and (low_confidence_count / len(extractions)) >= fallback_threshold:
        triggered_safeguard = True
        cluster.schema_used = ClusterSchemaType.GENERIC
        logger.warning(
            f"Heterogeneity Safeguard triggered for cluster '{cluster.cluster_label}'."
        )

    return extractions, triggered_safeguard


def build_comparison_table(
    extractions: List[PaperExtraction],
    clusters: List[ExtractionCluster],
) -> ComparisonTable:
    """
    Phase C: 100% Rule-Based Comparison Table Builder.
    Groups results by (metric_name, dataset) per cluster. Sets comparable=True if >= 2 distinct papers.
    """
    extraction_map = {e.paper_doi: e for e in extractions}
    cluster_tables: List[ClusterComparisonTable] = []

    for cluster in clusters:
        subgroups_map: Dict[Tuple[str, str], List[ComparisonCell]] = {}

        for member in cluster.members:
            ext = extraction_map.get(member.paper_doi)
            if not ext or not ext.metric_name:
                continue

            metric_key = ext.metric_name.strip().lower()
            dataset_key = (ext.dataset or "").strip().lower()
            key = (metric_key, dataset_key)

            cell = ComparisonCell(
                paper_doi=ext.paper_doi,
                method=ext.method,
                metric_value=ext.metric_value,
                finding=ext.finding,
            )
            subgroups_map.setdefault(key, []).append(cell)

        sub_groups: List[ComparisonSubGroup] = []
        for (m_key, d_key), cells in subgroups_map.items():
            distinct_papers = len(set(c.paper_doi for c in cells))
            sub_groups.append(
                ComparisonSubGroup(
                    subgroup_id=f"sg_{m_key}_{d_key}",
                    metric_name=m_key,
                    dataset=d_key or None,
                    comparable=(distinct_papers >= 2),
                    cells=cells,
                )
            )

        cluster_tables.append(
            ClusterComparisonTable(
                cluster_id=cluster.cluster_id,
                subgroups=sub_groups,
            )
        )

    return ComparisonTable(clusters=cluster_tables)


def relink_paper_sections(clusters: List[ExtractionCluster]) -> SectionRelinkMap:
    """
    Phase D: 0-LLM Rule-Based Relational Join between clusters and paper DOIs.
    """
    mapping: Dict[str, List[str]] = {}
    for cluster in clusters:
        dois = list({m.paper_doi for m in cluster.members})
        mapping[cluster.cluster_label] = dois
    return SectionRelinkMap(mapping=mapping)


def synthesize_narrative_scoped(
    extractions: List[PaperExtraction],
    comparison_table: ComparisonTable,
    raw_papers: List[PaperInputSchema],
    section_relink_map: SectionRelinkMap,
    llm_client: Optional[LLMClient] = None,
) -> NarrativeSynthesis:
    """
    Phase E: Scoped Narrative Synthesis with Abstract Passthrough.
    """
    client = llm_client or LLMClient()
    papers_map = {p.paper_doi: p for p in raw_papers}
    doi_to_token = {p.paper_doi: f"P{idx}" for idx, p in enumerate(raw_papers, start=1)}

    all_sentences: List[NarrativeSentence] = []
    cited_dois_seen: Set[str] = set()
    sections_data: List[Dict[str, Any]] = []

    prev_summary = ""
    global_sent_idx = 1

    for section_title, paper_dois in section_relink_map.mapping.items():
        section_papers = [papers_map[doi] for doi in paper_dois if doi in papers_map]
        if not section_papers:
            continue

        abstracts_block = "\n\n".join(
            [
                f"[{doi_to_token.get(p.paper_doi, 'P')}]: {p.title}\nDOI: {p.paper_doi}\nAbstract: {p.abstract}"
                for p in section_papers
            ]
        )

        prompt = (
            f"Section: {section_title}\n"
            f"Previous Section Summary: {prev_summary or 'None (Opening Section)'}\n\n"
            f"Paper Abstracts:\n{abstracts_block}"
        )

        try:
            res = client.generate_json(
                prompt=prompt,
                system_prompt=NARRATIVE_SYNTHESIS_SYSTEM,
                temperature=0.2,
            )
            sec_summary = res.get("summary", "")
            if sec_summary:
                prev_summary = sec_summary

            raw_sents = res.get("sentences", [])
            for s in raw_sents:
                sent_text = s.get("text", "")
                cited = s.get("cited_paper_dois") or []
                token_matches = re.findall(r"\[P(\d+)\]", sent_text)
                token_dois = [
                    raw_papers[int(m) - 1].paper_doi
                    for m in token_matches
                    if 1 <= int(m) <= len(raw_papers)
                ]
                merged_cited = list(set(cited + token_dois))
                cited_dois_seen.update(merged_cited)

                sent_obj = NarrativeSentence(
                    sentence_id=f"SENT_{global_sent_idx}",
                    section_title=section_title,
                    text=sent_text,
                    cited_paper_dois=merged_cited,
                )
                all_sentences.append(sent_obj)
                global_sent_idx += 1

            sections_data.append(
                {"section_title": section_title, "summary": sec_summary}
            )
        except Exception as e:
            logger.warning(
                f"Narrative synthesis failed for section '{section_title}': {e}"
            )

    all_input_dois = {p.paper_doi for p in raw_papers}
    missing_papers = list(all_input_dois - cited_dois_seen)

    return NarrativeSynthesis(
        sections=sections_data,
        sentences=all_sentences,
        missing_papers=missing_papers,
    )


# Backward-compatibility shims for legacy callers / tests
class PaperClusterer:
    CLUSTER_SELECTION_EPSILON = CLUSTER_SELECTION_EPSILON
    BOUNDARY_DELTA_THRESHOLD = BOUNDARY_DELTA_THRESHOLD
    UNGROUPED_LABEL = UNGROUPED_LABEL

    def __init__(self, embedding_client: Optional[EmbeddingClient] = None) -> None:
        self.embedding_client = embedding_client

    def cluster(self, raw_papers: List[PaperInputSchema]) -> List[ExtractionCluster]:
        return cluster_papers(raw_papers, embedding_client=self.embedding_client)


class ClusterSchemaGenerator:
    DEFAULT_FALLBACK_FIELDS = DEFAULT_FALLBACK_FIELDS

    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def generate_cluster_schema(
        self, rep_papers: List[PaperInputSchema]
    ) -> Tuple[str, List[str]]:
        return generate_cluster_schema(rep_papers, llm_client=self.llm_client)


class StructuredExtractor:
    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def extract_cluster_batch(
        self,
        cluster: ExtractionCluster,
        papers_map: Dict[str, PaperInputSchema],
        fallback_threshold: float = 0.5,
    ) -> Tuple[List[PaperExtraction], bool]:
        return extract_cluster_batch(
            cluster=cluster,
            papers_map=papers_map,
            llm_client=self.llm_client,
            fallback_threshold=fallback_threshold,
        )


class ComparisonTableBuilder:
    @staticmethod
    def build_table(
        extractions: List[PaperExtraction],
        clusters: List[ExtractionCluster],
    ) -> ComparisonTable:
        return build_comparison_table(extractions, clusters)


class PaperSectionRelinker:
    @staticmethod
    def relink(clusters: List[ExtractionCluster]) -> SectionRelinkMap:
        return relink_paper_sections(clusters)


class NarrativeSynthesizer:
    def __init__(self, llm_client: Optional[LLMClient] = None) -> None:
        self.llm_client = llm_client

    def synthesize_scoped(
        self,
        extractions: List[PaperExtraction],
        comparison_table: ComparisonTable,
        raw_papers: List[PaperInputSchema],
        section_relink_map: SectionRelinkMap,
    ) -> NarrativeSynthesis:
        return synthesize_narrative_scoped(
            extractions=extractions,
            comparison_table=comparison_table,
            raw_papers=raw_papers,
            section_relink_map=section_relink_map,
            llm_client=self.llm_client,
        )


class SynthesisService:
    """
    Layer 2 Synthesis Orchestrator.
    Executes Phases A -> B -> C -> D -> E sequentially.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        embedding_client: Optional[EmbeddingClient] = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.embedding_client = embedding_client or EmbeddingClient()

    async def run(self, papers: List[PaperInputSchema]) -> SynthesisResponse:
        """
        Execute full Layer 2 synthesis workflow.
        """
        if not papers:
            return SynthesisResponse(status=SynthesisStatus.COMPLETED)

        papers_map = {p.paper_doi: p for p in papers}

        # Phase A: Raw Clustering
        clusters = cluster_papers(papers, embedding_client=self.embedding_client)

        # Phase B: Schema Generation & Extraction
        all_extractions: List[PaperExtraction] = []
        fallback_clusters: List[str] = []

        for cluster in clusters:
            if cluster.cluster_label == UNGROUPED_LABEL:
                cluster.cluster_fields = DEFAULT_FALLBACK_FIELDS
                cluster.schema_used = ClusterSchemaType.GENERIC
            else:
                rep_papers = [
                    papers_map[m.paper_doi]
                    for m in cluster.members
                    if m.paper_doi in papers_map and m.is_representative
                ]
                label, fields = generate_cluster_schema(
                    rep_papers, llm_client=self.llm_client
                )
                cluster.cluster_label = label
                cluster.cluster_fields = fields
                cluster.schema_used = ClusterSchemaType.CLUSTER_CONDITIONED

            extractions, safeguard = extract_cluster_batch(
                cluster=cluster,
                papers_map=papers_map,
                llm_client=self.llm_client,
            )
            if safeguard:
                fallback_clusters.append(cluster.cluster_label)
            all_extractions.extend(extractions)

        # Deduplicate extractions by paper_doi
        unique_extractions = {e.paper_doi: e for e in all_extractions}
        final_extractions = [
            unique_extractions[p.paper_doi]
            for p in papers
            if p.paper_doi in unique_extractions
        ]

        # Phase C: Comparison Table (100% Rule-Based)
        table = build_comparison_table(final_extractions, clusters)

        # Phase D: Relinker (0 LLM Calls)
        relink_map = relink_paper_sections(clusters)

        # Phase E: Narrative
        narrative = synthesize_narrative_scoped(
            extractions=final_extractions,
            comparison_table=table,
            raw_papers=papers,
            section_relink_map=relink_map,
            llm_client=self.llm_client,
        )

        has_warnings = bool(narrative.missing_papers or fallback_clusters)
        status: SynthesisStatus = (
            SynthesisStatus.COMPLETED_WITH_WARNINGS
            if has_warnings
            else SynthesisStatus.COMPLETED
        )

        return SynthesisResponse(
            status=status,
            extractions=final_extractions,
            clusters=clusters,
            comparison_table=table,
            section_relink_map=relink_map,
            narrative=narrative,
            warning_data=(
                {
                    "missing_papers": narrative.missing_papers,
                    "fallback_clusters": fallback_clusters,
                }
                if has_warnings
                else None
            ),
        )

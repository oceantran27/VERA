"""
Step 4: Relevance Ranker.
Ranks retrieved paper candidates by relevance to the query.
"""
from typing import List
from app.shared.schemas.paper_metadata import PaperMetadata


"""
Step 4: Relevance Ranker.
Ranks retrieved paper candidates by relevance to the query.
"""
import logging
import math
import re
import datetime
from typing import List, Dict, Any
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from app.shared.schemas.paper_metadata import PaperMetadata
from app.infrastructure.vector_store.embedding_client import EmbeddingClient
from app.infrastructure.llm.llm_client import LLMClient
from app.config import settings

logger = logging.getLogger(__name__)


class RelevanceRanker:
    """
    Ranks papers using lexical, semantic, or LLM-based scoring.
    """
    def __init__(self):
        self.embedding_client = EmbeddingClient()
        self.llm_client = LLMClient(default_model=settings.CHEAP_LLM_MODEL)

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors.
        """
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot_prod = sum(a * b for a, b in zip(v1, v2))
        mag1 = math.sqrt(sum(a * a for a in v1))
        mag2 = math.sqrt(sum(b * b for b in v2))
        if mag1 == 0 or mag2 == 0:
            return 0.0
        return dot_prod / (mag1 * mag2)

    def _word_overlap_similarity(self, q: str, doc: str) -> float:
        """
        Fallback token cosine similarity when embedding fails.
        """
        if not q or not doc:
            return 0.0
        q_words = [w for w in re.sub(r'[^a-z0-9 ]', '', q.lower()).split() if w]
        doc_words = [w for w in re.sub(r'[^a-z0-9 ]', '', doc.lower()).split() if w]
        if not q_words or not doc_words:
            return 0.0
        
        c_q = Counter(q_words)
        c_doc = Counter(doc_words)
        
        all_words = set(c_q.keys()).union(set(c_doc.keys()))
        dot_prod = sum(c_q[w] * c_doc[w] for w in all_words)
        mag_q = math.sqrt(sum(c_q[w]**2 for w in c_q))
        mag_doc = math.sqrt(sum(c_doc[w]**2 for w in c_doc))
        if mag_q == 0 or mag_doc == 0:
            return 0.0
        return dot_prod / (mag_q * mag_doc)

    def _generate_fallback_explanation(self, query: str, paper: PaperMetadata) -> str:
        """
        Generate a static template explanation using matching keywords.
        """
        clean_query_words = [w for w in re.sub(r'[^a-z0-9 ]', '', query.lower()).split() if len(w) > 3]
        abstract_lower = (paper.abstract or "").lower()
        title_lower = paper.title.lower()
        
        matched = []
        for w in clean_query_words:
            if w in abstract_lower or w in title_lower:
                matched.append(w)
                
        if matched:
            return f"Bài báo này liên quan trực tiếp đến các khía cạnh nghiên cứu về '{', '.join(matched[:3])}' được nêu trong phần tóm tắt."
        return "Bài báo này cung cấp bối cảnh nghiên cứu và thông tin học thuật liên quan đến chủ đề được truy vấn."

    def rank(self, query: str, papers: List[PaperMetadata]) -> List[PaperMetadata]:
        """
        Sorts the papers based on relevance score.
        """
        if not papers:
            return []

        # 1. Get query embedding
        query_emb = self.embedding_client.get_embedding(query)
        has_query_emb = len(query_emb) > 0

        # Batch query embeddings for all abstracts to avoid multiple sequential HTTP requests
        abstracts_to_embed = []
        paper_indices_to_embed = []
        for idx, paper in enumerate(papers):
            if paper.abstract and paper.abstract.strip():
                abstracts_to_embed.append(paper.abstract)
                paper_indices_to_embed.append(idx)
        
        abstract_embeddings = []
        if has_query_emb and abstracts_to_embed:
            abstract_embeddings = self.embedding_client.get_embeddings(abstracts_to_embed)
            
        paper_embeddings = [[] for _ in papers]
        if abstract_embeddings:
            for idx, emb in zip(paper_indices_to_embed, abstract_embeddings):
                paper_embeddings[idx] = emb

        # Determine max citations among papers for normalization
        max_citations = 0
        for p in papers:
            if p.citation_count and p.citation_count > max_citations:
                max_citations = p.citation_count
        max_citations_log = math.log10(max_citations + 1) if max_citations > 0 else 1.0

        current_year = datetime.datetime.now().year

        # 2. Compute scores for all papers
        for idx, paper in enumerate(papers):
            # Semantic Similarity (S_sem)
            S_sem = 0.0
            emb = paper_embeddings[idx]
            if has_query_emb and emb:
                S_sem = self._cosine_similarity(query_emb, emb)
            elif paper.abstract:
                S_sem = self._word_overlap_similarity(query, paper.abstract)
            else:
                # Use word overlap as fallback
                S_sem = self._word_overlap_similarity(query, (paper.abstract or "") + " " + paper.title)

            # Citation Score (S_cit)
            citations = paper.citation_count or 0
            S_cit = math.log10(citations + 1) / max_citations_log if max_citations_log > 0 else 0.0

            # Recency Score (S_rec)
            year = paper.year or (current_year - 10) # default age 10 if missing
            age = max(0, current_year - year)
            S_rec = max(0.0, 1.0 - (age / 20.0)) # linear decay over 20 years

            # Weighted combined score
            # 70% Semantic, 15% Citations, 15% Recency
            paper.relevance_score = round(0.70 * S_sem + 0.15 * S_cit + 0.15 * S_rec, 4)


        # 3. Sort papers by relevance score descending
        papers.sort(key=lambda p: p.relevance_score or 0.0, reverse=True)

        # 4. Generate explanations (LLM for top 10, fallback for the rest to save time/cost)
        def generate_llm_explanation(paper: PaperMetadata) -> str:
            # Check if LLM key is likely placeholder
            openai_key = settings.OPENAI_API_KEY
            if not openai_key or openai_key.startswith("your_") or "placeholder" in openai_key.lower():
                return self._generate_fallback_explanation(query, paper)

            prompt = (
                f"Hãy phân tích phần tóm tắt sau đây và giải thích ngắn gọn bằng 1 đến 2 câu tiếng Việt lý do bài báo này liên quan đến câu hỏi nghiên cứu.\n"
                f"Câu hỏi: {query}\n"
                f"Tiêu đề: {paper.title}\n"
                f"Tóm tắt: {paper.abstract or 'Không có tóm tắt'}\n\n"
                f"Yêu cầu: Trả lời trực tiếp bằng tiếng Việt, súc tích (dưới 40 từ), không thêm từ mở đầu dư thừa như 'Bài báo này liên quan vì...'"
            )
            try:
                explanation = self.llm_client.complete(prompt, temperature=0.1)
                return explanation.strip()
            except Exception as e:
                logger.warning(f"Failed to generate LLM explanation: {e}")
                return self._generate_fallback_explanation(query, paper)

        # We call the explanation generation in parallel for the top 10 papers
        top_papers = papers[:10]
        remaining_papers = papers[10:]

        with ThreadPoolExecutor(max_workers=5) as executor:
            explanations = list(executor.map(generate_llm_explanation, top_papers))
            for paper, exp in zip(top_papers, explanations):
                paper.relevance_explanation = exp

        # For remaining lower-ranked papers, use fallback generator directly
        for paper in remaining_papers:
            paper.relevance_explanation = self._generate_fallback_explanation(query, paper)

        return papers


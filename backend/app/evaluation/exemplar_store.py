from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from app.config import Settings
from app.embeddings import EmbeddingService


class ExemplarItem(BaseModel):
    id: str
    domain: str
    premise: str
    hypothesis: str
    verdict: str
    reasoning: str


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


class VectorExemplarStore:
    """Stores NLI exemplars from SciNLI and MISMATCHED, providing top-k retrieval via embeddings."""

    def __init__(
        self,
        embedder: Optional[EmbeddingService] = None,
        data_dir: Optional[Path] = None,
    ) -> None:
        self.data_dir = data_dir or (Path(__file__).parent / "data" / "exemplars")
        self.embedder = embedder or EmbeddingService(Settings(embedding_backend="local"))
        self.exemplars: list[ExemplarItem] = []
        self._vectors: list[list[float]] = []
        self._is_initialized = False

    def load_exemplars(self) -> list[ExemplarItem]:
        """Load JSON exemplar files from disk."""
        items: list[ExemplarItem] = []
        for filename in ["scinli_exemplars.json", "mismatched_exemplars.json"]:
            file_path = self.data_dir / filename
            if file_path.exists():
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for entry in data:
                        items.append(ExemplarItem.model_validate(entry))
        self.exemplars = items
        return items

    async def initialize(self) -> None:
        """Load exemplars and generate/cache their vector embeddings."""
        if self._is_initialized:
            return
        if not self.exemplars:
            self.load_exemplars()

        texts = [
            f"Premise: {item.premise}\nHypothesis: {item.hypothesis}"
            for item in self.exemplars
        ]
        if texts and self.embedder:
            self._vectors = await self.embedder.embed_texts(texts)
        self._is_initialized = True

    async def get_top_k_exemplars(
        self,
        query_text: str,
        k: int = 3,
    ) -> list[ExemplarItem]:
        """Retrieve top-k exemplars most semantically similar to query_text."""
        if not self._is_initialized:
            await self.initialize()

        if not self.exemplars:
            return []

        # If no vectors available, return first k exemplars
        if not self._vectors or len(self._vectors) != len(self.exemplars):
            return self.exemplars[:k]

        query_vectors = await self.embedder.embed_texts([query_text])
        query_vector = query_vectors[0]

        scored: list[tuple[float, ExemplarItem]] = []
        for vec, exemplar in zip(self._vectors, self.exemplars):
            sim = _cosine_similarity(query_vector, vec)
            scored.append((sim, exemplar))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:k]]

"""
Client wrapper for generating text embeddings.
Typically wraps OpenAI Embeddings or a local sentence-transformer.
"""
from typing import List


class EmbeddingClient:
    """
    Handles converting text into vector embeddings.
    """
    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.model_name = model_name

    def get_embedding(self, text: str) -> List[float]:
        """
        Get vector embedding for a single string of text.
        """
        return []

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Batch retrieve embeddings.
        """
        return []

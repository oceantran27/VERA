"""
Client wrapper for generating text embeddings.
Typically wraps OpenAI Embeddings or a local sentence-transformer.
"""
import logging
from typing import List
import litellm

logger = logging.getLogger(__name__)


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
        if not text.strip():
            return []
            
        try:
            response = litellm.embedding(model=self.model_name, input=text)
            if response and hasattr(response, 'data') and response.data:
                embedding = response.data[0].get("embedding") or response.data[0].embedding
                if embedding:
                    return list(embedding)
            return []
        except Exception as e:
            logger.warning(f"Error generating embedding with model {self.model_name}: {e}")
            return []

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Batch retrieve embeddings.
        """
        if not texts:
            return []
            
        try:
            response = litellm.embedding(model=self.model_name, input=texts)
            embeddings = []
            if response and hasattr(response, 'data'):
                for item in response.data:
                    emb = item.get("embedding") or item.embedding
                    embeddings.append(list(emb) if emb else [])
                return embeddings
            return [[] for _ in texts]
        except Exception as e:
            logger.warning(f"Error generating batch embeddings with model {self.model_name}: {e}")
            return [[] for _ in texts]


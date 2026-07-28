"""
Strategy & Factory Pattern implementation for text embedding providers in Layer 1.

Supports symmetric sentence models ('all-mpnet-base-v2') and asymmetric query-passage
retrieval models ('BAAI/bge-base-en-v1.5') without coupling ranking logic to specific models.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class BaseEmbeddingProvider(ABC):
    """
    Abstract Strategy interface for dense text embedding models.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the unique model identifier string."""
        pass

    @abstractmethod
    def encode_query(self, query_text: str) -> np.ndarray:
        """
        Encode a short research query string into a dense vector embedding.

        :param query_text: Original research question string.
        :return: 1D numpy array representing query embedding.
        """
        pass

    @abstractmethod
    def encode_passages(self, passage_texts: List[str]) -> np.ndarray:
        """
        Batch encode candidate abstract passages into a 2D matrix of embeddings.

        :param passage_texts: List of candidate paper abstract or title strings.
        :return: 2D numpy array of shape (num_passages, embedding_dim).
        """
        pass


class BgeEmbeddingProvider(BaseEmbeddingProvider):
    """
    Concrete Strategy for BAAI/bge-base-en-v1.5 model.
    Optimized for asymmetric search (short query vs long abstract passage).
    Applies BGE query instruction prefix during query encoding.
    """

    DEFAULT_MODEL_NAME = "BAAI/bge-base-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        logger.info(f"Initializing BgeEmbeddingProvider with model '{self._model_name}'...")
        print(f"[embedding_provider] Loading BGE model '{self._model_name}'...")
        self.model = SentenceTransformer(self._model_name)
        print(f"[embedding_provider] BGE model '{self._model_name}' loaded successfully.")

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode_query(self, query_text: str) -> np.ndarray:
        # Prepend BGE query instruction prefix for asymmetric retrieval optimization
        prefixed_query = f"{self.QUERY_PREFIX}{query_text.strip()}"
        return self.model.encode(prefixed_query, convert_to_numpy=True, normalize_embeddings=True)

    def encode_passages(self, passage_texts: List[str]) -> np.ndarray:
        # Batch encode passages directly without query instruction prefix
        return self.model.encode(
            passage_texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )


class MpnetEmbeddingProvider(BaseEmbeddingProvider):
    """
    Concrete Strategy for all-mpnet-base-v2 model.
    Standard symmetric sentence embedding strategy.
    """

    DEFAULT_MODEL_NAME = "all-mpnet-base-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        logger.info(f"Initializing MpnetEmbeddingProvider with model '{self._model_name}'...")
        print(f"[embedding_provider] Loading MPNet model '{self._model_name}'...")
        self.model = SentenceTransformer(self._model_name)
        print(f"[embedding_provider] MPNet model '{self._model_name}' loaded successfully.")

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode_query(self, query_text: str) -> np.ndarray:
        return self.model.encode(query_text.strip(), convert_to_numpy=True, normalize_embeddings=True)

    def encode_passages(self, passage_texts: List[str]) -> np.ndarray:
        return self.model.encode(
            passage_texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )


class EmbeddingProviderFactory:
    """
    Factory & Singleton Manager for creating and caching BaseEmbeddingProvider instances.
    """

    _instances: Dict[str, BaseEmbeddingProvider] = {}

    @classmethod
    def get_provider(cls, model_name: str = "BAAI/bge-base-en-v1.5") -> BaseEmbeddingProvider:
        """
        Factory method to select and return an embedding provider strategy singleton.

        :param model_name: Model identifier string (e.g. 'BAAI/bge-base-en-v1.5' or 'all-mpnet-base-v2').
        :return: Cached instance conforming to BaseEmbeddingProvider.
        """
        normalized_name = model_name.strip()

        if normalized_name in cls._instances:
            return cls._instances[normalized_name]

        if "bge" in normalized_name.lower():
            provider = BgeEmbeddingProvider(model_name=normalized_name)
        elif "mpnet" in normalized_name.lower():
            provider = MpnetEmbeddingProvider(model_name=normalized_name)
        else:
            logger.warning(f"Unknown model name '{model_name}'. Defaulting to BgeEmbeddingProvider.")
            provider = BgeEmbeddingProvider(model_name="BAAI/bge-base-en-v1.5")

        cls._instances[normalized_name] = provider
        return provider

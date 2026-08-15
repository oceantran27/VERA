"""
Unit tests for EmbeddingClient with mxbai-embed-large-v1 configuration.
"""
from unittest.mock import patch, MagicMock
from app.infrastructure.vector_store.embedding_client import EmbeddingClient
from app.config import settings


def test_embedding_client_default_model():
    """Verify EmbeddingClient defaults to settings.EMBEDDING_MODEL (mxbai-embed-large)."""
    client = EmbeddingClient()
    assert client.model_name == settings.EMBEDDING_MODEL


@patch("litellm.embedding")
def test_embedding_client_get_embedding(mock_litellm_embedding):
    """Verify get_embedding passes text and handles query prefix for mxbai models."""
    mock_response = MagicMock()
    mock_response.data = [{"embedding": [0.1] * 1024}]
    mock_litellm_embedding.return_value = mock_response

    client = EmbeddingClient(model_name="ollama/mxbai-embed-large")
    vec = client.get_embedding("AlphaFold structure prediction", is_query=True)

    assert len(vec) == 1024
    assert mock_litellm_embedding.called
    call_args = mock_litellm_embedding.call_args[1]
    assert call_args["model"] == "ollama/mxbai-embed-large"
    assert call_args["input"].startswith("Represent this sentence for searching relevant passages:")


@patch("litellm.embedding")
def test_embedding_client_get_embeddings_batch(mock_litellm_embedding):
    """Verify batch get_embeddings retrieves vector list."""
    mock_response = MagicMock()
    mock_response.data = [
        {"embedding": [0.1] * 1024},
        {"embedding": [0.2] * 1024}
    ]
    mock_litellm_embedding.return_value = mock_response

    client = EmbeddingClient(model_name="ollama/mxbai-embed-large")
    vectors = client.get_embeddings(["Sentence A", "Sentence B"])

    assert len(vectors) == 2
    assert len(vectors[0]) == 1024
    assert len(vectors[1]) == 1024

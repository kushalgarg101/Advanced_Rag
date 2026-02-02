"""

contains utility functions
"""

from __future__ import annotations

import re
import json
import logging
from typing import TYPE_CHECKING, Any, List, Optional, Iterable

import numpy as np

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.embeddings import Embeddings

# Lazy import for BaseChatModel to avoid circular imports
try:
    from langchain_core.language_models.chat_models import BaseChatModel as _BaseChatModel
except ImportError:
    _BaseChatModel = None

from src.logger import logger

def call_llm(llm: "BaseChatModel", prompt: str) -> str:
    """
    Canonical synchronous invocation for a LangChain BaseChatModel.

    This is the single source of truth for calling LLMs in the pipeline.
    It handles the standard `.invoke(prompt)` pattern and extracts the
    response content.

    Args:
        llm: A LangChain BaseChatModel instance (e.g., ChatGroq, ChatOpenAI).
        prompt: The prompt string to send to the model.

    Returns:
        The model's response as a stripped string.

    Raises:
        RuntimeError: If BaseChatModel is not available in the environment.
        TypeError: If llm is not an instance of BaseChatModel.

    """
    if _BaseChatModel is None:
        raise RuntimeError(
            "BaseChatModel not available. Install langchain-core: "
            "`pip install langchain-core`"
        )
    if not isinstance(llm, _BaseChatModel):
        raise TypeError(f"Expected BaseChatModel, got {type(llm).__name__}")

    response = llm.invoke(prompt)

    # Extract content from response message
    if hasattr(response, "content"):
        return str(response.content).strip()

    # Fallback to string representation
    return str(response).strip()


def parse_json_array(text: str) -> List[str]:
    """
    Safely parse a JSON array from LLM output.

    Falls back to line-by-line parsing if JSON parsing fails.

    Args:
        text: The raw text output from the LLM.

    Returns:
        A list of strings extracted from the text.
    """
    try:
        arr = json.loads(text)
        if isinstance(arr, list):
            return [str(x) for x in arr]
    except (json.JSONDecodeError, TypeError):
        pass

    # Fallback: parse as bullet points or numbered list
    return [ln.strip("-•* 0123456789.") for ln in text.splitlines() if ln.strip()]


def parse_score(text: str, default: float = 0.0) -> float:
    """
    Extract a numeric score from LLM output.

    Args:
        text: The raw text output from the LLM.
        default: Default value if parsing fails.

    Returns:
        A float score clamped between 0.0 and 1.0.
    """
    try:
        matches = re.findall(r"[0-9]*\.?[0-9]+", text)
        if matches:
            score = float(matches[0])
            return max(0.0, min(1.0, score))
    except (ValueError, IndexError):
        pass
    return default

def safe_embed(
    embedding_model: "Embeddings",
    texts: List[str],
    batch_size: int = 32
) -> List[List[float]]:
    """
    Safely embed a list of texts using an embedding model.

    Handles batching for large inputs and provides fallback methods.

    Args:
        embedding_model: A LangChain Embeddings instance.
        texts: List of text strings to embed.
        batch_size: Number of texts to embed per batch.

    Returns:
        List of embedding vectors.

    Raises:
        ValueError: If the embedding model doesn't support required methods.
    """
    if not texts:
        return []

    embeddings = []

    if hasattr(embedding_model, "embed_documents"):
        # Batch processing for efficiency
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings.extend(embedding_model.embed_documents(batch))
    elif hasattr(embedding_model, "embed_query"):
        # Fallback to single-text embedding
        for text in texts:
            embeddings.append(embedding_model.embed_query(text))
    else:
        raise ValueError(
            "Embedding model must implement `embed_documents` or `embed_query`"
        )

    return embeddings


def embed_query(embedding_model: "Embeddings", text: str) -> List[float]:
    """
    Embed a single query text.

    Args:
        embedding_model: A LangChain Embeddings instance.
        text: The query text to embed.

    Returns:
        The embedding vector as a list of floats.
    """
    if hasattr(embedding_model, "embed_query"):
        emb = embedding_model.embed_query(text)
        return list(emb) if isinstance(emb, (list, tuple, np.ndarray)) else emb

    # Fallback to embed_documents
    return safe_embed(embedding_model, [text])[0]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    Args:
        a: First vector.
        b: Second vector.

    Returns:
        Cosine similarity score between -1 and 1.
    """
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def minmax_normalize(scores: Iterable[float]) -> np.ndarray:
    """
    Apply min-max normalization to a list of scores.

    Args:
        scores: Iterable of numeric scores.

    Returns:
        Normalized scores as a numpy array with values in [0, 1].
    """
    arr = np.array(list(scores), dtype=float)

    if arr.size == 0:
        return arr

    min_val, max_val = arr.min(), arr.max()

    # Handle constant values
    if np.isclose(min_val, max_val):
        return np.ones_like(arr)

    return (arr - min_val) / (max_val - min_val)


def distance_to_similarity(distance: float) -> float:
    """
    Convert a distance metric to a similarity score.

    Uses the formula: similarity = 1 / (1 + distance)

    Args:
        distance: A non-negative distance value.

    Returns:
        A similarity score in the range (0, 1].
    """
    try:
        d = float(distance)
        return 1.0 / (1.0 + max(0.0, d))
    except (ValueError, TypeError):
        return 0.0

def normalize_text(text: str) -> str:
    """
    Normalize text for comparison by lowercasing and collapsing whitespace.

    Args:
        text: Input text string.

    Returns:
        Normalized text.
    """
    return re.sub(r"\s+", " ", text.lower().strip())


def extract_sentences(text: str) -> List[str]:
    """
    Split text into sentences.

    Args:
        text: Input text string.

    Returns:
        List of sentence strings.
    """
    pattern = r"(?<=[.!?])\s+"
    sentences = [s.strip() for s in re.split(pattern, text) if s.strip()]
    return sentences

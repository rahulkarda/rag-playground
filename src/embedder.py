"""
Embedding utilities for retrieval-augmented generation (RAG).

This module provides:
- Wrapper for sentence-transformers models (SentenceTransformerEmbedder)
- Single and batch embedding functions
- Progress-aware batch embedding for large corpora
- Cosine similarity utilities for comparing embeddings
- Euclidean distance utilities for comparing embeddings
- Factory for generic embed_fn (load_embedder)

Usage:
    from src.embedder import SentenceTransformerEmbedder
    embedder = SentenceTransformerEmbedder("all-MiniLM-L6-v2")
    emb = embedder.embed("Some text")
    batch_emb = embedder.embed_batch(["Doc 1", "Doc 2"])
    sims = embedder.embed_batch_cosine_similarity(["Q1"], ["D1", "D2"])
    dists = embedder.embed_batch_euclidean_distance(["Q1"], ["D1", "D2"])

The embedder class is designed for quick experimentation with different models and embedding strategies
in RAG pipelines. It returns numpy arrays for easy integration with FAISS and retrieval modules.
"""
import numpy as np
from typing import List, Callable, Optional


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.
    Args:
        a: numpy array
        b: numpy array
    Returns:
        float: cosine similarity in [-1, 1]
    """
    a = np.asarray(a)
    b = np.asarray(b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    denom = norm_a * norm_b
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def normalize_embeddings(embeddings: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    L2-normalize rows of a 2D embedding matrix.
    Args:
        embeddings: numpy array of shape (N, D)
        eps: small float to avoid division by zero
    Returns:
        numpy array of shape (N, D) with unit-norm rows
    """
    embeddings = np.asarray(embeddings)
    if embeddings.size == 0:
        return embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norms, eps)


def batch_cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarities between two embedding matrices.
    Args:
        a: numpy array of shape (N, D)
        b: numpy array of shape (M, D)
    Returns:
        numpy array of shape (N, M) with similarities
    """
    a_norm = normalize_embeddings(a)
    b_norm = normalize_embeddings(b)
    return np.dot(a_norm, b_norm.T)


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute Euclidean distance between two vectors.
    Args:
        a: numpy array
        b: numpy array
    Returns:
        float: Euclidean distance >= 0
    """
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.linalg.norm(a - b))


def batch_euclidean_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute pairwise Euclidean distances between two embedding matrices.
    Args:
        a: numpy array of shape (N, D)
        b: numpy array of shape (M, D)
    Returns:
        numpy array of shape (N, M) with distances
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.size == 0 or b.size == 0:
        n = a.shape[0] if a.ndim > 0 else 0
        m = b.shape[0] if b.ndim > 0 else 0
        return np.empty((n, m))
    a_sq = np.sum(a ** 2, axis=1, keepdims=True)
    b_sq = np.sum(b ** 2, axis=1, keepdims=True)
    dist_sq = a_sq + b_sq.T - 2 * np.dot(a, b.T)
    return np.sqrt(np.maximum(dist_sq, 0.0))


class SentenceTransformerEmbedder:
    """
    Wrapper for sentence-transformers models.
    Provides embed(text), embed_batch(texts), and embed_batch_with_progress(texts) for generating embeddings.

    - Use embed(text) for a single string, returns a numpy array of shape (dim,)
    - Use embed_batch(texts) for a list of strings, returns array of shape (len(texts), dim)
    - Use embed_batch_with_progress(texts, batch_size=64, progress_fn=None) to embed large corpora with progress reporting

    Model selection: pass model_name to constructor (e.g. "all-MiniLM-L6-v2").
    Batch encoding is recommended for efficiency on large corpora.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, text: str) -> np.ndarray:
        """
        Embed a single text. Returns a numpy array.
        """
        return self.model.encode([text], convert_to_numpy=True)[0]

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Embed a batch of texts. Returns array of shape (len(texts), dim).
        """
        return self.model.encode(texts, convert_to_numpy=True)

    def embed_batch_with_progress(
        self,
        texts: List[str],
        batch_size: int = 64,
        progress_fn: Optional[Callable[[int, int], None]] = None
    ) -> np.ndarray:
        """
        Embed a batch of texts in batches, reporting progress.
        Args:
            texts: List of input strings
            batch_size: Number of texts per batch (default: 64)
            progress_fn: Optional function(current, total) called after each batch
        Returns:
            Numpy array of shape (len(texts), dim)
        """
        if not texts:
            return np.array([])
        total = len(texts)
        embeddings = []
        for i in range(0, total, batch_size):
            batch = texts[i:i + batch_size]
            batch_emb = self.model.encode(batch, convert_to_numpy=True)
            embeddings.append(batch_emb)
            if progress_fn:
                progress_fn(min(i + batch_size, total), total)
        return np.vstack(embeddings)

    def embed_batch_cosine_similarity(self, texts_a: List[str], texts_b: List[str]) -> np.ndarray:
        """
        Compute cosine similarities between two batches of texts.
        Returns an array of shape (len(texts_a), len(texts_b)) with similarities.
        Useful for comparing queries to documents, etc.
        """
        emb_a = self.embed_batch(texts_a)
        emb_b = self.embed_batch(texts_b)
        return batch_cosine_similarity(emb_a, emb_b)

    def embed_batch_euclidean_distance(self, texts_a: List[str], texts_b: List[str]) -> np.ndarray:
        """
        Compute Euclidean distances between two batches of texts.
        Returns an array of shape (len(texts_a), len(texts_b)) with distances.
        Useful for comparing queries to documents, etc.
        """
        emb_a = self.embed_batch(texts_a)
        emb_b = self.embed_batch(texts_b)
        return batch_euclidean_distance(emb_a, emb_b)


def load_embedder(model_name: str = "all-MiniLM-L6-v2") -> Callable[[str], np.ndarray]:
    """
    Returns a function text -> embedding using the chosen model.
    """
    embedder = SentenceTransformerEmbedder(model_name)
    return embedder.embed

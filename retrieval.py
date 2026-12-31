"""Pure NumPy utilities for cosine-based image retrieval and ranking metrics."""
from __future__ import annotations

import numpy as np


def _as_2d_float32(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array; got shape {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize rows; zero vectors remain zero."""
    values = _as_2d_float32(vectors, "vectors")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be a finite positive number")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, eps)


def precision_at_k(relevance: np.ndarray, k: int) -> float:
    """Return the fraction of the first k ranked results that are relevant."""
    if k < 1:
        raise ValueError("k must be positive")
    rel = np.asarray(relevance, dtype=bool).reshape(-1)[:k]
    return float(rel.sum() / k)


def average_precision_at_k(relevance: np.ndarray, k: int) -> float:
    """Truncated AP: mean precision at each relevant rank in the first k."""
    if k < 1:
        raise ValueError("k must be positive")
    rel = np.asarray(relevance, dtype=bool).reshape(-1)[:k]
    relevant_ranks = np.flatnonzero(rel) + 1
    if relevant_ranks.size == 0:
        return 0.0
    cumulative_hits = np.arange(1, relevant_ranks.size + 1, dtype=np.float64)
    return float(np.mean(cumulative_hits / relevant_ranks))


def cosine_top_k(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return gallery indices and cosine scores for one query's top-k results."""
    queries = _as_2d_float32(query_embeddings, "query_embeddings")
    gallery = _as_2d_float32(gallery_embeddings, "gallery_embeddings")
    if queries.shape[0] != 1:
        raise ValueError("query_embeddings must contain exactly one query")
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("query and gallery embedding dimensions must match")
    if not 1 <= k <= len(gallery):
        raise ValueError(f"k must be between 1 and {len(gallery)}")
    query = l2_normalize(queries)[0]
    gallery = l2_normalize(gallery)
    scores = gallery @ query
    indices = np.argpartition(-scores, kth=k - 1)[:k]
    order = np.lexsort((indices, -scores[indices]))
    indices = indices[order]
    return indices, scores[indices]


def evaluate_retrieval(
    query_embeddings: np.ndarray,
    gallery_embeddings: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 10,
    chunk_size: int = 1000,
) -> tuple[float, float]:
    """Compute mean P@K and truncated mAP@K using bounded query chunks."""
    queries = _as_2d_float32(query_embeddings, "query_embeddings")
    gallery = _as_2d_float32(gallery_embeddings, "gallery_embeddings")
    q_labels = np.asarray(query_labels).reshape(-1)
    g_labels = np.asarray(gallery_labels).reshape(-1)
    if queries.shape[1] != gallery.shape[1]:
        raise ValueError("query and gallery embedding dimensions must match")
    if len(q_labels) != len(queries):
        raise ValueError("query_labels length must match query_embeddings")
    if len(g_labels) != len(gallery):
        raise ValueError("gallery_labels length must match gallery_embeddings")
    if not 1 <= k <= len(gallery):
        raise ValueError(f"k must be between 1 and {len(gallery)}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    gallery = l2_normalize(gallery)
    precisions: list[float] = []
    average_precisions: list[float] = []
    for start in range(0, len(queries), chunk_size):
        query_chunk = l2_normalize(queries[start : start + chunk_size])
        similarities = query_chunk @ gallery.T
        candidate_indices = np.argpartition(
            -similarities, kth=k - 1, axis=1
        )[:, :k]
        rows = np.arange(len(candidate_indices))[:, None]
        candidate_scores = similarities[rows, candidate_indices]
        order = np.argsort(-candidate_scores, axis=1, kind="stable")
        top_indices = candidate_indices[rows, order]
        for offset, indices in enumerate(top_indices):
            relevant = g_labels[indices] == q_labels[start + offset]
            precisions.append(precision_at_k(relevant, k))
            average_precisions.append(average_precision_at_k(relevant, k))

    return float(np.mean(precisions)), float(np.mean(average_precisions))
